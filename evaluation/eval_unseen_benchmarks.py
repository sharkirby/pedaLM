#!/usr/bin/env python3
"""Clean, Unbiased Paper Evaluation Suite — Blind Unseen Benchmarks ONLY (Primary Metric = CLAP).

Zero dev-bug / engineered rule scores (`BugFix-129`, `Funk7Turn`, `SS1-4` completely excluded).
Evaluates models on TWO strictly blind, zero-leakage unseen benchmarks:

  1. `--mode unseen_lv2`:
       - Hot-plugs the 12 strictly held-out UNSEEN LV2 plugins into the Full-121 catalog at test time.
       - Evaluates on real held-out community Ground-Truth chains:
           * `ST_unseen12` (n=103): single-turn chains using >=1 of the 12 unseen LV2 plugins
           * `MT_unseen12` (n=68):  multi-turn edits involving the 12 unseen LV2 plugins
           * `ST_seen109`  (n=100 stratified): held-out community chains on the 109 seen plugins
           * `MT_seen109`  (n=60 stratified):  held-out community multi-turn pairs on seen plugins
       - Primary Metrics: `CLAP-A2A` (wet vs GT audio), `ΔCLAP-A2A` (gain over Dry/Before),
         `Auraloss` (`MR-STFT`, `Mel-AW`), and `Exec%` (verbatim catalog + finite LV2 audio).

  2. `--mode ndsp_mc48`:
       - Runs zero-shot inference on the 113 Unseen Commercial Neural DSP VST3 catalog (`16.9k` compact)
         for ALL 48 Blind External `google/MusicCaps` electric-guitar captions (`musiccaps_guitar_48_test.json`),
         plus the 28 physical-polarity Suite-E NDSP edit probes (for zero-shot inverted-knob audit).
       - Supports local HF checkpoints (Free + Trie) AND frontier API baselines (`Astra_6.3`, `DeepSeek_V4.1` 8k).
       - Saves outputs ready for local 48 kHz Windows Neural DSP VST3 rendering + `CLAP-A2T` / `ΔCLAP-A2T`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, ClapModel, ClapProcessor

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_level_calib as calib  # type: ignore
import auraloss_full as al  # type: ignore
import lv2_engine_linux as eng  # type: ignore
import sp_dsl  # type: ignore
from dense_catalog_v12 import SLOT_CN, SLOT_ORDER, render_card_v12  # type: ignore
from dense_catalog_v13 import DenseCatalogV13, SYSTEM_PROMPT_V13_TEMPLATE, build_universal_top_index_from_profiles  # type: ignore
from eval_ndsp113_realhw_gpu import (  # type: ignore
    API_SYNTAX_ADDON,
    build_realhw_profiles_and_suites,
    call_openai_compat_api,
)
from shared_prefix_qwen3 import StaticPrefixGenerator  # type: ignore
from sp_dsl_trie import SPDSLTrieIndex  # type: ignore
from synth_v13_acoustic_tournament import DI_DIR  # type: ignore

CARD_DIR_LV2 = ROOT / "card_pipeline/out/cards_v3"
CARD_DIR_NDSP = ROOT / "card_pipeline/out/cards_ndsp113_v3"
BENCH_DIR = ROOT / "dataset/unseen_benchmarks"
CLAP_DIR = "/data/local/models/larger_clap_music_and_speech"


def _build_universal_ndsp_prompt(
    hw_profs: Dict[str, Dict[str, Any]],
    *,
    include_l0: bool = True,
    max_k: int = 8,
    compact_cabs: bool = True,
) -> Tuple[str, Dict[str, List[str]]]:
    """Render NDSP-113 using the EXACT same universal slot-agnostic AudioCommons v3 TopIndex & cards as LV2!"""
    by_slot: Dict[str, List[str]] = {sl: [] for sl in SLOT_ORDER}
    for nm, prof in hw_profs.items():
        by_slot.setdefault(prof["slot"], []).append(nm)
    for sl in by_slot:
        by_slot[sl].sort()

    top_idx = build_universal_top_index_from_profiles(
        hw_profs, slot_order=SLOT_ORDER, card_orders_by_slot=by_slot, hmap=None, max_index_tags=2
    )
    card_lines: List[str] = []
    pp_all: Dict[str, List[str]] = {}
    for sl in SLOT_ORDER:
        nms = by_slot.get(sl, [])
        if not nms:
            continue
        card_lines.append(f"## {SLOT_CN.get(sl, sl)}")
        for nm in nms:
            p_card = hw_profs[nm]
            pp_all[nm] = [k["symbol"] for k in (p_card.get("knobs") or [])]
            eff_max_k = max_k
            if compact_cabs and sl == "cab":
                p_card = dict(p_card)
                p_card["knobs"] = [k for k in p_card.get("knobs", []) if not str(k.get("symbol", "")).endswith("_r")]
                eff_max_k = min(max_k, 4)
            card_lines.append(render_card_v12(p_card, include_l0=include_l0, max_k=eff_max_k))
    sp = SYSTEM_PROMPT_V13_TEMPLATE.format(top_index=top_idx, card_bank="\n".join(card_lines))
    return sp, pp_all

_W_HOST = None
_W_DIS: Dict[str, Tuple[np.ndarray, int, float]] = {}


def _init_lv2_worker() -> None:
    global _W_HOST, _W_DIS
    _W_HOST = eng.LV2LinuxEngine(force_rebuild=False)
    for k, fn, trms in [("guitar", "Rock_strat.wav", -26.0), ("bass", "fingering_bass.wav", -26.0)]:
        y_lr, sr, act_sec = eng.load_di_wav(str(DI_DIR / fn), max_sec=3.0, tail_sec=1.2)
        _W_DIS[k] = (calib.calibrate_di_active_rms(y_lr, sr=sr, act_sec=act_sec, target_act_rms_db=trms), int(sr), float(act_sec))


def _render_lv2_pair(task: Dict[str, Any]) -> Dict[str, Any]:
    di_k = "bass" if task.get("inst") == "electric bass" else "guitar"
    y_di, sr, act_sec = _W_DIS[di_k]
    allowed = set(task["allowed"])
    txt = task["raw_text"]

    # Render GT (and prev for MT)
    gt_b = task["gt_board"]
    rb_g, rd_g, _, _ = calib._resolve_board_on_host(_W_HOST, gt_b)
    y_gt = np.asarray(_W_HOST.run_dag(rd_g, y_di) if rd_g is not None else _W_HOST.run_serial_chain(rb_g, y_di), dtype=np.float32)
    y_gt_n = calib.loudness_norm_body_stereo(y_gt, sr=sr, act_sec=act_sec, target_rms_db=-18.0)
    mono_gt = (0.5 * (y_gt_n[0] + y_gt_n[1])).astype(np.float32)

    if task.get("prev_board"):
        rb_p, rd_p, _, _ = calib._resolve_board_on_host(_W_HOST, task["prev_board"])
        y_anc = np.asarray(_W_HOST.run_dag(rd_p, y_di) if rd_p is not None else _W_HOST.run_serial_chain(rb_p, y_di), dtype=np.float32)
    else:
        y_anc = y_di
    y_anc_n = calib.loudness_norm_body_stereo(y_anc, sr=sr, act_sec=act_sec, target_rms_db=-18.0)
    mono_anc = (0.5 * (y_anc_n[0] + y_anc_n[1])).astype(np.float32)

    board, err = sp_dsl.extract_board_from_text(txt, allow_json_fallback=False)
    if not board or not board.get("blocks"):
        return {"ok": False, "err": f"parse:{err}", "mono_gt": mono_gt, "mono_anc": mono_anc}
    plgs = [str(b.get("plugin", "")).strip() for b in board["blocks"]]
    if not all(p in allowed for p in plgs):
        return {"ok": False, "err": "unknown_plugin", "mono_gt": mono_gt, "mono_anc": mono_anc}
    rb, rd, vs, rsn = calib._resolve_board_on_host(_W_HOST, board)
    if rb is None:
        return {"ok": False, "err": f"resolve:{rsn}", "mono_gt": mono_gt, "mono_anc": mono_anc}
    try:
        y_out = np.asarray(_W_HOST.run_dag(rd, y_di) if rd is not None else _W_HOST.run_serial_chain(rb, y_di), dtype=np.float32)
        if y_out.size == 0 or not np.all(np.isfinite(y_out)) or float(np.sqrt(np.mean(y_out.astype(np.float64) ** 2))) < 1e-6:
            return {"ok": False, "err": "silent_or_nan", "mono_gt": mono_gt, "mono_anc": mono_anc}
    except Exception as e:
        return {"ok": False, "err": f"lv2:{e}", "mono_gt": mono_gt, "mono_anc": mono_anc}

    am = al.evaluate_pair_auraloss(y_out, y_gt, sr=sr, align_lufs=True, target_lufs=-18.0, device="cpu")
    y_out_n = calib.loudness_norm_body_stereo(y_out, sr=sr, act_sec=act_sec, target_rms_db=-18.0)
    mono_out = (0.5 * (y_out_n[0] + y_out_n[1])).astype(np.float32)
    return {
        "ok": True,
        "bad_param": bool(vs < 0.99),
        "mr_stft": float(am["mr_stft"]),
        "mel_aw": float(am["mel_aw"]),
        "mono_out": mono_out,
        "mono_gt": mono_gt,
        "mono_anc": mono_anc,
    }


def _board_to_dsl(b: Any) -> str:
    lines = []
    if isinstance(b, dict):
        items = b.get("blocks") or []
    elif isinstance(b, list):
        items = b
    else:
        items = []
    for blk in items:
        if isinstance(blk, (tuple, list)) and len(blk) >= 2:
            nm = str(blk[0]).strip()
            ps = blk[1] or {}
        elif isinstance(blk, dict):
            nm = str(blk.get("plugin", "")).strip()
            ps = blk.get("params") or {}
        else:
            continue
        if ps:
            args = ", ".join(f"{k}={v:g}" if isinstance(v, (int, float)) else f"{k}={v}" for k, v in ps.items())
            lines.append(f"{nm}({args})")
        else:
            lines.append(f"{nm}()")
    return "\n".join(lines)


def _score_lv2_split(
    split_name: str,
    rows: List[Dict[str, Any]],
    preds: List[str],
    allowed: List[str],
    is_mt: bool,
    pool: ProcessPoolExecutor,
    clap_proc: ClapProcessor,
    clap_m: ClapModel,
) -> Dict[str, Any]:
    tasks = []
    for r, txt in zip(rows, preds):
        tasks.append({
            "raw_text": txt,
            "gt_board": r["updated_pedalboard_json"] if is_mt else r["target_pedalboard_json"],
            "prev_board": r["prev_pedalboard_json"] if is_mt else None,
            "inst": r.get("instrument_family", "electric guitar"),
            "allowed": allowed,
        })
    res = list(pool.map(_render_lv2_pair, tasks))
    valid_idxs = [i for i, x in enumerate(res) if x.get("ok")]

    def _emb_batch(arrs: List[np.ndarray]) -> torch.Tensor:
        out = []
        for s in range(0, len(arrs), 24):
            inp = clap_proc(audio=arrs[s : s + 24], sampling_rate=48000, return_tensors="pt", padding=True)
            with torch.no_grad():
                e = clap_m.get_audio_features(**inp)
                if hasattr(e, "pooler_output"): e = e.pooler_output
                out.append(torch.nn.functional.normalize(e.float(), dim=-1))
        return torch.cat(out, dim=0)

    claps, d_claps, mrs, mels = [], [], [], []
    if valid_idxs:
        e_out = _emb_batch([res[i]["mono_out"] for i in valid_idxs])
        e_gt = _emb_batch([res[i]["mono_gt"] for i in valid_idxs])
        e_anc = _emb_batch([res[i]["mono_anc"] for i in valid_idxs])
        for k, i in enumerate(valid_idxs):
            c_val = float((e_out[k] @ e_gt[k]).item())
            c_anc = float((e_anc[k] @ e_gt[k]).item())
            claps.append(c_val)
            d_claps.append(c_val - c_anc)
            mrs.append(res[i]["mr_stft"])
            mels.append(res[i]["mel_aw"])

    n = len(rows)
    n_ok = len(valid_idxs)
    n_bp = sum(1 for i in valid_idxs if res[i].get("bad_param"))
    from collections import Counter as _Ctr
    err_top = _Ctr(str(x.get("err", ""))[:32] for x in res if not x.get("ok")).most_common(5)
    summary = {
        "n": n,
        "exec_pct": round(100.0 * n_ok / max(1, n), 1),
        "bad_param_chain_pct": round(100.0 * n_bp / max(1, n_ok), 1),
        "clap_a2a": round(float(np.mean(claps)), 4) if claps else 0.0,
        "delta_clap_a2a": round(float(np.mean(d_claps)), 4) if d_claps else 0.0,
        "mr_stft": round(float(np.mean(mrs)), 3) if mrs else 9.999,
        "mel_aw": round(float(np.mean(mels)), 3) if mels else 9.999,
        "err_top": err_top,
    }
    print(f"  [{split_name:24s}] Exec={summary['exec_pct']:5.1f}% ({n_ok}/{n}) | CLAP-A2A={summary['clap_a2a']:.4f} (Δ{summary['delta_clap_a2a']:+.4f}) | MR-STFT={summary['mr_stft']:.3f} | Mel-AW={summary['mel_aw']:.3f} | errs={err_top}", flush=True)
    return summary


def run_unseen_lv2_eval(args: argparse.Namespace) -> None:
    t0 = time.time()
    cat = DenseCatalogV13(args.lv2_card_dir)
    sp_121 = cat.build_system_prompt(slot_order=SLOT_ORDER, include_l0=True, max_k=8)
    allowed = list(cat.canonical_names)

    def _load(fn: str, limit: int = 0) -> List[Dict[str, Any]]:
        xs = [json.loads(l) for l in (BENCH_DIR / fn).read_text(encoding="utf-8").splitlines() if l.strip()]
        return xs[:limit] if limit > 0 else xs

    splits = [
        ("ST_unseen12", _load("test_st_unseen_lv2_gt.jsonl"), False),
        ("MT_unseen12", _load("test_mt_unseen_lv2_gt.jsonl"), True),
    ]
    if not args.only_unseen:
        splits.extend([
            ("ST_seen109", _load("test_st_seen_lv2_gt.jsonl", limit=100), False),
            ("MT_seen109", _load("test_mt_seen_lv2_gt.jsonl", limit=60), True),
        ])

    clap_proc = ClapProcessor.from_pretrained(CLAP_DIR)
    clap_m = ClapModel.from_pretrained(CLAP_DIR).to("cpu").eval()
    pool = ProcessPoolExecutor(max_workers=8, initializer=_init_lv2_worker)
    report: Dict[str, Any] = {"tag": args.tag, "mode": "unseen_lv2", "results": {}}

    try:
        if args.api_model:
            conn_p = ROOT / (".astra_channel_conn.json" if "astra" in args.api_model.lower() else ".deepseek_channel_conn.json")
            conn = json.loads(conn_p.read_text(encoding="utf-8"))
            api_sys = sp_121 + API_SYNTAX_ADDON
            for sname, rows, is_mt in splits:
                def _call(r):
                    u = f"当前 LV2 音色链：\n```dsl\n{_board_to_dsl(r['prev_pedalboard_json'])}\n```\n\n修改需求：{r['user_followup']}" if is_mt else r["user_prompt"]
                    return call_openai_compat_api(conn, args.api_model, api_sys, u, max_tokens=8192)["raw_text"]
                # Warmup 1st call for server-side prompt caching
                w0 = _call(rows[0])
                print(f"  [{args.tag}] {sname} warmup done (len={len(w0)})", flush=True)
                preds = [w0]
                with ThreadPoolExecutor(max_workers=args.api_workers) as ex:
                    preds.extend(list(ex.map(_call, rows[1:])))
                report["results"][f"{sname}_free"] = _score_lv2_split(f"{sname}_free", rows, preds, allowed, is_mt, pool, clap_proc, clap_m)
        else:
            tok = AutoTokenizer.from_pretrained(args.model)
            mdl = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(args.device).eval()
            runner = StaticPrefixGenerator(mdl, tok, sp_121)
            pp_all = {p["name"]: [k["symbol"] for k in p.get("knobs", [])] for p in cat.profiles}
            trie = SPDSLTrieIndex(tok, plugin_params_override=pp_all, constrain_params=True)
            for sname, rows, is_mt in splits:
                for dec_tag, use_trie in [("free", False), ("trie", True)]:
                    preds = []
                    for r in rows:
                        u = f"当前 LV2 音色链：\n```dsl\n{_board_to_dsl(r['prev_pedalboard_json'])}\n```\n\n修改需求：{r['user_followup']}" if is_mt else r["user_prompt"]
                        txt, _, _, _ = runner.generate_greedy([{"role": "user", "content": u}], max_new_tokens=1408, trie_index=(trie if use_trie else None))
                        preds.append(txt)
                    k = f"{sname}_{dec_tag}"
                    report["results"][k] = _score_lv2_split(k, rows, preds, allowed, is_mt, pool, clap_proc, clap_m)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    report["elapsed_s"] = round(time.time() - t0, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DONE unseen_lv2 eval ({args.tag}) in {report['elapsed_s']}s -> {args.out}", flush=True)


def run_ndsp_mc48_infer(args: argparse.Namespace) -> None:
    t0 = time.time()
    hw_profs, _, cases_e = build_realhw_profiles_and_suites(args.ndsp_card_dir)
    sp_l0, pp_all = _build_universal_ndsp_prompt(
        hw_profs, include_l0=(not args.no_l0), max_k=8, compact_cabs=True,
    )
    if args.raw_schema:
        from ablation_prompt_utils import apply_raw_schema_prompt  # type: ignore
        sp_l0 = apply_raw_schema_prompt(sp_l0)
    if args.no_cot:
        from ablation_prompt_utils import apply_no_cot_prompt  # type: ignore
        sp_l0 = apply_no_cot_prompt(sp_l0)
    mc48 = json.loads((BENCH_DIR / "musiccaps_guitar_48_test.json").read_text(encoding="utf-8"))
    out_obj: Dict[str, Any] = {"tag": args.tag, "mode": "ndsp_mc48", "n_mc48": len(mc48), "n_e28": len(cases_e), "outputs": {}}

    if args.api_model:
        conn_p = ROOT / (".astra_channel_conn.json" if "astra" in args.api_model.lower() else ".deepseek_channel_conn.json")
        conn = json.loads(conn_p.read_text(encoding="utf-8"))
        api_sys = sp_l0 + API_SYNTAX_ADDON
        # Warmup 1st call for prompt caching
        w0 = call_openai_compat_api(conn, args.api_model, api_sys, mc48[0]["prompt_zh"], max_tokens=8192)
        print(f"  [{args.tag}] MC_01 warmup ok={w0['ok']} ({w0['elapsed_s']}s)", flush=True)
        def _call_mc(c):
            r = call_openai_compat_api(conn, args.api_model, api_sys, c["prompt_zh"], max_tokens=8192)
            return {"id": c["id"], "di": c["di_style"], "q": c["prompt_zh"], "clap_en": c["clap_en"], "raw_text": r["raw_text"]}
        preds_mc = [{"id": mc48[0]["id"], "di": mc48[0]["di_style"], "q": mc48[0]["prompt_zh"], "clap_en": mc48[0]["clap_en"], "raw_text": w0["raw_text"]}]
        with ThreadPoolExecutor(max_workers=args.api_workers) as ex:
            preds_mc.extend(list(ex.map(_call_mc, mc48[1:])))
        out_obj["outputs"]["MC48_free"] = preds_mc
    else:
        tok = AutoTokenizer.from_pretrained(args.model)
        mdl = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(args.device).eval()
        runner = StaticPrefixGenerator(mdl, tok, sp_l0)
        trie = SPDSLTrieIndex(tok, plugin_params_override=pp_all, constrain_params=True)
        for mtag, use_trie in [("MC48_free", False), ("MC48_trie", True)]:
            preds = []
            for c in mc48:
                txt, _, _, _ = runner.generate_greedy([{"role": "user", "content": c["prompt_zh"]}], max_new_tokens=1408, trie_index=(trie if use_trie else None))
                preds.append({"id": c["id"], "di": c["di_style"], "q": c["prompt_zh"], "clap_en": c["clap_en"], "raw_text": txt})
            out_obj["outputs"][mtag] = preds
            print(f"  [{args.tag}] finished {mtag} (n={len(preds)})", flush=True)
        for mtag, use_trie in [("E28_free", False), ("E28_trie", True)]:
            preds = []
            for c in cases_e:
                u = f"当前 LV2 音色链：\n```dsl\n{_board_to_dsl(c['prev'])}\n```\n\n修改需求：{c['q']}"
                txt, _, _, _ = runner.generate_greedy([{"role": "user", "content": u}], max_new_tokens=896, trie_index=(trie if use_trie else None))
                preds.append({"id": c["id"], "raw_text": txt})
            out_obj["outputs"][mtag] = preds
            print(f"  [{args.tag}] finished {mtag} (n={len(preds)})", flush=True)

    out_obj["elapsed_s"] = round(time.time() - t0, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_obj, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DONE ndsp_mc48 infer ({args.tag}) in {out_obj['elapsed_s']}s -> {args.out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("unseen_lv2", "ndsp_mc48"), required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--api-model", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--api-workers", type=int, default=8)
    ap.add_argument("--only-unseen", action="store_true", help="Evaluate only ST_unseen12 & MT_unseen12 splits")
    ap.add_argument("--lv2-card-dir", type=Path, default=CARD_DIR_LV2)
    ap.add_argument("--ndsp-card-dir", type=Path, default=CARD_DIR_NDSP)
    ap.add_argument("--raw-schema", action="store_true", help="Strip psychoacoustic card semantics (raw schema ablation)")
    ap.add_argument("--no-l0", action="store_true", help="Disable L0 hardware prototype tags in cards")
    ap.add_argument("--no-cot", action="store_true", help="Use direct-DSL no-CoT system prompt")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.mode == "unseen_lv2":
        run_unseen_lv2_eval(args)
    else:
        run_ndsp_mc48_infer(args)


if __name__ == "__main__":
    main()
