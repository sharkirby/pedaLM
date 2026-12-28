#!/usr/bin/env python3
"""Head-to-Head Blind-Ear Audio Showdown + Objective Parity: V14 P2-A vs V13 (+ Astra 6.3).

Compares `qwen3_0.6b_grpo_v14_p2a_v2` against `qwen3_0.6b_grpo_v13_ood_acoustic` on:
  - `ST-16` (held-out single-turn: bidirectional order-swapped blind-ear `V14 vs V13` + `V14 vs Astra 6.3`)
  - `MT-20` (held-out multi-turn: bidirectional order-swapped blind-ear `V14 vs V13` + `V14 vs Astra 6.3`)
  - Exact objective parity (`LV2 QC`, `BadP`, `CLAP`, `MR-STFT`, `Mel-AW`, `Untouched`, `GxUltraCab%`)
  - 4 qualitative guitar/bass benchmark prompts (`metal_chug_dry`, `chorus_80s_clean`, `chorus_open_clean`, `modern_finger_bass`)
Supports `--skip-astra` if the audio API route is degraded, still outputting full objective + qualitative comparison.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_level_calib as calib  # type: ignore
import auraloss_full as al  # type: ignore
import lv2_engine_linux as eng  # type: ignore
import sp_dsl  # type: ignore
from dense_catalog_v13 import DenseCatalogV13  # type: ignore
from eval_astra_mt20_fair_and_judge import CONN_PATH, call_astra_pairwise_judge, make_blind_3seg_strip_mp3  # type: ignore
from eval_v10_card_suite import CLAP_DIR, V8_DIR, _board_plugins  # type: ignore
from eval_v12_blind_ear_judge import (  # type: ignore
    ASTRA_MT20_CKPT,
    ASTRA_ST16_CKPT,
    CARD_DIR_V25,
    _aggregate_matchup,
    _bad_param_ratio,
    call_astra_st_pairwise_judge,
)
from eval_v13_blind_ear_showdown import QUAL_PROMPTS, _parse_dsl  # type: ignore
from shared_prefix_qwen3 import StaticPrefixGenerator  # type: ignore
from synth_v13_acoustic_tournament import get_usage_usd  # type: ignore


def _gen_for_model(model_dir: str, sys_p: str, st_items: List[Dict[str, Any]], mt_items: List[Dict[str, Any]], device: str) -> Dict[str, Any]:
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    runner = StaticPrefixGenerator(model, tok, sys_p)

    st_dsls, mt_dsls, qual = {}, {}, {}
    for it in st_items:
        txt, _, _, _ = runner.generate_greedy([{"role": "user", "content": it["user_prompt"]}], max_new_tokens=640)
        st_dsls[it["id"]] = sp_dsl.extract_sp_dsl_code(txt)
    for it in mt_items:
        u_msg = f"当前 LV2 音色链：\n```dsl\n{it['prev_dsl']}\n```\n\n修改需求：{it['user_followup']}"
        txt, _, _, _ = runner.generate_greedy([{"role": "user", "content": u_msg}], max_new_tokens=560)
        mt_dsls[it["id"]] = sp_dsl.extract_sp_dsl_code(txt)
    for qid, inst, qp in QUAL_PROMPTS:
        txt, _, _, _ = runner.generate_greedy([{"role": "user", "content": qp}], max_new_tokens=640)
        qual[qid] = {"prompt": qp, "dsl": sp_dsl.extract_sp_dsl_code(txt), "think": txt.split("```")[0].strip()[:300]}

    del runner, model
    torch.cuda.empty_cache()
    return {"st_dsls": st_dsls, "mt_dsls": mt_dsls, "qual": qual}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v14-model", default=str(ROOT / "checkpoints/qwen3_0.6b_grpo_v14_p2a_v2"))
    ap.add_argument("--v13-model", default=str(ROOT / "checkpoints/qwen3_0.6b_grpo_v13_ood_acoustic"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-astra", action="store_true")
    ap.add_argument("--out-dir", default=str(ROOT / "checkpoints/eval_v14/showdown_v14_vs_v13"))
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    strips_dir = out_dir / "strips"
    strips_dir.mkdir(parents=True, exist_ok=True)

    conn = json.loads(CONN_PATH.read_text(encoding="utf-8"))
    u_start = get_usage_usd(conn) if not args.skip_astra else 0.0

    v8_st = {r["sample_id"]: r for r in (json.loads(l) for l in (V8_DIR / "test_single_turn.jsonl").open(encoding="utf-8") if l.strip())}
    v8_mt = {r["pair_id"]: r for r in (json.loads(l) for l in (V8_DIR / "test_multi_turn.jsonl").open(encoding="utf-8") if l.strip())}
    astra_st16 = [r for r in (json.loads(l) for l in ASTRA_ST16_CKPT.open(encoding="utf-8") if l.strip()) if r.get("task") == "single_turn"]
    astra_mt20 = [json.loads(l) for l in ASTRA_MT20_CKPT.open(encoding="utf-8") if l.strip()]

    st_items = []
    for r in astra_st16:
        sid = r["id"]; src = v8_st[sid]
        st_items.append({
            "id": sid, "instrument_family": src.get("instrument_family", "electric guitar"),
            "style_bucket": src.get("style_bucket", ""),
            "di_key": calib.select_di_key(src.get("instrument_family", "electric guitar"), src.get("style_bucket", "")),
            "user_prompt": src["user_prompt"].strip(),
            "gt_board": src["target_pedalboard_json"],
            "astra_dsl": r["final"].get("dsl") or "",
            "astra_board": _parse_dsl(r["final"].get("dsl") or ""),
        })
    mt_items = []
    for r in astra_mt20:
        pid = r["pair_id"]; src = v8_mt[pid]
        mt_items.append({
            "id": pid, "instrument_family": src.get("instrument_family", "electric guitar"),
            "style_bucket": src.get("style_bucket", ""),
            "di_key": r.get("di_key") or calib.select_di_key(src.get("instrument_family", "electric guitar"), src.get("style_bucket", "")),
            "user_followup": src["user_followup"].strip(),
            "prev_board": src["prev_pedalboard_json"],
            "prev_dsl": sp_dsl.board_json_to_sp_dsl(src["prev_pedalboard_json"], omit_defaults=True),
            "gt_board": src["updated_pedalboard_json"],
            "astra_dsl": r["final"].get("dsl") or "",
            "astra_board": _parse_dsl(r["final"].get("dsl") or ""),
        })

    cat = DenseCatalogV13(CARD_DIR_V25)
    sys_p = cat.canonical_system_prompt(max_k=8)

    print("[1/4] Generating ST-16 + MT-20 + Qual for V14 P2-A & V13 ...", flush=True)
    v14_out = _gen_for_model(args.v14_model, sys_p, st_items, mt_items, args.device)
    v13_out = _gen_for_model(args.v13_model, sys_p, st_items, mt_items, args.device)

    print("[2/4] Rendering LV2 audio + Auraloss + CLAP ...", flush=True)
    host = eng.LV2LinuxEngine(force_rebuild=False)
    from transformers import ClapModel, ClapProcessor
    proc = ClapProcessor.from_pretrained(CLAP_DIR)
    clap_m = ClapModel.from_pretrained(CLAP_DIR).to(args.device).eval()

    def _clap_sim(y1, y2, act_sec):
        a1 = calib.loudness_norm_body_mono(y1, sr=48000, act_sec=act_sec)
        a2 = calib.loudness_norm_body_mono(y2, sr=48000, act_sec=act_sec)
        with torch.no_grad():
            e1 = clap_m.get_audio_features(**{k: v.to(args.device) for k, v in proc(audio=[a1], sampling_rate=48000, return_tensors="pt", padding=True).items()})
            e2 = clap_m.get_audio_features(**{k: v.to(args.device) for k, v in proc(audio=[a2], sampling_rate=48000, return_tensors="pt", padding=True).items()})
            if hasattr(e1, "pooler_output"): e1 = e1.pooler_output
            if hasattr(e2, "pooler_output"): e2 = e2.pooler_output
            return float((torch.nn.functional.normalize(e1.float(), dim=-1) * torch.nn.functional.normalize(e2.float(), dim=-1)).sum().item())

    obj: Dict[str, Dict[str, Any]] = {}
    st_rend: Dict[str, Dict[str, Any]] = {}
    mt_rend: Dict[str, Dict[str, Any]] = {}

    for tag, d_map in [("v14", v14_out["st_dsls"]), ("v13", v13_out["st_dsls"]), ("astra", {it["id"]: it["astra_dsl"] for it in st_items})]:
        qc = bp_bad = bp_tot = ultra = 0
        mrs, mels, claps = [], [], []
        st_rend[tag] = {}
        for it in st_items:
            b = _parse_dsl(d_map[it["id"]])
            r_gt = calib.validate_and_render_calibrated(it["gt_board"], di_key=it["di_key"])
            if b:
                bad, tot = _bad_param_ratio(b, host)
                bp_bad += bad; bp_tot += tot
                if "GxUltraCab" in _board_plugins(b): ultra += 1
                rp = calib.validate_and_render_calibrated(b, di_key=it["di_key"])
            else:
                rp = {"ok": False}
            st_rend[tag][it["id"]] = rp
            if rp.get("ok") and r_gt.get("ok"):
                qc += 1
                am = al.evaluate_pair_auraloss(rp["audio"], r_gt["audio"], sr=48000, align_lufs=True, target_lufs=-18.0, device="cpu")
                mrs.append(am["mr_stft"]); mels.append(am["mel_aw"])
                claps.append(_clap_sim(rp["audio"], r_gt["audio"], rp["act_sec"]))
        obj[f"ST16_{tag}"] = {
            "qc_pct": round(100.0 * qc / len(st_items), 1),
            "bad_param_pct": round(100.0 * bp_bad / max(bp_tot, 1), 2),
            "gxultracab_n": ultra,
            "clap": round(float(np.mean(claps)), 4) if claps else None,
            "mr_stft": round(float(np.mean(mrs)), 3) if mrs else None,
            "mel_aw": round(float(np.mean(mels)), 3) if mels else None,
        }

    for tag, d_map in [("v14", v14_out["mt_dsls"]), ("v13", v13_out["mt_dsls"]), ("astra", {it["id"]: it["astra_dsl"] for it in mt_items})]:
        qc = bp_bad = bp_tot = 0
        mrs, mels, claps = [], [], []
        mt_rend[tag] = {}
        for it in mt_items:
            b = _parse_dsl(d_map[it["id"]])
            r_gt = calib.validate_and_render_calibrated(it["gt_board"], di_key=it["di_key"])
            if b:
                bad, tot = _bad_param_ratio(b, host)
                bp_bad += bad; bp_tot += tot
                rp = calib.validate_and_render_calibrated(b, di_key=it["di_key"])
            else:
                rp = {"ok": False}
            mt_rend[tag][it["id"]] = rp
            if rp.get("ok") and r_gt.get("ok"):
                qc += 1
                am = al.evaluate_pair_auraloss(rp["audio"], r_gt["audio"], sr=48000, align_lufs=True, target_lufs=-18.0, device="cpu")
                mrs.append(am["mr_stft"]); mels.append(am["mel_aw"])
                claps.append(_clap_sim(rp["audio"], r_gt["audio"], rp["act_sec"]))
        obj[f"MT20_{tag}"] = {
            "qc_pct": round(100.0 * qc / len(mt_items), 1),
            "bad_param_pct": round(100.0 * bp_bad / max(bp_tot, 1), 2),
            "clap": round(float(np.mean(claps)), 4) if claps else None,
            "mr_stft": round(float(np.mean(mrs)), 3) if mrs else None,
            "mel_aw": round(float(np.mean(mels)), 3) if mels else None,
        }

    # Compute direct V14 <-> V13 audio-to-audio parity on ST-16 & MT-20
    for kind, items, rend_d in [("ST16", st_items, st_rend), ("MT20", mt_items, mt_rend)]:
        p_claps, p_mels = [], []
        for it in items:
            r14, r13 = rend_d["v14"][it["id"]], rend_d["v13"][it["id"]]
            if r14.get("ok") and r13.get("ok"):
                am = al.evaluate_pair_auraloss(r14["audio"], r13["audio"], sr=48000, align_lufs=True, target_lufs=-18.0, device="cpu")
                p_mels.append(am["mel_aw"])
                p_claps.append(_clap_sim(r14["audio"], r13["audio"], r14["act_sec"]))
        obj[f"{kind}_v14_vs_v13_parity"] = {
            "n": len(p_claps),
            "audio_clap_sim": round(float(np.mean(p_claps)), 4) if p_claps else None,
            "audio_mel_aw": round(float(np.mean(p_mels)), 3) if p_mels else None,
        }

    # Pre-render DI dry & MT prev audio for blind-ear strips (only if Astra enabled)
    di_cache = {}
    mt_prev_rend = {}
    if not args.skip_astra:
        for dk in set([it["di_key"] for it in st_items] + [it["di_key"] for it in mt_items]):
            _, dry_lr, sr_d, act_d = calib.get_calibrated_engine_and_di(dk)
            di_cache[dk] = (dry_lr.astype(np.float32), sr_d, act_d)
        mt_prev_rend = {it["id"]: calib.validate_and_render_calibrated(it["prev_board"], di_key=it["di_key"]) for it in mt_items}

    matchups_res: Dict[str, Any] = {}
    if not args.skip_astra:
        print("[3/4] Running Bidirectional Debiased Blind-Ear Showdown (V14 vs V13 & V14 vs Astra) ...", flush=True)

        def _run_st_matchup(mkey: str, left_tag: str, right_tag: str):
            jobs = []
            for it in st_items:
                sid = it["id"]
                rl, rr = st_rend[left_tag][sid], st_rend[right_tag][sid]
                if not (rl.get("ok") and rr.get("ok")):
                    continue
                y_dry, sr, act_sec = di_cache[it["di_key"]]
                mp3_lr = strips_dir / f"{mkey}__{sid}__LR.mp3"
                mp3_rl = strips_dir / f"{mkey}__{sid}__RL.mp3"
                make_blind_3seg_strip_mp3(y_dry, rl["audio"], rr["audio"], sr, act_sec, mp3_lr)
                make_blind_3seg_strip_mp3(y_dry, rr["audio"], rl["audio"], sr, act_sec, mp3_rl)
                jobs.append((sid, it, mp3_lr, mp3_rl))

            def _do_one(j):
                sid, it, lr_p, rl_p = j
                r_lr = call_astra_st_pairwise_judge(conn, it["instrument_family"], it["user_prompt"], lr_p, f"{mkey}_{sid}_LR")
                r_rl = call_astra_st_pairwise_judge(conn, it["instrument_family"], it["user_prompt"], rl_p, f"{mkey}_{sid}_RL")
                return {"id": sid, "lr": r_lr, "rl": r_rl}

            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                rows = list(ex.map(_do_one, jobs))
            agg = _aggregate_matchup(rows, left_tag, right_tag, is_mt=False)
            matchups_res[mkey] = agg
            print(f"  [{mkey}] {agg}", flush=True)

        def _run_mt_matchup(mkey: str, left_tag: str, right_tag: str):
            jobs = []
            for it in mt_items:
                pid = it["id"]
                rp0 = mt_prev_rend[pid]
                rl, rr = mt_rend[left_tag][pid], mt_rend[right_tag][pid]
                if not (rp0.get("ok") and rl.get("ok") and rr.get("ok")):
                    continue
                mp3_lr = strips_dir / f"{mkey}__{pid}__LR.mp3"
                mp3_rl = strips_dir / f"{mkey}__{pid}__RL.mp3"
                make_blind_3seg_strip_mp3(rp0["audio"], rl["audio"], rr["audio"], rp0["sr"], rp0["act_sec"], mp3_lr)
                make_blind_3seg_strip_mp3(rp0["audio"], rr["audio"], rl["audio"], rp0["sr"], rp0["act_sec"], mp3_rl)
                jobs.append((pid, it, mp3_lr, mp3_rl))

            def _do_one(j):
                pid, it, lr_p, rl_p = j
                r_lr = call_astra_pairwise_judge(conn, it["instrument_family"], it["user_followup"], lr_p, f"{mkey}_{pid}_LR")
                r_rl = call_astra_pairwise_judge(conn, it["instrument_family"], it["user_followup"], rl_p, f"{mkey}_{pid}_RL")
                return {"id": pid, "lr": r_lr, "rl": r_rl}

            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                rows = list(ex.map(_do_one, jobs))
            agg = _aggregate_matchup(rows, left_tag, right_tag, is_mt=True)
            matchups_res[mkey] = agg
            print(f"  [{mkey}] {agg}", flush=True)

        _run_st_matchup("ST16__v14_vs_v13", "v14", "v13")
        _run_st_matchup("ST16__v14_vs_astra", "v14", "astra")
        _run_mt_matchup("MT20__v14_vs_v13", "v14", "v13")
        _run_mt_matchup("MT20__v14_vs_astra", "v14", "astra")

    u_end = get_usage_usd(conn) if not args.skip_astra else 0.0
    summary = {
        "v14_model": args.v14_model,
        "v13_model": args.v13_model,
        "elapsed_s": round(time.time() - t0, 1),
        "astra_usd_spent": round((u_end - u_start), 3) if (u_end and u_start) else 0.0,
        "objective": obj,
        "matchups": matchups_res,
        "qual_v14": v14_out["qual"],
        "qual_v13": v13_out["qual"],
    }
    out_p = out_dir / "v14_vs_v13_showdown_summary.json"
    out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== OBJECTIVE PARITY ===", flush=True)
    print(json.dumps(obj, ensure_ascii=False, indent=2), flush=True)
    print("\n=== QUALITATIVE V14 vs V13 ===", flush=True)
    for qid, _, qp in QUAL_PROMPTS:
        print(f"  [{qid}] {qp}", flush=True)
        print(f"    V13: {v13_out['qual'][qid]['dsl'].replace(chr(10), ' | ')}", flush=True)
        print(f"    V14: {v14_out['qual'][qid]['dsl'].replace(chr(10), ' | ')}", flush=True)
    print(f"\nDONE! Saved -> {out_p} | spent=${summary['astra_usd_spent']:.3f}", flush=True)


if __name__ == "__main__":
    main()
