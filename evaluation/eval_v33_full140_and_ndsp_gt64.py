#!/usr/bin/env python3
"""Unified Evaluator for Full-140 In-Domain (`Seen-140`) & Unseen Commercial Hardware (`NDSP-Original-GT-64`).

Two clean modes:
  1. `--mode seen140`:
       - Evaluates on strict zero-prompt-overlap `Seen-140` (`test_st_seen140.jsonl`, n=120;
         `test_mt_seen140.jsonl`, n=120) with Full-140 `cards_v3_3_140` (121 LV2 + 19 AIDA-X).
       - Reports overall + exact breakdown into `LV2` vs `AIDA-X 19-Amp`:
         `Exec%`, `BadP%`, `CLAP-A2A (Δ vs Dry/Prev)`, `MR-STFT`, `Mel-AW`, and MT `Untouched%`.
  2. `--mode ndsp_gt64`:
       - Evaluates ZERO-SHOT on `NDSP_Original_GT_64` (`dataset/unseen_benchmarks/ndsp_original_gt_64.json`,
         100% original user-created chains across all 8 suites, zero `.xml` reads) using `cards_ndsp113_v3_2`
         (or `_cal`), rendering every predicted chain live at 48 kHz via the Windows NDSP Render Bridge
         (`http://127.0.0.1:18765/render_batch`)!
       - Reports BOTH full 64 AND `Strict Novel-Archetype` subset (`has_novel_archetype=True`):
         `Exec%`, `BadP%`, `Franken%`, `DryObey%`, `uniq_ndsp`, `suites/8`,
         `CLAP-A2A (Δ vs Dry)`, `MR-STFT`, `Mel-AW`, AND `CLAP-A2T (Δ vs Dry)`!
       - Supports local Qwen3 checkpoints (Free + Trie) AND Frontier API baselines (`--api-baseline astra|deepseek`).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, ClapModel, ClapProcessor

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline", ROOT / "evaluation"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_level_calib as calib  # type: ignore
import auraloss_full as al  # type: ignore
import lv2_engine_linux as eng  # type: ignore
import sp_dsl  # type: ignore
from dense_catalog_v13 import DenseCatalogV13  # type: ignore
from eval_ndsp113_realhw_gpu import (  # type: ignore
    API_SYNTAX_ADDON,
    build_realhw_profiles_and_suites,
    call_openai_compat_api,
)
from eval_unseen_benchmarks import (  # type: ignore
    CLAP_DIR,
    _board_to_dsl,
    _build_universal_ndsp_prompt,
    _init_lv2_worker,
    _render_lv2_pair,
)
from ndsp_remote_client import NDSPRemoteClient  # type: ignore
from shared_prefix_qwen3 import StaticPrefixGenerator  # type: ignore
from sp_dsl_trie import SPDSLTrieIndex  # type: ignore

DRY_DIR = ROOT / "checkpoints/eval_ndsp113/dry_di_wavs"
SEEN140_DIR = ROOT / "dataset/seen140_test_v33"
NDSP_GT64_JSON = ROOT / "dataset/unseen_benchmarks/ndsp_original_gt_64.json"


def _load_mono_48k(p: Path) -> Tuple[np.ndarray, np.ndarray, int]:
    arr, sr = sf.read(str(p), dtype="float32")
    lr = np.stack([arr, arr], axis=0) if arr.ndim == 1 else arr.T
    mono = (0.5 * (lr[0] + lr[1])).astype(np.float32)
    return lr, mono, int(sr)


@torch.no_grad()
def _clap_audio_embs(clap_proc: ClapProcessor, clap_m: ClapModel, monos: List[np.ndarray], device: str, bs: int = 16) -> np.ndarray:
    out = []
    for i in range(0, len(monos), bs):
        batch = monos[i : i + bs]
        inp = clap_proc(audio=batch, sampling_rate=48000, return_tensors="pt", padding=True).to(device)
        e = clap_m.get_audio_features(**inp)
        if not isinstance(e, torch.Tensor):
            e = getattr(e, "pooler_output", None)
            if e is None:
                e = e[0]
        e = torch.nn.functional.normalize(e.float(), dim=-1)
        out.append(e.cpu().numpy())
    return np.concatenate(out, axis=0) if out else np.zeros((0, 512), dtype=np.float32)


@torch.no_grad()
def _clap_text_embs(clap_proc: ClapProcessor, clap_m: ClapModel, texts: List[str], device: str, bs: int = 32) -> np.ndarray:
    out = []
    for i in range(0, len(texts), bs):
        inp = clap_proc(text=texts[i : i + bs], return_tensors="pt", padding=True, truncation=True).to(device)
        e = clap_m.get_text_features(**inp)
        if not isinstance(e, torch.Tensor):
            e = getattr(e, "pooler_output", None)
            if e is None:
                e = e[0]
        e = torch.nn.functional.normalize(e.float(), dim=-1)
        out.append(e.cpu().numpy())
    return np.concatenate(out, axis=0) if out else np.zeros((0, 512), dtype=np.float32)


def _gen_hf(
    gen: StaticPrefixGenerator,
    trie: Optional[SPDSLTrieIndex],
    prompts: List[str],
    max_new: int = 1408,
) -> List[str]:
    outs = []
    for p in prompts:
        res = gen.generate_greedy(
            [{"role": "user", "content": p}],
            max_new_tokens=max_new,
            trie_index=trie,
        )
        outs.append(res[0] if isinstance(res, tuple) else str(res))
    return outs


def run_seen140(args: argparse.Namespace) -> None:
    t0 = time.time()
    cat = DenseCatalogV13(args.lv2_card_dir)
    sys_p = cat.build_system_prompt(include_l0=(not args.no_l0), max_k=8)
    if args.raw_schema:
        from ablation_prompt_utils import apply_raw_schema_prompt  # type: ignore
        sys_p = apply_raw_schema_prompt(sys_p)
    if args.no_cot:
        from ablation_prompt_utils import apply_no_cot_prompt  # type: ignore
        sys_p = apply_no_cot_prompt(sys_p)
    allowed = list(cat.canonical_names)
    pp_all = {p["name"]: [k["symbol"] for k in (p.get("knobs") or [])] for p in cat.profiles}

    st_rows = [json.loads(l) for l in (SEEN140_DIR / "test_st_seen140.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    mt_rows = [json.loads(l) for l in (SEEN140_DIR / "test_mt_seen140.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(args.device).eval()
    gen = StaticPrefixGenerator(model, tok, sys_p, offload_base_cache=False)
    trie = SPDSLTrieIndex(tok, plugin_params_override=pp_all, constrain_params=True) if args.with_trie else None

    st_prompts = [r["prompt"] for r in st_rows]
    mt_prompts = [f"当前效果器链：\n```dsl\n{_board_to_dsl(r['prev_board'])}\n```\n\n修改需求：{r['prompt']}" for r in mt_rows]

    print(f"[Seen-140] Generating ST ({len(st_rows)}) + MT ({len(mt_rows)}) for {args.tag}...", flush=True)
    modes: List[Tuple[str, Optional[SPDSLTrieIndex]]] = [("free", None)]
    if trie is not None:
        modes.append(("trie", trie))

    preds_map: Dict[str, List[str]] = {}
    for mname, tr in modes:
        preds_map[f"ST_seen140_{mname}"] = _gen_hf(gen, tr, st_prompts, max_new=1408)
        preds_map[f"MT_seen140_{mname}"] = _gen_hf(gen, tr, mt_prompts, max_new=1280)

    del gen, model
    torch.cuda.empty_cache()

    clap_proc = ClapProcessor.from_pretrained(CLAP_DIR)
    clap_m = ClapModel.from_pretrained(CLAP_DIR).to(args.device).eval()

    def _eval_split(name: str, rows: List[Dict[str, Any]], preds: List[str], is_mt: bool) -> Dict[str, Any]:
        tasks = [
            {
                "inst": "electric bass" if r.get("instrument") == "bass" else "electric guitar",
                "allowed": allowed,
                "raw_text": pr,
                "gt_board": r["tgt_board"] if is_mt else r["board"],
                "prev_board": r.get("prev_board") if is_mt else None,
            }
            for r, pr in zip(rows, preds)
        ]
        with ProcessPoolExecutor(max_workers=12, initializer=_init_lv2_worker) as pool:
            res = list(pool.map(_render_lv2_pair, tasks))

        def _agg(idxs: List[int]) -> Dict[str, Any]:
            n = len(idxs)
            ok_idxs = [i for i in idxs if res[i].get("ok")]
            bad_p = sum(1 for i in ok_idxs if res[i].get("bad_param"))
            errs = Counter(res[i].get("err", "fail") for i in idxs if not res[i].get("ok"))
            if not ok_idxs:
                return {"n": n, "exec_pct": 0.0, "errs": dict(errs)}
            e_out = _clap_audio_embs(clap_proc, clap_m, [res[i]["mono_out"] for i in ok_idxs], args.device)
            e_gt = _clap_audio_embs(clap_proc, clap_m, [res[i]["mono_gt"] for i in ok_idxs], args.device)
            e_anc = _clap_audio_embs(clap_proc, clap_m, [res[i]["mono_anc"] for i in ok_idxs], args.device)
            c_out = np.sum(e_out * e_gt, axis=-1)
            c_anc = np.sum(e_anc * e_gt, axis=-1)
            return {
                "n": n,
                "n_ok": len(ok_idxs),
                "exec_pct": round(100.0 * len(ok_idxs) / max(1, n), 1),
                "bad_param_board_pct": round(100.0 * bad_p / max(1, len(ok_idxs)), 1),
                "clap_a2a": round(float(np.mean(c_out)), 4),
                "clap_a2a_delta": round(float(np.mean(c_out - c_anc)), 4),
                "mr_stft": round(float(np.mean([res[i]["mr_stft"] for i in ok_idxs])), 3),
                "mel_aw": round(float(np.mean([res[i]["mel_aw"] for i in ok_idxs])), 3),
                "errs": dict(errs.most_common(4)),
            }

        all_i = list(range(len(rows)))
        aida_i = [i for i, r in enumerate(rows) if r.get("is_aidax")]
        lv2_i = [i for i, r in enumerate(rows) if not r.get("is_aidax")]
        agg_all = _agg(all_i)
        agg_aida = _agg(aida_i)
        agg_lv2 = _agg(lv2_i)
        print(
            f"  [{name:16s}] ALL: Exec={agg_all['exec_pct']:5.1f}% CLAP={agg_all.get('clap_a2a',0):.4f}(Δ{agg_all.get('clap_a2a_delta',0):+.4f}) STFT={agg_all.get('mr_stft',0):.3f} | "
            f"AIDA19: Exec={agg_aida['exec_pct']:5.1f}% CLAP={agg_aida.get('clap_a2a',0):.4f} STFT={agg_aida.get('mr_stft',0):.3f} | "
            f"LV2: Exec={agg_lv2['exec_pct']:5.1f}% CLAP={agg_lv2.get('clap_a2a',0):.4f} STFT={agg_lv2.get('mr_stft',0):.3f}",
            flush=True,
        )
        return {"all": agg_all, "aidax19": agg_aida, "lv2": agg_lv2}

    report = {"tag": args.tag, "model": args.model, "card_dir": str(args.lv2_card_dir), "splits": {}}
    for mname, _ in modes:
        report["splits"][f"ST_seen140_{mname}"] = _eval_split(f"ST_seen140_{mname}", st_rows, preds_map[f"ST_seen140_{mname}"], False)
        report["splits"][f"MT_seen140_{mname}"] = _eval_split(f"MT_seen140_{mname}", mt_rows, preds_map[f"MT_seen140_{mname}"], True)
    report["elapsed_s"] = round(time.time() - t0, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DONE Seen-140 eval ({args.tag}) in {report['elapsed_s']}s -> {args.out}", flush=True)


def run_ndsp_gt64(args: argparse.Namespace) -> None:
    t0 = time.time()
    gt_data = json.loads(NDSP_GT64_JSON.read_text(encoding="utf-8"))
    cases = gt_data["cases"]
    gt_wav_dir = Path(gt_data["wav_dir"])

    hw_profs, _, _ = build_realhw_profiles_and_suites(args.ndsp_card_dir)
    sys_p, pp_all = _build_universal_ndsp_prompt(hw_profs, include_l0=(not args.no_l0), max_k=8, compact_cabs=True)
    if args.raw_schema:
        from ablation_prompt_utils import apply_raw_schema_prompt  # type: ignore
        sys_p = apply_raw_schema_prompt(sys_p)
    if args.no_cot:
        from ablation_prompt_utils import apply_no_cot_prompt  # type: ignore
        sys_p = apply_no_cot_prompt(sys_p)
    prompts = [c["prompt_zh"] for c in cases]

    preds_by_mode: Dict[str, List[str]] = {}
    if args.api_baseline:
        api_sys = sys_p + "\n\n" + API_SYNTAX_ADDON
        if args.api_baseline == "astra":
            conn = json.loads((ROOT / ".astra_channel_conn.json").read_text(encoding="utf-8"))
            api_model = "gpt-6.3-astra"
            max_tok = 1600
        elif args.api_baseline == "deepseek":
            conn = json.loads((ROOT / ".deepseek_channel_conn.json").read_text(encoding="utf-8"))
            api_model = "deepseek-v4.1-flash"
            max_tok = 4096
        else:
            raise ValueError(args.api_baseline)
        print(f"[NDSP-GT-64] Running API baseline {args.tag} ({api_model}) on {len(cases)} prompts...", flush=True)
        def _call_i(q: str) -> str:
            r = call_openai_compat_api(conn, api_model, api_sys, q, max_tokens=max_tok)
            if isinstance(r, dict):
                return str(r.get("raw_text") or r.get("text") or r.get("content") or "")
            return str(r or "")
        with ThreadPoolExecutor(max_workers=8) as ex:
            preds_by_mode["GT64_api"] = list(ex.map(_call_i, prompts))
    else:
        tok = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(args.device).eval()
        gen = StaticPrefixGenerator(model, tok, sys_p, offload_base_cache=False)
        trie = SPDSLTrieIndex(tok, plugin_params_override=pp_all, constrain_params=True) if args.with_trie else None
        print(f"[NDSP-GT-64] Running HF model {args.tag} on {len(cases)} prompts (with_trie={args.with_trie})...", flush=True)
        preds_by_mode["GT64_free"] = _gen_hf(gen, None, prompts, max_new=1408)
        if trie is not None:
            preds_by_mode["GT64_trie"] = _gen_hf(gen, trie, prompts, max_new=1408)
        del gen, model
        torch.cuda.empty_cache()

    # Render all predictions live via Windows NDSP Render Bridge
    cli = NDSPRemoteClient()
    wav_out_root = args.out.parent / f"ndsp_gt64_wavs_{args.tag}"
    wav_out_root.mkdir(parents=True, exist_ok=True)

    # Preload GT WAVs + Dry DI WAVs + CLAP
    gt_lrs: Dict[str, np.ndarray] = {}
    gt_monos: Dict[str, np.ndarray] = {}
    dry_monos: Dict[str, np.ndarray] = {}
    for c in cases:
        lr, m, _ = _load_mono_48k(gt_wav_dir / c["gt_wav"])
        gt_lrs[c["id"]] = lr
        gt_monos[c["id"]] = m
        dk = c["di"]
        if dk not in dry_monos:
            _, dm, _ = _load_mono_48k(DRY_DIR / f"{dk}.wav")
            dry_monos[dk] = dm

    clap_proc = ClapProcessor.from_pretrained(CLAP_DIR)
    clap_m = ClapModel.from_pretrained(CLAP_DIR).to(args.device).eval()
    txt_embs = _clap_text_embs(clap_proc, clap_m, [c["clap_en"] for c in cases], args.device)
    gt_embs = _clap_audio_embs(clap_proc, clap_m, [gt_monos[c["id"]] for c in cases], args.device)
    dry_embs_map = {
        dk: _clap_audio_embs(clap_proc, clap_m, [dm], args.device)[0]
        for dk, dm in dry_monos.items()
    }

    report: Dict[str, Any] = {
        "tag": args.tag,
        "model": args.api_baseline or args.model,
        "ndsp_card_dir": str(args.ndsp_card_dir),
        "n": len(cases),
        "modes": {},
    }

    for mode_k, preds in preds_by_mode.items():
        items = [
            {"id": c["id"], "di_key": c["di"], "raw_text": pr}
            for c, pr in zip(cases, preds)
        ]
        m_wav_dir = wav_out_root / mode_k
        renders = cli.render_batch(items, save_wav_dir=m_wav_dir, prefix=f"{args.tag}__{mode_k}", chunk_size=8, timeout=600.0)
        ren_by_id = {r["id"]: r for r in renders}

        # Compute per-case metrics
        ok_flags = []
        used_plgs: Counter = Counter()
        used_suites: Counter = Counter()
        franken = 0
        bad_p = tot_p = 0
        dry_tot = dry_ok = 0
        stfts: Dict[str, float] = {}
        mels: Dict[str, float] = {}
        pred_monos: Dict[str, np.ndarray] = {}

        for c, pr in zip(cases, preds):
            cid = c["id"]
            r = ren_by_id[cid]
            board, _ = sp_dsl.extract_board_from_text(pr, allow_json_fallback=False)
            if board and board.get("blocks"):
                for b in board["blocks"]:
                    used_plgs[str(b.get("plugin", "")).strip()] += 1
                if c.get("is_dry_strict"):
                    dry_tot += 1
                    slots = {hw_profs[b["plugin"]]["slot"] for b in board["blocks"] if b["plugin"] in hw_profs}
                    if "reverb" not in slots:
                        dry_ok += 1
            bad_p += int(r.get("bad_params") or 0)
            tot_p += int(r.get("tot_params") or 0)
            for s in r.get("suites") or []:
                used_suites[s] += 1
            if r.get("is_franken"):
                franken += 1
            if r.get("ok") and r.get("wav"):
                ok_flags.append(True)
                p_lr, p_m, sr = _load_mono_48k(m_wav_dir / r["wav"])
                pred_monos[cid] = p_m
                am = al.evaluate_pair_auraloss(p_lr, gt_lrs[cid], sr=sr, align_lufs=True, target_lufs=-18.0, device="cpu")
                stfts[cid] = float(am["mr_stft"])
                mels[cid] = float(am["mel_aw"])
            else:
                ok_flags.append(False)

        ok_idxs = [i for i, f in enumerate(ok_flags) if f]
        p_embs = _clap_audio_embs(clap_proc, clap_m, [pred_monos[cases[i]["id"]] for i in ok_idxs], args.device) if ok_idxs else np.zeros((0, 512))
        emb_by_i = {idx: p_embs[j] for j, idx in enumerate(ok_idxs)}

        def _agg_sub(idxs: List[int]) -> Dict[str, Any]:
            sub_ok = [i for i in idxs if i in emb_by_i]
            if not sub_ok:
                return {"n": len(idxs), "exec_pct": 0.0}
            a2a = [float(np.dot(emb_by_i[i], gt_embs[i])) for i in sub_ok]
            a2a_dry = [float(np.dot(dry_embs_map[cases[i]["di"]], gt_embs[i])) for i in sub_ok]
            a2t = [float(np.dot(emb_by_i[i], txt_embs[i])) for i in sub_ok]
            a2t_dry = [float(np.dot(dry_embs_map[cases[i]["di"]], txt_embs[i])) for i in sub_ok]
            return {
                "n": len(idxs),
                "n_ok": len(sub_ok),
                "exec_pct": round(100.0 * len(sub_ok) / max(1, len(idxs)), 1),
                "clap_a2a": round(float(np.mean(a2a)), 4),
                "clap_a2a_delta": round(float(np.mean(np.array(a2a) - np.array(a2a_dry))), 4),
                "mr_stft": round(float(np.mean([stfts[cases[i]["id"]] for i in sub_ok])), 3),
                "mel_aw": round(float(np.mean([mels[cases[i]["id"]] for i in sub_ok])), 3),
                "clap_a2t": round(float(np.mean(a2t)), 4),
                "clap_a2t_delta": round(float(np.mean(np.array(a2t) - np.array(a2t_dry))), 4),
            }

        all_agg = _agg_sub(list(range(len(cases))))
        nov_agg = _agg_sub([i for i, c in enumerate(cases) if c.get("has_novel_archetype")])
        all_agg.update({
            "bad_param_pct": round(100.0 * bad_p / max(1, tot_p), 2),
            "franken_pct": round(100.0 * franken / max(1, len(ok_idxs)), 1),
            "dry_obey_pct": round(100.0 * dry_ok / max(1, dry_tot), 1) if dry_tot else None,
            "uniq_ndsp": len(used_plgs),
            "suites_used": len(used_suites),
            "top6": used_plgs.most_common(6),
            "novel_archetype_subset": nov_agg,
        })
        report["modes"][mode_k] = all_agg
        print(
            f"  [{args.tag:20s} | {mode_k:10s}] Exec={all_agg['exec_pct']:5.1f}% | BadP={all_agg['bad_param_pct']:4.2f}% | "
            f"CLAP-A2A={all_agg.get('clap_a2a',0):.4f}(Δ{all_agg.get('clap_a2a_delta',0):+.4f}) | "
            f"STFT={all_agg.get('mr_stft',0):.3f} | Mel={all_agg.get('mel_aw',0):.3f} | "
            f"A2T={all_agg.get('clap_a2t',0):.4f} | Dry={all_agg['dry_obey_pct']}% | uniq={all_agg['uniq_ndsp']}/113 ({all_agg['suites_used']}/8) | "
            f"NovelArch A2A={nov_agg.get('clap_a2a',0):.4f} STFT={nov_agg.get('mr_stft',0):.3f}",
            flush=True,
        )

    report["elapsed_s"] = round(time.time() - t0, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DONE NDSP-GT-64 eval ({args.tag}) in {report['elapsed_s']}s -> {args.out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["seen140", "ndsp_gt64"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--api-baseline", choices=["astra", "deepseek"], default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--lv2-card-dir", type=Path, default=ROOT / "card_pipeline/out/cards_v3_3_140")
    ap.add_argument("--ndsp-card-dir", type=Path, default=ROOT / "card_pipeline/out/cards_ndsp113_v3_2_cal")
    ap.add_argument("--with-trie", action="store_true")
    ap.add_argument("--raw-schema", action="store_true", help="Strip psychoacoustic card semantics (raw schema ablation)")
    ap.add_argument("--no-l0", action="store_true", help="Disable L0 hardware prototype tags in cards")
    ap.add_argument("--no-cot", action="store_true", help="Use direct-DSL no-CoT system prompt")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.mode == "seen140":
        run_seen140(args)
    else:
        run_ndsp_gt64(args)


if __name__ == "__main__":
    main()
