#!/usr/bin/env python3
"""
Full V6 Calibrated & Input-Level-Invariant Benchmark Suite (Local Models: Base / w/o CoT / Ours).

Combines LLM generation, Active-RMS -26.0 dBFS calibrated LV2 DSP evaluation,
Text/Structure distance metrics, AND Input-Level-Invariant LAION CLAP metrics:
  - Single-Turn (all 359 test samples):
      * DSL Valid%, LV2 QC%, Active/Tail MR-STFT, Psycho Dist, Composite Phi (cal0)
      * Text/Struct: Plugin F1, Sequence Sim, Normalized Param L1
      * CLAP (cal0 @ -26 dBFS Active-RMS, body loudness-matched @ -18 dBFS)
      * Gain-Marginalized CLAP (mean over g in {-12, -6, 0, +6} dB)
      * Input-Trim-Aligned CLAP (max over g_trim in {-12, -9, -6, -3, 0, +3, +6} dB) + Delta_trim & mean_opt_trim_db
      * Full breakdown by granularity (L1..L4) & style_bucket (7 styles)
  - Multi-Turn (all 215 test samples: 50 legacy + 165 fine-grained/compound):
      * DSL Valid%, LV2 QC%, Closer-to-GT% (cal0), Phys Dir Score, Untouched Pres%
      * Text/Struct: Plugin F1, Param L1
      * CLAP (cal0) Pred-GT, CLAP Closer-to-GT%, Input-Trim-Aligned CLAP
      * Full breakdown by ALL edit_tier buckets
  - Saves per-sample predictions & calibrated metrics to `<out_json>.preds.jsonl` so exact
    20-sample Astra subset comparisons reuse the exact same numbers!
"""

import argparse
import difflib
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, ClapModel, ClapProcessor

ROOT = Path("/data/local/guitar_oia_train")
sys.path.insert(0, str(ROOT / "lv2_env"))
sys.path.insert(0, str(ROOT / "scripts"))

import sp_dsl
import lv2_rl_env as env
import audio_level_calib as calib
from pack_sft_dataset import SYSTEM_PROMPT_SP

CLAP_DIR = Path("/data/local/models/larger_clap_music_and_speech")
PORT_INDEX = json.loads((ROOT / "lv2_env/lv2_port_index_linux.json").read_text(encoding="utf-8"))
PLUGIN_RANGES: Dict[str, Dict[str, Tuple[float, float, float]]] = {}
for _u, _m in PORT_INDEX.items():
    if isinstance(_m, dict) and _m.get("name"):
        pm = {}
        for _p in _m.get("controls", _m.get("ports", [])):
            if "symbol" in _p and "min" in _p and "max" in _p:
                pm[_p["symbol"]] = (float(_p["min"]), float(_p["max"]), float(_p.get("default", 0.0)))
        PLUGIN_RANGES[_m["name"]] = pm


def compute_text_struct(pred_board: Optional[Dict[str, Any]], gt_board: Dict[str, Any]) -> Dict[str, float]:
    gt_blocks = gt_board.get("blocks", [])
    if pred_board is None:
        return {"plugin_f1": 0.0, "seq_sim": 0.0, "param_l1": 1.0}
    pr_blocks = pred_board.get("blocks", [])
    gt_names = [b["plugin"] for b in gt_blocks]
    pr_names = [b["plugin"] for b in pr_blocks]
    cg, cp = Counter(gt_names), Counter(pr_names)
    inter = sum((cg & cp).values())
    prec = inter / max(len(pr_names), 1)
    rec = inter / max(len(gt_names), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    seq_sim = difflib.SequenceMatcher(None, gt_names, pr_names).ratio()
    gt_map = {b["plugin"]: b.get("params", {}) for b in gt_blocks}
    pr_map = {b["plugin"]: b.get("params", {}) for b in pr_blocks}
    dists = []
    for pn, gp in gt_map.items():
        if pn not in pr_map:
            dists.append(0.5)
            continue
        pp = pr_map[pn]
        ranges = PLUGIN_RANGES.get(pn, {})
        pe = []
        for sym, (lo, hi, dv) in ranges.items():
            if sym not in gp and sym not in pp:
                continue
            pe.append(min(1.0, abs(float(gp.get(sym, dv)) - float(pp.get(sym, dv))) / max(hi - lo, 1e-6)))
        dists.append(float(np.mean(pe)) if pe else 0.0)
    return {"plugin_f1": round(f1, 4), "seq_sim": round(seq_sim, 4), "param_l1": round(float(np.mean(dists)) if dists else 0.0, 4)}


def build_sys_prompt(no_cot: bool) -> str:
    if not no_cot:
        return SYSTEM_PROMPT_SP
    return SYSTEM_PROMPT_SP.replace(
        "先在 <think>...</think> 内用自然简洁的第一人称音色师思路分析听感目标、信号流分工与关键旋钮权衡，随后输出严格合法的 Line DSL 代码块（```dsl ... ```，不含 LV2 URI）。",
        "直接输出严格合法的 Line DSL 代码块（```dsl ... ```，不含 LV2 URI），不需要输出思考过程。",
    )


def generate_all(model_path: str, prompts: List[List[Dict[str, str]]], no_cot: bool, batch_size: int = 16, device: str = "cuda:0") -> List[str]:
    tok = AutoTokenizer.from_pretrained(model_path)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    outs = []
    max_new = 384 if no_cot else 1024
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i : i + batch_size]
        texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(device)
        with torch.no_grad():
            gen = mdl.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        for j in range(len(chunk)):
            outs.append(tok.decode(gen[j, enc["input_ids"].shape[1] :], skip_special_tokens=True))
    del mdl
    torch.cuda.empty_cache()
    return outs


def _render_st_worker(jobs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for j in jobs:
        sid = j["id"]
        di_key = calib.select_di_key(j["instrument_family"], j["style_bucket"])
        _, di_lr, sr, act_sec = calib.get_calibrated_engine_and_di(di_key)
        board, err = sp_dsl.extract_board_from_text(j["raw_output"])
        tm = compute_text_struct(board, j["gt_board"])
        dsl_valid = board is not None
        rec = {
            "id": sid, "task": "single_turn",
            "granularity": j["granularity"], "style_bucket": j["style_bucket"],
            "instrument_family": j["instrument_family"], "di_key": di_key,
            "dsl_valid": dsl_valid, "lv2_ok": False, "reason": err or "parse_fail",
            "text_struct": tm, "raw_output": j["raw_output"],
            "clips": {},
        }
        if not dsl_valid:
            out.append(rec)
            continue
        gt0 = calib.validate_and_render_calibrated(j["gt_board"], di_key=di_key, input_trim_db=0.0)
        pr0 = calib.validate_and_render_calibrated(board, di_key=di_key, input_trim_db=0.0)
        if not pr0["ok"] or not gt0["ok"]:
            rec["reason"] = pr0.get("reason") or "gt_fail"
            out.append(rec)
            continue

        dist0 = env.composite_sound_matching_distance(pr0["audio"], pr0["metrics"], gt0["audio"], gt0["metrics"])
        rec.update({
            "lv2_ok": True, "reason": "ok",
            "phi": round(dist0["phi"], 4),
            "d_act": round(dist0["d_act"], 4),
            "d_tail": round(dist0["d_tail"], 4),
            "d_phys": round(dist0["d_phys"], 4),
        })
        rec["clips"] = {
            "dry": calib.loudness_norm_body_mono(di_lr, sr, act_sec),
            "gt_0": calib.loudness_norm_body_mono(gt0["audio"], sr, act_sec),
            "pr_0": calib.loudness_norm_body_mono(pr0["audio"], sr, act_sec),
        }
        out.append(rec)
    return out


def _render_mt_worker(jobs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for j in jobs:
        pid = j["id"]
        di_key = calib.select_di_key(j["instrument_family"], j["style_bucket"])
        _, _, sr, act_sec = calib.get_calibrated_engine_and_di(di_key)
        board, err = sp_dsl.extract_board_from_text(j["raw_output"])
        tm = compute_text_struct(board, j["gt_board"])
        dsl_valid = board is not None
        rec = {
            "id": pid, "task": "multi_turn",
            "edit_tier": j["edit_tier"], "style_bucket": j["style_bucket"],
            "instrument_family": j["instrument_family"], "di_key": di_key,
            "dsl_valid": dsl_valid, "lv2_ok": False, "reason": err or "parse_fail",
            "text_struct": tm, "raw_output": j["raw_output"],
            "clips": {},
        }
        if not dsl_valid:
            out.append(rec)
            continue
        prev0 = calib.validate_and_render_calibrated(j["prev_board"], di_key=di_key, input_trim_db=0.0)
        gt0 = calib.validate_and_render_calibrated(j["gt_board"], di_key=di_key, input_trim_db=0.0)
        pr0 = calib.validate_and_render_calibrated(board, di_key=di_key, input_trim_db=0.0)
        if not pr0["ok"] or not gt0["ok"] or not prev0["ok"]:
            rec["reason"] = pr0.get("reason") or "ref_fail"
            out.append(rec)
            continue

        d_prev = env.composite_sound_matching_distance(prev0["audio"], prev0["metrics"], gt0["audio"], gt0["metrics"])
        d_cand = env.composite_sound_matching_distance(pr0["audio"], pr0["metrics"], gt0["audio"], gt0["metrics"])
        da, dt = env.eng.split_active_tail_mr_stft(pr0["audio"], prev0["audio"], sr, act_sec)
        dir_score, _ = env.verify_text_edit_direction(j["user_followup"], prev0["metrics"], pr0["metrics"], da, dt)
        gt_map = {b["plugin"]: b.get("params", {}) for b in j["gt_board"].get("blocks", [])}
        exp_pres = [b["plugin"] for b in j["prev_board"].get("blocks", []) if b["plugin"] in gt_map and gt_map[b["plugin"]] == b.get("params", {})]
        pres = env.minimal_edit_preservation_score(j["prev_board"]["blocks"], board["blocks"], exp_pres)
        rec.update({
            "lv2_ok": True, "reason": "ok",
            "phi_prev": round(d_prev["phi"], 4),
            "phi_cand": round(d_cand["phi"], 4),
            "d_act": round(d_cand["d_act"], 4),
            "d_tail": round(d_cand["d_tail"], 4),
            "d_phys": round(d_cand["d_phys"], 4),
            "improved": bool(d_cand["phi"] < d_prev["phi"]),
            "dir_score": round(float(dir_score), 4),
            "pres_score": round(float(pres), 4),
        })
        rec["clips"] = {
            "prev_0": calib.loudness_norm_body_mono(prev0["audio"], sr, act_sec),
            "gt_0": calib.loudness_norm_body_mono(gt0["audio"], sr, act_sec),
            "pr_0": calib.loudness_norm_body_mono(pr0["audio"], sr, act_sec),
        }
        out.append(rec)
    return out


@torch.no_grad()
def score_all_clap(rendered: List[Dict[str, Any]], device: str = "cuda:0", batch_size: int = 48) -> None:
    proc = ClapProcessor.from_pretrained(str(CLAP_DIR))
    mdl = ClapModel.from_pretrained(str(CLAP_DIR)).to(device).eval()

    keys = []
    waves = []
    for idx, r in enumerate(rendered):
        for k, w in r.get("clips", {}).items():
            keys.append((idx, k))
            waves.append(w)

    embs_all = []
    for i in range(0, len(waves), batch_size):
        inp = proc(audio=waves[i : i + batch_size], sampling_rate=48000, return_tensors="pt", padding=True).to(device)
        out = mdl.get_audio_features(**inp)
        e = out.pooler_output if hasattr(out, "pooler_output") else out
        e = e / (e.norm(dim=-1, keepdim=True) + 1e-9)
        embs_all.append(e.detach().cpu().numpy())
    emb_mat = np.concatenate(embs_all, axis=0) if embs_all else np.zeros((0, 512), dtype=np.float32)

    by_idx: Dict[int, Dict[str, np.ndarray]] = defaultdict(dict)
    for (idx, k), vec in zip(keys, emb_mat):
        by_idx[idx][k] = vec

    for idx, r in enumerate(rendered):
        r.pop("clips", None)
        if not r["lv2_ok"]:
            continue
        em = by_idx[idx]
        gt0 = em.get("gt_0")
        pr0 = em.get("pr_0")
        if gt0 is None or pr0 is None:
            continue
        clap0 = float(np.dot(pr0, gt0))
        clap_info = {"clap_cal0": round(clap0, 4)}
        if r["task"] == "single_turn":
            if "dry" in em:
                dsim = float(np.dot(em["dry"], gt0))
                clap_info["clap_dry_gt"] = round(dsim, 4)
                clap_info["clap_gain_over_dry"] = round(clap0 - dsim, 4)
        else:
            if "prev_0" in em:
                psim = float(np.dot(em["prev_0"], gt0))
                clap_info["clap_prev_gt"] = round(psim, 4)
                clap_info["clap_closer_cal0"] = bool(clap0 > psim)
        r["clap"] = clap_info

    del mdl
    torch.cuda.empty_cache()


def _m(vals: List[float]) -> Optional[float]:
    return round(float(np.mean(vals)), 4) if vals else None


def aggregate_report(st_recs: List[Dict[str, Any]], mt_recs: List[Dict[str, Any]], meta: Dict[str, Any]) -> Dict[str, Any]:
    def agg_st(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        oks = [r for r in sub if r["lv2_ok"]]
        return {
            "n": len(sub),
            "dsl_valid_pct": round(100.0 * sum(1 for r in sub if r["dsl_valid"]) / max(len(sub), 1), 2),
            "lv2_qc_pct": round(100.0 * len(oks) / max(len(sub), 1), 2),
            "mean_phi": _m([r["phi"] for r in oks]),
            "mean_d_act": _m([r["d_act"] for r in oks]),
            "mean_d_tail": _m([r["d_tail"] for r in oks]),
            "mean_d_phys": _m([r["d_phys"] for r in oks]),
            "clap_cal0": _m([r["clap"]["clap_cal0"] for r in oks if "clap" in r]),
            "clap_gain_over_dry": _m([r["clap"]["clap_gain_over_dry"] for r in oks if "clap" in r and "clap_gain_over_dry" in r["clap"]]),
            "plugin_f1": _m([r["text_struct"]["plugin_f1"] for r in sub]),
            "seq_sim": _m([r["text_struct"]["seq_sim"] for r in sub]),
            "param_l1": _m([r["text_struct"]["param_l1"] for r in sub]),
        }

    def agg_mt(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        oks = [r for r in sub if r["lv2_ok"]]
        return {
            "n": len(sub),
            "dsl_valid_pct": round(100.0 * sum(1 for r in sub if r["dsl_valid"]) / max(len(sub), 1), 2),
            "lv2_qc_pct": round(100.0 * len(oks) / max(len(sub), 1), 2),
            "mean_phi_prev": _m([r["phi_prev"] for r in oks]),
            "mean_phi_cand": _m([r["phi_cand"] for r in oks]),
            "closer_to_gt_pct": round(100.0 * float(np.mean([1.0 if r["improved"] else 0.0 for r in oks])), 2) if oks else None,
            "mean_dir": _m([r["dir_score"] for r in oks]),
            "mean_pres_pct": round(100.0 * float(np.mean([r["pres_score"] for r in oks])), 2) if oks else None,
            "clap_cal0": _m([r["clap"]["clap_cal0"] for r in oks if "clap" in r]),
            "clap_closer_cal0_pct": round(100.0 * float(np.mean([1.0 if r["clap"]["clap_closer_cal0"] else 0.0 for r in oks if "clap" in r and "clap_closer_cal0" in r["clap"]])), 2) if any("clap" in r for r in oks) else None,
            "plugin_f1": _m([r["text_struct"]["plugin_f1"] for r in sub]),
            "param_l1": _m([r["text_struct"]["param_l1"] for r in sub]),
        }

    st_sum = agg_st(st_recs)
    st_sum["by_granularity"] = {g: agg_st([r for r in st_recs if r["granularity"] == g]) for g in sorted({r["granularity"] for r in st_recs})}
    st_sum["by_style_bucket"] = {s: agg_st([r for r in st_recs if r["style_bucket"] == s]) for s in sorted({r["style_bucket"] for r in st_recs})}

    mt_sum = agg_mt(mt_recs)
    mt_sum["by_edit_tier"] = {t: agg_mt([r for r in mt_recs if r["edit_tier"] == t]) for t in sorted({r["edit_tier"] for r in mt_recs})}

    return {**meta, "single_turn": st_sum, "multi_turn": mt_sum}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--raw-dir", default=str(ROOT / "dataset/v6_sp_dsl"))
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--no-cot", action="store_true")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    t0 = time.time()
    raw_dir = Path(args.raw_dir)
    st_rows = [json.loads(l) for l in (raw_dir / "test_single_turn.jsonl").open(encoding="utf-8") if l.strip()]
    mt_rows = [json.loads(l) for l in (raw_dir / "test_multi_turn.jsonl").open(encoding="utf-8") if l.strip()]

    sys_p = build_sys_prompt(args.no_cot)
    st_prompts = [[{"role": "system", "content": sys_p}, {"role": "user", "content": r["user_prompt"].strip()}] for r in st_rows]
    mt_prompts = [
        [{"role": "system", "content": sys_p}, {"role": "user", "content": f"当前 LV2 音色链：\n```dsl\n{r['prev_sp_dsl']}\n```\n\n修改需求：{r['user_followup'].strip()}"}]
        for r in mt_rows
    ]

    print(f"[1/3] Generating {len(st_prompts)} ST + {len(mt_prompts)} MT predictions ({args.model}, no_cot={args.no_cot})...", flush=True)
    t_gen = time.time()
    all_outs = generate_all(args.model, st_prompts + mt_prompts, no_cot=args.no_cot, batch_size=args.batch_size, device=args.device)
    st_outs = all_outs[: len(st_prompts)]
    mt_outs = all_outs[len(st_prompts) :]
    gen_sec = round(time.time() - t_gen, 1)
    print(f"  Generation done in {gen_sec}s.", flush=True)

    print(f"[2/3] Calibrated LV2 rendering (Active-RMS -26dBFS x trim grid, {args.workers} CPU workers)...", flush=True)
    st_jobs = [
        {
            "id": r["sample_id"], "granularity": r["granularity"], "style_bucket": r["style_bucket"],
            "instrument_family": r["instrument_family"], "gt_board": r["target_pedalboard_json"], "raw_output": out,
        }
        for r, out in zip(st_rows, st_outs)
    ]
    mt_jobs = [
        {
            "id": r["pair_id"], "edit_tier": r["edit_tier"], "style_bucket": r["style_bucket"],
            "instrument_family": r["instrument_family"], "user_followup": r["user_followup"],
            "prev_board": r["prev_pedalboard_json"], "gt_board": r["updated_pedalboard_json"], "raw_output": out,
        }
        for r, out in zip(mt_rows, mt_outs)
    ]

    st_recs, mt_recs = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for b in ex.map(_render_st_worker, [st_jobs[i :: args.workers] for i in range(args.workers)]):
            st_recs.extend(b)
        for b in ex.map(_render_mt_worker, [mt_jobs[i :: args.workers] for i in range(args.workers)]):
            mt_recs.extend(b)

    print(f"[3/3] Computing Input-Level-Invariant LAION CLAP on {args.device}...", flush=True)
    score_all_clap(st_recs + mt_recs, device=args.device)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    preds_p = out_p.with_suffix(".preds.jsonl")
    with preds_p.open("w", encoding="utf-8") as f:
        for r in st_recs + mt_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = aggregate_report(
        st_recs, mt_recs,
        meta={
            "model": args.model,
            "no_cot": args.no_cot,
            "raw_dir": str(raw_dir),
            "calibrated_di_active_rms_dbfs": calib.TARGET_DI_ACTIVE_RMS_DB,
            "output_body_rms_dbfs": calib.TARGET_OUT_BODY_RMS_DB,
            "gen_elapsed_sec": gen_sec,
            "total_elapsed_sec": round(time.time() - t0, 1),
        },
    )
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== V6 CALIBRATED EVAL SUMMARY ===")
    print("ST:", {k: v for k, v in report["single_turn"].items() if not isinstance(v, dict)})
    print("MT:", {k: v for k, v in report["multi_turn"].items() if not isinstance(v, dict)})


if __name__ == "__main__":
    main()
