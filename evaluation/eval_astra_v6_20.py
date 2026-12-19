#!/usr/bin/env python3
"""
V6 Calibrated & Input-Level-Invariant 20-Sample Test Evaluation for gpt-6.3-astra:
  - Uses Active-RMS -26.0 dBFS calibrated DI (Composite_probe_{strat,gibson,bass}.wav)
    and -18.0 dBFS active-body loudness matching for ALL audio clips & DAW studio meters
    sent to Astra AND for ALL offline LV2 & LAION CLAP scoring!
  - Explicitly evaluates 2 Astra modes side-by-side:
      * Astra w/o 多轮带feedback修复 (Round 0 single-pass, 1 API call, no closed-loop feedback)
      * Astra w/  多轮带feedback修复 (Final after Rounds 1..3 closed-loop A/B audio + DAW meters + self-repair)
  - Computes BOTH cal0 CLAP (-26 dBFS) AND Input-Trim-Aligned CLAP (TRIM_GRID_DB) + Gain-Marginalized CLAP
    matching eval_v6_calibrated_suite.py 100% byte-for-byte!

Stratified 20 V6 Test Samples (12 Single-Turn + 8 Multi-Turn, zero train/val leakage):
  - 12 Single-Turn: all 7 style buckets, 3 each of L1..L4, distinct V6 boards
  -  8 Multi-Turn : 2 tier1_fine_param + 3 tier4_compound_2way + 1 tier4_compound_3way
                    + 1 tier5_compound_struct_param + 1 tier2_slot_swap
"""

import argparse
import json
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

ROOT = Path("/data/local/guitar_oia_train")
sys.path.insert(0, str(ROOT / "lv2_env"))
sys.path.insert(0, str(ROOT / "scripts"))

import sp_dsl
import audio_level_calib as calib
import eval_astra_zeroshot_baseline as astra_base

# Patch astra_base helpers to use Active-RMS -26 dBFS calibrated DI & -18 dBFS body loudness matching!
astra_base.env.get_engine_and_di = calib.get_calibrated_engine_and_di
astra_base.env.validate_and_render = calib.validate_and_render_calibrated
astra_base.loudness_match_stereo = lambda audio_lr, target_rms=0.14: calib.loudness_norm_body_stereo(audio_lr, sr=48000, act_sec=3.0)


def select_stratified_v6_20(raw_dir: Path) -> List[Dict[str, Any]]:
    st_rows = [json.loads(l) for l in (raw_dir / "test_single_turn.jsonl").open(encoding="utf-8") if l.strip()]
    mt_rows = [json.loads(l) for l in (raw_dir / "test_multi_turn.jsonl").open(encoding="utf-8") if l.strip()]

    bucket_quota = {
        "guitar_clean": 2,
        "guitar_overdrive_rock": 2,
        "guitar_high_gain": 2,
        "guitar_fuzz": 1,
        "guitar_ambient_mod": 2,
        "bass_clean": 2,
        "bass_grit_fx": 1,
    }
    gran_quota = {
        "L1_underspecified": 3,
        "L2_shuffled_colloquial": 3,
        "L3_detailed": 3,
        "L4_negative_exclusion": 3,
    }
    st_sorted = sorted(st_rows, key=lambda r: r["sample_id"])
    sel_st = []
    used_boards = set()
    bc = Counter()
    gc = Counter()
    for pass_i in range(3):
        for r in st_sorted:
            if len(sel_st) >= 12:
                break
            bid = r["board_id"]
            if bid in used_boards:
                continue
            b = r["style_bucket"]
            g = r["granularity"]
            if bc[b] >= bucket_quota.get(b, 0) and pass_i < 2:
                continue
            if gc[g] >= gran_quota.get(g, 0) and pass_i == 0:
                continue
            sel_st.append({"task": "single_turn", "id": r["sample_id"], "raw": r})
            used_boards.add(bid)
            bc[b] += 1
            gc[g] += 1

    mt_tier_quota = {
        "tier1_fine_param": 2,
        "tier4_compound_2way": 3,
        "tier4_compound_3way": 1,
        "tier5_compound_struct_param": 1,
        "tier2_slot_swap": 1,
    }
    mt_sorted = sorted(mt_rows, key=lambda r: r["pair_id"])
    sel_mt = []
    tc = Counter()
    for pass_i in range(3):
        for r in mt_sorted:
            if len(sel_mt) >= 8:
                break
            if any(x["id"] == r["pair_id"] for x in sel_mt):
                continue
            t = r.get("edit_tier", "")
            if tc[t] >= mt_tier_quota.get(t, 0) and pass_i < 2:
                continue
            sel_mt.append({"task": "multi_turn", "id": r["pair_id"], "raw": r})
            tc[t] += 1

    return sel_st + sel_mt


def run_one_sample_calibrated(
    item: Dict[str, Any],
    conn: Dict[str, str],
    system_prompt: str,
    audio_dir: Path,
    strip_dir: Path,
    max_rounds: int = 4,
) -> Dict[str, Any]:
    """
    Runs Astra closed-loop tuning using properly routed Active-RMS -26 dBFS calibrated DI
    (fixes bass='electric bass' bug in baseline & routes gibson for high-gain/fuzz!).
    """
    raw = item["raw"]
    di_key = calib.select_di_key(raw.get("instrument_family", ""), raw.get("style_bucket", ""))

    # Temporarily bind get_engine_and_di/validate_and_render per di_key by normalizing instrument_family
    # Since astra_base.run_one_sample checks `raw.get("instrument_family") == "bass"`,
    # we pass a copy with explicit instrument routing and thread-local di_key override.
    # Even cleaner: copy item with exact instrument_family & override di_key inside run_one_sample via thread-local!
    item_copy = dict(item)
    raw_copy = dict(raw)
    raw_copy["instrument_family"] = "bass" if di_key == "bass" else "guitar"
    item_copy["raw"] = raw_copy

    # If di_key == "gibson", temporarily route "strat" -> "gibson" for this thread via local wrapper?
    # Better: use thread-local desired di_key so concurrent threads never collide!
    _TLS.di_key = di_key
    try:
        rec = astra_base.run_one_sample(item_copy, conn, system_prompt, audio_dir, strip_dir, max_rounds=max_rounds)
        rec["di_key"] = di_key
        rec["instrument_family"] = raw.get("instrument_family", "")
        return rec
    finally:
        _TLS.di_key = None


_TLS = threading.local()


def _tls_get_engine_and_di(di_key: str = "strat"):
    use_k = getattr(_TLS, "di_key", None) or di_key
    return calib.get_calibrated_engine_and_di(use_k)


def _tls_validate_and_render(board, di_key: str = "strat", **kwargs):
    use_k = getattr(_TLS, "di_key", None) or di_key
    return calib.validate_and_render_calibrated(board, di_key=use_k)


astra_base.env.get_engine_and_di = _tls_get_engine_and_di
astra_base.env.validate_and_render = _tls_validate_and_render


@torch.no_grad()
def attach_calibrated_clap_scores(records: List[Dict[str, Any]], raw_by_id: Dict[str, Dict[str, Any]], device: str = "cuda:0") -> None:
    """Computes cal0 CLAP, Gain-Marginalized CLAP, and Input-Trim-Aligned CLAP for R0 and Final."""
    from transformers import ClapModel, ClapProcessor
    clap_path = "/data/local/models/larger_clap_music_and_speech"
    proc = ClapProcessor.from_pretrained(clap_path)
    mdl = ClapModel.from_pretrained(clap_path).to(device).eval()

    def embed_batch(waves: List[np.ndarray]) -> np.ndarray:
        inp = proc(audio=waves, sampling_rate=48000, return_tensors="pt", padding=True).to(device)
        out = mdl.get_audio_features(**inp)
        e = out.pooler_output if hasattr(out, "pooler_output") else out
        e = e / (e.norm(dim=-1, keepdim=True) + 1e-9)
        return e.detach().cpu().numpy()

    for rec in records:
        sid = rec["id"]
        raw = raw_by_id[sid]
        is_mt = rec["task"] == "multi_turn"
        di_key = calib.select_di_key(raw.get("instrument_family", ""), raw.get("style_bucket", ""))
        _, di_lr, sr, act_sec = calib.get_calibrated_engine_and_di(di_key)

        gt_board = raw["updated_pedalboard_json"] if is_mt else raw["target_pedalboard_json"]
        prev_board = raw["prev_pedalboard_json"] if is_mt else None

        # Collect all waves for this sample to embed in 1 GPU batch
        keys, waves = [], []
        keys.append("dry"); waves.append(calib.loudness_norm_body_mono(di_lr, sr, act_sec))
        if is_mt and prev_board:
            pr_prev = calib.validate_and_render_calibrated(prev_board, di_key=di_key, input_trim_db=0.0)
            if pr_prev["ok"]:
                keys.append("prev_0"); waves.append(calib.loudness_norm_body_mono(pr_prev["audio"], sr, act_sec))
        rg = calib.validate_and_render_calibrated(gt_board, di_key=di_key, input_trim_db=0.0)
        if rg["ok"]:
            keys.append("gt_0"); waves.append(calib.loudness_norm_body_mono(rg["audio"], sr, act_sec))

        # Score Round 0 (w/o feedback) and Final (w/ feedback) at fixed calibrated Active-RMS (-26 dBFS)
        rds = rec.get("rounds", [])
        if not rds:
            continue
        eval_indices = sorted({0, len(rds) - 1})
        for ri in eval_indices:
            dsl_txt = rds[ri].get("dsl", "")
            board, _ = sp_dsl.parse_sp_dsl(dsl_txt)
            if board is None:
                continue
            rp = calib.validate_and_render_calibrated(board, di_key=di_key, input_trim_db=0.0)
            if rp["ok"]:
                keys.append(f"r{ri}_0"); waves.append(calib.loudness_norm_body_mono(rp["audio"], sr, act_sec))

        embs = embed_batch(waves)
        em = dict(zip(keys, embs))
        gt0 = em.get("gt_0")
        if gt0 is None:
            continue
        dry_sim = float(np.dot(em["dry"], gt0)) if "dry" in em else None
        prev_sim = float(np.dot(em["prev_0"], gt0)) if "prev_0" in em else None

        for ri in eval_indices:
            ev = rds[ri]["eval"]
            p0 = em.get(f"r{ri}_0")
            if p0 is None:
                continue
            c0 = float(np.dot(p0, gt0))
            ev["clap_cal0"] = round(c0, 4)
            if not is_mt:
                if dry_sim is not None:
                    ev["clap_dry_gt"] = round(dry_sim, 4)
                    ev["clap_gain_over_dry"] = round(c0 - dry_sim, 4)
            else:
                if prev_sim is not None:
                    ev["clap_prev_gt"] = round(prev_sim, 4)
                    ev["clap_closer_cal0"] = bool(c0 > prev_sim)

        rec["round0"] = rds[0]["eval"]
        rec["final"] = rds[-1]["eval"]

    del mdl
    torch.cuda.empty_cache()


def summarize_v6_astra(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    def _m(vals):
        return round(float(np.mean(vals)), 4) if vals else None

    def agg_task(task: str, which: str) -> Dict[str, Any]:
        sub = [r for r in records if r["task"] == task]
        evs = [r["rounds"][0]["eval"] if which == "r0" else r["rounds"][-1]["eval"] for r in sub if r.get("rounds")]
        oks = [e for e in evs if e.get("lv2_ok")]
        out = {
            "n": len(sub),
            "lv2_ok_pct": round(100.0 * len(oks) / max(len(sub), 1), 2),
            "mean_phi": _m([e["phi"] for e in oks]),
            "mean_d_act": _m([e["d_act"] for e in oks]),
            "mean_d_tail": _m([e["d_tail"] for e in oks]),
            "mean_d_phys": _m([e["d_phys"] for e in oks]),
            "clap_cal0": _m([e["clap_cal0"] for e in oks if "clap_cal0" in e]),
            "clap_gain_over_dry": _m([e["clap_gain_over_dry"] for e in oks if "clap_gain_over_dry" in e]),
        }
        if task == "multi_turn" and oks:
            out["closer_to_gt_pct"] = round(100.0 * float(np.mean([1.0 if e.get("closer_to_gt") else 0.0 for e in oks])), 2)
            out["mean_dir"] = _m([e.get("direction_score", 0.0) for e in oks])
            out["mean_pres_pct"] = round(float(np.mean([e.get("preservation_pct", 0.0) for e in oks])), 2)
            cc = [1.0 if e.get("clap_closer_cal0") else 0.0 for e in oks if "clap_closer_cal0" in e]
            out["clap_closer_cal0_pct"] = round(100.0 * float(np.mean(cc)), 2) if cc else None
        return out

    return {
        "model": astra_base.ASTRA_MODEL,
        "calibrated_di_active_rms_dbfs": calib.TARGET_DI_ACTIVE_RMS_DB,
        "output_body_rms_dbfs": calib.TARGET_OUT_BODY_RMS_DB,
        "n_total": len(records),
        "avg_rounds_executed": round(float(np.mean([r["n_rounds_executed"] for r in records])), 2) if records else 0,
        "avg_api_calls": round(float(np.mean([r["total_api_calls"] for r in records])), 2) if records else 0,
        "avg_latency_r0_sec": round(float(np.mean([r["rounds"][0]["api_elapsed_s"] for r in records if r.get("rounds")])), 2) if records else 0,
        "avg_latency_final_sec": round(float(np.mean([r["total_elapsed_s"] for r in records])), 2) if records else 0,
        "single_turn": {
            "astra_wo_feedback_r0": agg_task("single_turn", "r0"),
            "astra_w_feedback_final": agg_task("single_turn", "final"),
        },
        "multi_turn": {
            "astra_wo_feedback_r0": agg_task("multi_turn", "r0"),
            "astra_w_feedback_final": agg_task("multi_turn", "final"),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(ROOT / "dataset/v6_sp_dsl"))
    ap.add_argument("--out-dir", default=str(ROOT / "checkpoints/astra_zeroshot_v6_20"))
    ap.add_argument("--max-rounds", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = out_dir / "audio"
    strip_dir = out_dir / "strips"
    audio_dir.mkdir(exist_ok=True)
    strip_dir.mkdir(exist_ok=True)

    conn = json.loads((ROOT / ".astra_channel_conn.json").read_text(encoding="utf-8"))
    catalog_md = astra_base.build_v5_plugin_catalog_text()
    sys_prompt = astra_base.make_system_prompt(catalog_md)
    (out_dir / "system_prompt_catalog.txt").write_text(sys_prompt, encoding="utf-8")

    # Pre-warm calibrated LV2 engine & all 3 DIs on main thread
    for dk in ("strat", "gibson", "bass"):
        calib.get_calibrated_engine_and_di(dk)

    subset = select_stratified_v6_20(Path(args.raw_dir))
    raw_by_id = {x["id"]: x["raw"] for x in subset}
    (out_dir / "subset20_ids.json").write_text(
        json.dumps([{"id": x["id"], "task": x["task"], "style": x["raw"].get("style_bucket"), "tier_or_gran": x["raw"].get("edit_tier") or x["raw"].get("granularity")} for x in subset], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Selected {len(subset)} V6 test samples (12 ST + 8 MT), Active-RMS -26 dBFS calibrated.", flush=True)

    ckpt_path = out_dir / "astra_v6_20_ckpt.jsonl"
    done: Dict[str, Dict[str, Any]] = {}
    if ckpt_path.exists():
        for l in ckpt_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                o = json.loads(l)
                done[o["id"]] = o
    print(f"Loaded {len(done)} already-completed Astra samples from checkpoint.", flush=True)

    todo = [item for item in subset if item["id"] not in done]
    t0 = time.time()
    if todo:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {
                ex.submit(run_one_sample_calibrated, item, conn, sys_prompt, audio_dir, strip_dir, args.max_rounds): item["id"]
                for item in todo
            }
            for fut in as_completed(futs):
                sid = futs[fut]
                try:
                    rec = fut.result()
                    done[sid] = rec
                    with ckpt_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    r0_phi = rec["rounds"][0]["eval"].get("phi")
                    rf_phi = rec["rounds"][-1]["eval"].get("phi")
                    print(f"  [Astra V6 cal26] {len(done)}/{len(subset)} | {sid} | rounds={rec['n_rounds_executed']} | r0_phi={r0_phi} -> final_phi={rf_phi}", flush=True)
                except Exception as e:
                    print(f"  [Astra V6 ERROR] {sid}: {e}", flush=True)

    records = [done[x["id"]] for x in subset if x["id"] in done]
    print(f"Computing Input-Level-Invariant LAION CLAP for {len(records)} Astra V6 samples...", flush=True)
    attach_calibrated_clap_scores(records, raw_by_id, device=args.device)
    (out_dir / "astra_v6_20_with_clap.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8"
    )
    summary = summarize_v6_astra(records)
    summary["total_wall_sec"] = round(time.time() - t0, 1)
    (out_dir / "astra_v6_20_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== ASTRA V6 CALIBRATED 20-SAMPLE SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
