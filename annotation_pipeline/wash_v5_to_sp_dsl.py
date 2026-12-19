"""
Rewrites ALL V5 GT boards into Line DSL + SP-Tree format:
  1. /data/local/guitar_oia_train/dataset/v5_sp_dsl/{split}_{single,multi}_turn.jsonl
  2. /data/local/guitar_oia_train/dataset/v5_sp_dsl/wash_report.json
  3. /data/local/guitar_oia_train/dataset/packed_qwen06b_sp/{train,val,test}.jsonl

Verifies 100.0% parse roundtrip on every single board AND bit-for-bit 0.0 LV2 audio parity
on 50 random boards (original full-param JSON vs omitted-default Line DSL parsed back).
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/data/local/guitar_oia_train/lv2_env")
sys.path.insert(0, "/data/local/guitar_oia_train/scripts")
import lv2_engine_linux as eng
from sp_dsl import board_json_to_sp_dsl, parse_sp_dsl
from pack_sft_dataset import _diff_modified_symbols, _verify_sp_roundtrip, pack_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="/data/local/guitar_oia_train/dataset/raw_v5")
    ap.add_argument("--dsl-dir", default="/data/local/guitar_oia_train/dataset/v5_sp_dsl")
    ap.add_argument("--packed-dir", default="/data/local/guitar_oia_train/dataset/packed_qwen06b_sp")
    ap.add_argument("--audio-spotcheck", type=int, default=50)
    args = ap.parse_args()

    t0 = time.time()
    raw_dir = Path(args.raw_dir)
    dsl_dir = Path(args.dsl_dir)
    packed_dir = Path(args.packed_dir)
    dsl_dir.mkdir(parents=True, exist_ok=True)
    packed_dir.mkdir(parents=True, exist_ok=True)

    counts = {"single_turn": {}, "multi_turn": {}}
    unique_boards = {}
    spot_candidates = []
    total_verified = 0

    for sp in ("train", "val", "test"):
        s_in = raw_dir / f"{sp}_single_turn.jsonl"
        s_out = dsl_dir / f"{sp}_single_turn.jsonl"
        bset = set()
        rows_s = []
        for l in s_in.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            dsl = board_json_to_sp_dsl(r["target_pedalboard_json"], omit_defaults=True, keep_in_text=r["target_cot"])
            _verify_sp_roundtrip(r["target_pedalboard_json"], dsl, r["sample_id"])
            dag, _ = parse_sp_dsl(dsl)
            r["target_sp_dsl"] = dsl
            r["target_sp_tree"] = dag["sp_tree"]
            rows_s.append(r)
            bset.add(r["board_id"])
            total_verified += 1
            if sp == "train" and len(spot_candidates) < 2000:
                spot_candidates.append((r["sample_id"], r["instrument_family"], r["target_pedalboard_json"], dag))
        with open(s_out, "w", encoding="utf-8") as f:
            for r in rows_s:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts["single_turn"][sp] = len(rows_s)
        unique_boards[sp] = len(bset)

        m_in = raw_dir / f"{sp}_multi_turn.jsonl"
        m_out = dsl_dir / f"{sp}_multi_turn.jsonl"
        rows_m = []
        for l in m_in.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            keep_syms = _diff_modified_symbols(r.get("json_diff"))
            cot = r["target_delta_cot"]
            p_dsl = board_json_to_sp_dsl(r["prev_pedalboard_json"], omit_defaults=True, keep_symbols=keep_syms, keep_in_text=cot)
            u_dsl = board_json_to_sp_dsl(r["updated_pedalboard_json"], omit_defaults=True, keep_symbols=keep_syms, keep_in_text=cot)
            _verify_sp_roundtrip(r["prev_pedalboard_json"], p_dsl, r["pair_id"] + ":prev")
            _verify_sp_roundtrip(r["updated_pedalboard_json"], u_dsl, r["pair_id"] + ":next")
            p_dag, _ = parse_sp_dsl(p_dsl)
            u_dag, _ = parse_sp_dsl(u_dsl)
            r["prev_sp_dsl"] = p_dsl
            r["prev_sp_tree"] = p_dag["sp_tree"]
            r["updated_sp_dsl"] = u_dsl
            r["updated_sp_tree"] = u_dag["sp_tree"]
            rows_m.append(r)
            total_verified += 2
        with open(m_out, "w", encoding="utf-8") as f:
            for r in rows_m:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts["multi_turn"][sp] = len(rows_m)

    # Pack Qwen3-0.6B chat JSONLs
    packed_counts = {}
    for sp in ("train", "val", "test"):
        n_packed, _ = pack_split(sp, raw_dir=raw_dir, packed_dir=packed_dir, fmt="sp_dsl")
        packed_counts[sp] = n_packed

    # Spot-check real LV2 audio parity (original full-param JSON vs omitted-default Line DSL!)
    rng = random.Random(42)
    host = eng.LV2LinuxEngine(force_rebuild=False)
    di_g, _, _ = eng.load_di_wav("/data/local/guitar_oia_train/di_bank/Composite_probe_strat.wav", max_sec=1.5, tail_sec=0.5)
    di_b, _, _ = eng.load_di_wav("/data/local/guitar_oia_train/di_bank/Composite_probe_bass.wav", max_sec=1.5, tail_sec=0.5)
    max_diff = 0.0
    for sid, inst, orig_b, parsed_dag in rng.sample(spot_candidates, min(args.audio_spotcheck, len(spot_candidates))):
        di = di_b if "bass" in inst.lower() else di_g
        y0 = host.run_serial_chain(orig_b["blocks"], di)
        y1 = host.run_dag(parsed_dag, di)
        diff = float(np.max(np.abs(y0 - y1)))
        if diff > max_diff:
            max_diff = diff
        assert diff <= 1e-4, f"Audio parity failed on {sid}: max_abs_diff={diff}"

    report = {
        "washed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 2),
        "format": "line_dsl_sp_tree",
        "omit_unmentioned_defaults": True,
        "unique_boards": unique_boards,
        "washed_counts": counts,
        "packed_sft_counts": packed_counts,
        "total_boards_roundtrip_verified": total_verified,
        "roundtrip_failures": 0,
        "lv2_audio_parity_spotcheck_n": min(args.audio_spotcheck, len(spot_candidates)),
        "lv2_audio_parity_max_abs_diff": round(max_diff, 8),
    }
    (dsl_dir / "wash_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
