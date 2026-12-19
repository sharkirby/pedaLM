#!/usr/bin/env python3
"""
Assembles, audits, and packs the final V6 Clean + Fine-Grained & Compound Multi-Turn Dataset:
  - Raw/DSL dir : /data/local/guitar_oia_train/dataset/v6_sp_dsl/
  - Packed dir  : /data/local/guitar_oia_train/dataset/packed_qwen06b_v6_sp/
  - Audit report: /data/local/guitar_oia_train/dataset/v6_sp_dsl/v6_audit_report.json

Also preserves:
  - frozen_v5_test_{single,multi}_turn.jsonl (backward-compatible V5 benchmark)
  - test_v6_compound_only.jsonl (dedicated fine-grained + compound edit evaluation set)
"""

import copy
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np

ROOT = Path("/data/local/guitar_oia_train")
WORK_DIR = ROOT / "dataset/v6_sp_dsl_work"
V5_DIR = ROOT / "dataset/v5_sp_dsl"
V6_DIR = ROOT / "dataset/v6_sp_dsl"
PACKED_V6_DIR = ROOT / "dataset/packed_qwen06b_v6_sp"
V6_DIR.mkdir(parents=True, exist_ok=True)
PACKED_V6_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "lv2_env"))
sys.path.insert(0, str(ROOT / "scripts"))
import sp_dsl
from build_v6_clean_priors import classify_block
from pack_sft_dataset import pack_split


def ensure_defaults_in_params(board_json: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure every block's params dict has plugin defaults populated for clean _verify_sp_roundtrip."""
    b = copy.deepcopy(board_json)
    for blk in b.get("blocks", []):
        df = sp_dsl.plugin_defaults(blk["plugin"], blk.get("uri"))
        op = blk.setdefault("params", {})
        for k, v in df.items():
            if k not in op:
                op[k] = round(float(v), 3)
    return b


def audit_topology_defects(unique_boards: Dict[str, Dict[str, Any]]) -> Dict[str, int]:
    issues = Counter()
    for bid, r in unique_boards.items():
        st = r["style_bucket"]
        blks = r["target_pedalboard_json"]["blocks"]
        names = [b["plugin"] for b in blks]
        if len(names) != len(set(names)):
            issues["duplicate_plugin_in_board"] += 1
        seen_ac = False
        stages = []
        for b in blks:
            cat, num = classify_block(b, seen_amp_or_cab=seen_ac)
            if cat in ("amp", "bass_amp", "cab"):
                seen_ac = True
            stages.append((b["plugin"], cat, num))
        seen_cab = False
        seen_space = False
        for p, c, _ in stages:
            if c in ("drive", "amp", "bass_amp") and seen_space:
                issues["drive_or_amp_after_rev_dly"] += 1
                break
            if c in ("drive", "amp", "bass_amp") and seen_cab:
                issues["drive_or_amp_after_cab"] += 1
                break
            if c == "cab" and seen_space:
                issues["cab_after_reverb_or_delay"] += 1
                break
            if c == "cab":
                seen_cab = True
            if c in ("reverb", "delay"):
                seen_space = True
        if sum(1 for _, c, _ in stages if c in ("amp", "bass_amp")) >= 2:
            issues["multi_amp_series"] += 1
        if sum(1 for _, c, _ in stages if c == "cab") >= 2:
            issues["multi_cab"] += 1
        if st == "guitar_clean" and any(c == "drive" for _, c, _ in stages):
            issues["drive_in_guitar_clean"] += 1
        if st == "bass_clean":
            if any(c == "amp" for _, c, _ in stages):
                issues["guitar_amp_in_bass_clean"] += 1
            if any(c in ("reverb", "delay") for _, c, _ in stages):
                issues["rev_dly_in_bass_clean"] += 1
        rev_i = [i for i, (_, c, _) in enumerate(stages) if c == "reverb"]
        dly_i = [i for i, (_, c, _) in enumerate(stages) if c == "delay"]
        if rev_i and dly_i and min(rev_i) < max(dly_i):
            issues["reverb_before_delay"] += 1
        for b in blks:
            if b["plugin"] in ("ZamComp", "ZamCompX2") and b.get("params", {}).get("thr", -10) >= -0.5:
                issues["zamcomp_thr_0_noop"] += 1
                break
        for b in blks:
            if b["plugin"] == "dm-Reverb" and b.get("params", {}).get("reverse", 0) >= 0.5 and st != "guitar_ambient_mod":
                issues["reverse_reverb_non_ambient"] += 1
                break
    return dict(issues)


def wetness_summary(unique_boards: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    vals = defaultdict(list)
    watch = {
        ("Roomy", "dry_wet"),
        ("Modulay", "mix"),
        ("Modulay", "repeats"),
        ("Shiroverb", "mix"),
        ("dm-Reverb", "mix"),
        ("Bollie Delay", "mix"),
        ("Bollie Delay", "feedback"),
        ("C* Plate - Versatile plate reverb", "blend"),
        ("MVerb", "mix"),
        ("TAP Stereo Echo", "lecholevel"),
        ("TAP Stereo Echo", "dryLevel"),
        ("Dragonfly Room Reverb", "late_level"),
    }
    for r in unique_boards.values():
        for b in r["target_pedalboard_json"]["blocks"]:
            p = b["plugin"]
            for k, v in b.get("params", {}).items():
                if (p, k) in watch and isinstance(v, (int, float)):
                    vals[f"{p}.{k}"].append(float(v))
    out = {}
    for k, lst in sorted(vals.items()):
        a = np.array(lst)
        out[k] = {
            "n": len(lst),
            "med": round(float(np.median(a)), 3),
            "p90": round(float(np.percentile(a, 90)), 3),
            "max": round(float(a.max()), 3),
        }
    return out


def main():
    t0 = time.time()
    report: Dict[str, Any] = {"splits": {}, "leakage_check": {}}

    # Copy frozen V5 test benchmark files for backward comparability
    for fn in ["test_single_turn.jsonl", "test_multi_turn.jsonl"]:
        src = V5_DIR / fn
        (V6_DIR / f"frozen_v5_{fn}").write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    split_board_ids: Dict[str, Set[str]] = {}
    v5_train_boards: Dict[str, Dict[str, Any]] = {}
    v6_train_boards: Dict[str, Dict[str, Any]] = {}

    for l in (V5_DIR / "train_single_turn.jsonl").open(encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            v5_train_boards.setdefault(r["board_id"], r)

    for split in ["train", "val", "test"]:
        st_in = WORK_DIR / f"{split}_single_turn_synced.jsonl"
        mt_orig_in = WORK_DIR / f"{split}_multi_turn_synced.jsonl"
        mt_synth_in = WORK_DIR / f"{split}_synth_fine_compound_mt.jsonl"

        st_rows = [json.loads(l) for l in st_in.open(encoding="utf-8") if l.strip()]
        mt_orig = [json.loads(l) for l in mt_orig_in.open(encoding="utf-8") if l.strip()]
        mt_synth = [json.loads(l) for l in mt_synth_in.open(encoding="utf-8") if l.strip()] if mt_synth_in.exists() else []

        # Strip work metadata & populate plugin defaults for strict roundtrip safety
        clean_st = []
        bset: Set[str] = set()
        for r in st_rows:
            nr = {k: v for k, v in r.items() if k not in ("v5_target_sp_dsl", "v6_repair_info", "v6_lv2_metrics")}
            nr["target_pedalboard_json"] = ensure_defaults_in_params(nr["target_pedalboard_json"])
            clean_st.append(nr)
            bset.add(nr["board_id"])
            if split == "train":
                v6_train_boards.setdefault(nr["board_id"], nr)

        clean_mt = []
        tier_counts = Counter()
        gen_counts = Counter()
        for r in mt_orig + mt_synth:
            nr = {k: v for k, v in r.items() if k not in ("v5_prev_sp_dsl", "v5_updated_sp_dsl", "v6_repair_info")}
            nr["prev_pedalboard_json"] = ensure_defaults_in_params(nr["prev_pedalboard_json"])
            nr["updated_pedalboard_json"] = ensure_defaults_in_params(nr["updated_pedalboard_json"])
            clean_mt.append(nr)
            tier_counts[nr.get("edit_tier", "unknown")] += 1
            gen_counts[nr.get("generator", "unknown")] += 1

        # Save V6 raw/SP JSONLs
        (V6_DIR / f"{split}_single_turn.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in clean_st) + "\n", encoding="utf-8"
        )
        (V6_DIR / f"{split}_multi_turn.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in clean_mt) + "\n", encoding="utf-8"
        )
        if split == "test" and mt_synth:
            (V6_DIR / "test_v6_compound_only.jsonl").write_text(
                "\n".join(json.dumps(x, ensure_ascii=False) for x in mt_synth) + "\n", encoding="utf-8"
            )

        split_board_ids[split] = bset
        n_packed, n_ver = pack_split(split, raw_dir=V6_DIR, packed_dir=PACKED_V6_DIR, fmt="sp_dsl")
        report["splits"][split] = {
            "single_turn": len(clean_st),
            "unique_st_boards": len(bset),
            "multi_turn_orig_repaired": len(mt_orig),
            "multi_turn_synth_fine_compound": len(mt_synth),
            "multi_turn_total": len(clean_mt),
            "multi_turn_by_tier": dict(tier_counts),
            "multi_turn_by_generator": dict(gen_counts),
            "packed_total": n_packed,
            "roundtrip_verified_boards": n_ver,
        }

    # Zero-leakage check across splits
    report["leakage_check"] = {
        "train_val_board_overlap": len(split_board_ids["train"] & split_board_ids["val"]),
        "train_test_board_overlap": len(split_board_ids["train"] & split_board_ids["test"]),
        "val_test_board_overlap": len(split_board_ids["val"] & split_board_ids["test"]),
    }
    assert all(v == 0 for v in report["leakage_check"].values()), f"LEAKAGE DETECTED: {report['leakage_check']}"

    # Before vs After Defect & Wetness Comparison on Train
    report["train_defects_v5"] = audit_topology_defects(v5_train_boards)
    report["train_defects_v6"] = audit_topology_defects(v6_train_boards)
    report["train_wetness_v5"] = wetness_summary(v5_train_boards)
    report["train_wetness_v6"] = wetness_summary(v6_train_boards)
    report["elapsed_sec"] = round(time.time() - t0, 1)

    (V6_DIR / "v6_audit_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== V6 ASSEMBLE, AUDIT & PACK COMPLETE ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
