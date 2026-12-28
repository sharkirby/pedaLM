#!/usr/bin/env python3
"""
Export pedaLM V6 SP-DSL dataset to a clean Hugging Face Datasets folder (with Dataset Card)
and optionally push directly to Hugging Face Hub.

Usage:
  # 1. Local dry export (writes data/*.jsonl + README.md Dataset Card)
  python annotation_pipeline/export_to_huggingface.py \
    --v6-dir /data/local/guitar_oia_train/dataset/v6_sp_dsl \
    --out-dir ./hf_export_pedalm_v6

  # 2. Export and push to Hugging Face Hub (requires `huggingface-cli login` or HF_TOKEN)
  python annotation_pipeline/export_to_huggingface.py \
    --v6-dir /data/local/guitar_oia_train/dataset/v6_sp_dsl \
    --out-dir ./hf_export_pedalm_v6 \
    --repo-id nitze/pedaLM-dataset \
    --push
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


DATASET_CARD_MD = """---
language:
  - zh
  - en
license: other
license_name: pedalm-academic-noncommercial-1.0
task_categories:
  - text-generation
  - audio-to-audio
tags:
  - guitar
  - bass
  - lv2
  - audio-effects
  - dsp
  - pedalboard
  - chain-of-thought
  - multi-turn-editing
configs:
  - config_name: single_turn
    data_files:
      - split: train
        path: data/single_turn/train.jsonl
      - split: validation
        path: data/single_turn/validation.jsonl
      - split: test
        path: data/single_turn/test.jsonl
  - config_name: multi_turn
    data_files:
      - split: train
        path: data/multi_turn/train.jsonl
      - split: validation
        path: data/multi_turn/validation.jsonl
      - split: test
        path: data/multi_turn/test.jsonl
---

# pedaLM Dataset (V6 Clean + Fine-Grained & Compound Multi-Turn SP-DSL)

Official dataset for **[pedaLM](https://github.com/sharkirby/pedaLM)** — neural electric guitar & electric bass LV2 pedalboard tone generation and surgical multi-turn editing across 124 real MOD Desktop LV2 DSP plugins.

## Key Properties
- **Representation**: Compact **SP-Tree Line DSL** (`<Plugin Name>(param=val, ...)` with optional `split:` parallel routing, omitting unmodified plugin defaults; 100% roundtrip-verified).
- **Pedal Isolated CoT**: Natural first-person tone-engineer `<think>` traces explaining each block's isolated acoustic role, knob trade-offs, and untouched-block preservation — strictly brand-free and pickup-leak-free.
- **Zero-Leakage Splits**: Strictly split by underlying `board_id` (`train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0`).
- **V6 Calibration & Cleaning**:
  - **0** signal-chain topological defects across all 2,991 training boards (canonical signal order, no duplicate blocks/amps/cabs, no `thr=0` no-op compressors, clean bucket purity).
  - Smooth monotonic wetness recalibration across 15+ reverb/delay plugins (e.g. `Roomy.dry_wet` median `0.65 → 0.22`, `Modulay.mix` `75% → 26%`, `dm-Reverb.mix` `39% → 14%`).
- **Fine-Grained & Compound Multi-Turn Edits**: 3,705 LV2-verified surgical knob tweaks (`tier1_fine_param`), 2-way/3-way compound edits (`tier4_compound_2way`, `tier4_compound_3way`, e.g. *"把前级gain调小点，混响减弱点"*), and structure+param compound edits (`tier5_compound_struct_param`).

## Split Summary
| Config | Train | Validation | Test |
| :--- | :---: | :---: | :---: |
| `single_turn` | {st_train} | {st_val} | {st_test} |
| `multi_turn` | {mt_train} | {mt_val} | {mt_test} |
| **Total** | **{tot_train}** | **{tot_val}** | **{tot_test}** |

## Loading with `datasets`
```python
from datasets import load_dataset

st = load_dataset("nitze/pedaLM-dataset", "single_turn")
mt = load_dataset("nitze/pedaLM-dataset", "multi_turn")
```
"""


def sanitize_single_turn(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "sample_id": row["sample_id"],
        "board_id": row["board_id"],
        "split": row["split"],
        "style_bucket": row["style_bucket"],
        "instrument_family": row["instrument_family"],
        "granularity": row.get("granularity", ""),
        "generator": row.get("generator", ""),
        "user_prompt": row["user_prompt"],
        "target_cot": row["target_cot"],
        "target_sp_dsl": row["target_sp_dsl"],
        "target_pedalboard_json": json.dumps(row["target_pedalboard_json"], ensure_ascii=False),
    }


def sanitize_multi_turn(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "pair_id": row["pair_id"],
        "split": row["split"],
        "edit_tier": row.get("edit_tier", ""),
        "style_bucket": row["style_bucket"],
        "instrument_family": row["instrument_family"],
        "generator": row.get("generator", ""),
        "prev_sp_dsl": row["prev_sp_dsl"],
        "user_followup": row["user_followup"],
        "alt_followups": row.get("alt_followups") or [],
        "target_delta_cot": row["target_delta_cot"],
        "updated_sp_dsl": row["updated_sp_dsl"],
        "prev_pedalboard_json": json.dumps(row["prev_pedalboard_json"], ensure_ascii=False),
        "updated_pedalboard_json": json.dumps(row["updated_pedalboard_json"], ensure_ascii=False),
        "json_diff": json.dumps(row.get("json_diff") or {}, ensure_ascii=False),
    }


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v6-dir", required=True, help="Path to dataset/v6_sp_dsl directory")
    ap.add_argument("--out-dir", default="./hf_export_pedalm_v6")
    ap.add_argument("--repo-id", default="nitze/pedaLM-dataset")
    ap.add_argument("--push", action="store_true", help="Upload exported folder to Hugging Face Hub")
    args = ap.parse_args()

    v6_dir = Path(args.v6_dir)
    out_dir = Path(args.out_dir)
    counts = {}

    split_map = {"train": "train", "val": "validation", "test": "test"}
    for src_sp, hf_sp in split_map.items():
        st_raw = [json.loads(l) for l in (v6_dir / f"{src_sp}_single_turn.jsonl").open(encoding="utf-8") if l.strip()]
        mt_raw = [json.loads(l) for l in (v6_dir / f"{src_sp}_multi_turn.jsonl").open(encoding="utf-8") if l.strip()]

        st_clean = [sanitize_single_turn(r) for r in st_raw]
        mt_clean = [sanitize_multi_turn(r) for r in mt_raw]

        write_jsonl(out_dir / "data/single_turn" / f"{hf_sp}.jsonl", st_clean)
        write_jsonl(out_dir / "data/multi_turn" / f"{hf_sp}.jsonl", mt_clean)
        counts[f"st_{src_sp}"] = len(st_clean)
        counts[f"mt_{src_sp}"] = len(mt_clean)
        counts[f"tot_{src_sp}"] = len(st_clean) + len(mt_clean)
        print(f"Exported {hf_sp:10s}: {len(st_clean):5d} single_turn + {len(mt_clean):4d} multi_turn")

    audit_src = v6_dir / "v6_audit_report.json"
    if audit_src.exists():
        (out_dir / "v6_audit_report.json").write_text(audit_src.read_text(encoding="utf-8"), encoding="utf-8")

    (out_dir / "README.md").write_text(DATASET_CARD_MD.format(**counts), encoding="utf-8")
    print(f"\nHugging Face dataset bundle ready at: {out_dir}")

    if args.push:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(repo_id=args.repo_id, repo_type="dataset", exist_ok=True)
        api.upload_folder(folder_path=str(out_dir), repo_id=args.repo_id, repo_type="dataset")
        print(f"Uploaded cleanly to https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
