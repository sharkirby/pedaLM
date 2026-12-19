#!/usr/bin/env python3
"""
Stage 4 (GPU Qwen3.8-27B-FP8, $0 API cost) — 4-Granularity Expansion (L1/L2/L4) for V7 Expansion Dataset.

Run on Linux GPU server ONLY AFTER v6_train_eval finishes and local vLLM Qwen3.8-27B-FP8 is serving on :8008
(bash /data/local/guitar_oia_train/scripts/serve_qwen27_teacher.sh):
  /data/local/guitar_oia_train/venv/bin/python \
    /data/local/guitar_oia_train/scripts/expand_v7_with_qwen27.py --workers 12
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path("/data/local/guitar_oia_train")
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "lv2_env"))

import finish_v5_qwen_on_5090 as fq  # type: ignore
import sp_dsl  # type: ignore

ANNO_DIR = ROOT / "dataset" / "high_gain_ndsp_expansion" / "annotation_v7"
CKPT_DIR = ANNO_DIR / "checkpoints"
FINAL_DIR = ANNO_DIR / "final_dataset"
FINAL_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    astra_ckpt = CKPT_DIR / "astra_single.jsonl"
    qwen_ckpt = CKPT_DIR / "qwen_rewrites.jsonl"

    anchors = fq.load_jsonl_dict(astra_ckpt, "board_id")
    existing_q = fq.load_jsonl_dict(qwen_ckpt, "sample_id")

    todo = []
    for bid, rec in anchors.items():
        if not rec.get("audit", {}).get("pass"):
            continue
        for gran in ("L1_underspecified", "L2_shuffled_colloquial", "L4_negative_exclusion"):
            sid = f"{bid}__{gran}"
            if sid not in existing_q or not existing_q[sid].get("audit", {}).get("pass"):
                todo.append((rec, gran))

    print(f"=== [STAGE 4] Qwen3.8-27B-FP8 Expansion: anchors={len(anchors)}, todo_rewrites={len(todo)} ===", flush=True)
    t0 = time.time()
    done = 0
    passed = 0

    def _run_one(pair):
        nonlocal done, passed
        rec, gran = pair
        cand = fq.generate_one_granularity(rec, gran)
        cand["plan"] = rec.get("plan", "plan_a")
        cand["in_v5_124"] = rec.get("in_v5_124", True)
        cand["source_type"] = rec.get("source_type", "")
        cand["target_sp_dsl"] = rec.get("target_sp_dsl") or sp_dsl.board_json_to_sp_dsl(rec["target_json"])
        fq.append_jsonl(qwen_ckpt, cand)
        with fq.LOCK_STATS:
            done += 1
            if cand["audit"]["pass"]:
                passed += 1
            if done % 50 == 0 or done == len(todo):
                print(f"  [Qwen27] {done}/{len(todo)} | pass={passed} ({round(time.time()-t0,1)}s)", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(_run_one, todo))

    # Export clean SP-DSL final splits (train / val)
    q_all = fq.load_jsonl_dict(qwen_ckpt, "sample_id")
    by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": []}
    for bid, rec in anchors.items():
        if not rec.get("audit", {}).get("pass"):
            continue
        sp = rec.get("split", "train")
        if sp not in by_split:
            sp = "train"
        dsl = rec.get("target_sp_dsl") or sp_dsl.board_json_to_sp_dsl(rec["target_json"])
        by_split[sp].append({
            "sample_id": f"{bid}__L3_detailed",
            "board_id": bid,
            "split": sp,
            "source_type": rec.get("source_type"),
            "plan": rec.get("plan"),
            "in_v5_124": rec.get("in_v5_124"),
            "style_bucket": rec["style_bucket"],
            "instrument_family": rec["instrument_family"],
            "granularity": "L3_detailed",
            "generator": fq.ASTRA_MODEL,
            "user_prompt": rec["l3_caption_zh"],
            "target_cot": rec["l3_canonical_cot"],
            "target_pedalboard_json": rec["target_json"],
            "target_sp_dsl": dsl,
        })
        for gran in ("L1_underspecified", "L2_shuffled_colloquial", "L4_negative_exclusion"):
            qrec = q_all.get(f"{bid}__{gran}")
            if qrec and qrec.get("audit", {}).get("pass"):
                by_split[sp].append({
                    "sample_id": qrec["sample_id"],
                    "board_id": bid,
                    "split": sp,
                    "source_type": rec.get("source_type"),
                    "plan": rec.get("plan"),
                    "in_v5_124": rec.get("in_v5_124"),
                    "style_bucket": rec["style_bucket"],
                    "instrument_family": rec["instrument_family"],
                    "granularity": gran,
                    "generator": fq.QWEN_MODEL,
                    "user_prompt": qrec["user_prompt"],
                    "alt_paraphrases": qrec.get("alt_paraphrases", []),
                    "target_cot": qrec["target_cot"],
                    "target_pedalboard_json": rec["target_json"],
                    "target_sp_dsl": dsl,
                })

    for sp, rows in by_split.items():
        out_p = FINAL_DIR / f"{sp}_single_turn.jsonl"
        with out_p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  Exported {len(rows)} rows -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
