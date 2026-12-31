#!/usr/bin/env python3
"""Build CPU-only controlled Full-140 Phase C ablation SFT packs from `packed_qwen06b_v3_3_full140_sp`:

  1. `packed_qwen06b_v3_3_abl_nocot`   : w/o Pedal-Isolated CoT (identical 27,380 train / 333 val & 206 Hybrid-Hammer catalogs, strips <think>...</think>)
  2. `packed_qwen06b_v3_3_abl_nocard`  : w/o Psychoacoustic Card (identical 27,380 train / 333 val & Hybrid-Hammer structure, raw schema-only cards)
  3. `packed_qwen06b_v3_3_abl_nohammer`: w/o Hybrid Hammer (runs `build_sft_v33_full140.py --no-hammer` -> 27,380 train / 333 val all on fixed canonical Full-140!)

Runs 100% on CPU (~15s total, 0 MiB GPU) with strict Tier-1 deterministic verification!
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import sp_dsl  # type: ignore
from ablation_prompt_utils import (  # type: ignore
    apply_no_cot_prompt,
    apply_raw_schema_prompt,
    strip_think_from_completion,
)

SRC_PACK = ROOT / "dataset/packed_qwen06b_v3_3_full140_sp"
OUT_NOCOT = ROOT / "dataset/packed_qwen06b_v3_3_abl_nocot"
OUT_NOCARD = ROOT / "dataset/packed_qwen06b_v3_3_abl_nocard"
OUT_NOHAMMER = ROOT / "dataset/packed_qwen06b_v3_3_abl_nohammer"


def _verify_pack(pack_dir: Path, expect_cot: bool, expect_raw_schema: bool) -> Dict[str, Any]:
    cats = json.loads((pack_dir / "catalogs.json").read_text(encoding="utf-8"))
    tr = [json.loads(l) for l in (pack_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    va = [json.loads(l) for l in (pack_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # Verify catalogs
    for cid, obj in cats.items():
        sp = obj["system_prompt"]
        if expect_raw_schema:
            assert "↓反" not in sp and "↑" not in sp, f"{cid} still has polarity arrows!"
            assert "【" not in sp, f"{cid} still has psychoacoustic PV3 tags!"
        if not expect_cot:
            assert "<think>" not in sp, f"{cid} still asks for <think>!"

    # Verify 100% of rows parse cleanly and match expected CoT / schema invariants
    bad_dsl = bad_cot = 0
    for r in tr + va:
        comp = r["completion"]
        has_think = "<think>" in comp or "</think>" in comp
        if expect_cot and not has_think:
            bad_cot += 1
        if (not expect_cot) and has_think:
            bad_cot += 1
        b, _ = sp_dsl.extract_board_from_text(comp, allow_json_fallback=False)
        if not b or not b.get("blocks"):
            bad_dsl += 1
    assert bad_dsl == 0, f"{pack_dir}: bad_dsl={bad_dsl}"
    assert bad_cot == 0, f"{pack_dir}: bad_cot={bad_cot}"

    sample_sp = next(iter(cats.values()))["system_prompt"]
    sample_lines = [ln for ln in sample_sp.splitlines() if ln.startswith("[") or ln.startswith("  ")][:6]
    return {
        "dir": str(pack_dir),
        "n_catalogs": len(cats),
        "n_train": len(tr),
        "n_val": len(va),
        "bad_dsl": bad_dsl,
        "bad_cot": bad_cot,
        "sample_card_lines": sample_lines,
        "sample_comp_head": tr[0]["completion"][:140],
    }


def main() -> None:
    t0 = time.time()
    src_cats = json.loads((SRC_PACK / "catalogs.json").read_text(encoding="utf-8"))
    src_tr = [json.loads(l) for l in (SRC_PACK / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    src_va = [json.loads(l) for l in (SRC_PACK / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    src_meta = json.loads((SRC_PACK / "meta.json").read_text(encoding="utf-8"))

    # 1) w/o Pedal-Isolated CoT
    OUT_NOCOT.mkdir(parents=True, exist_ok=True)
    nocot_cats = {cid: {"system_prompt": apply_no_cot_prompt(obj["system_prompt"])} for cid, obj in src_cats.items()}
    nocot_tr = [{**r, "completion": strip_think_from_completion(r["completion"])} for r in src_tr]
    nocot_va = [{**r, "completion": strip_think_from_completion(r["completion"])} for r in src_va]
    (OUT_NOCOT / "catalogs.json").write_text(json.dumps(nocot_cats, ensure_ascii=False), encoding="utf-8")
    (OUT_NOCOT / "train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in nocot_tr) + "\n", encoding="utf-8")
    (OUT_NOCOT / "val.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in nocot_va) + "\n", encoding="utf-8")
    rep_nocot = _verify_pack(OUT_NOCOT, expect_cot=False, expect_raw_schema=False)
    (OUT_NOCOT / "meta.json").write_text(json.dumps({**src_meta, "ablation": "no_cot", "verify": rep_nocot}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[1/3] Built & Verified w/o CoT:", json.dumps(rep_nocot, ensure_ascii=False), flush=True)

    # 2) w/o Psychoacoustic Card (Raw Schema Only)
    OUT_NOCARD.mkdir(parents=True, exist_ok=True)
    nocard_cats = {cid: {"system_prompt": apply_raw_schema_prompt(obj["system_prompt"])} for cid, obj in src_cats.items()}
    (OUT_NOCARD / "catalogs.json").write_text(json.dumps(nocard_cats, ensure_ascii=False), encoding="utf-8")
    (OUT_NOCARD / "train.jsonl").write_text((SRC_PACK / "train.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
    (OUT_NOCARD / "val.jsonl").write_text((SRC_PACK / "val.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
    rep_nocard = _verify_pack(OUT_NOCARD, expect_cot=True, expect_raw_schema=True)
    (OUT_NOCARD / "meta.json").write_text(json.dumps({**src_meta, "ablation": "no_card_raw_schema", "verify": rep_nocard}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[2/3] Built & Verified w/o Psychoacoustic Card:", json.dumps(rep_nocard, ensure_ascii=False), flush=True)

    # 3) w/o Hybrid Hammer (Fixed Canonical Full-140)
    cmd = [
        sys.executable,
        str(ROOT / "scripts/build_sft_v33_full140.py"),
        "--no-hammer",
        "--out-dir",
        str(OUT_NOHAMMER),
    ]
    subprocess.run(cmd, check=True)
    rep_nohm = _verify_pack(OUT_NOHAMMER, expect_cot=True, expect_raw_schema=False)
    print("[3/3] Built & Verified w/o Hybrid Hammer:", json.dumps(rep_nohm, ensure_ascii=False), flush=True)

    print(f"\nALL 3 PHASE-C ABLATION PACKS READY in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
