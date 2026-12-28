#!/usr/bin/env python3
"""
Deterministic Instruction-Following & Anti-Inversion Multi-Turn Probe Evaluator (`IF-MT Probe`).

Evaluates any PedaLM checkpoint on `dataset/v7_6_mt_recovered_sp_dsl/test_if_mt_probe.jsonl`
(zero-leakage boards strictly from `test_single_turn.jsonl`), reporting:
  1. Atomic Removal ISR (`不要混响` / `去掉延迟` / ... -> target category 100% gone + untouched preserved)
  2. Explicit Knob Direction Accuracy (`把gain拉低`, `把treble拉高`, ... -> exact direction & zero inversion)
  3. Zero Opposite-Direction Rate (never raises ANY gain knob when asked to lower gain, etc.)
  4. Compound 2-Axis Joint Accuracy (`目前有点失真感，把gain拉低，然后高频再突出一些` -> both axes right!)
  5. Untouched Preservation & LV2 QC.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_level_calib as calib  # type: ignore
import lv2_engine_linux as eng  # type: ignore
import lv2_rl_env as env  # type: ignore
import sp_dsl  # type: ignore
from pack_sft_dataset import format_multi_turn_user_msg, get_system_prompt  # type: ignore
from build_v7_6_mt_recovery import (  # type: ignore
    BASS_KNOB_SPECS,
    GAIN_KNOB_SPECS,
    HIGH_KNOB_SPECS,
    PLUGIN_TO_REM_CAT,
    WET_KNOB_SPECS,
)


def _param_val(board_blocks: List[Dict[str, Any]], plugin: str, knob: str, host: eng.LV2LinuxEngine) -> Optional[float]:
    for b in board_blocks:
        if b["plugin"] == plugin:
            p = b.get("params") or {}
            if knob in p:
                return float(p[knob])
            df = sp_dsl.plugin_defaults(plugin)
            return float(df[knob]) if knob in df else None
    return None


def _check_axis_dir(
    prev_blocks: List[Dict[str, Any]],
    pred_blocks: List[Dict[str, Any]],
    axis: str,
    direction: str,
    host: eng.LV2LinuxEngine,
) -> Tuple[bool, bool]:
    """
    Checks across ALL plugins in the chain matching `axis`:
      - hit: at least one matching knob moved cleanly in `direction`
      - inverted: ANY matching knob (or GxUltraCab.GAIN for gain axis) moved in the OPPOSITE direction!
    """
    spec_map = {
        "gain": GAIN_KNOB_SPECS,
        "high": HIGH_KNOB_SPECS,
        "bass": BASS_KNOB_SPECS,
        "wet":  WET_KNOB_SPECS,
    }[axis]

    prev_by_pl = {b["plugin"]: b for b in prev_blocks}
    pred_by_pl = {b["plugin"]: b for b in pred_blocks}
    hit = False
    inverted = False

    for pl, pb in prev_by_pl.items():
        if pl not in pred_by_pl:
            continue
        if pl in spec_map:
            sym = spec_map[pl][0]
            v_old = _param_val([pb], pl, sym, host)
            v_new = _param_val([pred_by_pl[pl]], pl, sym, host)
            if v_old is not None and v_new is not None:
                dv = v_new - v_old
                if abs(dv) > 1e-3:
                    if (direction == "up" and dv > 0) or (direction == "down" and dv < 0):
                        hit = True
                    else:
                        inverted = True
        # Extra check for Screenshot #2 bug: lowering gain must NEVER raise GxUltraCab.GAIN!
        if axis == "gain" and pl == "GxUltraCab":
            v_old = _param_val([pb], pl, "GAIN", host)
            v_new = _param_val([pred_by_pl[pl]], pl, "GAIN", host)
            if v_old is not None and v_new is not None:
                dv = v_new - v_old
                if (direction == "down" and dv > 0.02) or (direction == "up" and dv < -0.02):
                    inverted = True

    return hit, inverted


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--probe-jsonl", default=str(ROOT / "dataset/v7_6_mt_recovered_sp_dsl/test_if_mt_probe.jsonl"))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    t0 = time.time()
    host = eng.LV2LinuxEngine(force_rebuild=False)
    rows = [json.loads(l) for l in Path(args.probe_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    sys_prompt = get_system_prompt("sp_dsl")

    tok = AutoTokenizer.from_pretrained(args.model_dir, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, dtype=torch.bfloat16, device_map="auto"
    ).eval()

    prompts = []
    for r in rows:
        um = format_multi_turn_user_msg(r["prev_pedalboard_json"], r["user_followup"], fmt="sp_dsl")
        txt = tok.apply_chat_template(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": um}],
            tokenize=False,
            add_generation_prompt=True,
        )
        prompts.append(txt)

    outputs: List[str] = []
    with torch.no_grad():
        for i in range(0, len(prompts), args.batch_size):
            batch = prompts[i : i + args.batch_size]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
            gen = model.generate(
                **enc,
                max_new_tokens=768,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
            in_len = enc["input_ids"].shape[1]
            for j in range(len(batch)):
                outputs.append(tok.decode(gen[j][in_len:], skip_special_tokens=True))

    stats: Dict[str, Counter] = defaultdict(Counter)
    pres_vals: List[float] = []
    details: List[Dict[str, Any]] = []

    for r, out_txt in zip(rows, outputs):
        pm = r.get("probe_meta") or {}
        kind = pm.get("kind", "unknown")
        stats[kind]["n"] += 1
        stats["all"]["n"] += 1

        board, err = sp_dsl.extract_board_from_text(out_txt, allow_json_fallback=False)
        if board is None or not board.get("blocks"):
            details.append({"pair_id": r["pair_id"], "kind": kind, "followup": r["user_followup"], "ok": False, "err": err})
            continue

        di_key = calib.select_di_key(r["instrument_family"], r["style_bucket"])
        rend = calib.validate_and_render_calibrated(board, di_key=di_key, input_trim_db=0.0)
        lv2_ok = bool(rend["ok"])
        if lv2_ok:
            stats[kind]["lv2_ok"] += 1
            stats["all"]["lv2_ok"] += 1

        prev_blocks = r["prev_pedalboard_json"]["blocks"]
        pred_blocks = board["blocks"]
        pres = float(env.minimal_edit_preservation_score(prev_blocks, pred_blocks, pm.get("must_preserve_plugins") or []))
        pres_vals.append(pres)

        passed = False
        inv_flag = False
        if kind == "atomic_remove":
            cat = pm["must_remove_cat"]
            rem_left = [b["plugin"] for b in pred_blocks if PLUGIN_TO_REM_CAT.get(b["plugin"]) == cat]
            passed = (len(rem_left) == 0) and (pres >= 0.99)
        elif kind == "dir_single":
            hit, inv_flag = _check_axis_dir(prev_blocks, pred_blocks, pm["axis"], pm["direction"], host)
            passed = hit and (not inv_flag) and (pres >= 0.95)
        elif kind == "dir_compound":
            ck = pm["compound_kind"]
            axis_pairs = {
                "gain_dn_high_up": [("gain", "down"), ("high", "up")],
                "gain_up_high_dn": [("gain", "up"), ("high", "down")],
                "gain_dn_wet_dn":  [("gain", "down"), ("wet", "down")],
                "bass_dn_high_up": [("bass", "down"), ("high", "up")],
            }[ck]
            h1, i1 = _check_axis_dir(prev_blocks, pred_blocks, axis_pairs[0][0], axis_pairs[0][1], host)
            h2, i2 = _check_axis_dir(prev_blocks, pred_blocks, axis_pairs[1][0], axis_pairs[1][1], host)
            inv_flag = i1 or i2
            passed = h1 and h2 and (not inv_flag) and (pres >= 0.95)

        if passed:
            stats[kind]["pass"] += 1
            stats["all"]["pass"] += 1
        if inv_flag:
            stats[kind]["inverted"] += 1
            stats["all"]["inverted"] += 1
        details.append({
            "pair_id": r["pair_id"],
            "kind": kind,
            "followup": r["user_followup"],
            "lv2_ok": lv2_ok,
            "pass": passed,
            "inverted": inv_flag,
            "pres": round(pres, 4),
        })

    summary = {
        "model_dir": args.model_dir,
        "elapsed_s": round(time.time() - t0, 1),
        "overall_isr": round(stats["all"]["pass"] / max(1, stats["all"]["n"]) * 100.0, 2),
        "overall_lv2_ok": round(stats["all"]["lv2_ok"] / max(1, stats["all"]["n"]) * 100.0, 2),
        "overall_inverted_rate": round(stats["all"]["inverted"] / max(1, stats["all"]["n"]) * 100.0, 2),
        "mean_untouched_pres": round(sum(pres_vals) / max(1, len(pres_vals)) * 100.0, 2),
        "by_kind": {
            k: {
                "n": v["n"],
                "isr_pct": round(v["pass"] / max(1, v["n"]) * 100.0, 2),
                "inverted_pct": round(v["inverted"] / max(1, v["n"]) * 100.0, 2),
                "lv2_ok_pct": round(v["lv2_ok"] / max(1, v["n"]) * 100.0, 2),
            }
            for k, v in stats.items() if k != "all"
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps({"summary": summary, "details": details}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
