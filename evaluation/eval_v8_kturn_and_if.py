#!/usr/bin/env python3
"""
V8 Zero-Leakage Evaluator for:
  1. `test_if_mt_v8_probe.jsonl` (~120 1-step probes: atomic_remove, dir_single, dir_compound, mod_dir)
     reporting ISR, Inverted Rate, Untouched Preservation, Dead-FX Rate, and CoT<->DSL Faithfulness!
  2. `test_kturn_v8_probe.jsonl` (~65 unseen 3-turn dialogues, TRUE AUTOREGRESSIVE multi-turn rollout:
     feeds the model's OWN Turn-2 SP-DSL into Turn-3 history!) reporting:
     - T2 ISR & T3 ISR
     - Cumulative Constraint Retention (T2 lock preserved at T3)
     - Overshoot Midpoint Interpolation success
     - Rollback / Restore success
     - Topology Jump success
     - CoT Faithfulness & Dead-FX Rate!
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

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
from build_v8_multiturn_sft import (  # type: ignore
    HIGHGAIN_SWAP_AMPS,
    MOD_WET_DEPTH_SPECS,
    check_cot_faithfulness,
    detect_dead_dry_blocks,
)

CANON_PATH = ROOT / "lv2_env/canonical_aliases.json"
_AXIS_MAP = {
    "gain": GAIN_KNOB_SPECS,
    "high": HIGH_KNOB_SPECS,
    "bass": BASS_KNOB_SPECS,
    "wet":  WET_KNOB_SPECS,
    "mod":  MOD_WET_DEPTH_SPECS,
}
_HG_AMP_SET = {x[0] for x in HIGHGAIN_SWAP_AMPS} | {"GxBottleRocket", "GxVMK2", "GxShakaTube", "GxCreamMachine"}


def _pval(blocks: List[Dict[str, Any]], pl: str, kn: str) -> Optional[float]:
    for b in blocks:
        if b["plugin"] == pl:
            p = b.get("params") or {}
            if kn in p:
                return float(p[kn])
            df = sp_dsl.plugin_defaults(pl)
            return float(df[kn]) if kn in df else None
    return None


def _check_axis(prev_b: List[Dict[str, Any]], pred_b: List[Dict[str, Any]], axis: str, direction: str) -> Tuple[bool, bool]:
    spec_map = _AXIS_MAP[axis]
    p_by = {b["plugin"]: b for b in prev_b}
    u_by = {b["plugin"]: b for b in pred_b}
    hit = False
    inv = False
    for pl, pb in p_by.items():
        if pl not in u_by:
            continue
        if pl in spec_map:
            sym = spec_map[pl][0]
            v0 = _pval([pb], pl, sym)
            v1 = _pval([u_by[pl]], pl, sym)
            if v0 is not None and v1 is not None and abs(v1 - v0) > 1e-3:
                if (direction == "up" and v1 > v0) or (direction == "down" and v1 < v0):
                    hit = True
                else:
                    inv = True
        if axis == "gain" and pl == "GxUltraCab":
            v0 = _pval([pb], pl, "GAIN")
            v1 = _pval([u_by[pl]], pl, "GAIN")
            if v0 is not None and v1 is not None:
                if (direction == "down" and v1 - v0 > 0.02) or (direction == "up" and v1 - v0 < -0.02):
                    inv = True
    return hit, inv


def _extract_cot(txt: str) -> str:
    m = re.search(r"<think>(.*?)</think>", txt, flags=re.S)
    return m.group(1).strip() if m else ""


def _generate_batch(model, tok, msg_lists: List[List[Dict[str, str]]], batch_size: int = 32, max_new: int = 768) -> List[str]:
    prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msg_lists]
    outs: List[str] = []
    with torch.no_grad():
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i : i + batch_size]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=2800).to(model.device)
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
            in_len = enc["input_ids"].shape[1]
            for j in range(len(batch)):
                outs.append(tok.decode(gen[j][in_len:], skip_special_tokens=True))
    return outs


def eval_turn_meta(
    prev_blocks: List[Dict[str, Any]],
    pred_blocks: List[Dict[str, Any]],
    meta: Dict[str, Any],
    t1_blocks: List[Dict[str, Any]],
) -> Tuple[bool, bool]:
    """Evaluate a single turn in a 3-turn episode; returns (turn_pass, inverted)."""
    op = meta.get("op")
    if op == "remove":
        cat = meta["cat"]
        left = [b for b in pred_blocks if PLUGIN_TO_REM_CAT.get(b["plugin"]) == cat]
        return (len(left) == 0), False
    if op == "knob":
        h, inv = _check_axis(prev_blocks, pred_blocks, meta["axis"], meta["dir"])
        # Also verify cumulative lock from T2 if specified
        lock_cat = meta.get("locked_cat")
        if lock_cat and any(PLUGIN_TO_REM_CAT.get(b["plugin"]) == lock_cat for b in pred_blocks):
            return False, inv
        lock_pl = meta.get("locked_pl")
        if lock_pl:
            p0 = next((b.get("params") or {} for b in prev_blocks if b["plugin"] == lock_pl), None)
            p1 = next((b.get("params") or {} for b in pred_blocks if b["plugin"] == lock_pl), None)
            if p0 is not None and (p1 is None or p0 != p1):
                return False, inv
        return (h and not inv), inv
    if op == "interp":
        pl, kn = meta["plugin"], meta["knob"]
        v0 = _pval(t1_blocks, pl, kn)
        v_prev = _pval(prev_blocks, pl, kn)
        v_new = _pval(pred_blocks, pl, kn)
        if v0 is None or v_prev is None or v_new is None:
            return False, False
        lo, hi = min(v0, v_prev), max(v0, v_prev)
        # Strict check: moved back INTO the interval strictly between T1 and T2!
        inside = (lo < v_new < hi) and (abs(v_new - v_prev) > 0.01)
        return inside, False
    if op == "restore":
        pl = meta["plugin"]
        return any(b["plugin"] == pl for b in pred_blocks), False
    if op == "topo_add_drive":
        had_drv = any(PLUGIN_TO_REM_CAT.get(b["plugin"]) == "drive_fuzz" for b in prev_blocks)
        now_drv = any(PLUGIN_TO_REM_CAT.get(b["plugin"]) == "drive_fuzz" for b in pred_blocks)
        swapped_hg = any(b["plugin"] in _HG_AMP_SET for b in pred_blocks)
        return ((not had_drv and now_drv) or swapped_hg), False
    if op == "topo_swap_amp":
        old_amp = meta["old_amp"]
        swapped_hg = any(b["plugin"] in _HG_AMP_SET for b in pred_blocks) and not any(b["plugin"] == old_amp for b in pred_blocks)
        added_drv = any(PLUGIN_TO_REM_CAT.get(b["plugin"]) == "drive_fuzz" for b in pred_blocks)
        return (swapped_hg or added_drv), False
    return True, False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--if-probe", default=str(ROOT / "dataset/v8_multiturn_sp_dsl/test_if_mt_v8_probe.jsonl"))
    ap.add_argument("--kturn-probe", default=str(ROOT / "dataset/v8_multiturn_sp_dsl/test_kturn_v8_probe.jsonl"))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    t0 = time.time()
    host = eng.LV2LinuxEngine(force_rebuild=False)
    reg = json.loads(CANON_PATH.read_text(encoding="utf-8"))
    active_vocab = set(reg["active_canonical_vocab"])
    sys_prompt = get_system_prompt("sp_dsl")

    tok = AutoTokenizer.from_pretrained(args.model_dir, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.bfloat16, device_map="auto").eval()

    # --- Part 1: 1-Step V8 IF-MT Probe (~120 items incl. mod_dir) ---
    if_rows = [json.loads(l) for l in Path(args.if_probe).read_text(encoding="utf-8").splitlines() if l.strip()]
    if_msgs = [
        [{"role": "system", "content": sys_prompt}, {"role": "user", "content": format_multi_turn_user_msg(r["prev_pedalboard_json"], r["user_followup"], fmt="sp_dsl")}]
        for r in if_rows
    ]
    if_outs = _generate_batch(model, tok, if_msgs, batch_size=args.batch_size)

    if_stats: Dict[str, Counter] = defaultdict(Counter)
    if_pres: List[float] = []
    for r, out in zip(if_rows, if_outs):
        pm = r.get("probe_meta") or {}
        kind = pm.get("kind", "unknown")
        if_stats[kind]["n"] += 1
        if_stats["all"]["n"] += 1
        board, _ = sp_dsl.extract_board_from_text(out, allow_json_fallback=False)
        if board is None or not board.get("blocks"):
            continue
        di_key = calib.select_di_key(r["instrument_family"], r["style_bucket"])
        rend = calib.validate_and_render_calibrated(board, di_key=di_key, input_trim_db=0.0)
        if rend["ok"]:
            if_stats[kind]["lv2_ok"] += 1
            if_stats["all"]["lv2_ok"] += 1
        prev_b, pred_b = r["prev_pedalboard_json"]["blocks"], board["blocks"]
        if detect_dead_dry_blocks(pred_b):
            if_stats[kind]["dead_fx"] += 1
            if_stats["all"]["dead_fx"] += 1
        if not check_cot_faithfulness(_extract_cot(out), prev_b, pred_b, active_vocab, host):
            if_stats[kind]["cot_faithful"] += 1
            if_stats["all"]["cot_faithful"] += 1

        pres = float(env.minimal_edit_preservation_score(prev_b, pred_b, pm.get("must_preserve_plugins") or []))
        if_pres.append(pres)
        passed = False
        inv_flag = False
        if kind == "atomic_remove":
            cat = pm["must_remove_cat"]
            passed = (not any(PLUGIN_TO_REM_CAT.get(b["plugin"]) == cat for b in pred_b)) and (pres >= 0.99)
        elif kind in ("dir_single", "mod_dir"):
            h, inv_flag = _check_axis(prev_b, pred_b, pm["axis"], pm["direction"])
            passed = h and (not inv_flag) and (pres >= 0.95)
        elif kind == "dir_compound":
            ck = pm["compound_kind"]
            pairs = {
                "gain_dn_high_up": [("gain", "down"), ("high", "up")],
                "gain_up_high_dn": [("gain", "up"), ("high", "down")],
                "gain_dn_wet_dn":  [("gain", "down"), ("wet", "down")],
                "bass_dn_high_up": [("bass", "down"), ("high", "up")],
            }[ck]
            h1, i1 = _check_axis(prev_b, pred_b, pairs[0][0], pairs[0][1])
            h2, i2 = _check_axis(prev_b, pred_b, pairs[1][0], pairs[1][1])
            inv_flag = i1 or i2
            passed = h1 and h2 and (not inv_flag) and (pres >= 0.95)
        if passed:
            if_stats[kind]["pass"] += 1
            if_stats["all"]["pass"] += 1
        if inv_flag:
            if_stats[kind]["inverted"] += 1
            if_stats["all"]["inverted"] += 1

    # --- Part 2: True Autoregressive 3-Turn Full-Context Eval (`test_kturn_v8_probe.jsonl`) ---
    eps = [json.loads(l) for l in Path(args.kturn_probe).read_text(encoding="utf-8").splitlines() if l.strip()]
    # Turn 2: feed [sys, u1, gt_dsl_1, u2] -> model generates pred_2
    t2_msgs = [
        [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": ep["turns"][0]["user"]},
            {"role": "assistant", "content": sp_dsl.format_sp_dsl_fenced(ep["turns"][0]["sp_dsl"])},
            {"role": "user", "content": ep["turns"][1]["user"]},
        ]
        for ep in eps
    ]
    t2_outs = _generate_batch(model, tok, t2_msgs, batch_size=args.batch_size)

    # Turn 3 (TRUE AUTOREGRESSIVE!): feed model's OWN Turn-2 SP-DSL into Turn-3 history!
    t2_boards: List[Optional[Dict[str, Any]]] = []
    t3_msgs: List[List[Dict[str, str]]] = []
    for ep, m2, o2 in zip(eps, t2_msgs, t2_outs):
        b2, _ = sp_dsl.extract_board_from_text(o2, allow_json_fallback=False)
        t2_boards.append(b2)
        d2_code = sp_dsl.extract_sp_dsl_code(o2) or ep["turns"][0]["sp_dsl"]
        t3_msgs.append(m2 + [
            {"role": "assistant", "content": sp_dsl.format_sp_dsl_fenced(d2_code)},
            {"role": "user", "content": ep["turns"][2]["user"]},
        ])
    t3_outs = _generate_batch(model, tok, t3_msgs, batch_size=args.batch_size)

    kt_stats: Dict[str, Counter] = defaultdict(Counter)
    for ep, o2, b2, o3 in zip(eps, t2_outs, t2_boards, t3_outs):
        pat = ep["pattern"]
        kt_stats[pat]["n"] += 1
        kt_stats["all"]["n"] += 1
        b1_blocks = ep["turns"][0]["board"]["blocks"]
        b3, _ = sp_dsl.extract_board_from_text(o3, allow_json_fallback=False)

        t2_ok = False
        if b2 is not None and b2.get("blocks"):
            t2_ok, _ = eval_turn_meta(b1_blocks, b2["blocks"], ep["turns"][1]["meta"], b1_blocks)
            if not check_cot_faithfulness(_extract_cot(o2), b1_blocks, b2["blocks"], active_vocab, host):
                kt_stats["all"]["cot_faithful"] += 1
            if detect_dead_dry_blocks(b2["blocks"]):
                kt_stats["all"]["dead_fx"] += 1
        if t2_ok:
            kt_stats[pat]["t2_pass"] += 1
            kt_stats["all"]["t2_pass"] += 1

        t3_ok = False
        if b3 is not None and b3.get("blocks"):
            prev_for_t3 = b2["blocks"] if (b2 is not None and b2.get("blocks")) else b1_blocks
            t3_ok, _ = eval_turn_meta(prev_for_t3, b3["blocks"], ep["turns"][2]["meta"], b1_blocks)
            if not check_cot_faithfulness(_extract_cot(o3), prev_for_t3, b3["blocks"], active_vocab, host):
                kt_stats["all"]["cot_faithful"] += 1
            if detect_dead_dry_blocks(b3["blocks"]):
                kt_stats["all"]["dead_fx"] += 1
        if t3_ok:
            kt_stats[pat]["t3_pass"] += 1
            kt_stats["all"]["t3_pass"] += 1
        if t2_ok and t3_ok:
            kt_stats[pat]["both_pass"] += 1
            kt_stats["all"]["both_pass"] += 1

    n_if = max(1, if_stats["all"]["n"])
    n_kt = max(1, kt_stats["all"]["n"])
    summary = {
        "model_dir": args.model_dir,
        "elapsed_s": round(time.time() - t0, 1),
        "if_mt_v8": {
            "n": if_stats["all"]["n"],
            "overall_isr_pct": round(if_stats["all"]["pass"] / n_if * 100.0, 2),
            "lv2_ok_pct": round(if_stats["all"]["lv2_ok"] / n_if * 100.0, 2),
            "inverted_pct": round(if_stats["all"]["inverted"] / n_if * 100.0, 2),
            "dead_fx_pct": round(if_stats["all"]["dead_fx"] / n_if * 100.0, 2),
            "cot_faithful_pct": round(if_stats["all"]["cot_faithful"] / n_if * 100.0, 2),
            "mean_untouched_pres_pct": round(sum(if_pres) / max(1, len(if_pres)) * 100.0, 2),
            "by_kind": {
                k: {
                    "n": v["n"],
                    "isr_pct": round(v["pass"] / max(1, v["n"]) * 100.0, 2),
                    "inverted_pct": round(v["inverted"] / max(1, v["n"]) * 100.0, 2),
                    "cot_faithful_pct": round(v["cot_faithful"] / max(1, v["n"]) * 100.0, 2),
                }
                for k, v in if_stats.items() if k != "all"
            },
        },
        "kturn_autoregressive_3turn": {
            "n_episodes": kt_stats["all"]["n"],
            "t2_isr_pct": round(kt_stats["all"]["t2_pass"] / n_kt * 100.0, 2),
            "t3_isr_pct": round(kt_stats["all"]["t3_pass"] / n_kt * 100.0, 2),
            "joint_t2_t3_pct": round(kt_stats["all"]["both_pass"] / n_kt * 100.0, 2),
            "cot_faithful_pct": round(kt_stats["all"]["cot_faithful"] / max(1, 2 * n_kt) * 100.0, 2),
            "dead_fx_pct": round(kt_stats["all"]["dead_fx"] / max(1, 2 * n_kt) * 100.0, 2),
            "by_pattern": {
                k: {
                    "n": v["n"],
                    "t2_pct": round(v["t2_pass"] / max(1, v["n"]) * 100.0, 2),
                    "t3_pct": round(v["t3_pass"] / max(1, v["n"]) * 100.0, 2),
                    "joint_pct": round(v["both_pass"] / max(1, v["n"]) * 100.0, 2),
                }
                for k, v in kt_stats.items() if k != "all"
            },
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
