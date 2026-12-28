#!/usr/bin/env python3
"""
V8 Full-Context Multi-Turn Anchored Anti-Collapse GRPO (2x RTX 5090 DDP, TRL 1.14.2).

Combines the proven V7.5/V7.6 zero-collapse core with ALL 4 Deterministic Hard Gates & Full-Context
2-4 Turn Conversational RL:
  - Prompt Mix (1,400 paired LV2-rendered targets, zero val/test leakage):
      * 350 ST (stratified, zero dead-dry / bare-single)
      * 450 1-Step MT (all 11 tiers incl. atomic_remove, dir_contrast, mod_contrast, dir_compound)
      * 600 Full-Context 2-4 Turn Chat Prefixes ([sys, u1, a1_dsl, u2, a2_dsl, ..., u_t])
        covering seq_multi_intent, overshoot_interp, rollback_restore, topo_jump, mod_polish!
  - Gate 1: Hygiene + Dead-FX / 100%-Dry Gate + Bare Single-Block Stompbox Gate
  - Gate 2: Target-Slot Routing + Explicit Removal + Bidirectional Anti-Inversion + K-Turn Pattern Gate
  - Gate 3: CoT <-> DSL Faithfulness Gate (0 phantom plugins, 0 self-contradictions, 0 OOB CoT numbers)
  - Gate 4: Anti-Collapse Multi-Solution Reward:
      * Flat-Top Bandwidth ST Phi (<= 0.14 plateau)
      * Feasible-Gated Anti-Popularity Amp Balancing
      * SFT-Mix (0.20 Forward-KL) + KL beta=0.15 (Reverse-KL) + DAPO + clip_higher (epsilon_high=0.28)
      * Amp-Only DiversityGuardCallback (monitors AMP top-1 share, NEVER false-alarming on DragonflyPlate!)
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_level_calib as calib  # type: ignore
import lv2_engine_linux as eng  # type: ignore
import lv2_rl_env as env  # type: ignore
import sp_dsl  # type: ignore
from build_v7_6_mt_recovery import (  # type: ignore
    AMP_PLUGINS,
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
    is_bare_non_amp_chain,
)

CANON_PATH = ROOT / "lv2_env/canonical_aliases.json"

_GT_CACHE: Dict[str, Dict[str, Any]] = {}
_REG: Dict[str, Any] = {}
_WORKER_HOST: Optional[eng.LV2LinuxEngine] = None

_AXIS_SPECS = {
    "gain": GAIN_KNOB_SPECS,
    "high": HIGH_KNOB_SPECS,
    "bass": BASS_KNOB_SPECS,
    "wet":  WET_KNOB_SPECS,
    "mod":  MOD_WET_DEPTH_SPECS,
}
_HG_AMP_SET = {x[0] for x in HIGHGAIN_SWAP_AMPS} | {"GxBottleRocket", "GxVMK2", "GxShakaTube", "GxCreamMachine"}


def _load_registry() -> Dict[str, Any]:
    reg = json.loads(CANON_PATH.read_text(encoding="utf-8"))
    active = set(reg["active_canonical_vocab"])
    raw_dup = reg.get("duplicate_consolidation") or {}
    dup_map = {k: (v["target"] if isinstance(v, dict) else str(v)) for k, v in raw_dup.items()}
    return {
        "active": active,
        "active_lower": {x.lower(): x for x in active},
        "zombies": set(reg.get("retired_zombies_and_toys") or []),
        "dup_map": dup_map,
        "dup_lower": {k.lower(): v for k, v in dup_map.items()},
        "legacy_map": dict(reg.get("all_legacy_to_canonical") or reg.get("legacy_to_canonical") or {}),
        "legacy_lower": {k.lower(): v for k, v in (reg.get("all_legacy_to_canonical") or reg.get("legacy_to_canonical") or {}).items()},
        "core_knobs": {k: set(v) for k, v in (reg.get("core_knobs") or {}).items()},
    }


def _detect_think_loop(text: str) -> bool:
    if "<think>" not in text or "</think>" not in text:
        return True
    m = re.search(r"<think>(.*?)</think>", text, flags=re.S)
    if not m:
        return True
    cot = m.group(1).strip()
    if len(cot) < 20 or len(cot) > 2000:
        return True
    if len(cot) >= 120:
        seen: Counter = Counter()
        for i in range(0, len(cot) - 28, 12):
            g = cot[i : i + 28]
            seen[g] += 1
            if seen[g] >= 4:
                return True
    sents = [s.strip() for s in re.split(r"[。！？\n]+", cot) if len(s.strip()) >= 12]
    if sents and Counter(sents).most_common(1)[0][1] >= 3:
        return True
    return False


def _pval(blocks: List[Dict[str, Any]], plugin: str, knob: str) -> Optional[float]:
    for b in blocks:
        if b["plugin"] == plugin:
            p = b.get("params") or {}
            if knob in p:
                return float(p[knob])
            df = sp_dsl.plugin_defaults(plugin)
            return float(df[knob]) if knob in df else None
    return None


def _check_axis_direction(
    prev_blocks: List[Dict[str, Any]],
    pred_blocks: List[Dict[str, Any]],
    axis: str,
    direction: str,
) -> Tuple[bool, bool]:
    spec_map = _AXIS_SPECS[axis]
    p_by = {b["plugin"]: b for b in prev_blocks}
    u_by = {b["plugin"]: b for b in pred_blocks}
    hit = False
    inverted = False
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
                    inverted = True
        if axis == "gain" and pl == "GxUltraCab":
            v0 = _pval([pb], pl, "GAIN")
            v1 = _pval([u_by[pl]], pl, "GAIN")
            if v0 is not None and v1 is not None:
                if (direction == "down" and v1 - v0 > 0.02) or (direction == "up" and v1 - v0 < -0.02):
                    inverted = True
    return hit, inverted


def _infer_target_slot_cats(prev_blocks: List[Dict[str, Any]], gt_blocks: List[Dict[str, Any]], followup: str) -> List[str]:
    """If user explicitly targets chorus/mod/reverb/delay/comp AND GT modifies that category, enforce routing!"""
    prev_map = {b["plugin"]: b.get("params", {}) for b in prev_blocks}
    gt_map = {b["plugin"]: b.get("params", {}) for b in gt_blocks}
    fu = followup or ""
    # Strip preservation clauses ("保留合唱" / "混响别动") so we don't demand modifying a preserved slot!
    fu_clean = re.sub(r"[^，。；,;]*(保留|留着|维持|保持|不变|别动)[^，。；,;]*", "", fu)
    cat_pats = {
        "modulation": r"(合唱|chorus|移相|phaser|镶边|flanger|颤音|tremolo|调制)",
        "reverb":     r"(混响|reverb)",
        "delay":      r"(延迟|回声|delay|echo)",
        "comp_gate":  r"(压缩|comp|噪声门|gate)",
    }
    req_cats: List[str] = []
    for cat, pat in cat_pats.items():
        if not re.search(pat, fu_clean, re.I):
            continue
        prev_c = [b["plugin"] for b in prev_blocks if PLUGIN_TO_REM_CAT.get(b["plugin"]) == cat]
        if not prev_c:
            continue
        # Confirm GT actually changed or removed a plugin in `cat`
        gt_changed = any((pl not in gt_map) or (gt_map[pl] != prev_map[pl]) for pl in prev_c)
        if gt_changed:
            req_cats.append(cat)
    return req_cats


def _infer_mt_spec(it: Dict[str, Any]) -> Tuple[List[str], List[Tuple[str, str]], List[str]]:
    prev_b = it["prev_board"].get("blocks", [])
    gt_b = it["gt_board"].get("blocks", [])
    prev_cats = Counter(PLUGIN_TO_REM_CAT[b["plugin"]] for b in prev_b if b["plugin"] in PLUGIN_TO_REM_CAT)
    gt_cats = Counter(PLUGIN_TO_REM_CAT[b["plugin"]] for b in gt_b if b["plugin"] in PLUGIN_TO_REM_CAT)

    must_rem: List[str] = []
    et = it.get("edit_tier", "")
    kmeta = it.get("kturn_meta") or {}
    if et in ("tier3_atomic_remove", "tier3_add_remove", "tier5_compound_struct_param") or kmeta.get("op") == "remove":
        for cat, cnt in prev_cats.items():
            if cnt > 0 and gt_cats.get(cat, 0) == 0:
                must_rem.append(cat)

    exp_axes: List[Tuple[str, str]] = []
    if et in ("tier1_dir_contrast", "tier4_dir_compound", "tier1_mod_contrast"):
        for op in (it.get("ops") or []):
            if not isinstance(op, dict) or op.get("op_type") != "param":
                continue
            pl = op.get("plugin", "")
            for sym, ch in (op.get("changes") or {}).items():
                if not isinstance(ch, dict) or "from" not in ch or "to" not in ch:
                    continue
                dv = float(ch["to"]) - float(ch["from"])
                if abs(dv) <= 1e-4:
                    continue
                direction = "up" if dv > 0 else "down"
                for axis, spec_map in _AXIS_SPECS.items():
                    if pl in spec_map and spec_map[pl][0] == sym:
                        if (axis, direction) not in exp_axes:
                            exp_axes.append((axis, direction))
                        break
    elif kmeta.get("op") == "knob" and kmeta.get("axis") in _AXIS_SPECS:
        exp_axes.append((kmeta["axis"], kmeta["dir"]))

    slot_cats = _infer_target_slot_cats(prev_b, gt_b, it.get("user_followup", ""))
    return must_rem, exp_axes, slot_cats


def _prerender_chunk(items: List[Dict[str, Any]]) -> List[Tuple[str, Dict[str, Any]]]:
    out: List[Tuple[str, Dict[str, Any]]] = []
    for it in items:
        pid = it["prompt_id"]
        di_key = calib.select_di_key(it["instrument_family"], it["style_bucket"])
        _, _, sr, act_sec = calib.get_calibrated_engine_and_di(di_key)
        gt_r = calib.validate_and_render_calibrated(it["gt_board"], di_key=di_key, input_trim_db=0.0)
        if not gt_r["ok"]:
            continue
        entry: Dict[str, Any] = {
            "task": it["task"],
            "edit_tier": it.get("edit_tier", ""),
            "style_bucket": it["style_bucket"],
            "di_key": di_key,
            "sr": sr,
            "act_sec": act_sec,
            "gt_audio": gt_r["audio"].astype(np.float32),
            "gt_metrics": gt_r["metrics"],
            "user_followup": it.get("user_followup", ""),
        }
        if it["task"] != "single_turn":
            prev_r = calib.validate_and_render_calibrated(it["prev_board"], di_key=di_key, input_trim_db=0.0)
            if not prev_r["ok"]:
                continue
            d_prev = env.composite_sound_matching_distance(
                prev_r["audio"], prev_r["metrics"], gt_r["audio"], gt_r["metrics"], sr=sr, act_sec=act_sec
            )
            gt_map = {b["plugin"]: b.get("params", {}) for b in it["gt_board"].get("blocks", [])}
            exp_pres = [
                b["plugin"]
                for b in it["prev_board"].get("blocks", [])
                if b["plugin"] in gt_map and gt_map[b["plugin"]] == b.get("params", {})
            ]
            must_rem, exp_axes, slot_cats = _infer_mt_spec(it)
            entry["prev_audio"] = prev_r["audio"].astype(np.float32)
            entry["prev_metrics"] = prev_r["metrics"]
            entry["phi_prev"] = float(d_prev["phi"])
            entry["prev_c"] = [{"plugin": b["plugin"], "params": b.get("params", {})} for b in it["prev_board"]["blocks"]]
            entry["exp_pres"] = exp_pres
            entry["must_remove_cats"] = must_rem
            entry["expected_axes"] = exp_axes
            entry["target_slot_cats"] = slot_cats
            if it.get("kturn_meta"):
                entry["kturn_meta"] = it["kturn_meta"]
            if it.get("t1_blocks"):
                entry["t1_blocks"] = it["t1_blocks"]
        out.append((pid, entry))
    return out


def _score_one_worker(arg: Tuple[str, str]) -> Dict[str, Any]:
    global _WORKER_HOST
    if _WORKER_HOST is None:
        _WORKER_HOST = eng.LV2LinuxEngine(force_rebuild=False)
    host = _WORKER_HOST
    reg = _REG

    completion_text, prompt_id = arg
    ref = _GT_CACHE.get(prompt_id)
    info: Dict[str, Any] = {
        "reward": -2.5,
        "task": ref["task"] if ref else "unknown",
        "parse_ok": False,
        "hygiene_ok": False,
        "undef_node": False,
        "bad_param": False,
        "dead_fx": False,
        "cot_unfaithful": False,
        "if_fail": False,
        "inverted": False,
        "lv2_ok": False,
        "phi": None,
        "plugins": [],
        "amps": [],
    }
    if ref is None:
        return info

    text = completion_text.strip()
    think_loop = _detect_think_loop(text)
    dsl_code = sp_dsl.extract_sp_dsl_code(text)
    if not dsl_code:
        return info

    board, _ = sp_dsl.extract_board_from_text(text, allow_json_fallback=False)
    if board is None or not board.get("blocks"):
        return info
    info["parse_ok"] = True
    blocks = board["blocks"]
    used_names = [str(b.get("plugin", "")).strip() for b in blocks]
    info["plugins"] = used_names
    info["amps"] = [nm for nm in used_names if nm in AMP_PLUGINS]

    # --- Gate 1: Hygiene + Dead-FX / 100%-Dry + Bare Single-Block Gate ---
    n_undef = n_zombie = n_dup = n_legacy = n_case = 0
    n_bad_param = n_fixed_param = n_oob_param = n_non_core = 0
    fused_syntax = False

    for line in dsl_code.splitlines():
        m_p = re.search(r"\(([^)]*)\)", line)
        if m_p and m_p.group(1).strip():
            for tok in m_p.group(1).split(","):
                tok = tok.strip()
                if tok and "=" not in tok:
                    fused_syntax = True

    for b in blocks:
        nm = str(b.get("plugin", "")).strip()
        if nm in reg["active"]:
            pass
        elif nm in reg["zombies"]:
            n_zombie += 1
        elif nm in reg["dup_map"] or nm.lower() in reg["dup_lower"]:
            n_dup += 1
        elif nm in reg["legacy_map"] or nm.lower() in reg["legacy_lower"]:
            n_legacy += 1
        elif nm.lower() in reg["active_lower"]:
            n_case += 1
        else:
            n_undef += 1

        try:
            meta = host.resolve(nm)
        except Exception:
            if nm not in reg["zombies"]:
                n_undef += 1
            continue

        fixed_p = set((meta.get("fixed_params") or {}).keys())
        allowed_core = reg["core_knobs"].get(nm)
        by_sym = {p["symbol"]: p for p in meta["ports"] if p["kind"] == eng.PORT_CTRL_IN}
        for k, v in (b.get("params") or {}).items():
            pi = by_sym.get(str(k).strip())
            if pi is None:
                n_bad_param += 1
                continue
            if pi["symbol"] in fixed_p:
                n_fixed_param += 1
                continue
            try:
                fv = float(v)
                if not math.isfinite(fv):
                    n_bad_param += 1
                    continue
            except Exception:
                n_bad_param += 1
                continue
            lo, hi = pi.get("min"), pi.get("max")
            if (lo is not None and fv < float(lo) - 1e-3) or (hi is not None and fv > float(hi) + 1e-3):
                n_oob_param += 1
            if allowed_core is not None and pi["symbol"] not in allowed_core:
                n_non_core += 1

    info["undef_node"] = bool(n_undef > 0 or n_zombie > 0)
    info["bad_param"] = bool(n_bad_param > 0 or n_fixed_param > 0 or n_oob_param > 0 or fused_syntax)
    if n_undef > 0 or n_zombie > 0:
        info["reward"] = round(max(-3.0, -2.0 - 0.4 * (n_undef + n_zombie - 1)), 4)
        return info

    dead_issues = detect_dead_dry_blocks(blocks)
    bare_st = (ref["task"] == "single_turn") and is_bare_non_amp_chain(blocks)
    info["dead_fx"] = bool(dead_issues)

    hyg_pen = (
        1.0 * n_dup + 0.8 * n_legacy + 0.35 * n_case
        + 0.70 * n_bad_param + 0.70 * n_fixed_param + 0.35 * n_oob_param + 0.30 * n_non_core
        + (0.80 if fused_syntax else 0.0)
        + (1.00 if think_loop else 0.0)
        + (0.85 if dead_issues else 0.0)
        + (0.85 if bare_st else 0.0)
    )
    hyg_pen = min(2.4, hyg_pen)
    info["hygiene_ok"] = (hyg_pen == 0.0)

    # --- Calibrated LV2 Render ---
    pr = calib.validate_and_render_calibrated(board, di_key=ref["di_key"], input_trim_db=0.0)
    if not pr["ok"]:
        info["reward"] = round(max(-3.0, -2.0 - 0.3 * hyg_pen), 4)
        return info
    info["lv2_ok"] = True

    d_gt = env.composite_sound_matching_distance(
        pr["audio"], pr["metrics"], ref["gt_audio"], ref["gt_metrics"], sr=ref["sr"], act_sec=ref["act_sec"]
    )
    phi = float(d_gt["phi"])
    info["phi"] = round(phi, 4)

    # --- Gate 3: CoT <-> DSL Faithfulness Gate (0 phantom plugins, 0 self-contradict, 0 OOB CoT) ---
    m_cot = re.search(r"<think>(.*?)</think>", text, flags=re.S)
    cot = m_cot.group(1).strip() if m_cot else ""
    prev_for_faith = ref.get("prev_c", [])
    faith_issues = check_cot_faithfulness(cot, prev_for_faith, blocks, reg["active"], host) if (cot and not think_loop) else ["missing_cot"]
    info["cot_unfaithful"] = bool(faith_issues)
    cot_score = 0.0
    if faith_issues:
        cot_score = -0.85
    else:
        covered = sum(1 for nm in used_names if nm in cot)
        if 40 <= len(cot) <= 950 and covered == len(used_names):
            cot_score = 0.15
        elif covered < len(used_names):
            cot_score = -0.20

    # --- Task-Specific Acoustic + Gate 2 Compliance Scoring ---
    if ref["task"] == "single_turn":
        # Flat-top bandwidth Phi reward (<= 0.14 plateau prevents intra-mode collapse!)
        if phi <= 0.14:
            r_ac = 1.40
        elif phi < 0.40:
            r_ac = 1.40 * (0.40 - phi) / (0.40 - 0.14)
        else:
            r_ac = -0.80 * min(1.0, (phi - 0.40) / 0.25)
        r = r_ac + cot_score - hyg_pen
    else:
        prev_c = ref["prev_c"]
        pr_c = [{"plugin": b["plugin"], "params": b.get("params", {})} for b in blocks]
        if prev_c == pr_c:
            info["if_fail"] = True
            r = -1.50 - hyg_pen
        else:
            # Gate 2A: Explicit Category Removal
            must_rem = ref.get("must_remove_cats") or []
            rem_violated = any(
                any(PLUGIN_TO_REM_CAT.get(b["plugin"]) == cat for b in pr_c)
                for cat in must_rem
            )

            # Gate 2B: Target-Slot Routing (e.g. "合唱调湿一点" MUST touch modulation block!)
            slot_cats = ref.get("target_slot_cats") or []
            prev_pmap = {b["plugin"]: b.get("params", {}) for b in prev_c}
            pred_pmap = {b["plugin"]: b.get("params", {}) for b in pr_c}
            wrong_slot = False
            for cat in slot_cats:
                p_in_cat = [b["plugin"] for b in prev_c if PLUGIN_TO_REM_CAT.get(b["plugin"]) == cat]
                if p_in_cat and all((pl in pred_pmap and pred_pmap[pl] == prev_pmap[pl]) for pl in p_in_cat):
                    wrong_slot = True
                    break

            # Gate 2C: Explicit Bidirectional Anti-Inversion
            exp_axes = ref.get("expected_axes") or []
            any_inv = False
            all_hit = True
            for axis, direction in exp_axes:
                h, inv = _check_axis_direction(prev_c, pr_c, axis, direction)
                if inv:
                    any_inv = True
                if not h:
                    all_hit = False

            # Gate 2D: K-Turn Pattern Checks (interp, restore, topo_jump, cumulative locks)
            kmeta = ref.get("kturn_meta") or {}
            kop = kmeta.get("op", "")
            kturn_fail = False
            kturn_bonus = 0.0
            if kop == "interp":
                pl, kn = kmeta["plugin"], kmeta["knob"]
                v0 = _pval(ref.get("t1_blocks", prev_c), pl, kn)
                vp = _pval(prev_c, pl, kn)
                vn = _pval(pr_c, pl, kn)
                if v0 is not None and vp is not None and vn is not None:
                    lo, hi = min(v0, vp), max(v0, vp)
                    if lo < vn < hi and abs(vn - vp) > 0.01:
                        kturn_bonus += 0.50
                    else:
                        kturn_fail = True
                else:
                    kturn_fail = True
            elif kop == "restore":
                if any(b["plugin"] == kmeta["plugin"] for b in pr_c):
                    kturn_bonus += 0.45
                else:
                    kturn_fail = True
            elif kop in ("topo_add_drive", "topo_swap_amp"):
                had_drv = any(PLUGIN_TO_REM_CAT.get(b["plugin"]) == "drive_fuzz" for b in prev_c)
                now_drv = any(PLUGIN_TO_REM_CAT.get(b["plugin"]) == "drive_fuzz" for b in pr_c)
                swapped_hg = any(b["plugin"] in _HG_AMP_SET for b in pr_c)
                if (not had_drv and now_drv) or swapped_hg:
                    kturn_bonus += 0.55
                else:
                    kturn_fail = True

            # Cumulative T2 lock check in T3
            lock_cat = kmeta.get("locked_cat")
            lock_pl = kmeta.get("locked_pl")
            lock_broken = False
            if lock_cat and any(PLUGIN_TO_REM_CAT.get(b["plugin"]) == lock_cat for b in pr_c):
                lock_broken = True
            if lock_pl and lock_pl in prev_pmap and (lock_pl not in pred_pmap or pred_pmap[lock_pl] != prev_pmap[lock_pl]):
                lock_broken = True

            if rem_violated:
                info["if_fail"] = True
                r = -1.80 - hyg_pen
            elif wrong_slot:
                info["if_fail"] = True
                r = -1.75 - hyg_pen
            elif any_inv:
                info["if_fail"] = True
                info["inverted"] = True
                r = -1.65 - hyg_pen
            elif kturn_fail:
                info["if_fail"] = True
                r = -1.35 - hyg_pen
            else:
                delta_phi = ref["phi_prev"] - phi
                r_prog = max(-1.0, min(1.0, delta_phi / 0.08)) * 0.90 + (0.30 if delta_phi > 0.005 else 0.0)
                pres = float(env.minimal_edit_preservation_score(prev_c, pr_c, ref["exp_pres"]))
                r_pres = (pres - 0.75) * 1.60
                da, dt = eng.split_active_tail_mr_stft(pr["audio"], ref["prev_audio"], ref["sr"], ref["act_sec"])
                dir_score, _ = env.verify_text_edit_direction(ref["user_followup"], ref["prev_metrics"], pr["metrics"], da, dt)
                r_dir = 0.55 * float(dir_score)

                r_if = kturn_bonus
                if must_rem:
                    r_if += 0.45 if pres >= 0.99 else 0.15
                if exp_axes:
                    if all_hit:
                        r_if += 0.40
                    else:
                        info["if_fail"] = True
                        r_if -= 0.55
                if lock_broken:
                    info["if_fail"] = True
                    r_if -= 0.95
                if (da + dt) < 0.004:
                    r_if -= 0.60

                r = r_prog + r_pres + r_dir + r_if + cot_score - hyg_pen

    if not info["hygiene_ok"] or info["cot_unfaithful"]:
        r = min(r, 0.25)

    info["reward"] = round(max(-3.0, min(2.4, r)), 4)
    return info


def stratified_pick(rows: List[Dict[str, Any]], n: int, key_fn, priority_fn, seed: int) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    by_b: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_b[key_fn(r)].append(r)
    for b in by_b:
        by_b[b].sort(key=lambda r: (-priority_fn(r), rng.random()))
    picked: List[Dict[str, Any]] = []
    buckets = sorted(by_b.keys())
    idx = {b: 0 for b in buckets}
    while len(picked) < n:
        progressed = False
        for b in buckets:
            if idx[b] < len(by_b[b]) and len(picked) < n:
                picked.append(by_b[b][idx[b]])
                idx[b] += 1
                progressed = True
        if not progressed:
            break
    rng.shuffle(picked)
    return picked


def load_system_prompt(packed_train: Path) -> str:
    with packed_train.open("r", encoding="utf-8") as fh:
        r0 = json.loads(fh.readline())
    msgs = r0.get("prompt") or r0.get("messages") or []
    for m in msgs:
        if m.get("role") == "system":
            return m["content"]
    raise RuntimeError(f"No system prompt in {packed_train}")


def main() -> None:
    global _GT_CACHE, _REG

    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-model", default=str(ROOT / "checkpoints/qwen3_0.6b_sft_v8_multiturn_sp"))
    ap.add_argument("--raw-dir", default=str(ROOT / "dataset/v8_multiturn_sp_dsl"))
    ap.add_argument("--packed-train", default=str(ROOT / "dataset/packed_qwen06b_v8_multiturn_sp/train.jsonl"))
    ap.add_argument("--output-dir", default=str(ROOT / "checkpoints/qwen3_0.6b_grpo_v8_multiturn"))
    ap.add_argument("--n-st", type=int, default=350)
    ap.add_argument("--n-mt1", type=int, default=450)
    ap.add_argument("--n-kturn", type=int, default=600)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=260)
    ap.add_argument("--lr", type=float, default=1.2e-6)
    ap.add_argument("--beta", type=float, default=0.15)
    ap.add_argument("--sft-mix-weight", type=float, default=0.20)
    ap.add_argument("--sft-batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lv2-workers", type=int, default=10)
    ap.add_argument("--min-unique-plugins", type=int, default=28)
    ap.add_argument("--max-top-amp-share", type=float, default=0.42)
    ap.add_argument("--seed", type=int, default=202612)
    args = ap.parse_args()

    os.environ["TRL_EXPERIMENTAL_SILENCE"] = "1"
    rank = int(os.environ.get("RANK", "0"))
    sys_prompt = load_system_prompt(Path(args.packed_train))
    _REG = _load_registry()

    raw_dir = Path(args.raw_dir)
    st_all = [json.loads(l) for l in (raw_dir / "train_single_turn.jsonl").open(encoding="utf-8") if l.strip()]
    mt_all = [json.loads(l) for l in (raw_dir / "train_multi_turn.jsonl").open(encoding="utf-8") if l.strip()]
    ep_all = [json.loads(l) for l in (raw_dir / "train_kturn_dialogues.jsonl").open(encoding="utf-8") if l.strip()]

    st_sel = stratified_pick(
        st_all, args.n_st,
        key_fn=lambda r: r.get("style_bucket", "other"),
        priority_fn=lambda r: (2 if r.get("plan") == "plan_b" else 0),
        seed=args.seed,
    )
    mt_sel = stratified_pick(
        mt_all, args.n_mt1,
        key_fn=lambda r: r.get("edit_tier", "other"),
        priority_fn=lambda r: (2 if len(r["user_followup"].strip()) <= 8 else 0) + (1 if r.get("edit_tier") in ("tier1_mod_contrast", "tier3_atomic_remove", "tier4_dir_compound") else 0),
        seed=args.seed + 1,
    )

    # Expand k-turn episodes into Turn 2, Turn 3, Turn 4 prefix candidates, prioritizing Turn 3 & 4!
    kturn_cands: List[Dict[str, Any]] = []
    for ep in ep_all:
        turns = ep["turns"]
        hist: List[Dict[str, str]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": turns[0]["user"]},
            {"role": "assistant", "content": sp_dsl.format_sp_dsl_fenced(turns[0]["sp_dsl"])},
        ]
        t1_blocks = [{"plugin": b["plugin"], "params": b.get("params", {})} for b in turns[0]["board"]["blocks"]]
        for t_idx in range(1, len(turns)):
            prompt_msgs = hist + [{"role": "user", "content": turns[t_idx]["user"]}]
            kturn_cands.append({
                "prompt_id": f"{ep['episode_id']}__t{t_idx+1}",
                "pattern": ep["pattern"],
                "turn_num": t_idx + 1,
                "style_bucket": ep["style_bucket"],
                "instrument_family": ep["instrument_family"],
                "prev_board": turns[t_idx - 1]["board"],
                "gt_board": turns[t_idx]["board"],
                "user_followup": turns[t_idx]["user"],
                "kturn_meta": turns[t_idx]["meta"],
                "t1_blocks": t1_blocks,
                "prompt": prompt_msgs,
            })
            hist = prompt_msgs + [{"role": "assistant", "content": sp_dsl.format_sp_dsl_fenced(turns[t_idx]["sp_dsl"])}]

    kt_sel = stratified_pick(
        kturn_cands, args.n_kturn,
        key_fn=lambda r: r["pattern"],
        priority_fn=lambda r: (2 if r["turn_num"] >= 3 else 0),
        seed=args.seed + 2,
    )

    pre_items: List[Dict[str, Any]] = []
    prompt_records: Dict[str, Dict[str, Any]] = {}
    for r in st_sel:
        pid = r["sample_id"]
        pre_items.append({
            "prompt_id": pid, "task": "single_turn",
            "style_bucket": r["style_bucket"], "instrument_family": r["instrument_family"],
            "gt_board": r["target_pedalboard_json"],
        })
        prompt_records[pid] = {
            "prompt": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": r["user_prompt"].strip()}],
            "prompt_id": pid, "task_type": "single_turn",
        }
    for r in mt_sel:
        pid = r["pair_id"]
        pre_items.append({
            "prompt_id": pid, "task": "multi_turn_1step",
            "edit_tier": r.get("edit_tier", ""), "ops": r.get("ops") or [],
            "style_bucket": r["style_bucket"], "instrument_family": r["instrument_family"],
            "prev_board": r["prev_pedalboard_json"], "gt_board": r["updated_pedalboard_json"],
            "user_followup": r["user_followup"].strip(),
        })
        prompt_records[pid] = {
            "prompt": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"当前 LV2 音色链：\n```dsl\n{r['prev_sp_dsl']}\n```\n\n修改需求：{r['user_followup'].strip()}"},
            ],
            "prompt_id": pid, "task_type": "multi_turn_1step",
        }
    for r in kt_sel:
        pid = r["prompt_id"]
        pre_items.append({
            "prompt_id": pid, "task": "multi_turn_chat",
            "edit_tier": f"kturn_{r['pattern']}",
            "style_bucket": r["style_bucket"], "instrument_family": r["instrument_family"],
            "prev_board": r["prev_board"], "gt_board": r["gt_board"],
            "user_followup": r["user_followup"],
            "kturn_meta": r["kturn_meta"], "t1_blocks": r["t1_blocks"],
        })
        prompt_records[pid] = {"prompt": r["prompt"], "prompt_id": pid, "task_type": "multi_turn_chat"}

    t0 = time.time()
    if rank == 0:
        print(
            f"[V8 GRPO] Pre-rendering {len(pre_items)} targets (ST={len(st_sel)}, MT1={len(mt_sel)}, KTurn={len(kt_sel)})...",
            flush=True,
        )
    chunks = [pre_items[i :: args.lv2_workers] for i in range(args.lv2_workers) if pre_items[i :: args.lv2_workers]]
    with ProcessPoolExecutor(max_workers=args.lv2_workers) as pre_pool:
        for res in pre_pool.map(_prerender_chunk, chunks):
            for pid, entry in res:
                _GT_CACHE[pid] = entry
    if rank == 0:
        print(f"[V8 GRPO] Cached {len(_GT_CACHE)}/{len(pre_items)} calibrated targets in {time.time() - t0:.1f}s", flush=True)

    # Fork reward pool BEFORE torch/CUDA init!
    reward_pool = ProcessPoolExecutor(max_workers=args.lv2_workers)

    import torch
    import torch.distributed as dist
    from datasets import Dataset
    from transformers import AutoTokenizer, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    valid_items = [prompt_records[pid] for pid in _GT_CACHE.keys()]
    rng = random.Random(args.seed)
    rng.shuffle(valid_items)
    ds_tr = Dataset.from_list(valid_items)

    # Load V8 packed prompt/completion SFT rows for Forward-KL SFT-Mix anchor!
    sft_rows_raw = [json.loads(l) for l in Path(args.packed_train).open(encoding="utf-8") if l.strip()]
    tok = AutoTokenizer.from_pretrained(args.sft_model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    class InfiniteSFTAnchor:
        def __init__(self, rows: List[Dict[str, Any]], tokenizer, batch_size: int, max_len: int = 2304, seed: int = 42):
            self.data = rows
            self.tok = tokenizer
            self.bs = batch_size
            self.max_len = max_len
            self.rng = random.Random(seed)
            self.order = list(range(len(self.data)))
            self.rng.shuffle(self.order)
            self.pos = 0

        def next_batch(self, device: torch.device) -> Dict[str, torch.Tensor]:
            seqs: List[List[int]] = []
            lbls: List[List[int]] = []
            for _ in range(self.bs):
                if self.pos >= len(self.order):
                    self.rng.shuffle(self.order)
                    self.pos = 0
                row = self.data[self.order[self.pos]]
                self.pos += 1
                p_msgs = row.get("prompt") or row["messages"][:-1]
                c_msgs = row.get("completion") or row["messages"][-1:]
                p_txt = self.tok.apply_chat_template(p_msgs, tokenize=False, add_generation_prompt=True)
                f_txt = self.tok.apply_chat_template(p_msgs + c_msgs, tokenize=False, add_generation_prompt=False)
                p_ids = self.tok(p_txt, add_special_tokens=False)["input_ids"]
                f_ids = self.tok(f_txt, add_special_tokens=False)["input_ids"][: self.max_len]
                p_len = min(len(p_ids), len(f_ids))
                lab = [-100] * p_len + f_ids[p_len:]
                seqs.append(f_ids)
                lbls.append(lab)
            ml = max(len(s) for s in seqs)
            pad_id = self.tok.pad_token_id
            return {
                "input_ids": torch.tensor([s + [pad_id] * (ml - len(s)) for s in seqs], dtype=torch.long, device=device),
                "attention_mask": torch.tensor([[1] * len(s) + [0] * (ml - len(s)) for s in seqs], dtype=torch.long, device=device),
                "labels": torch.tensor([l + [-100] * (ml - len(l)) for l in lbls], dtype=torch.long, device=device),
            }

    sft_anchor = InfiniteSFTAnchor(sft_rows_raw, tok, batch_size=args.sft_batch_size, seed=args.seed + rank * 1009)

    diversity_state: Dict[str, Any] = {
        "st_plugins": deque(maxlen=200),
        "st_amps": deque(maxlen=200),
        "batch_count": 0,
        "collapse_flag": False,
        "collapse_reason": "",
    }

    def v8_multiturn_reward(completions, prompt_id, **kwargs) -> List[float]:
        texts: List[str] = []
        for c in completions:
            if isinstance(c, list) and c and isinstance(c[-1], dict):
                texts.append(str(c[-1].get("content", "")))
            elif isinstance(c, dict):
                texts.append(str(c.get("content", "")))
            else:
                texts.append(str(c))
        outs = list(reward_pool.map(_score_one_worker, list(zip(texts, prompt_id))))

        # Compute rolling amp frequencies BEFORE updating so anti-popularity balancing is smooth
        amp_hist = Counter(a for alist in diversity_state["st_amps"] for a in alist)
        n_amp_hist = max(1, len(diversity_state["st_amps"]))

        rewards: List[float] = []
        for o in outs:
            r = o["reward"]
            if o["task"] == "single_turn":
                if o["plugins"]:
                    diversity_state["st_plugins"].append(o["plugins"])
                if o["amps"]:
                    diversity_state["st_amps"].append(o["amps"])
                    # Feasible-Gated Anti-Popularity Amp Balancing (ONLY when valid & acoustically feasible!)
                    if o["hygiene_ok"] and (not o["cot_unfaithful"]) and o["phi"] is not None and o["phi"] <= 0.22 and n_amp_hist >= 60:
                        primary_amp = o["amps"][0]
                        share = amp_hist[primary_amp] / n_amp_hist
                        if share > 0.28:
                            r -= min(0.18, (share - 0.28) * 1.0)
                        elif share < 0.05:
                            r += 0.14
            rewards.append(round(max(-3.0, min(2.4, r)), 4))

        diversity_state["batch_count"] += 1
        if diversity_state["batch_count"] % 10 == 0:
            n_tot = max(1, len(outs))
            mean_r = sum(rewards) / n_tot
            hyg_ok = sum(1 for o in outs if o["hygiene_ok"]) / n_tot * 100.0
            dead_r = sum(1 for o in outs if o["dead_fx"]) / n_tot * 100.0
            faith_r = sum(1 for o in outs if not o["cot_unfaithful"]) / n_tot * 100.0
            if_fail_r = sum(1 for o in outs if o["if_fail"]) / n_tot * 100.0
            inv_r = sum(1 for o in outs if o["inverted"]) / n_tot * 100.0

            flat_p = [p for plist in diversity_state["st_plugins"] for p in plist]
            flat_a = [a for alist in diversity_state["st_amps"] for a in alist]
            n_st_roll = len(diversity_state["st_plugins"])
            if flat_p and flat_a and n_st_roll >= 80:
                uniq_p = len(set(flat_p))
                top_amp_nm, top_amp_cnt = Counter(flat_a).most_common(1)[0]
                top_amp_share = top_amp_cnt / max(1, len(diversity_state["st_amps"]))
                print(
                    f"  [V8 GRPO b={diversity_state['batch_count']}] R={mean_r:+.3f} | hyg={hyg_ok:.1f}% "
                    f"| dead={dead_r:.1f}% | faith={faith_r:.1f}% | if_fail={if_fail_r:.1f}% | inv={inv_r:.1f}% "
                    f"| ST_div(n={n_st_roll}): uniq={uniq_p}, top_amp={top_amp_nm}({top_amp_share*100:.1f}%)",
                    flush=True,
                )
                if diversity_state["batch_count"] >= 50:
                    if uniq_p < args.min_unique_plugins:
                        diversity_state["collapse_flag"] = True
                        diversity_state["collapse_reason"] = f"unique_plugins={uniq_p} < {args.min_unique_plugins}"
                    elif top_amp_share > args.max_top_amp_share:
                        diversity_state["collapse_flag"] = True
                        diversity_state["collapse_reason"] = f"amp_{top_amp_nm}_share={top_amp_share:.2f} > {args.max_top_amp_share}"
            else:
                print(
                    f"  [V8 GRPO b={diversity_state['batch_count']}] R={mean_r:+.3f} | hyg={hyg_ok:.1f}% "
                    f"| dead={dead_r:.1f}% | faith={faith_r:.1f}% | if_fail={if_fail_r:.1f}% | inv={inv_r:.1f}%",
                    flush=True,
                )
        return rewards

    class AmpDiversityGuardCallback(TrainerCallback):
        def on_step_end(self, args_cb, state, control, **kwargs):
            triggered = 1 if diversity_state["collapse_flag"] else 0
            if dist.is_available() and dist.is_initialized():
                dev = torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', '0'))}") if torch.cuda.is_available() else torch.device("cpu")
                flag_t = torch.tensor([triggered], dtype=torch.int32, device=dev)
                dist.all_reduce(flag_t, op=dist.ReduceOp.MAX)
                triggered = int(flag_t.item())
            if triggered:
                if rank == 0:
                    print(f"[V8 AMP DIVERSITY GUARD] Early stopping at step {state.global_step}: {diversity_state['collapse_reason']}", flush=True)
                control.should_training_stop = True
            return control

    class SFTAnchoredGRPOTrainer(GRPOTrainer):
        def __init__(self, *t_args, sft_mix_weight: float = 0.20, sft_sampler=None, **t_kwargs):
            super().__init__(*t_args, **t_kwargs)
            self.sft_mix_weight = float(sft_mix_weight)
            self.sft_sampler = sft_sampler

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            grpo_loss = super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
            if self.sft_mix_weight > 0.0 and self.sft_sampler is not None and model.training:
                dev = self.accelerator.device
                sft_batch = self.sft_sampler.next_batch(dev)
                sft_loss = model(**sft_batch).loss
                return grpo_loss + self.sft_mix_weight * sft_loss
            return grpo_loss

    cfg_kwargs: Dict[str, Any] = dict(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=15,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=args.grad_accum,
        num_generations=args.num_generations,
        max_completion_length=896,
        temperature=0.85,
        beta=args.beta,
        loss_type="dapo",
        scale_rewards="batch",
        mask_truncated_completions=True,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False,
        logging_steps=5,
        save_strategy="steps",
        save_steps=80,
        save_total_limit=3,
        report_to="none",
        seed=args.seed,
    )
    sig_params = inspect.signature(GRPOConfig.__init__).parameters
    if "epsilon_high" in sig_params:
        cfg_kwargs["epsilon_high"] = 0.28  # DAPO clip_higher to protect low-prob valid exploration tokens!
    if "max_prompt_length" in sig_params:
        cfg_kwargs["max_prompt_length"] = 2048

    cfg = GRPOConfig(**cfg_kwargs)
    trainer = SFTAnchoredGRPOTrainer(
        model=args.sft_model,
        processing_class=tok,
        reward_funcs=[v8_multiturn_reward],
        args=cfg,
        train_dataset=ds_tr,
        callbacks=[AmpDiversityGuardCallback()],
        sft_mix_weight=args.sft_mix_weight,
        sft_sampler=sft_anchor,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    if trainer.is_world_process_zero():
        tok.save_pretrained(args.output_dir)
        print(f"[V8 GRPO] SAVED -> {args.output_dir}", flush=True)
    reward_pool.shutdown(wait=False)


if __name__ == "__main__":
    main()
