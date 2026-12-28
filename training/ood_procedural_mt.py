#!/usr/bin/env python3
"""P1-B Track 1: Procedural OOD Starting Board Sampler + Zero-GT Deterministic Compound Edit Verifier ($0).

Decouples Multi-Turn GRPO completely from SFT's `v8/train_multi_turn.jsonl` pool:
  1. Procedurally synthesizes fresh valid LV2 starting boards `B_0` covering ALL 121 plugins
     (specifically up-weighting long-tail drives, fuzzes, mods, compressors, EQs, and cabinets).
  2. Pairs each `B_0` with 1-2 randomly composed surgical edit intents:
       - Atomic ADD missing slot (comp / chorus / delay / reverb / gate / fuzz)
       - Atomic REMOVE existing slot (remove reverb / delay / chorus / drive / comp)
       - Directional physical tweaks (brighter / darker / tighter low / fuller bass / more drive / cleaner /
         stronger compression / wetter space / drier / wider stereo)
       - Compound 2-way edits (e.g., "去掉混响，同时高频再亮一些" or "低频收紧一点，加个合唱")
  3. Verifies edit obedience purely via exact before/after LV2 physics + structural untouched preservation
     — ZERO ground-truth target board required, $0 cost!
"""
from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Set, Tuple

BASS_ONLY_AMPS = {"GxSVT", "GxVBassPreAmp", "GxAlembic"}
BASS_ONLY_CABS = {"GxCabBass15"}
BASS_EXCLUSIVE = BASS_ONLY_AMPS | BASS_ONLY_CABS

CHORUS_SET = {"TapChorusFlanger", "CsChorus1", "TripleChorus"}
COMP_SET = {"InvadaCompMono", "ZamComp"}
GATE_SET = {"abGate", "CollisionDrive"}
FUZZ_SET = {
    "OpenBigMuff", "GxVintageFuzz", "GxSunFace", "GxAxisFace", "GxKnightFuzz",
    "GxToneBender", "GxToneMachine", "GxVoodooFuzz", "GxHyperion", "GxSuperFuzz",
    "GxFz1s", "GxFz1b", "GxVoxTonebender", "dm-Fuzz",
}


def _sample_active_params(profile: Dict[str, Any], rng: random.Random) -> Dict[str, float]:
    """Sample sensible audible non-silent knob settings strictly within the plugin's valid ranges."""
    params: Dict[str, float] = {}
    req_en = (profile.get("requires_enable") or {}).get("symbol")
    for k in profile.get("knobs") or []:
        sym = k["symbol"]
        mn, mx, df = float(k["min"]), float(k["max"]), float(k["default"])
        if sym == req_en:
            params[sym] = 1.0
            continue
        if k.get("type") == "toggle":
            continue
        if not k.get("audible"):
            continue
        # Special safe active operating points for compressors & wet/dry knobs
        sl = profile.get("slot", "")
        if sl == "comp" and sym in ("threshold", "thr"):
            params[sym] = round(rng.uniform(-22.0, -12.0), 1)
        elif sl == "comp" and sym in ("ratio", "rat"):
            params[sym] = round(rng.uniform(2.2, 5.0), 1)
        elif sl == "reverb" and "dry" in sym.lower():
            params[sym] = round(max(df, mn + 0.7 * (mx - mn)), 2)
        elif sl == "reverb" and any(w in sym.lower() for w in ("mix", "blend", "wet", "early", "late")):
            params[sym] = round(mn + rng.uniform(0.18, 0.45) * (mx - mn), 2)
        elif sym in ("mod_amp_1", "mod_amp_2"):
            params[sym] = round(rng.uniform(0.4, 1.5), 2)
        elif sym in ("WetLevel",):
            params[sym] = round(rng.uniform(-14.0, -4.0), 1)
        elif rng.random() < 0.45 and not k.get("only_level"):
            # Safe interior range (20%-80%) avoiding silent/extreme clipping endpoints
            v = mn + rng.uniform(0.22, 0.78) * (mx - mn)
            params[sym] = round(v, 2)
    return params


def sample_ood_starting_board(
    by_name: Dict[str, Dict[str, Any]],
    by_slot: Dict[str, List[str]],
    rng: random.Random,
    instrument: Optional[str] = None,
) -> Tuple[Dict[str, Any], str]:
    """Procedurally sample a fresh diverse valid LV2 starting board B_0 across all 121 plugins."""
    inst = instrument or ("bass" if rng.random() < 0.22 else "guitar")
    is_bass = inst == "bass"

    amps = [n for n in by_slot.get("amp", []) if (n in BASS_ONLY_AMPS) == is_bass] or by_slot["amp"]
    cabs = (["GxCabBass15", "GxCabBassman", "GxCabMesa"] if is_bass else [n for n in by_slot.get("cab", []) if n not in BASS_ONLY_CABS])
    drives = [n for n in by_slot.get("drive", []) if n not in BASS_EXCLUSIVE]
    comps = list(by_slot.get("comp", []))
    eqs = list(by_slot.get("eq_filter", []))
    mods = list(by_slot.get("mod_pitch", []))
    delays = list(by_slot.get("delay", []))
    reverbs = list(by_slot.get("reverb", []))
    gates = list(by_slot.get("gate", []))

    picked: List[str] = []
    # Optional pre-FX (comp / gate / drive)
    if rng.random() < 0.45 and comps:
        picked.append(rng.choice(comps))
    if not is_bass and rng.random() < 0.20 and gates:
        picked.append(rng.choice(gates))
    if rng.random() < (0.30 if is_bass else 0.55) and drives:
        picked.append(rng.choice(drives))
    # Core Amp + Cab
    picked.append(rng.choice(amps))
    if rng.random() < 0.85 and cabs:
        picked.append(rng.choice(cabs))
    # Optional post-FX (EQ / mod / delay / reverb)
    if rng.random() < 0.25 and eqs:
        picked.append(rng.choice(eqs))
    if rng.random() < 0.40 and mods:
        picked.append(rng.choice(mods))
    if rng.random() < 0.35 and delays:
        picked.append(rng.choice(delays))
    if rng.random() < 0.48 and reverbs:
        picked.append(rng.choice(reverbs))

    blocks = [{"plugin": nm, "params": _sample_active_params(by_name[nm], rng)} for nm in picked if nm in by_name]
    board = {"topology": "serial", "blocks": blocks}
    return board, inst


def sample_ood_compound_edit_task(
    by_name: Dict[str, Dict[str, Any]],
    by_slot: Dict[str, List[str]],
    rng: random.Random,
) -> Dict[str, Any]:
    """Generate a complete Zero-GT OOD Multi-Turn Compound Edit task `(B_0, instruction, checks)`."""
    b0, inst = sample_ood_starting_board(by_name, by_slot, rng)
    plgs0 = [b["plugin"] for b in b0["blocks"]]
    slots0 = {by_name[p]["slot"] for p in plgs0 if p in by_name}
    has_chorus = any(p in CHORUS_SET for p in plgs0)
    has_comp = any(p in COMP_SET for p in plgs0)
    has_reverb = "reverb" in slots0
    has_delay = "delay" in slots0
    has_drive = "drive" in slots0

    # Pool of atomic intents with exact deterministic LV2 + structural verifiers
    cand_intents: List[Dict[str, Any]] = []

    # 1. Structural Remove intents (high value, directly enforces negative constraints!)
    if has_reverb:
        cand_intents.append({
            "kind": "remove_slot", "slot": "reverb",
            "phrases": ["不要混响了，把混响去掉", "混响彻底删掉，声音干爽贴脸", "把后面的混响单块移除"],
        })
    if has_delay:
        cand_intents.append({
            "kind": "remove_slot", "slot": "delay",
            "phrases": ["把延迟去掉", "删掉延迟块，收尾干脆点"],
        })
    if has_chorus:
        cand_intents.append({
            "kind": "remove_plugins", "plugins": list(CHORUS_SET),
            "phrases": ["去掉合唱效果", "把合唱单块删掉"],
        })
    if has_drive:
        cand_intents.append({
            "kind": "remove_slot", "slot": "drive",
            "phrases": ["撤掉前面的过载/失真单块，直进箱头", "把前级推子删掉"],
        })

    # 2. Structural Add missing-slot intents (directly prevents tweaking wrong amp knob!)
    if not has_comp:
        cand_intents.append({
            "kind": "add_plugins", "plugins": list(COMP_SET), "check_comp_active": True,
            "phrases": ["链条最前面加个压缩器，稳住动态", "压缩感再强点（加个压缩单块）", "加一个压缩让拨弦更紧实"],
        })
    if not has_chorus and not is_bass_inst(inst):
        cand_intents.append({
            "kind": "add_plugins", "plugins": list(CHORUS_SET),
            "phrases": ["加个立体声合唱块，声音开阔流动些", "后面补一个合唱效果器"],
        })
    if not has_reverb:
        cand_intents.append({
            "kind": "add_slot", "slot": "reverb",
            "phrases": ["末尾加一点点克制的房间/板式混响", "加个自然混响增加空间感"],
        })
    if not has_delay:
        cand_intents.append({
            "kind": "add_slot", "slot": "delay",
            "phrases": ["加个短延迟托一下延音", "末尾加一个延迟效果器"],
        })

    # 3. Exact physical-axis continuous tweaks (verified strictly by real LV2 audio delta!)
    cand_intents.extend([
        {"kind": "phys", "axis": "bright", "dir": +1, "phrases": ["高频再亮一些，穿透力更强", "声音有点闷，把高频提亮一点"]},
        {"kind": "phys", "axis": "bright", "dir": -1, "phrases": ["高频太刺耳了，往暗圆润调一点", "收掉一点高频毛刺，温暖些"]},
        {"kind": "phys", "axis": "low", "dir": -1, "phrases": ["低频有点糊，收紧削低一些", "低频再紧实利落点，别轰头"]},
        {"kind": "phys", "axis": "low", "dir": +1, "phrases": ["低频太薄了，加厚饱满一点", "把低频厚度推上来些"]},
        {"kind": "phys", "axis": "drive", "dir": +1, "phrases": ["失真度/饱和度再狠一点，更有咬劲", "增益推高一些，颗粒更凶"]},
        {"kind": "phys", "axis": "drive", "dir": -1, "phrases": ["现在失真太重了，把增益拉低更干净些", "减少一点过载感，动态更清澈"]},
    ])
    if has_reverb:
        cand_intents.append({"kind": "phys", "axis": "tail", "dir": +1, "phrases": ["混响再湿一点、空间尾音再长些"]})
        cand_intents.append({"kind": "phys", "axis": "tail", "dir": -1, "phrases": ["混响收干一点、尾音缩短些"]})
    if has_comp:
        cand_intents.append({"kind": "phys", "axis": "comp", "dir": +1, "phrases": ["把压缩器压得更狠更紧实一点"]})

    # Sample 1 (60%) or 2 non-conflicting (40%) intents
    n_intents = 2 if rng.random() < 0.42 else 1
    rng.shuffle(cand_intents)
    chosen: List[Dict[str, Any]] = []
    used_keys: Set[str] = set()
    for it in cand_intents:
        key = it.get("axis") or it.get("slot") or it["kind"]
        # Prevent contradictory remove_reverb + tail tweak, or bright +1 and bright -1
        if key in used_keys:
            continue
        if key == "tail" and "reverb" in used_keys:
            continue
        if key == "reverb" and "tail" in used_keys:
            continue
        used_keys.add(key)
        chosen.append(it)
        if len(chosen) >= n_intents:
            break

    connectors = ["，同时", "，另外", "，并且", "；然后"]
    text = rng.choice(chosen[0]["phrases"])
    if len(chosen) == 2:
        text = text + rng.choice(connectors) + rng.choice(chosen[1]["phrases"])

    return {
        "instrument": inst,
        "prev_board": b0,
        "followup": text,
        "intents": chosen,
    }


def is_bass_inst(inst: str) -> bool:
    return inst == "bass"


def score_ood_compound_edit(
    prev_board: Dict[str, Any],
    cur_blocks: List[Dict[str, Any]],
    m_prev: Dict[str, Any],
    m_cur: Dict[str, Any],
    intents: List[Dict[str, Any]],
    slot_map: Dict[str, str],
) -> Dict[str, Any]:
    """Deterministic Zero-GT LV2 Physics + Structural Verifier for OOD Compound Edits."""
    prev_blocks = prev_board.get("blocks") or []
    prev_map = {b["plugin"]: b.get("params") or {} for b in prev_blocks}
    cur_map = {b["plugin"]: b.get("params") or {} for b in cur_blocks}
    cur_plgs = [b["plugin"] for b in cur_blocks]
    cur_slots = {slot_map.get(p, "") for p in cur_plgs}

    intent_scores: List[float] = []
    any_inverted = False
    target_slots: Set[str] = set()

    for it in intents:
        kind = it["kind"]
        if kind == "remove_slot":
            sl = it["slot"]
            target_slots.add(sl)
            ok = sl not in cur_slots
            if sl == "reverb":
                # Also verify tail actually dropped or is dry
                dtail = float(m_cur.get("tail_vs_body_db", -40.0)) - float(m_prev.get("tail_vs_body_db", -40.0))
                ok = ok and (float(m_cur.get("tail_vs_body_db", -40.0)) < -26.0 or dtail < -2.0)
            intent_scores.append(1.0 if ok else -1.0)
            if not ok:
                any_inverted = True
        elif kind == "remove_plugins":
            pset = set(it["plugins"])
            for p in pset:
                if p in slot_map:
                    target_slots.add(slot_map[p])
            ok = not any(p in pset for p in cur_plgs)
            intent_scores.append(1.0 if ok else -1.0)
            if not ok:
                any_inverted = True
        elif kind == "add_slot":
            sl = it["slot"]
            target_slots.add(sl)
            ok = sl in cur_slots
            intent_scores.append(1.0 if ok else -1.0)
            if not ok:
                any_inverted = True
        elif kind == "add_plugins":
            pset = set(it["plugins"])
            for p in pset:
                if p in slot_map:
                    target_slots.add(slot_map[p])
            found = [b for b in cur_blocks if b["plugin"] in pset]
            ok = bool(found)
            if ok and it.get("check_comp_active"):
                ps = found[0].get("params") or {}
                if found[0]["plugin"] == "InvadaCompMono":
                    ok = float(ps.get("threshold", 0.0)) <= -8.0 and float(ps.get("ratio", 1.0)) >= 1.6
                elif found[0]["plugin"] == "ZamComp":
                    ok = float(ps.get("thr", 0.0)) <= -8.0 and float(ps.get("rat", 4.0)) >= 1.6
            intent_scores.append(1.0 if ok else -1.0)
            if not ok:
                any_inverted = True
        elif kind == "phys":
            ax = it["axis"]
            want = int(it["dir"])
            if ax == "bright":
                target_slots.update({"amp", "cab", "eq_filter", "drive"})
                # Spectral centroid ratio (or high bands)
                c0 = max(100.0, float(m_prev.get("centroid_hz", 1000.0)))
                c1 = max(100.0, float(m_cur.get("centroid_hz", 1000.0)))
                delta = (c1 - c0) / c0
                th = 0.035
            elif ax == "low":
                target_slots.update({"amp", "cab", "eq_filter", "drive"})
                b0 = m_prev.get("bands_6") or [0.0] * 6
                b1 = m_cur.get("bands_6") or [0.0] * 6
                delta = float(b1[0] + b1[1]) - float(b0[0] + b0[1])
                th = 0.015
            elif ax == "drive":
                target_slots.update({"amp", "drive"})
                # Saturation proxy: crest drop + centroid / HF harmonic lift
                cr0, cr1 = float(m_prev.get("crest_db", 12.0)), float(m_cur.get("crest_db", 12.0))
                delta = (cr0 - cr1) / 3.0  # lower crest = more compressed/saturated
                th = 0.08
            elif ax == "tail":
                target_slots.update({"reverb", "delay"})
                delta = float(m_cur.get("tail_vs_body_db", -35.0)) - float(m_prev.get("tail_vs_body_db", -35.0))
                th = 1.2
            elif ax == "comp":
                target_slots.update({"comp"})
                delta = float(m_prev.get("crest_db", 12.0)) - float(m_cur.get("crest_db", 12.0))
                th = 0.35
            else:
                delta, th = 0.0, 0.05

            signed = delta * want
            if signed >= th:
                intent_scores.append(1.0)
            elif signed > 0.25 * th:
                intent_scores.append(0.35)
            elif signed <= -th:
                intent_scores.append(-1.0)
                any_inverted = True
            else:
                intent_scores.append(-0.2)  # inert / no-op edit

    # Structural untouched preservation on non-target slots
    non_target_prev = [p for p in prev_map if slot_map.get(p, "") not in target_slots]
    if non_target_prev:
        kept = 0
        for p in non_target_prev:
            if p in cur_map:
                p0, p1 = prev_map[p], cur_map[p]
                if set(p0.keys()) == set(p1.keys()) and all(abs(float(p0[k]) - float(p1[k])) < 1e-2 for k in p0):
                    kept += 1
        untouched = kept / len(non_target_prev)
    else:
        # Also penalize gratuitous slot replacement when only tweaking params
        untouched = len(set(prev_map.keys()) & set(cur_map.keys())) / max(1, len(prev_map))

    # Penalize no-op identical board
    same_board = (prev_blocks == cur_blocks)
    mean_intent = sum(intent_scores) / max(1, len(intent_scores))
    reward = 1.15 * mean_intent + 0.65 * (untouched - 0.5) - (0.60 if any_inverted else 0.0) - (1.0 if same_board else 0.0)
    return {
        "reward": float(reward),
        "mean_intent": float(mean_intent),
        "untouched": float(untouched),
        "inverted": bool(any_inverted),
        "same_board": bool(same_board),
    }
