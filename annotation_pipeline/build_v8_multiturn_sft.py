#!/usr/bin/env python3
"""
V8 Full-Context Multi-Turn SFT Dataset Builder (Clean-121, Zero Leakage, 100% LV2 Verified).

Keeps ONE unified SP-DSL output grammar (no Patch DSL switching) while upgrading SFT to:
  1. Cleaned Single-Turn (ST):
     - Removes dead/100%-dry FX chains (TapChorusFlanger WetLevel < -16 dB, mix < 4, dry_wet < 0.04, etc.)
     - Removes bare single-block non-amp/cabless pedals (bare GxSaturator, OpenBigMuff, dm-Fuzz, ZamComp, GxUltraCab)
  2. Cleaned & Balanced 1-Step Multi-Turn (backward-compatible with single-shot `/api/edit`):
     - Keeps all clean base MT + curated high-value `alt_followups` (100% short <=10, 100% English-knob,
       100% tier3 deletions; avoids 3x over-duplication of long CoTs!)
     - Keeps V7.6 Atomic Remove (`不要混响`) + Bidirectional Direction (`把gain拉低` / `gain↓+高频↑`)
     - NEW Supplement C: LV2-verified bidirectional Modulation (`TapChorusFlanger.WetLevel/Depth`,
       `CsChorus1`, `CapsPhaserII`, `InvadaPhaserStereo`, `TapTremolo`) & `GxSaturator` (`SATURATE`)
       fixing Screenshot #1 (`失真度不够` inverted) & Screenshot #2 (`合唱有点听不清，调的湿一点` wrong block)
     - Filters ALL MT rows through Deterministic CoT<->DSL Faithfulness Gate (0 phantom plugins,
       0 self-contradictions, 0 OOB numbers in CoT, 0 bad/noncore params)
  3. NEW True 2-4 Turn Full-Context Native Chat Conversations (`prompt=[sys, u1, a1_dsl, u2, a2_dsl, ..., u_t]`):
     - Pattern 1: Sequential Multi-Intent + Cumulative Constraint Retention (T1->T2->T3[->T4])
     - Pattern 2: Overshoot & Midpoint Interpolation (`刚才拉过头了，回到第一版和刚才之间`)
     - Pattern 3: Rollback / Undo + New Tweak (`把第一版那个混响加回来，湿声收干点`)
     - Pattern 4: Knob Saturation -> Cross-Manifold Topology Jump (`单拧箱头不够凶 -> 加前置推子/换高增益箱头`)
     - Pattern 5: Dead-Dry/Chorus Rescue + Multi-Turn Polish
  4. Packs directly into TRL 1.14.2 `{"prompt": [...], "completion": [{"role": "assistant", "content": ...}]}`
     so `completion_only_loss=True` trains EXCLUSIVELY on the active assistant turn (preserving `<think>`!)
     while past assistant turns contain clean SP-DSL matching Qwen3's native chat template 100%!
  5. Exports zero-leakage `test_if_mt_v8_probe.jsonl` (~120) & `test_kturn_v8_probe.jsonl` (~60 3-turn dialogues)
     strictly from `test_single_turn.jsonl`.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_level_calib as calib  # type: ignore
import lv2_engine_linux as eng  # type: ignore
import sp_dsl  # type: ignore
from pack_sft_dataset import get_system_prompt  # type: ignore
from build_v7_6_mt_recovery import (  # type: ignore
    AMP_PLUGINS,
    BASS_KNOB_SPECS,
    CAB_PLUGINS,
    GAIN_KNOB_SPECS,
    HIGH_KNOB_SPECS,
    PLUGIN_TO_REM_CAT,
    REMOVABLE_CATEGORIES,
    WET_KNOB_SPECS,
    _board_sig,
    _compute_json_diff,
    _compute_stepped_val,
    _get_knob_val,
    _reindex_slots,
    build_compound_cot,
    build_compound_prompt,
    build_remove_cot,
    build_single_dir_cot,
    build_single_dir_prompt,
    pick_remove_prompt,
)

CANON_PATH = ROOT / "lv2_env/canonical_aliases.json"

# ==============================================================================
# 1. Dead-Dry / Bare-Single-Block Filters & CoT<->DSL Faithfulness Verifier
# ==============================================================================

MOD_WET_DEPTH_SPECS: Dict[str, Tuple[str, float, float, str]] = {
    # (knob, safe_lo, safe_hi, fx_zh)
    "TapChorusFlanger":   ("WetLevel", -14.0,  2.0, "合唱"),
    "CsChorus1":          ("mod_amp_1",  0.4,  6.5, "合唱"),
    "TripleChorus":       ("mod_amp_1",  0.4,  6.5, "合唱"),
    "CapsPhaserII":       ("depth",     0.15, 0.90, "移相"),
    "InvadaPhaserStereo": ("depth",     15.0, 92.0, "移相"),
    "TapTremolo":         ("depth",     15.0, 90.0, "颤音"),
}

MOD_ALT_KNOBS: Dict[str, Tuple[str, float, float, str]] = {
    "TapChorusFlanger":   ("Depth",     15.0, 92.0, "合唱"),
    "InvadaPhaserStereo": ("width",      2.0, 12.0, "移相"),
}

DRIVE_JUMP_CANDIDATES = [
    ("dm-TubeScreamer", {"drive": 0.42, "tone": 0.58, "level": 0.58}),
    ("CollisionDrive",  {"DRIVE": 0.48, "BRIGHT": 0.55, "LEVEL": 0.5}),
    ("dm-SD1",          {"drive": 0.45, "tone": 0.56, "level": 0.55}),
    ("GxTubeDriver",    {"DRIVE": 0.46, "TONE": 0.55, "VOLUME": 0.52}),
]

HIGHGAIN_SWAP_AMPS = [
    ("GxJcm800Pre", {"GAIN": 7.5, "Bass": 0.48, "Middle": 0.58, "Treble": 0.64, "P6v": 0.68}),
    ("GxEpic",      {"GAIN": 0.78, "TONE": 0.60, "VOLUME": 0.52, "BOOST": 1.0}),
    ("GxMetalAmp",  {"DRIVE": 11.0, "TONE": 0.58, "PREGAIN": 4.0, "GAIN1": 2.0}),
]


def detect_dead_dry_blocks(blocks: List[Dict[str, Any]]) -> List[str]:
    """Detects muted / 100%-dry FX blocks (e.g. TapChorusFlanger WetLevel < -16 dB)."""
    issues: List[str] = []
    for b in blocks:
        nm = b.get("plugin", "")
        p = b.get("params") or {}
        if nm == "TapChorusFlanger":
            wet = float(p.get("WetLevel", -6.0))
            dep = float(p.get("Depth", 50.0))
            if wet < -16.0 or dep < 5.0:
                issues.append(f"{nm}(WetLevel={wet},Depth={dep})")
        elif nm in ("dm-Reverb", "MVerb", "Shiroverb", "Modulay", "BollieDelay", "dm-SpaceEcho"):
            if "mix" in p and float(p["mix"]) < 4.0:
                issues.append(f"{nm}(mix={p['mix']})")
        elif nm == "Roomy":
            if "dry_wet" in p and float(p["dry_wet"]) < 0.04:
                issues.append(f"{nm}(dry_wet={p['dry_wet']})")
        elif nm in ("CapsPlateX2", "CapsScape"):
            if "blend" in p and float(p["blend"]) < 0.04:
                issues.append(f"{nm}(blend={p['blend']})")
        elif nm in ("DragonflyHall", "DragonflyRoom"):
            el = float(p.get("early_level", 10.0))
            ll = float(p.get("late_level", 20.0))
            if el + ll < 4.0:
                issues.append(f"{nm}(e+l={el+ll})")
        elif nm == "DragonflyPlate":
            if "early_level" in p and float(p["early_level"]) < 4.0:
                issues.append(f"{nm}(early={p['early_level']})")
        elif nm == "TapStereoEcho":
            le = float(p.get("lecholevel", -10.0))
            re_ = float(p.get("recholevel", -10.0))
            if le < -28.0 and re_ < -28.0:
                issues.append(f"{nm}(echo={le}/{re_})")
        elif nm in ("GxJcm800Pre", "GxVoxTonebender"):
            if "WET_DRY" in p and float(p["WET_DRY"]) < 10.0:
                issues.append(f"{nm}(WET_DRY={p['WET_DRY']})")
    return issues


def is_bare_non_amp_chain(blocks: List[Dict[str, Any]]) -> bool:
    """Rejects single-block bare stompboxes / comps / standalone cabs without an amp."""
    if len(blocks) != 1:
        return False
    nm = blocks[0].get("plugin", "")
    return nm not in AMP_PLUGINS


def check_cot_faithfulness(
    cot: str,
    prev_blocks: List[Dict[str, Any]],
    pred_blocks: List[Dict[str, Any]],
    active_vocab: Set[str],
    host: eng.LV2LinuxEngine,
) -> List[str]:
    """
    Deterministic CoT<->DSL faithfulness verifier (<0.2 ms):
      1. Phantom plugin mentions (Clean-121 plugin named in CoT that is NOT in prev or pred)
      2. Self-contradictory target values for the same knob inside CoT
      3. OOB target value stated in CoT (e.g. GxSaturator INTENSITY 12.0 > 10.0)
    """
    issues: List[str] = []
    if not cot or len(cot.strip()) < 15:
        return ["empty_cot"]

    allowed_names = {b["plugin"] for b in prev_blocks} | {b["plugin"] for b in pred_blocks}
    # 1. Phantom Clean-121 plugins mentioned in CoT
    for nm in active_vocab:
        if len(nm) >= 5 and nm not in allowed_names and nm in cot:
            # Word-boundary guard so substrings like "reverb" don't false-trigger
            if re.search(rf"(?<![A-Za-z0-9_]){re.escape(nm)}(?![A-Za-z0-9_])", cot):
                issues.append(f"phantom_plugin:{nm}")
                break

    # 2. Self-contradicting target values for the same knob within CoT
    # Match explicit target assignments like "RESONANCE 收到 0.358" / "RESONANCE 提到 0.417"
    knob_targets: Dict[str, List[float]] = defaultdict(list)
    for m in re.finditer(
        r"\b([A-Za-z][A-Za-z0-9_]{1,15})\s*(?:参数)?(?:降到|降至|下调至|调低至|减至|收至|收到|提升至|提高至|提到|调高至|增至|上调至|设为|定在|微调到|调整为|改到)\s*([-+]?\d+(?:\.\d+)?)",
        cot,
    ):
        kn, val = m.group(1), float(m.group(2))
        knob_targets[kn].append(val)

    for kn, vals in knob_targets.items():
        if len(vals) >= 2 and (max(vals) - min(vals)) > 0.02:
            # Allow if the same knob legitimately exists on 2 distinct plugins in pred
            owners = 0
            for b in pred_blocks:
                try:
                    meta = host.resolve(b["plugin"])
                    if any(p["kind"] == eng.PORT_CTRL_IN and p["symbol"] == kn for p in meta["ports"]):
                        owners += 1
                except Exception:
                    pass
            if owners <= 1:
                issues.append(f"cot_self_contradict:{kn}={vals}")

    # 3. OOB check for stated target values when knob uniquely maps to a pred plugin
    for kn, vals in knob_targets.items():
        ranges = []
        for b in pred_blocks:
            try:
                meta = host.resolve(b["plugin"])
                for p in meta["ports"]:
                    if p["kind"] == eng.PORT_CTRL_IN and p["symbol"] == kn:
                        ranges.append((p.get("min"), p.get("max")))
            except Exception:
                pass
        if ranges:
            for v in vals:
                ok_any = any(
                    (lo is None or v >= float(lo) - 1e-3) and (hi is None or v <= float(hi) + 1e-3)
                    for lo, hi in ranges
                )
                if not ok_any:
                    issues.append(f"cot_oob:{kn}={v}")
                    break

    return issues


def board_ports_clean(board_obj: Dict[str, Any], host: eng.LV2LinuxEngine, core_knobs: Dict[str, Set[str]]) -> bool:
    for b in board_obj.get("blocks", []):
        try:
            m = host.resolve(b["plugin"])
        except Exception:
            return False
        fixed = set((m.get("fixed_params") or {}).keys())
        valid = {pt["symbol"]: pt for pt in m["ports"] if pt["kind"] == eng.PORT_CTRL_IN}
        allowed = core_knobs.get(b["plugin"])
        for k, v in (b.get("params") or {}).items():
            if k not in valid or k in fixed:
                return False
            if allowed is not None and k not in allowed:
                return False
            fv = float(v)
            if not math.isfinite(fv):
                return False
            lo, hi = valid[k].get("min"), valid[k].get("max")
            if (lo is not None and fv < float(lo) - 1e-3) or (hi is not None and fv > float(hi) + 1e-3):
                return False
    return True


# ==============================================================================
# 2. Supplement C: Modulation Wetness/Depth & GxSaturator Contrastive Builders
# ==============================================================================

def build_mod_prompt(plugin: str, knob: str, fx_zh: str, direction: str, rng: random.Random) -> str:
    if fx_zh == "合唱":
        if direction == "up":
            return rng.choice([
                "合唱有点听不清，调的湿一点",
                "合唱太干了，湿声拉高一点",
                "把合唱调明显一点，其他别动",
                "合唱再湿一点，水波感更突出",
                f"把 {plugin} 的合唱效果调湿一点",
            ])
        return rng.choice([
            "合唱太湿太抢了，调干一点",
            "合唱稍微收弱一点，保留主体",
            "把合唱调轻一点，其他别动",
            f"把 {plugin} 调干一点",
        ])
    if direction == "up":
        return rng.choice([
            f"{fx_zh}有点听不清，调明显一点",
            f"{fx_zh}深度加大一点，更有流动感",
            f"把{fx_zh}调强一点，其他别动",
            f"把 {plugin} 的{fx_zh}幅度拉高",
        ])
    return rng.choice([
        f"{fx_zh}太抢戏了，收柔和一点",
        f"把{fx_zh}调轻一点，别晃太厉害",
        f"{fx_zh}深度调小一点，其他别动",
    ])


def build_mod_cot(
    plugin: str, knob: str, fx_zh: str, direction: str,
    old_v: float, new_v: float, kept_plugins: List[str], rng: random.Random,
) -> str:
    verb = "提至" if direction == "up" else "降至"
    kept_str = "、".join(kept_plugins) if kept_plugins else "其余参数"
    eff = f"增强{fx_zh}湿声与调制层次，让效果清晰可辨" if direction == "up" else f"收敛{fx_zh}湿声占比，避免盖住主体音色"
    return rng.choice([
        f"乐手明确要求调整{fx_zh}，我只定位到{fx_zh}模块 {plugin}，不改动箱头或箱体。将 {plugin} 的 {knob} 从 {old_v} {verb} {new_v}，{eff}；其余单块（{kept_str}）完全保持原样。",
        f"精准调整{fx_zh}槽位：把 {plugin} 的 {knob} 从 {old_v} 调整到 {new_v}，{eff}。其余单块（{kept_str}）及其所有旋钮一律不动。",
    ])


def build_saturator_prompt(direction: str, rng: random.Random) -> str:
    if direction == "up":
        return rng.choice([
            "失真度不够",
            "失真度不够，再猛一点",
            "饱和度再强一点，颗粒更足",
            "过载还是太轻了，推大一点",
        ])
    return rng.choice([
        "失真度太重了，收小一点",
        "过载饱和度拉低一点，声音干净些",
        "把饱和度降一点，其他别动",
    ])


def build_saturator_cot(
    old_v: float, new_v: float, direction: str, kept_plugins: List[str], rng: random.Random,
) -> str:
    verb = "提至" if direction == "up" else "降至"
    kept_str = "、".join(kept_plugins) if kept_plugins else "其余旋钮"
    eff = "直接拉高饱和度与谐波失真颗粒" if direction == "up" else "减轻过载饱和与毛刺，让声音更干净"
    return (
        f"只调整过载模块 GxSaturator：将 SATURATE 从 {old_v} {verb} {new_v}，{eff}（不反向改动也不超限）。"
        f"其余单块（{kept_str}）均保持原样不动。"
    )


# ==============================================================================
# 3. Parallel LV2 Verification Worker (Handles 1-Step Supplement C & Multi-Turn!)
# ==============================================================================

_W_HOST: Optional[eng.LV2LinuxEngine] = None
_W_CORE: Dict[str, Set[str]] = {}
_W_ACTIVE: Set[str] = set()


def _init_w(core_list: Dict[str, List[str]], active_list: List[str]) -> None:
    global _W_HOST, _W_CORE, _W_ACTIVE
    _W_HOST = eng.LV2LinuxEngine(force_rebuild=False)
    _W_CORE = {k: set(v) for k, v in core_list.items()}
    _W_ACTIVE = set(active_list)


def _render_pair_check(prev_b: Dict[str, Any], upd_b: Dict[str, Any], di_key: str) -> Optional[Dict[str, Any]]:
    host = _W_HOST
    assert host is not None
    if not board_ports_clean(upd_b, host, _W_CORE):
        return None
    if detect_dead_dry_blocks(upd_b.get("blocks", [])):
        return None
    rp = calib.validate_and_render_calibrated(prev_b, di_key=di_key, input_trim_db=0.0)
    if not rp["ok"]:
        return None
    ru = calib.validate_and_render_calibrated(upd_b, di_key=di_key, input_trim_db=0.0)
    if not ru["ok"]:
        return None
    da, dt = eng.split_active_tail_mr_stft(rp["audio"], ru["audio"], rp["sr"], rp["act_sec"])
    return {
        "da": float(da),
        "dt": float(dt),
        "mp": rp["metrics"],
        "mu": ru["metrics"],
    }


def _verify_supp_c_job(job: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    host = _W_HOST
    assert host is not None
    di_key = calib.select_di_key(job["instrument_family"], job["style_bucket"])
    chk = _render_pair_check(job["prev_board"], job["upd_board"], di_key)
    if chk is None or (chk["da"] + chk["dt"]) < 0.008:
        return None
    if check_cot_faithfulness(job["cot"], job["prev_board"]["blocks"], job["upd_board"]["blocks"], _W_ACTIVE, host):
        return None
    jdiff = _compute_json_diff(job["prev_board"], job["upd_board"])
    keep_syms: Set[str] = set()
    for pm in jdiff["param_modified_plugins"].values():
        keep_syms.update(pm.keys())
    try:
        prev_dsl = sp_dsl.board_json_to_sp_dsl(job["prev_board"], omit_defaults=True, keep_symbols=keep_syms, keep_in_text=job["cot"])
        upd_dsl = sp_dsl.board_json_to_sp_dsl(job["upd_board"], omit_defaults=True, keep_symbols=keep_syms, keep_in_text=job["cot"])
        if sp_dsl.parse_sp_dsl(prev_dsl)[0] is None or sp_dsl.parse_sp_dsl(upd_dsl)[0] is None:
            return None
    except Exception:
        return None
    return {
        "pair_id": job["pair_id"],
        "split": job["split"],
        "edit_tier": job["edit_tier"],
        "style_bucket": job["style_bucket"],
        "instrument_family": job["instrument_family"],
        "generator": job["generator"],
        "source_board_id": job["source_board_id"],
        "prompt_style": job["prompt_style"],
        "prev_pedalboard_json": job["prev_board"],
        "updated_pedalboard_json": job["upd_board"],
        "prev_sp_dsl": prev_dsl,
        "updated_sp_dsl": upd_dsl,
        "json_diff": jdiff,
        "ops": job["ops"],
        "user_followup": job["user_followup"],
        "alt_followups": [],
        "target_delta_cot": job["cot"],
        "probe_meta": job.get("probe_meta"),
    }


def _verify_kturn_episode(ep: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Verify every turn of a 2-4 turn dialogue in calibrated LV2 and render clean SP-DSL per turn."""
    host = _W_HOST
    assert host is not None
    di_key = calib.select_di_key(ep["instrument_family"], ep["style_bucket"])
    turns = ep["turns"]  # list of {user, board, cot, meta}
    dsls: List[str] = []

    # Verify T1 board
    b0 = turns[0]["board"]
    if not board_ports_clean(b0, host, _W_CORE) or detect_dead_dry_blocks(b0["blocks"]):
        return None
    r_prev = calib.validate_and_render_calibrated(b0, di_key=di_key, input_trim_db=0.0)
    if not r_prev["ok"]:
        return None
    try:
        d0 = sp_dsl.board_json_to_sp_dsl(b0, omit_defaults=True, keep_in_text=turns[0]["cot"])
        if sp_dsl.parse_sp_dsl(d0)[0] is None:
            return None
    except Exception:
        return None
    dsls.append(d0)

    # Verify each subsequent edit turn T2..TK
    for t_idx in range(1, len(turns)):
        prev_b = turns[t_idx - 1]["board"]
        cur_b = turns[t_idx]["board"]
        cot = turns[t_idx]["cot"]
        if not board_ports_clean(cur_b, host, _W_CORE) or detect_dead_dry_blocks(cur_b["blocks"]):
            return None
        if check_cot_faithfulness(cot, prev_b["blocks"], cur_b["blocks"], _W_ACTIVE, host):
            return None
        r_cur = calib.validate_and_render_calibrated(cur_b, di_key=di_key, input_trim_db=0.0)
        if not r_cur["ok"]:
            return None
        da, dt = eng.split_active_tail_mr_stft(r_prev["audio"], r_cur["audio"], r_prev["sr"], r_prev["act_sec"])
        if (da + dt) < 0.006:
            return None
        # For remove turns, patch tail numbers into CoT if placeholder exists
        if "{TAIL_PREV}" in cot:
            cot = cot.replace("{TAIL_PREV}", f"{r_prev['metrics']['tail_vs_body_db']:.1f}").replace(
                "{TAIL_UPD}", f"{r_cur['metrics']['tail_vs_body_db']:.1f}"
            )
            turns[t_idx]["cot"] = cot
        jdiff = _compute_json_diff(prev_b, cur_b)
        keep_syms: Set[str] = set()
        for pm in jdiff["param_modified_plugins"].values():
            keep_syms.update(pm.keys())
        try:
            dt_dsl = sp_dsl.board_json_to_sp_dsl(cur_b, omit_defaults=True, keep_symbols=keep_syms, keep_in_text=cot)
            if sp_dsl.parse_sp_dsl(dt_dsl)[0] is None:
                return None
        except Exception:
            return None
        dsls.append(dt_dsl)
        r_prev = r_cur

    for t_idx, d in enumerate(dsls):
        turns[t_idx]["sp_dsl"] = d
    return ep


# ==============================================================================
# 4. 2-4 Turn Full-Context Dialogue Generator (5 Real Conversational Patterns)
# ==============================================================================

def _apply_knob_edit(
    board: Dict[str, Any],
    axis: str,
    direction: str,
    host: eng.LV2LinuxEngine,
    core_knobs: Dict[str, Set[str]],
    rng: random.Random,
    exclude_plugins: Optional[Set[str]] = None,
    step_scale: Tuple[float, float] = (0.22, 0.38),
) -> Optional[Dict[str, Any]]:
    spec_map = {
        "gain": GAIN_KNOB_SPECS,
        "high": HIGH_KNOB_SPECS,
        "bass": BASS_KNOB_SPECS,
        "wet":  WET_KNOB_SPECS,
        "mod":  MOD_WET_DEPTH_SPECS,
    }[axis]
    blocks = board["blocks"]
    cands = [
        i for i, b in enumerate(blocks)
        if b["plugin"] in spec_map and (not exclude_plugins or b["plugin"] not in exclude_plugins)
    ]
    if not cands:
        return None
    rng.shuffle(cands)
    for idx in cands:
        pl = blocks[idx]["plugin"]
        spec = spec_map[pl]
        sym, slo, shi = spec[0], spec[1], spec[2]
        allowed = core_knobs.get(pl)
        if allowed is not None and sym not in allowed:
            continue
        kv = _get_knob_val(blocks[idx], sym, host)
        if kv is None:
            continue
        cur, plo, phi = kv
        slo, shi = max(slo, plo), min(shi, phi)
        span = shi - slo
        if span <= 1e-6:
            continue
        step = span * rng.uniform(step_scale[0], step_scale[1])
        if direction == "down":
            if cur - slo < span * 0.14:
                continue
            nv = round(max(slo, cur - step), 3)
            if cur - nv < span * 0.11:
                continue
        else:
            if shi - cur < span * 0.14:
                continue
            nv = round(min(shi, cur + step), 3)
            if nv - cur < span * 0.11:
                continue
        upd = copy.deepcopy(board)
        upd["blocks"][idx].setdefault("params", {})[sym] = nv
        kept = [b["plugin"] for i, b in enumerate(blocks) if i != idx]
        is_vol = bool(spec[3]) if axis == "gain" else False
        fx_zh = str(spec[3]) if axis in ("mod", "wet") else ""
        return {
            "upd": upd, "idx": idx, "plugin": pl, "knob": sym,
            "old": round(cur, 3), "new": nv, "kept": kept, "is_vol": is_vol, "fx_zh": fx_zh,
            "slo": slo, "shi": shi,
        }
    return None


def _apply_remove_edit(
    board: Dict[str, Any],
    rng: random.Random,
    prefer_cats: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    blocks = board["blocks"]
    if len(blocks) < 2:
        return None
    cands = []
    for idx, blk in enumerate(blocks):
        cat = PLUGIN_TO_REM_CAT.get(blk["plugin"])
        if cat is None:
            continue
        if sum(1 for x in blocks if PLUGIN_TO_REM_CAT.get(x["plugin"]) == cat) == 1:
            if prefer_cats is None or cat in prefer_cats:
                cands.append((idx, cat, blk["plugin"]))
    if not cands:
        return None
    idx, cat, pl = rng.choice(cands)
    upd = copy.deepcopy(board)
    upd["blocks"] = _reindex_slots([b for i, b in enumerate(blocks) if i != idx])
    kept = [b["plugin"] for b in upd["blocks"]]
    return {"upd": upd, "cat": cat, "plugin": pl, "kept": kept, "removed_block": copy.deepcopy(blocks[idx]), "orig_idx": idx}


def build_kturn_episodes(
    unique_boards: List[Dict[str, Any]],
    host: eng.LV2LinuxEngine,
    core_knobs: Dict[str, Set[str]],
    split: str,
    quotas: Dict[str, int],
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Build 5 real 2-4 turn conversational patterns on zero-leakage boards."""
    episodes: List[Dict[str, Any]] = []
    boards = [r for r in unique_boards if r["target_pedalboard_json"].get("topology", "serial") == "serial" and len(r["target_pedalboard_json"].get("blocks", [])) >= 2]
    rng.shuffle(boards)

    # --- Pattern 1: Sequential Multi-Intent + Cumulative Constraint Preservation (T1->T2->T3[->T4]) ---
    n_p1 = int(quotas["seq_multi_intent"] * 1.45) + 15
    for row in boards:
        if len([e for e in episodes if e["pattern"] == "seq_multi_intent"]) >= n_p1:
            break
        b1 = copy.deepcopy(row["target_pedalboard_json"])
        # T2: Either remove a removable block OR tweak gain/mod/wet
        t2_is_rem = (rng.random() < 0.42)
        t2_locked_cat = None
        t2_locked_pl = None
        if t2_is_rem:
            rem = _apply_remove_edit(b1, rng)
            if rem is None:
                continue
            b2 = rem["upd"]
            u2 = pick_remove_prompt(rem["cat"], rem["plugin"], rng)
            c2 = build_remove_cot(rem["plugin"], rem["cat"], rem["kept"], 0.0, 0.0, rng)
            if rem["cat"] in ("reverb", "delay"):
                c2 = c2.replace("0.0 dB 降至 0.0 dB", "{TAIL_PREV} dB 降至 {TAIL_UPD} dB")
            t2_locked_cat = rem["cat"]
            t2_meta = {"op": "remove", "cat": rem["cat"], "plugin": rem["plugin"]}
        else:
            ax2 = rng.choice(["gain", "mod", "wet", "high"])
            d2 = rng.choice(["down", "up"])
            ed2 = _apply_knob_edit(b1, ax2, d2, host, core_knobs, rng)
            if ed2 is None:
                continue
            b2 = ed2["upd"]
            u2 = build_mod_prompt(ed2["plugin"], ed2["knob"], ed2["fx_zh"], d2, rng) if ax2 == "mod" else build_single_dir_prompt(ax2, d2, ed2["plugin"], ed2["knob"], rng)
            c2 = build_mod_cot(ed2["plugin"], ed2["knob"], ed2["fx_zh"], d2, ed2["old"], ed2["new"], ed2["kept"], rng) if ax2 == "mod" else build_single_dir_cot(ax2, d2, ed2["plugin"], ed2["knob"], ed2["old"], ed2["new"], ed2["is_vol"], ed2["kept"], rng)
            t2_locked_pl = ed2["plugin"]
            t2_meta = {"op": "knob", "axis": ax2, "dir": d2, "plugin": ed2["plugin"], "knob": ed2["knob"], "val": ed2["new"]}

        # T3: Orthogonal edit preserving T2!
        excl = {t2_locked_pl} if t2_locked_pl else set()
        ax3_pool = ["high", "bass", "gain", "wet", "mod"]
        rng.shuffle(ax3_pool)
        ed3 = None
        ax3 = ""
        d3 = rng.choice(["up", "down"])
        for cand_ax in ax3_pool:
            ed3 = _apply_knob_edit(b2, cand_ax, d3, host, core_knobs, rng, exclude_plugins=excl)
            if ed3 is not None:
                ax3 = cand_ax
                break
        if ed3 is None:
            continue
        b3 = ed3["upd"]
        base_u3 = build_mod_prompt(ed3["plugin"], ed3["knob"], ed3["fx_zh"], d3, rng) if ax3 == "mod" else build_single_dir_prompt(ax3, d3, ed3["plugin"], ed3["knob"], rng)
        pin_suffix = rng.choice(["，刚才改好的保持不变", "，上一轮的改动别动", "，前面的设置留着", ""])
        u3 = base_u3.rstrip("。.") + pin_suffix
        c3 = build_mod_cot(ed3["plugin"], ed3["knob"], ed3["fx_zh"], d3, ed3["old"], ed3["new"], ed3["kept"], rng) if ax3 == "mod" else build_single_dir_cot(ax3, d3, ed3["plugin"], ed3["knob"], ed3["old"], ed3["new"], ed3["is_vol"], ed3["kept"], rng)
        t3_meta = {"op": "knob", "axis": ax3, "dir": d3, "plugin": ed3["plugin"], "knob": ed3["knob"], "val": ed3["new"], "locked_cat": t2_locked_cat, "locked_pl": t2_locked_pl}

        turns = [
            {"user": row["user_prompt"].strip(), "board": b1, "cot": row["target_cot"].strip(), "meta": {"op": "init"}},
            {"user": u2, "board": b2, "cot": c2, "meta": t2_meta},
            {"user": u3, "board": b3, "cot": c3, "meta": t3_meta},
        ]

        # 35% extend to T4!
        if rng.random() < 0.35:
            rem4 = _apply_remove_edit(b3, rng)
            if rem4 is not None and rem4["plugin"] != t2_locked_pl and rem4["plugin"] != ed3["plugin"]:
                u4 = pick_remove_prompt(rem4["cat"], rem4["plugin"], rng)
                c4 = build_remove_cot(rem4["plugin"], rem4["cat"], rem4["kept"], 0.0, 0.0, rng)
                if rem4["cat"] in ("reverb", "delay"):
                    c4 = c4.replace("0.0 dB 降至 0.0 dB", "{TAIL_PREV} dB 降至 {TAIL_UPD} dB")
                turns.append({"user": u4, "board": rem4["upd"], "cot": c4, "meta": {"op": "remove", "cat": rem4["cat"], "plugin": rem4["plugin"]}})

        episodes.append({
            "episode_id": f"{split}_v8_kturn_seq_{len(episodes):05d}_{_board_sig(b3)}",
            "split": split,
            "pattern": "seq_multi_intent",
            "style_bucket": row.get("style_bucket", "guitar_overdrive_rock"),
            "instrument_family": row.get("instrument_family", "electric guitar"),
            "source_board_id": row["board_id"],
            "turns": turns,
        })

    # --- Pattern 2: Overshoot & Backtrack Midpoint Interpolation (T1->T2 overshoot -> T3 midpoint!) ---
    n_p2 = int(quotas["overshoot_interp"] * 1.45) + 15
    rng.shuffle(boards)
    for row in boards:
        if len([e for e in episodes if e["pattern"] == "overshoot_interp"]) >= n_p2:
            break
        b1 = copy.deepcopy(row["target_pedalboard_json"])
        ax = rng.choice(["gain", "high", "wet", "mod", "bass"])
        d2 = rng.choice(["up", "down"])
        ed2 = _apply_knob_edit(b1, ax, d2, host, core_knobs, rng, step_scale=(0.35, 0.55))
        if ed2 is None:
            continue
        b2 = ed2["upd"]
        v1, v2 = ed2["old"], ed2["new"]
        v3 = round(0.5 * (v1 + v2), 3)
        if abs(v3 - v2) < 0.03 * (ed2["shi"] - ed2["slo"]):
            continue
        b3 = copy.deepcopy(b2)
        b3["blocks"][ed2["idx"]]["params"][ed2["knob"]] = v3

        u2 = build_mod_prompt(ed2["plugin"], ed2["knob"], ed2["fx_zh"], d2, rng) if ax == "mod" else build_single_dir_prompt(ax, d2, ed2["plugin"], ed2["knob"], rng)
        c2 = build_mod_cot(ed2["plugin"], ed2["knob"], ed2["fx_zh"], d2, v1, v2, ed2["kept"], rng) if ax == "mod" else build_single_dir_cot(ax, d2, ed2["plugin"], ed2["knob"], v1, v2, ed2["is_vol"], ed2["kept"], rng)

        d3 = "down" if d2 == "up" else "up"
        u3 = rng.choice([
            "刚才调过头了，往回收一半，回到上一版和现在中间",
            "这一版有点过猛了，退回到第一版和刚才中间的位置",
            "改得太多了，折中一下，取第一轮和上一轮的中间值，别的别动",
            "刚才那步过头了，收回来一半就行",
        ])
        kept_str = "、".join(ed2["kept"]) if ed2["kept"] else "其余旋钮"
        c3 = (
            f"结合前两轮记录，{ed2['plugin']} 的 {ed2['knob']} 在第一轮是 {v1}，上一轮调到了 {v2} 确实过头。"
            f"这次折中回调到两版中间值，将 {ed2['plugin']} 的 {ed2['knob']} 从 {v2} 调整为 {v3}。"
            f"其余单块（{kept_str}）均保持原样不动。"
        )
        episodes.append({
            "episode_id": f"{split}_v8_kturn_ovs_{len(episodes):05d}_{_board_sig(b3)}",
            "split": split,
            "pattern": "overshoot_interp",
            "style_bucket": row.get("style_bucket", "guitar_overdrive_rock"),
            "instrument_family": row.get("instrument_family", "electric guitar"),
            "source_board_id": row["board_id"],
            "turns": [
                {"user": row["user_prompt"].strip(), "board": b1, "cot": row["target_cot"].strip(), "meta": {"op": "init"}},
                {"user": u2, "board": b2, "cot": c2, "meta": {"op": "knob", "axis": ax, "dir": d2, "plugin": ed2["plugin"], "knob": ed2["knob"], "val": v2}},
                {"user": u3, "board": b3, "cot": c3, "meta": {"op": "interp", "axis": ax, "dir": d3, "plugin": ed2["plugin"], "knob": ed2["knob"], "v1": v1, "v2": v2, "target": v3}},
            ],
        })

    # --- Pattern 3: Explicit Rollback / Restore from Turn 1 + Minor Tweak ---
    n_p3 = int(quotas["rollback_restore"] * 1.45) + 15
    rng.shuffle(boards)
    for row in boards:
        if len([e for e in episodes if e["pattern"] == "rollback_restore"]) >= n_p3:
            break
        b1 = copy.deepcopy(row["target_pedalboard_json"])
        rem = _apply_remove_edit(b1, rng, prefer_cats=["reverb", "delay", "modulation", "drive_fuzz"])
        if rem is None:
            continue
        b2 = rem["upd"]
        u2 = pick_remove_prompt(rem["cat"], rem["plugin"], rng)
        c2 = build_remove_cot(rem["plugin"], rem["cat"], rem["kept"], 0.0, 0.0, rng)
        if rem["cat"] in ("reverb", "delay"):
            c2 = c2.replace("0.0 dB 降至 0.0 dB", "{TAIL_PREV} dB 降至 {TAIL_UPD} dB")

        # T3: Restore the exact removed block from T1 (optionally drier if reverb/delay)
        b3 = copy.deepcopy(b1)
        pl = rem["plugin"]
        u3 = rng.choice([
            f"还是太干/太素了，把第一版那个 {pl} 加回来吧，其他别动",
            "撤销刚才的删除，恢复第一版的完整效果器链",
            f"刚才去掉后感觉少了味道，把第一轮里的 {pl} 恢复回来",
        ])
        kept_str = "、".join(rem["kept"])
        c3 = (
            f"收到，撤销上一轮的移除操作，将第一轮中的 {pl} 原位恢复回信号链并延续其原始参数设置，"
            f"其余单块（{kept_str}）保持不变。"
        )
        episodes.append({
            "episode_id": f"{split}_v8_kturn_rbk_{len(episodes):05d}_{_board_sig(b3)}",
            "split": split,
            "pattern": "rollback_restore",
            "style_bucket": row.get("style_bucket", "guitar_overdrive_rock"),
            "instrument_family": row.get("instrument_family", "electric guitar"),
            "source_board_id": row["board_id"],
            "turns": [
                {"user": row["user_prompt"].strip(), "board": b1, "cot": row["target_cot"].strip(), "meta": {"op": "init"}},
                {"user": u2, "board": b2, "cot": c2, "meta": {"op": "remove", "cat": rem["cat"], "plugin": pl}},
                {"user": u3, "board": b3, "cot": c3, "meta": {"op": "restore", "plugin": pl}},
            ],
        })

    # --- Pattern 4: Knob Saturation -> Cross-Manifold Topology Jump (2x2 Reachability!) ---
    n_p4 = int(quotas["topo_jump"] * 1.55) + 15
    rng.shuffle(boards)
    for row in boards:
        if len([e for e in episodes if e["pattern"] == "topo_jump"]) >= n_p4:
            break
        if "bass" in (row.get("instrument_family") or "").lower():
            continue
        b1 = copy.deepcopy(row["target_pedalboard_json"])
        blocks = b1["blocks"]
        # Pick clean/low-gain amp chain with NO stompbox drive yet
        amp_idxs = [i for i, b in enumerate(blocks) if b["plugin"] in ("GxBlueAmp", "GxSupersonic", "GxPlexi", "GxUVox720k", "GxHotBox")]
        has_drive = any(PLUGIN_TO_REM_CAT.get(b["plugin"]) == "drive_fuzz" for b in blocks)
        if not amp_idxs or has_drive or len(blocks) >= 6:
            continue
        aidx = amp_idxs[0]
        amp_pl = blocks[aidx]["plugin"]
        sym, slo, shi, is_vol = GAIN_KNOB_SPECS[amp_pl]
        kv = _get_knob_val(blocks[aidx], sym, host)
        if kv is None:
            continue
        v1 = round(kv[0], 3)
        if v1 > 0.65:
            continue
        v2 = round(min(0.88, max(v1 + 0.25, 0.78)), 3)
        b2 = copy.deepcopy(b1)
        b2["blocks"][aidx].setdefault("params", {})[sym] = v2
        kept2 = [b["plugin"] for i, b in enumerate(blocks) if i != aidx]
        u2 = rng.choice(["失真度不够，把gain拉高一点", "过载感有点弱，把箱头增益推大"])
        c2 = build_single_dir_cot("gain", "up", amp_pl, sym, v1, v2, is_vol, kept2, rng)

        # T3: Still not heavy enough -> topology jump (55% ADD drive before amp, 45% SWAP to high-gain amp!)
        b3 = copy.deepcopy(b2)
        if rng.random() < 0.55:
            drv_nm, drv_params = rng.choice(DRIVE_JUMP_CANDIDATES)
            new_blk = {"slot": 1, "role": "preamp_overdrive", "plugin": drv_nm, "params": dict(drv_params)}
            new_blks = b3["blocks"][:aidx] + [new_blk] + b3["blocks"][aidx:]
            b3["blocks"] = _reindex_slots(new_blks)
            u3 = rng.choice([
                "失真度还是不够凶，只拧箱头到头了，前面加个过载推子推一下",
                "还是不够狠，颗粒子再猛一点，箱体和后面的效果留着",
            ])
            p_desc = "、".join(f"{k}={v}" for k, v in drv_params.items())
            c3 = (
                f"上一轮已把 {amp_pl} 的 {sym} 推到 {v2} 接近饱和上限，单靠继续拧箱头已到天花板。"
                f"因此这次做跨拓扑升级，在 {amp_pl} 前面新增前置过载 {drv_nm}（{p_desc}）推高输入饱和与紧致颗粒感；"
                f"原有 {amp_pl} 及链上其余单块（{'、'.join(kept2)}）全部保持原样。"
            )
            t3_meta = {"op": "topo_add_drive", "added": drv_nm}
        else:
            hg_nm, hg_params = rng.choice(HIGHGAIN_SWAP_AMPS)
            b3["blocks"][aidx] = {"slot": aidx + 1, "role": "amp_sim", "plugin": hg_nm, "params": dict(hg_params)}
            u3 = rng.choice([
                "还是不够重，直接把箱头换成高增益金属箱头吧，箱体和后级效果别动",
                "这个箱头失真天花板太低了，换个更凶的高增益箱头，其他单块保留",
            ])
            p_desc = "、".join(f"{k}={v}" for k, v in hg_params.items())
            c3 = (
                f"上一轮 {amp_pl} 的 {sym} 已推至 {v2} 仍达不到重型高增益需求，继续微调已触及该箱头物理上限。"
                f"因此我将第 {aidx+1} 槽的 {amp_pl} 替换为高增益箱头 {hg_nm}（{p_desc}），直接跃迁到高饱和重失真区；"
                f"其余单块（{'、'.join(kept2)}）全部原样保留。"
            )
            t3_meta = {"op": "topo_swap_amp", "old_amp": amp_pl, "new_amp": hg_nm}

        episodes.append({
            "episode_id": f"{split}_v8_kturn_jmp_{len(episodes):05d}_{_board_sig(b3)}",
            "split": split,
            "pattern": "topo_jump",
            "style_bucket": row.get("style_bucket", "guitar_overdrive_rock"),
            "instrument_family": row.get("instrument_family", "electric guitar"),
            "source_board_id": row["board_id"],
            "turns": [
                {"user": row["user_prompt"].strip(), "board": b1, "cot": row["target_cot"].strip(), "meta": {"op": "init"}},
                {"user": u2, "board": b2, "cot": c2, "meta": {"op": "knob", "axis": "gain", "dir": "up", "plugin": amp_pl, "knob": sym, "val": v2}},
                {"user": u3, "board": b3, "cot": c3, "meta": t3_meta},
            ],
        })

    # --- Pattern 5: Chorus/Mod Wetness Focus + Follow-up Gain/Tone Polish (Screenshot #2 multi-turn!) ---
    n_p5 = int(quotas["mod_polish"] * 1.55) + 15
    mod_boards = [r for r in boards if any(b["plugin"] in MOD_WET_DEPTH_SPECS for b in r["target_pedalboard_json"]["blocks"])]
    rng.shuffle(mod_boards)
    for row in mod_boards:
        if len([e for e in episodes if e["pattern"] == "mod_polish"]) >= n_p5:
            break
        b1 = copy.deepcopy(row["target_pedalboard_json"])
        d2 = rng.choice(["up", "down"])
        ed2 = _apply_knob_edit(b1, "mod", d2, host, core_knobs, rng)
        if ed2 is None:
            continue
        b2 = ed2["upd"]
        u2 = build_mod_prompt(ed2["plugin"], ed2["knob"], ed2["fx_zh"], d2, rng)
        c2 = build_mod_cot(ed2["plugin"], ed2["knob"], ed2["fx_zh"], d2, ed2["old"], ed2["new"], ed2["kept"], rng)

        ax3 = rng.choice(["gain", "high"])
        d3 = "down" if ax3 == "gain" else "up"
        ed3 = _apply_knob_edit(b2, ax3, d3, host, core_knobs, rng, exclude_plugins={ed2["plugin"]})
        if ed3 is None:
            continue
        b3 = ed3["upd"]
        u3 = build_single_dir_prompt(ax3, d3, ed3["plugin"], ed3["knob"], rng).rstrip("。.") + f"，刚才调好的{ed2['fx_zh']}别动"
        c3 = build_single_dir_cot(ax3, d3, ed3["plugin"], ed3["knob"], ed3["old"], ed3["new"], ed3["is_vol"], ed3["kept"], rng)

        episodes.append({
            "episode_id": f"{split}_v8_kturn_mod_{len(episodes):05d}_{_board_sig(b3)}",
            "split": split,
            "pattern": "mod_polish",
            "style_bucket": row.get("style_bucket", "guitar_ambient_mod"),
            "instrument_family": row.get("instrument_family", "electric guitar"),
            "source_board_id": row["board_id"],
            "turns": [
                {"user": row["user_prompt"].strip(), "board": b1, "cot": row["target_cot"].strip(), "meta": {"op": "init"}},
                {"user": u2, "board": b2, "cot": c2, "meta": {"op": "knob", "axis": "mod", "dir": d2, "plugin": ed2["plugin"], "knob": ed2["knob"], "val": ed2["new"]}},
                {"user": u3, "board": b3, "cot": c3, "meta": {"op": "knob", "axis": ax3, "dir": d3, "plugin": ed3["plugin"], "knob": ed3["knob"], "val": ed3["new"], "locked_pl": ed2["plugin"]}},
            ],
        })

    return episodes


# ==============================================================================
# 5. Main Build & TRL `prompt`/`completion` Packer
# ==============================================================================

def _make_pc_row(
    row_id: str,
    task_type: str,
    split: str,
    prompt_msgs: List[Dict[str, str]],
    completion_text: str,
    meta: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "id": row_id,
        "task_type": task_type,
        "split": split,
        "prompt": prompt_msgs,
        "completion": [{"role": "assistant", "content": completion_text}],
        **meta,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", default=str(ROOT / "dataset/v7_6_mt_recovered_sp_dsl"))
    ap.add_argument("--out-raw", default=str(ROOT / "dataset/v8_multiturn_sp_dsl"))
    ap.add_argument("--out-packed", default=str(ROOT / "dataset/packed_qwen06b_v8_multiturn_sp"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261221)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    src = Path(args.src_dir)
    out_raw = Path(args.out_raw)
    out_pkd = Path(args.out_packed)
    out_raw.mkdir(parents=True, exist_ok=True)
    out_pkd.mkdir(parents=True, exist_ok=True)

    reg = json.loads(CANON_PATH.read_text(encoding="utf-8"))
    active_vocab = set(reg["active_canonical_vocab"])
    core_knobs_list = reg.get("core_knobs") or {}
    core_knobs = {k: set(v) for k, v in core_knobs_list.items()}
    host = eng.LV2LinuxEngine(force_rebuild=False)
    sys_prompt = get_system_prompt("sp_dsl")

    # Preserve val/test verbatim for exact apples-to-apples tracking
    for fn in ["val_single_turn.jsonl", "test_single_turn.jsonl", "val_multi_turn.jsonl", "test_multi_turn.jsonl"]:
        shutil.copy2(src / fn, out_raw / fn)

    forbidden_bids: Set[str] = set()
    for fn in ["val_single_turn.jsonl", "test_single_turn.jsonl", "val_multi_turn.jsonl", "test_multi_turn.jsonl"]:
        for l in (src / fn).read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            for k in ("board_id", "source_board_id"):
                if r.get(k):
                    forbidden_bids.add(str(r[k]))

    # --- 1. Clean Single-Turn (remove dead-dry FX & bare cabless single-block pedals) ---
    st_raw = [json.loads(l) for l in (src / "train_single_turn.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    st_clean: List[Dict[str, Any]] = []
    st_drop_dead = 0
    st_drop_bare = 0
    for r in st_raw:
        blks = r["target_pedalboard_json"]["blocks"]
        if detect_dead_dry_blocks(blks):
            st_drop_dead += 1
            continue
        if is_bare_non_amp_chain(blks):
            st_drop_bare += 1
            continue
        st_clean.append(r)
    print(f"[1/5] ST cleaned: {len(st_raw)} -> {len(st_clean)} (dropped dead_dry={st_drop_dead}, bare_single={st_drop_bare})", flush=True)

    # --- 2. Clean & Smart-De-Dup 1-Step MT from V7.6 (prevent 3x long CoT overfit + CoT faithfulness scrub!) ---
    mt_raw = [json.loads(l) for l in (src / "train_multi_turn.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    eng_pat = re.compile(r"\b(gain|drive|dist|tone|treble|bass|mid|mids|volume|master|mix|decay|wet|dry|top)\b", re.I)
    mt_clean: List[Dict[str, Any]] = []
    alt_kept_per_base: Counter = Counter()
    mt_drop_faith = 0
    mt_drop_dead = 0
    mt_drop_dup_alt = 0

    for r in mt_raw:
        prev_b = r["prev_pedalboard_json"]
        upd_b = r["updated_pedalboard_json"]
        if detect_dead_dry_blocks(upd_b["blocks"]):
            mt_drop_dead += 1
            continue
        if not (board_ports_clean(prev_b, host, core_knobs) and board_ports_clean(upd_b, host, core_knobs)):
            continue
        if check_cot_faithfulness(r.get("target_delta_cot", ""), prev_b["blocks"], upd_b["blocks"], active_vocab, host):
            mt_drop_faith += 1
            continue

        is_alt = bool(r.get("recovered_from_alt")) or ("__alt" in r["pair_id"])
        if is_alt:
            fu = r["user_followup"].strip()
            base_id = r["pair_id"].split("__alt")[0]
            tier = r.get("edit_tier", "")
            high_val = (len(fu) <= 10) or bool(eng_pat.search(fu)) or (tier in ("tier3_add_remove", "tier2_slot_swap", "tier5_compound_struct_param"))
            if not high_val:
                if alt_kept_per_base[base_id] >= 1 or rng.random() > 0.35:
                    mt_drop_dup_alt += 1
                    continue
                alt_kept_per_base[base_id] += 1
        mt_clean.append(r)

    print(
        f"[2/5] 1-Step MT cleaned: {len(mt_raw)} -> {len(mt_clean)} "
        f"(dropped dead_dry={mt_drop_dead}, cot_unfaithful={mt_drop_faith}, redundant_long_alt={mt_drop_dup_alt})",
        flush=True,
    )

    # Deduplicate clean train boards strictly excluding val/test
    seen_bid: Set[str] = set()
    train_unique: List[Dict[str, Any]] = []
    for r in st_clean:
        bid = r.get("board_id", "")
        if bid and bid not in forbidden_bids and bid not in seen_bid:
            seen_bid.add(bid)
            train_unique.append(r)

    # --- 3. Supplement C: Modulation Wetness/Depth & GxSaturator Bidirectional Contrast ---
    supp_c_jobs: List[Dict[str, Any]] = []
    mod_boards = [r for r in train_unique if any(b["plugin"] in MOD_WET_DEPTH_SPECS for b in r["target_pedalboard_json"]["blocks"])]
    sat_boards = [r for r in train_unique if any(b["plugin"] == "GxSaturator" for b in r["target_pedalboard_json"]["blocks"])]
    rng.shuffle(mod_boards)
    rng.shuffle(sat_boards)

    for row in mod_boards[:420]:
        b1 = copy.deepcopy(row["target_pedalboard_json"])
        for direction in ("up", "down"):
            ed = _apply_knob_edit(b1, "mod", direction, host, core_knobs, rng)
            if ed is None:
                continue
            fu = build_mod_prompt(ed["plugin"], ed["knob"], ed["fx_zh"], direction, rng)
            cot = build_mod_cot(ed["plugin"], ed["knob"], ed["fx_zh"], direction, ed["old"], ed["new"], ed["kept"], rng)
            supp_c_jobs.append({
                "pair_id": f"train_v8_mod_{direction}_{len(supp_c_jobs):05d}_{_board_sig(ed['upd'])}",
                "split": "train",
                "edit_tier": "tier1_mod_contrast",
                "style_bucket": row.get("style_bucket", "guitar_ambient_mod"),
                "instrument_family": row.get("instrument_family", "electric guitar"),
                "generator": "v8_mod_contrast",
                "source_board_id": row["board_id"],
                "prompt_style": "explicit_mod_wet",
                "prev_board": b1,
                "upd_board": ed["upd"],
                "user_followup": fu,
                "cot": cot,
                "ops": [{"op_type": "param", "axis": f"mod_{direction}", "plugin": ed["plugin"], "changes": {ed["knob"]: {"from": ed["old"], "to": ed["new"]}}}],
            })

    for row in sat_boards[:160]:
        b1 = copy.deepcopy(row["target_pedalboard_json"])
        idxs = [i for i, b in enumerate(b1["blocks"]) if b["plugin"] == "GxSaturator"]
        if not idxs:
            continue
        idx = idxs[0]
        kv = _get_knob_val(b1["blocks"][idx], "SATURATE", host)
        if kv is None:
            continue
        cur = round(kv[0], 3)
        kept = [b["plugin"] for i, b in enumerate(b1["blocks"]) if i != idx]
        for direction in ("up", "down"):
            nv = _compute_stepped_val(cur, 10.0, 92.0, direction, rng)
            if nv is None:
                continue
            upd = copy.deepcopy(b1)
            upd["blocks"][idx].setdefault("params", {})["SATURATE"] = nv
            fu = build_saturator_prompt(direction, rng)
            cot = build_saturator_cot(cur, nv, direction, kept, rng)
            supp_c_jobs.append({
                "pair_id": f"train_v8_sat_{direction}_{len(supp_c_jobs):05d}_{_board_sig(upd)}",
                "split": "train",
                "edit_tier": "tier1_dir_contrast",
                "style_bucket": row.get("style_bucket", "guitar_overdrive_rock"),
                "instrument_family": row.get("instrument_family", "electric guitar"),
                "generator": "v8_sat_contrast",
                "source_board_id": row["board_id"],
                "prompt_style": "explicit_sat_dir",
                "prev_board": b1,
                "upd_board": upd,
                "user_followup": fu,
                "cot": cot,
                "ops": [{"op_type": "param", "axis": f"gain_{direction}", "plugin": "GxSaturator", "changes": {"SATURATE": {"from": cur, "to": nv}}}],
            })

    # --- 4. True 2-4 Turn Native Full-Context Episodes (Train + Zero-Leakage Test Probe) ---
    kturn_quotas = {
        "seq_multi_intent": 750,
        "overshoot_interp": 500,
        "rollback_restore": 350,
        "topo_jump": 350,
        "mod_polish": 250,
    }
    ep_jobs = build_kturn_episodes(train_unique, host, core_knobs, "train", kturn_quotas, rng)
    print(f"[3/5] LV2-verifying {len(supp_c_jobs)} Supplement-C + {len(ep_jobs)} 2-4 turn episodes ({args.workers} CPU workers)...", flush=True)

    supp_c_verified: List[Dict[str, Any]] = []
    ep_verified_by_pat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_w, initargs=(core_knobs_list, list(active_vocab))) as pool:
        for res in pool.map(_verify_supp_c_job, supp_c_jobs, chunksize=16):
            if res is not None:
                res.pop("probe_meta", None)
                supp_c_verified.append(res)
        for res in pool.map(_verify_kturn_episode, ep_jobs, chunksize=16):
            if res is not None:
                pat = res["pattern"]
                if len(ep_verified_by_pat[pat]) < kturn_quotas[pat]:
                    ep_verified_by_pat[pat].append(res)

    all_episodes = [ep for pat in kturn_quotas for ep in ep_verified_by_pat[pat]]
    print(
        f"  Verified Supplement-C={len(supp_c_verified)} | 2-4 Turn Episodes={len(all_episodes)} -> "
        f"{ {k: len(v) for k, v in ep_verified_by_pat.items()} }",
        flush=True,
    )

    # Save raw V8 files
    with (out_raw / "train_single_turn.jsonl").open("w", encoding="utf-8") as fh:
        for r in st_clean:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    mt_final = mt_clean + supp_c_verified
    with (out_raw / "train_multi_turn.jsonl").open("w", encoding="utf-8") as fh:
        for r in mt_final:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out_raw / "train_kturn_dialogues.jsonl").open("w", encoding="utf-8") as fh:
        for ep in all_episodes:
            fh.write(json.dumps(ep, ensure_ascii=False) + "\n")

    # Build zero-leakage V8 probes strictly from test_single_turn.jsonl
    test_st = [json.loads(l) for l in (src / "test_single_turn.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    test_seen: Set[str] = set()
    test_unique = []
    for r in test_st:
        bid = r.get("board_id", "")
        if bid and bid not in test_seen and not detect_dead_dry_blocks(r["target_pedalboard_json"]["blocks"]) and not is_bare_non_amp_chain(r["target_pedalboard_json"]["blocks"]):
            test_seen.add(bid)
            test_unique.append(r)

    # Expand existing V7.6 92-item IF-MT probe with ~28 unseen mod/chorus + GxSaturator test probes
    base_probe = [json.loads(l) for l in (src / "test_if_mt_probe.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    extra_probe_jobs: List[Dict[str, Any]] = []
    for row in [r for r in test_unique if any(b["plugin"] in MOD_WET_DEPTH_SPECS for b in r["target_pedalboard_json"]["blocks"])][:25]:
        b1 = copy.deepcopy(row["target_pedalboard_json"])
        for direction in ("up", "down"):
            ed = _apply_knob_edit(b1, "mod", direction, host, core_knobs, rng)
            if ed is None:
                continue
            fu = build_mod_prompt(ed["plugin"], ed["knob"], ed["fx_zh"], direction, rng)
            cot = build_mod_cot(ed["plugin"], ed["knob"], ed["fx_zh"], direction, ed["old"], ed["new"], ed["kept"], rng)
            extra_probe_jobs.append({
                "pair_id": f"test_probe_v8_mod_{direction}_{len(extra_probe_jobs):04d}_{_board_sig(ed['upd'])}",
                "split": "test_probe",
                "edit_tier": "tier1_mod_contrast",
                "style_bucket": row.get("style_bucket", "guitar_ambient_mod"),
                "instrument_family": row.get("instrument_family", "electric guitar"),
                "generator": "v8_mod_probe",
                "source_board_id": row["board_id"],
                "prompt_style": "explicit_mod_wet",
                "prev_board": b1,
                "upd_board": ed["upd"],
                "user_followup": fu,
                "cot": cot,
                "ops": [{"op_type": "param", "axis": f"mod_{direction}", "plugin": ed["plugin"], "changes": {ed["knob"]: {"from": ed["old"], "to": ed["new"]}}}],
                "probe_meta": {
                    "kind": "mod_dir",
                    "axis": "mod",
                    "direction": direction,
                    "target_plugin": ed["plugin"],
                    "target_knob": ed["knob"],
                    "must_preserve_plugins": ed["kept"],
                },
            })

    test_kturn_q = {"seq_multi_intent": 20, "overshoot_interp": 15, "rollback_restore": 10, "topo_jump": 10, "mod_polish": 10}
    test_ep_jobs = build_kturn_episodes(test_unique, host, core_knobs, "test_probe", test_kturn_q, rng)

    extra_probe_ok: List[Dict[str, Any]] = []
    test_eps_by_pat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_w, initargs=(core_knobs_list, list(active_vocab))) as pool:
        for res in pool.map(_verify_supp_c_job, extra_probe_jobs, chunksize=8):
            if res is not None and len(extra_probe_ok) < 28:
                extra_probe_ok.append(res)
        for res in pool.map(_verify_kturn_episode, test_ep_jobs, chunksize=8):
            if res is not None:
                pat = res["pattern"]
                if len(test_eps_by_pat[pat]) < test_kturn_q[pat]:
                    test_eps_by_pat[pat].append(res)

    with (out_raw / "test_if_mt_v8_probe.jsonl").open("w", encoding="utf-8") as fh:
        for r in base_probe + extra_probe_ok:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    test_eps = [ep for pat in test_kturn_q for ep in test_eps_by_pat[pat]]
    with (out_raw / "test_kturn_v8_probe.jsonl").open("w", encoding="utf-8") as fh:
        for ep in test_eps:
            fh.write(json.dumps(ep, ensure_ascii=False) + "\n")

    # --- 5. Pack ALL Splits into TRL 1.14.2 `prompt` / `completion` Native Format ---
    print("[4/5] Packing V8 splits into TRL prompt/completion format (100% SP-DSL roundtrip verified)...", flush=True)

    def _pack_st_mt_split(split: str, st_rows: List[Dict[str, Any]], mt_rows: List[Dict[str, Any]], eps: List[Dict[str, Any]]) -> Tuple[int, int]:
        packed: List[Dict[str, Any]] = []
        kturn_rows = 0
        for r in st_rows:
            cot = r["target_cot"].strip()
            dsl = sp_dsl.board_json_to_sp_dsl(r["target_pedalboard_json"], omit_defaults=True, keep_in_text=cot)
            assert sp_dsl.parse_sp_dsl(dsl)[0] is not None, f"ST roundtrip fail {r['sample_id']}"
            comp = f"<think>\n{cot}\n</think>\n{sp_dsl.format_sp_dsl_fenced(dsl)}"
            packed.append(_make_pc_row(
                r["sample_id"], "single_turn", split,
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": r["user_prompt"].strip()}],
                comp,
                {"granularity": r.get("granularity", ""), "edit_tier": "", "style_bucket": r.get("style_bucket", ""), "instrument_family": r.get("instrument_family", "")},
            ))
        for r in mt_rows:
            cot = r["target_delta_cot"].strip()
            keep_syms: Set[str] = set()
            for pm in ((r.get("json_diff") or {}).get("param_modified_plugins") or {}).values():
                if isinstance(pm, dict):
                    keep_syms.update(pm.keys())
            prev_dsl = sp_dsl.board_json_to_sp_dsl(r["prev_pedalboard_json"], omit_defaults=True, keep_symbols=keep_syms, keep_in_text=cot)
            next_dsl = sp_dsl.board_json_to_sp_dsl(r["updated_pedalboard_json"], omit_defaults=True, keep_symbols=keep_syms, keep_in_text=cot)
            assert sp_dsl.parse_sp_dsl(prev_dsl)[0] is not None and sp_dsl.parse_sp_dsl(next_dsl)[0] is not None
            um = f"当前 LV2 音色链：\n{sp_dsl.format_sp_dsl_fenced(prev_dsl)}\n\n修改需求：{r['user_followup'].strip()}"
            comp = f"<think>\n{cot}\n</think>\n{sp_dsl.format_sp_dsl_fenced(next_dsl)}"
            packed.append(_make_pc_row(
                r["pair_id"], "multi_turn_1step", split,
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": um}],
                comp,
                {"granularity": "", "edit_tier": r.get("edit_tier", ""), "style_bucket": r.get("style_bucket", ""), "instrument_family": r.get("instrument_family", "")},
            ))
        # Expand each 2-4 turn episode into full-context Turn 2, Turn 3, [Turn 4] training examples!
        # Past assistant turns carry ONLY clean SP-DSL (matching Qwen3 native chat template stripping);
        # active completion carries full <think>...</think> + SP-DSL so completion_only_loss trains CoT+DSL cleanly!
        for ep in eps:
            turns = ep["turns"]
            hist: List[Dict[str, str]] = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": turns[0]["user"]},
                {"role": "assistant", "content": sp_dsl.format_sp_dsl_fenced(turns[0]["sp_dsl"])},
            ]
            for t_idx in range(1, len(turns)):
                cur_u = turns[t_idx]["user"]
                cur_cot = turns[t_idx]["cot"]
                cur_dsl = sp_dsl.format_sp_dsl_fenced(turns[t_idx]["sp_dsl"])
                prompt_msgs = hist + [{"role": "user", "content": cur_u}]
                comp = f"<think>\n{cur_cot}\n</think>\n{cur_dsl}"
                packed.append(_make_pc_row(
                    f"{ep['episode_id']}__t{t_idx+1}", "multi_turn_chat", split,
                    prompt_msgs, comp,
                    {"granularity": f"turn_{t_idx+1}", "edit_tier": f"kturn_{ep['pattern']}", "style_bucket": ep["style_bucket"], "instrument_family": ep["instrument_family"]},
                ))
                kturn_rows += 1
                hist = prompt_msgs + [{"role": "assistant", "content": cur_dsl}]

        if split == "train":
            rng.shuffle(packed)
        out_p = out_pkd / f"{split}.jsonl"
        with out_p.open("w", encoding="utf-8") as fh:
            for row in packed:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        return len(packed), kturn_rows

    val_st = [json.loads(l) for l in (out_raw / "val_single_turn.jsonl").open(encoding="utf-8") if l.strip()]
    val_mt = [json.loads(l) for l in (out_raw / "val_multi_turn.jsonl").open(encoding="utf-8") if l.strip()]
    test_mt = [json.loads(l) for l in (out_raw / "test_multi_turn.jsonl").open(encoding="utf-8") if l.strip()]

    n_tr, n_ktr = _pack_st_mt_split("train", st_clean, mt_final, all_episodes)
    n_va, _ = _pack_st_mt_split("val", val_st, val_mt, [])
    n_te, _ = _pack_st_mt_split("test", test_st, test_mt, [])

    manifest = {
        "version": "v8_multiturn_sp_dsl",
        "elapsed_s": round(time.time() - t0, 1),
        "packed_counts": {"train": n_tr, "val": n_va, "test": n_te},
        "train_breakdown": {
            "single_turn_clean": len(st_clean),
            "st_dropped_dead_dry": st_drop_dead,
            "st_dropped_bare_single": st_drop_bare,
            "mt_1step_clean_total": len(mt_final),
            "mt_1step_from_v76_filtered": len(mt_clean),
            "mt_1step_supp_c_mod_sat": len(supp_c_verified),
            "mt_1step_dropped_cot_unfaithful": mt_drop_faith,
            "mt_1step_dropped_dead_dry": mt_drop_dead,
            "kturn_episodes": len(all_episodes),
            "kturn_packed_turn_rows": n_ktr,
            "kturn_by_pattern": {k: len(v) for k, v in ep_verified_by_pat.items()},
        },
        "eval_probes": {
            "test_if_mt_v8_probe": len(base_probe) + len(extra_probe_ok),
            "test_kturn_v8_probe_episodes": len(test_eps),
        },
        "zero_leakage_forbidden_board_ids": len(forbidden_bids),
    }
    (out_raw / "v8_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[5/5] === V8 FULL-CONTEXT MULTI-TURN DATASET COMPLETE ===", flush=True)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
