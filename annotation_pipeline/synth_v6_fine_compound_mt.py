#!/usr/bin/env python3
"""
V6 Fine-Grained & Compound Multi-Turn Edit Synthesis Pipeline (LV2-Verified + Local Qwen3.8-27B-FP8).

Two phases:
  Phase A (--phase candidates): Pure CPU + LV2 DSP engine.
    Generates zero-leakage train/val/test multi-turn candidate pairs from V6 repaired boards:
      - tier1_fine_param           (1 surgical knob edit across 19 acoustic/knob axes)
      - tier4_compound_2way        (2 orthogonal knob edits, prioritizing 2 distinct blocks, e.g. "前级gain调小+混响减弱")
      - tier4_compound_3way        (3 orthogonal knob edits across 2-3 blocks)
      - tier5_compound_struct_param (1 canonical signal-chain structure edit + 1 fine knob tweak)
    Every pair is rendered through LV2LinuxEngine to verify:
      - Both prev & updated pass audio QC
      - Audible acoustic change (MR-STFT >= 0.012)
      - Exact real acoustic deltas (crest, tail, centroid, 6-band energy) recorded for Phase B.

  Phase B (--phase qwen): Local Qwen3.8-27B-FP8 (http://127.0.0.1:8008/v1).
    Synthesizes diverse, authentic Chinese musician follow-ups (45% direct fine-grained/knob directives,
    35% mixed perceptual+component directives, 20% pure subjective colloquial directives) +
    strictly grounded first-person Pedal Isolated target_delta_cot.
    Resumable checkpoint + strict_audit + modified-plugin coverage gate.
"""

import argparse
import copy
import hashlib
import json
import math
import random
import re
import sys
import threading
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

ROOT = Path("/data/local/guitar_oia_train")
WORK_DIR = ROOT / "dataset/v6_sp_dsl_work"
CAND_DIR = WORK_DIR / "synth_mt_candidates"
CAND_DIR.mkdir(parents=True, exist_ok=True)
CKPT_PATH = WORK_DIR / "synth_mt_qwen_ckpt.jsonl"

sys.path.insert(0, str(ROOT / "lv2_env"))
sys.path.insert(0, str(ROOT / "scripts"))
import sp_dsl
from build_v6_clean_priors import (
    NAME_TO_PORTS,
    NAME_TO_URI,
    clamp_param,
    classify_block,
    compute_json_diff,
    get_param,
    make_block,
)
from finish_v5_qwen_on_5090 import (
    QWEN_MODEL,
    QWEN_URL,
    NO_PROXY_OPENER,
    _plugin_mentioned,
    _try_parse_json,
    strict_audit,
)

LOCK = threading.Lock()


# ==============================================================================
# 1. Atomic Fine-Grained Knob Edit Operators (19 musical axes)
# ==============================================================================

# Plugin -> primary gain/drive knob specs: (sym, min_ok, max_ok, step_down_frac, step_up_delta)
AMP_GAIN_MAP = {
    "GxSupersonic":    ("GAIN",     0.05, 0.85),
    "GxBlueAmp":       ("VOLUME",   0.12, 0.85),
    "GxPlexi":         ("VOLUME",   0.08, 0.85),
    "GxUVox720k":      ("GAIN",     0.08, 0.85),
    "GxHotBox":        ("GAIN",     0.10, 0.85),
    "GxCreamMachine":  ("VOLUME",   0.12, 0.85),
    "GxEpic":          ("GAIN",     0.12, 0.88),
    "GxBottleRocket":  ("GAIN",     0.12, 0.88),
    "GxVMK2":          ("GAIN",     0.12, 0.88),
    "GxBoobTube":      ("DRIVE",    0.10, 0.85),
    "GxMicroAmp":      ("GAIN",     0.06, 0.80),
    "GxSVT":           ("VOLUME",   0.10, 0.60),
    "GxVBassPreAmp":   ("VOLUME",   0.15, 0.72),
}

DRIVE_GAIN_MAP = {
    "dm-TubeScreamer":      ("drive",     0.08, 0.88),
    "GxSD1":                ("DRIVE",     0.08, 0.88),
    "ChowCentaur":          ("gain",      0.08, 0.88),
    "TAP Tubewarmth":       ("drive",     0.50, 9.00),
    "GxSaturator":          ("SATURATE",  10.0, 90.0),
    "GxBaJaTubeDriver":     ("DRIVE",     0.08, 0.88),
    "Prefreak":             ("Level",     0.15, 0.90),
    "dm-Fuzz":              ("gain",      0.10, 0.90),
    "Open Big Muff":        ("sustain",   0.10, 0.90),
    "GxSuperFuzz":          ("GAIN",      0.10, 0.90),
    "GxVoodooFuzz":         ("GAIN",      0.10, 0.90),
    "GxVintageFuzzMaster":  ("GAIN",      0.10, 0.90),
    "GxAxisFace":           ("ATTACK",    0.10, 0.85),
    "GxToneMachine":        ("SUSTAIN",   0.10, 0.90),
}

# Reverb wet mix knobs: (sym, lo_floor, hi_cap_nonamb, hi_cap_amb)
REVERB_MIX_MAP = {
    "Roomy":                                             ("dry_wet",     0.06, 0.30, 0.48),
    "C* Plate - Versatile plate reverb":                 ("blend",       0.05, 0.25, 0.40),
    "C* PlateX2 - Stereo in/out Versatile plate reverb": ("blend",       0.05, 0.25, 0.40),
    "dm-Reverb":                                         ("mix",         6.0,  26.0, 42.0),
    "MVerb":                                             ("mix",         6.0,  26.0, 42.0),
    "Shiroverb":                                         ("mix",         6.0,  26.0, 40.0),
    "Dragonfly Room Reverb":                             ("late_level",  4.0,  22.0, 36.0),
    "Dragonfly Hall Reverb":                             ("late_level",  4.0,  22.0, 36.0),
    "Dragonfly Plate Reverb":                            ("early_level", 4.0,  22.0, 36.0),
    "Dragonfly Early Reflections":                       ("early_level", 4.0,  22.0, 32.0),
    "reverb":                                            ("out_mix",     0.05, 0.25, 0.42),
}

REVERB_TAIL_MAP = {
    "Roomy":                                             ("time",   0.08, 0.55, 0.75),
    "C* Plate - Versatile plate reverb":                 ("tail",   0.08, 0.52, 0.72),
    "C* PlateX2 - Stereo in/out Versatile plate reverb": ("tail",   0.08, 0.52, 0.72),
    "dm-Reverb":                                         ("decay",  12.0, 56.0, 78.0),
    "MVerb":                                             ("decay",  10.0, 52.0, 72.0),
    "Shiroverb":                                         ("decay",  10.0, 42.0, 62.0),
    "Dragonfly Room Reverb":                             ("decay",  0.25, 1.80, 3.20),
    "Dragonfly Hall Reverb":                             ("decay",  0.35, 2.00, 3.40),
    "Dragonfly Plate Reverb":                            ("decay",  0.25, 1.80, 3.20),
    "reverb":                                            ("rt_mid", 1.00, 2.20, 3.60),
}

DELAY_MIX_MAP = {
    "Modulay":                           ("mix",        8.0,  30.0, 44.0),
    "Bollie Delay":                      ("mix",        6.0,  26.0, 40.0),
    "C* Scape - Stereo delay + Filters": ("blend",      0.08, 0.34, 0.48),
    "TAP Stereo Echo":                   ("lecholevel", -28.0, -8.5, -4.5),
    "dm-SpaceEcho":                      ("mix",        8.0,  28.0, 42.0),
}

DELAY_FB_MAP = {
    "Modulay":                           ("repeats",   10.0, 38.0, 56.0),
    "Bollie Delay":                      ("feedback",  8.0,  36.0, 48.0),
    "C* Scape - Stereo delay + Filters": ("feedback",  0.10, 0.36, 0.48),
    "TAP Stereo Echo":                   ("lfeedback", 8.0,  36.0, 48.0),
    "dm-SpaceEcho":                      ("feedback",  10.0, 38.0, 50.0),
}

LOW_KNOB_MAP = {
    "GxSupersonic": ("BASS", 0.08, 0.90),
    "GxPlexi": ("BASS", 0.08, 0.90),
    "GxUVox720k": ("BASS", 0.08, 0.90),
    "GxHotBox": ("BASS", 0.08, 0.90),
    "GxCreamMachine": ("BASS", 0.08, 0.90),
    "GxSVT": ("BASS", 0.12, 0.90),
    "GxVBassPreAmp": ("BASS", 0.12, 0.90),
    "GxUltraCab": ("RESONANCE", 0.08, 0.88),
    "ZamEQ2": ("boostl", -8.0, 8.0),
}

MID_KNOB_MAP = {
    "GxPlexi": ("MID", 0.08, 0.90),
    "GxSVT": ("MIDDLE", 0.08, 0.90),
    "GxVBassPreAmp": ("MID", 0.08, 0.90),
    "GxUltraCab": ("MIDS", 0.10, 0.90),
    "ZamEQ2": ("boost1", -8.0, 8.0),
    "Kuiza": ("Lo_Mid", 0.10, 0.90),
}

HIGH_KNOB_MAP = {
    "GxSupersonic": ("TREBLE", 0.08, 0.90),
    "GxBlueAmp": ("TONE", 0.10, 0.90),
    "GxPlexi": ("TREBLE", 0.08, 0.90),
    "GxUVox720k": ("TREBLE", 0.08, 0.90),
    "GxHotBox": ("TREBLE", 0.08, 0.90),
    "GxCreamMachine": ("TREBLE", 0.08, 0.90),
    "GxEpic": ("TONE", 0.08, 0.90),
    "GxSVT": ("TREBLE", 0.08, 0.88),
    "GxVBassPreAmp": ("TREBLE", 0.08, 0.88),
    "GxUltraCab": ("TOP", 0.08, 0.88),
    "dm-TubeScreamer": ("tone", 0.10, 0.90),
    "ChowCentaur": ("treble", 0.10, 0.90),
    "GxSD1": ("TONE", 220.0, 880.0),
    "ZamEQ2": ("boosth", -8.0, 8.0),
}

MOD_DEPTH_MAP = {
    "CS Chorus 1": ("mod_amp_1", 0.2, 6.0),
    "CS Chorus 2": ("mod_amp_1", 0.2, 6.0),
    "TAP Chorus/Flanger": ("Depth", 10.0, 85.0),
    "C* PhaserII - Mono phaser modulated by a Lorenz fractal": ("depth", 0.10, 0.88),
    "CS Phaser 1 with LFO": ("depth", 0.10, 0.88),
    "Invada Stereo Phaser (stereo in)": ("width", 1.0, 9.0),
    "Harmless": ("depth", 15.0, 90.0),
}

# Mutual exclusion groups so compound edits are truly orthogonal!
AXIS_FAMILY = {
    "preamp_gain_down": "gain", "preamp_gain_up": "gain",
    "drive_less": "drive", "drive_more": "drive",
    "reverb_weaker": "reverb", "reverb_stronger": "reverb", "reverb_shorter": "reverb_tail",
    "delay_weaker": "delay", "delay_stronger": "delay", "delay_less_fb": "delay_fb",
    "low_tighten": "low", "low_thicken": "low",
    "mid_boost": "mid", "mid_scoop": "mid",
    "high_tame": "high", "high_brighter": "high",
    "comp_tighter": "comp", "comp_looser": "comp",
    "mod_subtler": "mod", "mod_deeper": "mod",
    "cab_tighter": "cab",
}

# Preferred high-value musician 2-way compound combinations (heavily sampled!)
PREFERRED_2WAY = [
    ("preamp_gain_down", "reverb_weaker"),
    ("preamp_gain_down", "reverb_shorter"),
    ("preamp_gain_down", "low_tighten"),
    ("preamp_gain_down", "delay_weaker"),
    ("preamp_gain_down", "reverb_stronger"),
    ("preamp_gain_up",   "high_tame"),
    ("preamp_gain_up",   "low_tighten"),
    ("preamp_gain_up",   "reverb_weaker"),
    ("drive_less",       "reverb_weaker"),
    ("drive_less",       "delay_less_fb"),
    ("drive_more",       "high_tame"),
    ("drive_more",       "reverb_weaker"),
    ("reverb_weaker",    "delay_weaker"),
    ("reverb_weaker",    "low_tighten"),
    ("reverb_shorter",   "low_tighten"),
    ("low_tighten",      "mid_boost"),
    ("low_tighten",      "high_brighter"),
    ("low_thicken",      "high_tame"),
    ("comp_tighter",     "mid_boost"),
    ("comp_tighter",     "low_thicken"),
    ("comp_tighter",     "reverb_weaker"),
    ("comp_looser",      "high_brighter"),
    ("mod_subtler",      "reverb_weaker"),
    ("mod_subtler",      "high_brighter"),
    ("cab_tighter",      "preamp_gain_down"),
    ("cab_tighter",      "reverb_weaker"),
    ("delay_less_fb",    "high_tame"),
]


def propose_atomic_edit(
    blocks: List[Dict[str, Any]],
    axis: str,
    style_bucket: str,
    rng: random.Random,
    exclude_slots: Optional[Set[int]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Finds an eligible block for `axis`, computes a musically calibrated knob change,
    and returns an op descriptor dict (or None if not applicable).
    """
    is_amb = (style_bucket == "guitar_ambient_mod")
    is_clean = style_bucket in ("guitar_clean", "bass_clean")
    excl = exclude_slots or set()
    cands = []

    for idx, blk in enumerate(blocks):
        if idx in excl:
            continue
        pn = blk["plugin"]

        if axis in ("preamp_gain_down", "preamp_gain_up") and pn in AMP_GAIN_MAP:
            sym, lo, hi = AMP_GAIN_MAP[pn]
            cur = get_param(blk, sym)
            if axis == "preamp_gain_down":
                if cur - lo >= 0.06:
                    drop = max(0.06, cur * rng.uniform(0.28, 0.48))
                    nv = clamp_param(pn, sym, max(lo, cur - drop))
                    if cur - nv >= 0.05:
                        cands.append((idx, pn, {sym: (cur, nv)}, "把前级/音箱增益调小一点"))
            else:
                cap = min(hi, 0.28 if (is_clean and pn == "GxBlueAmp") else (0.14 if (is_clean and pn == "GxSupersonic") else hi))
                if cap - cur >= 0.06:
                    inc = min(cap - cur, max(0.07, (cap - lo) * rng.uniform(0.18, 0.34)))
                    nv = clamp_param(pn, sym, cur + inc)
                    if nv - cur >= 0.05:
                        cands.append((idx, pn, {sym: (cur, nv)}, "把前级/音箱增益推大一点"))

        elif axis in ("drive_less", "drive_more") and pn in DRIVE_GAIN_MAP:
            sym, lo, hi = DRIVE_GAIN_MAP[pn]
            cur = get_param(blk, sym)
            span = hi - lo
            if axis == "drive_less":
                if cur - lo >= 0.10 * span:
                    nv = clamp_param(pn, sym, max(lo, cur - span * rng.uniform(0.20, 0.38)))
                    if cur - nv >= 0.08 * span:
                        cands.append((idx, pn, {sym: (cur, nv)}, "把过载/失真驱动度收小一点"))
            else:
                if hi - cur >= 0.12 * span:
                    nv = clamp_param(pn, sym, min(hi, cur + span * rng.uniform(0.18, 0.34)))
                    if nv - cur >= 0.08 * span:
                        cands.append((idx, pn, {sym: (cur, nv)}, "把过载/失真驱动稍微加大一点"))

        elif axis in ("reverb_weaker", "reverb_stronger") and pn in REVERB_MIX_MAP:
            sym, lo, hi_na, hi_a = REVERB_MIX_MAP[pn]
            hi = hi_a if is_amb else hi_na
            cur = get_param(blk, sym)
            span = hi - lo
            if axis == "reverb_weaker":
                if cur - lo >= 0.18 * span:
                    nv = clamp_param(pn, sym, max(lo, cur - max(0.25 * span, cur * rng.uniform(0.35, 0.55))))
                    if cur - nv >= 0.14 * span:
                        cands.append((idx, pn, {sym: (cur, nv)}, "把混响湿度减弱一点、更干一些"))
            else:
                if hi - cur >= 0.20 * span:
                    nv = clamp_param(pn, sym, min(hi, cur + span * rng.uniform(0.30, 0.55)))
                    if nv - cur >= 0.15 * span:
                        cands.append((idx, pn, {sym: (cur, nv)}, "把混响稍微增强一点点空间感"))

        elif axis == "reverb_shorter" and pn in REVERB_TAIL_MAP:
            sym, lo, hi_na, hi_a = REVERB_TAIL_MAP[pn]
            hi = hi_a if is_amb else hi_na
            cur = get_param(blk, sym)
            span = hi - lo
            if cur - lo >= 0.20 * span:
                nv = clamp_param(pn, sym, max(lo, cur - span * rng.uniform(0.28, 0.52)))
                if cur - nv >= 0.15 * span:
                    cands.append((idx, pn, {sym: (cur, nv)}, "把混响尾音衰减收短一点"))

        elif axis in ("delay_weaker", "delay_stronger") and pn in DELAY_MIX_MAP:
            sym, lo, hi_na, hi_a = DELAY_MIX_MAP[pn]
            hi = hi_a if is_amb else hi_na
            cur = get_param(blk, sym)
            span = hi - lo
            if axis == "delay_weaker":
                if cur - lo >= 0.18 * span:
                    nv = clamp_param(pn, sym, max(lo, cur - span * rng.uniform(0.30, 0.55)))
                    if cur - nv >= 0.15 * span:
                        changes = {sym: (cur, nv)}
                        if pn == "TAP Stereo Echo":
                            cur_r = get_param(blk, "recholevel")
                            changes["recholevel"] = (cur_r, clamp_param(pn, "recholevel", nv))
                        cands.append((idx, pn, changes, "把延迟混合度减弱一点"))
            else:
                if hi - cur >= 0.20 * span:
                    nv = clamp_param(pn, sym, min(hi, cur + span * rng.uniform(0.28, 0.50)))
                    if nv - cur >= 0.15 * span:
                        changes = {sym: (cur, nv)}
                        if pn == "TAP Stereo Echo":
                            cur_r = get_param(blk, "recholevel")
                            changes["recholevel"] = (cur_r, clamp_param(pn, "recholevel", nv))
                        cands.append((idx, pn, changes, "把延迟稍微调明显一点"))

        elif axis == "delay_less_fb" and pn in DELAY_FB_MAP:
            sym, lo, hi_na, hi_a = DELAY_FB_MAP[pn]
            hi = hi_a if is_amb else hi_na
            cur = get_param(blk, sym)
            span = hi - lo
            if cur - lo >= 0.20 * span:
                nv = clamp_param(pn, sym, max(lo, cur - span * rng.uniform(0.30, 0.55)))
                if cur - nv >= 0.15 * span:
                    changes = {sym: (cur, nv)}
                    if pn == "TAP Stereo Echo":
                        cur_r = get_param(blk, "rhaasfeedback")
                        changes["rhaasfeedback"] = (cur_r, clamp_param(pn, "rhaasfeedback", nv))
                    cands.append((idx, pn, changes, "把延迟反馈次数收少一点"))

        elif axis in ("low_tighten", "low_thicken"):
            if pn == "HighPassFilter" and axis == "low_tighten":
                cur = get_param(blk, "Freq")
                if cur <= 160.0:
                    nv = clamp_param(pn, "Freq", cur + rng.uniform(35.0, 75.0))
                    cands.append((idx, pn, {"Freq": (cur, nv)}, "提高高通截止频率，收紧低频轰鸣"))
            elif pn in LOW_KNOB_MAP:
                sym, lo, hi = LOW_KNOB_MAP[pn]
                cur = get_param(blk, sym)
                span = hi - lo
                if axis == "low_tighten" and cur - lo >= 0.15 * span:
                    nv = clamp_param(pn, sym, max(lo, cur - span * rng.uniform(0.18, 0.34)))
                    if cur - nv >= 0.12 * span:
                        cands.append((idx, pn, {sym: (cur, nv)}, "把低频收紧一点、减少轰鸣浑浊"))
                elif axis == "low_thicken" and hi - cur >= 0.15 * span:
                    nv = clamp_param(pn, sym, min(hi, cur + span * rng.uniform(0.18, 0.32)))
                    if nv - cur >= 0.12 * span:
                        cands.append((idx, pn, {sym: (cur, nv)}, "把低频再厚实稳重一点"))

        elif axis in ("mid_boost", "mid_scoop") and pn in MID_KNOB_MAP:
            sym, lo, hi = MID_KNOB_MAP[pn]
            cur = get_param(blk, sym)
            span = hi - lo
            if axis == "mid_boost" and hi - cur >= 0.15 * span:
                nv = clamp_param(pn, sym, min(hi, cur + span * rng.uniform(0.18, 0.34)))
                if nv - cur >= 0.12 * span:
                    cands.append((idx, pn, {sym: (cur, nv)}, "把中频稍微推出来一点、更有穿透力"))
            elif axis == "mid_scoop" and cur - lo >= 0.15 * span:
                nv = clamp_param(pn, sym, max(lo, cur - span * rng.uniform(0.18, 0.34)))
                if cur - nv >= 0.12 * span:
                    cands.append((idx, pn, {sym: (cur, nv)}, "把中频微微收一点、听感更通透现代"))

        elif axis in ("high_tame", "high_brighter") and pn in HIGH_KNOB_MAP:
            sym, lo, hi = HIGH_KNOB_MAP[pn]
            cur = get_param(blk, sym)
            span = hi - lo
            if axis == "high_tame" and cur - lo >= 0.15 * span:
                nv = clamp_param(pn, sym, max(lo, cur - span * rng.uniform(0.18, 0.34)))
                if cur - nv >= 0.12 * span:
                    cands.append((idx, pn, {sym: (cur, nv)}, "把高频压暗柔和一点、去掉刺耳毛刺"))
            elif axis == "high_brighter" and hi - cur >= 0.15 * span:
                nv = clamp_param(pn, sym, min(hi, cur + span * rng.uniform(0.18, 0.34)))
                if nv - cur >= 0.12 * span:
                    cands.append((idx, pn, {sym: (cur, nv)}, "把高频稍微提亮一点、拨弦更清晰通透"))

        elif axis in ("comp_tighter", "comp_looser"):
            if pn in ("ZamComp", "ZamCompX2"):
                thr = get_param(blk, "thr")
                rat = get_param(blk, "rat")
                if axis == "comp_tighter" and thr >= -26.0:
                    nv_t = clamp_param(pn, "thr", thr - rng.uniform(4.5, 8.5))
                    nv_r = clamp_param(pn, "rat", min(10.0, rat + rng.uniform(1.2, 2.8)))
                    cands.append((idx, pn, {"thr": (thr, nv_t), "rat": (rat, nv_r)}, "把压缩再压紧实一点、收稳拨弦动态"))
                elif axis == "comp_looser" and thr <= -14.0 and rat >= 2.2:
                    nv_t = clamp_param(pn, "thr", min(-6.0, thr + rng.uniform(4.5, 8.0)))
                    nv_r = clamp_param(pn, "rat", max(1.5, rat - rng.uniform(0.8, 2.2)))
                    cands.append((idx, pn, {"thr": (thr, nv_t), "rat": (rat, nv_r)}, "把压缩放松一点、多保留拨弦动态"))
            elif pn.startswith("Invada Compressor"):
                thr = get_param(blk, "threshold")
                rat = get_param(blk, "ratio")
                if axis == "comp_tighter" and thr >= -26.0:
                    nv_t = clamp_param(pn, "threshold", thr - rng.uniform(4.5, 8.0))
                    nv_r = clamp_param(pn, "ratio", min(10.0, rat + rng.uniform(1.2, 2.6)))
                    cands.append((idx, pn, {"threshold": (thr, nv_t), "ratio": (rat, nv_r)}, "把压缩再压紧实一点、延音更稳"))
                elif axis == "comp_looser" and thr <= -14.0 and rat >= 2.2:
                    nv_t = clamp_param(pn, "threshold", min(-6.0, thr + rng.uniform(4.5, 8.0)))
                    nv_r = clamp_param(pn, "ratio", max(1.4, rat - rng.uniform(0.8, 2.0)))
                    cands.append((idx, pn, {"threshold": (thr, nv_t), "ratio": (rat, nv_r)}, "把压缩放松一点、多留触弦起伏"))

        elif axis in ("mod_subtler", "mod_deeper") and pn in MOD_DEPTH_MAP:
            sym, lo, hi = MOD_DEPTH_MAP[pn]
            cur = get_param(blk, sym)
            span = hi - lo
            if axis == "mod_subtler" and cur - lo >= 0.20 * span:
                nv = clamp_param(pn, sym, max(lo, cur - span * rng.uniform(0.28, 0.50)))
                if cur - nv >= 0.15 * span:
                    cands.append((idx, pn, {sym: (cur, nv)}, "把调制深度收柔和一点、别晃得太明显"))
            elif axis == "mod_deeper" and hi - cur >= 0.20 * span:
                nv = clamp_param(pn, sym, min(hi, cur + span * rng.uniform(0.25, 0.45)))
                if nv - cur >= 0.15 * span:
                    cands.append((idx, pn, {sym: (cur, nv)}, "把调制起伏稍微调明显一点"))

        elif axis == "cab_tighter" and pn == "GxUltraCab":
            res_v = get_param(blk, "RESONANCE")
            sz_v = get_param(blk, "SIZE")
            if res_v >= 0.35 or sz_v >= 0.45:
                ch = {}
                if res_v >= 0.35:
                    ch["RESONANCE"] = (res_v, clamp_param(pn, "RESONANCE", res_v - rng.uniform(0.14, 0.26)))
                if sz_v >= 0.45:
                    ch["SIZE"] = (sz_v, clamp_param(pn, "SIZE", sz_v - rng.uniform(0.14, 0.26)))
                if ch:
                    cands.append((idx, pn, ch, "把箱体共鸣和箱体体型收紧一点"))

    if not cands:
        return None
    idx, pn, changes, zh_hint = rng.choice(cands)
    return {
        "op_type": "param",
        "axis": axis,
        "slot_idx": idx,
        "plugin": pn,
        "changes": {k: {"from": round(v[0], 3), "to": round(v[1], 3)} for k, v in changes.items()},
        "zh_hint": zh_hint,
    }


def apply_param_op(blocks: List[Dict[str, Any]], op: Dict[str, Any]) -> None:
    blk = blocks[op["slot_idx"]]
    blk.setdefault("params", {})
    for sym, pair in op["changes"].items():
        blk["params"][sym] = pair["to"]


def propose_struct_op(
    blocks: List[Dict[str, Any]],
    style_bucket: str,
    instrument_family: str,
    rng: random.Random,
) -> Optional[Tuple[List[Dict[str, Any]], Dict[str, Any]]]:
    """
    Applies 1 canonical topological edit (strictly respecting signal-chain order!)
    and returns (new_blocks, op_descriptor).
    """
    is_bass = ("bass" in (instrument_family or "").lower()) or style_bucket.startswith("bass")
    cats = [classify_block(b)[0] for b in blocks]
    new_b = copy.deepcopy(blocks)
    options = []

    # 1. Insert subtle overdrive BEFORE amp (if guitar, has amp, no drive, len < 6)
    if (not is_bass) and ("amp" in cats) and ("drive" not in cats) and len(blocks) <= 5:
        amp_i = cats.index("amp")
        od_choice = rng.choice([
            ("dm-TubeScreamer", "preamp_overdrive", {"drive": round(rng.uniform(0.16, 0.34), 3), "tone": round(rng.uniform(0.48, 0.62), 3), "level": 0.5}),
            ("ChowCentaur", "preamp_overdrive", {"gain": round(rng.uniform(0.16, 0.32), 3), "treble": round(rng.uniform(0.48, 0.60), 3), "level": 0.48, "mode": 0}),
            ("GxSD1", "preamp_overdrive", {"DRIVE": round(rng.uniform(0.16, 0.32), 3), "LEVEL": -12.0, "TONE": round(rng.uniform(480.0, 680.0), 1)}),
        ])
        options.append(("add_pre_amp_od", amp_i, od_choice, "在音箱前加一块轻微过载增加中频颗粒感"))

    # 2. Insert HighPassFilter BEFORE amp/drive to tighten low end
    if ("amp" in cats or "bass_amp" in cats) and all(b["plugin"] != "HighPassFilter" for b in blocks) and len(blocks) <= 5:
        amp_i = next(i for i, c in enumerate(cats) if c in ("amp", "bass_amp"))
        freq = round(rng.uniform(45.0, 75.0), 1) if is_bass else round(rng.uniform(78.0, 125.0), 1)
        options.append(("add_pre_hpf", amp_i, ("HighPassFilter", "post_eq", {"Freq": freq, "Order": 1}), "在音箱前加一道高通滤波切掉多余低频轰鸣"))

    # 3. Append subtle calibrated reverb AT THE END (if no reverb & not bass_clean)
    if (style_bucket != "bass_clean") and ("reverb" not in cats) and len(blocks) <= 5:
        rev_choice = rng.choice([
            ("Roomy", "reverb", {"dry_wet": round(rng.uniform(0.14, 0.24), 3), "time": round(rng.uniform(0.28, 0.44), 3), "damping": 0.5}),
            ("C* Plate - Versatile plate reverb", "reverb", {"blend": round(rng.uniform(0.10, 0.19), 3), "tail": round(rng.uniform(0.26, 0.42), 3), "damping": 0.25}),
            ("Dragonfly Room Reverb", "reverb", {"dry_level": 90.0, "early_level": 10.0, "late_level": round(rng.uniform(10.0, 17.0), 1), "decay": round(rng.uniform(0.8, 1.4), 2)}),
        ])
        options.append(("add_subtle_reverb", len(blocks), rev_choice, "在链尾补一点克制自然的房间/板式混响"))

    # 4. Remove delay or modulation or reverb (if len >= 3)
    for target_cat, zh in [("delay", "把多余的延迟去掉让弹奏更干脆"), ("mod", "去掉调制单块让声音更直接"), ("reverb", "把混响关掉/去掉做成干爽贴脸音色")]:
        if target_cat in cats and len(blocks) >= 3:
            rm_i = cats.index(target_cat)
            options.append((f"remove_{target_cat}", rm_i, blocks[rm_i]["plugin"], zh))

    if not options:
        return None
    kind, idx, payload, zh_hint = rng.choice(options)
    if kind.startswith("add_"):
        pn, role, params = payload
        blk = make_block(pn, role, params)
        new_b.insert(idx, blk)
        for s_i, b in enumerate(new_b, 1):
            b["slot"] = s_i
        return new_b, {"op_type": "struct_add", "axis": kind, "plugin": pn, "insert_slot": idx + 1, "params": blk["params"], "zh_hint": zh_hint}
    else:
        rm_p = new_b.pop(idx)["plugin"]
        for s_i, b in enumerate(new_b, 1):
            b["slot"] = s_i
        return new_b, {"op_type": "struct_remove", "axis": kind, "plugin": rm_p, "zh_hint": zh_hint}


# ==============================================================================
# 2. LV2 Candidate Generator & Acoustic Verifier (Phase A)
# ==============================================================================

def _lv2_verify_pairs(batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    import lv2_rl_env as rl
    verified = []
    for cand in batch:
        di_key = "bass" if "bass" in (cand["instrument_family"] or "").lower() else "strat"
        p_dag, p_err = sp_dsl.parse_sp_dsl(cand["prev_sp_dsl"])
        u_dag, u_err = sp_dsl.parse_sp_dsl(cand["updated_sp_dsl"])
        if p_dag is None or u_dag is None:
            continue
        r0 = rl.validate_and_render(p_dag, di_key=di_key)
        if not r0["ok"]:
            continue
        r1 = rl.validate_and_render(u_dag, di_key=di_key)
        if not r1["ok"]:
            continue

        # Measure real acoustic delta
        y0, y1 = r0["audio"], r1["audio"]
        m0, m1 = r0["metrics"], r1["metrics"]
        act_n = int(3.0 * 48000)
        mono0, mono1 = 0.5 * (y0[0] + y0[1]), 0.5 * (y1[0] + y1[1])
        # Fast MR-STFT / psycho distance via rl helper
        dist = rl.composite_sound_matching_distance(y1, m1, y0, m0, sr=48000, act_sec=3.0)
        d_total = float(dist.get("d_act", 0.0)) + float(dist.get("d_tail", 0.0))
        if d_total < 0.012:
            continue

        act0 = float(np.sqrt(np.mean(mono0[:act_n] ** 2)) + 1e-12)
        tail0 = float(np.sqrt(np.mean(mono0[act_n:] ** 2)) + 1e-12)
        act1 = float(np.sqrt(np.mean(mono1[:act_n] ** 2)) + 1e-12)
        tail1 = float(np.sqrt(np.mean(mono1[act_n:] ** 2)) + 1e-12)
        b0 = m0.get("bands_6", [0]*6)
        b1 = m1.get("bands_6", [0]*6)
        cand["lv2_delta"] = {
            "active_mrstft": round(float(dist.get("d_act", 0.0)), 4),
            "tail_mrstft": round(float(dist.get("d_tail", 0.0)), 4),
            "phi_delta": round(float(dist.get("phi", 0.0)), 4),
            "crest_prev_db": round(float(m0["crest_db"]), 2),
            "crest_upd_db": round(float(m1["crest_db"]), 2),
            "tail_prev_db": round(float(20.0 * math.log10(tail0 / act0)), 2),
            "tail_upd_db": round(float(20.0 * math.log10(tail1 / act1)), 2),
            "centroid_prev_hz": round(float(m0.get("centroid_hz", 0.0)), 1),
            "centroid_upd_hz": round(float(m1.get("centroid_hz", 0.0)), 1),
            "low_band_delta_pct": round(100.0 * ((b1[0] + b1[1]) - (b0[0] + b0[1])), 2) if len(b0) >= 6 else 0.0,
            "mid_band_delta_pct": round(100.0 * ((b1[2] + b1[3]) - (b0[2] + b0[3])), 2) if len(b0) >= 6 else 0.0,
            "high_band_delta_pct": round(100.0 * ((b1[4] + b1[5]) - (b0[4] + b0[5])), 2) if len(b0) >= 6 else 0.0,
        }
        cand["prev_sp_tree"] = p_dag["sp_tree"]
        cand["updated_sp_tree"] = u_dag["sp_tree"]
        verified.append(cand)
    return verified


def generate_candidates_for_split(split: str, targets: Dict[str, int], seed: int = 2026) -> List[Dict[str, Any]]:
    rng = random.Random(seed + (0 if split == "train" else (100 if split == "val" else 200)))
    st_path = WORK_DIR / f"{split}_single_turn_repaired.jsonl"
    rows = [json.loads(l) for l in st_path.open(encoding="utf-8") if l.strip()]

    # Unique clean repaired boards for this split ONLY (zero leakage!)
    boards: List[Dict[str, Any]] = []
    seen = set()
    for r in rows:
        bid = r["board_id"]
        if bid not in seen:
            seen.add(bid)
            boards.append(r)

    all_axes = list(AXIS_FAMILY.keys())
    raw_cands: List[Dict[str, Any]] = []
    seen_sigs: Set[str] = set()
    prompt_styles = ["direct_knob"] * 45 + ["mixed"] * 35 + ["perceptual"] * 20

    def try_register(tier: str, r0: Dict[str, Any], prev_b: Dict[str, Any], upd_b: Dict[str, Any], ops: List[Dict[str, Any]]):
        jdiff = compute_json_diff(prev_b, upd_b)
        if not jdiff["added_plugins"] and not jdiff["removed_plugins"] and not jdiff["param_modified_plugins"]:
            return False
        keep_syms: Set[str] = set()
        for pmap in (jdiff.get("param_modified_plugins") or {}).values():
            if isinstance(pmap, dict):
                keep_syms.update(pmap.keys())
        p_dsl = sp_dsl.board_json_to_sp_dsl(prev_b, omit_defaults=True, keep_symbols=keep_syms)
        u_dsl = sp_dsl.board_json_to_sp_dsl(upd_b, omit_defaults=True, keep_symbols=keep_syms)
        if p_dsl.strip() == u_dsl.strip():
            return False
        sig = hashlib.md5((p_dsl + "|||" + u_dsl).encode()).hexdigest()[:12]
        if sig in seen_sigs:
            return False
        seen_sigs.add(sig)
        pair_id = f"{split}_v6mt_{tier}_{len(raw_cands)+1:05d}_{sig[:6]}"
        raw_cands.append({
            "pair_id": pair_id,
            "source_board_id": r0["board_id"],
            "split": split,
            "edit_tier": tier,
            "style_bucket": r0["style_bucket"],
            "instrument_family": r0["instrument_family"],
            "prompt_style": rng.choice(prompt_styles),
            "ops": ops,
            "prev_pedalboard_json": prev_b,
            "updated_pedalboard_json": upd_b,
            "prev_sp_dsl": p_dsl,
            "updated_sp_dsl": u_dsl,
            "json_diff": jdiff,
        })
        return True

    # Over-generate 1.45x so after LV2 audibility gate we hit target counts cleanly
    oversample = 1.45

    # 1. tier1_fine_param
    want = int(targets["tier1_fine_param"] * oversample)
    got = 0; tries = 0
    axis_cycle = list(all_axes)
    while got < want and tries < want * 12:
        tries += 1
        r0 = rng.choice(boards)
        ax = axis_cycle[tries % len(axis_cycle)]
        prev_b = copy.deepcopy(r0["target_pedalboard_json"])
        upd_b = copy.deepcopy(prev_b)
        op = propose_atomic_edit(upd_b["blocks"], ax, r0["style_bucket"], rng)
        if op is None:
            continue
        apply_param_op(upd_b["blocks"], op)
        if try_register("tier1_fine_param", r0, prev_b, upd_b, [op]):
            got += 1

    # 2. tier4_compound_2way (65% from PREFERRED_2WAY + 35% arbitrary orthogonal 2-block combos)
    want = int(targets["tier4_compound_2way"] * oversample)
    got = 0; tries = 0
    while got < want and tries < want * 18:
        tries += 1
        r0 = rng.choice(boards)
        prev_b = copy.deepcopy(r0["target_pedalboard_json"])
        if len(prev_b["blocks"]) < 2:
            continue
        upd_b = copy.deepcopy(prev_b)
        if rng.random() < 0.65:
            ax1, ax2 = rng.choice(PREFERRED_2WAY)
        else:
            ax1 = rng.choice(all_axes)
            ax2 = rng.choice([a for a in all_axes if AXIS_FAMILY[a] != AXIS_FAMILY[ax1]])
        op1 = propose_atomic_edit(upd_b["blocks"], ax1, r0["style_bucket"], rng)
        if op1 is None:
            continue
        # Prefer editing a DIFFERENT slot for op2 (true multi-block compound!)
        op2 = propose_atomic_edit(upd_b["blocks"], ax2, r0["style_bucket"], rng, exclude_slots={op1["slot_idx"]})
        if op2 is None:
            # Allow same slot only if orthogonal family (e.g. amp GAIN down + amp BASS down)
            if AXIS_FAMILY[ax1] == AXIS_FAMILY[ax2]:
                continue
            op2 = propose_atomic_edit(upd_b["blocks"], ax2, r0["style_bucket"], rng)
            if op2 is None or (set(op1["changes"].keys()) & set(op2["changes"].keys())):
                continue
        apply_param_op(upd_b["blocks"], op1)
        apply_param_op(upd_b["blocks"], op2)
        if try_register("tier4_compound_2way", r0, prev_b, upd_b, [op1, op2]):
            got += 1

    # 3. tier4_compound_3way
    want = int(targets["tier4_compound_3way"] * oversample)
    got = 0; tries = 0
    while got < want and tries < want * 25:
        tries += 1
        r0 = rng.choice(boards)
        prev_b = copy.deepcopy(r0["target_pedalboard_json"])
        if len(prev_b["blocks"]) < 2:
            continue
        upd_b = copy.deepcopy(prev_b)
        picked_ops = []
        used_fams: Set[str] = set()
        used_slots: Set[int] = set()
        shuffled_axes = rng.sample(all_axes, len(all_axes))
        for ax in shuffled_axes:
            if AXIS_FAMILY[ax] in used_fams:
                continue
            op = propose_atomic_edit(upd_b["blocks"], ax, r0["style_bucket"], rng, exclude_slots=used_slots if len(used_slots) < len(upd_b["blocks"]) else set())
            if op is None:
                op = propose_atomic_edit(upd_b["blocks"], ax, r0["style_bucket"], rng)
            if op is None:
                continue
            # Ensure no knob overlap on same slot
            overlap = any(o["slot_idx"] == op["slot_idx"] and (set(o["changes"]) & set(op["changes"])) for o in picked_ops)
            if overlap:
                continue
            picked_ops.append(op)
            used_fams.add(AXIS_FAMILY[ax])
            used_slots.add(op["slot_idx"])
            if len(picked_ops) == 3:
                break
        if len(picked_ops) < 3:
            continue
        for op in picked_ops:
            apply_param_op(upd_b["blocks"], op)
        if try_register("tier4_compound_3way", r0, prev_b, upd_b, picked_ops):
            got += 1

    # 4. tier5_compound_struct_param
    want = int(targets["tier5_compound_struct_param"] * oversample)
    got = 0; tries = 0
    while got < want and tries < want * 18:
        tries += 1
        r0 = rng.choice(boards)
        prev_b = copy.deepcopy(r0["target_pedalboard_json"])
        res_s = propose_struct_op(prev_b["blocks"], r0["style_bucket"], r0["instrument_family"], rng)
        if res_s is None:
            continue
        new_blocks, sop = res_s
        # Also apply 1 fine param op on one of the EXISTING blocks!
        added_plugin = sop["plugin"] if sop["op_type"] == "struct_add" else None
        excl_slots = {i for i, b in enumerate(new_blocks) if b["plugin"] == added_plugin}
        op_p = None
        for ax in rng.sample(all_axes, 8):
            op_p = propose_atomic_edit(new_blocks, ax, r0["style_bucket"], rng, exclude_slots=excl_slots)
            if op_p is not None:
                break
        if op_p is None:
            continue
        apply_param_op(new_blocks, op_p)
        upd_b = {"topology": "serial", "blocks": new_blocks}
        if try_register("tier5_compound_struct_param", r0, prev_b, upd_b, [sop, op_p]):
            got += 1

    print(f"[{split}] Generated {len(raw_cands)} raw candidates; running LV2 verification...", flush=True)
    workers = 12
    chunks = [raw_cands[i::workers] for i in range(workers)]
    verified_all: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for batch_out in ex.map(_lv2_verify_pairs, chunks):
            verified_all.extend(batch_out)

    # Cap each tier cleanly to target size
    by_tier = defaultdict(list)
    for c in verified_all:
        by_tier[c["edit_tier"]].append(c)
    final_cands: List[Dict[str, Any]] = []
    for tier, want_n in targets.items():
        lst = by_tier[tier]
        rng.shuffle(lst)
        final_cands.extend(lst[:want_n])
        print(f"  [{split}] {tier:28s}: verified={len(lst):4d} -> kept={min(len(lst), want_n):4d}", flush=True)

    out_p = CAND_DIR / f"{split}_candidates.jsonl"
    out_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in final_cands) + "\n", encoding="utf-8")
    return final_cands


# ==============================================================================
# 3. Qwen3.8-27B Teacher Synthesis (Phase B)
# ==============================================================================

SYS_SYNTH_MT = """你是资深电吉他/电贝斯音色工程师，负责为多轮音色微调数据集撰写高质量的【乐手追问】与【第一人称音色师思考过程】。

严格要求（全部必须遵守）：
1. 返回严格 JSON：
   {
     "user_followup": "主要乐手追问（自然中文口语，覆盖全部改动方向）",
     "alt_followups": ["同义换一种说法1", "同义换一种说法2"],
     "target_delta_cot": "第一人称中文音色师思考过程（110-260字）"
   }
2. **user_followup & alt_followups 禁令与风格**：
   - **绝对禁止**出现任何具体 LV2 插件名（如 GxSupersonic/Roomy/ZamComp/GxUltraCab/Modulay/ChowCentaur/Bollie/Dragonfly/Shiroverb 等）、吉他品牌（Fender/Strat/Gibson/Les Paul）或拾音器词（单线圈/双线圈/琴颈/琴桥）。
   - 可以使用通用乐手/混音术语（如“前级 gain”“箱头增益”“过载驱动”“混响”“延迟反馈”“低频”“中频”“高频”“压缩”“箱体共鸣”“调制深度”）。
   - 必须完整涵盖给定的全部修改方向（复合指令必须把 2 个或 3 个调整点都自然说清楚，例如“把前级 gain 调小点，混响减弱点”）。
   - 请严格按指定的提示风格（直白参数部件指令 / 听感+部件混合 / 主观口语听感）来写。
3. **target_delta_cot 严格规范**：
   - 自然流畅的第一人称音色师口吻，**严禁**编号标题（如[1.]）、元话术（如“根据遥测”“修改记录”“对比音频”“json_diff”“目标数值”）、吉他品牌或拾音器词。
   - 必须**逐一明确说出每个被改动单块的精确插件全称与新版旋钮数值**（与修改后 Line DSL 100% 一致），并简要交代该旋钮调高/调低的声学权衡。
   - 若有增删单块，必须说明新单块为何放在该信号流位置（例如过载放音箱前、高通放音箱前、混响放链尾）。
   - 必须**明确声明其余未改动的单块保持原样**（不要乱动用户没要求的部分）。"""


def call_qwen_mt(user_msg: str, temperature: float = 0.55) -> Optional[Dict[str, Any]]:
    payload = {
        "model": QWEN_MODEL,
        "messages": [
            {"role": "system", "content": SYS_SYNTH_MT},
            {"role": "user", "content": user_msg},
        ],
        "temperature": temperature,
        "max_tokens": 900,
        "response_format": {"type": "json_object"},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    for attempt in range(5):
        req = urllib.request.Request(
            QWEN_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with NO_PROXY_OPENER.open(req, timeout=180) as r:
                data = json.loads(r.read().decode("utf-8"))
            content = (data["choices"][0]["message"].get("content") or "").strip()
            parsed = _try_parse_json(content)
            if isinstance(parsed, dict):
                return parsed
            payload["temperature"] = min(0.85, payload["temperature"] + 0.08)
        except Exception:
            if attempt == 4:
                return None
            time.sleep(min(10.0, 1.5 * (attempt + 1)))
    return None


def build_synth_prompt(c: Dict[str, Any]) -> str:
    style_desc = {
        "direct_knob": "【细粒度直白参数/部件指令】：像熟悉效果器的乐手直接指明要微调哪些部件和方向（例如“把前级gain调小点，混响减弱点”“压缩再压紧实点，延迟反馈少点”“低频轰鸣收一下，中频微推一点”），简洁干脆。",
        "mixed": "【听感+部件混合指令】：先点出一点听感问题再说要调哪些部件（例如“现在失真稍微冲了点，把前级增益往回收一格，顺便把空间尾音也压干点”）。",
        "perceptual": "【纯主观口语听感指令】：用自然口语听感描述所有改动方向（例如“声音现在太湿又有点太炸，收干净利落一点，低频也紧致些”），不要直接念旋钮英文名。",
    }[c["prompt_style"]]

    op_lines = []
    changed_plugins = set()
    for op in c["ops"]:
        changed_plugins.add(op["plugin"])
        if op["op_type"] == "param":
            ch_s = ", ".join(f"{k}: {v['from']} -> {v['to']}" for k, v in op["changes"].items())
            op_lines.append(f"  - 微调单块 {op['plugin']}：{ch_s}（意图：{op['zh_hint']}）")
        elif op["op_type"] == "struct_add":
            op_lines.append(f"  - 新增单块 {op['plugin']} 到第 {op['insert_slot']} 格，参数 {op['params']}（意图：{op['zh_hint']}）")
        elif op["op_type"] == "struct_remove":
            op_lines.append(f"  - 移除单块 {op['plugin']}（意图：{op['zh_hint']}）")

    prev_plugins = [b["plugin"] for b in c["prev_pedalboard_json"]["blocks"]]
    untouched = [p for p in prev_plugins if p not in changed_plugins]
    d = c["lv2_delta"]
    return (
        f"乐器：{c['instrument_family']} | 风格桶：{c['style_bucket']} | 编辑层级：{c['edit_tier']}\n"
        f"要求提示词风格：{style_desc}\n\n"
        f"修改前 Line DSL：\n{c['prev_sp_dsl']}\n\n"
        f"修改后 Line DSL：\n{c['updated_sp_dsl']}\n\n"
        f"本次精确改动清单（全部都要体现在追问和思考里）：\n" + "\n".join(op_lines) + "\n"
        f"未改动、原样保留的单块：{', '.join(untouched) if untouched else '无'}\n\n"
        f"真实听感变化参考（严禁在回复中引用数字遥测，仅用于保证听感描述准确）：\n"
        f"  峰均比(动态): {d['crest_prev_db']} -> {d['crest_upd_db']} dB | "
        f"尾音/主体比(湿度): {d['tail_prev_db']} -> {d['tail_upd_db']} dB | "
        f"频谱质心(明暗): {d['centroid_prev_hz']} -> {d['centroid_upd_hz']} Hz | "
        f"低/中/高频能量变化: {d['low_band_delta_pct']:+.1f}% / {d['mid_band_delta_pct']:+.1f}% / {d['high_band_delta_pct']:+.1f}%"
    )


def validate_synth_item(res: Dict[str, Any], c: Dict[str, Any]) -> Tuple[bool, str]:
    up = (res.get("user_followup") or "").strip()
    alts = [str(a).strip() for a in (res.get("alt_followups") or []) if str(a).strip()][:3]
    cot = (res.get("target_delta_cot") or "").strip()
    if len(up) < 6 or len(up) > 120:
        return False, "bad_prompt_len"
    if len(cot) < 80:
        return False, "cot_too_short"
    if re.search(r"(遥测|修改清单|精确改动|对比音频|json_diff|新版|旧版|峰均比\s*[\d.]+|频谱质心)", cot):
        return False, "meta_leak"

    # Check plugin name leak in user_followup and alt_followups against BOTH prev & updated boards
    all_prompt_txt = " ".join([up] + alts).lower()
    all_plugins = {b["plugin"] for b in c["prev_pedalboard_json"]["blocks"]} | {b["plugin"] for b in c["updated_pedalboard_json"]["blocks"]}
    generic = {"reverb", "delay", "chorus", "flanger", "phaser", "tremolo", "overdrive", "distortion", "fuzz", "drop", "capo", "comp", "eq", "roomy"}
    for p in all_plugins:
        pl = p.lower()
        if len(pl) >= 4 and pl not in generic and pl in all_prompt_txt:
            return False, f"plugin_leak_in_prompt:{p}"
        tok0 = re.split(r"[\s(\-]", pl)[0]
        if len(tok0) >= 5 and tok0 not in generic and tok0 in all_prompt_txt:
            return False, f"plugin_tok_leak:{tok0}"

    # Verify every changed plugin is mentioned in target_delta_cot
    changed_plugins = {op["plugin"] for op in c["ops"]}
    for p in changed_plugins:
        if not _plugin_mentioned(p, cot):
            return False, f"missed_changed_plugin:{p}"

    # Run strict_audit on updated board
    aud = strict_audit(cot, c["updated_pedalboard_json"], up, is_multiturn=True, alt_paraphrases=alts)
    if not aud.get("pass"):
        return False, f"audit:{aud}"
    return True, "ok"


def append_ckpt(obj: Dict[str, Any]):
    with LOCK:
        with CKPT_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def load_ckpt() -> Dict[str, Dict[str, Any]]:
    done = {}
    if CKPT_PATH.exists():
        for line in CKPT_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    o = json.loads(line)
                    done[o["pair_id"]] = o
                except Exception:
                    pass
    return done


def synth_one_candidate(c: Dict[str, Any]) -> Dict[str, Any]:
    msg = build_synth_prompt(c)
    last_err = ""
    for attempt in range(3):
        extra = f"\n\n[重试提醒：上次未通过质检（{last_err}）。请确保 user_followup 不出现具体插件名，且 target_delta_cot 逐一写出每个被改动单块的精确插件全称与新参数值。]" if attempt > 0 else ""
        res = call_qwen_mt(msg + extra, temperature=0.52 + 0.1 * attempt)
        if not res:
            last_err = "api_none"
            continue
        ok, reason = validate_synth_item(res, c)
        if ok:
            out = {
                "pair_id": c["pair_id"],
                "ok": True,
                "reason": "ok",
                "user_followup": res["user_followup"].strip(),
                "alt_followups": [str(a).strip() for a in (res.get("alt_followups") or []) if str(a).strip()][:3],
                "target_delta_cot": res["target_delta_cot"].strip(),
            }
            append_ckpt(out)
            return out
        last_err = reason
    fail = {"pair_id": c["pair_id"], "ok": False, "reason": last_err}
    append_ckpt(fail)
    return fail


def run_qwen_phase(workers: int = 32):
    with NO_PROXY_OPENER.open("http://127.0.0.1:8008/v1/models", timeout=10) as r:
        models = json.loads(r.read().decode("utf-8"))
    print("Qwen3.8-27B READY:", [m["id"] for m in models.get("data", [])], flush=True)

    done = load_ckpt()
    print(f"Loaded {len(done)} items from synth_mt_qwen_ckpt.jsonl", flush=True)

    all_cands_by_split: Dict[str, List[Dict[str, Any]]] = {}
    todo: List[Dict[str, Any]] = []
    for split in ["train", "val", "test"]:
        cp = CAND_DIR / f"{split}_candidates.jsonl"
        if not cp.exists():
            continue
        lst = [json.loads(l) for l in cp.open(encoding="utf-8") if l.strip()]
        all_cands_by_split[split] = lst
        for c in lst:
            prev = done.get(c["pair_id"])
            if not prev or not prev.get("ok"):
                todo.append(c)

    print(f"Synthesizing {len(todo)} LV2-verified fine-grained & compound edits via Qwen3.8-27B ({workers} workers)...", flush=True)
    t0 = time.time()
    ok_cnt = 0
    if todo:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(synth_one_candidate, c) for c in todo]
            for i, fut in enumerate(futs, 1):
                res = fut.result()
                done[res["pair_id"]] = res
                if res.get("ok"):
                    ok_cnt += 1
                if i % 150 == 0 or i == len(todo):
                    el = time.time() - t0
                    print(f"  [Synth MT] {i}/{len(todo)} | ok={ok_cnt} ({100*ok_cnt/i:.1f}%) | {i/max(el,1):.1f} req/s | {el:.0f}s", flush=True)

    # Export clean synthesized multi-turn JSONLs per split
    summary = {}
    for split, cands in all_cands_by_split.items():
        out_rows = []
        tier_cnt = Counter()
        for c in cands:
            res = done.get(c["pair_id"])
            if not res or not res.get("ok"):
                continue
            cot = res["target_delta_cot"]
            keep_syms: Set[str] = set()
            for pmap in ((c.get("json_diff") or {}).get("param_modified_plugins") or {}).values():
                if isinstance(pmap, dict):
                    keep_syms.update(pmap.keys())
            p_dsl = sp_dsl.board_json_to_sp_dsl(c["prev_pedalboard_json"], omit_defaults=True, keep_symbols=keep_syms, keep_in_text=cot)
            u_dsl = sp_dsl.board_json_to_sp_dsl(c["updated_pedalboard_json"], omit_defaults=True, keep_symbols=keep_syms, keep_in_text=cot)
            p_dag, _ = sp_dsl.parse_sp_dsl(p_dsl)
            u_dag, _ = sp_dsl.parse_sp_dsl(u_dsl)
            rec = {
                "pair_id": c["pair_id"],
                "source_board_id": c["source_board_id"],
                "split": split,
                "edit_tier": c["edit_tier"],
                "style_bucket": c["style_bucket"],
                "instrument_family": c["instrument_family"],
                "generator": "qwen3.8-27b-lv2-synth",
                "prompt_style": c["prompt_style"],
                "ops": c["ops"],
                "lv2_delta": c["lv2_delta"],
                "prev_pedalboard_json": c["prev_pedalboard_json"],
                "user_followup": res["user_followup"],
                "alt_followups": res["alt_followups"],
                "target_delta_cot": cot,
                "updated_pedalboard_json": c["updated_pedalboard_json"],
                "json_diff": c["json_diff"],
                "prev_sp_dsl": p_dsl,
                "prev_sp_tree": p_dag["sp_tree"],
                "updated_sp_dsl": u_dsl,
                "updated_sp_tree": u_dag["sp_tree"],
            }
            out_rows.append(rec)
            tier_cnt[c["edit_tier"]] += 1

        out_p = WORK_DIR / f"{split}_synth_fine_compound_mt.jsonl"
        out_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out_rows) + "\n", encoding="utf-8")
        summary[split] = {"kept": len(out_rows), "total_cands": len(cands), "by_tier": dict(tier_cnt)}

    (WORK_DIR / "synth_mt_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== SYNTH MT DONE ===", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["candidates", "qwen", "both"], default="both")
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    if args.phase in ("candidates", "both"):
        t0 = time.time()
        generate_candidates_for_split("train", {
            "tier1_fine_param": 1000,
            "tier4_compound_2way": 1500,
            "tier4_compound_3way": 450,
            "tier5_compound_struct_param": 450,
        })
        generate_candidates_for_split("val", {
            "tier1_fine_param": 45,
            "tier4_compound_2way": 70,
            "tier4_compound_3way": 25,
            "tier5_compound_struct_param": 25,
        })
        generate_candidates_for_split("test", {
            "tier1_fine_param": 45,
            "tier4_compound_2way": 70,
            "tier4_compound_3way": 25,
            "tier5_compound_struct_param": 25,
        })
        print(f"Phase A (LV2 candidates) finished in {time.time() - t0:.1f}s", flush=True)

    if args.phase in ("qwen", "both"):
        run_qwen_phase(workers=args.workers)


if __name__ == "__main__":
    main()
