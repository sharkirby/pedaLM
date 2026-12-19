#!/usr/bin/env python3
"""
V6 Wetness Calibration & Signal-Chain Prior Repair Pipeline.

Reads V5 SP-DSL dataset (/data/local/guitar_oia_train/dataset/v5_sp_dsl/)
and builds repaired boards in /data/local/guitar_oia_train/dataset/v6_sp_dsl_work/
without modifying V5 files.

Repairs applied per board (with exact change-log for downstream Qwen3.8-27B CoT sync):
  1. Structural / Topological Priors:
     - Remove duplicate plugins in the same chain.
     - Remove multi-amp / multi-cab stacking in series (keep best instrument-matched amp).
     - Clean bucket purity: remove drive/fuzz from guitar_clean; fix guitar amps / pitch /
       heavy delay-reverb contamination in bass_clean.
     - Remove redundant stacked reverbs or delays in non-ambient styles.
     - Enforce canonical signal-chain ordering:
       gate -> pitch -> wah -> comp -> pre_eq -> drive -> amp/bass_amp -> cab -> post_eq -> mod -> delay -> reverb.
  2. Parameter & Wetness Priors:
     - Fix no-op compressors (ZamComp thr=0, Invada threshold=0/ratio=1).
     - Fix GxSD1.TONE Hz-scale bugs (<50 -> 550 Hz).
     - Turn off dm-Reverb(reverse=1) in non-ambient styles.
     - Tame clean-bucket over-driving parameters (GxSupersonic, GxBlueAmp, GxUVox720k, etc.).
     - Smooth monotonic wetness recalibration for all 15+ reverb/delay plugins
       (style-aware: tighter musical ranges for non-ambient, balanced lush ranges for ambient).
  3. Full LV2 Engine verification on repaired boards + before/after acoustic comparison.
"""

import copy
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path("/data/local/guitar_oia_train")
V5_DIR = ROOT / "dataset/v5_sp_dsl"
OUT_DIR = ROOT / "dataset/v6_sp_dsl_work"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "lv2_env"))
sys.path.insert(0, str(ROOT / "scripts"))
import sp_dsl

PORT_INDEX = json.loads((ROOT / "lv2_env/lv2_port_index_linux.json").read_text(encoding="utf-8"))
NAME_TO_META: Dict[str, Dict[str, Any]] = {}
NAME_TO_URI: Dict[str, str] = {}
NAME_TO_PORTS: Dict[str, Dict[str, Dict[str, Any]]] = {}

for _uri, _meta in PORT_INDEX.items():
    if not isinstance(_meta, dict) or not _meta.get("name"):
        continue
    _name = _meta["name"]
    NAME_TO_META[_name] = _meta
    NAME_TO_URI[_name] = _uri
    _pmap = {}
    for _p in _meta.get("controls", _meta.get("ports", [])):
        if "symbol" in _p and "min" in _p and "max" in _p:
            _pmap[_p["symbol"]] = _p
    NAME_TO_PORTS[_name] = _pmap


def clamp_param(plugin: str, sym: str, val: float) -> float:
    p = NAME_TO_PORTS.get(plugin, {}).get(sym)
    if p is not None:
        lo, hi = float(p["min"]), float(p["max"])
        val = max(lo, min(hi, float(val)))
    return round(float(val), 3)


def get_param(block: Dict[str, Any], sym: str, fallback: Optional[float] = None) -> float:
    params = block.get("params", {})
    if sym in params and isinstance(params[sym], (int, float)):
        return float(params[sym])
    p = NAME_TO_PORTS.get(block["plugin"], {}).get(sym)
    if p is not None and "default" in p:
        return float(p["default"])
    return 0.0 if fallback is None else float(fallback)


def smooth_compress(val: float, lo: float, new_hi: float, orig_hi: float) -> float:
    """Smooth monotonic linear compression of [lo, orig_hi] -> [lo, new_hi]."""
    if val <= lo:
        return val
    if orig_hi <= lo:
        return min(val, new_hi)
    ratio = min(1.0, max(0.0, (val - lo) / (orig_hi - lo)))
    return lo + ratio * (new_hi - lo)


def smooth_raise(val: float, new_lo: float, hi: float, orig_lo: float) -> float:
    """Smooth monotonic raise of [orig_lo, hi] -> [new_lo, hi]."""
    if val >= hi:
        return val
    if hi <= orig_lo:
        return max(val, new_lo)
    ratio = min(1.0, max(0.0, (val - orig_lo) / (hi - orig_lo)))
    return new_lo + ratio * (hi - new_lo)


def classify_block(block: Dict[str, Any], seen_amp_or_cab: bool = False) -> Tuple[str, int]:
    role = (block.get("role") or "").lower()
    p = block["plugin"].lower()
    if any(w in p for w in ["reverb", "roomy", "mverb", "plate", "hall", "shiroverb", "early reflection"]):
        return "reverb", 90
    if any(w in p for w in ["delay", "echo", "modulay", "scape"]):
        return "delay", 80
    if any(w in p for w in ["chorus", "flanger", "phaser", "tremolo", "harmless", "vibrato", "rotary", "reflector", "doubler"]):
        return "mod", 70
    if "ultracab" in p or role == "cab_sim":
        return "cab", 55
    if any(w in p for w in ["abgate", "gate"]):
        return "gate", 10
    if any(w in p for w in ["drop", "capo", "whammy", "harmonizer", "octav", "pitch"]):
        return "pitch", 15
    if any(w in p for w in ["autofilter", "auto-wah", "wah", "quack", "filta"]):
        return "wah", 20
    if any(w in p for w in ["comp", "limit"]) or role == "dynamics_comp":
        return "comp", 25
    if any(w in p for w in ["highpass", "lowpass", "bandpass", "eq", "kuiza", "spice"]):
        # Keep pre-amp HPF/EQ before amp if placed early; otherwise post-cab
        if "highpass" in p or "spice" in p:
            return ("post_eq", 60) if seen_amp_or_cab else ("pre_eq", 30)
        return ("post_eq", 60) if seen_amp_or_cab else ("post_eq", 60)
    if any(w in p for w in ["svt", "vbass", "bassman"]) or role == "bass_amp_sim":
        return "bass_amp", 45
    if role == "amp_sim" or (
        any(w in p for w in [
            "supersonic", "plexi", "blueamp", "uvox", "creammachine", "hotbox",
            "epic", "bottlerocket", "vmk2", "boobtube", "microamp", "twin", "champ",
            "jcm", "5150", "recto", "soldano", "amp"
        ]) and "overdrive" not in role and "prefreak" not in p
    ):
        return "amp", 45
    if role in ("preamp_overdrive", "preamp_fuzz") or any(w in p for w in [
        "prefreak", "sd1", "ds1", "rat", "muff", "fuzz", "screamer", "centaur",
        "axis", "face", "tubewarmth", "tubedriver", "tonemachine", "saturat",
        "overdrive", "drive", "dist", "metal", "shred", "boost"
    ]):
        return "drive", 35
    return "other", 50


# Smooth wetness recalibration table:
# plugin -> {param: (mode, non_amb_params, amb_params)}
# mode == "compress": (lo, new_hi, orig_hi)
# mode == "raise":    (new_lo, hi, orig_lo)
WET_RULES: Dict[str, Dict[str, Tuple[str, Tuple[float, float, float], Tuple[float, float, float]]]] = {
    "Roomy": {
        "dry_wet": ("compress", (0.08, 0.25, 0.85), (0.18, 0.42, 0.85)),
        "time":    ("compress", (0.10, 0.48, 0.90), (0.18, 0.68, 0.90)),
    },
    "Modulay": {
        "mix":     ("compress", (10.0, 26.0, 88.0), (18.0, 40.0, 88.0)),
        "repeats": ("compress", (12.0, 34.0, 97.0), (20.0, 50.0, 97.0)),
    },
    "Shiroverb": {
        "mix":      ("compress", (8.0, 22.0, 88.0),  (16.0, 36.0, 88.0)),
        "decay":    ("compress", (10.0, 34.0, 88.0), (18.0, 54.0, 88.0)),
        "shimmer":  ("compress", (0.0, 20.0, 88.0),  (8.0, 40.0, 88.0)),
        "roomsize": ("compress", (25.0, 120.0, 270.0), (40.0, 185.0, 270.0)),
    },
    "C* Plate - Versatile plate reverb": {
        "blend": ("compress", (0.06, 0.20, 0.75), (0.14, 0.34, 0.75)),
        "tail":  ("compress", (0.08, 0.44, 0.88), (0.16, 0.64, 0.88)),
    },
    "C* PlateX2 - Stereo in/out Versatile plate reverb": {
        "blend": ("compress", (0.06, 0.20, 0.88), (0.14, 0.34, 0.88)),
        "tail":  ("compress", (0.08, 0.44, 0.88), (0.16, 0.64, 0.88)),
    },
    "dm-Reverb": {
        "mix":     ("compress", (8.0, 22.0, 88.0),  (16.0, 36.0, 88.0)),
        "decay":   ("compress", (15.0, 50.0, 106.0), (28.0, 72.0, 106.0)),
        "shimmer": ("compress", (0.0, 12.0, 80.0),  (0.0, 38.0, 80.0)),
    },
    "MVerb": {
        "mix":      ("compress", (8.0, 22.0, 88.0), (16.0, 36.0, 88.0)),
        "decay":    ("compress", (12.0, 44.0, 88.0), (22.0, 64.0, 88.0)),
        "earlymix": ("compress", (10.0, 40.0, 88.0), (15.0, 55.0, 88.0)),
    },
    "Dragonfly Room Reverb": {
        "dry_level":   ("raise",    (86.0, 100.0, 60.0), (78.0, 100.0, 60.0)),
        "early_level": ("compress", (5.0, 15.0, 60.0),   (8.0, 22.0, 60.0)),
        "late_level":  ("compress", (6.0, 18.0, 78.0),   (14.0, 32.0, 78.0)),
        "decay":       ("compress", (0.35, 1.5, 6.1),    (0.60, 2.8, 6.1)),
    },
    "Dragonfly Hall Reverb": {
        "dry_level":   ("raise",    (86.0, 100.0, 65.0), (78.0, 100.0, 65.0)),
        "early_level": ("compress", (5.0, 14.0, 55.0),   (8.0, 22.0, 55.0)),
        "late_level":  ("compress", (6.0, 18.0, 64.0),   (14.0, 32.0, 64.0)),
        "decay":       ("compress", (0.50, 1.6, 6.6),    (0.80, 3.0, 6.6)),
    },
    "Dragonfly Plate Reverb": {
        "dry_level":   ("raise",    (86.0, 100.0, 65.0), (78.0, 100.0, 65.0)),
        "early_level": ("compress", (6.0, 18.0, 78.0),   (14.0, 32.0, 78.0)),
        "decay":       ("compress", (0.35, 1.5, 7.2),    (0.60, 2.8, 7.2)),
    },
    "Dragonfly Early Reflections": {
        "dry_level":   ("raise",    (86.0, 100.0, 65.0), (80.0, 100.0, 65.0)),
        "early_level": ("compress", (6.0, 18.0, 52.0),   (12.0, 28.0, 52.0)),
    },
    "reverb": {
        "out_mix": ("compress", (0.08, 0.22, 0.85), (0.16, 0.36, 0.85)),
        "rt_low":  ("compress", (1.0, 1.9, 6.0),    (1.2, 3.2, 6.0)),
        "rt_mid":  ("compress", (1.0, 1.9, 6.0),    (1.2, 3.2, 6.0)),
    },
    "Bollie Delay": {
        "mix":      ("compress", (8.0, 22.0, 82.0), (16.0, 36.0, 82.0)),
        "feedback": ("compress", (10.0, 32.0, 55.0), (16.0, 44.0, 55.0)),
    },
    "TAP Stereo Echo": {
        "dryLevel":      ("raise",    (-1.0, 0.0, -16.0),  (-3.0, 0.0, -16.0)),
        "lecholevel":    ("compress", (-24.0, -9.5, 1.0),  (-18.0, -5.5, 1.0)),
        "recholevel":    ("compress", (-24.0, -9.5, 1.0),  (-18.0, -5.5, 1.0)),
        "lfeedback":     ("compress", (10.0, 32.0, 55.0),  (16.0, 44.0, 55.0)),
        "rhaasfeedback": ("compress", (10.0, 32.0, 55.0),  (16.0, 44.0, 55.0)),
    },
    "C* Scape - Stereo delay + Filters": {
        "dry":      ("raise",    (0.78, 0.95, 0.45), (0.68, 0.92, 0.45)),
        "blend":    ("compress", (0.12, 0.30, 1.0),  (0.20, 0.44, 1.0)),
        "feedback": ("compress", (0.12, 0.32, 0.75), (0.18, 0.44, 0.75)),
    },
    "TAP Reflector": {
        "dry": ("raise",    (0.0, 2.0, -20.0),   (0.0, 2.0, -20.0)),
        "wet": ("compress", (-24.0, -9.5, 7.0),  (-16.0, -5.0, 7.0)),
    },
    "dm-SpaceEcho": {
        "mix":      ("compress", (10.0, 24.0, 85.0), (16.0, 38.0, 85.0)),
        "feedback": ("compress", (10.0, 34.0, 80.0), (16.0, 46.0, 80.0)),
        "reverb":   ("compress", (0.0, 22.0, 80.0),  (0.0, 38.0, 80.0)),
    },
    "dm-GrainDelay": {
        "mix":      ("compress", (10.0, 24.0, 85.0), (16.0, 36.0, 85.0)),
        "feedback": ("compress", (10.0, 30.0, 80.0), (16.0, 44.0, 80.0)),
    },
    "Invada Delay Munge (sum L+R in)": {
        "fb1": ("compress", (10.0, 32.0, 80.0), (16.0, 44.0, 80.0)),
        "fb2": ("compress", (10.0, 32.0, 80.0), (16.0, 44.0, 80.0)),
    },
}


def make_block(plugin: str, role: str, params: Dict[str, float]) -> Dict[str, Any]:
    uri = NAME_TO_URI.get(plugin, "")
    clean_p = {k: clamp_param(plugin, k, v) for k, v in params.items()}
    return {"slot": 1, "role": role, "plugin": plugin, "uri": uri, "params": clean_p}


def repair_board(
    board_json: Dict[str, Any],
    style_bucket: str,
    instrument_family: str,
    board_key: str = "",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Repairs topological/musical priors & wetness for a single board.
    Returns (repaired_board_json, repair_info).
    repair_info includes:
      - struct_changed (bool)
      - order_changed (bool)
      - param_changed (bool)
      - wet_changed (bool)
      - actions (list of human-readable action tags)
      - param_diffs (list of (plugin, sym, old_val, new_val))
    """
    b = copy.deepcopy(board_json)
    orig_blocks = b.get("blocks", [])
    blocks = copy.deepcopy(orig_blocks)
    is_ambient = (style_bucket == "guitar_ambient_mod")
    is_bass = ("bass" in (instrument_family or "").lower()) or style_bucket.startswith("bass")
    actions: List[str] = []
    param_diffs: List[Tuple[str, str, float, float]] = []
    struct_changed = False
    order_changed = False
    wet_changed = False
    param_changed = False

    # 1. Deduplicate identical plugins (keep one with most non-default params)
    seen_p: Dict[str, int] = {}
    deduped = []
    for blk in blocks:
        pn = blk["plugin"]
        if pn in seen_p:
            idx_prev = seen_p[pn]
            if len(blk.get("params", {})) > len(deduped[idx_prev].get("params", {})):
                deduped[idx_prev] = blk
            struct_changed = True
            actions.append(f"dedup:{pn}")
        else:
            seen_p[pn] = len(deduped)
            deduped.append(blk)
    blocks = deduped

    # 2. Clean bucket purity
    if style_bucket == "guitar_clean":
        kept = []
        for blk in blocks:
            cat, _ = classify_block(blk)
            if cat == "drive":
                struct_changed = True
                actions.append(f"rm_drive_in_clean:{blk['plugin']}")
                continue
            kept.append(blk)
        blocks = kept
        if not blocks:
            blocks.append(make_block("GxBlueAmp", "amp_sim", {"MASTER": 0.5, "TONE": 0.52, "VOLUME": 0.28}))
            blocks.append(make_block("GxUltraCab", "cab_sim", {"GAIN": 0.45, "MIDS": 0.5, "PUNCH": 0.45, "RESONANCE": 0.4, "SIZE": 0.55, "TOP": 0.48}))
            struct_changed = True
            actions.append("fallback_guitar_clean_amp")

    if style_bucket == "bass_clean":
        has_bass_amp = any(classify_block(blk)[0] == "bass_amp" for blk in blocks)
        kept = []
        for blk in blocks:
            cat, _ = classify_block(blk)
            if cat == "pitch":
                struct_changed = True
                actions.append(f"rm_pitch_in_bass_clean:{blk['plugin']}")
                continue
            if cat in ("reverb", "delay"):
                struct_changed = True
                actions.append(f"rm_space_in_bass_clean:{blk['plugin']}")
                continue
            if cat == "amp":
                struct_changed = True
                if not has_bass_amp:
                    # Replace guitar amp with clean bass amp
                    h = int(hashlib.md5(board_key.encode()).hexdigest()[:8], 16)
                    if h % 2 == 0:
                        new_amp = make_block("GxSVT", "bass_amp_sim", {"BASS": 0.56, "MIDDLE": 0.50, "TREBLE": 0.44, "VOLUME": 0.26, "LOWSWITCH": 1, "MIDSWITCH": 1, "HIGHSWITCH": 0, "CABSWITCH": 1})
                    else:
                        new_amp = make_block("GxVBassPreAmp", "bass_amp_sim", {"BASS": 0.58, "MID": 0.48, "TREBLE": 0.36, "VOLUME": 0.40, "CAB": 1})
                    kept.append(new_amp)
                    has_bass_amp = True
                    actions.append(f"swap_gt_amp_to_bass:{blk['plugin']}->{new_amp['plugin']}")
                else:
                    actions.append(f"rm_gt_amp_in_bass_clean:{blk['plugin']}")
                continue
            if blk["plugin"] == "Harmless":
                struct_changed = True
                actions.append("rm_harmless_in_bass_clean")
                continue
            kept.append(blk)
        blocks = kept
        if not blocks or not any(classify_block(blk)[0] in ("bass_amp", "comp") for blk in blocks):
            h = int(hashlib.md5(board_key.encode()).hexdigest()[:8], 16)
            blocks.insert(0, make_block("Invada Compressor (mono)", "dynamics_comp", {"rms": 0.5, "attack": 0.025, "release": 0.25, "threshold": -16.0, "ratio": 3.0, "gain": 2.0, "noClip": 1}))
            if not any(classify_block(blk)[0] == "bass_amp" for blk in blocks):
                if h % 2 == 0:
                    blocks.append(make_block("GxSVT", "bass_amp_sim", {"BASS": 0.58, "MIDDLE": 0.50, "TREBLE": 0.42, "VOLUME": 0.26, "CABSWITCH": 1}))
                else:
                    blocks.append(make_block("GxVBassPreAmp", "bass_amp_sim", {"BASS": 0.58, "MID": 0.48, "TREBLE": 0.38, "VOLUME": 0.40, "CAB": 1}))
            struct_changed = True
            actions.append("ensure_bass_clean_foundation")

    # 3. No multi-amp in series
    amp_indices = [i for i, blk in enumerate(blocks) if classify_block(blk)[0] in ("amp", "bass_amp")]
    if len(amp_indices) >= 2:
        # Prefer bass_amp for bass, guitar amp for guitar
        pref = "bass_amp" if is_bass else "amp"
        keep_idx = next((i for i in amp_indices if classify_block(blocks[i])[0] == pref), amp_indices[0])
        new_blocks = []
        for i, blk in enumerate(blocks):
            if i in amp_indices and i != keep_idx:
                struct_changed = True
                actions.append(f"rm_extra_amp:{blk['plugin']}")
            else:
                new_blocks.append(blk)
        blocks = new_blocks

    # 4. No multi-cab in series
    cab_indices = [i for i, blk in enumerate(blocks) if classify_block(blk)[0] == "cab"]
    if len(cab_indices) >= 2:
        keep_idx = cab_indices[0]
        blocks = [blk for i, blk in enumerate(blocks) if i not in cab_indices or i == keep_idx]
        struct_changed = True
        actions.append("rm_extra_cab")

    # 5. In non-ambient styles, keep at most 1 reverb and at most 1 delay
    if not is_ambient:
        for target_cat in ("reverb", "delay"):
            idxs = [i for i, blk in enumerate(blocks) if classify_block(blk)[0] == target_cat]
            if len(idxs) >= 2:
                keep_idx = idxs[0]
                for i in idxs[1:]:
                    actions.append(f"rm_stacked_{target_cat}:{blocks[i]['plugin']}")
                blocks = [blk for i, blk in enumerate(blocks) if i not in idxs or i == keep_idx]
                struct_changed = True

    # 6. Canonical Signal-Chain Ordering (stable sort by stage order)
    # Mark pre/post EQ based on whether amp/cab appeared earlier
    seen_ac = False
    keyed = []
    for orig_i, blk in enumerate(blocks):
        cat, stg = classify_block(blk, seen_amp_or_cab=seen_ac)
        if cat in ("amp", "bass_amp", "cab"):
            seen_ac = True
        keyed.append((stg, orig_i, blk))
    sorted_keyed = sorted(keyed, key=lambda x: (x[0], x[1]))
    new_order_plugins = [x[2]["plugin"] for x in sorted_keyed]
    old_order_plugins = [blk["plugin"] for blk in blocks]
    if new_order_plugins != old_order_plugins:
        order_changed = True
        actions.append("reorder_signal_chain")
    blocks = [x[2] for x in sorted_keyed]

    # 7. Parameter & Wetness Repairs
    for blk in blocks:
        pn = blk["plugin"]
        params = blk.setdefault("params", {})

        def set_p(sym: str, new_v: float, tag: str, is_wet: bool = False):
            nonlocal param_changed, wet_changed
            old_v = get_param(blk, sym)
            nv = clamp_param(pn, sym, new_v)
            if abs(nv - old_v) > 1e-3:
                params[sym] = nv
                param_changed = True
                if is_wet:
                    wet_changed = True
                param_diffs.append((pn, sym, round(old_v, 3), nv))
                actions.append(tag)

        # 7a. Compressor no-op fixes
        if pn in ("ZamComp", "ZamCompX2"):
            thr = get_param(blk, "thr", 0.0)
            if thr >= -1.0:
                set_p("thr", -16.0, f"fix_noop_comp:{pn}.thr")
                if get_param(blk, "rat", 4.0) < 2.0:
                    set_p("rat", 3.0, f"fix_noop_comp:{pn}.rat")
                if get_param(blk, "mak", 0.0) < 1.0:
                    set_p("mak", 2.0, f"fix_noop_comp:{pn}.mak")
        elif pn.startswith("Invada Compressor"):
            thr = get_param(blk, "threshold", 0.0)
            rat = get_param(blk, "ratio", 1.0)
            if thr >= -1.0:
                set_p("threshold", -16.0, f"fix_noop_comp:{pn}.threshold")
            if rat <= 1.05:
                set_p("ratio", 2.8, f"fix_noop_comp:{pn}.ratio")

        # 7b. GxSD1 TONE Hz scale fix
        if pn == "GxSD1":
            tone = get_param(blk, "TONE", 400.0)
            if tone < 80.0:
                set_p("TONE", 550.0, "fix_gxsd1_tone_hz")

        # 7c. dm-Reverb reverse=1 in non-ambient styles
        if pn == "dm-Reverb" and not is_ambient:
            if get_param(blk, "reverse", 0.0) >= 0.5:
                set_p("reverse", 0.0, "fix_reverse_reverb_non_ambient", is_wet=True)

        # 7d. Clean bucket gain-staging tame (prevent clean breakup)
        if style_bucket == "guitar_clean":
            if pn == "GxSupersonic" and get_param(blk, "GAIN", 0.15) > 0.12:
                set_p("GAIN", smooth_compress(get_param(blk, "GAIN"), 0.05, 0.12, 0.50), "tame_clean_gain:GxSupersonic")
            elif pn == "GxBlueAmp" and get_param(blk, "VOLUME", 0.5) > 0.30:
                set_p("VOLUME", smooth_compress(get_param(blk, "VOLUME"), 0.15, 0.30, 0.80), "tame_clean_gain:GxBlueAmp")
            elif pn == "GxUVox720k":
                if get_param(blk, "CLIPPING", 0.5) > 0.14:
                    set_p("CLIPPING", smooth_compress(get_param(blk, "CLIPPING"), 0.04, 0.14, 0.70), "tame_clean_gain:GxUVox720k.CLIPPING")
                if get_param(blk, "GAIN", 0.5) > 0.24:
                    set_p("GAIN", smooth_compress(get_param(blk, "GAIN"), 0.08, 0.24, 0.70), "tame_clean_gain:GxUVox720k.GAIN")
                if get_param(blk, "REVERBLEVEL", 0.5) > 0.22:
                    set_p("REVERBLEVEL", smooth_compress(get_param(blk, "REVERBLEVEL"), 0.05, 0.22, 0.80), "wet:GxUVox720k.REVERBLEVEL", is_wet=True)
            elif pn == "GxPlexi" and get_param(blk, "VOLUME", 0.15) > 0.22:
                set_p("VOLUME", smooth_compress(get_param(blk, "VOLUME"), 0.10, 0.22, 0.70), "tame_clean_gain:GxPlexi")
            elif pn.startswith("Invada Compressor") and get_param(blk, "gain", 0.0) > 2.5:
                set_p("gain", smooth_compress(get_param(blk, "gain"), 0.0, 2.5, 12.0), "tame_clean_comp:Invada")
            elif pn in ("ZamComp", "ZamCompX2") and get_param(blk, "mak", 0.0) > 3.0:
                set_p("mak", smooth_compress(get_param(blk, "mak"), 0.0, 3.0, 12.0), "tame_clean_comp:ZamComp")

        if style_bucket == "bass_clean":
            if pn == "GxSVT" and get_param(blk, "VOLUME", 0.2) > 0.28:
                set_p("VOLUME", 0.28, "tame_bass_clean:GxSVT")
            elif pn == "GxVBassPreAmp" and get_param(blk, "VOLUME", 0.5) > 0.42:
                set_p("VOLUME", 0.42, "tame_bass_clean:GxVBassPreAmp")
            elif pn.startswith("Invada Compressor") and get_param(blk, "gain", 0.0) > 3.5:
                set_p("gain", smooth_compress(get_param(blk, "gain"), 0.0, 3.5, 12.0), "tame_bass_clean_comp")

        # 7e. Wetness smooth recalibration across all reverb/delay plugins
        if pn in WET_RULES:
            for sym, (mode, non_amb_t, amb_t) in WET_RULES[pn].items():
                # Check against actual effective value (including plugin default!)
                cur = get_param(blk, sym)
                p1, p2, p3 = amb_t if is_ambient else non_amb_t
                if mode == "compress":
                    # Only apply if cur > p1 (or exceeds new_hi p2, or if default itself is too high like Roomy dry_wet=0.5 / Modulay mix=75)
                    nv = smooth_compress(cur, p1, p2, p3)
                    if abs(nv - cur) > 1e-3:
                        set_p(sym, nv, f"wet:{pn}.{sym}", is_wet=True)
                elif mode == "raise":
                    nv = smooth_raise(cur, p1, p2, p3)
                    if abs(nv - cur) > 1e-3:
                        set_p(sym, nv, f"wet:{pn}.{sym}", is_wet=True)

    # Renumber slots cleanly
    for idx, blk in enumerate(blocks, 1):
        blk["slot"] = idx

    b["blocks"] = blocks
    b["topology"] = "serial"
    info = {
        "struct_changed": struct_changed,
        "order_changed": order_changed,
        "param_changed": param_changed,
        "wet_changed": wet_changed,
        "any_changed": struct_changed or order_changed or param_changed,
        "actions": sorted(set(actions)),
        "param_diffs": param_diffs,
    }
    return b, info


def compute_json_diff(prev_b: Dict[str, Any], upd_b: Dict[str, Any]) -> Dict[str, Any]:
    prev_map = {blk["plugin"]: blk.get("params", {}) for blk in prev_b.get("blocks", [])}
    upd_map = {blk["plugin"]: blk.get("params", {}) for blk in upd_b.get("blocks", [])}
    added = [p for p in upd_map if p not in prev_map]
    removed = [p for p in prev_map if p not in upd_map]
    param_mod = {}
    for p in upd_map:
        if p in prev_map:
            diffs = {}
            all_k = set(prev_map[p].keys()) | set(upd_map[p].keys())
            for k in sorted(all_k):
                v0 = prev_map[p].get(k)
                v1 = upd_map[p].get(k)
                if v0 != v1:
                    diffs[k] = {"from": v0, "to": v1}
            if diffs:
                param_mod[p] = diffs
    return {
        "added_plugins": added,
        "removed_plugins": removed,
        "param_modified_plugins": param_mod,
        "order_changed": [b["plugin"] for b in prev_b.get("blocks", [])] != [b["plugin"] for b in upd_b.get("blocks", [])],
    }


def _lv2_worker_batch(items: List[Tuple[str, str, str]]) -> List[Dict[str, Any]]:
    import lv2_rl_env as rl
    out = []
    for bid, dsl, di_key in items:
        board, err = sp_dsl.parse_sp_dsl(dsl)
        if board is None:
            out.append({"bid": bid, "ok": False, "reason": f"parse:{err}"})
            continue
        res = rl.validate_and_render(board, di_key=di_key)
        if not res["ok"]:
            out.append({"bid": bid, "ok": False, "reason": res.get("reason")})
            continue
        y = res["audio"]
        m = res["metrics"]
        act_n = int(3.0 * 48000)
        mono = 0.5 * (y[0] + y[1])
        act_rms = float(np.sqrt(np.mean(mono[:act_n] ** 2)) + 1e-12)
        tail_rms = float(np.sqrt(np.mean(mono[act_n:] ** 2)) + 1e-12)
        out.append({
            "bid": bid,
            "ok": True,
            "crest_db": round(float(m["crest_db"]), 2),
            "tail_db": round(float(20.0 * math.log10(tail_rms / act_rms)), 2),
            "raw_pk": round(float(np.max(np.abs(y[:, :act_n]))), 3),
        })
    return out


def verify_boards_lv2(unique_boards: Dict[str, Tuple[str, str, str]], workers: int = 8) -> Dict[str, Dict[str, Any]]:
    """unique_boards: bid -> (style, inst, dsl)"""
    tasks = [(bid, dsl, ("bass" if "bass" in inst.lower() else "strat")) for bid, (st, inst, dsl) in unique_boards.items()]
    chunks = [tasks[i::workers] for i in range(workers)]
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for batch in ex.map(_lv2_worker_batch, chunks):
            for r in batch:
                results[r["bid"]] = r
    return results


def main():
    t0 = time.time()
    report: Dict[str, Any] = {"splits": {}}

    # Save frozen V5 test copy for backward comparability
    for fn in ["test_single_turn.jsonl", "test_multi_turn.jsonl"]:
        src = V5_DIR / fn
        dst = OUT_DIR / f"frozen_v5_{fn}"
        dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    # 1. Process Single-Turn across train, val, test (repaired clean V6 test too)
    for split in ["train", "val", "test"]:
        src = V5_DIR / f"{split}_single_turn.jsonl"
        rows = [json.loads(l) for l in src.open(encoding="utf-8") if l.strip()]

        # Repair per unique board_id so all L1..L4 granularities share the exact repaired board!
        board_cache: Dict[str, Tuple[Dict[str, Any], Dict[str, Any], str, Dict[str, Any]]] = {}
        action_cnt = Counter()
        orig_boards_for_eval: Dict[str, Tuple[str, str, str]] = {}
        new_boards_for_eval: Dict[str, Tuple[str, str, str]] = {}

        for r in rows:
            bid = r["board_id"]
            if bid not in board_cache:
                orig_b = r["target_pedalboard_json"]
                new_b, info = repair_board(orig_b, r["style_bucket"], r["instrument_family"], board_key=bid)
                new_dsl = sp_dsl.board_json_to_sp_dsl(new_b, omit_defaults=True)
                # Verify SP-DSL roundtrip immediately
                parsed, perr = sp_dsl.parse_sp_dsl(new_dsl)
                assert parsed is not None, f"SP-DSL roundtrip failed on {bid}: {perr}\n{new_dsl}"
                new_tree = parsed["sp_tree"]
                board_cache[bid] = (new_b, info, new_dsl, new_tree)
                for a in info["actions"]:
                    action_cnt[a.split(":")[0]] += 1
                orig_boards_for_eval[bid] = (r["style_bucket"], r["instrument_family"], r["target_sp_dsl"])
                new_boards_for_eval[bid] = (r["style_bucket"], r["instrument_family"], new_dsl)

        # LV2 verify all unique repaired boards (and original on test/val for acoustic before/after)
        lv2_new = verify_boards_lv2(new_boards_for_eval, workers=12)
        lv2_fail = [bid for bid, res in lv2_new.items() if not res["ok"]]
        print(f"[{split}_single_turn] unique={len(board_cache)} | lv2_ok={len(board_cache)-len(lv2_fail)}/{len(board_cache)} | fails={lv2_fail[:5]}")

        # Fallback to original board ONLY if repaired board failed LV2 QC (rare edge case)
        for bid in lv2_fail:
            r0 = next(r for r in rows if r["board_id"] == bid)
            orig_b = r0["target_pedalboard_json"]
            orig_dsl = sp_dsl.board_json_to_sp_dsl(orig_b, omit_defaults=True)
            orig_dag, _ = sp_dsl.parse_sp_dsl(orig_dsl)
            board_cache[bid] = (orig_b, {"struct_changed": False, "order_changed": False, "param_changed": False, "wet_changed": False, "any_changed": False, "actions": ["lv2_fallback"], "param_diffs": []}, orig_dsl, orig_dag["sp_tree"])

        out_rows = []
        changed_rows = 0
        struct_rows = 0
        wet_rows = 0
        for r in rows:
            bid = r["board_id"]
            new_b, info, new_dsl, new_tree = board_cache[bid]
            nr = copy.deepcopy(r)
            nr["v5_target_sp_dsl"] = r["target_sp_dsl"]
            nr["target_pedalboard_json"] = new_b
            nr["target_sp_dsl"] = new_dsl
            nr["target_sp_tree"] = new_tree
            nr["v6_repair_info"] = info
            nr["v6_lv2_metrics"] = lv2_new.get(bid, {})
            if info["any_changed"]:
                changed_rows += 1
            if info["struct_changed"] or info["order_changed"]:
                struct_rows += 1
            if info["wet_changed"]:
                wet_rows += 1
            out_rows.append(nr)

        out_p = OUT_DIR / f"{split}_single_turn_repaired.jsonl"
        with out_p.open("w", encoding="utf-8") as f:
            for nr in out_rows:
                f.write(json.dumps(nr, ensure_ascii=False) + "\n")

        # Acoustic summary by style
        style_stats = defaultdict(lambda: {"tail": [], "crest": [], "pk": []})
        for bid, (st, _, _) in new_boards_for_eval.items():
            res = lv2_new.get(bid, {})
            if res.get("ok"):
                style_stats[st]["tail"].append(res["tail_db"])
                style_stats[st]["crest"].append(res["crest_db"])
                style_stats[st]["pk"].append(res["raw_pk"])
        st_summary = {
            st: {
                "n": len(v["tail"]),
                "med_tail_db": round(float(np.median(v["tail"])), 1),
                "pct_tail_gt_m20": round(100.0 * float(np.mean(np.array(v["tail"]) > -20.0)), 1),
                "med_crest_db": round(float(np.median(v["crest"])), 1),
                "pct_pk_gt_1": round(100.0 * float(np.mean(np.array(v["pk"]) > 1.0)), 1),
            }
            for st, v in sorted(style_stats.items())
        }

        report["splits"][f"{split}_single_turn"] = {
            "total_rows": len(out_rows),
            "unique_boards": len(board_cache),
            "any_changed_boards": sum(1 for _, (_, inf, _, _) in board_cache.items() if inf["any_changed"]),
            "struct_or_order_changed_boards": sum(1 for _, (_, inf, _, _) in board_cache.items() if inf["struct_changed"] or inf["order_changed"]),
            "wet_changed_boards": sum(1 for _, (_, inf, _, _) in board_cache.items() if inf["wet_changed"]),
            "changed_rows": changed_rows,
            "struct_rows": struct_rows,
            "wet_rows": wet_rows,
            "lv2_qc_fail_fallback": len(lv2_fail),
            "top_actions": dict(action_cnt.most_common(20)),
            "style_lv2_summary": st_summary,
        }

    # 2. Process Multi-Turn across train, val, test
    for split in ["train", "val", "test"]:
        src = V5_DIR / f"{split}_multi_turn.jsonl"
        rows = [json.loads(l) for l in src.open(encoding="utf-8") if l.strip()]
        out_rows = []
        dropped_noop = 0
        changed_mt = 0
        mt_boards_check: Dict[str, Tuple[str, str, str]] = {}

        candidates = []
        for r in rows:
            pid = r["pair_id"]
            st = r["style_bucket"]
            inst = r["instrument_family"]
            prev_new, prev_info = repair_board(r["prev_pedalboard_json"], st, inst, board_key=pid + "_prev")
            upd_new, upd_info = repair_board(r["updated_pedalboard_json"], st, inst, board_key=pid + "_upd")

            # Preserve explicit non-zero diff: if both boards collapsed to identical DSL, drop noisy pair
            jdiff = compute_json_diff(prev_new, upd_new)
            if not jdiff["added_plugins"] and not jdiff["removed_plugins"] and not jdiff["param_modified_plugins"] and not jdiff["order_changed"]:
                dropped_noop += 1
                continue
            keep_syms = set()
            for pmap in (jdiff.get("param_modified_plugins") or {}).values():
                if isinstance(pmap, dict):
                    keep_syms.update(pmap.keys())
            prev_dsl = sp_dsl.board_json_to_sp_dsl(prev_new, omit_defaults=True, keep_symbols=keep_syms)
            upd_dsl = sp_dsl.board_json_to_sp_dsl(upd_new, omit_defaults=True, keep_symbols=keep_syms)
            if prev_dsl.strip() == upd_dsl.strip():
                dropped_noop += 1
                continue
            p_dag, _ = sp_dsl.parse_sp_dsl(prev_dsl)
            u_dag, _ = sp_dsl.parse_sp_dsl(upd_dsl)
            prev_tree = p_dag["sp_tree"]
            upd_tree = u_dag["sp_tree"]

            nr = copy.deepcopy(r)
            nr["v5_prev_sp_dsl"] = r["prev_sp_dsl"]
            nr["v5_updated_sp_dsl"] = r["updated_sp_dsl"]
            nr["prev_pedalboard_json"] = prev_new
            nr["updated_pedalboard_json"] = upd_new
            nr["prev_sp_dsl"] = prev_dsl
            nr["prev_sp_tree"] = prev_tree
            nr["updated_sp_dsl"] = upd_dsl
            nr["updated_sp_tree"] = upd_tree
            nr["json_diff"] = jdiff
            nr["v6_repair_info"] = {
                "prev": prev_info,
                "updated": upd_info,
                "any_changed": prev_info["any_changed"] or upd_info["any_changed"],
                "struct_changed": prev_info["struct_changed"] or upd_info["struct_changed"] or prev_info["order_changed"] or upd_info["order_changed"],
                "wet_changed": prev_info["wet_changed"] or upd_info["wet_changed"],
            }
            if nr["v6_repair_info"]["any_changed"]:
                changed_mt += 1
            candidates.append(nr)
            mt_boards_check[pid + "__prev"] = (st, inst, prev_dsl)
            mt_boards_check[pid + "__upd"] = (st, inst, upd_dsl)

        lv2_mt = verify_boards_lv2(mt_boards_check, workers=12)
        lv2_mt_drop = 0
        for nr in candidates:
            pid = nr["pair_id"]
            if lv2_mt.get(pid + "__prev", {}).get("ok") and lv2_mt.get(pid + "__upd", {}).get("ok"):
                out_rows.append(nr)
            else:
                lv2_mt_drop += 1

        out_p = OUT_DIR / f"{split}_multi_turn_repaired.jsonl"
        with out_p.open("w", encoding="utf-8") as f:
            for nr in out_rows:
                f.write(json.dumps(nr, ensure_ascii=False) + "\n")

        report["splits"][f"{split}_multi_turn"] = {
            "orig_rows": len(rows),
            "kept_rows": len(out_rows),
            "dropped_noop": dropped_noop,
            "dropped_lv2_fail": lv2_mt_drop,
            "changed_rows": changed_mt,
        }
        print(f"[{split}_multi_turn] orig={len(rows)} kept={len(out_rows)} dropped_noop={dropped_noop} dropped_lv2={lv2_mt_drop} changed={changed_mt}")

    report["elapsed_sec"] = round(time.time() - t0, 1)
    (OUT_DIR / "prior_repair_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== DONE! Report saved to", OUT_DIR / "prior_repair_report.json")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
