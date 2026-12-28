#!/usr/bin/env python3
"""
V7.6 Multi-Turn Recovery & Directional-Compliance SFT Dataset Builder.

Builds `/data/local/guitar_oia_train/dataset/v7_6_mt_recovered_sp_dsl/` (strictly non-destructive,
zero val/test leakage, 100% Clean-121 canonical, 100% calibrated Linux LV2 verified) on top of
`v7_5_cond_balanced_sp_dsl`:

  1. Recovers ALL dropped unique base `alt_followups` (~8,600 rows, incl. ~973 short <=10-char
     commands & ~290 English-knob commands) that `pack_sft_dataset.py` previously omitted.
  2. Supplement A (`tier3_atomic_remove`, ~1,200 LV2-verified rows):
     Ultra-short & explicit-negation single-block removals (`不要混响`, `去掉延迟`, `关掉过载`,
     `删掉压缩`, `不要合唱`, `把 dm-Reverb 去掉`, etc.) with 100% untouched preservation of all
     remaining blocks.
  3. Supplement B (`tier1_dir_contrast` + `tier4_dir_compound`, ~1,600 LV2-verified rows):
     Paired opposite-direction (DOWN vs UP) explicit knob & acoustic edits on the SAME board,
     specifically fixing:
       - Opposite-direction modification (`把gain拉低` -> accidentally raising `GAIN`)
       - `VOLUME`-as-preamp-gain amp disambiguation (`GxBlueAmp`, `GxPlexi`, `GxCreamMachine`,
         `GxSVT`, `GxVBassPreAmp`, `GxStudioPre`) so 0.6B stops firing inverted `VOLUME ↓ + GAIN ↑`
         clichés or attributing `GxUltraCab.GAIN / TOP` to `GxBlueAmp`!
       - Compound 2-axis edits (`目前有点失真感，把gain拉低，然后高频再突出一些`) both within a
         single amp block and cleanly separated across amp + cab blocks.
  4. Zero-leakage `test_if_mt_probe.jsonl` (~90 prompts built strictly from `test_single_turn.jsonl`)
     with machine-verifiable instruction-compliance ground truth.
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

CANON_PATH = ROOT / "lv2_env/canonical_aliases.json"

# ==============================================================================
# 1. Clean-121 Verified Role Taxonomy & Exact Knob Semantics
# ==============================================================================

REMOVABLE_CATEGORIES: Dict[str, Set[str]] = {
    "reverb": {
        "dm-Reverb", "Roomy", "MVerb", "Shiroverb", "CapsPlateX2",
        "DragonflyHall", "DragonflyRoom", "DragonflyPlate", "DragonflyER",
        "reverb", "Freaktail",
    },
    "delay": {
        "Modulay", "BollieDelay", "TapStereoEcho", "CapsScape", "dm-SpaceEcho",
        "InvadaDelaySum", "dm-GrainDelay", "floaty",
    },
    "drive_fuzz": {
        "dm-TubeScreamer", "dm-SD1", "dm-DS1", "dm-Rat", "dm-Shredmaster",
        "dm-Fuzz", "MetalTone", "CollisionDrive", "ChowCentaur", "GxSaturator",
        "TapTubewarmth", "GxTubeDriver", "GxClubDrive", "GxEternity",
        "GxLiquidDrive", "GxSD2Lead", "GxTimRay", "GxBooster", "GxValveCaster",
        "GxGuvnor", "GxTubeDist", "GxMultiBandDist", "SchrammelOJD", "Prefreak",
        "Freakclip", "OpenBigMuff", "GxSuperFuzz", "GxVoodooFuzz", "GxVintageFuzz",
        "GxAxisFace", "GxToneMachine", "GxToneBender", "GxVoxTonebender",
        "GxSunFace", "GxKnightFuzz", "GxHyperion", "GxFz1b", "GxFz1s", "paranoia",
    },
    "comp_gate": {
        "ZamComp", "InvadaCompMono", "abGate", "GxSlowGear",
    },
    "modulation": {
        "CsChorus1", "TripleChorus", "TapChorusFlanger", "CapsPhaserII",
        "CsPhaser1", "InvadaPhaserStereo", "TapTremolo", "PingPongPan",
        "MdaDetune", "TapDoubler", "CapsWider",
    },
    "eq_filter": {
        "X42EqMono", "ZamEQ2", "Kuiza", "AutoWah", "CapsAutoFilter",
        "GxQuack", "HighPassFilter", "LowPassFilter", "BandPassFilter", "Filta",
    },
}

PLUGIN_TO_REM_CAT: Dict[str, str] = {
    pl: cat for cat, pls in REMOVABLE_CATEGORIES.items() for pl in pls
}

# Preamp/drive gain knobs: (knob_sym, safe_lo, safe_hi, is_volume_named_amp)
# is_volume_named_amp=True marks amps whose saturation knob is VOLUME/DRIVE (no GAIN knob)
GAIN_KNOB_SPECS: Dict[str, Tuple[str, float, float, bool]] = {
    # Amps whose drive/saturation knob is named VOLUME or DRIVE (NOT GAIN!)
    "GxBlueAmp":        ("VOLUME",   0.10, 0.88, True),
    "GxPlexi":          ("VOLUME",   0.08, 0.88, True),
    "GxCreamMachine":   ("VOLUME",   0.10, 0.88, True),
    "GxSVT":            ("VOLUME",   0.10, 0.78, True),
    "GxVBassPreAmp":    ("VOLUME",   0.12, 0.82, True),
    "GxStudioPre":      ("volume",   0.10, 0.88, True),
    "GxMetalAmp":       ("DRIVE",    1.50, 18.5, True),
    "GxShakaTube":      ("DRIVE",    0.10, 0.88, True),
    # Amps with standard GAIN knob
    "GxSupersonic":     ("GAIN",     0.06, 0.88, False),
    "GxBottleRocket":   ("GAIN",     0.08, 0.88, False),
    "GxUVox720k":       ("GAIN",     0.08, 0.88, False),
    "GxHotBox":         ("GAIN",     0.08, 0.88, False),
    "GxEpic":           ("GAIN",     0.10, 0.90, False),
    "GxBoobTube":       ("GAIN",     0.08, 0.88, False),
    "GxMicroAmp":       ("GAIN",     0.08, 0.85, False),
    "GxJcm800Pre":      ("GAIN",    -12.0, 16.0, False),
    "GxRedeyeChump":    ("Gain",     0.10, 0.88, False),
    "GxValveCaster":    ("GAIN",     0.10, 0.88, False),
    "GxAmpX":           ("Drive",    0.08, 0.90, False),
    # Drives / distortions / fuzzes
    "dm-TubeScreamer":  ("drive",    0.08, 0.90, False),
    "dm-SD1":           ("drive",    0.08, 0.90, False),
    "dm-DS1":           ("dist",     0.08, 0.90, False),
    "dm-Rat":           ("distortion", 0.08, 0.90, False),
    "dm-Shredmaster":   ("gain",     0.08, 0.90, False),
    "dm-Fuzz":          ("gain",     0.08, 0.90, False),
    "ChowCentaur":      ("gain",     0.08, 0.90, False),
    "CollisionDrive":   ("DRIVE",    0.08, 0.90, False),
    "MetalTone":        ("DIST",     0.12, 0.92, False),
    "GxTubeDriver":     ("DRIVE",    0.08, 0.90, False),
    "GxClubDrive":      ("DRIVE",    0.08, 0.90, False),
    "GxSaturator":      ("SATURATE", 10.0, 90.0, False),
    "TapTubewarmth":    ("drive",    0.80, 9.00, False),
    "GxGuvnor":         ("GAIN",     0.08, 0.90, False),
    "OpenBigMuff":      ("Sustain",  0.10, 0.90, False),
    "GxTimRay":         ("GAIN",     0.08, 0.90, False),
    "SchrammelOJD":     ("drive",    0.08, 0.90, False),
}

HIGH_KNOB_SPECS: Dict[str, Tuple[str, float, float]] = {
    "GxBlueAmp":        ("TONE",     0.10, 0.90),
    "GxPlexi":          ("TREBLE",   0.10, 0.90),
    "GxSupersonic":     ("TREBLE",   0.10, 0.90),
    "GxUVox720k":       ("TREBLE",   0.10, 0.90),
    "GxHotBox":         ("TREBLE",   0.10, 0.90),
    "GxBottleRocket":   ("TREBLE",   0.10, 0.90),
    "GxCreamMachine":   ("TREBLE",   0.10, 0.90),
    "GxEpic":           ("TONE",     0.10, 0.90),
    "GxBoobTube":       ("TONE",     0.10, 0.90),
    "GxSVT":            ("TREBLE",   0.10, 0.90),
    "GxVBassPreAmp":    ("TREBLE",   0.10, 0.90),
    "GxJcm800Pre":      ("Treble",   0.10, 0.90),
    "GxMetalAmp":       ("TONE",     0.10, 0.90),
    "GxShakaTube":      ("TONE",     0.10, 0.90),
    "GxStudioPre":      ("treble",   0.10, 0.90),
    "GxVMK2":           ("TREBLE",   0.10, 0.90),
    "GxUltraCab":       ("TOP",      0.10, 0.90),
    "GxCabMesa":        ("CTreble",  -8.0,  8.0),
    "GxCabMarshall":    ("CTreble",  -8.0,  8.0),
    "GxCabHighGain":    ("CTreble",  -8.0,  8.0),
    "GxCabTwin":        ("CTreble",  -8.0,  8.0),
    "GxCabAC30":        ("CTreble",  -8.0,  8.0),
    "GxCabBassman":     ("CTreble",  -8.0,  8.0),
    "GxCabBass15":      ("CTreble",  -8.0,  8.0),
    "dm-TubeScreamer":  ("tone",     0.10, 0.90),
    "dm-SD1":           ("tone",     0.10, 0.90),
    "dm-DS1":           ("tone",     0.10, 0.90),
    "ChowCentaur":      ("treble",   0.10, 0.90),
    "MetalTone":        ("HIGH",     0.10, 0.90),
    "GxTubeDriver":     ("TONE",     0.10, 0.90),
    "OpenBigMuff":      ("Tone",     0.10, 0.90),
    "GxGuvnor":         ("TREBLE",   0.10, 0.90),
}

BASS_KNOB_SPECS: Dict[str, Tuple[str, float, float]] = {
    "GxSupersonic":     ("BASS",      0.10, 0.90),
    "GxPlexi":          ("BASS",      0.10, 0.90),
    "GxUVox720k":       ("BASS",      0.10, 0.90),
    "GxHotBox":         ("BASS",      0.10, 0.90),
    "GxBottleRocket":   ("BASS",      0.10, 0.90),
    "GxCreamMachine":   ("BASS",      0.10, 0.90),
    "GxSVT":            ("BASS",      0.12, 0.90),
    "GxVBassPreAmp":    ("BASS",      0.12, 0.90),
    "GxJcm800Pre":      ("Bass",      0.10, 0.90),
    "GxStudioPre":      ("bass",      0.10, 0.90),
    "GxVMK2":           ("BASS",      0.10, 0.90),
    "GxUltraCab":       ("RESONANCE", 0.10, 0.88),
    "GxCabMesa":        ("CBass",     -8.0,  8.0),
    "GxCabMarshall":    ("CBass",     -8.0,  8.0),
    "GxCabHighGain":    ("CBass",     -8.0,  8.0),
    "GxCabTwin":        ("CBass",     -8.0,  8.0),
    "GxCabAC30":        ("CBass",     -8.0,  8.0),
    "GxCabBassman":     ("CBass",     -8.0,  8.0),
    "GxCabBass15":      ("CBass",     -8.0,  8.0),
    "MetalTone":        ("LOW",       0.10, 0.90),
    "GxGuvnor":         ("BASS",      0.10, 0.90),
    "ZamEQ2":           ("boostl",    -8.0,  8.0),
}

WET_KNOB_SPECS: Dict[str, Tuple[str, float, float, str]] = {
    # (sym, lo, hi, fx_zh)
    "Roomy":            ("dry_wet",     0.05, 0.60, "混响"),
    "CapsPlateX2":      ("blend",       0.05, 0.55, "混响"),
    "dm-Reverb":        ("mix",         4.0,  55.0, "混响"),
    "MVerb":            ("mix",         4.0,  55.0, "混响"),
    "Shiroverb":        ("mix",         4.0,  55.0, "混响"),
    "DragonflyHall":    ("late_level",  3.0,  48.0, "混响"),
    "DragonflyRoom":    ("late_level",  3.0,  48.0, "混响"),
    "DragonflyPlate":   ("early_level", 3.0,  48.0, "混响"),
    "reverb":           ("out_mix",     0.05, 0.55, "混响"),
    "Modulay":          ("mix",         4.0,  50.0, "延迟"),
    "BollieDelay":      ("mix",         4.0,  48.0, "延迟"),
    "CapsScape":        ("blend",       0.05, 0.52, "延迟"),
    "dm-SpaceEcho":     ("mix",         4.0,  48.0, "延迟"),
}

AMP_PLUGINS: Set[str] = {
    "GxSupersonic", "GxBlueAmp", "GxPlexi", "GxUVox720k", "GxHotBox",
    "GxCreamMachine", "GxEpic", "GxBottleRocket", "GxVMK2", "GxBoobTube",
    "GxMicroAmp", "GxSVT", "GxVBassPreAmp", "GxJcm800Pre", "GxMetalAmp",
    "GxShakaTube", "GxRedeyeChump", "GxAlembic", "GxStudioPre", "GxAmpX",
    "FatFrog", "ZamTube",
}

CAB_PLUGINS: Set[str] = {
    "GxUltraCab", "GxCabAC30", "GxCabBass15", "GxCabBassman",
    "GxCabHighGain", "GxCabMarshall", "GxCabMesa", "GxCabTwin",
}

# ==============================================================================
# 2. Prompt & Grounded CoT Templates (Diverse, Non-Cliché, 100% Port-Verified)
# ==============================================================================

REMOVE_PROMPTS: Dict[str, List[str]] = {
    "reverb": [
        "不要混响",
        "去掉混响",
        "关掉混响",
        "删掉混响",
        "不要混响了",
        "把混响拿掉",
        "只去掉混响",
        "混响不要了，只要干声",
        "把混响彻底删掉，其他别动",
        "去掉混响，其余单块保持原样",
        "不要混响，音箱和前面的效果都留着",
        "把 {plugin} 去掉",
        "删掉 {plugin}，其他不变",
    ],
    "delay": [
        "不要延迟",
        "去掉延迟",
        "关掉延迟",
        "删掉延迟",
        "把延迟拿掉",
        "只去掉延迟",
        "延迟不要了，别的别动",
        "把延迟关掉，其他单块保持原样",
        "不要回声延迟，只要直接的声音",
        "把 {plugin} 删掉",
        "去掉 {plugin}，其他保留",
    ],
    "drive_fuzz": [
        "不要过载",
        "去掉过载",
        "不要失真单块",
        "关掉过载",
        "删掉前级推子",
        "把过载拿掉",
        "不要法兹",
        "把前面的过载去掉，直接进音箱",
        "拿掉 {plugin}，其他原样保留",
        "不要 {plugin} 了，其余别动",
    ],
    "comp_gate": [
        "不要压缩",
        "去掉压缩",
        "关掉压缩",
        "删掉压缩器",
        "把压缩拿掉，动态放开",
        "不要噪声门",
        "去掉 {plugin}，其余保持原样",
        "删掉 {plugin}，其他不变",
    ],
    "modulation": [
        "不要调制",
        "去掉合唱",
        "不要合唱",
        "去掉移相",
        "关掉调制效果",
        "把调制模块拿掉，其他别动",
        "去掉 {plugin}，保持其他单块不变",
        "不要 {plugin}，音色更直接点",
    ],
    "eq_filter": [
        "不要均衡",
        "去掉EQ",
        "删掉滤波",
        "把均衡模块拿掉",
        "去掉 {plugin}，其他别动",
        "不要 {plugin}，其余单块保持原样",
    ],
}

REMOVE_CAT_ZH = {
    "reverb": "混响",
    "delay": "延迟",
    "drive_fuzz": "过载/失真单块",
    "comp_gate": "动态/压缩模块",
    "modulation": "调制模块",
    "eq_filter": "均衡/滤波模块",
}


def pick_remove_prompt(cat: str, plugin: str, rng: random.Random) -> str:
    pool = list(REMOVE_PROMPTS[cat])
    # Filter category-specific wording mismatches (e.g. abGate shouldn't say 不要压缩; chorus shouldn't say 移相)
    pl_l = plugin.lower()
    filtered = []
    for p in pool:
        if "噪声门" in p and "gate" not in pl_l:
            continue
        if "压缩" in p and "gate" in pl_l:
            continue
        if "法兹" in p and not any(k in pl_l for k in ("fuzz", "muff", "face", "bender", "fz1", "hyperion", "toneMachine".lower())):
            continue
        if "合唱" in p and "chorus" not in pl_l:
            continue
        if "移相" in p and "phaser" not in pl_l:
            continue
        if "EQ" in p or "均衡" in p:
            if not any(k in pl_l for k in ("eq", "kuiza")):
                continue
        if "滤波" in p and any(k in pl_l for k in ("eq", "kuiza")):
            continue
        filtered.append(p)
    tpl = rng.choice(filtered or pool)
    return tpl.format(plugin=plugin)


def build_remove_cot(
    plugin: str,
    cat: str,
    kept_plugins: List[str],
    tail_prev: float,
    tail_upd: float,
    rng: random.Random,
) -> str:
    cat_zh = REMOVE_CAT_ZH[cat]
    kept_str = "、".join(kept_plugins)
    if cat in ("reverb", "delay"):
        eff = f"移除后尾音电平从 {tail_prev:.1f} dB 降至 {tail_upd:.1f} dB，整体立刻变得干爽贴脸"
    elif cat == "drive_fuzz":
        eff = "移除了前级推子/失真叠加，让干声更直接地进入后级音箱，保留原本的动态与清晰度"
    elif cat == "comp_gate":
        eff = "去掉了前置动态约束，让拨弦起音和力度起伏自然放开"
    elif cat == "modulation":
        eff = "去除了调制晃动与相位染色，让主干音色更聚焦稳定"
    else:
        eff = "移除了额外的频段整形节点，恢复主链直通响应"

    templates = [
        f"收到，按需求直接删除信号链中的{cat_zh} {plugin}。{eff}。其余单块（{kept_str}）及其所有参数均 100% 保持原样不动。",
        f"明确需要移除{cat_zh}，我将 {plugin} 从当前链中彻底删掉，不再保留该节点。{eff}。剩下的 {kept_str} 完全维持原参数不变。",
        f"这里不需要改任何其他模块的旋钮，只需直接拿掉 {plugin} 这个{cat_zh}节点即可。{eff}。{kept_str} 全部原样留存。",
        f"按照指令关闭并移除 {plugin}，彻底消除{cat_zh}影响。{eff}；链上其余模块 {kept_str} 的拓扑和旋钮数值一律不动。",
    ]
    return rng.choice(templates)


def build_single_dir_prompt(axis: str, direction: str, plugin: str, knob: str, rng: random.Random) -> str:
    if axis == "gain":
        if direction == "down":
            return rng.choice([
                "把gain拉低",
                "把gain拉低一点",
                "目前有点失真感，把gain拉低",
                "失真有点重，把gain调小一点",
                "gain降一点，其他别动",
                "把增益拉低，声音更干净点",
                "过载感太强了，把gain收小",
                f"把 {plugin} 的增益拉低一点",
            ])
        return rng.choice([
            "把gain拉高",
            "把gain推大一点",
            "失真感还不够，把gain拉高",
            "gain加一点，颗粒感更猛",
            "把增益推高点，其他别动",
            "过载稍微弱了，把gain加大",
            f"把 {plugin} 的增益推高一点",
        ])
    if axis == "high":
        if direction == "up":
            return rng.choice([
                "高频再突出一些",
                "把高频拉高一点",
                "把treble拉高",
                "再亮一点，拨弦更清楚",
                "声音有点闷，高频提起来",
                "把高音调亮些，其他别动",
                f"把 {plugin} 的高频提亮一点",
            ])
        return rng.choice([
            "高频有点刺，把高频拉低",
            "把treble拉低一点",
            "高频压暗一点，柔和些",
            "别这么尖，高音收小一点",
            "调暗一点，其他别动",
            f"把 {plugin} 的高频收暗一点",
        ])
    if axis == "bass":
        if direction == "down":
            return rng.choice([
                "低频太轰，把bass拉低",
                "低频收紧一点",
                "把低频减一点，别这么糊",
                "bass调小点，其他别动",
            ])
        return rng.choice([
            "低频太薄，把bass拉高",
            "低频加厚一点",
            "把低音推高些，底子更稳",
            "bass加大点，其他别动",
        ])
    # wet (reverb/delay)
    fx_zh = WET_KNOB_SPECS[plugin][3]
    if direction == "down":
        return rng.choice([
            f"{fx_zh}太湿了，把mix拉低",
            f"把{fx_zh}调干一点",
            f"{fx_zh}收小一点，其他别动",
            f"少一点{fx_zh}，别那么糊",
        ])
    return rng.choice([
        f"{fx_zh}太干了，把mix拉高",
        f"把{fx_zh}加湿一点",
        f"{fx_zh}多给一点，空间感更大",
        f"加大一点{fx_zh}，其他别动",
    ])


def build_single_dir_cot(
    axis: str,
    direction: str,
    plugin: str,
    knob: str,
    old_v: float,
    new_v: float,
    is_vol_amp: bool,
    kept_plugins: List[str],
    rng: random.Random,
) -> str:
    verb = "降至" if direction == "down" else "提至"
    kept_str = "、".join(kept_plugins) if kept_plugins else "其余参数"
    if axis == "gain":
        if is_vol_amp:
            if direction == "down":
                return rng.choice([
                    f"乐手需要降低失真感并把 gain 拉低。当前链中的 {plugin} 没有名为 GAIN 的旋钮，其前级输入饱和由 {knob} 控制，因此我将 {plugin} 的 {knob} 从 {old_v} {verb} {new_v}，直接减轻前级削波失真；不会反向抬高箱体或任何其他模块的增益旋钮。其余单块（{kept_str}）完全保持原样。",
                    f"为了收小失真，我定位到负责前级驱动的 {plugin}。注意 {plugin} 用 {knob} 控制前级增益，我直接把 {knob} 从 {old_v} 下调到 {new_v}，不改动其他任何增益或箱体旋钮。{kept_str} 均维持原参数不变。",
                ])
            return rng.choice([
                f"乐手希望增加失真并把 gain 拉高。当前链中 {plugin} 的前级饱和由 {knob} 旋钮控制（无独立 GAIN 端口），我将 {plugin} 的 {knob} 从 {old_v} {verb} {new_v}，直接推高前级驱动与颗粒感。其余单块（{kept_str}）保持原样不动。",
                f"需要加强过载驱动力。我将 {plugin} 上控制前级增益的 {knob} 从 {old_v} 提升到 {new_v}，让失真更饱满；{kept_str} 所有设置原样保留。",
            ])
        if direction == "down":
            return rng.choice([
                f"明确按要求降低失真与增益：我将 {plugin} 的 {knob} 从 {old_v} {verb} {new_v}，直接减少削波饱和，让音色更干净清晰，不做反向增益补偿。其余单块（{kept_str}）保持原样。",
                f"只调低驱动环节，把 {plugin} 的 {knob} 从 {old_v} 下调至 {new_v} 以减轻失真感。{kept_str} 全部维持不变。",
            ])
        return rng.choice([
            f"按需求把增益推高：我将 {plugin} 的 {knob} 从 {old_v} {verb} {new_v}，增强失真密度与颗粒感。其余单块（{kept_str}）保持原样不变。",
            f"定位到驱动节点 {plugin}，把 {knob} 从 {old_v} 提高到 {new_v} 以提升过载冲劲。{kept_str} 均原样保留。",
        ])
    if axis == "high":
        eff = "提升高频穿透力与拨弦清晰度" if direction == "up" else "削减刺耳的高频毛刺，使音色更圆润柔和"
        return rng.choice([
            f"为了精准控制高频方向，我将 {plugin} 的 {knob} 从 {old_v} {verb} {new_v}，{eff}。其余单块（{kept_str}）及其旋钮全部保持原样。",
            f"只动高频均衡旋钮：把 {plugin} 的 {knob} 从 {old_v} 调整到 {new_v}，{eff}；{kept_str} 维持原参数不动。",
        ])
    if axis == "bass":
        eff = "收紧冗余低频，让声音更干净利落" if direction == "down" else "增强低频厚度与下盘稳重感"
        return rng.choice([
            f"按低频调整需求，我将 {plugin} 的 {knob} 从 {old_v} {verb} {new_v}，{eff}。其余单块（{kept_str}）保持原样不动。",
            f"仅调整低频响应，把 {plugin} 的 {knob} 从 {old_v} 改到 {new_v}，{eff}；{kept_str} 均维持不变。",
        ])
    fx_zh = WET_KNOB_SPECS[plugin][3]
    eff = f"降低{fx_zh}湿声占比，让主音更干爽直接" if direction == "down" else f"提高{fx_zh}混合度，让空间层次更明显"
    return rng.choice([
        f"按空间干湿比需求，我将 {plugin} 的 {knob} 从 {old_v} {verb} {new_v}，{eff}。其余单块（{kept_str}）原样保留。",
        f"只调整{fx_zh}比例：把 {plugin} 的 {knob} 从 {old_v} 调至 {new_v}，{eff}；{kept_str} 全部保持不变。",
    ])


def build_compound_prompt(
    kind: str,
    pl1: str,
    pl2: str,
    rng: random.Random,
) -> str:
    if kind == "gain_dn_high_up":
        return rng.choice([
            "目前有点失真感，把gain拉低，然后高频再突出一些",
            "失真有点重，把gain降下来，同时高频再亮一点",
            "把gain拉低让声音干净些，再把高频提起来",
            "有点太炸太闷了，gain调小一点，高频再突出点",
            "把前级gain收小，高频再清脆通透一些，其他别动",
        ])
    if kind == "gain_up_high_dn":
        return rng.choice([
            "把gain拉高一点增加失真，同时高频太刺了压暗一些",
            "失真不够猛，把gain推高，然后高频稍微收柔一点",
            "gain加大点更有颗粒感，高频降一点别太尖",
        ])
    if kind == "gain_dn_wet_dn":
        fx_zh = WET_KNOB_SPECS[pl2][3]
        return rng.choice([
            f"把gain拉低减少失真，同时把{fx_zh}收干一点",
            f"有点失真又太湿了，把gain降一点，{fx_zh}的mix也拉低",
            f"gain调小、{fx_zh}减弱，让音色更干净贴脸",
        ])
    # bass_dn_high_up
    return rng.choice([
        "低频太轰了把bass拉低，然后高频再突出一些",
        "把低频收紧一点，同时把高频提亮，拨弦更清楚",
        "bass降一点、treble拉高一点，其他别动",
    ])


def build_compound_cot(
    kind: str,
    pl1: str, k1: str, o1: float, n1: float, d1: str, is_vol1: bool,
    pl2: str, k2: str, o2: float, n2: float, d2: str,
    kept_plugins: List[str],
    rng: random.Random,
) -> str:
    v1 = "降至" if d1 == "down" else "提至"
    v2 = "降至" if d2 == "down" else "提至"
    same_block = (pl1 == pl2)
    kept_str = "、".join(kept_plugins) if kept_plugins else "其余未涉及参数"

    if kind == "gain_dn_high_up":
        g_note = (
            f"当前链中 {pl1} 用 {k1} 控制前级饱和（无独立 GAIN 端口），我将 {pl1} 的 {k1} 从 {o1} {v1} {n1}，直接降低失真度，不反向抬高任何增益旋钮"
            if is_vol1 else
            f"我将 {pl1} 的 {k1} 从 {o1} {v1} {n1}，直接减轻过载失真，不额外拉高其他增益旋钮"
        )
        if same_block:
            return (
                f"需要同时降低失真并突出高频，两项调整都在 {pl1} 内完成。{g_note}；"
                f"同时在同一个 {pl1} 上将 {k2} 从 {o2} {v2} {n2}，直接提升高频亮度与拨弦清晰度。"
                f"其余单块（{kept_str}）的所有参数均保持原样不动。"
            )
        return (
            f"需要分两处精准联动调整：首先在前级/箱头 {pl1} 处，{g_note}；"
            f"其次在负责高频响应的 {pl2} 上将 {k2} 从 {o2} {v2} {n2}，让高频更突出通透（严格保持 {pl2} 的其余旋钮不变）。"
            f"其余未涉及单块（{kept_str}）全部原样保留。"
        )
    if kind == "gain_up_high_dn":
        g_note = f"{pl1} 用 {k1} 控制前级增益，将其从 {o1} {v1} {n1} 以增强失真颗粒" if is_vol1 else f"将 {pl1} 的 {k1} 从 {o1} {v1} {n1} 以增加过载饱和度"
        if same_block:
            return f"在 {pl1} 内同步完成两项调整：{g_note}；同时将 {pl1} 的 {k2} 从 {o2} {v2} {n2}，收柔刺耳高频。其余单块（{kept_str}）保持原样。"
        return f"分两处精准调整：先将 {g_note}；再将 {pl2} 的 {k2} 从 {o2} {v2} {n2}，压暗毛刺感。其余单块（{kept_str}）完全不变。"
    if kind == "gain_dn_wet_dn":
        fx_zh = WET_KNOB_SPECS[pl2][3]
        g_note = f"{pl1} 通过 {k1} 控制前级失真，将其从 {o1} {v1} {n1}（不抬高其他增益）" if is_vol1 else f"将 {pl1} 的 {k1} 从 {o1} {v1} {n1} 以减轻失真"
        return f"分别收紧失真与空间湿声：先在 {pl1} 处{g_note}；再把{fx_zh} {pl2} 的 {k2} 从 {o2} {v2} {n2}，让声音更干爽清晰。其余单块（{kept_str}）均原样保留。"
    # bass_dn_high_up
    if same_block:
        return f"在 {pl1} 内同步整理高低频平衡：将 {k1} 从 {o1} {v1} {n1} 收紧低频轰鸣，同时将 {k2} 从 {o2} {v2} {n2} 突出高频清晰度。其余单块（{kept_str}）保持原样。"
    return f"分两步优化频谱：将 {pl1} 的 {k1} 从 {o1} {v1} {n1} 收紧低频，再将 {pl2} 的 {k2} 从 {o2} {v2} {n2} 提亮高频。其余单块（{kept_str}）均保持不变。"


# ==============================================================================
# 3. LV2 Parallel Validation Worker (Fork-Safe, Zero GPU Usage)
# ==============================================================================

_WORKER_HOST: Optional[eng.LV2LinuxEngine] = None
_WORKER_CORE: Dict[str, Set[str]] = {}


def _init_worker(core_knobs_dict: Dict[str, List[str]]) -> None:
    global _WORKER_HOST, _WORKER_CORE
    _WORKER_HOST = eng.LV2LinuxEngine(force_rebuild=False)
    _WORKER_CORE = {k: set(v) for k, v in core_knobs_dict.items()}


def _compute_json_diff(prev_board: Dict[str, Any], upd_board: Dict[str, Any]) -> Dict[str, Any]:
    p_blocks = prev_board.get("blocks", [])
    u_blocks = upd_board.get("blocks", [])
    p_names = [b["plugin"] for b in p_blocks]
    u_names = [b["plugin"] for b in u_blocks]
    p_map = {b["plugin"]: b.get("params", {}) for b in p_blocks}
    u_map = {b["plugin"]: b.get("params", {}) for b in u_blocks}
    removed = [n for n in p_names if n not in u_map]
    added = [n for n in u_names if n not in p_map]
    param_mod: Dict[str, Dict[str, Any]] = {}
    preserved: List[str] = []
    for n in p_names:
        if n not in u_map:
            continue
        pm = {}
        pp, up = p_map[n], u_map[n]
        for k in set(pp.keys()) | set(up.keys()):
            if pp.get(k) != up.get(k):
                pm[k] = {"from": pp.get(k), "to": up.get(k)}
        if pm:
            param_mod[n] = pm
        else:
            preserved.append(n)
    return {
        "added_plugins": added,
        "removed_plugins": removed,
        "param_modified_plugins": param_mod,
        "strictly_preserved_plugins": preserved,
    }


def _verify_and_finalize_job(job: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Render prev & updated boards in calibrated Linux LV2, check acoustic direction, finalize row."""
    global _WORKER_HOST
    if _WORKER_HOST is None:
        _WORKER_HOST = eng.LV2LinuxEngine(force_rebuild=False)
    host = _WORKER_HOST

    prev_b = job["prev_board"]
    upd_b = job["upd_board"]
    di_key = calib.select_di_key(job["instrument_family"], job["style_bucket"])

    # Strict port hygiene verification before rendering
    for b in upd_b["blocks"]:
        try:
            meta = host.resolve(b["plugin"])
        except Exception:
            return None
        fixed = set((meta.get("fixed_params") or {}).keys())
        valid = {p["symbol"]: p for p in meta["ports"] if p["kind"] == eng.PORT_CTRL_IN}
        allowed = _WORKER_CORE.get(b["plugin"])
        for k, v in (b.get("params") or {}).items():
            if k not in valid or k in fixed:
                return None
            if allowed is not None and k not in allowed:
                return None
            pi = valid[k]
            fv = float(v)
            if not math.isfinite(fv):
                return None
            if pi.get("min") is not None and fv < float(pi["min"]) - 1e-4:
                return None
            if pi.get("max") is not None and fv > float(pi["max"]) + 1e-4:
                return None

    r_prev = calib.validate_and_render_calibrated(prev_b, di_key=di_key, input_trim_db=0.0)
    if not r_prev["ok"]:
        return None
    r_upd = calib.validate_and_render_calibrated(upd_b, di_key=di_key, input_trim_db=0.0)
    if not r_upd["ok"]:
        return None

    sr, act_sec = r_prev["sr"], r_prev["act_sec"]
    d_act, d_tail = eng.split_active_tail_mr_stft(r_prev["audio"], r_upd["audio"], sr, act_sec)
    mp, mu = r_prev["metrics"], r_upd["metrics"]
    tail_prev, tail_upd = float(mp["tail_vs_body_db"]), float(mu["tail_vs_body_db"])
    cent_prev, cent_upd = float(mp["centroid_hz"]), float(mu["centroid_hz"])
    crest_prev, crest_upd = float(mp["crest_db"]), float(mu["crest_db"])
    d_low = float((mu["bands_6"][0] + mu["bands_6"][1]) - (mp["bands_6"][0] + mp["bands_6"][1]))
    d_high = float((mu["bands_6"][3] + mu["bands_6"][4] + mu["bands_6"][5]) - (mp["bands_6"][3] + mp["bands_6"][4] + mp["bands_6"][5]))
    d_mid = float(mu["bands_6"][2] - mp["bands_6"][2])

    # Audibility & physical direction gates
    kind = job["job_kind"]
    if kind == "remove":
        if job["rem_cat"] in ("reverb", "delay"):
            if (d_act + d_tail) < 0.005 and (tail_prev - tail_upd) < 0.5:
                return None
        else:
            if (d_act + d_tail) < 0.008:
                return None
    else:
        if (d_act + d_tail) < 0.010:
            return None
        # Verify real acoustic direction on spectral/spatial axes so zero inverted physics enters SFT!
        chk = job.get("phys_check")
        if chk == "high_up" and not (cent_upd - cent_prev > 8.0 or d_high > 0.002):
            return None
        if chk == "high_down" and not (cent_upd - cent_prev < -8.0 or d_high < -0.002):
            return None
        if chk == "bass_up" and not (d_low > 0.002 or cent_upd - cent_prev < -8.0):
            return None
        if chk == "bass_down" and not (d_low < -0.002 or cent_upd - cent_prev > 8.0):
            return None
        if chk == "wet_up" and not (tail_upd - tail_prev > 0.6 or d_tail > 0.015):
            return None
        if chk == "wet_down" and not (tail_upd - tail_prev < -0.6 or d_tail > 0.015):
            return None

    rng = random.Random(job["seed"])
    if kind == "remove":
        cot = build_remove_cot(
            job["rem_plugin"], job["rem_cat"], job["kept_plugins"], tail_prev, tail_upd, rng
        )
    else:
        cot = job["cot"]

    jdiff = _compute_json_diff(prev_b, upd_b)
    keep_syms: Set[str] = set()
    for pm in jdiff["param_modified_plugins"].values():
        keep_syms.update(pm.keys())
    try:
        prev_dsl = sp_dsl.board_json_to_sp_dsl(prev_b, omit_defaults=True, keep_symbols=keep_syms, keep_in_text=cot)
        upd_dsl = sp_dsl.board_json_to_sp_dsl(upd_b, omit_defaults=True, keep_symbols=keep_syms, keep_in_text=cot)
        p_dag, p_err = sp_dsl.parse_sp_dsl(prev_dsl)
        u_dag, u_err = sp_dsl.parse_sp_dsl(upd_dsl)
        if p_dag is None or u_dag is None:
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
        "prev_pedalboard_json": prev_b,
        "updated_pedalboard_json": upd_b,
        "prev_sp_dsl": prev_dsl,
        "updated_sp_dsl": upd_dsl,
        "json_diff": jdiff,
        "ops": job["ops"],
        "lv2_delta": {
            "active_mrstft": round(float(d_act), 4),
            "tail_mrstft": round(float(d_tail), 4),
            "crest_prev_db": round(crest_prev, 2),
            "crest_upd_db": round(crest_upd, 2),
            "tail_prev_db": round(tail_prev, 2),
            "tail_upd_db": round(tail_upd, 2),
            "centroid_prev_hz": round(cent_prev, 1),
            "centroid_upd_hz": round(cent_upd, 1),
            "low_band_delta_pct": round(d_low * 100.0, 2),
            "mid_band_delta_pct": round(d_mid * 100.0, 2),
            "high_band_delta_pct": round(d_high * 100.0, 2),
        },
        "user_followup": job["user_followup"],
        "alt_followups": [],
        "target_delta_cot": cot,
        "probe_meta": job.get("probe_meta"),
    }


# ==============================================================================
# 4. Candidate Generation Helpers
# ==============================================================================

def _get_knob_val(block: Dict[str, Any], sym: str, host: eng.LV2LinuxEngine) -> Optional[Tuple[float, float, float]]:
    """Returns (current_val, port_min, port_max) if sym is a valid non-fixed control port."""
    try:
        meta = host.resolve(block["plugin"])
    except Exception:
        return None
    fixed = set((meta.get("fixed_params") or {}).keys())
    if sym in fixed:
        return None
    for p in meta["ports"]:
        if p["kind"] == eng.PORT_CTRL_IN and p["symbol"] == sym:
            lo = float(p["min"]) if p.get("min") is not None else 0.0
            hi = float(p["max"]) if p.get("max") is not None else 1.0
            df = float(p["default"]) if p.get("default") is not None else 0.5 * (lo + hi)
            cur = float((block.get("params") or {}).get(sym, df))
            return cur, lo, hi
    return None


def _compute_stepped_val(cur: float, safe_lo: float, safe_hi: float, direction: str, rng: random.Random) -> Optional[float]:
    span = safe_hi - safe_lo
    if span <= 1e-6:
        return None
    step = span * rng.uniform(0.20, 0.36)
    if direction == "down":
        if cur - safe_lo < span * 0.14:
            return None
        nv = max(safe_lo, cur - step)
        if cur - nv < span * 0.12:
            return None
    else:
        if safe_hi - cur < span * 0.14:
            return None
        nv = min(safe_hi, cur + step)
        if nv - cur < span * 0.12:
            return None
    return round(nv, 3)


def _reindex_slots(blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for i, b in enumerate(blocks, 1):
        nb = copy.deepcopy(b)
        nb["slot"] = i
        out.append(nb)
    return out


def _board_sig(b: Dict[str, Any]) -> str:
    return hashlib.md5(
        json.dumps(
            [(x["plugin"], sorted((x.get("params") or {}).items())) for x in b.get("blocks", [])],
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:12]


def build_atomic_remove_jobs(
    unique_boards: List[Dict[str, Any]],
    quotas: Dict[str, int],
    split: str,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    by_cat: Dict[str, List[Tuple[Dict[str, Any], int]]] = defaultdict(list)
    for row in unique_boards:
        b = row["target_pedalboard_json"]
        if b.get("topology", "serial") != "serial":
            continue
        blocks = b.get("blocks", [])
        if len(blocks) < 2:
            continue
        for idx, blk in enumerate(blocks):
            cat = PLUGIN_TO_REM_CAT.get(blk["plugin"])
            if cat is not None:
                # Require this block to be the sole block of `cat` in the board so
                # category-level prompts like "不要混响" ALWAYS leave 0 blocks of that category!
                same_cat_cnt = sum(1 for x in blocks if PLUGIN_TO_REM_CAT.get(x["plugin"]) == cat)
                if same_cat_cnt == 1:
                    by_cat[cat].append((row, idx))

    jobs: List[Dict[str, Any]] = []
    for cat, target_n in quotas.items():
        cands = list(by_cat.get(cat, []))
        rng.shuffle(cands)
        # Prioritize dm-Reverb slightly in reverb bucket since it was 95.3% kept in V6/V7
        if cat == "reverb":
            cands.sort(key=lambda pair: (0 if pair[0]["target_pedalboard_json"]["blocks"][pair[1]]["plugin"] == "dm-Reverb" else 1, rng.random()))
        oversample = int(target_n * 1.45) + 20
        seen_keys: Set[Tuple[str, str]] = set()
        for row, idx in cands:
            if len([j for j in jobs if j["rem_cat"] == cat]) >= oversample:
                break
            prev_b = copy.deepcopy(row["target_pedalboard_json"])
            rem_pl = prev_b["blocks"][idx]["plugin"]
            dedup_key = (row["board_id"], rem_pl)
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            new_blocks = _reindex_slots([blk for i, blk in enumerate(prev_b["blocks"]) if i != idx])
            if not new_blocks:
                continue
            upd_b = copy.deepcopy(prev_b)
            upd_b["blocks"] = new_blocks
            kept = [blk["plugin"] for blk in new_blocks]
            fu = pick_remove_prompt(cat, rem_pl, rng)
            pid = f"{split}_v76_rem_{cat}_{len(jobs):05d}_{_board_sig(upd_b)}"
            jobs.append({
                "job_kind": "remove",
                "rem_cat": cat,
                "rem_plugin": rem_pl,
                "kept_plugins": kept,
                "pair_id": pid,
                "split": split,
                "edit_tier": "tier3_atomic_remove",
                "style_bucket": row.get("style_bucket", "guitar_overdrive_rock"),
                "instrument_family": row.get("instrument_family", "electric guitar"),
                "generator": "v7_6_atomic_remove",
                "source_board_id": row["board_id"],
                "prompt_style": "ultra_short" if len(fu) <= 8 else "colloquial_remove",
                "prev_board": prev_b,
                "upd_board": upd_b,
                "user_followup": fu,
                "ops": [{"op_type": "remove", "category": cat, "plugin": rem_pl}],
                "seed": rng.randint(1, 10**9),
                "probe_meta": {
                    "kind": "atomic_remove",
                    "must_remove_cat": cat,
                    "must_remove_plugin": rem_pl,
                    "must_preserve_plugins": kept,
                },
            })
    return jobs


def build_directional_jobs(
    unique_boards: List[Dict[str, Any]],
    host: eng.LV2LinuxEngine,
    core_knobs: Dict[str, Set[str]],
    split: str,
    quotas: Dict[str, int],
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Build paired opposite-direction single-axis & compound 2-axis LV2 candidate jobs."""
    jobs: List[Dict[str, Any]] = []
    bucket_counts: Counter = Counter()

    def _valid_knob(blk: Dict[str, Any], sym: str) -> Optional[Tuple[float, float, float]]:
        allowed = core_knobs.get(blk["plugin"])
        if allowed is not None and sym not in allowed:
            return None
        return _get_knob_val(blk, sym, host)

    boards = list(unique_boards)
    rng.shuffle(boards)

    # Sort copy prioritizing volume-named amps (GxBlueAmp, GxPlexi, GxCreamMachine, GxSVT...)
    vol_amp_boards = [
        r for r in boards
        if any(
            b["plugin"] in GAIN_KNOB_SPECS and GAIN_KNOB_SPECS[b["plugin"]][3]
            for b in r["target_pedalboard_json"].get("blocks", [])
        )
    ]
    rng.shuffle(vol_amp_boards)

    # 1. Paired UP & DOWN Gain on VOLUME-named amps (GxBlueAmp, GxPlexi, etc.)
    cap_vol = int(quotas["gain_vol_amp"] * 1.45) + 20
    for row in vol_amp_boards:
        if bucket_counts["gain_vol_amp"] >= cap_vol:
            break
        prev_b = copy.deepcopy(row["target_pedalboard_json"])
        if prev_b.get("topology", "serial") != "serial":
            continue
        blocks = prev_b["blocks"]
        cands = [i for i, b in enumerate(blocks) if b["plugin"] in GAIN_KNOB_SPECS and GAIN_KNOB_SPECS[b["plugin"]][3]]
        if not cands:
            continue
        idx = rng.choice(cands)
        pl = blocks[idx]["plugin"]
        sym, slo, shi, is_vol = GAIN_KNOB_SPECS[pl]
        kv = _valid_knob(blocks[idx], sym)
        if kv is None:
            continue
        cur, plo, phi = kv
        slo, shi = max(slo, plo), min(shi, phi)
        kept = [b["plugin"] for i, b in enumerate(blocks) if i != idx]
        for direction in ("down", "up"):
            nv = _compute_stepped_val(cur, slo, shi, direction, rng)
            if nv is None:
                continue
            upd_b = copy.deepcopy(prev_b)
            upd_b["blocks"][idx].setdefault("params", {})[sym] = nv
            fu = build_single_dir_prompt("gain", direction, pl, sym, rng)
            cot = build_single_dir_cot("gain", direction, pl, sym, round(cur, 3), nv, True, kept, rng)
            pid = f"{split}_v76_dir_gvol_{direction}_{len(jobs):05d}_{_board_sig(upd_b)}"
            jobs.append({
                "job_kind": "dir_single",
                "bucket": "gain_vol_amp",
                "pair_id": pid,
                "split": split,
                "edit_tier": "tier1_dir_contrast",
                "style_bucket": row.get("style_bucket", "guitar_clean"),
                "instrument_family": row.get("instrument_family", "electric guitar"),
                "generator": "v7_6_dir_contrast",
                "source_board_id": row["board_id"],
                "prompt_style": "explicit_dir_knob",
                "prev_board": prev_b,
                "upd_board": upd_b,
                "user_followup": fu,
                "cot": cot,
                "phys_check": None,
                "ops": [{"op_type": "param", "axis": f"gain_{direction}", "plugin": pl, "changes": {sym: {"from": round(cur, 3), "to": nv}}}],
                "seed": rng.randint(1, 10**9),
                "probe_meta": {
                    "kind": "dir_single",
                    "axis": "gain",
                    "direction": direction,
                    "target_plugin": pl,
                    "target_knob": sym,
                    "old_val": round(cur, 3),
                    "is_vol_amp": True,
                    "must_preserve_plugins": kept,
                },
            })
            bucket_counts["gain_vol_amp"] += 1

    # 2. Paired UP & DOWN Gain on standard GAIN/DRIVE amps & pedals
    cap_std = int(quotas["gain_std"] * 1.45) + 20
    for row in boards:
        if bucket_counts["gain_std"] >= cap_std:
            break
        prev_b = copy.deepcopy(row["target_pedalboard_json"])
        if prev_b.get("topology", "serial") != "serial":
            continue
        blocks = prev_b["blocks"]
        cands = [i for i, b in enumerate(blocks) if b["plugin"] in GAIN_KNOB_SPECS and not GAIN_KNOB_SPECS[b["plugin"]][3]]
        if not cands:
            continue
        idx = rng.choice(cands)
        pl = blocks[idx]["plugin"]
        sym, slo, shi, _ = GAIN_KNOB_SPECS[pl]
        kv = _valid_knob(blocks[idx], sym)
        if kv is None:
            continue
        cur, plo, phi = kv
        slo, shi = max(slo, plo), min(shi, phi)
        kept = [b["plugin"] for i, b in enumerate(blocks) if i != idx]
        for direction in ("down", "up"):
            nv = _compute_stepped_val(cur, slo, shi, direction, rng)
            if nv is None:
                continue
            upd_b = copy.deepcopy(prev_b)
            upd_b["blocks"][idx].setdefault("params", {})[sym] = nv
            fu = build_single_dir_prompt("gain", direction, pl, sym, rng)
            cot = build_single_dir_cot("gain", direction, pl, sym, round(cur, 3), nv, False, kept, rng)
            pid = f"{split}_v76_dir_gstd_{direction}_{len(jobs):05d}_{_board_sig(upd_b)}"
            jobs.append({
                "job_kind": "dir_single",
                "bucket": "gain_std",
                "pair_id": pid,
                "split": split,
                "edit_tier": "tier1_dir_contrast",
                "style_bucket": row.get("style_bucket", "guitar_overdrive_rock"),
                "instrument_family": row.get("instrument_family", "electric guitar"),
                "generator": "v7_6_dir_contrast",
                "source_board_id": row["board_id"],
                "prompt_style": "explicit_dir_knob",
                "prev_board": prev_b,
                "upd_board": upd_b,
                "user_followup": fu,
                "cot": cot,
                "phys_check": None,
                "ops": [{"op_type": "param", "axis": f"gain_{direction}", "plugin": pl, "changes": {sym: {"from": round(cur, 3), "to": nv}}}],
                "seed": rng.randint(1, 10**9),
                "probe_meta": {
                    "kind": "dir_single",
                    "axis": "gain",
                    "direction": direction,
                    "target_plugin": pl,
                    "target_knob": sym,
                    "old_val": round(cur, 3),
                    "is_vol_amp": False,
                    "must_preserve_plugins": kept,
                },
            })
            bucket_counts["gain_std"] += 1

    # 3. Paired UP & DOWN Highs / Bass / Wet
    for axis, spec_map, bucket_key in [
        ("high", HIGH_KNOB_SPECS, "high_dir"),
        ("bass", BASS_KNOB_SPECS, "bass_dir"),
        ("wet",  WET_KNOB_SPECS,  "wet_dir"),
    ]:
        cap = int(quotas[bucket_key] * 1.75) + 30
        b_copy = list(boards)
        rng.shuffle(b_copy)
        for row in b_copy:
            if bucket_counts[bucket_key] >= cap:
                break
            prev_b = copy.deepcopy(row["target_pedalboard_json"])
            if prev_b.get("topology", "serial") != "serial":
                continue
            blocks = prev_b["blocks"]
            cands = [i for i, b in enumerate(blocks) if b["plugin"] in spec_map]
            if not cands:
                continue
            idx = rng.choice(cands)
            pl = blocks[idx]["plugin"]
            spec = spec_map[pl]
            sym, slo, shi = spec[0], spec[1], spec[2]
            kv = _valid_knob(blocks[idx], sym)
            if kv is None:
                continue
            cur, plo, phi = kv
            slo, shi = max(slo, plo), min(shi, phi)
            kept = [b["plugin"] for i, b in enumerate(blocks) if i != idx]
            for direction in ("up", "down"):
                nv = _compute_stepped_val(cur, slo, shi, direction, rng)
                if nv is None:
                    continue
                upd_b = copy.deepcopy(prev_b)
                upd_b["blocks"][idx].setdefault("params", {})[sym] = nv
                fu = build_single_dir_prompt(axis, direction, pl, sym, rng)
                cot = build_single_dir_cot(axis, direction, pl, sym, round(cur, 3), nv, False, kept, rng)
                pid = f"{split}_v76_dir_{axis}_{direction}_{len(jobs):05d}_{_board_sig(upd_b)}"
                jobs.append({
                    "job_kind": "dir_single",
                    "bucket": bucket_key,
                    "pair_id": pid,
                    "split": split,
                    "edit_tier": "tier1_dir_contrast",
                    "style_bucket": row.get("style_bucket", "guitar_overdrive_rock"),
                    "instrument_family": row.get("instrument_family", "electric guitar"),
                    "generator": "v7_6_dir_contrast",
                    "source_board_id": row["board_id"],
                    "prompt_style": "explicit_dir_knob",
                    "prev_board": prev_b,
                    "upd_board": upd_b,
                    "user_followup": fu,
                    "cot": cot,
                    "phys_check": f"{axis}_{direction}",
                    "ops": [{"op_type": "param", "axis": f"{axis}_{direction}", "plugin": pl, "changes": {sym: {"from": round(cur, 3), "to": nv}}}],
                    "seed": rng.randint(1, 10**9),
                    "probe_meta": {
                        "kind": "dir_single",
                        "axis": axis,
                        "direction": direction,
                        "target_plugin": pl,
                        "target_knob": sym,
                        "old_val": round(cur, 3),
                        "must_preserve_plugins": kept,
                    },
                })
                bucket_counts[bucket_key] += 1

    # 4. Compound 2-Axis Screenshot-#2 Family (gain_dn_high_up, gain_up_high_dn, gain_dn_wet_dn, bass_dn_high_up)
    comp_specs = [
        ("gain_dn_high_up", quotas["gain_dn_high_up"]),
        ("gain_up_high_dn", quotas["gain_up_high_dn"]),
        ("gain_dn_wet_dn",  quotas["gain_dn_wet_dn"]),
        ("bass_dn_high_up", quotas["bass_dn_high_up"]),
    ]
    for ckind, ctarget in comp_specs:
        cap = int(ctarget * 1.55) + 25
        # Put volume-named amps first for gain_dn_high_up!
        pool_rows = (vol_amp_boards + boards) if ckind == "gain_dn_high_up" else list(boards)
        if ckind != "gain_dn_high_up":
            rng.shuffle(pool_rows)
        seen_b: Set[str] = set()
        for row in pool_rows:
            if bucket_counts[ckind] >= cap:
                break
            if row["board_id"] in seen_b:
                continue
            prev_b = copy.deepcopy(row["target_pedalboard_json"])
            if prev_b.get("topology", "serial") != "serial":
                continue
            blocks = prev_b["blocks"]
            if ckind in ("gain_dn_high_up", "gain_up_high_dn"):
                d1, d2 = ("down", "up") if ckind == "gain_dn_high_up" else ("up", "down")
                g_cands = [i for i, b in enumerate(blocks) if b["plugin"] in GAIN_KNOB_SPECS]
                h_cands = [i for i, b in enumerate(blocks) if b["plugin"] in HIGH_KNOB_SPECS]
                if not g_cands or not h_cands:
                    continue
                # Prefer amp block for gain; mix 50% same-block (amp tone) and 50% cross-block (cab TOP)
                amp_g = [i for i in g_cands if blocks[i]["plugin"] in AMP_PLUGINS]
                i1 = rng.choice(amp_g or g_cands)
                same_h = [i for i in h_cands if i == i1]
                diff_h = [i for i in h_cands if i != i1]
                if same_h and diff_h:
                    i2 = rng.choice(same_h if rng.random() < 0.55 else diff_h)
                else:
                    i2 = rng.choice(same_h or diff_h)
                pl1, pl2 = blocks[i1]["plugin"], blocks[i2]["plugin"]
                k1, lo1, hi1, is_vol1 = GAIN_KNOB_SPECS[pl1]
                k2, lo2, hi2 = HIGH_KNOB_SPECS[pl2]
            elif ckind == "gain_dn_wet_dn":
                d1, d2 = "down", "down"
                g_cands = [i for i, b in enumerate(blocks) if b["plugin"] in GAIN_KNOB_SPECS]
                w_cands = [i for i, b in enumerate(blocks) if b["plugin"] in WET_KNOB_SPECS]
                if not g_cands or not w_cands:
                    continue
                i1 = rng.choice(g_cands)
                i2 = rng.choice(w_cands)
                pl1, pl2 = blocks[i1]["plugin"], blocks[i2]["plugin"]
                k1, lo1, hi1, is_vol1 = GAIN_KNOB_SPECS[pl1]
                k2, lo2, hi2, _ = WET_KNOB_SPECS[pl2]
            else:
                d1, d2 = "down", "up"
                b_cands = [i for i, b in enumerate(blocks) if b["plugin"] in BASS_KNOB_SPECS]
                h_cands = [i for i, b in enumerate(blocks) if b["plugin"] in HIGH_KNOB_SPECS]
                if not b_cands or not h_cands:
                    continue
                i1 = rng.choice(b_cands)
                i2 = rng.choice(h_cands)
                pl1, pl2 = blocks[i1]["plugin"], blocks[i2]["plugin"]
                k1, lo1, hi1 = BASS_KNOB_SPECS[pl1]
                k2, lo2, hi2 = HIGH_KNOB_SPECS[pl2]
                is_vol1 = False

            if i1 == i2 and k1 == k2:
                continue
            kv1 = _valid_knob(blocks[i1], k1)
            kv2 = _valid_knob(blocks[i2], k2)
            if kv1 is None or kv2 is None:
                continue
            c1, plo1, phi1 = kv1
            c2, plo2, phi2 = kv2
            n1 = _compute_stepped_val(c1, max(lo1, plo1), min(hi1, phi1), d1, rng)
            n2 = _compute_stepped_val(c2, max(lo2, plo2), min(hi2, phi2), d2, rng)
            if n1 is None or n2 is None:
                continue
            seen_b.add(row["board_id"])
            upd_b = copy.deepcopy(prev_b)
            upd_b["blocks"][i1].setdefault("params", {})[k1] = n1
            upd_b["blocks"][i2].setdefault("params", {})[k2] = n2
            kept = [b["plugin"] for i, b in enumerate(blocks) if i not in (i1, i2)]
            fu = build_compound_prompt(ckind, pl1, pl2, rng)
            cot = build_compound_cot(
                ckind, pl1, k1, round(c1, 3), n1, d1, is_vol1,
                pl2, k2, round(c2, 3), n2, d2, kept, rng,
            )
            pid = f"{split}_v76_cmp_{ckind}_{len(jobs):05d}_{_board_sig(upd_b)}"
            jobs.append({
                "job_kind": "dir_compound",
                "bucket": ckind,
                "pair_id": pid,
                "split": split,
                "edit_tier": "tier4_dir_compound",
                "style_bucket": row.get("style_bucket", "guitar_overdrive_rock"),
                "instrument_family": row.get("instrument_family", "electric guitar"),
                "generator": "v7_6_dir_compound",
                "source_board_id": row["board_id"],
                "prompt_style": "explicit_dir_compound",
                "prev_board": prev_b,
                "upd_board": upd_b,
                "user_followup": fu,
                "cot": cot,
                "phys_check": None,
                "ops": [
                    {"op_type": "param", "axis": f"{ckind}_1", "plugin": pl1, "changes": {k1: {"from": round(c1, 3), "to": n1}}},
                    {"op_type": "param", "axis": f"{ckind}_2", "plugin": pl2, "changes": {k2: {"from": round(c2, 3), "to": n2}}},
                ],
                "seed": rng.randint(1, 10**9),
                "probe_meta": {
                    "kind": "dir_compound",
                    "compound_kind": ckind,
                    "edits": [
                        {"plugin": pl1, "knob": k1, "dir": d1, "old_val": round(c1, 3), "is_vol_amp": is_vol1},
                        {"plugin": pl2, "knob": k2, "dir": d2, "old_val": round(c2, 3)},
                    ],
                    "must_preserve_plugins": kept,
                },
            })
            bucket_counts[ckind] += 1

    return jobs


# ==============================================================================
# 5. Main Orchestration
# ==============================================================================

def _dedup_boards(st_rows: List[Dict[str, Any]], forbidden_board_ids: Set[str]) -> List[Dict[str, Any]]:
    seen: Set[str] = set()
    out: List[Dict[str, Any]] = []
    for r in st_rows:
        bid = r.get("board_id") or ""
        if not bid or bid in forbidden_board_ids or bid in seen:
            continue
        seen.add(bid)
        out.append(r)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", default=str(ROOT / "dataset/v7_5_cond_balanced_sp_dsl"))
    ap.add_argument("--out-dir", default=str(ROOT / "dataset/v7_6_mt_recovered_sp_dsl"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261220)
    args = ap.parse_args()

    t0 = time.time()
    src = Path(args.src_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    reg = json.loads(CANON_PATH.read_text(encoding="utf-8"))
    core_knobs_list = reg.get("core_knobs") or {}
    core_knobs = {k: set(v) for k, v in core_knobs_list.items()}
    host = eng.LV2LinuxEngine(force_rebuild=False)

    # 1. Preserve ST splits & val/test MT verbatim
    for fn in [
        "train_single_turn.jsonl", "val_single_turn.jsonl", "test_single_turn.jsonl",
        "val_multi_turn.jsonl", "test_multi_turn.jsonl",
    ]:
        shutil.copy2(src / fn, out / fn)

    # Collect strictly forbidden val/test board IDs for zero leakage
    forbidden_bids: Set[str] = set()
    for fn in ["val_single_turn.jsonl", "test_single_turn.jsonl", "val_multi_turn.jsonl", "test_multi_turn.jsonl"]:
        for line in (src / fn).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            for k in ("board_id", "source_board_id"):
                if r.get(k):
                    forbidden_bids.add(str(r[k]))
    print(f"[Zero-Leakage Guard] Locked {len(forbidden_bids)} val/test board_ids.", flush=True)

    # 2. Recover ALL dropped unique base `alt_followups` from train_multi_turn.jsonl
    #    Also scrub legacy V6/V7.5 MT rows containing invalid/non-core ports (e.g. GxBoobTube.DRIVE,
    #    GxSuperFuzz.GAIN, OpenBigMuff.sustain) so packed V7.6 achieves 0 bad_param & 0 noncore!
    def _board_ports_clean(board_obj: Dict[str, Any]) -> bool:
        for b in board_obj.get("blocks", []):
            try:
                m = host.resolve(b["plugin"])
            except Exception:
                return False
            fixed = set((m.get("fixed_params") or {}).keys())
            valid = {pt["symbol"] for pt in m["ports"] if pt["kind"] == eng.PORT_CTRL_IN}
            allowed = core_knobs.get(b["plugin"])
            for k in (b.get("params") or {}):
                if k not in valid or k in fixed:
                    return False
                if allowed is not None and k not in allowed:
                    return False
        return True

    v75_mt_raw = [json.loads(l) for l in (src / "train_multi_turn.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    v75_mt = [r for r in v75_mt_raw if _board_ports_clean(r["prev_pedalboard_json"]) and _board_ports_clean(r["updated_pedalboard_json"])]
    scrubbed_legacy_mt = len(v75_mt_raw) - len(v75_mt)
    recovered_alts: List[Dict[str, Any]] = []
    seen_base_pair: Set[str] = set()
    alt_short_count = 0
    for r in v75_mt:
        pid = r["pair_id"]
        if "__cbal" in pid or pid in seen_base_pair:
            continue
        seen_base_pair.add(pid)
        main_fu = (r.get("user_followup") or "").strip()
        seen_fu = {main_fu}
        for idx, alt in enumerate(r.get("alt_followups") or [], 1):
            s = str(alt).strip()
            if not s or len(s) < 3 or s in seen_fu:
                continue
            seen_fu.add(s)
            nr = copy.deepcopy(r)
            nr["pair_id"] = f"{pid}__alt{idx}"
            nr["user_followup"] = s
            nr["alt_followups"] = []
            nr["recovered_from_alt"] = True
            recovered_alts.append(nr)
            if len(s) <= 8:
                alt_short_count += 1
    print(
        f"[Step 1/4] Clean Base V7.5 MT={len(v75_mt)} (scrubbed {scrubbed_legacy_mt} legacy bad/noncore rows) | "
        f"Recovered dropped alt_followups={len(recovered_alts)} (incl. {alt_short_count} ultra-short <=8 chars)!",
        flush=True,
    )

    # 3. Build Train Supplement A (Atomic Remove) + Supplement B (Bidirectional Direction)
    train_st = [json.loads(l) for l in (src / "train_single_turn.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    train_unique = _dedup_boards(train_st, forbidden_bids)
    print(f"[Step 2/4] Loaded {len(train_unique)} zero-leakage unique train boards for LV2 synthesis.", flush=True)

    rem_quotas = {
        "reverb": 360,
        "delay": 220,
        "drive_fuzz": 240,
        "comp_gate": 160,
        "modulation": 140,
        "eq_filter": 100,
    }
    dir_quotas = {
        "gain_vol_amp": 340,
        "gain_std": 240,
        "high_dir": 280,
        "bass_dir": 120,
        "wet_dir": 180,
        "gain_dn_high_up": 220,
        "gain_up_high_dn": 100,
        "gain_dn_wet_dn": 60,
        "bass_dn_high_up": 60,
    }

    rem_jobs = build_atomic_remove_jobs(train_unique, rem_quotas, split="train", rng=rng)
    dir_jobs = build_directional_jobs(train_unique, host, core_knobs, split="train", quotas=dir_quotas, rng=rng)
    all_train_jobs = rem_jobs + dir_jobs
    print(f"[Step 3/4] LV2-verifying {len(rem_jobs)} atomic-remove + {len(dir_jobs)} directional candidates with {args.workers} CPU workers...", flush=True)

    verified_rem_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    verified_dir_by_bucket: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(core_knobs_list,)) as pool:
        for job, res in zip(all_train_jobs, pool.map(_verify_and_finalize_job, all_train_jobs, chunksize=16)):
            if res is None:
                continue
            res.pop("probe_meta", None)
            if job["job_kind"] == "remove":
                cat = job["rem_cat"]
                if len(verified_rem_by_cat[cat]) < rem_quotas[cat]:
                    verified_rem_by_cat[cat].append(res)
            else:
                bk = job["bucket"]
                if len(verified_dir_by_bucket[bk]) < dir_quotas[bk]:
                    verified_dir_by_bucket[bk].append(res)

    supp_rem = [r for cat in rem_quotas for r in verified_rem_by_cat[cat]]
    supp_dir = [r for bk in dir_quotas for r in verified_dir_by_bucket[bk]]
    print(
        f"  Verified Atomic Remove: {len(supp_rem)} -> { {k: len(v) for k, v in verified_rem_by_cat.items()} }",
        flush=True,
    )
    print(
        f"  Verified Directional:   {len(supp_dir)} -> { {k: len(v) for k, v in verified_dir_by_bucket.items()} }",
        flush=True,
    )

    # Clear alt_followups on base rows ONLY in memory? No, keep original base rows untouched,
    # and mark recovered rows cleanly so pack_sft_dataset --include-alt-followups won't double-expand!
    merged_train_mt: List[Dict[str, Any]] = []
    for r in v75_mt:
        nr = copy.deepcopy(r)
        nr["alt_followups"] = []  # Already materialized into recovered_alts below!
        merged_train_mt.append(nr)
    merged_train_mt.extend(recovered_alts)
    merged_train_mt.extend(supp_rem)
    merged_train_mt.extend(supp_dir)

    with (out / "train_multi_turn.jsonl").open("w", encoding="utf-8") as fh:
        for r in merged_train_mt:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 4. Build Zero-Leakage Diagnostic Probe (strictly from test_single_turn.jsonl!)
    test_st = [json.loads(l) for l in (src / "test_single_turn.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    test_unique = _dedup_boards(test_st, set())
    probe_rem_q = {"reverb": 12, "delay": 6, "drive_fuzz": 6, "comp_gate": 3, "modulation": 3}
    probe_dir_q = {
        "gain_vol_amp": 12,
        "gain_std": 8,
        "high_dir": 6,
        "bass_dir": 4,
        "wet_dir": 4,
        "gain_dn_high_up": 14,
        "gain_up_high_dn": 6,
        "gain_dn_wet_dn": 4,
        "bass_dn_high_up": 4,
    }
    p_jobs = build_atomic_remove_jobs(test_unique, probe_rem_q, split="test_probe", rng=rng) + \
             build_directional_jobs(test_unique, host, core_knobs, split="test_probe", quotas=probe_dir_q, rng=rng)
    probe_rows: List[Dict[str, Any]] = []
    p_counts: Counter = Counter()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(core_knobs_list,)) as pool:
        for job, res in zip(p_jobs, pool.map(_verify_and_finalize_job, p_jobs, chunksize=8)):
            if res is None:
                continue
            key = job["rem_cat"] if job["job_kind"] == "remove" else job["bucket"]
            lim = probe_rem_q[key] if job["job_kind"] == "remove" else probe_dir_q[key]
            if p_counts[key] < lim:
                p_counts[key] += 1
                probe_rows.append(res)
    with (out / "test_if_mt_probe.jsonl").open("w", encoding="utf-8") as fh:
        for r in probe_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Summary stats & manifest
    tier_dist = Counter(r.get("edit_tier", "") for r in merged_train_mt)
    short_le8 = sum(1 for r in merged_train_mt if len((r.get("user_followup") or "").strip()) <= 8)
    buyiao_del = sum(
        1 for r in merged_train_mt
        if "不要" in (r.get("user_followup") or "")
        and len(r["updated_pedalboard_json"]["blocks"]) < len(r["prev_pedalboard_json"]["blocks"])
    )
    true_del = sum(
        1 for r in merged_train_mt
        if len(r["updated_pedalboard_json"]["blocks"]) < len(r["prev_pedalboard_json"]["blocks"])
    )
    manifest = {
        "version": "v7_6_mt_recovered_sp_dsl",
        "source_dir": str(src),
        "elapsed_s": round(time.time() - t0, 1),
        "train_st": len(train_st),
        "train_mt_total": len(merged_train_mt),
        "train_mt_breakdown": {
            "v7_5_base_and_cbal_clean": len(v75_mt),
            "scrubbed_legacy_bad_or_noncore_mt": scrubbed_legacy_mt,
            "recovered_alt_followups": len(recovered_alts),
            "supp_atomic_remove": len(supp_rem),
            "supp_directional_contrast_and_compound": len(supp_dir),
        },
        "train_mt_by_tier": dict(tier_dist),
        "train_mt_coverage": {
            "followup_len_le_8": short_le8,
            "true_plugin_deletions": true_del,
            "buyiao_plugin_deletions": buyiao_del,
        },
        "supp_remove_by_cat": {k: len(v) for k, v in verified_rem_by_cat.items()},
        "supp_dir_by_bucket": {k: len(v) for k, v in verified_dir_by_bucket.items()},
        "test_if_mt_probe_count": len(probe_rows),
        "test_if_mt_probe_breakdown": dict(p_counts),
        "zero_leakage_forbidden_board_ids": len(forbidden_bids),
    }
    (out / "v7_6_recovery_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== V7.6 MT RECOVERY COMPLETE ===", flush=True)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
