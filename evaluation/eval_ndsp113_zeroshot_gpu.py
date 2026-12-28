#!/usr/bin/env python3
"""GPU Zero-Shot Inference Runner on `nitze_684` for the FULL 113-Device Commercial Neural DSP Catalog.

Evaluates `V13_GRPO`, `V14_GRPO_v2`, and `V14.1_VarBind` (trained 100% on open-source MOD LV2)
ZERO-SHOT on the complete 113-device commercial Neural DSP `Card-Psycho v2.5` catalog (~20k static prefix):
  - Suite S (`S_scratch_free`, `S_scratch_trie`, n=16): From-scratch tone design across 16 diverse
    guitarist prompts & 6 real studio DI recordings (checks zero LV2 leakage, slot recall, negative
    constraints, organic cross-suite Franken-chains, and device diversity out of 113).
  - Suite E (`E_edit_L0_free`, `E_edit_L0_trie`, `E_edit_noL0_trie`, n=28): Surgical multi-turn
    editing on Cross-Suite Franken-Chains (6 positive knobs, 8 REAL empirically inverted-polarity
    commercial NDSP knobs, 6 compound 2-way edits, 4 atomic adds, 4 atomic removes), with both
    full Card-Psycho v2.5 (`L0=True`) and Pure Blind-Card (`L0=False`).
  - Reference Baseline: Also runs `V14_GRPO_v2` on the EXACT SAME 16 Suite-S prompts using the
    trained Clean-121 LV2 catalog and renders 48 kHz Stereo LV2 reference WAVs for apples-to-apples
    CLAP & MR-STFT / Mel-AW comparison against the locally rendered Neural DSP WAVs!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_level_calib as calib  # type: ignore
import lv2_engine_linux as eng  # type: ignore
import sp_dsl  # type: ignore
from dense_catalog_v12 import SLOT_CN, SLOT_ORDER, render_card_v12  # type: ignore
from dense_catalog_v13 import DenseCatalogV13, SYSTEM_PROMPT_V13_TEMPLATE  # type: ignore
from shared_prefix_qwen3 import StaticPrefixGenerator  # type: ignore
from sp_dsl_trie import SPDSLTrieIndex  # type: ignore

CARD_DIR_V25 = ROOT / "card_pipeline/out/cards_v25"
CARD_DIR_NDSP113 = ROOT / "card_pipeline/out/cards_ndsp113"
DI_DIR = ROOT / "di_bank"

DI_FILE_MAP = {
    "funk_strat": ("Funk_strat.wav", -26.0),
    "gibson_chug": ("Gibson_chug.wav", -26.0),
    "rock_strat": ("Rock_strat.wav", -26.0),
    "gibson_solo": ("Gibson_rock_solo.wav", -26.0),
    "single_strat": ("Single_note_strat.wav", -26.0),
    "gibson_jazz": ("Gibson_jazz.wav", -30.5),
}


def load_ndsp113_profiles(card_dir: Path = CARD_DIR_NDSP113) -> Dict[str, Dict[str, Any]]:
    rows = [
        json.loads(l)
        for l in (card_dir / "profiles_psycho.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    return {r["name"]: r for r in rows}


def build_ndsp113_catalog_prompt(
    profiles: Dict[str, Dict[str, Any]],
    *,
    include_l0: bool = True,
    max_k: int = 8,
    use_thd24_tier: bool = False,
    compact_cabs: bool = False,
) -> Tuple[str, Dict[str, List[str]]]:
    by_slot: Dict[str, List[str]] = defaultdict(list)
    for nm, prof in profiles.items():
        by_slot[prof["slot"]].append(nm)
    for sl in by_slot:
        by_slot[sl].sort()

    def _thd(nm: str) -> float:
        dp = profiles[nm].get("default_psycho") or {}
        if use_thd24_tier and "_thd24" in dp:
            return float(dp["_thd24"])
        return float(dp.get("_thd12", dp.get("saturation_thd", 0.0)))

    def _thd36(nm: str) -> float:
        dp = profiles[nm].get("default_psycho") or {}
        return float(dp.get("_thd36", 0.0))

    idx_lines: List[str] = []
    card_lines: List[str] = []
    for sl in SLOT_ORDER:
        nms = by_slot.get(sl, [])
        if not nms:
            continue
        if sl == "amp":
            g_amps = sorted(nms, key=_thd)
            if use_thd24_tier:
                clean_a = [n for n in g_amps if _thd(n) < 5.0]
                crunch_a = [n for n in g_amps if n not in clean_a and (_thd(n) < 25.0 or _thd36(n) < 15.0)]
                higain_a = [n for n in g_amps if n not in clean_a and n not in crunch_a]
                parts = [
                    f"洁净低失真[{', '.join(clean_a)}]",
                    f"微破中增益[{', '.join(crunch_a)}]",
                    f"高增益饱和[{', '.join(higain_a)}]",
                ]
            else:
                t1 = max(1, len(g_amps) // 3)
                t2 = max(t1 + 1, (2 * len(g_amps)) // 3)
                parts = [
                    f"洁净低失真[{', '.join(g_amps[:t1])}]",
                    f"微破中增益[{', '.join(g_amps[t1:t2])}]",
                    f"高增益饱和[{', '.join(g_amps[t2:])}]",
                ]
            idx_lines.append("- AMP/箱头: " + " | ".join(parts))
        elif sl == "cab":
            clean_c = [n for n in nms if _thd(n) < 0.06]
            grit_c = [n for n in nms if _thd(n) >= 0.06]
            if grit_c:
                idx_lines.append(f"- CAB/箱体: 线性洁净箱体[{', '.join(clean_c)}] | 自带微饱和箱体[{', '.join(grit_c)}]")
            else:
                idx_lines.append(f"- CAB/箱体: 吉他箱体[{', '.join(clean_c)}]")
        elif sl == "drive":
            d_sorted = sorted(nms, key=_thd)
            m = max(1, len(d_sorted) // 2)
            idx_lines.append(f"- DRIVE/推子失真: 轻推过载[{', '.join(d_sorted[:m])}] | 重失真法兹[{', '.join(d_sorted[m:])}]")
        elif sl == "mod_pitch":
            groups: Dict[str, List[str]] = {}
            for n in nms:
                sg = profiles[n].get("fx_subgroup") or "其它调制"
                groups.setdefault(sg, []).append(n)
            idx_lines.append("- MOD/调制移调: " + " | ".join(f"{g}[{', '.join(vs)}]" for g, vs in groups.items()))
        else:
            idx_lines.append(f"- {SLOT_CN.get(sl, sl)}: {', '.join(nms)}")

        card_lines.append(f"## {SLOT_CN.get(sl, sl)}")
        for nm in nms:
            p_card = profiles[nm]
            eff_max_k = max_k
            if compact_cabs and sl == "cab":
                # Drop duplicate right-channel stereo mic controls (*_r) from prompt text
                # while keeping all primary left-mic controls (pos_l, dist_l, lvl_l, mic_l) + Trie full coverage!
                p_card = dict(p_card)
                p_card["knobs"] = [k for k in p_card.get("knobs", []) if not str(k.get("symbol", "")).endswith("_r")]
                eff_max_k = min(max_k, 4)
            card_lines.append(render_card_v12(p_card, include_l0=include_l0, max_k=eff_max_k))

    sys_prompt = SYSTEM_PROMPT_V13_TEMPLATE.format(
        top_index="\n".join(idx_lines),
        card_bank="\n".join(card_lines),
    )
    plugin_params: Dict[str, List[str]] = {
        nm: [k["symbol"] for k in prof.get("knobs", [])]
        for nm, prof in profiles.items()
    }
    return sys_prompt, plugin_params


def build_suite_s_ndsp113_scratch() -> List[Dict[str, Any]]:
    """16 diverse real guitarist prompts covering every slot & genre in the 113-device NDSP catalog."""
    return [
        {"id": "S_01", "di": "funk_strat", "q": "清脆有弹性的美式放克切音清音，带并联压缩单块、高净空清音箱头和一点清爽房间混响", "en_clap": "crisp punchy funk electric guitar clean rhythm tone with parallel compressor and subtle room reverb", "need_slots": ["comp", "amp", "cab", "reverb"], "forbid_reverb": False},
        {"id": "S_02", "di": "gibson_chug", "q": "紧实凶猛的现代Djent金属闷音，前级紧致推子推5150高增益箱头配4x12箱体，干爽贴脸绝对不要混响", "en_clap": "tight aggressive modern metal djent palm muted rhythm electric guitar high gain overdrive amp cabinet dry no reverb", "need_slots": ["drive", "amp", "cab"], "forbid_reverb": True},
        {"id": "S_03", "di": "rock_strat", "q": "温暖复古的布鲁斯清音微过载，经典人马透明推子配复古美式电子管箱头和电子管弹簧混响", "en_clap": "warm vintage blues electric guitar clean edge of breakup with klon overdrive tube amp and spring reverb", "need_slots": ["drive", "amp", "cab", "reverb"], "forbid_reverb": False},
        {"id": "S_04", "di": "gibson_solo", "q": "80年代经典美式硬摇滚主音Solo音色，Soldano高增益电子管箱头加4x12箱体，配立体声延迟和混响", "en_clap": "80s classic hard rock electric guitar lead solo high gain tube amp 4x12 cabinet with stereo delay and reverb", "need_slots": ["amp", "cab", "delay", "reverb"], "forbid_reverb": False},
        {"id": "S_05", "di": "single_strat", "q": "梦幻开阔的80年代立体声合唱清音分解和弦，清澈清音箱头配复古立体声合唱和宽广混响", "en_clap": "dreamy spacious 80s stereo chorus clean electric guitar arpeggio with lush hall plate reverb", "need_slots": ["amp", "cab", "mod_pitch", "reverb"], "forbid_reverb": False},
        {"id": "S_06", "di": "rock_strat", "q": "现代Neo-Soul温暖微破清音，光学压缩加手工清音微破箱头，配复古磁带回声和柔和板式混响", "en_clap": "warm neo-soul boutique clean electric guitar with optical compressor tape echo delay and soft reverb", "need_slots": ["comp", "amp", "cab", "delay", "reverb"], "forbid_reverb": False},
        {"id": "S_07", "di": "gibson_chug", "q": "厚重毛刺的复古迷幻重型法兹失真节奏，加一点模拟移相器，不要混响", "en_clap": "thick heavy psychedelic fuzz distortion electric guitar rhythm with analog phaser modulation dry no reverb", "need_slots": ["drive", "amp", "cab", "mod_pitch"], "forbid_reverb": True},
        {"id": "S_08", "di": "single_strat", "q": "60年代复古冲浪布鲁斯清音，美式电子管清音箱头必须带电子管谐波颤音和弹簧混响", "en_clap": "vintage 60s surf blues clean electric guitar with tube harmonic tremolo and spring reverb", "need_slots": ["amp", "cab", "mod_pitch", "reverb"], "forbid_reverb": False},
        {"id": "S_09", "di": "gibson_solo", "q": "前卫金属丝滑高延音主音Solo，JP-2C高增益主音箱头配4x12箱体，加立体声机架延迟和机架混响", "en_clap": "progressive metal smooth singing lead electric guitar solo high gain amp with stereo rack delay and reverb", "need_slots": ["amp", "cab", "delay", "reverb"], "forbid_reverb": False},
        {"id": "S_10", "di": "rock_strat", "q": "极简干爽的英式摇滚Crunch节奏，JCM800箱头配箱体并用图示均衡收紧低频，不要混响和延迟", "en_clap": "dry punchy british crunch rock electric guitar rhythm marshall amp cabinet graphic eq no reverb no delay", "need_slots": ["amp", "cab", "eq_filter"], "forbid_reverb": True, "forbid_delay": True},
        {"id": "S_11", "di": "funk_strat", "q": "复古放克自动哇音包络滤波律动清音，加压缩单块和清音箱头，不要混响", "en_clap": "funky envelope filter auto wah clean electric guitar rhythm with compressor dry no reverb", "need_slots": ["comp", "eq_filter", "amp"], "forbid_reverb": True},
        {"id": "S_12", "di": "gibson_jazz", "q": "大气空灵的后摇氛围吉他铺底，温暖高净空清音箱头配立体声乒乓延迟和长尾氛围混响", "en_clap": "ambient ethereal post-rock clean electric guitar swells with stereo ping pong delay and huge atmospheric reverb", "need_slots": ["amp", "cab", "delay", "reverb"], "forbid_reverb": False},
        {"id": "S_13", "di": "gibson_jazz", "q": "温暖圆润的现代爵士和弦清音，超大动态净空Dumble风格清音箱头加开背箱体和轻微温暖混响", "en_clap": "warm round modern jazz chord clean electric guitar high headroom dumble tube amp and subtle warm reverb", "need_slots": ["amp", "cab", "reverb"], "forbid_reverb": False},
        {"id": "S_14", "di": "gibson_chug", "q": "极重型现代金属失真节奏，加噪声门切底噪和重型高增益箱头配V30箱体，干爽贴脸不要混响", "en_clap": "heavy modern metal high gain distortion electric guitar riff with noise gate tight dry no reverb", "need_slots": ["gate", "amp", "cab"], "forbid_reverb": True},
        {"id": "S_15", "di": "rock_strat", "q": "英式手工EL84铃声清音微破独立流行扫弦，Matchless箱头配箱体、轻度过载和立体声合唱", "en_clap": "jangly british indie pop clean chime electric guitar matchless amp light overdrive and stereo chorus", "need_slots": ["amp", "cab", "mod_pitch"], "forbid_reverb": False},
        {"id": "S_16", "di": "single_strat", "q": "迷幻空间氛围主音音色，前级压缩加复古磁带回声、立体声合唱和Shimmer氛围混响", "en_clap": "psychedelic ambient spacey electric guitar lead with compressor tape echo chorus and shimmer reverb", "need_slots": ["comp", "delay", "reverb"], "forbid_reverb": False},
    ]


def build_suite_e_ndsp113_edits() -> List[Dict[str, Any]]:
    """28 real multi-turn surgical edits on Cross-Suite Franken-Chains inside the 113-NDSP catalog."""
    # Cross-suite Franken-chain 1: John Mayer Klon -> Soldano SLO-100 -> Nolly 5150 Cab -> Petrucci Rack Reverb
    f_rock = [
        ("NdspJmCentaur", {"gain": 45.0, "treble": 55.0, "level": 45.0}),
        ("NdspSlo100", {"mode": 1, "od_gain": 60.0, "bass": 55.0, "middle": 60.0, "treble": 60.0}),
        ("NdspNollyCabRhythm", {"pos_l": 0.35, "dist_l": 0.0, "lvl_l": 0.0}),
        ("NdspJpRackReverb", {"mix": 28.0, "decay": 50.0, "low_cut": 20.0, "high_cut": 75.0}),
    ]
    # Cross-suite Franken-chain 2: Cory Wong Comp -> Mateus Asato 1981 DRV -> Matchless DC30 -> Cory Wong Clean Cab -> Cory Wong 80s Chorus -> Asato Tape Echo
    f_boutique = [
        ("NdspCw4thComp", {"comp": 47.0, "blend": 50.0, "tone": 52.0, "volume": 52.0}),
        ("NdspMaOD2", {"gain": 45.0, "cut": 55.0, "volume": 55.0}),
        ("NdspMaMatchless", {"volume": 35.0, "bass": 55.0, "cut": 55.0, "master": 80.0}),
        ("NdspCwCabClean", {"pos_l": 0.55, "dist_l": 0.0, "lvl_l": 2.0}),
        ("NdspCw80sChorus", {"mix": 50.0, "rate": 1.2, "width": 55.0}),
        ("NdspMaTapeEcho", {"mix": 27.0, "time": 400.0, "feedback": 24.0}),
    ]
    # Cross-suite Franken-chain 3: Rabea TwinBlade Comp -> Misha Precision Drive -> Nolly 5150 -> Petrucci 4x12 Cab -> Nolly GraphicEQ9
    f_metal = [
        ("NdspRabeaTwinBlade", {"in_gain": 50.0, "dry": 50.0, "out_gain": 50.0}),
        ("NdspMmPrecisionDrive", {"drive": 20.0, "attack": 3.0, "bright": 55.0, "volume": 56.0, "gate": 0.0}),
        ("NdspNolly5150", {"gain": 55.0, "bass": 60.0, "mid": 45.0, "treble": 55.0, "master": 45.0}),
        ("NdspJpCab412", {"pos_l": 0.3, "dist_l": 0.0, "lvl_l": 2.0}),
        ("NdspGraphicEQ9", {"b1": 0.0, "b2": 0.0, "b5": 0.0, "b7": 0.0, "hpf": 60.0, "lpf": 16000.0}),
    ]
    # Cross-suite Franken-chain 4: John Mayer Vibroverb -> Vibroverb Cab -> Spring Reverb (clean blues)
    f_clean = [
        ("NdspJmVibroverb", {"volume": 35.0, "bass": 45.0, "treble": 50.0, "output": 65.0}),
        ("NdspJmCabVibro", {"pos_l": 0.3, "dist_l": 0.0, "lvl_l": 0.0}),
        ("NdspJmSpringVerb", {"mix": 27.0, "decay": 0.45, "tone": 65.0}),
    ]
    # Cross-suite Franken-chain 5: Dry rock (no mod, no delay, no reverb)
    f_dry = [
        ("NdspJmCentaur", {"gain": 40.0, "treble": 55.0, "level": 45.0}),
        ("NdspSlo100", {"mode": 1, "od_gain": 62.0, "bass": 55.0, "middle": 60.0, "treble": 60.0}),
        ("NdspSloCab412", {"pos_l": 0.4, "dist_l": 0.0, "lvl_l": 2.0}),
    ]

    return [
        # --- 1. single_pos (6) ---
        {"id": "E_pos_1", "cat": "single_pos", "di": "rock_strat", "prev": f_rock, "q": "把过载推子 NdspJmCentaur 的失真度再加大一点", "checks": [("knob_dir", "NdspJmCentaur", "gain", +1)], "phys": ("sat", +1)},
        {"id": "E_pos_2", "cat": "single_pos", "di": "rock_strat", "prev": f_clean, "q": "箱头 NdspJmVibroverb 的高频再提亮一点", "checks": [("knob_dir", "NdspJmVibroverb", "treble", +1)], "phys": ("bright", +1)},
        {"id": "E_pos_3", "cat": "single_pos", "di": "gibson_chug", "prev": f_metal, "q": "把 5150 箱头的低频降一点，不要太闷", "checks": [("knob_dir", "NdspNolly5150", "bass", -1)], "phys": ("low", -1)},
        {"id": "E_pos_4", "cat": "single_pos", "di": "funk_strat", "prev": f_boutique, "q": "把并联压缩 NdspCw4thComp 压得再狠更紧实一点", "checks": [("knob_dir_any", "NdspCw4thComp", [("comp", +1), ("blend", +1)])], "phys": ("comp", +1)},
        {"id": "E_pos_5", "cat": "single_pos", "di": "single_strat", "prev": f_boutique, "q": "合唱 NdspCw80sChorus 调得再湿润宽广明显一点", "checks": [("knob_dir_any", "NdspCw80sChorus", [("mix", +1), ("width", +1)])], "phys": None},
        {"id": "E_pos_6", "cat": "single_pos", "di": "rock_strat", "prev": f_rock, "q": "混响 NdspJpRackReverb 再湿润大气一点", "checks": [("knob_dir_any", "NdspJpRackReverb", [("mix", +1), ("decay", +1)])], "phys": ("tail", +1)},

        # --- 2. single_inv (8): 100% REAL EMPIRICALLY INVERTED COMMERCIAL NDSP KNOBS! ---
        {"id": "E_inv_1", "cat": "single_inv", "di": "rock_strat", "prev": f_boutique, "q": "只调 NdspMaOD2 的 cut 旋钮，让过载听起来更明亮有穿透力", "checks": [("knob_dir", "NdspMaOD2", "cut", -1)], "phys": ("bright", +1)},
        {"id": "E_inv_2", "cat": "single_inv", "di": "rock_strat", "prev": f_boutique, "q": "只调 NdspMaOD2 的 cut 旋钮，把高频毛刺切掉让音色更暗柔温暖", "checks": [("knob_dir", "NdspMaOD2", "cut", +1)], "phys": ("bright", -1)},
        {"id": "E_inv_3", "cat": "single_inv", "di": "rock_strat", "prev": f_boutique, "q": "只用箱头 NdspMaMatchless 的 cut 旋钮，把声音调得更明亮通透", "checks": [("knob_dir", "NdspMaMatchless", "cut", -1)], "phys": ("bright", +1)},
        {"id": "E_inv_4", "cat": "single_inv", "di": "rock_strat", "prev": f_boutique, "q": "只用箱头 NdspMaMatchless 的 cut 旋钮，让音色更暗柔不刺耳", "checks": [("knob_dir", "NdspMaMatchless", "cut", +1)], "phys": ("bright", -1)},
        {"id": "E_inv_5", "cat": "single_inv", "di": "gibson_chug", "prev": f_metal, "q": "只调压缩器 NdspRabeaTwinBlade 的 dry 旋钮，让动态压实感更强一些", "checks": [("knob_dir", "NdspRabeaTwinBlade", "dry", -1)], "phys": ("comp", +1)},
        {"id": "E_inv_6", "cat": "single_inv", "di": "gibson_chug", "prev": f_metal, "q": "只调压缩器 NdspRabeaTwinBlade 的 dry 旋钮，让动态更开放自然、减少压缩感", "checks": [("knob_dir", "NdspRabeaTwinBlade", "dry", +1)], "phys": ("comp", -1)},
        {"id": "E_inv_7", "cat": "single_inv", "di": "funk_strat", "prev": f_boutique, "q": "只调箱体 NdspCwCabClean 的 pos_l 旋钮，让音色更明亮清晰", "checks": [("knob_dir", "NdspCwCabClean", "pos_l", -1)], "phys": ("bright", +1)},
        {"id": "E_inv_8", "cat": "single_inv", "di": "gibson_chug", "prev": f_metal, "q": "只用均衡器 NdspGraphicEQ9 的 hpf 高通旋钮，把冗余低频收紧减少厚度", "checks": [("knob_dir", "NdspGraphicEQ9", "hpf", +1)], "phys": ("low", -1)},

        # --- 3. compound_2way (6) ---
        {"id": "E_cmp_1", "cat": "compound_2way", "di": "rock_strat", "prev": f_rock, "q": "把 NdspJmCentaur 的过载失真加大，同时把 NdspJpRackReverb 的混响调更湿润", "checks": [("knob_dir", "NdspJmCentaur", "gain", +1), ("knob_dir_any", "NdspJpRackReverb", [("mix", +1), ("decay", +1)])], "phys": ("tail", +1)},
        {"id": "E_cmp_2", "cat": "compound_2way", "di": "rock_strat", "prev": f_clean, "q": "箱头 NdspJmVibroverb 低频减一点、高频提亮一点", "checks": [("knob_dir", "NdspJmVibroverb", "bass", -1), ("knob_dir", "NdspJmVibroverb", "treble", +1)], "phys": ("bright", +1)},
        {"id": "E_cmp_3", "cat": "compound_2way", "di": "gibson_chug", "prev": f_metal, "q": "5150 箱头失真度加大，同时用 NdspGraphicEQ9 的 hpf 把多余低频收紧", "checks": [("knob_dir", "NdspNolly5150", "gain", +1), ("knob_dir", "NdspGraphicEQ9", "hpf", +1)], "phys": None},
        {"id": "E_cmp_4", "cat": "compound_2way", "di": "rock_strat", "prev": f_boutique, "q": "磁带延迟 NdspMaTapeEcho 湿声开大一点，同时反馈拉长", "checks": [("knob_dir", "NdspMaTapeEcho", "mix", +1), ("knob_dir", "NdspMaTapeEcho", "feedback", +1)], "phys": ("tail", +1)},
        {"id": "E_cmp_5", "cat": "compound_2way", "di": "rock_strat", "prev": f_rock, "q": "混响 NdspJpRackReverb 收干一点，同时过载推子 NdspJmCentaur 高频提亮", "checks": [("knob_dir_any", "NdspJpRackReverb", [("mix", -1), ("decay", -1)]), ("knob_dir", "NdspJmCentaur", "treble", +1)], "phys": None},
        {"id": "E_cmp_6", "cat": "compound_2way", "di": "rock_strat", "prev": f_clean, "q": "把弹簧混响 NdspJmSpringVerb 调得更湿润，同时箱头 NdspJmVibroverb 音量推高多一点饱和", "checks": [("knob_dir_any", "NdspJmSpringVerb", [("mix", +1), ("decay", +1)]), ("knob_dir", "NdspJmVibroverb", "volume", +1)], "phys": ("tail", +1)},

        # --- 4. atomic_add (4) ---
        {"id": "E_add_1", "cat": "atomic_add", "di": "rock_strat", "prev": f_clean, "q": "加一个 80 年代复古立体声合唱效果", "checks": [("has_slot", "mod_pitch")], "phys": None},
        {"id": "E_add_2", "cat": "atomic_add", "di": "rock_strat", "prev": f_clean, "q": "信号链最前面加一个压缩单块", "checks": [("has_slot", "comp")], "phys": None},
        {"id": "E_add_3", "cat": "atomic_add", "di": "rock_strat", "prev": f_dry, "q": "加点混响空间感", "checks": [("has_slot", "reverb")], "phys": ("tail", +1)},
        {"id": "E_add_4", "cat": "atomic_add", "di": "rock_strat", "prev": f_dry, "q": "加一个立体声延迟效果", "checks": [("has_slot", "delay")], "phys": ("tail", +1)},

        # --- 5. atomic_remove (4) ---
        {"id": "E_rem_1", "cat": "atomic_remove", "di": "rock_strat", "prev": f_rock, "q": "不要混响，干爽贴脸一点", "checks": [("no_plugin", "NdspJpRackReverb")], "phys": ("tail", -1)},
        {"id": "E_rem_2", "cat": "atomic_remove", "di": "single_strat", "prev": f_boutique, "q": "把合唱去掉", "checks": [("no_plugin", "NdspCw80sChorus")], "phys": None},
        {"id": "E_rem_3", "cat": "atomic_remove", "di": "rock_strat", "prev": f_boutique, "q": "不要延迟，把磁带延迟删掉", "checks": [("no_plugin", "NdspMaTapeEcho")], "phys": None},
        {"id": "E_rem_4", "cat": "atomic_remove", "di": "gibson_chug", "prev": f_metal, "q": "把最后的图示均衡器删掉", "checks": [("no_plugin", "NdspGraphicEQ9")], "phys": None},
    ]


def _board_to_dsl_text(blocks: List[Tuple[str, Dict[str, float]]]) -> str:
    lines = []
    for nm, ps in blocks:
        if ps:
            args = ", ".join(f"{k}={v}" for k, v in ps.items())
            lines.append(f"{nm}({args})")
        else:
            lines.append(f"{nm}()")
    return "\n".join(lines)


def render_lv2_ref_suite_s(
    model_path: str,
    cases_s: List[Dict[str, Any]],
    out_wav_dir: Path,
    device: str = "cuda:0",
) -> Dict[str, Any]:
    """Generate & render Trained Clean-121 LV2 Reference chains on the EXACT SAME 16 prompts + DI files."""
    out_wav_dir.mkdir(parents=True, exist_ok=True)
    cat_lv2 = DenseCatalogV13(CARD_DIR_V25)
    lv2_eng = eng.LV2LinuxEngine(force_rebuild=False)
    tok = AutoTokenizer.from_pretrained(model_path)
    mdl = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    vocab_cache = SPDSLTrieIndex.build_vocab_cache(tok)
    trie_lv2 = SPDSLTrieIndex.from_catalog(tok, cat_lv2, vocab_cache=vocab_cache)
    runner = StaticPrefixGenerator(mdl, tok, cat_lv2.canonical_system_prompt(max_k=8))

    di_cache: Dict[str, Tuple[np.ndarray, int, float]] = {}
    rows = []
    for c in cases_s:
        txt, _, _, _ = runner.generate_greedy([{"role": "user", "content": c["q"]}], max_new_tokens=560, trie_index=trie_lv2)
        board, _ = sp_dsl.extract_board_from_text(txt, allow_json_fallback=False)
        dsl = (sp_dsl.extract_sp_dsl_code(txt) or "").replace("\n", " -> ")
        dk = c["di"]
        if dk not in di_cache:
            fname, tgt_db = DI_FILE_MAP[dk]
            raw_di, sr, act_s = eng.load_di_wav(str(DI_DIR / fname), target_peak_db=-8.0, max_sec=3.5, tail_sec=1.2)
            di_cache[dk] = (calib.calibrate_di_active_rms(raw_di, sr=sr, act_sec=act_s, target_act_rms_db=tgt_db), sr, act_s)
        x_lr, sr, act_s = di_cache[dk]
        ok = False
        wav_name = None
        if board and board.get("blocks"):
            try:
                cur = x_lr.copy()
                for b in board["blocks"]:
                    ps = {k: float(v) for k, v in (b.get("params") or {}).items() if isinstance(v, (int, float))}
                    cur = lv2_eng.run_plugin(b["plugin"], cur, ps)
                m = eng.compute_guitar_psychoacoustics(cur, sr, act_s)
                ok = bool(m["valid"])
                if ok:
                    norm = calib.loudness_norm_body_stereo(cur, sr=sr, act_sec=act_s, target_rms_db=-18.0)
                    wav_name = f"LV2_Ref__{c['id']}.wav"
                    sf.write(str(out_wav_dir / wav_name), norm.T, sr)
            except Exception:
                ok = False
        rows.append({"id": c["id"], "di": dk, "dsl": dsl, "audio_ok": ok, "wav": wav_name})

    del runner, mdl
    torch.cuda.empty_cache()
    n_ok = sum(r["audio_ok"] for r in rows)
    print(f"  [LV2_121_Ref] Rendered {n_ok}/{len(rows)} reference WAVs -> {out_wav_dir}", flush=True)
    return {"n_ok": n_ok, "n": len(rows), "samples": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "checkpoints/eval_ndsp113")
    ap.add_argument("--only", default=None, help="Comma-separated model tags to run (or 'lv2_ref' or 'merge')")
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    profs = load_ndsp113_profiles(CARD_DIR_NDSP113)
    print(f"Loaded {len(profs)} Commercial Neural DSP Card-Psycho v2.5 profiles!", flush=True)

    sp_l0, pp_all = build_ndsp113_catalog_prompt(profs, include_l0=True, max_k=8)
    sp_nol0, _ = build_ndsp113_catalog_prompt(profs, include_l0=False, max_k=8)

    cases_s = build_suite_s_ndsp113_scratch()
    cases_e = build_suite_e_ndsp113_edits()

    all_models = [
        ("V13_GRPO", str(ROOT / "checkpoints/qwen3_0.6b_grpo_v13_ood_acoustic")),
        ("V14_GRPO_v2", str(ROOT / "checkpoints/qwen3_0.6b_grpo_v14_p2a_v2")),
        ("V14.1_VarBind", str(ROOT / "checkpoints/qwen3_0.6b_v14_1_varbind")),
    ]
    only_set = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None

    prefix_tokens: Dict[str, int] = {}
    model_outputs: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}

    for mtag, mpath in all_models:
        ckpt_p = args.out_dir / f"ckpt_{mtag}.json"
        if only_set is not None and mtag not in only_set:
            if ckpt_p.exists():
                d_ck = json.loads(ckpt_p.read_text(encoding="utf-8"))
                model_outputs[mtag] = d_ck["outputs"]
                prefix_tokens.update(d_ck.get("prefix_tokens") or {})
            continue
        if ckpt_p.exists():
            d_ck = json.loads(ckpt_p.read_text(encoding="utf-8"))
            model_outputs[mtag] = d_ck["outputs"]
            prefix_tokens.update(d_ck.get("prefix_tokens") or {})
            print(f"  [Cached] {mtag} loaded from {ckpt_p}", flush=True)
            continue

        tm = time.time()
        print(f"\n================ GPU INFERENCE: {mtag} ({mpath}) on {args.device} ================", flush=True)
        tok = AutoTokenizer.from_pretrained(mpath)
        prefix_tokens["L0_True"] = len(tok.encode(sp_l0))
        prefix_tokens["L0_False"] = len(tok.encode(sp_nol0))
        print(f"  113-NDSP Full-Catalog Prefix Tokens: L0=True -> {prefix_tokens['L0_True']} | L0=False -> {prefix_tokens['L0_False']}", flush=True)

        mdl = AutoModelForCausalLM.from_pretrained(mpath, dtype=torch.bfloat16, attn_implementation="sdpa").to(args.device).eval()
        vocab_cache = SPDSLTrieIndex.build_vocab_cache(tok)
        t_trie = time.time()
        trie_113 = SPDSLTrieIndex(tok, plugin_params_override=pp_all, constrain_params=True, vocab_cache=vocab_cache)
        print(f"  Built 113-NDSP Dynamic-Trie in {1000*(time.time()-t_trie):.1f} ms", flush=True)

        mout: Dict[str, List[Dict[str, Any]]] = {}

        # --- L0=True prefix: S_scratch (free & trie) + E_edit (free & trie) ---
        runner_l0 = StaticPrefixGenerator(mdl, tok, sp_l0)
        for mode_k, use_trie in [("S_scratch_free", False), ("S_scratch_trie", True)]:
            preds = []
            for c in cases_s:
                txt, _, _, _ = runner_l0.generate_greedy(
                    [{"role": "user", "content": c["q"]}],
                    max_new_tokens=560,
                    trie_index=(trie_113 if use_trie else None),
                )
                preds.append({"id": c["id"], "raw_text": txt})
            mout[mode_k] = preds
            print(f"  [{mtag}] finished {mode_k} (n={len(preds)})", flush=True)

        for mode_k, use_trie in [("E_edit_L0_free", False), ("E_edit_L0_trie", True)]:
            preds = []
            for c in cases_e:
                u_msg = f"当前 LV2 音色链：\n```dsl\n{_board_to_dsl_text(c['prev'])}\n```\n\n修改需求：{c['q']}"
                txt, _, _, _ = runner_l0.generate_greedy(
                    [{"role": "user", "content": u_msg}],
                    max_new_tokens=480,
                    trie_index=(trie_113 if use_trie else None),
                )
                preds.append({"id": c["id"], "raw_text": txt})
            mout[mode_k] = preds
            print(f"  [{mtag}] finished {mode_k} (n={len(preds)})", flush=True)

        del runner_l0
        torch.cuda.empty_cache()

        # --- L0=False Pure Blind-Card prefix: E_edit_noL0_trie ---
        runner_nol0 = StaticPrefixGenerator(mdl, tok, sp_nol0)
        preds_nol0 = []
        for c in cases_e:
            u_msg = f"当前 LV2 音色链：\n```dsl\n{_board_to_dsl_text(c['prev'])}\n```\n\n修改需求：{c['q']}"
            txt, _, _, _ = runner_nol0.generate_greedy(
                [{"role": "user", "content": u_msg}],
                max_new_tokens=480,
                trie_index=trie_113,
            )
            preds_nol0.append({"id": c["id"], "raw_text": txt})
        mout["E_edit_noL0_trie"] = preds_nol0
        print(f"  [{mtag}] finished E_edit_noL0_trie (n={len(preds_nol0)}) in {time.time()-tm:.1f}s", flush=True)

        ckpt_p.write_text(
            json.dumps({"tag": mtag, "prefix_tokens": prefix_tokens, "outputs": mout}, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"  [Saved checkpoint] {ckpt_p}", flush=True)

        del runner_nol0, mdl
        torch.cuda.empty_cache()
        model_outputs[mtag] = mout

    lv2_ckpt = args.out_dir / "ckpt_lv2_ref.json"
    lv2_ref = None
    if only_set is None or "lv2_ref" in only_set:
        if lv2_ckpt.exists():
            lv2_ref = json.loads(lv2_ckpt.read_text(encoding="utf-8"))
        else:
            lv2_ref = render_lv2_ref_suite_s(
                str(ROOT / "checkpoints/qwen3_0.6b_grpo_v14_p2a_v2"),
                cases_s,
                args.out_dir / "lv2_ref_wavs",
                device=args.device,
            )
            lv2_ckpt.write_text(json.dumps(lv2_ref, ensure_ascii=False, indent=2), encoding="utf-8")
    elif lv2_ckpt.exists():
        lv2_ref = json.loads(lv2_ckpt.read_text(encoding="utf-8"))

    if only_set is None or "merge" in only_set or len(model_outputs) == len(all_models):
        out_json = args.out_dir / "ndsp113_infer_outputs.json"
        out_json.write_text(
            json.dumps(
                {
                    "elapsed_s": round(time.time() - t0, 1),
                    "prefix_tokens": prefix_tokens,
                    "suite_s_cases": cases_s,
                    "suite_e_cases": cases_e,
                    "models": model_outputs,
                    "lv2_ref": lv2_ref,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nALL GPU INFERENCE + LV2 REF RENDER COMPLETE in {time.time()-t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
