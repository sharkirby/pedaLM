#!/usr/bin/env python3
"""Full-Coverage Neural DSP (NDSP) Modular VST3 Slicing Engine for PedaLM.

Slices all 8 installed guitar Neural DSP VST3 suites by physical device (stompbox,
amp head, cabinet, EQ topology, post-FX unit, and global X utility) into 113
independent, mix-and-match modular blocks, keeping multi-channel/multi-mode
switches (e.g. SLO-100 Normal/Overdrive, Tealbreaker TS10/BB, Kraken EL34/6L6,
dual-speaker cab mics) as native device parameters.

Features:
  - 100% compatible with PedaLM `Device` API, `SP-Tree Line DSL` (serial & parallel),
    `SPDSLTrieIndex`, and 2-Pass `arc-probe-v2.0` / `Card-Psycho v2.5` profiling.
  - Shared `NDSPPluginPool` loads each `.vst3` binary at most once (~3-5s) and reuses
    it across slices (or spawns an extra instance only when two slices from the same
    suite are used simultaneously in a real-time chain).
  - Automatic zero-coloration isolation (`set_all_off` + target section/module on),
    deterministic `Free`/`Ms` delay timing, and `"Custom IR"` exclusion on cab mics.
  - Rich `official_name`, `hardware_model`, and `l0_desc` metadata for every block.

Usage (from pedaLM repo root using `.venv_ndsp`):
  .venv_ndsp\\Scripts\\python.exe card_pipeline\\ndsp_slice_devices.py --list
  .venv_ndsp\\Scripts\\python.exe card_pipeline\\ndsp_slice_devices.py --verify-all
  .venv_ndsp\\Scripts\\python.exe card_pipeline\\ndsp_slice_devices.py --render-dsl "NdspJmCentaur(gain=45)\nNdspSlo100(mode=1, od_gain=68)\nNdspNollyCabRhythm()\nNdspJpRackReverb(mix=30)" --in di.wav --out wet.wav
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SR = 48000
DEFAULT_NDSP_DIR = Path(
    os.environ.get("NDSP_VST3_DIR", r"C:\Program Files\Common Files\VST3\Neural DSP")
)

# ---------------------------------------------------------------------------
# Helpers for concise spec definitions
# ---------------------------------------------------------------------------

def _cab_param_map(
    l_mic_key: str,
    r_mic_key: str,
    *,
    jm_style: bool = False,
    jp_room: bool = False,
) -> Dict[str, str]:
    if jm_style:
        pm = {
            "mic_l": l_mic_key,
            "pos_l": "cab_l_mic_position",
            "dist_l": "cab_l_mic_distance",
            "lvl_l": "cab_l_mid_level",
            "mic_r": r_mic_key,
            "pos_r": "cab_r_mic_position",
            "dist_r": "cab_r_mic_distance",
            "lvl_r": "cab_r_mic_level",
            "room_on": "room_l_active",
            "room_lvl": "room_l_send",
        }
    else:
        pm = {
            "mic_l": l_mic_key,
            "pos_l": "cab_l_position",
            "dist_l": "cab_l_distance",
            "lvl_l": "cab_l_level",
            "mic_r": r_mic_key,
            "pos_r": "cab_r_position",
            "dist_r": "cab_r_distance",
            "lvl_r": "cab_r_level",
            "room_on": "room_l_active",
            "room_lvl": "room_l_level" if jp_room else "room_l_send",
        }
        if jp_room:
            pm["room_dist"] = "room_l_distance"
    return pm


# ---------------------------------------------------------------------------
# Full-Coverage Registry: 113 Physical Devices across 8 Guitar NDSP Suites
# ---------------------------------------------------------------------------

NDSP_DEVICE_SPECS: List[Dict[str, Any]] = [
    # =========================================================================
    # 1. Soldano SLO-100 X (8 devices)
    # =========================================================================
    {
        "name": "NdspSloComp",
        "bundle": "Soldano SLO-100 X.vst3",
        "group": "dynamics_eq_filter",
        "slot": "comp",
        "fx_subgroup": "",
        "official_name": "Soldano Compressor Pedal",
        "hardware_model": "Classic Guitar VCA/Optical Compressor (Slow/Fast Attack)",
        "l0_desc": "Soldano SLO-100 X 前级吉他压缩单块（支持 Slow/Fast 起音切换，适合收紧清音与延长主音延音）",
        "fixed": {"active_pre_fx_section": True, "compressor_active": True},
        "param_map": {
            "comp": "compressor_compression",
            "level": "compressor_level",
            "attack": "compressor_attack",
        },
    },
    {
        "name": "NdspSloOD1",
        "bundle": "Soldano SLO-100 X.vst3",
        "group": "stompbox_drive",
        "slot": "drive",
        "fx_subgroup": "",
        "official_name": "Soldano Overdrive-1 Pedal",
        "hardware_model": "Classic Mid-Forward Overdrive Boost (Ibanez TS / Boss SD-1 style)",
        "l0_desc": "Soldano SLO-100 X 前级过载推子 OD-1（TS/SD-1 风格中频聚焦推子，收紧低频并推动电子管箱头）",
        "fixed": {"active_pre_fx_section": True, "overdrive_1_active": True},
        "param_map": {
            "drive": "overdrive_1_drive",
            "tone": "overdrive_1_tone",
            "level": "overdrive_1_level",
        },
    },
    {
        "name": "NdspSloOD2",
        "bundle": "Soldano SLO-100 X.vst3",
        "group": "stompbox_drive",
        "slot": "drive",
        "fx_subgroup": "",
        "official_name": "Soldano Overdrive-2 Pedal",
        "hardware_model": "Fulltone OCD-style Overdrive (with HiPeak HP/LP switch)",
        "l0_desc": "Soldano SLO-100 X 前级过载单块 OD-2（Fulltone OCD 风格，带 HiPeak 中高频峰值切换，颗粒感更强）",
        "fixed": {"active_pre_fx_section": True, "overdrive_2_active": True},
        "param_map": {
            "drive": "overdrive_2_drive",
            "tone": "overdrive_2_tone",
            "level": "overdrive_2_level",
            "hipeak": "overdrive_2_hipeak",
        },
    },
    {
        "name": "NdspSloChorus",
        "bundle": "Soldano SLO-100 X.vst3",
        "group": "ambient_mod_fx",
        "slot": "mod_pitch",
        "fx_subgroup": "合唱/镶边",
        "official_name": "Soldano Chorus Pedal",
        "hardware_model": "Vintage 80s BBD Analog Chorus",
        "l0_desc": "Soldano SLO-100 X 复古 80 年代模拟 BBD 合唱单块（含 Delay 基准时间与干湿比）",
        "fixed": {"active_pre_fx_section": True, "chorus_active": True},
        "param_map": {
            "mix": "chorus_mix",
            "rate": "chorus_rate",
            "depth": "chorus_depth",
            "delay": "chorus_delay",
        },
    },
    {
        "name": "NdspSlo100",
        "bundle": "Soldano SLO-100 X.vst3",
        "group": "amp_cab_sim",
        "slot": "amp",
        "fx_subgroup": "",
        "official_name": "Soldano SLO-100 Amplifier",
        "hardware_model": "Soldano Super Lead Overdrive SLO-100 (Official Licensed)",
        "l0_desc": "官方授权 Soldano SLO-100 100W 全电子管传奇箱头（mode: 0=Normal[清音/Crunch], 1=Overdrive[标志性美式高增益主音]；crunch: 0=Clean, 1=Crunch）",
        "fixed": {"active_amp_section": True},
        "param_map": {
            "mode": "amp_mode",
            "bright": "amp_bright",
            "crunch": "amp_crunch",
            "norm_gain": "amp_preamp_normal_gain",
            "od_gain": "amp_preamp_overdrive_gain",
            "bass": "amp_bass",
            "middle": "amp_middle",
            "treble": "amp_treble",
            "norm_master": "amp_normal_master",
            "od_master": "amp_overdrive_master",
            "presence": "amp_presence",
            "depth": "amp_depth",
        },
    },
    {
        "name": "NdspSloCab412",
        "bundle": "Soldano SLO-100 X.vst3",
        "group": "amp_cab_sim",
        "slot": "cab",
        "fx_subgroup": "",
        "official_name": "Soldano 4x12 Cabinet",
        "hardware_model": "Soldano 4x12 Guitar Cabinet (6 Factory Mics)",
        "l0_desc": "Soldano SLO-100 配套 4x12 吉他箱体（双话筒自由混音：SM57/MD421/KM184/C414/R121/M160 + 位置/距离/房间混响）",
        "fixed": {"active_cab_section": True, "cab_l_active": True, "cab_r_active": True},
        "param_map": _cab_param_map("cab_l_mic_type", "cab_r_mic_type"),
    },
    {
        "name": "NdspSloDelay",
        "bundle": "Soldano SLO-100 X.vst3",
        "group": "ambient_mod_fx",
        "slot": "delay",
        "fx_subgroup": "",
        "official_name": "Soldano Delay Pedal",
        "hardware_model": "Stereo / Ping-Pong Digital Delay with Tone Filter",
        "l0_desc": "Soldano SLO-100 X 后级立体声/乒乓延迟（Free ms 模式，带 Tone 明暗控制）",
        "fixed": {"active_post_fx_section": True, "delay_active": True, "delay_sync_mode": "Free"},
        "param_map": {
            "mix": "delay_mix",
            "time": "delay_time",
            "feedback": "delay_feedback",
            "tone": "delay_tone",
            "ping_pong": "delay_ping_pong",
        },
    },
    {
        "name": "NdspSloReverb",
        "bundle": "Soldano SLO-100 X.vst3",
        "group": "ambient_mod_fx",
        "slot": "reverb",
        "fx_subgroup": "",
        "official_name": "Soldano Reverb Pedal",
        "hardware_model": "Stereo Lush Ambient Reverb",
        "l0_desc": "Soldano SLO-100 X 后级立体声混响（含 Mix、Decay 衰减与 Tone 明暗滤波）",
        "fixed": {"active_post_fx_section": True, "reverb_active": True},
        "param_map": {
            "mix": "reverb_mix",
            "decay": "reverb_decay",
            "tone": "reverb_tone",
        },
    },

    # =========================================================================
    # 2. Archetype: Cory Wong X (14 devices)
    # =========================================================================
    {
        "name": "NdspCwWah",
        "bundle": "Archetype Cory Wong X.vst3",
        "group": "dynamics_eq_filter",
        "slot": "eq_filter",
        "fx_subgroup": "哇音/包络滤波",
        "official_name": "The Wah",
        "hardware_model": "Cory Wong Custom-Voiced Wah / Auto-Wah Pedal",
        "l0_desc": "Cory Wong 定制放克扫频哇音与自动哇音（mode: 0=手动Wah, 1=Auto Wah包络触发）",
        "fixed": {"active_wah_section": True},
        "param_map": {
            "mode": "wah_mode",
            "position": "wah_position",
            "attack": "auto_wah_attack",
            "release": "auto_wah_release",
            "sens": "auto_wah_sensitivity",
        },
        "default_overrides": {"position": 50.0},
    },
    {
        "name": "NdspCwPostal",
        "bundle": "Archetype Cory Wong X.vst3",
        "group": "dynamics_eq_filter",
        "slot": "eq_filter",
        "fx_subgroup": "哇音/包络滤波",
        "official_name": "The Postal Service",
        "hardware_model": "Mu-Tron III-style Funk Envelope Filter",
        "l0_desc": "Cory Wong 放克包络滤波单块（Mu-Tron III 风格，可调截频范围、灵敏度与起音/衰减）",
        "fixed": {"active_pre_fx_section": True, "the_postal_service_active": True},
        "param_map": {
            "range": "the_postal_service_range",
            "sens": "the_postal_service_sensitivity",
            "attack": "the_postal_service_attack",
            "decay": "the_postal_service_decay",
        },
    },
    {
        "name": "NdspCw4thComp",
        "bundle": "Archetype Cory Wong X.vst3",
        "group": "dynamics_eq_filter",
        "slot": "comp",
        "fx_subgroup": "",
        "official_name": "The 4th Position Compressor",
        "hardware_model": "Wampler Ego Compressor",
        "l0_desc": "Wampler Ego 复刻放克并联压缩（带 Blend 干湿混音与 Tone 明亮度，颗粒弹跳感极佳）",
        "fixed": {"active_pre_fx_section": True, "the_4th_position_comp_active": True},
        "param_map": {
            "blend": "the_4th_position_comp_blend",
            "tone": "the_4th_position_comp_tone",
            "comp": "the_4th_position_comp_compression",
            "volume": "the_4th_position_comp_volume",
        },
    },
    {
        "name": "NdspCwTuber",
        "bundle": "Archetype Cory Wong X.vst3",
        "group": "stompbox_drive",
        "slot": "drive",
        "fx_subgroup": "",
        "official_name": "The Tuber",
        "hardware_model": "Modded Ibanez TS808 / TS9 Tube Screamer",
        "l0_desc": "魔改 Ibanez Tube Screamer 风格管式过载推子（温暖中频微破与清音激励）",
        "fixed": {"active_pre_fx_section": True, "the_tuber_active": True},
        "param_map": {
            "drive": "the_tuber_drive",
            "tone": "the_tuber_tone",
            "level": "the_tuber_level",
        },
    },
    {
        "name": "NdspCwBigRig",
        "bundle": "Archetype Cory Wong X.vst3",
        "group": "stompbox_drive",
        "slot": "drive",
        "fx_subgroup": "",
        "official_name": "The Big Rig Overdrive",
        "hardware_model": "High-Headroom Transparent/Thick Overdrive (Klon/Optimist-inspired)",
        "l0_desc": "大动态饱和过载推子（低增益透明饱满、高增益可推出粗粝微毛刺质感）",
        "fixed": {"active_pre_fx_section": True, "the_big_rig_overdrive_active": True},
        "param_map": {
            "drive": "the_big_rig_overdrive_drive",
            "tone": "the_big_rig_overdrive_tone",
            "level": "the_big_rig_overdrive_level",
        },
    },
    {
        "name": "NdspCwDiFunk",
        "bundle": "Archetype Cory Wong X.vst3",
        "group": "amp_cab_sim",
        "slot": "amp",
        "fx_subgroup": "",
        "official_name": "D.I. Funk Console",
        "hardware_model": "Vintage Analog Studio Console Channel Strip (Neve/API-style DI)",
        "l0_desc": "复古棚级模拟调音台 DI 通道条（内置压限、电子管饱和、高低通与三段可选频点均衡，专攻清脆放克直录音色）",
        "fixed": {"active_amp_section": True, "amp_type": "Funk"},
        "param_map": {
            "comp": "d_i_funk_console_comp",
            "comp_attack": "d_i_funk_console_comp_attack",
            "tube_sat": "d_i_funk_console_tube_sat",
            "hpf": "d_i_funk_console_high_pass",
            "lpf": "d_i_funk_console_low_pass",
            "lows": "d_i_funk_console_lows",
            "mids": "d_i_funk_console_mids",
            "highs": "d_i_funk_console_highs",
            "output": "d_i_funk_console_output",
        },
    },
    {
        "name": "NdspCwCleanMachine",
        "bundle": "Archetype Cory Wong X.vst3",
        "group": "amp_cab_sim",
        "slot": "amp",
        "fx_subgroup": "",
        "official_name": "The Clean Machine",
        "hardware_model": "Boutique High-Headroom Clean Amp (Fender Twin / Roland JC hybrid)",
        "l0_desc": "超高净空精品清音箱头（融合 Fender Twin 与 Roland JC 晶莹通透质感，带 Bright 开关）",
        "fixed": {"active_amp_section": True, "amp_type": "Clean"},
        "param_map": {
            "volume": "the_clean_machine_volume",
            "bright": "the_clean_machine_bright",
            "bass": "the_clean_machine_bass",
            "middle": "the_clean_machine_middle",
            "treble": "the_clean_machine_treble",
            "presence": "the_clean_machine_presence",
            "output": "the_clean_machine_output",
        },
    },
    {
        "name": "NdspCwAmpSnob",
        "bundle": "Archetype Cory Wong X.vst3",
        "group": "amp_cab_sim",
        "slot": "amp",
        "fx_subgroup": "",
        "official_name": "The Amp Snob",
        "hardware_model": "Dumble Overdrive Special (ODS) / Rare Boutique Tube Amp",
        "l0_desc": "Dumble Overdrive Special (ODS) 风格稀世手工电子管箱头（晶莹清音到顺滑微破，带 Drive 与 Bright 开关）",
        "fixed": {"active_amp_section": True, "amp_type": "Snob"},
        "param_map": {
            "volume": "the_amp_snob_volume",
            "bright": "the_amp_snob_bright",
            "drive": "the_amp_snob_drive",
            "bass": "the_amp_snob_bass",
            "middle": "the_amp_snob_middle",
            "treble": "the_amp_snob_treble",
            "master": "the_amp_snob_master",
            "presence": "the_amp_snob_presence",
            "output": "the_amp_snob_output",
        },
    },
    {
        "name": "NdspCwCabFunk",
        "bundle": "Archetype Cory Wong X.vst3",
        "group": "amp_cab_sim",
        "slot": "cab",
        "fx_subgroup": "",
        "official_name": "D.I. Funk Console Cabinet",
        "hardware_model": "Cory Wong Funk Console Custom Cab (6 Factory Mics)",
        "l0_desc": "Cory Wong Funk 通道配套清爽紧凑箱体（适合放克/清音，6 支经典棚级话筒双麦混音）",
        "fixed": {"amp_type": "Funk", "active_cab_section": True, "cab_type_unlinked": "Funk", "cab_l_active": True, "cab_r_active": True},
        "param_map": _cab_param_map("d_i_funk_console_cab_mic_l_type", "d_i_funk_console_cab_mic_r_type"),
    },
    {
        "name": "NdspCwCabClean",
        "bundle": "Archetype Cory Wong X.vst3",
        "group": "amp_cab_sim",
        "slot": "cab",
        "fx_subgroup": "",
        "official_name": "The Clean Machine Cabinet",
        "hardware_model": "Cory Wong Clean Machine 2x12 Open-Back Cab",
        "l0_desc": "Clean Machine 配套通透开背箱体（宽广晶莹高净空响应）",
        "fixed": {"amp_type": "Clean", "active_cab_section": True, "cab_type_unlinked": "Clean", "cab_l_active": True, "cab_r_active": True},
        "param_map": _cab_param_map("the_clean_machine_cab_mic_l_type", "the_clean_machine_cab_mic_r_type"),
    },
    {
        "name": "NdspCwCabSnob",
        "bundle": "Archetype Cory Wong X.vst3",
        "group": "amp_cab_sim",
        "slot": "cab",
        "fx_subgroup": "",
        "official_name": "The Amp Snob Cabinet",
        "hardware_model": "Dumble-style Boutique 2x12/4x12 Cabinet",
        "l0_desc": "Amp Snob (Dumble) 配套手工温暖中频箱体",
        "fixed": {"amp_type": "Snob", "active_cab_section": True, "cab_type_unlinked": "Snob", "cab_l_active": True, "cab_r_active": True},
        "param_map": _cab_param_map("the_amp_snob_cab_mic_l_type", "the_amp_snob_cab_mic_r_type"),
    },
    {
        "name": "NdspCw80sChorus",
        "bundle": "Archetype Cory Wong X.vst3",
        "group": "ambient_mod_fx",
        "slot": "mod_pitch",
        "fx_subgroup": "合唱/镶边",
        "official_name": "The 80s Chorus",
        "hardware_model": "80s Stereo Chorus (Roland Dimension D / Boss CE-2 style)",
        "l0_desc": "80 年代复古立体声合唱（Dimension D / CE-2 风格，可调 Mix、Rate 与左右声道 LFO 宽度）",
        "fixed": {"active_post_fx_section": True, "the_80s_chorus_active": True},
        "param_map": {
            "mix": "the_80s_chorus_mix",
            "rate": "the_80s_chorus_rate",
            "width": "the_80s_chorus_width",
        },
    },
    {
        "name": "NdspCwDelayYY",
        "bundle": "Archetype Cory Wong X.vst3",
        "group": "ambient_mod_fx",
        "slot": "delay",
        "fx_subgroup": "",
        "official_name": "Delay-y-y",
        "hardware_model": "Vintage Warm Stereo Dual Delay",
        "l0_desc": "温暖复古单/双通道立体声延迟（mode: 0=Single, 1=Dual，含高低切滤波器）",
        "fixed": {"active_post_fx_section": True, "delay_y_y_active": True, "delay_y_y_sync": "Free"},
        "param_map": {
            "mix": "delay_y_y_mix",
            "mode": "delay_y_y_mode",
            "feedback": "delay_y_y_feedback",
            "time_l": "delay_y_y_time_l",
            "time_r": "delay_y_y_time_r",
            "hpf": "delay_y_y_hpf",
            "lpf": "delay_y_y_lpf",
        },
    },
    {
        "name": "NdspCwWashVerb",
        "bundle": "Archetype Cory Wong X.vst3",
        "group": "ambient_mod_fx",
        "slot": "reverb",
        "fx_subgroup": "",
        "official_name": "The Wash Reverb",
        "hardware_model": "Ambient Shimmer / Plate Stereo Reverb",
        "l0_desc": "大气氛围立体声混响（带 Shimmer 泛音开关与高低切滤波）",
        "fixed": {"active_post_fx_section": True, "the_wash_active": True},
        "param_map": {
            "mix": "the_wash_mix",
            "shimmer": "the_wash_shimmer",
            "decay": "the_wash_decay",
            "low_cut": "the_wash_low_cut",
            "high_cut": "the_wash_high_cut",
        },
    },

    # =========================================================================
    # 3. Archetype: John Mayer X (17 devices)
    # =========================================================================
    {
        "name": "NdspJmKatana",
        "bundle": "Archetype John Mayer X.vst3",
        "group": "stompbox_drive",
        "slot": "drive",
        "fx_subgroup": "",
        "official_name": "Justa Boost",
        "hardware_model": "Keeley Katana Clean Boost",
        "l0_desc": "Keeley Katana 传奇纯净激励器复刻（boost=0 润色单线圈动态净空，boost=1 提拉进温润微过载）",
        "fixed": {"active_pre_fx_section": True, "justa_boost_active": True},
        "param_map": {
            "output": "justa_boost_output",
            "boost": "justa_boost_boost",
        },
    },
    {
        "name": "NdspJmQTron",
        "bundle": "Archetype John Mayer X.vst3",
        "group": "dynamics_eq_filter",
        "slot": "eq_filter",
        "fx_subgroup": "哇音/包络滤波",
        "official_name": "Antelope Filter",
        "hardware_model": "Electro-Harmonix Q-Tron+ Envelope Filter",
        "l0_desc": "EHX Q-Tron+ 自动哇音包络滤波复刻（sweep: 0=Down, 1=Up; response: 0=Slow, 1=Fast; range: 0=Lo, 1=Hi）",
        "fixed": {"active_pre_fx_section": True, "antelope_filter_active": True},
        "param_map": {
            "gain": "antelope_filter_gain",
            "peak": "antelope_filter_peak",
            "sweep": "antelope_filter_sweep",
            "response": "antelope_filter_response",
            "range": "antelope_filter_range",
        },
    },
    {
        "name": "NdspJmCentaur",
        "bundle": "Archetype John Mayer X.vst3",
        "group": "stompbox_drive",
        "slot": "drive",
        "fx_subgroup": "",
        "official_name": "Halfman OD",
        "hardware_model": "Klon Centaur Professional Overdrive",
        "l0_desc": "Klon Centaur 人马传奇透明过载复刻（保留拨弦瞬态、甜美中高频谐波激励）",
        "fixed": {"active_pre_fx_section": True, "halfman_od_active": True},
        "param_map": {
            "gain": "halfman_od_gain",
            "treble": "halfman_od_treble",
            "level": "halfman_od_level",
        },
    },
    {
        "name": "NdspJmTealbreaker",
        "bundle": "Archetype John Mayer X.vst3",
        "group": "stompbox_drive",
        "slot": "drive",
        "fx_subgroup": "",
        "official_name": "Tealbreaker Overdrive",
        "hardware_model": "Ibanez TS10 Tube Screamer / Marshall Bluesbreaker MkI Dual-Mode OD",
        "l0_desc": "双电路传奇布鲁斯过载单块（mode: 0=TS [Ibanez TS10 中频奶油过载], 1=BB [Marshall Bluesbreaker 透明微破]）",
        "fixed": {"active_pre_fx_section": True, "tealbreaker_active": True},
        "param_map": {
            "mode": "tealbreaker_mode",
            "gain": "tealbreaker_gain",
            "tone": "tealbreaker_tone",
            "level": "tealbreaker_level",
        },
    },
    {
        "name": "NdspJmAquaPuss",
        "bundle": "Archetype John Mayer X.vst3",
        "group": "ambient_mod_fx",
        "slot": "delay",
        "fx_subgroup": "",
        "official_name": "Millipede Delay",
        "hardware_model": "Way Huge Aqua-Puss Analog BBD Delay",
        "l0_desc": "Way Huge Aqua-Puss 复古 BBD 模拟短延迟复刻（20–290 ms 温暖拍击回声 Slapback 利器）",
        "fixed": {"active_pre_fx_section": True, "millipede_delay_active": True},
        "param_map": {
            "time": "millipede_delay_time",
            "feedback": "millipede_delay_feedback",
            "blend": "millipede_delay_blend",
        },
        "default_overrides": {"blend": 35.0, "feedback": 25.0},
    },
    {
        "name": "NdspJmSpringVerb",
        "bundle": "Archetype John Mayer X.vst3",
        "group": "ambient_mod_fx",
        "slot": "reverb",
        "fx_subgroup": "",
        "official_name": "Gravity Tank Spring Reverb",
        "hardware_model": "Victoria Reverberato / 60s Tube Spring Reverb Tank",
        "l0_desc": "Victoria Reverberato 复古外置电子管弹簧混响复刻（经典冲浪/布鲁斯湿润水滴弹簧质感）",
        "fixed": {"active_gravity_tank_section": True, "spring_reverb_active": True},
        "param_map": {
            "decay": "spring_reverb_decay",
            "tone": "spring_reverb_tone",
            "mix": "spring_reverb_mix",
        },
    },
    {
        "name": "NdspJmHarmTrem",
        "bundle": "Archetype John Mayer X.vst3",
        "group": "ambient_mod_fx",
        "slot": "mod_pitch",
        "fx_subgroup": "颤音/声像",
        "official_name": "Gravity Tank Harmonic Tremolo",
        "hardware_model": "Victoria Reverberato / 60s Brownface Fender Harmonic Tremolo",
        "l0_desc": "复古电子管谐波颤音复刻（高低频交替相位调制，丝滑迷幻 60 年代脉冲感）",
        "fixed": {"active_gravity_tank_section": True, "harmonic_tremolo_active": True, "harmonic_tremolo_sync": False},
        "param_map": {
            "intensity": "harmonic_tremolo_intensity",
            "speed": "harmonic_tremolo_speed",
        },
    },
    {
        "name": "NdspJmVibroverb",
        "bundle": "Archetype John Mayer X.vst3",
        "group": "amp_cab_sim",
        "slot": "amp",
        "fx_subgroup": "",
        "official_name": "Smooth Operator",
        "hardware_model": "1964 Fender Blackface Vibroverb",
        "l0_desc": "1964 Fender Blackface Vibroverb 复古美式清音/布鲁斯微破箱头复刻（玻璃感高频与圆润低频）",
        "fixed": {"active_amp_section": True, "amp_type": "Smooth Operator"},
        "param_map": {
            "volume": "smooth_operator_volume",
            "bright": "smooth_operator_bright",
            "bass": "smooth_operator_bass",
            "treble": "smooth_operator_treble",
            "output": "smooth_operator_output",
        },
    },
    {
        "name": "NdspJmDumbleSSS",
        "bundle": "Archetype John Mayer X.vst3",
        "group": "amp_cab_sim",
        "slot": "amp",
        "fx_subgroup": "",
        "official_name": "Headroom Hero",
        "hardware_model": "Dumble Steel String Singer #002",
        "l0_desc": "Dumble Steel String Singer #002 传奇圣杯箱头复刻（海量净空、三维立体动态，input_jack: 0=Normal, 1=FET）",
        "fixed": {"active_amp_section": True, "amp_type": "Headroom Hero"},
        "param_map": {
            "input_jack": "headroom_hero_input_jack",
            "bright": "headroom_hero_bright",
            "mid_boost": "headroom_hero_mid_boost",
            "gain": "headroom_hero_gain",
            "bass": "headroom_hero_bass",
            "middle": "headroom_hero_middle",
            "treble": "headroom_hero_treble",
            "master": "headroom_hero_master",
            "output": "headroom_hero_output",
        },
    },
    {
        "name": "NdspJmTwoRock83",
        "bundle": "Archetype John Mayer X.vst3",
        "group": "amp_cab_sim",
        "slot": "amp",
        "fx_subgroup": "",
        "official_name": "Signature 83",
        "hardware_model": "Two-Rock John Mayer Prototype #83",
        "l0_desc": "Two-Rock John Mayer 孤品原型 #83 复刻（厚实甜润中频与丝滑过载响应，eq: 0=EQ1, 1=EQ2）",
        "fixed": {"active_amp_section": True, "amp_type": "Signature 83"},
        "param_map": {
            "bright": "signature_83_bright",
            "eq_mode": "signature_83_eq",
            "gain": "signature_83_gain",
            "bass": "signature_83_bass",
            "mid": "signature_83_mid",
            "treble": "signature_83_treble",
            "master": "signature_83_master",
            "presence": "signature_83_presence",
            "output": "signature_83_output",
        },
    },
    {
        "name": "NdspJmThreeInOne",
        "bundle": "Archetype John Mayer X.vst3",
        "group": "amp_cab_sim",
        "slot": "amp",
        "fx_subgroup": "",
        "official_name": "Three-In-One Amp",
        "hardware_model": "John Mayer Trio 3-Amp Blended Rig (Vibroverb + Dumble SSS + Two-Rock #83)",
        "l0_desc": "John Mayer 经典三箱并行混合模式（可独立调节 Fender Vibroverb / Dumble SSS / Two-Rock 三台箱头配比）",
        "fixed": {"active_amp_section": True, "amp_type": "Three-In-One"},
        "param_map": {
            "gain": "three_in_one_amp_gain",
            "vibro_out": "three_in_one_amp_smooth_operator_output",
            "dumble_out": "three_in_one_amp_headroom_hero_output",
            "tworock_out": "three_in_one_amp_signature_83_output",
            "output": "three_in_one_amp_output",
        },
    },
    {
        "name": "NdspJmCabVibro",
        "bundle": "Archetype John Mayer X.vst3",
        "group": "amp_cab_sim",
        "slot": "cab",
        "fx_subgroup": "",
        "official_name": "Smooth Operator Cabinet",
        "hardware_model": "1964 Fender Vibroverb 1x15 Open-Back Cabinet (11 Studio Mics incl. U67)",
        "l0_desc": "1964 Fender Vibroverb 复古开背箱体（11 支棚级话筒含 Neumann U67 / R121 / SM57）",
        "fixed": {"amp_type": "Smooth Operator", "active_cab_section": True, "cab_type_unlinked": "Smooth Operator", "cab_l_mic_active": True, "cab_r_mic_active": True},
        "param_map": _cab_param_map("cab_smooth_operator_l_mic_type", "cab_smooth_operator_r_mic_type", jm_style=True),
    },
    {
        "name": "NdspJmCabDumble",
        "bundle": "Archetype John Mayer X.vst3",
        "group": "amp_cab_sim",
        "slot": "cab",
        "fx_subgroup": "",
        "official_name": "Headroom Hero Cabinet",
        "hardware_model": "Dumble Steel String Singer Custom Cabinet (11 Studio Mics)",
        "l0_desc": "Dumble Steel String Singer 定制大动态净空箱体（11 支棚级话筒自由混音）",
        "fixed": {"amp_type": "Headroom Hero", "active_cab_section": True, "cab_type_unlinked": "Headroom Hero", "cab_l_mic_active": True, "cab_r_mic_active": True},
        "param_map": _cab_param_map("cab_headroom_hero_l_mic_type", "cab_headroom_hero_r_mic_type", jm_style=True),
    },
    {
        "name": "NdspJmCabTwoRock",
        "bundle": "Archetype John Mayer X.vst3",
        "group": "amp_cab_sim",
        "slot": "cab",
        "fx_subgroup": "",
        "official_name": "Signature 83 Cabinet",
        "hardware_model": "Two-Rock Signature 2x12 Custom Cabinet (11 Studio Mics)",
        "l0_desc": "Two-Rock Prototype #83 配套定制箱体（饱满顺滑中低频，11 支棚级话筒）",
        "fixed": {"amp_type": "Signature 83", "active_cab_section": True, "cab_type_unlinked": "Signature 83", "cab_l_mic_active": True, "cab_r_mic_active": True},
        "param_map": _cab_param_map("cab_signature_83_l_mic_type", "cab_signature_83_r_mic_type", jm_style=True),
    },
    {
        "name": "NdspJmStudioComp",
        "bundle": "Archetype John Mayer X.vst3",
        "group": "dynamics_eq_filter",
        "slot": "comp",
        "fx_subgroup": "",
        "official_name": "Post-Cab Studio Compressor",
        "hardware_model": "Studio Post-Amp Optical/FET Compressor (2-Knob Input/Output)",
        "l0_desc": "John Mayer 棚级箱体后压缩器（两旋钮 Input/Output 经典棚级粘合动态控制）",
        "fixed": {
            "amp_type": "Smooth Operator",
            "active_eq_comp_section": True,
            "smooth_operator_compressor_active": True,
        },
        "param_map": {
            "input": "smooth_operator_compressor_input",
            "output": "smooth_operator_compressor_output",
        },
        "default_overrides": {"input": 45.0, "output": 50.0},
    },
    {
        "name": "NdspJmDreamDelay",
        "bundle": "Archetype John Mayer X.vst3",
        "group": "ambient_mod_fx",
        "slot": "delay",
        "fx_subgroup": "",
        "official_name": "Dream Delay",
        "hardware_model": "Studio Stereo / Ping-Pong Digital Delay with Hardness Control",
        "l0_desc": "棚级立体声延迟（带 Hardness 音色硬度与乒乓开关）",
        "fixed": {"active_post_fx_section": True, "dream_delay_active": True, "dream_delay_sync": "Free"},
        "param_map": {
            "mix": "dream_delay_mix",
            "time": "dream_delay_time",
            "feedback": "dream_delay_feedback",
            "hardness": "dream_delay_hardness",
            "ping_pong": "dream_delay_ping_pong",
        },
        "default_overrides": {"mix": 28.0},
    },
    {
        "name": "NdspJmStudioVerb",
        "bundle": "Archetype John Mayer X.vst3",
        "group": "ambient_mod_fx",
        "slot": "reverb",
        "fx_subgroup": "",
        "official_name": "Studio Verb",
        "hardware_model": "Studio Plate & Hall Stereo Reverb",
        "l0_desc": "John Mayer 棚级立体声混响（mode: 0=Plate板式, 1=Hall大厅，含预延迟与高低切）",
        "fixed": {"active_post_fx_section": True, "studio_verb_active": True},
        "param_map": {
            "mode": "studio_verb_mode",
            "mix": "studio_verb_mix",
            "decay": "studio_verb_decay",
            "pre_delay": "studio_verb_pre_delay",
            "low_cut": "studio_verb_low_cut",
            "high_cut": "studio_verb_high_cut",
        },
    },

    # =========================================================================
    # 4. Archetype: Mateus Asato (12 devices)
    # =========================================================================
    {
        "name": "NdspMaComp",
        "bundle": "Archetype Mateus Asato.vst3",
        "group": "dynamics_eq_filter",
        "slot": "comp",
        "fx_subgroup": "",
        "official_name": "COMP Pedal",
        "hardware_model": "Diamond Compressor (3:1 Optical Comp with Tilt EQ)",
        "l0_desc": "Diamond Compressor 3:1 光学压缩复刻（标志性 Tilt 倾斜均衡旋钮 + 干湿 Mix 并联压缩）",
        "fixed": {"active_pre_fx_section": True, "compressor_active": True},
        "param_map": {
            "comp": "compressor_comp",
            "eq": "compressor_eq",
            "volume": "compressor_volume",
            "mix": "compressor_mix",
        },
    },
    {
        "name": "NdspMaOD1",
        "bundle": "Archetype Mateus Asato.vst3",
        "group": "stompbox_drive",
        "slot": "drive",
        "fx_subgroup": "",
        "official_name": "OD1 Pedal",
        "hardware_model": "Browne Amplification Protein + Vemuram Jan Ray Hybrid Overdrive",
        "l0_desc": "Browne Protein + Vemuram Jan Ray 融合中频动态过载（带独立 Mid Boost，适合 Neo-Soul/Fusion 触弦动态）",
        "fixed": {"active_pre_fx_section": True, "drive_1_active": True},
        "param_map": {
            "gain": "drive_1_gain",
            "tone": "drive_1_tone",
            "mid_boost": "drive_1_mid_boost",
            "volume": "drive_1_volume",
        },
    },
    {
        "name": "NdspMaOD2",
        "bundle": "Archetype Mateus Asato.vst3",
        "group": "stompbox_drive",
        "slot": "drive",
        "fx_subgroup": "",
        "official_name": "OD2 Pedal",
        "hardware_model": "1981 Inventions DRV (Boutique ProCo RAT Derivative)",
        "l0_desc": "1981 Inventions DRV 复刻（改良 ProCo RAT 失真/过载，带反向 Cut 低通滤波，开阔有力）",
        "fixed": {"active_pre_fx_section": True, "drive_2_active": True},
        "param_map": {
            "gain": "drive_2_gain",
            "cut": "drive_2_cut",
            "volume": "drive_2_volume",
        },
    },
    {
        "name": "NdspMaMod",
        "bundle": "Archetype Mateus Asato.vst3",
        "group": "ambient_mod_fx",
        "slot": "mod_pitch",
        "fx_subgroup": "合唱/镶边",
        "official_name": "MOD Pedal",
        "hardware_model": "Strymon Flint Tremolo + JAM Pedals Waterfall Chorus/Vibrato",
        "l0_desc": "三合一复古调制单块（mode: 0=Tremolo颤音, 1=Chorus合唱, 2=Vibrato揉音）",
        "fixed": {"active_pre_fx_section": True, "mod_active": True},
        "param_map": {
            "mode": "mod_mode",
            "speed": "mod_speed",
            "intensity": "mod_intensity",
        },
    },
    {
        "name": "NdspMaMatchless",
        "bundle": "Archetype Mateus Asato.vst3",
        "group": "amp_cab_sim",
        "slot": "amp",
        "fx_subgroup": "",
        "official_name": "Amp 1 (Vintage Clean)",
        "hardware_model": "Matchless DC30 (Channel 2 EL84 Boutique British Amp)",
        "l0_desc": "Matchless DC30 第二通道复刻（英式 EL84 铃声般泛音清音与触弦微破，带高频 Cut 控制）",
        "fixed": {"active_amp_section": True, "amp_type": "Amp 1"},
        "param_map": {
            "volume": "amp_1_volume",
            "bass": "amp_1_bass",
            "cut": "amp_1_cut",
            "master": "amp_1_master",
            "level": "amp_1_level",
        },
    },
    {
        "name": "NdspMaLoneStar",
        "bundle": "Archetype Mateus Asato.vst3",
        "group": "amp_cab_sim",
        "slot": "amp",
        "fx_subgroup": "",
        "official_name": "Amp 2 (Modern Clean)",
        "hardware_model": "Mesa/Boogie Lone Star",
        "l0_desc": "Mesa/Boogie Lone Star 复刻（肥厚温暖大动态美式清音与微破，mode: 0=Normal, 1=Thick, 2=Thicker）",
        "fixed": {"active_amp_section": True, "amp_type": "Amp 2"},
        "param_map": {
            "mode": "amp_2_mode",
            "gain": "amp_2_gain",
            "bass": "amp_2_bass",
            "mid": "amp_2_mid",
            "treble": "amp_2_treble",
            "presence": "amp_2_presence",
            "master": "amp_2_master",
            "output": "amp_2_output",
        },
    },
    {
        "name": "NdspMaShivaLead",
        "bundle": "Archetype Mateus Asato.vst3",
        "group": "amp_cab_sim",
        "slot": "amp",
        "fx_subgroup": "",
        "official_name": "Amp 3 (Lead)",
        "hardware_model": "Bogner Shiva 20th Anniversary (Channel 2)",
        "l0_desc": "Bogner Shiva 20 周年纪念版失真通道复刻（丝滑奶油质感歌唱主音，带 Bright 与中频 Shift 开关）",
        "fixed": {"active_amp_section": True, "amp_type": "Amp 3"},
        "param_map": {
            "bright": "amp_3_bright",
            "shift": "amp_3_shift",
            "gain": "amp_3_gain",
            "bass": "amp_3_bass",
            "middle": "amp_3_middle",
            "treble": "amp_3_treble",
            "presence": "amp_3_presence",
            "master": "amp_3_master",
            "output": "amp_3_output",
        },
    },
    {
        "name": "NdspMaCabMatchless",
        "bundle": "Archetype Mateus Asato.vst3",
        "group": "amp_cab_sim",
        "slot": "cab",
        "fx_subgroup": "",
        "official_name": "Cab 1 (Matchless Cabinet)",
        "hardware_model": "Matchless 2x12 Open-Back Cabinet (10 Mics incl. U47)",
        "l0_desc": "Matchless DC30 配套英式铃声箱体（10 支经典棚级话筒含 Neumann U47）",
        "fixed": {"amp_type": "Amp 1", "active_cab_section": True, "cab_type_unlinked": "Cab 1", "cab_l_active": True, "cab_r_active": True},
        "param_map": _cab_param_map("amp_1_cab_mic_l_type", "amp_1_cab_mic_r_type"),
    },
    {
        "name": "NdspMaCabLoneStar",
        "bundle": "Archetype Mateus Asato.vst3",
        "group": "amp_cab_sim",
        "slot": "cab",
        "fx_subgroup": "",
        "official_name": "Cab 2 (Lone Star Cabinet)",
        "hardware_model": "Mesa/Boogie Lone Star 2x12 Cabinet (10 Mics incl. U47)",
        "l0_desc": "Mesa/Boogie Lone Star 配套温暖美式箱体（10 支棚级话筒）",
        "fixed": {"amp_type": "Amp 2", "active_cab_section": True, "cab_type_unlinked": "Cab 2", "cab_l_active": True, "cab_r_active": True},
        "param_map": _cab_param_map("amp_2_cab_mic_l_type", "amp_2_cab_mic_r_type"),
    },
    {
        "name": "NdspMaCabShiva",
        "bundle": "Archetype Mateus Asato.vst3",
        "group": "amp_cab_sim",
        "slot": "cab",
        "fx_subgroup": "",
        "official_name": "Cab 3 (Bogner Cabinet)",
        "hardware_model": "Bogner 4x12 Lead Cabinet (10 Mics incl. U47)",
        "l0_desc": "Bogner Shiva 配套 4x12 厚实主音箱体（10 支棚级话筒）",
        "fixed": {"amp_type": "Amp 3", "active_cab_section": True, "cab_type_unlinked": "Cab 3", "cab_l_active": True, "cab_r_active": True},
        "param_map": _cab_param_map("amp_3_cab_mic_l_type", "amp_3_cab_mic_r_type"),
    },
    {
        "name": "NdspMaTapeEcho",
        "bundle": "Archetype Mateus Asato.vst3",
        "group": "ambient_mod_fx",
        "slot": "delay",
        "fx_subgroup": "",
        "official_name": "ECHO Tape Delay Rack",
        "hardware_model": "Roland RE-201 Space Echo-inspired 3-Head Tape Delay",
        "l0_desc": "经典多磁头磁带延迟机架（mode 1..4 切换多磁头节奏组合，含磁带饱和 Tape Drive、调制与立体声宽度）",
        "fixed": {"active_post_fx_section": True, "echo_active": True, "echo_sync_mode": "Free"},
        "param_map": {
            "mix": "echo_mix",
            "mode": "echo_mode_selector",
            "time": "echo_time",
            "feedback": "echo_feedback",
            "tape_mod": "echo_tape_mod",
            "tape_drive": "echo_tape_drive",
            "bass": "echo_bass",
            "treble": "echo_treble",
            "width": "echo_width",
        },
    },
    {
        "name": "NdspMaRackVerb",
        "bundle": "Archetype Mateus Asato.vst3",
        "group": "ambient_mod_fx",
        "slot": "reverb",
        "fx_subgroup": "",
        "official_name": "REVERB Rack Unit",
        "hardware_model": "Studio Plate & Hall Rack Reverb (up to 60s Decay)",
        "l0_desc": "Mateus Asato 机架式立体声混响（mode: 0=Plate, 1=Hall，衰减可达 60 秒，含预延迟与高低切）",
        "fixed": {"active_post_fx_section": True, "reverb_active": True},
        "param_map": {
            "mode": "reverb_mode",
            "mix": "reverb_mix",
            "decay": "reverb_decay",
            "pre_delay": "reverb_pre_delay",
            "low_cut": "reverb_low_cut",
            "high_cut": "reverb_high_cut",
        },
    },

    # =========================================================================
    # 5. Archetype: Misha Mansoor X (16 devices)
    # =========================================================================
    {
        "name": "NdspMmLaser",
        "bundle": "Archetype Misha Mansoor X.vst3",
        "group": "ambient_mod_fx",
        "slot": "mod_pitch",
        "fx_subgroup": "移调/八度",
        "official_name": "LASER FX Pedal",
        "hardware_model": "Custom Creative Pitch Shifter / Ring Modulator / Envelope Pedal",
        "l0_desc": "Misha 定制实验移调与环形调制单块（含 19 个音程/环调预设、自动包络与表情踏板位置控制）",
        "fixed": {"active_special_fx_section": True, "laser_active": True},
        "param_map": {
            "mix": "laser_mix",
            "preset": "laser_preset",
            "auto": "laser_auto",
            "speed": "laser_envelope_speed",
            "sens": "laser_envelope_sensitivity",
            "pedal": "laser_expression_pedal",
        },
    },
    {
        "name": "NdspMmGlitch",
        "bundle": "Archetype Misha Mansoor X.vst3",
        "group": "ambient_mod_fx",
        "slot": "mod_pitch",
        "fx_subgroup": "其它调制",
        "official_name": "GLITCH Pedal",
        "hardware_model": "4-Mode Granular Micro-Loop & Pitch Stutter Pedal",
        "l0_desc": "四模式颗粒合成/故障切片单块（mode: 0=Sequence, 1=Pitch Delay, 2=Interfere, 3=Texturizer）",
        "fixed": {"active_special_fx_section": True, "glitch_active": True, "glitch_sync": "Tap"},
        "param_map": {
            "mode": "glitch_mode",
            "mix": "glitch_mix",
            "chaos": "glitch_chaos",
            "pitch_amt": "glitch_grain_pitch_amount",
            "pitch_pat": "glitch_pitch_pattern",
            "filter": "glitch_filter",
            "grain_len": "glitch_grain_length",
        },
    },
    {
        "name": "NdspMmHorizonComp",
        "bundle": "Archetype Misha Mansoor X.vst3",
        "group": "dynamics_eq_filter",
        "slot": "comp",
        "fx_subgroup": "",
        "official_name": "HORIZON DEVICES® COMPRESSOR",
        "hardware_model": "Horizon Devices Compressor (Official Licensed FET 8:1 / 16:1)",
        "l0_desc": "官方授权 Horizon Devices FET 吉他压缩（intensity: 0=8:1, 1=16:1，带 Detail 高频搁架与并联 Mix）",
        "fixed": {"active_pre_fx_section": True, "horizon_devices_compressor_active": True},
        "param_map": {
            "comp": "horizon_devices_compressor_comp",
            "mix": "horizon_devices_compressor_mix",
            "detail": "horizon_devices_compressor_detail",
            "intensity": "horizon_devices_compressor_intensity",
            "volume": "horizon_devices_compressor_volume",
        },
    },
    {
        "name": "NdspMmTapeEcho",
        "bundle": "Archetype Misha Mansoor X.vst3",
        "group": "ambient_mod_fx",
        "slot": "delay",
        "fx_subgroup": "",
        "official_name": "TAPE ECHO (Pre-Delay)",
        "hardware_model": "Vintage Pre-Amp Tape Echo / Lo-Fi Tape Saturator",
        "l0_desc": "复古前级磁带回声（Ms 模式，Mix 100% 配最短延迟可作 Lo-Fi 磁带饱和）",
        "fixed": {"active_pre_fx_section": True, "tape_echo_active": True, "tape_echo_sync": "Ms"},
        "param_map": {
            "mix": "tape_echo_mix",
            "time": "tape_echo_time",
            "feedback": "tape_echo_feedback",
            "mod": "tape_echo_mod",
            "tone": "tape_echo_tone",
        },
    },
    {
        "name": "NdspMmDualOctaver",
        "bundle": "Archetype Misha Mansoor X.vst3",
        "group": "ambient_mod_fx",
        "slot": "mod_pitch",
        "fx_subgroup": "移调/八度",
        "official_name": "DUAL OCTAVER",
        "hardware_model": "Precision Dual-Voice Sub & Up Octaver Pedal",
        "l0_desc": "精准追踪上下双八度单块（独立调节低八度、高八度与直通干声电平）",
        "fixed": {"active_pre_fx_section": True, "dual_octaver_active": True},
        "param_map": {
            "oct_down": "dual_octaver_oct_down_level",
            "oct_up": "dual_octaver_oct_up_level",
            "direct": "dual_octaver_direct_level",
        },
    },
    {
        "name": "NdspMmPrecisionDrive",
        "bundle": "Archetype Misha Mansoor X.vst3",
        "group": "stompbox_drive",
        "slot": "drive",
        "fx_subgroup": "",
        "official_name": "HORIZON DEVICES® PRECISION DRIVE",
        "hardware_model": "Horizon Devices Precision Drive (Official Licensed Djent Overdrive)",
        "l0_desc": "官方授权 Horizon Devices Precision Drive 现代金属推子（6 档 Attack 精准切低频收紧 Djent 颗粒，带内置门限）",
        "fixed": {"active_pre_fx_section": True, "horizon_devices_precision_drive_active": True},
        "param_map": {
            "drive": "horizon_devices_precision_drive_drive",
            "attack": "horizon_devices_precision_drive_attack",
            "bright": "horizon_devices_precision_drive_bright",
            "volume": "horizon_devices_precision_drive_volume",
            "gate": "horizon_devices_precision_drive_gate",
        },
        "default_overrides": {"gate": 0.0, "drive": 15.0},
    },
    {
        "name": "NdspMmChaosHM2",
        "bundle": "Archetype Misha Mansoor X.vst3",
        "group": "stompbox_drive",
        "slot": "drive",
        "fx_subgroup": "",
        "official_name": "CHAOS Distortion",
        "hardware_model": "Custom DIY BOSS HM-2 Swedish Chainsaw Distortion",
        "l0_desc": "Misha 定制 BOSS HM-2 瑞典死亡金属“电锯”失真单块（单旋钮干湿混音即可直出标志性凶狠电锯音色）",
        "fixed": {"active_pre_fx_section": True, "chaos_active": True},
        "param_map": {
            "mix": "chaos_mix",
        },
    },
    {
        "name": "NdspMmClean",
        "bundle": "Archetype Misha Mansoor X.vst3",
        "group": "amp_cab_sim",
        "slot": "amp",
        "fx_subgroup": "",
        "official_name": "CLEAN Amplifier (Misha)",
        "hardware_model": "Modern American High-Headroom Clean Amp (Lone Star-inspired)",
        "l0_desc": "Misha 现代美式大净空厚实清音箱头（boost: 0=Clean, 1=Drive 切换过载；voice 切换两套均衡栈）",
        "fixed": {"active_amp_section": True, "amp_type": "Clean"},
        "param_map": {
            "boost": "clean_amp_boost",
            "voice": "clean_amp_voice",
            "gain": "clean_amp_gain",
            "bass": "clean_amp_bass",
            "middle": "clean_amp_middle",
            "treble": "clean_amp_treble",
            "presence": "clean_amp_presence",
            "master": "clean_amp_master",
            "output": "clean_amp_output",
        },
    },
    {
        "name": "NdspMmRhythm",
        "bundle": "Archetype Misha Mansoor X.vst3",
        "group": "amp_cab_sim",
        "slot": "amp",
        "fx_subgroup": "",
        "official_name": "RHYTHM Amplifier (Misha)",
        "hardware_model": "Modern High-Gain Metal Hybrid Amp (5150 / Invective / Granophyre-inspired)",
        "l0_desc": "Misha 现代前卫金属/Djent 节奏高增益箱头（极紧致低频打击感，voice 切换双均衡声色）",
        "fixed": {"active_amp_section": True, "amp_type": "Rhythm"},
        "param_map": {
            "voice": "rhythm_amp_voice",
            "gain": "rhythm_amp_gain",
            "bass": "rhythm_amp_bass",
            "middle": "rhythm_amp_middle",
            "treble": "rhythm_amp_treble",
            "presence": "rhythm_amp_presence",
            "master": "rhythm_amp_master",
            "output": "rhythm_amp_output",
        },
    },
    {
        "name": "NdspMmLead",
        "bundle": "Archetype Misha Mansoor X.vst3",
        "group": "amp_cab_sim",
        "slot": "amp",
        "fx_subgroup": "",
        "official_name": "LEAD Amplifier (Misha)",
        "hardware_model": "Custom-Modded British High-Gain Lead Amp",
        "l0_desc": "魔改英式高增益主音箱头（绵密连奏延音、高动态清脆咬合，voice 增强中高频颗粒）",
        "fixed": {"active_amp_section": True, "amp_type": "Lead"},
        "param_map": {
            "voice": "lead_amp_voice",
            "gain": "lead_amp_gain",
            "bass": "lead_amp_bass",
            "mid": "lead_amp_mid",
            "treble": "lead_amp_treble",
            "presence": "lead_amp_presence",
            "master": "lead_amp_master",
            "output": "lead_amp_output",
        },
    },
    {
        "name": "NdspMmCabClean",
        "bundle": "Archetype Misha Mansoor X.vst3",
        "group": "amp_cab_sim",
        "slot": "cab",
        "fx_subgroup": "",
        "official_name": "Misha Clean Cabinet",
        "hardware_model": "Misha Mansoor Custom Clean Cabinet (7 Factory Mics)",
        "l0_desc": "Misha Mansoor 配套清音箱体（含 SM57 偏轴等 7 支话筒双麦混音）",
        "fixed": {"amp_type": "Clean", "active_cab_section": True, "cab_type_unlinked": "Clean", "cab_l_active": True, "cab_r_active": True},
        "param_map": _cab_param_map("cab_mic_l_type", "cab_mic_r_type"),
    },
    {
        "name": "NdspMmCabRhythm",
        "bundle": "Archetype Misha Mansoor X.vst3",
        "group": "amp_cab_sim",
        "slot": "cab",
        "fx_subgroup": "",
        "official_name": "Misha Rhythm 4x12 Cabinet",
        "hardware_model": "Misha Mansoor Tight Modern Metal 4x12 Cabinet",
        "l0_desc": "Misha Mansoor 现代重型金属紧致低频 4x12 节奏箱体",
        "fixed": {"amp_type": "Rhythm", "active_cab_section": True, "cab_type_unlinked": "Rhythm", "cab_l_active": True, "cab_r_active": True},
        "param_map": _cab_param_map("cab_mic_l_type", "cab_mic_r_type"),
    },
    {
        "name": "NdspMmCabLead",
        "bundle": "Archetype Misha Mansoor X.vst3",
        "group": "amp_cab_sim",
        "slot": "cab",
        "fx_subgroup": "",
        "official_name": "Misha Lead 4x12 Cabinet",
        "hardware_model": "Misha Mansoor Singing Lead 4x12 Cabinet",
        "l0_desc": "Misha Mansoor 顺滑中频主音 4x12 箱体",
        "fixed": {"amp_type": "Lead", "active_cab_section": True, "cab_type_unlinked": "Lead", "cab_l_active": True, "cab_r_active": True},
        "param_map": _cab_param_map("cab_mic_l_type", "cab_mic_r_type"),
    },
    {
        "name": "NdspMmModulator",
        "bundle": "Archetype Misha Mansoor X.vst3",
        "group": "ambient_mod_fx",
        "slot": "mod_pitch",
        "fx_subgroup": "合唱/镶边",
        "official_name": "MODULATOR Pedal",
        "hardware_model": "TC Electronic SCF-inspired Chorus / Flanger with Expression & Auto LFO",
        "l0_desc": "TC Electronic SCF 风格立体声合唱/镶边（mode: 0=Chorus, 1=Flanger，支持手动表情与随机自动扫频）",
        "fixed": {"active_post_fx_section": True, "modulator_active": True},
        "param_map": {
            "mode": "modulator_mode",
            "auto": "modulator_auto",
            "pedal": "modulator_expression_pedal",
            "mix_toe": "modulator_expression_mix_toe",
            "depth_toe": "modulator_expression_depth_toe",
            "rate_toe": "modulator_expression_rate_toe",
        },
    },
    {
        "name": "NdspMmStereoDelay",
        "bundle": "Archetype Misha Mansoor X.vst3",
        "group": "ambient_mod_fx",
        "slot": "delay",
        "fx_subgroup": "",
        "official_name": "STEREO DELAY",
        "hardware_model": "TC Electronic 2290-inspired Studio Dynamic Stereo Delay",
        "l0_desc": "TC Electronic 2290 风格棚级立体声延迟（带 Ducker 闪避与 Stereo/Inv.Phase/PingPong 模式）",
        "fixed": {"active_post_fx_section": True, "stereo_delay_active": True, "stereo_delay_sync": "FREE"},
        "param_map": {
            "mode": "stereo_delay_mode",
            "mix": "stereo_delay_mix",
            "time": "stereo_delay_time",
            "feedback": "stereo_delay_feedback",
            "mod": "stereo_delay_mod",
            "ducker": "stereo_delay_ducker",
            "low_cut": "stereo_delay_low_cut",
            "high_cut": "stereo_delay_high_cut",
        },
    },
    {
        "name": "NdspMmReverb",
        "bundle": "Archetype Misha Mansoor X.vst3",
        "group": "ambient_mod_fx",
        "slot": "reverb",
        "fx_subgroup": "",
        "official_name": "REVERB Pedal (Misha)",
        "hardware_model": "Vintage Downsampled Boutique Reverb + Shimmer",
        "l0_desc": "复古降采样温暖硬件质感混响（支持 Shimmer 泛音开关、Pre-Delay 与高低切）",
        "fixed": {"active_post_fx_section": True, "reverb_active": True},
        "param_map": {
            "mix": "reverb_mix",
            "decay": "reverb_decay",
            "pre_delay": "reverb_pre_delay",
            "shimmer": "reverb_shimmer",
            "low_cut": "reverb_low_cut",
            "high_cut": "reverb_high_cut",
        },
    },

    # =========================================================================
    # 6. Archetype: Nolly X (14 devices)
    # =========================================================================
    {
        "name": "NdspNollyComp",
        "bundle": "Archetype Nolly X.vst3",
        "group": "dynamics_eq_filter",
        "slot": "comp",
        "fx_subgroup": "",
        "official_name": "Nolly Compressor Pedal",
        "hardware_model": "Solid-State Studio Guitar Compressor (Smooth / Snappy Attack)",
        "l0_desc": "Nolly 前级固态吉他压缩单块（attack: 0=Smooth柔和, 1=Snappy强瞬态打击感）",
        "fixed": {"active_pre_fx_section": True, "compressor_active": True},
        "param_map": {
            "comp": "compressor_compression",
            "level": "compressor_level",
            "attack": "compressor_attack",
        },
    },
    {
        "name": "NdspNollyOD1",
        "bundle": "Archetype Nolly X.vst3",
        "group": "stompbox_drive",
        "slot": "drive",
        "fx_subgroup": "",
        "official_name": "Nolly Overdrive-1 Pedal",
        "hardware_model": "Modded Maxon OD808 / Tube Screamer Boost (with Bright Switch)",
        "l0_desc": "Nolly 魔改 Maxon OD808 风格推子（带 Bright 高频激励开关，收紧 5150/JCM800 低频利器）",
        "fixed": {"active_pre_fx_section": True, "overdrive_1_active": True},
        "param_map": {
            "drive": "overdrive_1_drive",
            "tone": "overdrive_1_tone",
            "level": "overdrive_1_level",
            "bright": "overdrive_1_bright",
        },
    },
    {
        "name": "NdspNollyPreDelay",
        "bundle": "Archetype Nolly X.vst3",
        "group": "ambient_mod_fx",
        "slot": "delay",
        "fx_subgroup": "",
        "official_name": "Nolly Delay-1 (Pre-Amp)",
        "hardware_model": "Vintage Pre-Amp Stompbox Delay",
        "l0_desc": "箱头前级单块延迟（50–1000 ms，进箱头失真产生粗粝复古回声纹理）",
        "fixed": {"active_pre_fx_section": True, "delay_1_active": True, "delay_1_sync": "Ms"},
        "param_map": {
            "mix": "delay_1_mix",
            "time": "delay_1_time",
            "feedback": "delay_1_feedback",
            "tone": "delay_1_tone",
        },
    },
    {
        "name": "NdspNollyOD2",
        "bundle": "Archetype Nolly X.vst3",
        "group": "stompbox_drive",
        "slot": "drive",
        "fx_subgroup": "",
        "official_name": "Nolly Overdrive-2 Pedal",
        "hardware_model": "Paul Cochrane Timmy / 2-Band EQ Transparent Overdrive",
        "l0_desc": "独立低/高频两段均衡透明过载推子（Timmy 架构，不压扁原琴频段）",
        "fixed": {"active_pre_fx_section": True, "overdrive_2_active": True},
        "param_map": {
            "gain": "overdrive_2_gain",
            "bass": "overdrive_2_bass",
            "treble": "overdrive_2_treble",
            "level": "overdrive_2_level",
        },
    },
    {
        "name": "NdspNollyShivaClean",
        "bundle": "Archetype Nolly X.vst3",
        "group": "amp_cab_sim",
        "slot": "amp",
        "fx_subgroup": "",
        "official_name": "Nolly Clean Amplifier",
        "hardware_model": "Custom-Modded Bogner Shiva (Clean Channel)",
        "l0_desc": "Nolly 私人魔改 Bogner Shiva 清音通道箱头（立体温暖饱满的精品电子管清音，带 Bright）",
        "fixed": {"active_amp_section": True, "amp_type": "Clean"},
        "param_map": {
            "bright": "clean_amp_bright",
            "gain": "clean_amp_gain",
            "bass": "clean_amp_bass",
            "middle": "clean_amp_middle",
            "treble": "clean_amp_treble",
            "master": "clean_amp_master",
            "output": "clean_amp_output",
        },
    },
    {
        "name": "NdspNollyJCM800",
        "bundle": "Archetype Nolly X.vst3",
        "group": "amp_cab_sim",
        "slot": "amp",
        "fx_subgroup": "",
        "official_name": "Nolly Crunch Amplifier",
        "hardware_model": "Custom-Modded Marshall JCM800 2203",
        "l0_desc": "Nolly 魔改 Marshall JCM800 2203 经典英式摇滚 Crunch 箱头（新增后级 Depth 与 Bright，紧致冲击力强）",
        "fixed": {"active_amp_section": True, "amp_type": "Crunch"},
        "param_map": {
            "bright": "crunch_amp_bright",
            "gain": "crunch_amp_gain",
            "bass": "crunch_amp_bass",
            "mid": "crunch_amp_mid",
            "treble": "crunch_amp_treble",
            "presence": "crunch_amp_presence",
            "depth": "crunch_amp_depth",
            "master": "crunch_amp_master",
            "output": "crunch_amp_output",
        },
    },
    {
        "name": "NdspNolly5150",
        "bundle": "Archetype Nolly X.vst3",
        "group": "amp_cab_sim",
        "slot": "amp",
        "fx_subgroup": "",
        "official_name": "Nolly Rhythm Amplifier",
        "hardware_model": "Custom-Modded Block-Letter Peavey 5150",
        "l0_desc": "Nolly 私人魔改 Block-Letter Peavey 5150 传奇现代金属节奏箱头（凶狠紧致、带 Resonance 低频谐振）",
        "fixed": {"active_amp_section": True, "amp_type": "Rhythm"},
        "param_map": {
            "gain": "rhythm_amp_gain",
            "bass": "rhythm_amp_bass",
            "mid": "rhythm_amp_mid",
            "treble": "rhythm_amp_treble",
            "resonance": "rhythm_amp_resonance",
            "presence": "rhythm_amp_presence",
            "master": "rhythm_amp_master",
            "output": "rhythm_amp_output",
        },
    },
    {
        "name": "NdspNollyVictoryLead",
        "bundle": "Archetype Nolly X.vst3",
        "group": "amp_cab_sim",
        "slot": "amp",
        "fx_subgroup": "",
        "official_name": "Nolly Lead Amplifier",
        "hardware_model": "Heavily Modded Victory V30 / Kraken High-Gain Lead Amp",
        "l0_desc": "Nolly 深度魔改 Victory V30/Kraken 风格高增益主音箱头（饱和度极高、连奏顺滑穿透力强）",
        "fixed": {"active_amp_section": True, "amp_type": "Lead"},
        "param_map": {
            "gain": "lead_amp_gain",
            "bass": "lead_amp_bass",
            "middle": "lead_amp_middle",
            "treble": "lead_amp_treble",
            "master": "lead_amp_master",
            "output": "lead_amp_output",
        },
    },
    {
        "name": "NdspNollyCabClean",
        "bundle": "Archetype Nolly X.vst3",
        "group": "amp_cab_sim",
        "slot": "cab",
        "fx_subgroup": "",
        "official_name": "Nolly Clean Cabinet (Dual-Speaker)",
        "hardware_model": "Bogner-matched Clean Cab (2 Speakers x 6 Factory Mics)",
        "l0_desc": "Nolly 清音配套箱体（mic_l/mic_r 0..5 为喇叭 A 的 6 支麦，6..11 为 X 版新增喇叭 B 的 6 支麦）",
        "fixed": {"amp_type": "Clean", "active_cab_section": True, "cab_type_unlinked": "Clean", "cab_l_active": True, "cab_r_active": True},
        "param_map": _cab_param_map("clean_amp_cab_mic_l_type", "clean_amp_cab_mic_r_type"),
    },
    {
        "name": "NdspNollyCabCrunch",
        "bundle": "Archetype Nolly X.vst3",
        "group": "amp_cab_sim",
        "slot": "cab",
        "fx_subgroup": "",
        "official_name": "Nolly Crunch 4x12 Cabinet (Dual-Speaker)",
        "hardware_model": "Marshall JCM800-matched 4x12 Cab (2 Speakers x 6 Mics)",
        "l0_desc": "Nolly 英式 Crunch 4x12 箱体（内置双喇叭型号 × 6 支话筒共 12 档可调）",
        "fixed": {"amp_type": "Crunch", "active_cab_section": True, "cab_type_unlinked": "Crunch", "cab_l_active": True, "cab_r_active": True},
        "param_map": _cab_param_map("crunch_amp_cab_mic_l_type", "crunch_amp_cab_mic_r_type"),
    },
    {
        "name": "NdspNollyCabRhythm",
        "bundle": "Archetype Nolly X.vst3",
        "group": "amp_cab_sim",
        "slot": "cab",
        "fx_subgroup": "",
        "official_name": "Nolly Rhythm 4x12 Cabinet (Dual-Speaker)",
        "hardware_model": "Modern Metal V30 4x12 Cab (2 Speakers x 6 Mics)",
        "l0_desc": "Nolly 现代金属标杆 4x12 节奏箱体（内置双喇叭型号 × 6 支话筒共 12 档可调）",
        "fixed": {"amp_type": "Rhythm", "active_cab_section": True, "cab_type_unlinked": "Rhythm", "cab_l_active": True, "cab_r_active": True},
        "param_map": _cab_param_map("rhythm_amp_cab_mic_l_type", "rhythm_amp_cab_mic_r_type"),
    },
    {
        "name": "NdspNollyCabLead",
        "bundle": "Archetype Nolly X.vst3",
        "group": "amp_cab_sim",
        "slot": "cab",
        "fx_subgroup": "",
        "official_name": "Nolly Lead 4x12 Cabinet (Dual-Speaker)",
        "hardware_model": "Victory-matched Lead 4x12 Cab (2 Speakers x 6 Mics)",
        "l0_desc": "Nolly 主音 4x12 箱体（内置双喇叭型号 × 6 支话筒共 12 档可调）",
        "fixed": {"amp_type": "Lead", "active_cab_section": True, "cab_type_unlinked": "Lead", "cab_l_active": True, "cab_r_active": True},
        "param_map": _cab_param_map("lead_amp_cab_mic_l_type", "lead_amp_cab_mic_r_type"),
    },
    {
        "name": "NdspNollyPostDelay",
        "bundle": "Archetype Nolly X.vst3",
        "group": "ambient_mod_fx",
        "slot": "delay",
        "fx_subgroup": "",
        "official_name": "Nolly Delay-2 (Post Stereo)",
        "hardware_model": "Stereo Ping-Pong Modulated Digital Delay",
        "l0_desc": "Nolly 后级立体声调制延迟（含乒乓开关、高低切与调制深度）",
        "fixed": {"active_post_fx_section": True, "delay_2_active": True, "delay_2_sync": "Free"},
        "param_map": {
            "mix": "delay_2_mix",
            "time": "delay_2_time",
            "feedback": "delay_2_feedback",
            "mod": "delay_2_mod",
            "low_cut": "delay_2_low_cut",
            "high_cut": "delay_2_high_cut",
            "ping_pong": "delay_2_ping_pong",
        },
    },
    {
        "name": "NdspNollyReverb",
        "bundle": "Archetype Nolly X.vst3",
        "group": "ambient_mod_fx",
        "slot": "reverb",
        "fx_subgroup": "",
        "official_name": "Nolly Reverb Pedal",
        "hardware_model": "Stereo Ambient Guitar Reverb (1.0–8.5s Decay)",
        "l0_desc": "Nolly 后级立体声混响（1.0–8.5 秒自然衰减与高低切）",
        "fixed": {"active_post_fx_section": True, "reverb_active": True},
        "param_map": {
            "mix": "reverb_mix",
            "decay": "reverb_decay",
            "low_cut": "reverb_low_cut",
            "high_cut": "reverb_high_cut",
        },
    },

    # =========================================================================
    # 7. Archetype: Petrucci X (14 devices)
    # =========================================================================
    {
        "name": "NdspJpWah",
        "bundle": "Archetype Petrucci X.vst3",
        "group": "dynamics_eq_filter",
        "slot": "eq_filter",
        "fx_subgroup": "哇音/包络滤波",
        "official_name": "Petrucci Wah Pedal",
        "hardware_model": "Dunlop JP95 John Petrucci Signature Cry Baby Wah",
        "l0_desc": "Dunlop JP95 John Petrucci 签名款 Cry Baby 哇音复刻（可定格作半哇音中频染色）",
        "fixed": {"active_wah_comp_section": True, "wah_active": True},
        "param_map": {"position": "wah_position"},
        "default_overrides": {"position": 50.0},
    },
    {
        "name": "NdspJpComp",
        "bundle": "Archetype Petrucci X.vst3",
        "group": "dynamics_eq_filter",
        "slot": "comp",
        "fx_subgroup": "",
        "official_name": "Petrucci Compressor Pedal",
        "hardware_model": "Studio-Grade Solid-State Guitar Compressor",
        "l0_desc": "Petrucci 前级固态透明压缩单块（2 旋钮 Comp + Level）",
        "fixed": {"active_wah_comp_section": True, "compressor_active": True},
        "param_map": {"comp": "compressor_compression", "level": "compressor_level"},
    },
    {
        "name": "NdspJpOD",
        "bundle": "Archetype Petrucci X.vst3",
        "group": "stompbox_drive",
        "slot": "drive",
        "fx_subgroup": "",
        "official_name": "Petrucci Overdrive Pedal",
        "hardware_model": "Mesa/Boogie Grid Slammer-style Overdrive Boost",
        "l0_desc": "Mesa Grid Slammer 风格过载推子（收紧低频并赋予高增益箱头顺滑主音穿透力）",
        "fixed": {"active_pre_fx_section": True, "overdrive_active": True},
        "param_map": {"drive": "overdrive_drive", "tone": "overdrive_tone", "level": "overdrive_level"},
    },
    {
        "name": "NdspJpPhaser",
        "bundle": "Archetype Petrucci X.vst3",
        "group": "ambient_mod_fx",
        "slot": "mod_pitch",
        "fx_subgroup": "移相",
        "official_name": "Petrucci Phaser Pedal",
        "hardware_model": "Vintage Analog Phaser / Uni-Vibe (Phase & Vibe Modes)",
        "l0_desc": "复古移相与 Uni-Vibe 二合一单块（mode: 0=Phaser移相, 1=Vibe电子管摇摆调制）",
        "fixed": {"active_pre_fx_section": True, "phaser_active": True},
        "param_map": {"mode": "phaser_mode", "rate": "phaser_rate"},
    },
    {
        "name": "NdspJpPreChorus",
        "bundle": "Archetype Petrucci X.vst3",
        "group": "ambient_mod_fx",
        "slot": "mod_pitch",
        "fx_subgroup": "合唱/镶边",
        "official_name": "Petrucci Pre-Chorus Pedal",
        "hardware_model": "TC Electronic Dreamscape / Classic Analog Stomp Chorus",
        "l0_desc": "Petrucci 前级单块合唱（mode: 0=Normal经典合唱, 1=Tri三重立体声合唱）",
        "fixed": {"active_pre_fx_section": True, "chorus_active": True},
        "param_map": {
            "mode": "chorus_mode",
            "rate": "chorus_rate",
            "depth": "chorus_depth",
            "level": "chorus_level",
        },
    },
    {
        "name": "NdspJpFlanger",
        "bundle": "Archetype Petrucci X.vst3",
        "group": "ambient_mod_fx",
        "slot": "mod_pitch",
        "fx_subgroup": "合唱/镶边",
        "official_name": "Petrucci Flanger Pedal",
        "hardware_model": "Classic Analog Jet Flanger Stompbox",
        "l0_desc": "经典金属/前卫摇滚喷气式镶边单块（Rate/Depth/Range/Feedback 全参可调）",
        "fixed": {"active_pre_fx_section": True, "flanger_active": True},
        "param_map": {
            "rate": "flanger_rate",
            "depth": "flanger_depth",
            "range": "flanger_range",
            "feedback": "flanger_feedback",
        },
    },
    {
        "name": "NdspJpPiezo",
        "bundle": "Archetype Petrucci X.vst3",
        "group": "amp_cab_sim",
        "slot": "amp",
        "fx_subgroup": "",
        "official_name": "Petrucci Piezo Amplifier",
        "hardware_model": "Music Man JP Piezo Acoustic Guitar Preamp Simulator",
        "l0_desc": "原声木吉他压电拾音器共鸣前级模拟（Body 琴体共鸣 + Air 空气感，无需挂箱体即可出木吉他晶莹清音）",
        "fixed": {"active_amp_section": True, "amp_type": "Piezo"},
        "param_map": {
            "body": "piezo_amp_body",
            "air": "piezo_amp_air",
            "bass": "piezo_amp_bass",
            "middle": "piezo_amp_middle",
            "treble": "piezo_amp_treble",
            "presence": "piezo_amp_presence",
            "output": "piezo_amp_output",
        },
    },
    {
        "name": "NdspJp2cClean",
        "bundle": "Archetype Petrucci X.vst3",
        "group": "amp_cab_sim",
        "slot": "amp",
        "fx_subgroup": "",
        "official_name": "Petrucci Clean Amplifier",
        "hardware_model": "Mesa/Boogie JP-2C (Channel 1 Clean)",
        "l0_desc": "Mesa/Boogie JP-2C 第一通道清音箱头复刻（清澈通透、高频闪烁，带 Bright 开关）",
        "fixed": {"active_amp_section": True, "amp_type": "Clean"},
        "param_map": {
            "bright": "clean_amp_bright",
            "gain": "clean_amp_gain",
            "bass": "clean_amp_bass",
            "middle": "clean_amp_middle",
            "treble": "clean_amp_treble",
            "presence": "clean_amp_presence",
            "master": "clean_amp_master",
            "output": "clean_amp_output",
        },
    },
    {
        "name": "NdspJp2cRhythm",
        "bundle": "Archetype Petrucci X.vst3",
        "group": "amp_cab_sim",
        "slot": "amp",
        "fx_subgroup": "",
        "official_name": "Petrucci Rhythm Amplifier",
        "hardware_model": "Mesa/Boogie JP-2C (Channel 2 Mark IIC+ Rhythm)",
        "l0_desc": "Mesa/Boogie JP-2C 第二通道节奏箱头复刻（精准紧凑金属制音，带 Tight 低切、Bite 与 Mid Boost）",
        "fixed": {"active_amp_section": True, "amp_type": "Rhythm"},
        "param_map": {
            "gain": "rhythm_amp_gain",
            "bite": "rhythm_amp_bite",
            "tight": "rhythm_amp_tight",
            "bass": "rhythm_amp_bass",
            "middle": "rhythm_amp_middle",
            "mid_boost": "rhythm_amp_mid_boost",
            "treble": "rhythm_amp_treble",
            "presence": "rhythm_amp_presence",
            "master": "rhythm_amp_master",
            "output": "rhythm_amp_output",
        },
    },
    {
        "name": "NdspJp2cLead",
        "bundle": "Archetype Petrucci X.vst3",
        "group": "amp_cab_sim",
        "slot": "amp",
        "fx_subgroup": "",
        "official_name": "Petrucci Lead Amplifier",
        "hardware_model": "Mesa/Boogie JP-2C (Channel 3 Mark IIC+ Lead)",
        "l0_desc": "Mesa/Boogie JP-2C 第三通道传奇 Mark IIC+ 主音箱头复刻（液体般顺滑连奏延音，带 Soar 高频翱翔开关）",
        "fixed": {"active_amp_section": True, "amp_type": "Lead"},
        "param_map": {
            "gain": "lead_amp_gain",
            "bass": "lead_amp_bass",
            "middle": "lead_amp_middle",
            "soar": "lead_amp_soar",
            "treble": "lead_amp_treble",
            "presence": "lead_amp_presence",
            "master": "lead_amp_master",
            "output": "lead_amp_output",
        },
    },
    {
        "name": "NdspJpCab412",
        "bundle": "Archetype Petrucci X.vst3",
        "group": "amp_cab_sim",
        "slot": "cab",
        "fx_subgroup": "",
        "official_name": "Petrucci 4x12 Cabinet",
        "hardware_model": "Mesa/Boogie Rectifier Traditional 4x12 V30 Cab (6 Custom Mics + 3-Dist Room)",
        "l0_desc": "Mesa/Boogie Rectifier 4x12 签名箱体（6 支 Petrucci 棚级定制话筒 + 近/中/远三档房间麦）",
        "fixed": {"active_cab_section": True, "cab_l_active": True, "cab_r_active": True},
        "param_map": _cab_param_map("cab_mic_l_type", "cab_mic_r_type", jp_room=True),
    },
    {
        "name": "NdspJpRackChorus",
        "bundle": "Archetype Petrucci X.vst3",
        "group": "ambient_mod_fx",
        "slot": "mod_pitch",
        "fx_subgroup": "合唱/镶边",
        "official_name": "Petrucci Chorus Rack Module",
        "hardware_model": "TC 1210 / Wet-Dry-Wet Stereo Rack Chorus",
        "l0_desc": "Petrucci 演出现场机架立体声合唱（mode: 0=Vintage复古, 1=Spatial宽阔空间）",
        "fixed": {"active_post_fx_section": True, "chorus_2_active": True},
        "param_map": {
            "mode": "chorus_2_mode",
            "mix": "chorus_2_mix",
            "rate": "chorus_2_rate",
            "depth": "chorus_2_depth",
        },
    },
    {
        "name": "NdspJpRackDelay",
        "bundle": "Archetype Petrucci X.vst3",
        "group": "ambient_mod_fx",
        "slot": "delay",
        "fx_subgroup": "",
        "official_name": "Petrucci Delay Rack Module",
        "hardware_model": "Dual Stereo Rack Delay with Crystals Pitch & Tape Saturation",
        "l0_desc": "旗舰机架立体声双延迟（mode: 0=Single, 1=Dual，独有 Crystals 晶格移调、Tape 磁带饱和与 Crossfeed）",
        "fixed": {"active_post_fx_section": True, "delay_active": True, "delay_sync": "Free"},
        "param_map": {
            "mode": "delay_mode",
            "mix": "delay_mix",
            "time_l": "delay_time_l",
            "time_r": "delay_time_r",
            "feedback": "delay_feedback",
            "crossfeed": "delay_crossfeed",
            "crystals": "delay_crystals",
            "tape": "delay_tape",
            "mod": "delay_modulation",
            "low_cut": "delay_low_cut",
            "high_cut": "delay_high_cut",
        },
    },
    {
        "name": "NdspJpRackReverb",
        "bundle": "Archetype Petrucci X.vst3",
        "group": "ambient_mod_fx",
        "slot": "reverb",
        "fx_subgroup": "",
        "official_name": "Petrucci Reverb Rack Module",
        "hardware_model": "Studio Stereo Rack Reverb with Shimmer & Pre-Delay",
        "l0_desc": "Petrucci 机架立体声大气混响（含 Shimmer 泛音开关、Pre-Delay 与高低切）",
        "fixed": {"active_post_fx_section": True, "reverb_active": True},
        "param_map": {
            "mix": "reverb_mix",
            "decay": "reverb_decay",
            "pre_delay": "reverb_pre_delay",
            "shimmer": "reverb_shimmer",
            "low_cut": "reverb_low_cut",
            "high_cut": "reverb_high_cut",
        },
        "default_overrides": {"mix": 28.0},
    },

    # =========================================================================
    # 8. Archetype: Rabea X (13 devices)
    # =========================================================================
    {
        "name": "NdspRabeaOverlord",
        "bundle": "Archetype Rabea X.vst3",
        "group": "ambient_mod_fx",
        "slot": "mod_pitch",
        "fx_subgroup": "其它调制",
        "official_name": "OVERLORD Monophonic Guitar Synth",
        "hardware_model": "Neural DSP Original Dual-Oscillator Subtractive Guitar Monosynth",
        "l0_desc": "Neural DSP 原创双振荡器减法吉他单音合成器（实时追踪吉他音高，可调波形、八度、滤波截止与共振）",
        "fixed": {
            "active_synth_section": True,
            "synth_pre_post": "Post",
            "synth_arp_enabled": False,
            "synth_osc_1_enable": True,
            "synth_osc_2_enable": True,
            "synth_filter_enable": True,
        },
        "param_map": {
            "mix": "synth_mix",
            "glide": "synth_glide",
            "osc1_wave": "synth_osc_1_waveform",
            "osc1_semi": "synth_osc_1_semitones",
            "osc2_wave": "synth_osc_2_waveform",
            "osc2_semi": "synth_osc_2_semitones",
            "cutoff": "synth_filter_cutoff",
            "reso": "synth_filter_resonance",
            "drive": "synth_filter_drive",
            "output": "synth_output",
        },
        "default_overrides": {"mix": 70.0},
    },
    {
        "name": "NdspRabeaTwinBlade",
        "bundle": "Archetype Rabea X.vst3",
        "group": "dynamics_eq_filter",
        "slot": "comp",
        "fx_subgroup": "",
        "official_name": "TWIN BLADE Dual Compressor",
        "hardware_model": "Origin Effects SlideRIG / Cali76 Stacked Dual-Stage FET Compressor",
        "l0_desc": "Origin Effects SlideRIG 风格双级串联 FET 压缩（极长顺滑延音与并联 Dry 干声混合）",
        "fixed": {"active_pre_fx_section": True, "twin_blade_dual_compressor_active": True},
        "param_map": {
            "dry": "twin_blade_dual_compressor_dry",
            "in_gain": "twin_blade_dual_compressor_in",
            "out_gain": "twin_blade_dual_compressor_out",
            "att_rel_1": "twin_blade_dual_compressor_att_rel_1",
            "thru": "twin_blade_dual_compressor_thru",
            "att_rel_2": "twin_blade_dual_compressor_att_rel_2",
        },
        "default_overrides": {"dry": 40.0, "in_gain": 55.0, "out_gain": 55.0},
    },
    {
        "name": "NdspRabeaChaosBed",
        "bundle": "Archetype Rabea X.vst3",
        "group": "ambient_mod_fx",
        "slot": "mod_pitch",
        "fx_subgroup": "移调/八度",
        "official_name": "CHAOS BED Octaver",
        "hardware_model": "Dual-Mode Analog/Polyphonic Octaver (Vintage / Modern)",
        "l0_desc": "双模式八度单块（mode: 0=Vintage复古模拟毛刺八度, 1=Modern现代精准八度）",
        "fixed": {"active_pre_fx_section": True, "chaos_bed_octaver_active": True},
        "param_map": {
            "mode": "chaos_bed_octaver_mode",
            "direct": "chaos_bed_octaver_direct_level",
            "oct_up": "chaos_bed_octaver_oct_up",
            "oct_down": "chaos_bed_octaver_oct_down",
        },
    },
    {
        "name": "NdspRabeaColossus",
        "bundle": "Archetype Rabea X.vst3",
        "group": "stompbox_drive",
        "slot": "drive",
        "fx_subgroup": "",
        "official_name": "COLOSSUS Fuzz",
        "hardware_model": "Dual-Voiced Heavy Stoner / Modern Fuzz Pedal",
        "l0_desc": "双模式重型法兹单块（mode: 0=Vintage复古撕裂法兹, 1=Modern厚重音墙法兹，带高低频均衡）",
        "fixed": {"active_pre_fx_section": True, "colossus_fuzz_active": True},
        "param_map": {
            "mode": "colossus_fuzz_mode",
            "fuzz": "colossus_fuzz_fuzz",
            "bass": "colossus_fuzz_bass",
            "treble": "colossus_fuzz_treble",
            "level": "colossus_fuzz_level",
        },
    },
    {
        "name": "NdspRabeaParagon",
        "bundle": "Archetype Rabea X.vst3",
        "group": "stompbox_drive",
        "slot": "drive",
        "fx_subgroup": "",
        "official_name": "PARAGON Overdrive",
        "hardware_model": "Dual-Voiced Vintage / Modern Guitar Overdrive",
        "l0_desc": "双模式通用过载推子（mode: 0=Vintage复古温暖, 1=Modern紧致现代，含高低频独立均衡）",
        "fixed": {"active_pre_fx_section": True, "paragon_overdrive_active": True},
        "param_map": {
            "mode": "paragon_overdrive_mode",
            "drive": "paragon_overdrive_drive",
            "bass": "paragon_overdrive_bass",
            "treble": "paragon_overdrive_treble",
            "level": "paragon_overdrive_level",
        },
        "default_overrides": {"drive": 35.0},
    },
    {
        "name": "NdspRabeaClean",
        "bundle": "Archetype Rabea X.vst3",
        "group": "amp_cab_sim",
        "slot": "amp",
        "fx_subgroup": "",
        "official_name": "Rabea Clean Amplifier",
        "hardware_model": "Cali Vintage Clean Amp (Fender Twin-inspired with Mid/Treble Boost)",
        "l0_desc": "美式加州复古通透清音箱头（Fender Twin 风格，带中频与高频独立激励开关）",
        "fixed": {"active_amp_section": True, "amp_type": "Clean"},
        "param_map": {
            "mid_boost": "clean_amp_mid_boost",
            "treble_boost": "clean_amp_treble_boost",
            "volume": "clean_amp_volume",
            "bass": "clean_amp_bass",
            "middle": "clean_amp_middle",
            "treble": "clean_amp_treble",
            "output": "clean_amp_output",
        },
    },
    {
        "name": "NdspRabeaKrakenCrunch",
        "bundle": "Archetype Rabea X.vst3",
        "group": "amp_cab_sim",
        "slot": "amp",
        "fx_subgroup": "",
        "official_name": "Rabea Crunch Amplifier",
        "hardware_model": "Victory VX Kraken (Gain I British Crunch, EL34/6L6 Switchable)",
        "l0_desc": "Victory VX Kraken Gain I 英式猛烈 Crunch 箱头复刻（tubes: 0=EL34英式颗粒, 1=6L6美式紧致）",
        "fixed": {"active_amp_section": True, "amp_type": "Crunch"},
        "param_map": {
            "tubes": "crunch_amp_tubes",
            "mid_boost": "crunch_amp_mid_boost",
            "treble_boost": "crunch_amp_treble_boost",
            "gain": "crunch_amp_gain",
            "bass": "crunch_amp_bass",
            "middle": "crunch_amp_middle",
            "treble": "crunch_amp_treble",
            "depth": "crunch_amp_depth",
            "master": "crunch_amp_master",
            "output": "crunch_amp_output",
        },
    },
    {
        "name": "NdspRabeaKrakenLead",
        "bundle": "Archetype Rabea X.vst3",
        "group": "amp_cab_sim",
        "slot": "amp",
        "fx_subgroup": "",
        "official_name": "Rabea Lead Amplifier",
        "hardware_model": "Victory VX Kraken (Gain II Modern High-Gain, EL34/6L6 Switchable)",
        "l0_desc": "Victory VX Kraken Gain II 现代金属高增益箱头复刻（tubes: 0=EL34, 1=6L6，内置 Tight 低切与 Depth）",
        "fixed": {"active_amp_section": True, "amp_type": "Lead"},
        "param_map": {
            "tubes": "lead_amp_tubes",
            "gain": "lead_amp_gain",
            "tight": "lead_amp_tight",
            "bass": "lead_amp_bass",
            "middle": "lead_amp_middle",
            "treble": "lead_amp_treble",
            "presence": "lead_amp_presence",
            "depth": "lead_amp_depth",
            "master": "lead_amp_master",
            "output": "lead_amp_output",
        },
    },
    {
        "name": "NdspRabeaCabClean",
        "bundle": "Archetype Rabea X.vst3",
        "group": "amp_cab_sim",
        "slot": "cab",
        "fx_subgroup": "",
        "official_name": "Rabea Clean Cabinet (Dual-Speaker)",
        "hardware_model": "Rabea Clean Cab (2 Speakers x 6 Factory Mics)",
        "l0_desc": "Rabea 清音配套箱体（双喇叭型号 × 6 支麦共 12 档选择）",
        "fixed": {"amp_type": "Clean", "active_cab_section": True, "cab_type_unlinked": "Clean", "cab_l_active": True, "cab_r_active": True},
        "param_map": _cab_param_map("clean_amp_cab_l_mic", "clean_amp_cab_r_mic"),
    },
    {
        "name": "NdspRabeaCabCrunch",
        "bundle": "Archetype Rabea X.vst3",
        "group": "amp_cab_sim",
        "slot": "cab",
        "fx_subgroup": "",
        "official_name": "Rabea Crunch Cabinet (Dual-Speaker)",
        "hardware_model": "Victory Kraken Crunch Cab (2 Speakers x 6 Factory Mics)",
        "l0_desc": "Victory Kraken 配套 Crunch 箱体（双喇叭型号 × 6 支麦共 12 档选择）",
        "fixed": {"amp_type": "Crunch", "active_cab_section": True, "cab_type_unlinked": "Crunch", "cab_l_active": True, "cab_r_active": True},
        "param_map": _cab_param_map("crunch_amp_cab_l_mic", "crunch_amp_cab_r_mic"),
    },
    {
        "name": "NdspRabeaCabLead",
        "bundle": "Archetype Rabea X.vst3",
        "group": "amp_cab_sim",
        "slot": "cab",
        "fx_subgroup": "",
        "official_name": "Rabea Lead Cabinet (Dual-Speaker)",
        "hardware_model": "Victory Kraken Lead 4x12 Cab (2 Speakers x 6 Factory Mics)",
        "l0_desc": "Victory Kraken 配套现代高增益 4x12 箱体（双喇叭型号 × 6 支麦共 12 档选择）",
        "fixed": {"amp_type": "Lead", "active_cab_section": True, "cab_type_unlinked": "Lead", "cab_l_active": True, "cab_r_active": True},
        "param_map": _cab_param_map("lead_amp_cab_l_mic", "lead_amp_cab_r_mic"),
    },
    {
        "name": "NdspRabeaAtlasDelay",
        "bundle": "Archetype Rabea X.vst3",
        "group": "ambient_mod_fx",
        "slot": "delay",
        "fx_subgroup": "",
        "official_name": "ATLAS Stereo Delay",
        "hardware_model": "Dual Stereo Ambient Delay with Icicles Pitch Layer",
        "l0_desc": "Rabea 旗舰立体声双延迟（mode: 0=Single, 1=Dual，独有 Icicles 冰晶高八度闪烁层与 Cross-Feedback）",
        "fixed": {
            "active_post_fx_section": True,
            "atlas_delay_active": True,
            "atlas_delay_sync": "Free",
            "atlas_delay_pre_post": "Post",
        },
        "param_map": {
            "mode": "atlas_delay_mode",
            "mix": "atlas_delay_mix",
            "time_l": "atlas_delay_time_l",
            "time_r": "atlas_delay_time_r",
            "feedback": "atlas_delay_feedback",
            "cross_fb": "atlas_delay_cross_feedback",
            "icicles": "atlas_delay_icicles",
            "low_cut": "atlas_delay_low_cut",
            "high_cut": "atlas_delay_high_cut",
        },
        "default_overrides": {"mix": 30.0},
    },
    {
        "name": "NdspRabeaAeonsVerb",
        "bundle": "Archetype Rabea X.vst3",
        "group": "ambient_mod_fx",
        "slot": "reverb",
        "fx_subgroup": "",
        "official_name": "AEONS Reverb",
        "hardware_model": "Ambient Stereo Reverb with Pitch-Shifted Infinite Freeze",
        "l0_desc": "Rabea 后摇/氛围立体声混响（带高低切及无限 Freeze 冻结垫底开关）",
        "fixed": {"active_post_fx_section": True, "aeons_reverb_active": True},
        "param_map": {
            "mix": "aeons_reverb_mix",
            "decay": "aeons_reverb_decay",
            "low_cut": "aeons_reverb_low_cut",
            "high_cut": "aeons_reverb_high_cut",
            "freeze": "aeons_reverb_freeze",
        },
        "default_overrides": {"mix": 30.0},
    },

    # =========================================================================
    # 9. Deduplicated Shared EQ Topologies & Global X Utilities (5 devices)
    # =========================================================================
    {
        "name": "NdspGraphicEQ9",
        "bundle": "Archetype Nolly X.vst3",
        "group": "dynamics_eq_filter",
        "slot": "eq_filter",
        "fx_subgroup": "",
        "official_name": "Neural DSP 9-Band Graphic EQ",
        "hardware_model": "9-Band Graphic EQ with HPF/LPF (Original 65–16kHz / Nolly Mod 75–12kHz)",
        "l0_desc": "Neural DSP 9 段图示均衡器（mode: 0=Original[65/125/250/500/1k/2k/4k/8k/16k], 1=NollyMod[75/150/250/400/800/1.5k/4.5k/8k/12k] + 高低通）",
        "fixed": {
            "amp_type": "Clean",
            "active_eq_section": True,
            "clean_amp_eq_active": True,
        },
        "param_map": {
            "mode": "clean_amp_eq_type",
            "b1": "clean_amp_eq_band_1",
            "b2": "clean_amp_eq_band_2",
            "b3": "clean_amp_eq_band_3",
            "b4": "clean_amp_eq_band_4",
            "b5": "clean_amp_eq_band_5",
            "b6": "clean_amp_eq_band_6",
            "b7": "clean_amp_eq_band_7",
            "b8": "clean_amp_eq_band_8",
            "b9": "clean_amp_eq_band_9",
            "hpf": "clean_amp_eq_high_pass",
            "lpf": "clean_amp_eq_low_pass",
        },
    },
    {
        "name": "NdspParametricEQ4",
        "bundle": "Archetype Petrucci X.vst3",
        "group": "dynamics_eq_filter",
        "slot": "eq_filter",
        "fx_subgroup": "",
        "official_name": "Neural DSP 4-Band Semi-Parametric EQ",
        "hardware_model": "4-Band Sweepable Semi-Parametric Studio EQ with HPF/LPF",
        "l0_desc": "Neural DSP 4 段扫频半参量均衡器（低/中低/中高/高 4 段独立频点与 ±12dB 增益 + 高低通滤波）",
        "fixed": {
            "amp_type": "Clean",
            "active_eq_section": True,
            "clean_eq_active": True,
        },
        "param_map": {
            "lo_freq": "clean_eq_lo_freq",
            "lo_gain": "clean_eq_lo_gain",
            "lmid_freq": "clean_eq_lo_mid_freq",
            "lmid_gain": "clean_eq_lo_mid_gain",
            "hmid_freq": "clean_eq_hi_mid_freq",
            "hmid_gain": "clean_eq_hi_mid_gain",
            "hi_freq": "clean_eq_hi_freq",
            "hi_gain": "clean_eq_hi_gain",
            "hpf": "clean_eq_hpf",
            "lpf": "clean_eq_lpf",
        },
    },
    {
        "name": "NdspGate",
        "bundle": "Soldano SLO-100 X.vst3",
        "group": "dynamics_eq_filter",
        "slot": "gate",
        "fx_subgroup": "",
        "official_name": "Neural DSP Adaptive Input Gate",
        "hardware_model": "Neural DSP X Adaptive Noise Gate",
        "l0_desc": "Neural DSP X 自适应快速吉他噪声门（threshold -96..0 dB，高增益切音静音必备）",
        "fixed": {"gate_active": True},
        "param_map": {"threshold": "gate_threshold"},
        "default_overrides": {"threshold": -55.0},
    },
    {
        "name": "NdspTranspose",
        "bundle": "Soldano SLO-100 X.vst3",
        "group": "ambient_mod_fx",
        "slot": "mod_pitch",
        "fx_subgroup": "移调/八度",
        "official_name": "Neural DSP Polyphonic Transpose",
        "hardware_model": "Neural DSP X Polyphonic Pitch Shifter / Drop-Tune (-12..+12 st)",
        "l0_desc": "Neural DSP X 复音无损升降调移调器（semitones -12..+12 半音，支持降弦 Drop 金属或升调）",
        "fixed": {},
        "param_map": {"semitones": "transpose"},
        "semitone_params": ["semitones"],
    },
    {
        "name": "NdspDoubler",
        "bundle": "Soldano SLO-100 X.vst3",
        "group": "ambient_mod_fx",
        "slot": "mod_pitch",
        "fx_subgroup": "声场展宽",
        "official_name": "Neural DSP Stereo Doubler",
        "hardware_model": "Neural DSP X Automatic Double-Tracking Stereo Widener",
        "l0_desc": "Neural DSP X 双轨自动加厚与立体声展宽器（spread 3..20 ms 模拟双吉他左右分轨录感）",
        "fixed": {"doubler_active": True},
        "param_map": {"spread": "doubler_spread"},
    },
]

NDSP_SPEC_BY_NAME: Dict[str, Dict[str, Any]] = {s["name"]: s for s in NDSP_DEVICE_SPECS}


# ---------------------------------------------------------------------------
# Plugin Pool & Zero-Coloration Reset
# ---------------------------------------------------------------------------

def _set_all_off(plug: Any) -> None:
    """Turn off every section, module, gate, doubler, transpose, and reset I/O gains to 0 dB."""
    for k, pr in plug.parameters.items():
        lk = k.lower()
        if lk == "bypass":
            try:
                setattr(plug, k, False)
            except Exception:
                pass
            continue
        if any(tok in lk for tok in ("active", "enable", "power", "on_off", "section")):
            try:
                setattr(plug, k, False)
            except Exception:
                try:
                    pr.raw_value = 0.0
                except Exception:
                    pass
    for k in ("input_gain", "output_gain"):
        if k in plug.parameters:
            try:
                setattr(plug, k, 0.0)
            except Exception:
                pass
    if "transpose" in plug.parameters:
        try:
            setattr(plug, "transpose", "0 st")
        except Exception:
            try:
                plug.parameters["transpose"].raw_value = 0.5
            except Exception:
                pass
    if "amp_cab_linked" in plug.parameters:
        try:
            setattr(plug, "amp_cab_linked", False)
        except Exception:
            pass
    # Keep John Mayer away from Three-In-One default bleed when other slices run
    if "amp_type" in plug.parameters:
        vv = getattr(plug.parameters["amp_type"], "valid_values", None) or []
        if "Smooth Operator" in vv:
            try:
                setattr(plug, "amp_type", "Smooth Operator")
            except Exception:
                pass


class NDSPPluginPool:
    """Caches loaded Neural DSP VST3 instances (1 instance per `.vst3` bundle by default)
    and tracks active slice per bundle to avoid redundant full-plugin resets."""

    def __init__(self, vst3_dir: Path = DEFAULT_NDSP_DIR):
        self.vst3_dir = Path(vst3_dir)
        self._cache: Dict[str, Any] = {}
        self._active_slice: Dict[str, Optional[str]] = {}

    def get(self, bundle: str):
        import pedalboard

        if bundle not in self._cache:
            path = self.vst3_dir / bundle
            if not path.exists():
                raise FileNotFoundError(f"NDSP VST3 not found: {path}")
            t0 = time.time()
            self._cache[bundle] = pedalboard.load_plugin(str(path))
            self._active_slice[bundle] = None
            print(f"  [NDSPPluginPool] Loaded {bundle} in {time.time() - t0:.2f}s ({len(self._cache[bundle].parameters)} params)", flush=True)
        return self._cache[bundle]

    def is_active(self, bundle: str, slice_name: str) -> bool:
        return self._active_slice.get(bundle) == slice_name

    def mark_active(self, bundle: str, slice_name: Optional[str]) -> None:
        self._active_slice[bundle] = slice_name

    def preload_all(self) -> None:
        seen = []
        for s in NDSP_DEVICE_SPECS:
            b = s["bundle"]
            if b not in seen:
                seen.append(b)
                self.get(b)


_DEFAULT_POOL: Optional[NDSPPluginPool] = None


def get_default_pool(vst3_dir: Path = DEFAULT_NDSP_DIR) -> NDSPPluginPool:
    global _DEFAULT_POOL
    if _DEFAULT_POOL is None or _DEFAULT_POOL.vst3_dir != Path(vst3_dir):
        _DEFAULT_POOL = NDSPPluginPool(vst3_dir)
    return _DEFAULT_POOL


# ---------------------------------------------------------------------------
# NDSPSliceDevice (100% compatible with PedaLM Device / SP-DSL / arc-probe)
# ---------------------------------------------------------------------------

_NUM_UNIT_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?")


def _parse_float_prefix(s: str) -> Optional[float]:
    m = _NUM_UNIT_RE.match(str(s).strip())
    return float(m.group(0)) if m else None


class NDSPSliceDevice:
    """Single modular NDSP device sliced from a monolithic Neural DSP `.vst3` suite."""

    def __init__(
        self,
        spec: Dict[str, Any],
        *,
        pool: Optional[NDSPPluginPool] = None,
        vst3_dir: Path = DEFAULT_NDSP_DIR,
    ):
        self.spec = dict(spec)
        self.pool = pool if pool is not None else get_default_pool(vst3_dir)
        self.bundle = spec["bundle"]
        self.bundle_path = str(self.pool.vst3_dir / self.bundle)
        self.name = spec["name"]
        self.legacy_name = spec["official_name"]
        self.official_name = spec["official_name"]
        self.hardware_model = spec["hardware_model"]
        self.base_uri = f"ndsp://{self.bundle}#{self.name}"
        self.device_id = f"ndsp://{self.name}"
        self.render_key = self.name
        self.is_virtual_preset = False
        self.group = spec["group"]
        self.slot = spec["slot"]
        self.slot_override = spec["slot"]
        self.fx_subgroup = spec.get("fx_subgroup", "")
        self.preset_role = ""
        self.l0_desc = spec.get("l0_desc", "")
        self.fixed_params: Dict[str, Any] = dict(spec.get("fixed") or {})
        self.param_map: Dict[str, str] = dict(spec.get("param_map") or {})
        self.default_overrides: Dict[str, float] = dict(spec.get("default_overrides") or {})
        self._semitone_params = set(spec.get("semitone_params") or [])
        self.core_knobs: List[str] = list(self.param_map.keys())
        self.n_in, self.n_out = 2, 2

        plug = self.pool.get(self.bundle)
        self._param_bindings: Dict[str, Dict[str, Any]] = {}
        self.params: List[Dict[str, Any]] = []

        for dsl_sym, vst_key in self.param_map.items():
            if vst_key not in plug.parameters:
                raise KeyError(f"[{self.name}] VST3 param {vst_key!r} missing in {self.bundle}")
            pr = plug.parameters[vst_key]
            cur = getattr(plug, vst_key)
            r = getattr(pr, "range", None)
            vv = getattr(pr, "valid_values", None)

            # Case 1: Explicit semitone string enum ("-12 st" .. "+12 st")
            if dsl_sym in self._semitone_params and vv is not None:
                st_map: Dict[int, str] = {}
                for item in vv:
                    val_f = _parse_float_prefix(str(item))
                    if val_f is not None:
                        st_map[int(round(val_f))] = str(item)
                lo, hi = float(min(st_map)), float(max(st_map))
                cur_f = _parse_float_prefix(str(cur))
                default = float(int(round(cur_f))) if cur_f is not None else 0.0
                if dsl_sym in self.default_overrides:
                    default = float(self.default_overrides[dsl_sym])
                self._param_bindings[dsl_sym] = {
                    "vst_key": vst_key,
                    "kind": "semitone",
                    "st_map": st_map,
                }
                self.params.append({
                    "symbol": dsl_sym,
                    "name": getattr(pr, "name", vst_key),
                    "min": lo,
                    "max": hi,
                    "default": default,
                    "is_toggled": False,
                    "is_integer": True,
                    "is_log": False,
                })
                continue

            # Case 2: Boolean toggle
            if isinstance(cur, bool) or (r is not None and isinstance(r[0], bool)):
                default = 1.0 if bool(cur) else 0.0
                if dsl_sym in self.default_overrides:
                    default = float(self.default_overrides[dsl_sym])
                self._param_bindings[dsl_sym] = {"vst_key": vst_key, "kind": "bool"}
                self.params.append({
                    "symbol": dsl_sym,
                    "name": getattr(pr, "name", vst_key),
                    "min": 0.0,
                    "max": 1.0,
                    "default": default,
                    "is_toggled": True,
                    "is_integer": False,
                    "is_log": False,
                })
                continue

            # Case 3: Discrete string enum (e.g. amp_mode, tealbreaker_mode, cab_mic_type)
            # Note: Nolly/Rabea cab mic lists have duplicate names for Speaker A vs Speaker B!
            # So we index by raw_value position rather than string lookup when duplicates exist.
            if (r is None or r[0] is None) and vv is not None and len(vv) <= 32:
                raw_list = [str(x) for x in vv]
                # Exclude empty Custom IR slot from selectable options
                valid_indices = [i for i, lbl in enumerate(raw_list) if lbl.strip().lower() != "custom ir"]
                n_total = len(raw_list)
                labels = []
                # Disambiguate duplicate speaker labels (e.g. Nolly/Rabea dual-speaker cabs)
                seen_counts: Dict[str, int] = {}
                for idx in valid_indices:
                    base_lbl = raw_list[idx]
                    c = seen_counts.get(base_lbl, 0)
                    seen_counts[base_lbl] = c + 1
                    labels.append(f"{base_lbl} (Spk{c+1})" if c > 0 else base_lbl)
                # Find current index via raw_value
                cur_raw = float(pr.raw_value)
                cur_orig_idx = int(round(cur_raw * max(1, n_total - 1)))
                try:
                    default_idx = valid_indices.index(cur_orig_idx)
                except ValueError:
                    default_idx = 0
                if dsl_sym in self.default_overrides:
                    default_idx = int(round(self.default_overrides[dsl_sym]))
                default_idx = max(0, min(len(valid_indices) - 1, default_idx))
                self._param_bindings[dsl_sym] = {
                    "vst_key": vst_key,
                    "kind": "enum_raw",
                    "orig_indices": valid_indices,
                    "n_total": n_total,
                    "labels": labels,
                    "raw_labels": [raw_list[i] for i in valid_indices],
                }
                self.params.append({
                    "symbol": dsl_sym,
                    "name": getattr(pr, "name", vst_key),
                    "min": 0.0,
                    "max": float(len(valid_indices) - 1),
                    "default": float(default_idx),
                    "is_toggled": False,
                    "is_integer": True,
                    "is_log": False,
                    "enum_labels": labels,
                })
                continue

            # Case 4: Unit-formatted continuous slider (range=(None,None,None), huge valid_values like "4.25 s" or "68 %")
            if r is None or r[0] is None or r[1] is None:
                default = round(float(pr.raw_value), 4)
                if dsl_sym in self.default_overrides:
                    default = float(self.default_overrides[dsl_sym])
                self._param_bindings[dsl_sym] = {"vst_key": vst_key, "kind": "raw01"}
                self.params.append({
                    "symbol": dsl_sym,
                    "name": getattr(pr, "name", vst_key),
                    "min": 0.0,
                    "max": 1.0,
                    "default": max(0.0, min(1.0, default)),
                    "is_toggled": False,
                    "is_integer": False,
                    "is_log": False,
                })
                continue

            # Case 5: Standard numeric float/int parameter
            lo, hi = float(r[0]), float(r[1])
            step = r[2] if len(r) > 2 else None
            is_int = bool(step is not None and float(step) >= 1.0 and (hi - lo) <= 20.0)
            is_log = bool(lo > 0 and hi / lo >= 50.0)
            default = float(cur) if isinstance(cur, (int, float)) and math.isfinite(float(cur)) else (lo + hi) * 0.5
            if dsl_sym in self.default_overrides:
                default = float(self.default_overrides[dsl_sym])
            default = max(lo, min(hi, default))
            self._param_bindings[dsl_sym] = {"vst_key": vst_key, "kind": "float", "lo": lo, "hi": hi}
            self.params.append({
                "symbol": dsl_sym,
                "name": getattr(pr, "name", vst_key),
                "min": round(lo, 4),
                "max": round(hi, 4),
                "default": round(default, 4),
                "is_toggled": False,
                "is_integer": is_int,
                "is_log": is_log,
            })

    def defaults(self) -> Dict[str, float]:
        return {p["symbol"]: float(p["default"]) for p in self.params}

    def param(self, sym: str) -> Dict[str, Any]:
        for p in self.params:
            if p["symbol"] == sym:
                return p
        raise KeyError(sym)

    def sweep_values(self, p: Dict[str, Any], n: int = 5) -> List[float]:
        lo, hi = float(p["min"]), float(p["max"])
        if p.get("is_toggled"):
            return [lo, hi]
        if p.get("is_integer"):
            vals = list(range(int(math.ceil(lo)), int(math.floor(hi)) + 1))
            if len(vals) <= 6:
                return [float(v) for v in vals]
            idx = np.linspace(0, len(vals) - 1, n).round().astype(int)
            return [float(vals[i]) for i in idx]
        if p.get("is_log") and lo > 0:
            return [float(lo * (hi / lo) ** r) for r in np.linspace(0, 1, n)]
        return [float(lo + r * (hi - lo)) for r in np.linspace(0, 1, n)]

    def _apply_to_plugin(self, plug: Any, vparams: Optional[Dict[str, Any]] = None) -> bool:
        """Apply fixed slice switches (only when slice changed) and parameter values.
        Returns True if bundle switched to a different slice."""
        switched = not self.pool.is_active(self.bundle, self.name)
        if switched:
            _set_all_off(plug)
            for fk, fv in self.fixed_params.items():
                if fk in plug.parameters:
                    setattr(plug, fk, fv)
            self.pool.mark_active(self.bundle, self.name)

        vals = self.defaults()
        if vparams:
            vals.update(vparams)

        for p in self.params:
            sym = p["symbol"]
            b = self._param_bindings[sym]
            vk = b["vst_key"]
            kind = b["kind"]
            raw_in = vals[sym]

            if kind == "bool":
                if isinstance(raw_in, str):
                    bv = raw_in.strip().lower() in ("1", "true", "on", "yes")
                else:
                    bv = float(raw_in) >= 0.5
                setattr(plug, vk, bv)
            elif kind == "semitone":
                if isinstance(raw_in, str):
                    st = int(round(_parse_float_prefix(raw_in) or 0.0))
                else:
                    st = int(round(float(raw_in)))
                st = max(int(p["min"]), min(int(p["max"]), st))
                setattr(plug, vk, b["st_map"][st])
            elif kind == "enum_raw":
                if isinstance(raw_in, str):
                    low = raw_in.strip().lower()
                    idx = 0
                    for i, lbl in enumerate(b["labels"]):
                        if lbl.lower() == low or b["raw_labels"][i].lower() == low:
                            idx = i
                            break
                else:
                    idx = int(round(float(raw_in)))
                idx = max(0, min(len(b["orig_indices"]) - 1, idx))
                orig_idx = b["orig_indices"][idx]
                plug.parameters[vk].raw_value = orig_idx / max(1, b["n_total"] - 1)
            elif kind == "raw01":
                fv = max(0.0, min(1.0, float(raw_in)))
                plug.parameters[vk].raw_value = fv
            else:
                fv = max(float(p["min"]), min(float(p["max"]), float(raw_in)))
                setattr(plug, vk, fv)
        return switched

    def render(self, x_lr: np.ndarray, vparams: Optional[Dict[str, Any]] = None) -> np.ndarray:
        from scipy.signal import butter, sosfilt

        plug = self.pool.get(self.bundle)
        switched = self._apply_to_plugin(plug, vparams)
        x = np.ascontiguousarray(x_lr, dtype=np.float32)
        if x.ndim == 1:
            x = np.vstack([x, x])

        if switched:
            # Single clean reset (never double-reset!), plus 256-sample smoothing pre-roll
            pad = np.zeros((2, 256), dtype=np.float32)
            y = plug(np.concatenate([pad, x], axis=1), SR, reset=True)[:, 256:]
        elif self.slot in ("delay", "reverb"):
            # Method C fast tail clear (0.028s vs 1.8s reset=True, clears tail to <-75 dBFS!)
            sec_keys = [k for k in self.fixed_params if "section" in k.lower() and k in plug.parameters]
            tiny = np.zeros((2, 256), dtype=np.float32)
            if sec_keys:
                for sk in sec_keys:
                    setattr(plug, sk, False)
                _ = plug(tiny, SR, reset=False)
                for sk in sec_keys:
                    setattr(plug, sk, True)
                _ = plug(tiny, SR, reset=False)
                y = plug(x, SR, reset=False)
            else:
                y = plug(np.concatenate([tiny, x], axis=1), SR, reset=True)[:, 256:]
        else:
            # Flush short DSP state & settle parameter smoothers without expensive prepareToPlay reset
            flush = np.zeros((2, int(0.06 * SR)), dtype=np.float32)
            _ = plug(flush, SR, reset=False)
            y = plug(x, SR, reset=False)

        if y.ndim == 1:
            y = np.vstack([y, y])
        if not np.all(np.isfinite(y)):
            y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
        # 25 Hz 2nd-order DC blocker removes infrasonic (<20 Hz) coupling-capacitor bias recovery
        # in circuit-modeled pedals (e.g. 1981 DRV / RAT) without affecting audible guitar frequencies.
        if not hasattr(self, "_dc_sos"):
            self._dc_sos = butter(2, 25.0, btype="highpass", fs=SR, output="sos")
        y = sosfilt(self._dc_sos, y.astype(np.float64), axis=1).astype(np.float32)
        return y

    def summary_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "bundle": self.bundle,
            "slot": self.slot,
            "group": self.group,
            "fx_subgroup": self.fx_subgroup,
            "official_name": self.official_name,
            "hardware_model": self.hardware_model,
            "l0_desc": self.l0_desc,
            "params": self.params,
        }


# ---------------------------------------------------------------------------
# SP-Tree Chain Engine (Serial & Parallel `split:` Support)
# ---------------------------------------------------------------------------

class NDSPChainEngine:
    """Renders any serial or parallel SP-DSL chain over all 113 modular NDSP devices."""

    def __init__(self, vst3_dir: Path = DEFAULT_NDSP_DIR):
        self.pool = get_default_pool(vst3_dir)
        self._devices: Dict[str, NDSPSliceDevice] = {}

    def get_device(self, name: str) -> NDSPSliceDevice:
        if name not in self._devices:
            if name not in NDSP_SPEC_BY_NAME:
                raise KeyError(f"Unknown NDSP device: {name!r}")
            self._devices[name] = NDSPSliceDevice(NDSP_SPEC_BY_NAME[name], pool=self.pool)
        return self._devices[name]

    def render_tree(self, tree: Dict[str, Any], x_lr: np.ndarray) -> np.ndarray:
        cur = np.ascontiguousarray(x_lr, dtype=np.float32)
        if cur.ndim == 1:
            cur = np.vstack([cur, cur])
        for item in tree.get("items", []):
            kind = item.get("type", "fx")
            if kind == "fx":
                dev = self.get_device(item["plugin"])
                cur = dev.render(cur, item.get("params") or {})
            elif kind == "split":
                branches = item.get("branches") or []
                acc = np.zeros_like(cur, dtype=np.float32)
                for br in branches:
                    w = float(br["w"]) if br.get("w") is not None else (1.0 / max(1, len(branches)))
                    pan = float(br.get("pan") or 0.0)
                    sub = self.render_tree({"items": br.get("items") or []}, cur)
                    if abs(pan) > 1e-4:
                        ang = (max(-1.0, min(1.0, pan)) + 1.0) * (math.pi / 4.0)
                        sub = np.vstack([sub[0] * math.cos(ang), sub[1] * math.sin(ang)]).astype(np.float32)
                    acc += w * sub
                cur = acc
        return cur

    def render_dsl(self, dsl_text: str, x_lr: np.ndarray) -> np.ndarray:
        repo_lv2 = Path(__file__).resolve().parent.parent / "lv2_env"
        if str(repo_lv2) not in sys.path:
            sys.path.insert(0, str(repo_lv2))
        import sp_dsl  # type: ignore

        board, err = sp_dsl.parse_sp_dsl(dsl_text)
        if board is None:
            raise ValueError(f"Invalid SP-DSL: {err}")
        return self.render_tree(board["sp_tree"], x_lr)


# ---------------------------------------------------------------------------
# Automated 113-Device Verification & CLI
# ---------------------------------------------------------------------------

def _make_test_guitar_signal(sec: float = 1.2) -> np.ndarray:
    t = np.arange(int(SR * sec), dtype=np.float32) / SR
    # Two-note guitar chord burst + silence tail so gates, delays, reverbs, mods all show clear deltas
    env1 = np.exp(-3.5 * t) * (1.0 - np.exp(-120.0 * t)) * (t < 0.55)
    t2 = np.maximum(t - 0.55, 0.0)
    env2 = np.exp(-6.0 * t2) * (1.0 - np.exp(-120.0 * t2)) * (t >= 0.55) * (t < 0.78)
    # Include a tiny noise floor (-70 dBFS) so noise gates show measurable gating in the tail
    rng = np.random.default_rng(42)
    noise = (3e-4 * rng.standard_normal(len(t))).astype(np.float32)
    sig = (
        0.07
        * (env1 + 0.6 * env2)
        * (
            np.sin(2 * np.pi * 110.0 * t)
            + 0.55 * np.sin(2 * np.pi * 164.81 * t)
            + 0.40 * np.sin(2 * np.pi * 220.0 * t)
            + 0.25 * np.sin(2 * np.pi * 329.63 * t)
            + 0.15 * np.sin(2 * np.pi * 440.0 * t)
        )
        + noise
    )
    return np.vstack([sig, sig]).astype(np.float32)


def _rms_db(x: np.ndarray) -> float:
    return float(20.0 * np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12))


def verify_all_devices(
    vst3_dir: Path = DEFAULT_NDSP_DIR,
    out_json: Optional[Path] = None,
    only_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    pool = NDSPPluginPool(vst3_dir)
    x = _make_test_guitar_signal()
    in_rms = _rms_db(x)

    specs = [s for s in NDSP_DEVICE_SPECS if (only_names is None or s["name"] in only_names)]
    results = []
    passed = 0
    failed = 0
    t_all = time.time()

    print(f"Verifying {len(specs)} NDSP modular devices (input RMS={in_rms:.2f} dBFS)...", flush=True)
    for i, spec in enumerate(specs, 1):
        nm = spec["name"]
        try:
            dev = NDSPSliceDevice(spec, pool=pool)
            y_def = dev.render(x)
            def_rms = _rms_db(y_def)
            diff_vs_dry = _rms_db(y_def - x)
            finite_ok = bool(np.all(np.isfinite(y_def)))

            # Perturb first active musical knob (skip inactive Normal channel gain on SLO-100 OD default)
            probe_sym = dev.params[0]["symbol"]
            for cand in dev.params:
                s = cand["symbol"]
                if s == "norm_gain":
                    continue
                if any(w in s for w in ("od_gain", "gain", "drive", "fuzz", "comp", "mix", "b3", "lmid_gain", "semitones", "threshold", "spread", "position", "output", "volume")):
                    probe_sym = s
                    break
            pmeta = next(p for p in dev.params if p["symbol"] == probe_sym)
            # Pick a test value clearly away from default
            lo, hi, df = pmeta["min"], pmeta["max"], pmeta["default"]
            if pmeta["is_toggled"]:
                test_val = 0.0 if df >= 0.5 else 1.0
            elif pmeta["is_integer"]:
                test_val = hi if abs(hi - df) >= abs(lo - df) else lo
            else:
                test_val = hi if abs(hi - df) >= abs(lo - df) else lo
            y_mod = dev.render(x, {probe_sym: test_val})
            knob_delta_db = _rms_db(y_mod - y_def)
            knob_ok = bool(np.all(np.isfinite(y_mod)) and knob_delta_db > -75.0)

            # Check non-bypassed: either default differs from dry OR perturbed differs from dry (EQ/Transpose default is flat/0st!)
            effect_delta_db = max(diff_vs_dry, _rms_db(y_mod - x))
            active_ok = effect_delta_db > -55.0
            ok = finite_ok and active_ok and knob_ok

            if ok:
                passed += 1
            else:
                failed += 1
            row = {
                "name": nm,
                "bundle": spec["bundle"],
                "slot": spec["slot"],
                "n_params": len(dev.params),
                "ok": ok,
                "def_rms_db": round(def_rms, 2),
                "dry_delta_db": round(diff_vs_dry, 2),
                "probe_knob": f"{probe_sym}:{df}->{test_val}",
                "knob_delta_db": round(knob_delta_db, 2),
                "effect_delta_db": round(effect_delta_db, 2),
            }
            results.append(row)
            tag = "OK  " if ok else "FAIL"
            print(
                f"  [{i:3d}/{len(specs)}] [{tag}] {nm:24s} ({spec['slot']:9s}, {len(dev.params):2d}p) | "
                f"rms={def_rms:6.2f}dB | eff_d={effect_delta_db:6.2f}dB | {probe_sym} d={knob_delta_db:6.2f}dB",
                flush=True,
            )
        except Exception as e:
            failed += 1
            results.append({"name": nm, "ok": False, "err": str(e)})
            print(f"  [{i:3d}/{len(specs)}] [ERR ] {nm:24s} -> {e}", flush=True)

    summary = {
        "total": len(specs),
        "passed": passed,
        "failed": failed,
        "elapsed_s": round(time.time() - t_all, 2),
        "results": results,
    }
    print(f"\nSUMMARY: {passed}/{len(specs)} PASSED, {failed} FAILED in {summary['elapsed_s']}s", flush=True)
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved report -> {out_json}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Windows Pure-DSP Shims & Bundle-Parallel `arc-probe-v2.0` + `Card-Psycho v2.5`
# ---------------------------------------------------------------------------

def install_windows_pure_dsp_shims(di_dir: Path) -> None:
    """Register pure-NumPy/SoundFile shims for `lv2_engine_linux` & `audio_level_calib`
    so `card_pipeline/{common,probes,card_gen,psycho_card}.py` run bit-identically on Windows."""
    import types

    if "lv2_engine_linux" not in sys.modules:
        eng_mod = types.ModuleType("lv2_engine_linux")
        eng_mod.PORT_CTRL_IN = "ctrl_in"

        def load_di_wav(
            path: str,
            target_peak_db: float = -8.0,
            max_sec: float = 3.5,
            tail_sec: float = 1.0,
        ) -> Tuple[np.ndarray, int, float]:
            import soundfile as sf

            x, sr = sf.read(str(path), dtype="float32", always_2d=True)
            lr = np.vstack([x[:, 0], x[:, 0]]) if x.shape[1] == 1 else x[:, :2].T.copy()
            active_sec = lr.shape[1] / sr
            if max_sec is not None and lr.shape[1] > int(max_sec * sr):
                lr = lr[:, : int(max_sec * sr)]
                fade_n = min(int(0.02 * sr), lr.shape[1])
                lr[:, -fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
                active_sec = max_sec
            peak = float(np.max(np.abs(lr)) + 1e-12)
            lr = (lr * (10.0 ** (target_peak_db / 20.0) / peak)).astype(np.float32)
            if tail_sec > 0:
                lr = np.hstack([lr, np.zeros((2, int(tail_sec * sr)), dtype=np.float32)])
            return lr, sr, float(active_sec)

        def compute_guitar_psychoacoustics(
            audio_lr: np.ndarray,
            sr: int = 48000,
            active_sec: float = 3.5,
        ) -> Dict[str, Any]:
            act_n = min(audio_lr.shape[1], int(active_sec * sr))
            act = audio_lr[:, :act_n]
            tail = audio_lr[:, act_n:] if audio_lr.shape[1] > act_n else np.zeros((2, 1), dtype=np.float32)
            mono = 0.5 * (act[0] + act[1])
            tail_mono = 0.5 * (tail[0] + tail[1])

            rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)) + 1e-12)
            peak = float(np.max(np.abs(act.astype(np.float64))) + 1e-12)
            rms_db = 20.0 * math.log10(rms)
            peak_db = 20.0 * math.log10(peak)
            crest_db = peak_db - rms_db
            tail_rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(tail_mono.astype(np.float64) ** 2)) + 1e-12))
            tail_ratio_db = tail_rms_db - rms_db

            mid = mono
            side = 0.5 * (act[0] - act[1])
            stereo_width = float(np.sqrt(np.mean(side ** 2)) / (np.sqrt(np.mean(mid ** 2)) + 1e-12))

            win = np.hanning(2048).astype(np.float32)
            mags = [
                np.abs(np.fft.rfft(mono[s : s + 2048] * win))
                for s in range(0, max(1, len(mono) - 2048), 1024)
                if len(mono[s : s + 2048]) == 2048
            ]
            mag = np.mean(mags, axis=0) if mags else np.abs(np.fft.rfft(mono))
            freqs = np.fft.rfftfreq(2048, 1.0 / sr) if mags else np.fft.rfftfreq(len(mono), 1.0 / sr)
            p = mag ** 2
            ps = float(np.sum(p) + 1e-12)
            centroid_hz = float(np.sum(freqs * mag) / (np.sum(mag) + 1e-12))
            flatness = float(np.exp(np.mean(np.log(mag + 1e-12))) / (np.mean(mag) + 1e-12))

            bands = [
                float(np.sum(p[freqs < 120]) / ps),
                float(np.sum(p[(freqs >= 120) & (freqs < 300)]) / ps),
                float(np.sum(p[(freqs >= 300) & (freqs < 800)]) / ps),
                float(np.sum(p[(freqs >= 800) & (freqs < 2500)]) / ps),
                float(np.sum(p[(freqs >= 2500) & (freqs < 6000)]) / ps),
                float(np.sum(p[freqs >= 6000]) / ps),
            ]
            is_valid = not (rms_db < -65.0 or peak_db > 15.0 or (tail_ratio_db > 4.0 and tail_rms_db > -25.0))
            return {
                "valid": is_valid,
                "rms_db": round(rms_db, 2),
                "peak_db": round(peak_db, 2),
                "crest_db": round(crest_db, 2),
                "centroid_hz": round(centroid_hz, 1),
                "flatness": round(flatness, 4),
                "tail_vs_body_db": round(tail_ratio_db, 2),
                "stereo_width": round(stereo_width, 4),
                "bands_6": [round(b, 4) for b in bands],
            }

        eng_mod.load_di_wav = load_di_wav
        eng_mod.compute_guitar_psychoacoustics = compute_guitar_psychoacoustics
        sys.modules["lv2_engine_linux"] = eng_mod

    if "audio_level_calib" not in sys.modules:
        calib_mod = types.ModuleType("audio_level_calib")

        def calibrate_di_active_rms(
            di_lr: np.ndarray,
            sr: int = 48000,
            act_sec: float = 3.0,
            target_act_rms_db: float = -26.0,
        ) -> np.ndarray:
            arr = np.asarray(di_lr, dtype=np.float32)
            act_n = min(arr.shape[1], int(max(act_sec, 0.5) * sr))
            mono = 0.5 * (arr[0, :act_n] + arr[1, :act_n]).astype(np.float64)
            win = max(1, int(0.05 * sr))
            frms = [
                math.sqrt(float(np.mean(mono[i : i + win] ** 2)) + 1e-12)
                for i in range(0, max(1, len(mono) - win), win)
            ]
            peak_frm = max(frms) if frms else 1e-6
            act_vals = [v for v in frms if v > peak_frm * 0.15]
            act_rms = float(np.mean(act_vals)) if act_vals else math.sqrt(float(np.mean(mono ** 2)) + 1e-12)
            gain = (10.0 ** (target_act_rms_db / 20.0)) / (act_rms + 1e-12)
            y = (arr * float(gain)).astype(np.float32)
            pk = float(np.max(np.abs(y)) + 1e-12)
            max_pk = 10.0 ** (-4.0 / 20.0)
            if pk > max_pk:
                y = y * (max_pk / pk)
            return y.astype(np.float32)

        def loudness_norm_body_stereo(
            audio_lr: np.ndarray,
            sr: int = 48000,
            act_sec: float = 3.0,
            target_rms_db: float = -18.0,
        ) -> np.ndarray:
            arr = np.asarray(audio_lr, dtype=np.float32)
            if arr.ndim == 1:
                arr = np.stack([arr, arr], axis=0)
            act_n = min(arr.shape[1], int(max(act_sec, 0.5) * sr))
            mono = 0.5 * (arr[0, :act_n] + arr[1, :act_n]).astype(np.float64)
            win = max(1, int(0.05 * sr))
            frms = [
                math.sqrt(float(np.mean(mono[i : i + win] ** 2)) + 1e-12)
                for i in range(0, max(1, len(mono) - win), win)
            ]
            peak_frm = max(frms) if frms else 1e-6
            act_vals = [v for v in frms if v > peak_frm * 0.15]
            act_rms = float(np.mean(act_vals)) if act_vals else math.sqrt(float(np.mean(mono ** 2)) + 1e-12)
            gain = (10.0 ** (target_rms_db / 20.0)) / (act_rms + 1e-12)
            y = (arr * float(gain)).astype(np.float32)
            pk = float(np.max(np.abs(y)) + 1e-12)
            max_pk = 10.0 ** (-1.0 / 20.0)
            if pk > max_pk:
                y = y * (max_pk / pk)
            return y.astype(np.float32)

        calib_mod.calibrate_di_active_rms = calibrate_di_active_rms
        calib_mod.loudness_norm_body_stereo = loudness_norm_body_stereo
        sys.modules["audio_level_calib"] = calib_mod

    cp_dir = Path(__file__).resolve().parent
    if str(cp_dir) not in sys.path:
        sys.path.insert(0, str(cp_dir))
    import common  # type: ignore

    common.DI_DIR = Path(di_dir)


def _probe_bundle_worker(args: Tuple[str, List[Dict[str, Any]], str, str, str]) -> List[str]:
    """Worker process owning one NDSP `.vst3` bundle exclusively (1 load per bundle)."""
    bundle_name, bspecs, out_dir_s, di_dir_s, vst3_dir_s = args
    install_windows_pure_dsp_shims(Path(di_dir_s))
    import card_gen as cg  # type: ignore

    pool = NDSPPluginPool(Path(vst3_dir_s))
    orig_make = cg.make_device

    def _make_ndsp(sp: Dict[str, Any]):
        if sp.get("type") == "ndsp_slice":
            return NDSPSliceDevice(sp["ndsp_spec"], pool=pool)
        return orig_make(sp)

    cg.make_device = _make_ndsp
    raw_dir = Path(out_dir_s) / "raw"
    done_names: List[str] = []
    for idx, nsp in enumerate(bspecs, 1):
        raw_p = raw_dir / f"{nsp['name']}.json"
        if raw_p.exists():
            done_names.append(nsp["name"])
            print(f"  [Cached] {nsp['name']} ({bundle_name})", flush=True)
            continue
        sp = {"type": "ndsp_slice", "name": nsp["name"], "ndsp_spec": nsp}
        print(f"  [Probe {idx:2d}/{len(bspecs):2d}] {nsp['name']} ({bundle_name} / {nsp['slot']}) ...", flush=True)
        r = cg.measure_device(sp, safe_isolated=False)
        r["slot_override"] = nsp["slot"]
        r["ndsp_bundle"] = nsp["bundle"]
        r["fx_subgroup"] = nsp.get("fx_subgroup", "")
        r["official_name"] = nsp.get("official_name", "")
        r["hardware_model"] = nsp.get("hardware_model", "")
        raw_p.write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
        done_names.append(nsp["name"])
        print(f"  [Done  {idx:2d}/{len(bspecs):2d}] {nsp['name']} in {r['elapsed_s']}s | p2={r.get('pass2_upgraded', 0)} | knobs={len(r['knobs'])}", flush=True)
    return done_names


def probe_all_ndsp_devices(
    out_dir: Path,
    di_dir: Path,
    lv2_cards_jsonl: Optional[Path] = None,
    vst3_dir: Path = DEFAULT_NDSP_DIR,
    only_names: Optional[List[str]] = None,
    workers: int = 8,
) -> None:
    """Run exact 2-Pass `arc-probe-v2.0` + `Card-Psycho v2.5` on all 113 NDSP modular devices."""
    install_windows_pure_dsp_shims(di_dir)
    import card_gen as cg  # type: ignore
    from common import dump_jsonl  # type: ignore
    from psycho_card import build_psycho_profile, render_line_dsl_card  # type: ignore

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    (out_dir / "text").mkdir(parents=True, exist_ok=True)
    (out_dir / "text_nol0").mkdir(parents=True, exist_ok=True)

    specs = [s for s in NDSP_DEVICE_SPECS if (only_names is None or s["name"] in only_names)]
    t0 = time.time()

    if workers > 1:
        from collections import defaultdict
        from concurrent.futures import ProcessPoolExecutor

        by_bundle: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for s in specs:
            by_bundle[s["bundle"]].append(s)
        tasks = [
            (bn, bs, str(out_dir), str(di_dir), str(vst3_dir))
            for bn, bs in sorted(by_bundle.items(), key=lambda kv: -len(kv[1]))
        ]
        n_w = min(workers, len(tasks))
        print(f"Launching bundle-parallel probing of {len(specs)} NDSP devices across {len(tasks)} suites (workers={n_w}) ...", flush=True)
        with ProcessPoolExecutor(max_workers=n_w) as ex:
            for _ in ex.map(_probe_bundle_worker, tasks):
                pass
    else:
        _probe_bundle_worker(("ALL", specs, str(out_dir), str(di_dir), str(vst3_dir)))

    raws: List[Dict[str, Any]] = []
    for nsp in specs:
        raw_p = out_dir / "raw" / f"{nsp['name']}.json"
        r = json.loads(raw_p.read_text(encoding="utf-8"))
        r["slot_override"] = nsp["slot"]
        r["ndsp_bundle"] = nsp["bundle"]
        r["fx_subgroup"] = nsp.get("fx_subgroup", "")
        raws.append(r)

    raw_by_id = {r["device_id"]: r for r in raws}
    cards = [cg.build_card(r) for r in raws]
    if lv2_cards_jsonl is not None and Path(lv2_cards_jsonl).exists():
        lv2_cards = [json.loads(l) for l in Path(lv2_cards_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
        cg.library_pass(lv2_cards + cards)
        print(f"  Aligned percentiles & analogs against {len(lv2_cards)} Clean-121 LV2 reference cards!", flush=True)
    else:
        cg.library_pass(cards)

    profiles: List[Dict[str, Any]] = []
    for c in cards:
        raw = raw_by_id[c["device_id"]]
        prof = build_psycho_profile(raw, c)
        if raw.get("slot_override"):
            prof["slot"] = raw["slot_override"]
        prof["format"] = "ndsp_vst3_slice"
        prof["ndsp_bundle"] = raw.get("ndsp_bundle", "")
        prof["fx_subgroup"] = raw.get("fx_subgroup", "")
        profiles.append(prof)
        (out_dir / "text" / f"{c['name']}.txt").write_text(render_line_dsl_card(prof, include_l0=True, compact=True), encoding="utf-8")
        (out_dir / "text_nol0" / f"{c['name']}.txt").write_text(render_line_dsl_card(prof, include_l0=False, compact=True), encoding="utf-8")

    dump_jsonl(cards, out_dir / "cards.jsonl")
    dump_jsonl(profiles, out_dir / "profiles_psycho.jsonl")
    print(f"\nALL {len(profiles)} NDSP Card-Psycho v2.5 PROFILES BUILT in {time.time() - t0:.1f}s -> {out_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Neural DSP Modular VST3 Slicing Engine for PedaLM")
    ap.add_argument("--vst3-dir", type=Path, default=DEFAULT_NDSP_DIR)
    ap.add_argument("--list", action="store_true", help="List all 113 modular devices and hardware models")
    ap.add_argument("--verify-all", action="store_true", help="Run automated audio & knob-response verification on all 113 devices")
    ap.add_argument("--verify-only", nargs="+", default=None, help="Verify only specific device names")
    ap.add_argument("--probe-cards", type=Path, default=None, help="Output directory to build full Card-Psycho v2.5 cards")
    ap.add_argument("--di-dir", type=Path, default=None, help="Calibrated DI bank directory for --probe-cards")
    ap.add_argument("--lv2-cards", type=Path, default=None, help="Optional Clean-121 cards.jsonl for percentile alignment")
    ap.add_argument("--workers", type=int, default=8, help="Parallel bundle worker count for --probe-cards")
    ap.add_argument("--only", type=str, default=None, help="Comma-separated subset of device names for --probe-cards")
    ap.add_argument("--export-catalog", type=Path, default=None, help="Export full JSON device/param catalog")
    ap.add_argument("--report", type=Path, default=None, help="Save --verify-all JSON report")
    ap.add_argument("--render-dsl", type=str, default=None, help="Render an SP-DSL chain string")
    ap.add_argument("--in", dest="in_wav", type=Path, default=None, help="Input dry DI wav")
    ap.add_argument("--out", dest="out_wav", type=Path, default=None, help="Output rendered wet wav")
    args = ap.parse_args()

    if args.probe_cards:
        if not args.di_dir:
            raise ValueError("--di-dir is required with --probe-cards")
        only_list = [s.strip() for s in args.only.split(",") if s.strip()] if args.only else None
        probe_all_ndsp_devices(
            out_dir=args.probe_cards,
            di_dir=args.di_dir,
            lv2_cards_jsonl=args.lv2_cards,
            vst3_dir=args.vst3_dir,
            only_names=only_list,
            workers=args.workers,
        )
        return

    if args.list:
        by_slot: Dict[str, int] = {}
        for i, s in enumerate(NDSP_DEVICE_SPECS, 1):
            by_slot[s["slot"]] = by_slot.get(s["slot"], 0) + 1
            print(f"{i:3d}. {s['name']:24s} | {s['slot']:9s} | {s['official_name']:32s} | {s['hardware_model']}")
        print(f"\nTotal: {len(NDSP_DEVICE_SPECS)} devices | by_slot={by_slot}")
        return

    if args.export_catalog:
        pool = NDSPPluginPool(args.vst3_dir)
        rows = [NDSPSliceDevice(s, pool=pool).summary_dict() for s in NDSP_DEVICE_SPECS]
        args.export_catalog.parent.mkdir(parents=True, exist_ok=True)
        args.export_catalog.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Exported {len(rows)} devices -> {args.export_catalog}")
        return

    if args.verify_all or args.verify_only:
        res = verify_all_devices(args.vst3_dir, out_json=args.report, only_names=args.verify_only)
        sys.exit(0 if res["failed"] == 0 else 1)

    if args.render_dsl:
        import soundfile as sf

        eng = NDSPChainEngine(args.vst3_dir)
        if args.in_wav:
            audio, sr = sf.read(str(args.in_wav), dtype="float32")
            if sr != SR:
                raise ValueError(f"Expected {SR} Hz wav, got {sr} Hz")
            x_lr = np.vstack([audio, audio]) if audio.ndim == 1 else audio.T
        else:
            x_lr = _make_test_guitar_signal(2.0)
        dsl = args.render_dsl.replace("\\n", "\n")
        y = eng.render_dsl(dsl, x_lr)
        out_p = args.out_wav or Path("ndsp_out.wav")
        sf.write(str(out_p), y.T, SR)
        print(f"Rendered {out_p} | RMS={_rms_db(y):.2f} dBFS")
        return

    ap.print_help()


if __name__ == "__main__":
    main()
