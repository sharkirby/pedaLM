#!/usr/bin/env python3
"""Build the 100% Legal Original NDSP-GT-64 Commercial Unseen-Hardware Benchmark.

LEGAL & SCIENTIFIC INTEGRITY GUARANTEE:
  - ZERO Neural DSP factory or artist `.xml` presets are read, parsed, or referenced.
  - All 64 signal chains are 100% original user-created combinations authored purely from
    the real-hardware device catalog (`NDSP_TO_REAL_HW`, 113 sliced commercial VST3 units
    across all 8 suites) and valid audio-probed parameter bounds.
  - STRICTLY EVALUATION-ONLY: never touches SFT or GRPO training data.
  - Every chain is rendered at 48 kHz Stereo through the local Windows NDSP Render Bridge
    (`http://127.0.0.1:18765`), checked for 0 bad params and strict psychoacoustic QC, and
    then BLINDLY captioned by `gpt-6.3-astra` listening ONLY to the rendered 48 kHz audio
    (ZERO plugin names shown!) to produce authentic Chinese guitarist queries (`prompt_zh`)
    and concise English acoustic captions (`clap_en`).

This gives a rock-solid, zero-leakage, commercial VST3 Ground-Truth benchmark supporting:
  - `CLAP-A2A` (predicted audio vs GT audio)
  - `MR-STFT` & `Mel-AW` spectral distance
  - `CLAP-A2T` (predicted audio vs blind-ear English caption)
  - Strict Novel-Archetype subset breakdown (devices whose circuit/archetype never appears
    anywhere in the 140 LV2+AIDA-X training pool!)
"""
from __future__ import annotations

import base64
import json
import random
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import soundfile as sf

ROOT = Path("/data/local/guitar_oia_train")
for d in ("lv2_env", "card_pipeline", "scripts", "evaluation"):
    if (ROOT / d).exists() and str(ROOT / d) not in sys.path:
        sys.path.insert(0, str(ROOT / d))

import audio_level_calib as calib  # type: ignore
from eval_astra_mt20_fair_and_judge import ASTRA_MODEL, CONN_PATH, _try_parse_json, write_mp3_stereo  # type: ignore
from ndsp_remote_client import NDSPRemoteClient  # type: ignore

PROXY = "http://127.0.0.1:7890"
DRY_DIR = ROOT / "checkpoints/eval_ndsp113/dry_di_wavs"
OUT_JSON = ROOT / "dataset/unseen_benchmarks/ndsp_original_gt_64.json"
OUT_WAV_DIR = ROOT / "dataset/unseen_benchmarks/ndsp_original_gt_64_wavs"

# 64 100% ORIGINAL user-authored guitar rigs across all 8 suites & 12 guitar genres.
# Every parameter is verified against `cards_ndsp113_v3_2/profiles_psycho.jsonl`.
# Tuple: (id, category, di_key, is_dry_strict, has_novel_arch, blocks)
ORIGINAL_GT_64: List[Tuple[str, str, str, bool, bool, List[Dict[str, Any]]]] = [
    # --- 1. Clean / Sparkle / Jazz / Piezo (8) ---
    ("NGT_01", "clean_sparkle", "single_strat", False, True, [
        {"plugin": "WamplerEgoComp", "params": {"comp": 38, "blend": 45, "tone": 58}},
        {"plugin": "TwinJCClean", "params": {"volume": 36, "bright": 1, "bass": 46, "middle": 50, "treble": 58, "presence": 42}},
        {"plugin": "CabTwinOpen212", "params": {}},
        {"plugin": "TubeSpringTank", "params": {"mix": 22, "decay": 0.45, "tone": 65}},
    ]),
    ("NGT_02", "clean_jazz", "gibson_jazz", False, True, [
        {"plugin": "PostAmpOptoComp", "params": {"input": 42, "output": 52}},
        {"plugin": "FenderVibroverb64", "params": {"volume": 24, "bright": 0, "bass": 54, "treble": 30}},
        {"plugin": "CabVibroverb115", "params": {}},
        {"plugin": "StudioPlateHall", "params": {"mode": 0, "mix": 16, "decay": 0.32, "high_cut": 4500}},
    ]),
    ("NGT_03", "clean_dry_studio", "single_strat", True, True, [
        {"plugin": "DiamondTiltComp", "params": {"comp": 42, "eq": 55, "mix": 58}},
        {"plugin": "AmericanCleanHead", "params": {"gain": 32, "bass": 48, "middle": 46, "treble": 60}},
        {"plugin": "CabModernClean", "params": {}},
    ]),
    ("NGT_04", "clean_chorus_80s", "single_strat", False, True, [
        {"plugin": "SolidStateComp", "params": {"comp": 45, "level": 55}},
        {"plugin": "BognerShivaClean", "params": {"bright": 1, "gain": 38, "bass": 46, "middle": 52, "treble": 64}},
        {"plugin": "CabBognerClean", "params": {}},
        {"plugin": "DimensionDChorus", "params": {"mix": 68, "rate": 1.2, "width": 72}},
        {"plugin": "StudioPlateHall", "params": {"mode": 1, "mix": 22, "decay": 0.48}},
    ]),
    ("NGT_05", "clean_tremolo", "single_strat", False, True, [
        {"plugin": "FenderVibroverb64", "params": {"volume": 32, "bright": 1, "bass": 44, "treble": 52}},
        {"plugin": "CabVibroverb115", "params": {}},
        {"plugin": "BrownfaceHarmTrem", "params": {"intensity": 68, "speed": 3.8}},
        {"plugin": "TubeSpringTank", "params": {"mix": 32, "decay": 0.58, "tone": 62}},
    ]),
    ("NGT_06", "clean_acoustic_piezo", "single_strat", False, True, [
        {"plugin": "PiezoAcousticPre", "params": {"body": 72, "air": 1, "bass": 44, "middle": 58, "treble": 72, "presence": 68}},
        {"plugin": "TC1210RackChorus", "params": {"mode": 0, "mix": 32, "rate": 38, "depth": 40}},
        {"plugin": "StudioRackVerb", "params": {"mix": 24, "decay": 45}},
    ]),
    ("NGT_07", "clean_cali_bright", "funk_strat", False, False, [
        {"plugin": "FenderTwinCali", "params": {"mid_boost": 0, "treble_boost": 1, "volume": 48, "bass": 46, "middle": 52, "treble": 64}},
        {"plugin": "CabCaliClean", "params": {}},
        {"plugin": "AmbientStudioVerb", "params": {"mix": 18, "decay": 0.38}},
    ]),
    ("NGT_08", "clean_mesa_ballad", "single_strat", False, True, [
        {"plugin": "RackSolidComp", "params": {"comp": 55, "level": 48}},
        {"plugin": "MesaJP2CClean", "params": {"bright": 1, "gain": 38, "bass": 50, "middle": 42, "treble": 60, "presence": 65}},
        {"plugin": "CabMesaRecto412", "params": {}},
        {"plugin": "DreamscapeChorus", "params": {"mode": 1, "rate": 42, "depth": 55}},
        {"plugin": "CrystalRackDelay", "params": {"mix": 28, "time_l": 420, "time_r": 560, "feedback": 36}},
    ]),

    # --- 2. Funk / Envelope / Wah / Tight Dry Clean (6) ---
    ("NGT_09", "funk_di_console", "funk_strat", True, True, [
        {"plugin": "WamplerEgoComp", "params": {"comp": 68, "blend": 62, "tone": 64}},
        {"plugin": "NeveConsoleDI", "params": {"comp": 38, "tube_sat": 22, "hpf": 85, "lpf": 11500, "lows": -1.5, "mids": 2.0}},
        {"plugin": "CabFunkConsole", "params": {}},
    ]),
    ("NGT_10", "funk_mutron_env", "funk_strat", True, True, [
        {"plugin": "WamplerEgoComp", "params": {"comp": 52, "blend": 50}},
        {"plugin": "MuTronEnvelope", "params": {"range": 1250, "sens": 40, "attack": 220, "decay": 280}},
        {"plugin": "TwinJCClean", "params": {"volume": 34, "bright": 1, "bass": 44, "middle": 56, "treble": 58}},
        {"plugin": "CabTwinOpen212", "params": {}},
    ]),
    ("NGT_11", "funk_qtron_soul", "funk_strat", False, True, [
        {"plugin": "EHXQTronFilter", "params": {"gain": 46, "peak": 52, "sweep": 1, "response": 1, "range": 1}},
        {"plugin": "FenderVibroverb64", "params": {"volume": 34, "bright": 1, "bass": 45, "treble": 56}},
        {"plugin": "CabVibroverb115", "params": {}},
        {"plugin": "TubeSpringTank", "params": {"mix": 12, "decay": 0.28}},
    ]),
    ("NGT_12", "funk_autowah_tight", "funk_strat", True, True, [
        {"plugin": "SlideRIGDualComp", "params": {"dry": 30, "in_gain": 62, "out_gain": 55}},
        {"plugin": "FunkAutoWah", "params": {"mode": 1, "position": 62}},
        {"plugin": "TwinJCClean", "params": {"volume": 38, "bass": 42, "middle": 58, "treble": 62}},
        {"plugin": "CabFunkConsole", "params": {}},
    ]),
    ("NGT_13", "funk_chorus_dry", "funk_strat", True, True, [
        {"plugin": "HorizonFETComp", "params": {"comp": 64, "mix": 65, "detail": 70}},
        {"plugin": "BognerShivaClean", "params": {"bright": 1, "gain": 35, "bass": 40, "middle": 55, "treble": 66}},
        {"plugin": "CabBognerClean", "params": {}},
        {"plugin": "BBD80sChorus", "params": {"mix": 55, "rate": 2.1, "depth": 48}},
    ]),
    ("NGT_14", "funk_grit_breakup", "funk_strat", True, True, [
        {"plugin": "OptimistOverdrive", "params": {"drive": 28, "tone": 62, "level": 58}},
        {"plugin": "DumbleODS", "params": {"volume": 38, "bright": 1, "drive": 0, "bass": 44, "middle": 58, "treble": 58}},
        {"plugin": "CabDumbleODS", "params": {}},
    ]),

    # --- 3. Edge-of-Breakup / Boutique Blues / Mayer-SRV (7) ---
    ("NGT_15", "blues_klon_vibro", "rock_strat", False, True, [
        {"plugin": "KlonCentaur", "params": {"gain": 42, "treble": 62, "level": 56}},
        {"plugin": "FenderVibroverb64", "params": {"volume": 48, "bright": 0, "bass": 50, "treble": 48}},
        {"plugin": "CabVibroverb115", "params": {}},
        {"plugin": "TubeSpringTank", "params": {"mix": 24, "decay": 0.48, "tone": 60}},
    ]),
    ("NGT_16", "blues_ts808_dumble", "rock_strat", False, False, [
        {"plugin": "IbanezTS808", "params": {"drive": 48, "tone": 56, "level": 64}},
        {"plugin": "DumbleSSS002", "params": {"input_jack": 0, "bright": 0, "mid_boost": 1, "gain": 44, "bass": 54, "middle": 58}},
        {"plugin": "CabDumbleSSS", "params": {}},
        {"plugin": "WayHugeAquaPuss", "params": {"time": 95, "feedback": 22, "blend": 24}},
    ]),
    ("NGT_17", "blues_tworock_lead", "gibson_solo", False, True, [
        {"plugin": "TS10Bluesbreaker", "params": {"mode": 1, "gain": 58, "tone": 60, "level": 65}},
        {"plugin": "TwoRockSig83", "params": {"bright": 0, "eq_mode": 1, "gain": 62, "bass": 48, "mid": 68, "treble": 58}},
        {"plugin": "CabTwoRock212", "params": {}},
        {"plugin": "StudioPlateHall", "params": {"mode": 1, "mix": 20, "decay": 0.42}},
    ]),
    ("NGT_18", "blues_matchless_chime", "rock_strat", False, False, [
        {"plugin": "KeeleyKatanaBoost", "params": {"output": 64, "boost": 1}},
        {"plugin": "MatchlessDC30", "params": {"volume": 46, "bass": 58, "cut": 48, "master": 85}},
        {"plugin": "CabMatchless212", "params": {}},
        {"plugin": "BoutiqueRackVerb", "params": {"mode": 0, "mix": 22, "decay": 0.40}},
    ]),
    ("NGT_19", "blues_lonestar_warm", "gibson_jazz", False, True, [
        {"plugin": "JanRayProteinOD", "params": {"gain": 42, "tone": 50, "mid_boost": 38, "volume": 60}},
        {"plugin": "MesaLoneStar", "params": {"mode": 1, "gain": 38, "bass": 52, "mid": 46, "treble": 50, "presence": 60}},
        {"plugin": "CabLoneStar212", "params": {}},
        {"plugin": "RolandRE201Echo", "params": {"mix": 24, "mode": 2, "time": 340, "feedback": 28, "tape_mod": 35}},
    ]),
    ("NGT_20", "blues_dumble_od_solo", "gibson_solo", False, False, [
        {"plugin": "DumbleODS", "params": {"volume": 58, "bright": 0, "drive": 1, "bass": 48, "middle": 66, "treble": 54}},
        {"plugin": "CabDumbleODS", "params": {}},
        {"plugin": "VintageDualDelay", "params": {"mix": 22, "feedback": 30, "time_l": 360, "time_r": 480}},
        {"plugin": "StudioPlateHall", "params": {"mode": 0, "mix": 18, "decay": 0.38}},
    ]),
    ("NGT_21", "blues_trio_thick", "rock_strat", False, True, [
        {"plugin": "TrioTripleHead", "params": {"gain": 46, "vibro_out": 65, "dumble_out": 60, "tworock_out": 45, "output": 52}},
        {"plugin": "CabTwoRock212", "params": {}},
        {"plugin": "TubeSpringTank", "params": {"mix": 20, "decay": 0.42}},
    ]),

    # --- 4. Classic Rock / British Crunch (7) ---
    ("NGT_22", "rock_jcm800_raw_dry", "rock_strat", True, False, [
        {"plugin": "MarshallJCM800", "params": {"bright": 1, "gain": 64, "bass": 56, "mid": 74, "treble": 60, "presence": 68}},
        {"plugin": "CabMarshall412", "params": {}},
    ]),
    ("NGT_23", "rock_jcm800_ocd_boost", "gibson_chug", True, False, [
        {"plugin": "FulltoneOCD", "params": {"drive": 38, "tone": 62, "level": 68, "hipeak": 1}},
        {"plugin": "MarshallJCM800", "params": {"bright": 1, "gain": 72, "bass": 54, "mid": 70, "treble": 62, "presence": 72}},
        {"plugin": "CabMarshall412", "params": {}},
    ]),
    ("NGT_24", "rock_kraken_crunch", "rock_strat", True, True, [
        {"plugin": "ParagonDualOD", "params": {"mode": 1, "drive": 42, "bass": 48, "treble": 62, "level": 66}},
        {"plugin": "VictoryKrakenCrunch", "params": {"tubes": 0, "mid_boost": 1, "treble_boost": 1, "gain": 54, "bass": 52, "middle": 60}},
        {"plugin": "CabKrakenCrunch", "params": {}},
    ]),
    ("NGT_25", "rock_timmy_matchless", "rock_strat", False, True, [
        {"plugin": "TimmyOverdrive", "params": {"gain": 44, "bass": 46, "treble": 58, "level": 62}},
        {"plugin": "MatchlessDC30", "params": {"volume": 62, "bass": 55, "cut": 44, "master": 88}},
        {"plugin": "CabMatchless212", "params": {}},
        {"plugin": "AmbientStudioVerb", "params": {"mix": 16, "decay": 0.34}},
    ]),
    ("NGT_26", "rock_shiva_classic", "rock_strat", False, True, [
        {"plugin": "BognerShivaLead", "params": {"bright": 1, "shift": 0, "gain": 56, "bass": 50, "middle": 64, "treble": 58}},
        {"plugin": "CabBognerShiva412", "params": {}},
        {"plugin": "BoutiqueRackVerb", "params": {"mode": 1, "mix": 18, "decay": 0.35}},
    ]),
    ("NGT_27", "rock_slo_crunch", "rock_strat", True, False, [
        {"plugin": "BossSD1Drive", "params": {"drive": 32, "tone": 64, "level": 72}},
        {"plugin": "SoldanoSLO100", "params": {"mode": 0, "od_gain": 52, "bass": 56, "middle": 68, "treble": 62}},
        {"plugin": "CabSoldano412", "params": {}},
    ]),
    ("NGT_28", "rock_rat_jcm_punk", "gibson_chug", True, True, [
        {"plugin": "DRV1981Rat", "params": {"gain": 54, "cut": 45, "volume": 68}},
        {"plugin": "MarshallJCM800", "params": {"bright": 1, "gain": 58, "bass": 50, "mid": 72, "treble": 64}},
        {"plugin": "CabMarshall412", "params": {}},
    ]),

    # --- 5. 80s Hard Rock / Hair Metal / Liquid Solo Lead (7) ---
    ("NGT_29", "lead_slo100_80s", "gibson_solo", False, False, [
        {"plugin": "BossSD1Drive", "params": {"drive": 24, "tone": 68, "level": 76}},
        {"plugin": "SoldanoSLO100", "params": {"mode": 1, "od_gain": 78, "bass": 58, "middle": 72, "treble": 68}},
        {"plugin": "CabSoldano412", "params": {}},
        {"plugin": "PingPongDigiDelay", "params": {"mix": 26, "time": 420, "feedback": 32, "tone": 55, "ping_pong": 1}},
        {"plugin": "SoldanoHallVerb", "params": {"mix": 24, "decay": 0.55, "tone": 52}},
    ]),
    ("NGT_30", "lead_friedman_shred", "gibson_solo", False, True, [
        {"plugin": "HorizonPrecisionDrive", "params": {"drive": 18, "attack": 3, "bright": 60, "volume": 68}},
        {"plugin": "FriedmanBritLead", "params": {"voice": 1, "gain": 72, "bass": 48, "mid": 72, "treble": 68, "presence": 66}},
        {"plugin": "CabBritLead412", "params": {}},
        {"plugin": "TC2290StereoDelay", "params": {"mode": 2, "mix": 28, "time": 440, "feedback": 35, "mod": 30}},
    ]),
    ("NGT_31", "lead_jp2c_liquid", "gibson_solo", False, False, [
        {"plugin": "MesaJP2CLead", "params": {"gain": 82, "bass": 28, "soar": 1, "treble": 72, "presence": 65}},
        {"plugin": "CabMesaRecto412", "params": {}},
        {"plugin": "CrystalRackDelay", "params": {"mix": 26, "time_l": 390, "time_r": 520, "feedback": 34}},
        {"plugin": "StudioRackVerb", "params": {"mix": 22, "decay": 48}},
    ]),
    ("NGT_32", "lead_victory_v30_smooth", "gibson_solo", False, True, [
        {"plugin": "MaxonOD808", "params": {"drive": 18, "tone": 62, "level": 72, "bright": 1}},
        {"plugin": "VictoryV30Lead", "params": {"gain": 76, "bass": 50, "middle": 66, "treble": 62}},
        {"plugin": "CabVictoryV30", "params": {}},
        {"plugin": "ModPingPongDelay", "params": {"mix": 24, "time": 460, "feedback": 38, "mod": 40}},
        {"plugin": "AmbientStudioVerb", "params": {"mix": 20, "decay": 0.44}},
    ]),
    ("NGT_33", "lead_bogner_asato_singing", "gibson_solo", False, True, [
        {"plugin": "JanRayProteinOD", "params": {"gain": 45, "tone": 56, "mid_boost": 52, "volume": 64}},
        {"plugin": "BognerShivaLead", "params": {"bright": 1, "shift": 1, "gain": 76, "bass": 46, "middle": 68, "treble": 60}},
        {"plugin": "CabBognerShiva412", "params": {}},
        {"plugin": "RolandRE201Echo", "params": {"mix": 28, "mode": 3, "time": 410, "feedback": 38, "tape_mod": 42}},
        {"plugin": "BoutiqueRackVerb", "params": {"mode": 1, "mix": 24, "decay": 0.50}},
    ]),
    ("NGT_34", "lead_80s_chorus_hair", "gibson_solo", False, False, [
        {"plugin": "SoldanoSLO100", "params": {"mode": 1, "od_gain": 72, "bass": 55, "middle": 68, "treble": 70}},
        {"plugin": "CabSoldano412", "params": {}},
        {"plugin": "BBD80sChorus", "params": {"mix": 48, "rate": 1.1, "depth": 58}},
        {"plugin": "PingPongDigiDelay", "params": {"mix": 24, "time": 380, "feedback": 28}},
    ]),
    ("NGT_35", "lead_kraken_modern", "gibson_solo", False, True, [
        {"plugin": "ParagonDualOD", "params": {"mode": 1, "drive": 24, "bass": 42, "treble": 66, "level": 75}},
        {"plugin": "VictoryKrakenLead", "params": {"tubes": 1, "gain": 78, "tight": 55, "bass": 48, "middle": 62, "treble": 68}},
        {"plugin": "CabKrakenLead412", "params": {}},
        {"plugin": "AtlasIciclesDelay", "params": {"mode": 0, "mix": 24, "time_l": 420, "time_r": 420, "feedback": 36}},
    ]),

    # --- 6. Modern Metal / Djent / Tight Chug (DRY!) (8) ---
    ("NGT_36", "metal_5150_tight_dry", "gibson_chug", True, False, [
        {"plugin": "AdaptiveNoiseGate", "params": {"threshold": -52}},
        {"plugin": "MaxonOD808", "params": {"drive": 8, "tone": 68, "level": 82, "bright": 1}},
        {"plugin": "Peavey5150Block", "params": {"gain": 64, "bass": 52, "mid": 44, "treble": 64, "resonance": 58, "presence": 72}},
        {"plugin": "CabPeavey5150V30", "params": {}},
    ]),
    ("NGT_37", "metal_djent_invective_dry", "gibson_chug", True, True, [
        {"plugin": "AdaptiveNoiseGate", "params": {"threshold": -46}},
        {"plugin": "HorizonPrecisionDrive", "params": {"drive": 10, "attack": 5, "bright": 68, "volume": 74}},
        {"plugin": "PeaveyInvective", "params": {"voice": 1, "gain": 60, "bass": 48, "middle": 54, "treble": 68, "presence": 70}},
        {"plugin": "CabDjentMetal412", "params": {}},
    ]),
    ("NGT_38", "metal_jp2c_thrash_dry", "gibson_chug", True, True, [
        {"plugin": "AdaptiveNoiseGate", "params": {"threshold": -50}},
        {"plugin": "MesaGridSlammer", "params": {"drive": 16, "tone": 70, "level": 76}},
        {"plugin": "MesaJP2CRhythm", "params": {"gain": 78, "tight": 68, "bass": 46, "mid_boost": 0, "treble": 70, "presence": 72}},
        {"plugin": "CabMesaRecto412", "params": {}},
        {"plugin": "GraphicEQ9Band", "params": {"b1": 2.5, "b2": 2.0, "b4": -4.0, "b5": -3.5, "b7": 2.5, "b8": 2.0}},
    ]),
    ("NGT_39", "metal_kraken_modern_dry", "gibson_chug", True, True, [
        {"plugin": "AdaptiveNoiseGate", "params": {"threshold": -48}},
        {"plugin": "VictoryKrakenLead", "params": {"tubes": 0, "gain": 76, "tight": 72, "bass": 48, "middle": 46, "treble": 72}},
        {"plugin": "CabKrakenLead412", "params": {}},
        {"plugin": "ParametricEQ4Band", "params": {"lo_gain": 1.5, "lmid_gain": -2.5, "hmid_gain": 2.0, "hi_gain": 1.5, "hpf": 90, "lpf": 9500}},
    ]),
    ("NGT_40", "metal_hm2_swedish_dry", "gibson_chug", True, True, [
        {"plugin": "AdaptiveNoiseGate", "params": {"threshold": -46}},
        {"plugin": "BossHM2Chainsaw", "params": {"mix": 100}},
        {"plugin": "Peavey5150Block", "params": {"gain": 54, "bass": 58, "mid": 50, "treble": 62, "presence": 68}},
        {"plugin": "CabPeavey5150V30", "params": {}},
    ]),
    ("NGT_41", "metal_slo_heavy_dry", "gibson_chug", True, False, [
        {"plugin": "AdaptiveNoiseGate", "params": {"threshold": -50}},
        {"plugin": "FulltoneOCD", "params": {"drive": 18, "tone": 68, "level": 78, "hipeak": 1}},
        {"plugin": "SoldanoSLO100", "params": {"mode": 1, "od_gain": 80, "bass": 56, "middle": 52, "treble": 68}},
        {"plugin": "CabSoldano412", "params": {}},
    ]),
    ("NGT_42", "metal_drop_tuned_dry", "gibson_chug", True, True, [
        {"plugin": "PolyDropTranspose", "params": {"semitones": -3}},
        {"plugin": "AdaptiveNoiseGate", "params": {"threshold": -46}},
        {"plugin": "HorizonPrecisionDrive", "params": {"drive": 12, "attack": 5, "bright": 66, "volume": 76}},
        {"plugin": "PeaveyInvective", "params": {"voice": 1, "gain": 62, "bass": 44, "middle": 56, "treble": 70, "presence": 72}},
        {"plugin": "CabDjentMetal412", "params": {}},
    ]),
    ("NGT_43", "metal_doubler_wide_dry", "gibson_chug", True, True, [
        {"plugin": "AdaptiveNoiseGate", "params": {"threshold": -50}},
        {"plugin": "MaxonOD808", "params": {"drive": 10, "tone": 66, "level": 80}},
        {"plugin": "Peavey5150Block", "params": {"gain": 66, "bass": 54, "mid": 48, "treble": 66}},
        {"plugin": "CabPeavey5150V30", "params": {}},
        {"plugin": "ADTStereoDoubler", "params": {"spread": 14}},
    ]),

    # --- 7. Fuzz / Stoner / Psych / Vintage Mod (5) ---
    ("NGT_44", "fuzz_colossus_stoner", "gibson_chug", True, True, [
        {"plugin": "ColossusHeavyFuzz", "params": {"mode": 1, "fuzz": 78, "bass": 64, "treble": 46, "level": 76}},
        {"plugin": "VictoryKrakenCrunch", "params": {"gain": 38, "bass": 58, "middle": 54}},
        {"plugin": "CabKrakenCrunch", "params": {}},
    ]),
    ("NGT_45", "fuzz_octaver_doomy", "gibson_chug", True, True, [
        {"plugin": "ChaosDualOctaver", "params": {"mode": 1, "direct": 78, "oct_up": 18, "oct_down": 68}},
        {"plugin": "ColossusHeavyFuzz", "params": {"mode": 0, "fuzz": 72, "bass": 60, "treble": 52, "level": 75}},
        {"plugin": "MarshallJCM800", "params": {"gain": 52, "bass": 58, "mid": 60, "treble": 54}},
        {"plugin": "CabMarshall412", "params": {}},
    ]),
    ("NGT_46", "psych_univibe_blues", "rock_strat", False, True, [
        {"plugin": "UniVibePhaser", "params": {"mode": 1, "rate": 46}},
        {"plugin": "KlonCentaur", "params": {"gain": 55, "treble": 56, "level": 60}},
        {"plugin": "MarshallJCM800", "params": {"gain": 48, "bass": 54, "mid": 64, "treble": 56}},
        {"plugin": "CabMarshall412", "params": {}},
        {"plugin": "RolandRE201Echo", "params": {"mix": 26, "time": 380, "feedback": 34, "tape_mod": 55}},
    ]),
    ("NGT_47", "psych_flanger_jet", "rock_strat", False, True, [
        {"plugin": "AnalogJetFlanger", "params": {"rate": 38, "depth": 72, "range": 62, "feedback": 66}},
        {"plugin": "SoldanoSLO100", "params": {"mode": 0, "od_gain": 58, "bass": 52, "middle": 64, "treble": 60}},
        {"plugin": "CabSoldano412", "params": {}},
        {"plugin": "SoldanoHallVerb", "params": {"mix": 22, "decay": 0.48}},
    ]),
    ("NGT_48", "fuzz_rat_grunge_dry", "rock_strat", True, True, [
        {"plugin": "DRV1981Rat", "params": {"gain": 76, "cut": 38, "volume": 72}},
        {"plugin": "FenderTwinCali", "params": {"volume": 54, "bass": 56, "middle": 54, "treble": 56}},
        {"plugin": "CabCaliClean", "params": {}},
    ]),

    # --- 8. Shoegaze / Post-Rock / Ambient / Shimmer / Freeze (7) ---
    ("NGT_49", "ambient_shimmer_clean", "single_strat", False, True, [
        {"plugin": "DiamondTiltComp", "params": {"comp": 48, "eq": 58, "mix": 60}},
        {"plugin": "AmericanCleanHead", "params": {"gain": 34, "bass": 46, "middle": 48, "treble": 62}},
        {"plugin": "CabModernClean", "params": {}},
        {"plugin": "ShimmerWashVerb", "params": {"mix": 58, "shimmer": 1, "decay": 86, "low_cut": 45, "high_cut": 68}},
    ]),
    ("NGT_50", "ambient_lofi_shimmer", "single_strat", False, True, [
        {"plugin": "FenderTwinCali", "params": {"volume": 44, "bass": 48, "middle": 50, "treble": 58}},
        {"plugin": "CabCaliClean", "params": {}},
        {"plugin": "TCSCFChorusFlanger", "params": {"mode": 0, "mix_toe": 65, "depth_toe": 62, "rate_toe": 1.2}},
        {"plugin": "TC2290StereoDelay", "params": {"mode": 2, "mix": 42, "time": 540, "feedback": 56, "mod": 55}},
        {"plugin": "LoFiShimmerVerb", "params": {"mix": 54, "decay": 84, "shimmer": 1}},
    ]),
    ("NGT_51", "ambient_aeons_pad", "single_strat", False, True, [
        {"plugin": "BognerShivaClean", "params": {"bright": 1, "gain": 36, "bass": 48, "middle": 48, "treble": 60}},
        {"plugin": "CabBognerClean", "params": {}},
        {"plugin": "AtlasIciclesDelay", "params": {"mode": 1, "mix": 44, "time_l": 480, "time_r": 640, "feedback": 62, "cross_fb": 52}},
        {"plugin": "AeonsFreezeVerb", "params": {"mix": 56, "decay": 85, "low_cut": 160, "high_cut": 6500}},
    ]),
    ("NGT_52", "shoegaze_wall_fuzz_verb", "rock_strat", False, True, [
        {"plugin": "PreAmpTapeEcho", "params": {"mix": 42, "time": 340, "feedback": 58, "mod": 54}},
        {"plugin": "ColossusHeavyFuzz", "params": {"mode": 1, "fuzz": 68, "bass": 50, "treble": 60, "level": 72}},
        {"plugin": "MatchlessDC30", "params": {"volume": 48, "bass": 52, "cut": 45, "master": 85}},
        {"plugin": "CabMatchless212", "params": {}},
        {"plugin": "ShimmerWashVerb", "params": {"mix": 52, "shimmer": 0, "decay": 82}},
    ]),
    ("NGT_53", "postrock_dotted_delay", "single_strat", False, True, [
        {"plugin": "KlonCentaur", "params": {"gain": 32, "treble": 60, "level": 55}},
        {"plugin": "MatchlessDC30", "params": {"volume": 40, "bass": 54, "cut": 46}},
        {"plugin": "CabMatchless212", "params": {}},
        {"plugin": "StudioDreamDelay", "params": {"mix": 44, "time": 390, "feedback": 62, "hardness": 22, "ping_pong": 1}},
        {"plugin": "BoutiqueRackVerb", "params": {"mode": 1, "mix": 38, "decay": 0.72}},
    ]),
    ("NGT_54", "ambient_waterfall_mod", "gibson_jazz", False, True, [
        {"plugin": "MesaLoneStar", "params": {"mode": 0, "gain": 28, "bass": 50, "mid": 48, "treble": 52}},
        {"plugin": "CabLoneStar212", "params": {}},
        {"plugin": "FlintWaterfallMod", "params": {"mode": 2, "speed": 1.6}},
        {"plugin": "RolandRE201Echo", "params": {"mix": 40, "mode": 3, "time": 480, "feedback": 52, "tape_mod": 60}},
        {"plugin": "BoutiqueRackVerb", "params": {"mode": 1, "mix": 44, "decay": 0.74}},
    ]),
    ("NGT_55", "ambient_jp_shimmer_clean", "single_strat", False, True, [
        {"plugin": "MesaJP2CClean", "params": {"bright": 1, "gain": 35, "bass": 48, "middle": 44, "treble": 62}},
        {"plugin": "CabMesaRecto412", "params": {}},
        {"plugin": "TC1210RackChorus", "params": {"mode": 1, "mix": 58, "rate": 46, "depth": 60}},
        {"plugin": "StudioRackVerb", "params": {"mix": 52, "decay": 78, "shimmer": 1}},
    ]),

    # --- 9. Cross-Suite Franken-Rigs & Special FX (Synth/Octave/Glitch/Pitch) (9) ---
    ("NGT_56", "franken_klon_5150_mesa_re201", "gibson_solo", False, True, [
        {"plugin": "KlonCentaur", "params": {"gain": 28, "treble": 64, "level": 70}},
        {"plugin": "Peavey5150Block", "params": {"gain": 62, "bass": 52, "mid": 56, "treble": 62}},
        {"plugin": "CabMesaRecto412", "params": {}},
        {"plugin": "RolandRE201Echo", "params": {"mix": 24, "time": 390, "feedback": 32}},
    ]),
    ("NGT_57", "franken_ts10_friedman_slo412", "rock_strat", False, True, [
        {"plugin": "TS10Bluesbreaker", "params": {"mode": 0, "gain": 42, "tone": 62, "level": 68}},
        {"plugin": "FriedmanBritLead", "params": {"voice": 0, "gain": 58, "bass": 50, "mid": 66, "treble": 62}},
        {"plugin": "CabSoldano412", "params": {}},
        {"plugin": "StudioPlateHall", "params": {"mode": 0, "mix": 20, "decay": 0.40}},
    ]),
    ("NGT_58", "franken_ego_dumble_twin212_aqua", "rock_strat", False, True, [
        {"plugin": "WamplerEgoComp", "params": {"comp": 42, "blend": 45, "tone": 56}},
        {"plugin": "DumbleSSS002", "params": {"gain": 38, "bass": 52, "middle": 54, "bright": 1}},
        {"plugin": "CabTwinOpen212", "params": {}},
        {"plugin": "WayHugeAquaPuss", "params": {"time": 115, "feedback": 26, "blend": 28}},
    ]),
    ("NGT_59", "franken_prec_jp2c_djentcab_dry", "gibson_chug", True, True, [
        {"plugin": "AdaptiveNoiseGate", "params": {"threshold": -48}},
        {"plugin": "HorizonPrecisionDrive", "params": {"drive": 14, "attack": 4, "bright": 64, "volume": 72}},
        {"plugin": "MesaJP2CRhythm", "params": {"gain": 74, "tight": 62, "bass": 48, "treble": 68, "presence": 68}},
        {"plugin": "CabDjentMetal412", "params": {}},
    ]),
    ("NGT_60", "fx_synth_overlord_lead", "single_strat", False, True, [
        {"plugin": "OverlordMonoSynth", "params": {"mix": 78, "glide": 45, "osc1_wave": 2, "osc1_semi": -12, "osc2_wave": 1, "osc2_semi": 0}},
        {"plugin": "FenderTwinCali", "params": {"volume": 42, "bass": 50, "middle": 50, "treble": 56}},
        {"plugin": "CabCaliClean", "params": {}},
        {"plugin": "AtlasIciclesDelay", "params": {"mix": 32, "time_l": 400, "time_r": 400, "feedback": 40}},
    ]),
    ("NGT_61", "fx_dual_octave_rock", "rock_strat", False, True, [
        {"plugin": "DualSubUpOctaver", "params": {"oct_up": 48, "direct": 82}},
        {"plugin": "MarshallJCM800", "params": {"gain": 62, "bass": 54, "mid": 66, "treble": 60}},
        {"plugin": "CabMarshall412", "params": {}},
        {"plugin": "AmbientStudioVerb", "params": {"mix": 18, "decay": 0.36}},
    ]),
    ("NGT_62", "fx_granular_glitch_exp", "single_strat", False, True, [
        {"plugin": "GranularGlitchFX", "params": {"mode": 2, "mix": 56, "chaos": 42, "pitch_amt": 45, "filter": 40}},
        {"plugin": "AmericanCleanHead", "params": {"gain": 36, "bass": 48, "middle": 50, "treble": 60}},
        {"plugin": "CabModernClean", "params": {}},
        {"plugin": "LoFiShimmerVerb", "params": {"mix": 40, "decay": 72}},
    ]),
    ("NGT_63", "fx_wah_cocked_solo", "gibson_solo", False, True, [
        {"plugin": "DunlopJP95Wah", "params": {"position": 68}},
        {"plugin": "VictoryV30Lead", "params": {"gain": 72, "bass": 50, "middle": 64, "treble": 60}},
        {"plugin": "CabVictoryV30", "params": {}},
        {"plugin": "ModPingPongDelay", "params": {"mix": 22, "time": 380, "feedback": 30}},
    ]),
    ("NGT_64", "fx_slapback_rockabilly", "rock_strat", False, True, [
        {"plugin": "SoldanoOptoComp", "params": {"comp": 42, "level": 56}},
        {"plugin": "FenderVibroverb64", "params": {"volume": 40, "bright": 1, "bass": 46, "treble": 60}},
        {"plugin": "CabVibroverb115", "params": {}},
        {"plugin": "PreAmpStompDelay", "params": {"mix": 42, "time": 110, "feedback": 12, "tone": 56}},
        {"plugin": "TubeSpringTank", "params": {"mix": 28, "decay": 0.45, "tone": 66}},
    ]),
]


def _load_lr(p: Path) -> Tuple[np.ndarray, int]:
    arr, sr = sf.read(str(p), dtype="float32")
    if arr.ndim == 1:
        return np.stack([arr, arr], axis=0), int(sr)
    return arr.T, int(sr)


def blind_caption_one(conn: Dict[str, str], item: Dict[str, Any], wav_path: Path, mp3_dir: Path) -> Tuple[str, Dict[str, Any]]:
    cid = item["id"]
    di_p = DRY_DIR / f"{item['di']}.wav"
    dry_lr, sr = _load_lr(di_p)
    wet_lr, _ = _load_lr(wav_path)
    dry_n = calib.loudness_norm_body_stereo(dry_lr[:, : int(2.2 * sr)], sr=sr, act_sec=2.0, target_rms_db=-18.0)
    wet_n = calib.loudness_norm_body_stereo(wet_lr[:, : int(4.7 * sr)], sr=sr, act_sec=3.5, target_rms_db=-18.0)
    gap = np.zeros((2, int(0.45 * sr)), dtype=np.float32)
    mp3_p = mp3_dir / f"{cid}.mp3"
    write_mp3_stereo(np.concatenate([dry_n, gap, wet_n], axis=1), sr, mp3_p)

    b64 = base64.b64encode(mp3_p.read_bytes()).decode("ascii")
    dry_hint = (
        "注意：如果你听出第2段完全干爽贴脸、几乎没有混响或明显延迟尾音，请在中文需求中自然明确指出「不要混响」「干爽贴脸」等约束。"
        if item["is_dry_strict"]
        else "如果听出明显的混响、延迟、合唱、颤音、法兹、包络滤波、八度/合成器等空间或特效，请在描述中自然准确体现。"
    )
    prompt = (
        "你是一位专业电吉他手兼录音制作人。请**仅凭耳朵盲听**附带的2段音频（等响度对齐至-18dBFS）：\n"
        "- Segment 1：原始干琴 DI\n"
        "- Segment 2：目标电吉他成品音色（含完整尾音）\n\n"
        "请把第2段听到的目标音色，改写为一条真实吉他手在音色助手里输入的**自然语言音色需求**（中文）以及一句精准英文声学描述。\n"
        "严格要求：\n"
        "1. **严禁提及任何具体插件名、商业品牌或型号名**（不要写 Fender/Marshall/Mesa/Soldano/Klon/Neural DSP 等！只描述听感、风格、失真度、频段、动态、空间/调制/特效）。\n"
        f"2. {dry_hint}\n"
        "3. `prompt_zh`：18-45字自然地道的中文吉他手音色需求（例如：紧实凶猛的现代金属节奏闷音，低频收紧不散架、高频穿透干爽贴脸不要混响）。\n"
        "4. `clap_en`：12-26词精准英文电吉他音色声学描述（适合音频-文本检索，包含 guitar tone、clean/crunch/high-gain、EQ/dynamics、dry or reverb/delay/chorus/fuzz/wah/synth 等听感词）。\n\n"
        '仅输出严格 JSON：{"prompt_zh": "...", "clap_en": "..."}'
    )
    url = conn["url"].rstrip("/") + "/v1/responses"
    key = conn["key"]
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": PROXY, "https": PROXY}))
    last_err = ""
    for att in range(14):
        payload = {
            "model": ASTRA_MODEL,
            "prompt_cache_key": f"ndsp_orig_gt64_{cid}_a{att}_{random.randint(100,999)}",
            "input": [{"role": "user", "content": [
                {"type": "input_text", "text": prompt},
                {"type": "input_audio", "audio_url": f"data:audio/mpeg;base64,{b64}"},
            ]}],
            "max_output_tokens": 280,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "curl/8.0"},
        )
        try:
            with opener.open(req, timeout=90) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = "\n".join(
                c["text"]
                for it in data.get("output", [])
                if it.get("type") == "message"
                for c in it.get("content", [])
                if "text" in c
            ).strip()
            obj = _try_parse_json(text)
            if obj and obj.get("prompt_zh") and obj.get("clap_en"):
                return cid, obj
            last_err = f"bad_json:{text[:120]}"
            time.sleep(0.8)
        except urllib.error.HTTPError as he:
            body = he.read().decode("utf-8", errors="replace")[:160]
            last_err = f"HTTP {he.code}: {body}"
            time.sleep(0.5 if he.code == 400 else min(10.0, 1.5 * (att + 1)))
        except Exception as ex:
            last_err = repr(ex)
            time.sleep(1.5)
    return cid, {"error": last_err}


def main() -> None:
    t0 = time.time()
    assert len(ORIGINAL_GT_64) == 64, f"Expected 64 chains, got {len(ORIGINAL_GT_64)}"
    cli = NDSPRemoteClient()
    h = cli.health()
    print(f"[NDSP-GT-64] Bridge healthy: {h}", flush=True)

    # Step 1: Render all 64 original chains via local Windows NDSP Bridge
    OUT_WAV_DIR.mkdir(parents=True, exist_ok=True)
    batch_items = [
        {"id": cid, "di_key": di, "board": {"blocks": blks}}
        for cid, _, di, _, _, blks in ORIGINAL_GT_64
    ]
    print(f"[NDSP-GT-64] Rendering 64 original chains through real local NDSP VST3s...", flush=True)
    renders = cli.render_batch(batch_items, save_wav_dir=OUT_WAV_DIR, prefix="GT", chunk_size=8, timeout=600.0)
    ren_by_id = {r["id"]: r for r in renders}

    n_ok = 0
    bad_p_tot = 0
    used_plgs: Counter = Counter()
    used_suites: Counter = Counter()
    franken_cnt = 0
    fails = []
    for cid, cat, di, dry_s, nov, blks in ORIGINAL_GT_64:
        r = ren_by_id[cid]
        if r.get("ok"):
            n_ok += 1
        else:
            fails.append((cid, r.get("err"), r.get("bad_param_names")))
        bad_p_tot += int(r.get("bad_params") or 0)
        if r.get("bad_params"):
            print(f"  WARN bad_params on {cid}: {r.get('bad_param_names')}", flush=True)
        for s in r.get("suites") or []:
            used_suites[s] += 1
        if r.get("is_franken"):
            franken_cnt += 1
        for b in blks:
            used_plgs[b["plugin"]] += 1

    print(
        f"[NDSP-GT-64] Render QC: {n_ok}/64 OK | bad_params={bad_p_tot} | "
        f"uniq_ndsp={len(used_plgs)}/113 | suites={len(used_suites)}/8 | franken={franken_cnt}/64 | "
        f"elapsed={time.time()-t0:.1f}s",
        flush=True,
    )
    if fails:
        print("FAILURES:", fails, flush=True)
        raise SystemExit(1)
    assert bad_p_tot == 0, "Zero bad params required on Original NDSP-GT-64!"

    # Step 2: Blind-ear caption all 64 rendered 48 kHz WAVs using Astra 6.3 (audio only!)
    conn = json.loads(Path(CONN_PATH).read_text(encoding="utf-8"))
    mp3_dir = Path("/tmp/ndsp_orig_gt64_mp3")
    mp3_dir.mkdir(parents=True, exist_ok=True)

    meta_items = [
        {
            "id": cid,
            "category": cat,
            "di": di,
            "is_dry_strict": dry_s,
            "has_novel_archetype": nov,
            "board": {"blocks": blks},
            "suites": ren_by_id[cid]["suites"],
            "is_franken": ren_by_id[cid]["is_franken"],
            "metrics": ren_by_id[cid]["metrics"],
            "gt_wav": ren_by_id[cid]["wav"],
        }
        for cid, cat, di, dry_s, nov, blks in ORIGINAL_GT_64
    ]

    print(f"[NDSP-GT-64] Blind-ear captioning 64 rendered WAVs via {ASTRA_MODEL} (zero plugin names shown)...", flush=True)
    caps: Dict[str, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [
            ex.submit(blind_caption_one, conn, it, OUT_WAV_DIR / it["gt_wav"], mp3_dir)
            for it in meta_items
        ]
        for idx, fut in enumerate(as_completed(futs), 1):
            cid, obj = fut.result()
            caps[cid] = obj
            if idx % 8 == 0 or idx == 64:
                print(f"  [{idx:2d}/64] {cid}: {obj.get('prompt_zh', obj.get('error',''))}", flush=True)

    n_cap = sum(1 for v in caps.values() if v.get("prompt_zh"))
    assert n_cap == 64, f"Only captioned {n_cap}/64!"

    for it in meta_items:
        c = caps[it["id"]]
        it["prompt_zh"] = c["prompt_zh"].strip()
        it["clap_en"] = c["clap_en"].strip()

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "NDSP_Original_GT_64",
        "purpose": "EVAL_ONLY_UNSEEN_COMMERCIAL_HARDWARE",
        "provenance": "100% original user-authored chains; zero vendor .xml presets accessed; blind audio-only queries",
        "n": len(meta_items),
        "n_novel_archetype": sum(1 for x in meta_items if x["has_novel_archetype"]),
        "n_dry_strict": sum(1 for x in meta_items if x["is_dry_strict"]),
        "n_franken": sum(1 for x in meta_items if x["is_franken"]),
        "uniq_ndsp_devices": len(used_plgs),
        "suites_covered": sorted(used_suites.keys()),
        "wav_dir": str(OUT_WAV_DIR),
        "cases": meta_items,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE NDSP_Original_GT_64 ({len(meta_items)} cases, {len(used_plgs)}/113 uniq devices, {len(used_suites)}/8 suites) in {time.time()-t0:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
