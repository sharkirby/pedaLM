#!/usr/bin/env python3
"""
16-Core Native Linux LV2 Engine on Linux GPU server:
  Part A: MOD Community Heavy-Metal / High-Gain Preset Repair & Musical Filtering
          - Strictly DROPS any board routing mod/delay/reverb BEFORE amp/drive ("箱头前面进周边删掉")
          - Repairs all dead default knobs (MetalTone.DIST, CollisionDrive.LEVEL/GATE, GxEpic.BOOST, etc.)
          - Enforces closed-loop Musical Guitar Anti-Clip/Anti-Fizz Gate (Peak<=10dB, Crest>=4.2dB,
            Air<=12%, Flatness<=0.18, THD<=62%, mandatory Cab) + High-Gain Gate!
  Part B: Full-Library Multi-Style Neural DSP -> MOD Desktop LV2 Acoustic Fitting
          - Fits all extracted local NDSP presets across all 7 style buckets (Plan A v5_124 + Plan B 136-pool)
          - Strictly canonical post-amp/post-cab topologies only + Musical Anti-Clip/Anti-Fizz Gate!

Run on Linux GPU server (CPU only, 0 GPU usage):
  LD_PRELOAD=/data/local/guitar_oia_train/lv2_env/libdet_rng.so \
  /data/local/guitar_oia_train/venv/bin/python \
  /data/local/guitar_oia_train/scripts/fit_ndsp_and_repair_community_linux.py --workers 16
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import multiprocessing
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path("/data/local/guitar_oia_train")
sys.path.insert(0, str(ROOT / "lv2_env"))
import lv2_engine_linux as eng  # type: ignore
import sp_dsl  # type: ignore

WORK_DIR = ROOT / "dataset" / "high_gain_ndsp_expansion"
NDSP_TARGET_DIR = WORK_DIR / "ndsp_targets"
DI_DIR = ROOT / "di_bank"

COMM_ALL_PATH = ROOT / "legacy_win_pipeline" / "catalog" / "mod_community_pedalboards_all.json"
MASTER_RUNNABLE_PATH = ROOT / "legacy_win_pipeline" / "local_presets_processed" / "master_runnable_pedalboards.jsonl"
CATALOG_136_PATH = WORK_DIR / "plugin_catalog_136.json"

DI_FILES = {
    "gibson_chug": "Gibson_chug.wav",
    "gibson_solo": "Gibson_rock_solo.wav",
    "rock_strat": "Rock_strat.wav",
    "funk_strat": "Funk_strat.wav",
    "gibson_jazz": "Gibson_jazz.wav",
    "finger_bass": "fingering_bass.wav",
}

# 12 Plan B Guitarix High-Gain Extras
PLAN_B_URIS = {
    "http://guitarix.sourceforge.net/plugins/gx_jcm800pre_#_jcm800pre_",
    "http://guitarix.sourceforge.net/plugins/gx_jcm800pre_#_jcm800pre_st",
    "http://guitarix.sourceforge.net/plugins/gxmetal_amp#metal_amp",
    "http://guitarix.sourceforge.net/plugins/gxmetal_head#metal_head",
    "http://guitarix.sourceforge.net/plugins/gx_mbdistortion_#_mbdistortion_",
    "http://guitarix.sourceforge.net/plugins/gx_shakatube_#_shakatube_",
    "http://guitarix.sourceforge.net/plugins/gx_rat_#_rat_",
    "http://guitarix.sourceforge.net/plugins/gxbooster#booster",
    "http://guitarix.sourceforge.net/plugins/gx_amp#GUITARIX",
    "http://guitarix.sourceforge.net/plugins/gx_amp_stereo#GUITARIX_ST",
    "http://guitarix.sourceforge.net/plugins/gxts9#ts9sim",
    "http://guitarix.sourceforge.net/plugins/gx_studiopre_#_studiopre_",
}

URI_ALIASES: Dict[str, str] = {
    "http://moddevices.com/plugins/mod-devel/DS1": "https://github.com/davemollen/dm-DS1",
    "http://moddevices.com/plugins/caps/CabinetIV": "http://guitarix.sourceforge.net/plugins/gx_ultracab_#_ultracab_",
    "http://moddevices.com/plugins/mod-devel/cabsim": "http://guitarix.sourceforge.net/plugins/gx_ultracab_#_ultracab_",
    "http://moddevices.com/plugins/mod-devel/cabsim-IR-loader": "http://guitarix.sourceforge.net/plugins/gx_ultracab_#_ultracab_",
    "http://moddevices.com/plugins/mod-devel/cabsim-modern": "http://guitarix.sourceforge.net/plugins/gx_ultracab_#_ultracab_",
    "http://moddevices.com/plugins/mod-devel/marsh-1960-cabsim": "http://guitarix.sourceforge.net/plugins/gx_ultracab_#_ultracab_",
    "http://moddevices.com/plugins/mod-devel/faIR-cabsim": "http://guitarix.sourceforge.net/plugins/gx_ultracab_#_ultracab_",
    "http://moddevices.com/plugins/mod-devel/cabsim-bass": "http://guitarix.sourceforge.net/plugins/gx_ultracab_#_ultracab_",
    "http://VeJaPlugins.com/plugins/Release/onyx": "http://guitarix.sourceforge.net/plugins/gx_jcm800pre_#_jcm800pre_",
    "http://aidadsp.cc/plugins/aidadsp-bundle/rt-neural-jcvm": "http://guitarix.sourceforge.net/plugins/gx_jcm800pre_#_jcm800pre_",
    "http://aidadsp.cc/plugins/aidadsp-bundle/rt-neural-tweaker": "http://guitarix.sourceforge.net/plugins/gx_epic_#_epic_",
    "http://moddevices.com/plugins/caps/Plate": "urn:dragonfly:plate",
    "http://moddevices.com/plugins/caps/PlateX2": "urn:dragonfly:plate",
    "http://calf.sourceforge.net/plugins/Reverb": "urn:dragonfly:hall",
    "http://moddevices.com/plugins/tap/reverb": "urn:dragonfly:room",
    "http://moddevices.com/plugins/mod-devel/NoiseGate": "http://hippie.lt/lv2/gate",
    "http://moddevices.com/plugins/caps/Noisegate": "http://hippie.lt/lv2/gate",
    "http://rakarrack.sourceforge.net/effects.html#dist": "https://github.com/brummer10/MetalTone",
    "http://rakarrack.sourceforge.net/effects.html#StompBox_fuzz": "http://guitarix.sourceforge.net/plugins/gx_KnightFuzz_#_KnightFuzz_",
}

# Musical high-gain sweetspots (articulate & fierce, avoiding digital brickwalling!)
HIGH_GAIN_SWEETSPOTS: Dict[str, Dict[str, float]] = {
    "CollisionDrive": {"DRIVE": 0.66, "LEVEL": 2.8, "BRIGHT": 0.62, "ATTACK": 3.0, "GATE": -74.0},
    "MetalTone": {"DIST": 0.80, "LEVEL": 0.64, "LOW": 0.54, "MIDDLE": 0.50, "MIDFREQ": 0.50, "HIGH": 0.58},
    "dm-TubeScreamer": {"drive": 0.22, "tone": 0.64, "level": 0.82},
    "GxTubeScreamer": {"DRIVE": 0.22, "TONE": 0.64, "LEVEL": 0.82},
    "GxSD1": {"DRIVE": 0.35, "TONE": 650.0, "LEVEL": 1.8},
    "GxBooster": {"fslider0_": 4.5, "fslider1_": 4.5},
    "dm-Rat": {"distortion": 0.78, "filter": 0.44, "volume": 0.68},
    "GxRat": {"DRIVE": 0.76, "TONE": 0.56, "LEVEL": 1.5},
    "dm-Shredmaster": {"gain": 0.82, "bass": 0.54, "contour": 0.52, "treble": 0.60, "volume": 0.62},
    "dm-DS1": {"dist": 0.78, "tone": 0.52, "level": 0.68},
    "GxEpic": {"GAIN": 0.86, "BOOST": 1.0, "TONE": 0.58, "VOLUME": 0.52},
    "GxBottleRocket": {"GAIN": 0.84, "BASS": 0.50, "TREBLE": 0.60, "VOLUME": 0.54},
    "GxCreamMachine": {"VOLUME": 0.82, "BASS": 0.50, "TREBLE": 0.60, "LEVEL": 0.52},
    "GxHotBox": {"GAIN": 0.84, "BASS": 0.50, "TREBLE": 0.60, "VOLUME": 0.42},
    "GxTubeDistortion": {"INPUT": 0.74, "OUTPUT": 0.60},
    "GxShakaTube": {"DRIVE": 0.74, "TONE": 0.58, "VOLUME": 0.50},
    # Note: Gxjcm800pre calibrated to P6v=0.82, GAIN=4.0 (articulate metal instead of brickwall GAIN=10!)
    "Gxjcm800pre": {"P6v": 0.82, "GAIN": 4.0, "WET_DRY": 85.0, "Bass": 0.48, "Middle": 0.56, "Treble": 0.64},
    "Gxjcm800preST": {"P6v": 0.82, "GAIN": 4.0, "WET_DRY": 85.0, "Bass": 0.48, "Middle": 0.56, "Treble": 0.64},
    "GxMetalAmp": {"DRIVE": 13.5, "PREGAIN": 3.5, "GAIN1": -2.0, "TONE": 0.56},
    "GxMetalHead": {"DRIVE": 0.55, "PREGAIN": 1.0, "GAIN1": -6.0, "TONE": 0.52},
    "GxMultiBandDistortion": {"DRIVE1": 0.30, "DRIVE2": 0.58, "DRIVE3": 0.78, "DRIVE4": 0.70, "DRIVE5": 0.38, "GAIN": -10.0},
    "GxAmplifier-X": {"MasterGain": -2.0, "PreGain": 8.0, "Distortion": 36.0, "Drive": 0.76, "Bass": 0.48, "Middle": 0.56, "Treble": 0.64, "Presence": 5.0},
    "GxAmplifier-Stereo-X": {"MasterGain": -2.0, "PreGain": 8.0, "Distortion": 36.0, "Drive": 0.76, "Bass": 0.48, "Middle": 0.56, "Treble": 0.64, "Presence": 5.0},
    "GxPlexi": {"VOLUME": 0.82, "MASTER": 0.60, "BASS": 0.48, "MID": 0.58, "TREBLE": 0.62, "PRESENSE": 0.45},
    "GxLiquidDrive": {"DRIVE": 0.78, "TONE": 0.58, "LEVEL": 0.62},
    "GxUltraCab": {"SIZE": 0.54, "GAIN": 0.46, "MIDS": 0.55, "PUNCH": 0.60, "RESONANCE": 0.40, "TOP": 0.54},
    "abGate": {"threshold": -46.0, "attack": 1.5, "hold": 30.0, "decay": 85.0, "gaterange": -65.0},
    "Dragonfly Room Reverb": {"dry_level": 88.0, "early_level": 7.0, "late_level": 9.0, "decay": 0.65},
    "Dragonfly Plate Reverb": {"dry_level": 86.0, "early_level": 6.0, "late_level": 12.0, "decay": 0.95},
    "Dragonfly Hall Reverb": {"dry_level": 84.0, "early_level": 6.0, "late_level": 14.0, "decay": 1.4},
    "TAP Stereo Echo": {"l_delay": 340.0, "r_delay": 340.0, "l_fb": 22.0, "r_fb": 22.0, "l_haas": 0.0, "r_haas": 0.0},
}

SAFE_LIMITS: Dict[str, Dict[str, Tuple[float, float]]] = {
    "GxMetalHead": {"DRIVE": (0.15, 0.68), "PREGAIN": (-6.0, 3.0), "GAIN1": (-16.0, -2.0)},
    "Gxjcm800pre": {"P6v": (0.45, 0.92), "GAIN": (-6.0, 9.0)},
    "Gxjcm800preST": {"P6v": (0.45, 0.92), "GAIN": (-6.0, 9.0)},
    "GxMetalAmp": {"DRIVE": (6.0, 18.0), "PREGAIN": (-4.0, 9.0), "GAIN1": (-10.0, 2.0)},
}

# Role classification for strict pre-amp time/mod FX rejection!
TIME_MOD_TOKENS = [
    "reverb", "verb", "roomy", "plate", "hall", "room", "shiroverb", "caps/plate",
    "delay", "echo", "modulay", "scape", "bollie", "tap_echo",
    "chorus", "flanger", "phaser", "tremolo", "vibrato", "rotary", "leslie", "autopan", "shimmer",
]
AMP_DRIVE_TOKENS = [
    "jcm800", "metalamp", "metalhead", "gxamplifier", "gxepic", "bottlerocket", "creammachine",
    "hotbox", "plexi", "studiopre", "svt", "vbass", "supersonic", "blueamp", "uvox", "boobtube",
    "metaltone", "collisiondrive", "dm-rat", "gxrat", "shredmaster", "dm-ds1", "shakatube",
    "tubedistortion", "multiband", "liquiddrive", "guvnor", "sd2lead", "bajatubedriver",
    "bigmuff", "muff", "fuzz", "ds1", "dist", "onyx", "rt-neural", "amp",
]
CLEAN_AMP_ONLY = {"GxSupersonic", "GxBlueAmp", "GxBoobTube", "GxUVox30"}
HEAVY_PLUGINS = {
    "Gxjcm800pre", "Gxjcm800preST", "GxMetalAmp", "GxMetalHead", "GxMultiBandDistortion",
    "GxShakaTube", "GxRat", "GxBooster", "GxAmplifier-X", "GxAmplifier-Stereo-X",
    "MetalTone", "CollisionDrive", "dm-Rat", "dm-Shredmaster", "dm-DS1",
    "GxEpic", "GxBottleRocket", "GxHotBox", "GxCreamMachine", "GxTubeDistortion",
    "GxLiquidDrive", "GxSD1", "dm-TubeScreamer", "GxTubeScreamer", "GxPlexi",
    "GxGuvnor", "GxSD2Lead", "GxKnightFuzz", "Open Big Muff", "dm-BigMuff", "GxBaJaTubeDriver",
}
METAL_KW = [
    "metal", "high gain", "high-gain", "highgain", "djent", "thrash", "heavy", "jcm", "800",
    "5150", "6505", "rectif", "mesa", "soldano", "engl", "peavey", "marshall", "shred",
    "doom", "stoner", "sludge", "chug", "core", "death", "hard rock", "distortion", "fuzz",
    "rat", "muff", "plexi", "punk", "grunge", "metallica", "pantera", "slayer", "megadeth",
    "sabbath", "van halen", "ozzy", "brutal", "aggressive", "zone", "violence",
]
NOISE_KW = ["test", "issue", "problem", "demo", "cv ", "midi", "trigger", "synth", "reggae", "bass clean", "acoustic", "vocal", "ambient", "clean", "pad", "drone", "shimmer"]

SLOT_RULES = [
    ("gate", ["abgate", "gate"]),
    ("comp", ["comp", "limiter"]),
    ("boost", ["gxbooster", "microamp", "collisiondrive", "tubescreamer", "gxts9", "gxsd1", "centaur"]),
    ("drive", ["metaltone", "dm-rat", "gxrat", "shredmaster", "dm-ds1", "shakatube", "tubedistortion",
               "multiband", "liquiddrive", "guvnor", "sd2lead", "bajatubedriver", "muff", "fuzz", "ojd", "clubdrive"]),
    ("amp", ["jcm800", "metalamp", "metalhead", "gxamplifier", "gxepic", "bottlerocket", "creammachine",
             "hotbox", "plexi", "studiopre", "svt", "vbass", "supersonic", "blueamp", "uvox", "boobtube"]),
    ("cab", ["ultracab", "gxcab", "cabinet"]),
    ("eq", ["eq", "filter", "tonestack"]),
    ("mod", ["chorus", "flanger", "phaser", "tremolo", "vibrato", "rotary"]),
    ("delay", ["delay", "echo", "modulay", "scape", "bollie"]),
    ("reverb", ["reverb", "verb", "roomy", "plate", "hall", "room", "shiroverb"]),
]
SLOT_RANK = {name: i for i, (name, _) in enumerate(SLOT_RULES)}


def _is_time_mod(s: str) -> bool:
    low = s.lower()
    if "gate" in low or "cab" in low:
        return False
    return any(k in low for k in TIME_MOD_TOKENS)


def _is_amp_or_heavy_drive(s: str) -> bool:
    low = s.lower()
    if "cab" in low:
        return False
    return any(k in low for k in AMP_DRIVE_TOKENS)


def _slot_of(name: str) -> str:
    low = name.lower()
    for slot, kws in SLOT_RULES:
        if any(k in low for k in kws):
            return slot
    return "eq"


def _make_sine_probe(freq_hz: float = 220.0, duration_sec: float = 0.5, sr: int = 48000, peak_dbfs: float = -10.0) -> np.ndarray:
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    amp = 10.0 ** (peak_dbfs / 20.0)
    sig = (amp * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)
    fn = min(int(0.01 * sr), n // 4)
    sig[:fn] *= np.linspace(0.0, 1.0, fn, dtype=np.float32)
    sig[-fn:] *= np.linspace(1.0, 0.0, fn, dtype=np.float32)
    return np.vstack([sig, sig])


def compute_thd(wet_sine_lr: np.ndarray, freq_hz: float = 220.0, sr: int = 48000) -> Tuple[float, float]:
    mono = 0.5 * (wet_sine_lr[0].astype(np.float64) + wet_sine_lr[1].astype(np.float64))
    s0 = min(int(0.15 * sr), len(mono) // 4)
    s1 = max(s0 + 2048, len(mono) - int(0.05 * sr))
    seg = mono[s0:s1]
    seg = seg - np.mean(seg)
    if len(seg) < 1024 or float(np.sqrt(np.mean(seg ** 2))) < 1e-6:
        return 0.0, 0.0
    win = np.hanning(len(seg))
    spec = np.abs(np.fft.rfft(seg * win)) ** 2
    freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)

    def be(c: float, bw: float = 20.0) -> float:
        return float(np.sum(spec[(freqs >= c - bw) & (freqs <= c + bw)]))

    e1 = be(freq_hz)
    if e1 <= 1e-18:
        return 0.0, 0.0
    eh, ehi = 0.0, 0.0
    for k in range(2, 16):
        fk = k * freq_hz
        if fk >= sr * 0.45:
            break
        ek = be(fk)
        eh += ek
        if k >= 3:
            ehi += ek
    tot = e1 + eh + 1e-18
    return round(100.0 * math.sqrt(eh / tot), 1), round(100.0 * math.sqrt(ehi / tot), 1)


def compute_guitar_qc_metrics(
    wet_lr: np.ndarray,
    dry_lr: np.ndarray,
    sr: int = 48000,
    active_sec: float = 2.6,
    thd_pct: Optional[float] = None,
    hi_thd_pct: Optional[float] = None,
) -> Dict[str, Any]:
    eps = 1e-12
    start_n = min(int(0.10 * sr), max(0, wet_lr.shape[1] // 8))
    n_act = min(wet_lr.shape[1], int(active_sec * sr))
    n_dry = min(dry_lr.shape[1], n_act)
    act = np.nan_to_num(wet_lr[:, start_n:n_act].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    tail = wet_lr[:, n_act:].astype(np.float64) if wet_lr.shape[1] > n_act + 100 else np.zeros((2, 1), dtype=np.float64)
    dry_act = dry_lr[:, start_n:n_dry].astype(np.float64)

    mono = 0.5 * (act[0] + act[1])
    dry_mono = 0.5 * (dry_act[0] + dry_act[1])
    tail_mono = 0.5 * (tail[0] + tail[1])

    dc_offset = float(abs(np.mean(mono)))
    mono_ac = mono - np.mean(mono)

    # Active-frame gating (handles palm-mute gaps faithfully!)
    frame_n = int(0.05 * sr)
    a_chunks, d_chunks = [], []
    if len(mono_ac) >= frame_n and len(dry_mono) >= frame_n:
        nf = min(len(mono_ac), len(dry_mono)) // frame_n
        d_fr = np.array([math.sqrt(float(np.mean(dry_mono[i * frame_n:(i + 1) * frame_n] ** 2)) + eps) for i in range(nf)])
        thr = float(np.max(d_fr)) * 0.15
        for i in range(nf):
            if d_fr[i] >= thr:
                a_chunks.append(mono_ac[i * frame_n:(i + 1) * frame_n])
                d_chunks.append(dry_mono[i * frame_n:(i + 1) * frame_n])
    asig = np.concatenate(a_chunks) if a_chunks else mono_ac
    dsig = np.concatenate(d_chunks) if d_chunks else dry_mono

    rms = float(np.sqrt(np.mean(asig ** 2)) + eps)
    p999 = float(np.percentile(np.abs(asig), 99.9) + eps)
    raw_peak = float(np.max(np.abs(act)) + eps)
    rms_db = 20.0 * math.log10(rms)
    peak_db = 20.0 * math.log10(raw_peak)
    wet_crest_db = 20.0 * math.log10(p999) - rms_db

    d_rms = float(np.sqrt(np.mean(dsig ** 2)) + eps)
    d_p999 = float(np.percentile(np.abs(dsig), 99.9) + eps)
    dry_crest_db = 20.0 * math.log10(d_p999) - 20.0 * math.log10(d_rms)
    dyn_comp_db = dry_crest_db - wet_crest_db

    tail_rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(tail_mono ** 2)) + eps))
    tail_vs_body_db = tail_rms_db - rms_db

    # Spectral profile + flatness
    n_fft, hop = 2048, 1024
    win = np.hanning(n_fft)
    mags = []
    for s in range(0, max(1, len(mono_ac) - n_fft + 1), hop):
        seg = mono_ac[s:s + n_fft]
        if len(seg) == n_fft:
            mags.append(np.abs(np.fft.rfft(seg * win)))
    mag = np.mean(mags, axis=0) if mags else np.abs(np.fft.rfft(mono_ac))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr) if mags else np.fft.rfftfreq(len(mono_ac), d=1.0 / sr)
    psd = mag ** 2
    ps = float(np.sum(psd)) + eps
    flatness = float(np.exp(np.mean(np.log(mag + eps))) / (np.mean(mag) + eps))
    centroid_hz = float(np.sum(freqs * mag) / (float(np.sum(mag)) + eps))
    hf_2_6k = 100.0 * float(np.sum(psd[(freqs >= 2000.0) & (freqs < 6000.0)])) / ps
    bands = {
        "sub_lt80": round(100.0 * float(np.sum(psd[(freqs >= 20) & (freqs < 80)])) / ps, 1),
        "low_80_200": round(100.0 * float(np.sum(psd[(freqs >= 80) & (freqs < 200)])) / ps, 1),
        "mud_200_500": round(100.0 * float(np.sum(psd[(freqs >= 200) & (freqs < 500)])) / ps, 1),
        "mid_500_2k": round(100.0 * float(np.sum(psd[(freqs >= 500) & (freqs < 2000)])) / ps, 1),
        "presence_2k_5k": round(100.0 * float(np.sum(psd[(freqs >= 2000) & (freqs < 5000)])) / ps, 1),
        "air_5k_12k": round(100.0 * float(np.sum(psd[(freqs >= 5000) & (freqs < 12000)])) / ps, 1),
    }

    # Strict Musical Guitar Anti-Clip / Anti-Fizz / Anti-Noise Gate
    bad_reasons = []
    if not math.isfinite(rms_db) or rms_db < -48.0:
        bad_reasons.append(f"silent({rms_db:.1f}dB)")
    if peak_db > 10.0:
        bad_reasons.append(f"clip_peak({peak_db:.1f}dB)")
    if dc_offset > 0.12:
        bad_reasons.append(f"dc_offset({dc_offset:.2f})")
    if wet_crest_db < 4.2:
        bad_reasons.append(f"brickwall_mush(crest={wet_crest_db:.2f}dB)")
    if bands["air_5k_12k"] > 12.0:
        bad_reasons.append(f"harsh_fizz(air={bands['air_5k_12k']:.1f}%)")
    if flatness > 0.18:
        bad_reasons.append(f"noise_wall(flat={flatness:.3f})")
    if tail_vs_body_db > 1.0:
        bad_reasons.append(f"runaway_tail({tail_vs_body_db:.1f}dB)")
    if thd_pct is not None and thd_pct > 62.0:
        bad_reasons.append(f"over_distorted_noise(thd={thd_pct:.1f}%)")

    musical_qc_pass = len(bad_reasons) == 0
    high_gain_pass = (
        musical_qc_pass
        and wet_crest_db <= 9.6
        and dyn_comp_db >= 5.8
        and (hf_2_6k >= 2.2 or (thd_pct is not None and thd_pct >= 22.0))
    )

    return {
        "rms_db": round(rms_db, 2),
        "peak_db": round(peak_db, 2),
        "dc_offset": round(dc_offset, 4),
        "wet_crest_db": round(wet_crest_db, 2),
        "dry_crest_db": round(dry_crest_db, 2),
        "dyn_comp_db": round(dyn_comp_db, 2),
        "hf_2_6k_pct": round(hf_2_6k, 2),
        "centroid_hz": round(centroid_hz, 1),
        "flatness": round(flatness, 4),
        "tail_vs_body_db": round(tail_vs_body_db, 1),
        "bands_pct": bands,
        "thd_pct": thd_pct,
        "high_order_thd_pct": hi_thd_pct,
        "musical_qc_pass": musical_qc_pass,
        "high_gain_pass": high_gain_pass,
        "bad_reasons": bad_reasons,
    }


def mr_stft_24k(a_24k: np.ndarray, b_24k: np.ndarray, active_sec: float = 2.6, sr: int = 24000) -> float:
    n = min(len(a_24k), len(b_24k), int(active_sec * sr))
    s0 = min(int(0.10 * sr), n // 6)
    a = a_24k[s0:n].astype(np.float32)
    b = b_24k[s0:n].astype(np.float32)
    a = a - np.mean(a)
    b = b - np.mean(b)
    a = a / (np.sqrt(np.mean(a ** 2)) + 1e-8)
    b = b / (np.sqrt(np.mean(b ** 2)) + 1e-8)
    tot = 0.0
    for n_fft in (256, 1024):
        hop = n_fft // 2
        win = np.hanning(n_fft).astype(np.float32)
        nf = max(1, (len(a) - n_fft) // hop)
        if len(a) >= n_fft:
            idx = np.arange(n_fft)[None, :] + (np.arange(nf) * hop)[:, None]
            sa = np.log1p(np.abs(np.fft.rfft(a[idx] * win[None, :], axis=1)))
            sb = np.log1p(np.abs(np.fft.rfft(b[idx] * win[None, :], axis=1)))
            tot += float(np.mean(np.abs(sa - sb)))
    return tot / 2.0


def to_24k_mono(lr48: np.ndarray) -> np.ndarray:
    m = 0.5 * (lr48[0].astype(np.float32) + lr48[1].astype(np.float32))
    n2 = (len(m) // 2) * 2
    return 0.5 * (m[0:n2:2] + m[1:n2:2])


def load_di_48k(path: Path, max_sec: float = 2.6, tail_sec: float = 0.8) -> Tuple[np.ndarray, int, float]:
    import wave
    with wave.open(str(path), "rb") as w:
        ch, sw, sr, nf = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(nf)
    if sw == 3:
        a = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        x = (a[:, 0].astype(np.int32) | (a[:, 1].astype(np.int32) << 8) | (a[:, 2].astype(np.int32) << 16))
        x = np.where(x >= 0x800000, x - 0x1000000, x).astype(np.float32) / 8388608.0
    else:
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    x = x.reshape(-1, ch)
    lr = np.vstack([x[:, 0], x[:, 0]]) if ch == 1 else np.vstack([x[:, 0], x[:, 1]])
    max_n = int(max_sec * sr)
    if lr.shape[1] > max_n:
        lr = lr[:, :max_n].copy()
        fn = min(int(0.02 * sr), lr.shape[1])
        lr[:, -fn:] *= np.linspace(1.0, 0.0, fn, dtype=np.float32)
    act_sec = lr.shape[1] / float(sr)
    pk = float(np.max(np.abs(lr)) + 1e-12)
    lr = (lr * ((10.0 ** (-8.0 / 20.0)) / pk)).astype(np.float32)
    lr = np.hstack([lr, np.zeros((2, int(tail_sec * sr)), dtype=np.float32)])
    return lr, sr, act_sec


# ---------------------------------------------------------------------------
# Worker Globals (initialized once per process!)
# ---------------------------------------------------------------------------

_W_HOST: Optional[eng.LV2LinuxEngine] = None
_W_DIS: Dict[str, Tuple[np.ndarray, int, float]] = {}
_W_SINE: Optional[np.ndarray] = None
_W_CAT136: Dict[str, Dict[str, Any]] = {}


def _init_worker() -> None:
    global _W_HOST, _W_DIS, _W_SINE, _W_CAT136
    _W_HOST = eng.LV2LinuxEngine(sample_rate=48000)
    for dk, fname in DI_FILES.items():
        fp = DI_DIR / fname
        if fp.exists():
            _W_DIS[dk] = load_di_48k(fp, max_sec=2.6, tail_sec=0.8)
    _W_SINE = _make_sine_probe(220.0, 0.5, 48000, -10.0)
    if CATALOG_136_PATH.exists():
        _W_CAT136 = json.loads(CATALOG_136_PATH.read_text(encoding="utf-8"))


def _clamp_blocks(blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for b in blocks:
        meta = _W_HOST.resolve(b.get("uri") or b["plugin"])
        by_sym = {p["symbol"].lower(): p for p in meta["ports"] if p["kind"] == eng.PORT_CTRL_IN}
        lims = SAFE_LIMITS.get(meta["name"], {})
        cp: Dict[str, float] = {}
        for k, v in (b.get("params") or {}).items():
            pi = by_sym.get(k.lower())
            if pi is None:
                continue
            fv = float(v)
            if pi.get("min") is not None:
                fv = max(float(pi["min"]), fv)
            if pi.get("max") is not None:
                fv = min(float(pi["max"]), fv)
            if pi["symbol"] in lims:
                lo, hi = lims[pi["symbol"]]
                fv = max(lo, min(hi, fv))
            cp[pi["symbol"]] = round(fv, 4)
        out.append({"plugin": meta["name"], "uri": meta["uri"], "params": cp})
    return out


def _blocks_to_dsl(blocks: List[Dict[str, Any]]) -> str:
    board = {"topology": "serial", "blocks": blocks}
    return sp_dsl.board_json_to_sp_dsl(board)


# ---------------------------------------------------------------------------
# Part A: Community Heavy-Metal Repair & Verification Worker
# ---------------------------------------------------------------------------

def _repair_one_community_board(item: Dict[str, Any]) -> Dict[str, Any]:
    di_lr, sr, act_sec = _W_DIS["gibson_chug"]
    blocks = _clamp_blocks(item["blocks"])

    def eval_chain(blks: List[Dict[str, Any]]) -> Dict[str, Any]:
        wet = _W_HOST.run_serial_chain(blks, di_lr)
        swet = _W_HOST.run_serial_chain(blks, _W_SINE)
        thd, hi_thd = compute_thd(swet, 220.0, sr)
        return compute_guitar_qc_metrics(wet, di_lr, sr=sr, active_sec=act_sec, thd_pct=thd, hi_thd_pct=hi_thd)

    try:
        m = eval_chain(blocks)
    except Exception as e:
        return {"ok": False, "id": item["id"], "reason": f"lv2_err:{e}"}

    # Up to 3 automatic physics calibration steps: cool down if clipped/brickwalled, push if too mild!
    GAIN_KNOBS = {"GAIN", "DRIVE", "DIST", "dist", "distortion", "gain", "P6v", "VOLUME", "INPUT", "PREGAIN", "Distortion", "Drive"}
    OUT_KNOBS = {"LEVEL", "GAIN1", "MasterGain", "OUTPUT", "volume", "level"}

    for _step in range(3):
        if m["high_gain_pass"]:
            break
        changed = False
        too_hot = (m["wet_crest_db"] < 4.2) or (m["peak_db"] > 10.0) or (m["thd_pct"] is not None and m["thd_pct"] > 62.0) or (m["bands_pct"]["air_5k_12k"] > 12.0)
        too_mild = (not too_hot) and (m["wet_crest_db"] > 9.6 or m["dyn_comp_db"] < 5.8 or (m["hf_2_6k_pct"] < 2.2 and (m["thd_pct"] or 0) < 22.0))

        for b in blocks:
            meta = _W_HOST.resolve(b["uri"])
            by_sym = {p["symbol"]: p for p in meta["ports"] if p["kind"] == eng.PORT_CTRL_IN}
            if too_hot:
                for k in list(b["params"].keys()):
                    if k in GAIN_KNOBS or k in OUT_KNOBS:
                        pi = by_sym.get(k)
                        if pi and pi["max"] > pi["min"]:
                            span = pi["max"] - pi["min"]
                            b["params"][k] = round(max(pi["min"], b["params"][k] - 0.14 * span), 3)
                            changed = True
                if b["plugin"] == "GxUltraCab" and m["bands_pct"]["air_5k_12k"] > 12.0:
                    b["params"]["TOP"] = round(max(0.20, b["params"].get("TOP", 0.54) - 0.14), 3)
                    changed = True
            elif too_mild:
                for k in list(b["params"].keys()):
                    if k in GAIN_KNOBS:
                        pi = by_sym.get(k)
                        if pi and pi["max"] > pi["min"]:
                            span = pi["max"] - pi["min"]
                            b["params"][k] = round(min(pi["max"], b["params"][k] + 0.14 * span), 3)
                            changed = True
                if b["plugin"] == "CollisionDrive":
                    b["params"]["LEVEL"] = round(min(4.0, b["params"].get("LEVEL", 2.0) + 1.0), 3)
                    changed = True
                if b["plugin"] == "GxEpic":
                    b["params"]["BOOST"] = 1.0
                    changed = True
        if not changed:
            break
        blocks = _clamp_blocks(blocks)
        try:
            m = eval_chain(blocks)
        except Exception as e:
            return {"ok": False, "id": item["id"], "reason": f"lv2_err:{e}"}

    if not m["high_gain_pass"]:
        return {"ok": False, "id": item["id"], "reason": "gate_fail:" + ",".join(m["bad_reasons"] or [f"crest={m['wet_crest_db']},comp={m['dyn_comp_db']},hf={m['hf_2_6k_pct']},thd={m['thd_pct']}"])}

    plan = "plan_b" if any(b["uri"] in PLAN_B_URIS for b in blocks) else "plan_a"
    return {
        "ok": True,
        "id": item["id"],
        "source": item["source"],
        "title": item["title"],
        "style_bucket": "guitar_high_gain",
        "instrument_family": "electric guitar",
        "di_key": "gibson_chug",
        "di_file": "Gibson_chug.wav",
        "plan": plan,
        "blocks": blocks,
        "dsl": _blocks_to_dsl(blocks),
        "metrics": m,
    }


def collect_and_filter_community_metal(cat136: Dict[str, Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Harvest heavy-metal community boards, STRICTLY dropping pre-amp mod/delay/reverb boards & clean contamination."""
    by_uri = cat136
    stats = Counter()
    candidates: List[Dict[str, Any]] = []
    seen_sigs = set()

    # 1. Local runnable master boards (have real edges!)
    if MASTER_RUNNABLE_PATH.exists():
        for line in MASTER_RUNNABLE_PATH.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            b = json.loads(line)
            if b.get("is_parallel"):
                continue
            title = b.get("title") or b.get("bundle_name") or ""
            low_t = title.lower()
            raw_b = b.get("blocks", {})
            raw_list = list(raw_b.values()) if isinstance(raw_b, dict) else list(raw_b)
            raw_blocks = [x for x in raw_list if isinstance(x, dict) and x.get("enabled", True)]
            if not raw_blocks:
                continue

            # Check actual edge order for time/mod BEFORE amp/drive!
            edges = b.get("edges", [])
            adj: Dict[str, List[str]] = {}
            for e in edges:
                if isinstance(e, (list, tuple)) and len(e) >= 2:
                    u = str(e[0]).split("/")[0]
                    v = str(e[1]).split("/")[0]
                    adj.setdefault(u, []).append(v)
                elif isinstance(e, dict):
                    adj.setdefault(str(e.get("from_node", "")), []).append(str(e.get("to_node", "")))
            node_uri = {str(x.get("instance", "")): str(x.get("uri", "")) + " " + str(x.get("name", "")) for x in raw_blocks}

            # BFS reachability: if any time/mod node can reach an amp/heavy-drive node -> DROP!
            has_pre_amp_space = False
            for src_id, src_txt in node_uri.items():
                if _is_time_mod(src_txt):
                    vis, q = set(), [src_id]
                    while q:
                        cur = q.pop(0)
                        for nxt in adj.get(cur, []):
                            if nxt in vis:
                                continue
                            vis.add(nxt)
                            if _is_amp_or_heavy_drive(node_uri.get(nxt, "")):
                                has_pre_amp_space = True
                                break
                            q.append(nxt)
                    if has_pre_amp_space:
                        break
            if has_pre_amp_space:
                stats["dropped_pre_amp_mod_space"] += 1
                continue

            # Map blocks into 136-catalog
            mapped = []
            for x in raw_blocks:
                uri = URI_ALIASES.get(x.get("uri", ""), x.get("uri", ""))
                meta = by_uri.get(uri)
                if not meta:
                    continue
                params = dict(x.get("params") or {})
                # Repair dead default knobs on high-gain blocks!
                if meta["name"] in HIGH_GAIN_SWEETSPOTS:
                    sw = HIGH_GAIN_SWEETSPOTS[meta["name"]]
                    for k, v in sw.items():
                        cur = params.get(k)
                        if cur is None or (meta["name"] == "MetalTone" and k == "DIST" and cur < 0.55) or (meta["name"] == "CollisionDrive" and k == "LEVEL" and cur < 0.0) or (meta["name"] == "GxEpic" and k == "BOOST" and cur < 0.5):
                            params[k] = v
                mapped.append({"plugin": meta["name"], "uri": meta["uri"], "params": params})

            names = {m["plugin"] for m in mapped}
            if not (names & HEAVY_PLUGINS):
                continue
            if any(k in low_t for k in NOISE_KW) and not any(k in low_t for k in METAL_KW):
                continue
            # Drop clean-amp-only contamination
            if (names & CLEAN_AMP_ONLY) and not (names & {"MetalTone", "dm-Rat", "GxRat", "dm-Shredmaster", "dm-DS1", "GxShakaTube", "GxTubeDistortion"}):
                stats["dropped_clean_amp_contam"] += 1
                continue
            # Ensure cab + canonical order
            if not any(_slot_of(m["plugin"]) == "cab" for m in mapped):
                cab = by_uri.get("http://guitarix.sourceforge.net/plugins/gx_ultracab_#_ultracab_")
                if cab:
                    mapped.append({"plugin": cab["name"], "uri": cab["uri"], "params": copy.deepcopy(HIGH_GAIN_SWEETSPOTS["GxUltraCab"])})
            mapped.sort(key=lambda m: SLOT_RANK.get(_slot_of(m["plugin"]), 5))
            if len(mapped) > 6:
                # Keep core gate/boost/drive/amp/cab + at most 1 space
                mapped = [m for m in mapped if _slot_of(m["plugin"]) in ("gate", "boost", "drive", "amp", "cab")][:5] + [m for m in mapped if _slot_of(m["plugin"]) in ("delay", "reverb")][:1]
            sig = "->".join(m["plugin"] for m in mapped)
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            candidates.append({
                "id": f"comm_local_{len(candidates)+1:03d}",
                "source": "mod_community_repaired_local",
                "title": title,
                "blocks": mapped,
            })

    # 2. Full MOD Community Catalog (1,137 boards; check x-coordinate ordering!)
    if COMM_ALL_PATH.exists():
        raw_comm = json.loads(COMM_ALL_PATH.read_text(encoding="utf-8"))
        boards = raw_comm.get("pedalboards", raw_comm) if isinstance(raw_comm, dict) else raw_comm
        for b in boards:
            title = (b.get("title") or "").strip()
            desc = (b.get("description") or "").strip()
            low_t = (title + " " + desc).lower()
            plugs = [p for p in (b.get("plugins") or []) if p.get("enabled", True)]
            if not plugs:
                continue

            # Check canvas x-position: if any time/mod plugin is placed to the LEFT of an amp/heavy-drive -> DROP!
            amp_xs = [float(p.get("x", 0)) for p in plugs if _is_amp_or_heavy_drive(str(p.get("uri", "")) + " " + str(p.get("name", "")))]
            mod_xs = [float(p.get("x", 0)) for p in plugs if _is_time_mod(str(p.get("uri", "")) + " " + str(p.get("name", "")))]
            if amp_xs and mod_xs and min(mod_xs) + 60.0 < max(amp_xs):
                stats["dropped_pre_amp_mod_space"] += 1
                continue

            mapped = []
            seen_u = set()
            for p in plugs:
                uri = URI_ALIASES.get(p.get("uri", ""), p.get("uri", ""))
                meta = by_uri.get(uri)
                if not meta or meta["uri"] in seen_u:
                    continue
                seen_u.add(meta["uri"])
                sw = copy.deepcopy(HIGH_GAIN_SWEETSPOTS.get(meta["name"], {}))
                if not sw:
                    for c in meta.get("controls", []):
                        if c["symbol"].lower() not in ("bypass", "enabled", "lv2_enabled"):
                            sw[c["symbol"]] = float(c.get("default", c.get("min", 0.0)))
                mapped.append({"plugin": meta["name"], "uri": meta["uri"], "params": sw})

            names = {m["plugin"] for m in mapped}
            has_heavy = bool(names & HEAVY_PLUGINS)
            has_metal_kw = any(k in low_t for k in METAL_KW)
            if not (has_heavy and (has_metal_kw or bool(names & {"Gxjcm800pre", "GxMetalAmp", "GxMetalHead", "GxMultiBandDistortion", "GxShakaTube", "MetalTone", "CollisionDrive", "dm-Rat", "GxRat", "dm-Shredmaster"}))):
                continue
            if any(k in low_t for k in NOISE_KW) and not has_metal_kw:
                continue
            if (names & CLEAN_AMP_ONLY) and not (names & {"MetalTone", "dm-Rat", "GxRat", "dm-Shredmaster", "dm-DS1", "GxShakaTube", "GxTubeDistortion"}):
                stats["dropped_clean_amp_contam"] += 1
                continue
            if not any(_slot_of(m["plugin"]) == "cab" for m in mapped):
                cab = by_uri.get("http://guitarix.sourceforge.net/plugins/gx_ultracab_#_ultracab_")
                if cab:
                    mapped.append({"plugin": cab["name"], "uri": cab["uri"], "params": copy.deepcopy(HIGH_GAIN_SWEETSPOTS["GxUltraCab"])})
            mapped.sort(key=lambda m: SLOT_RANK.get(_slot_of(m["plugin"]), 5))
            if len(mapped) > 6:
                mapped = [m for m in mapped if _slot_of(m["plugin"]) in ("gate", "boost", "drive", "amp", "cab")][:5] + [m for m in mapped if _slot_of(m["plugin"]) in ("delay", "reverb")][:1]
            sig = "->".join(m["plugin"] for m in mapped)
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            candidates.append({
                "id": f"comm_hg_{len(candidates)+1:03d}",
                "source": "mod_community_repaired",
                "title": title or sig,
                "blocks": mapped,
            })

    stats["total_candidates_after_rule_filter"] = len(candidates)
    return candidates, dict(stats)


# ---------------------------------------------------------------------------
# Part B: Full-Library Multi-Style NDSP -> MOD LV2 Acoustic Fitter Worker
# ---------------------------------------------------------------------------

def _build_style_candidates(bucket: str, sw: Dict[str, Any], tail_db: float) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return (plan_a_candidates, plan_b_candidates) — strictly canonical, NEVER time/mod before amp/drive!"""
    has_tail = (tail_db > -34.0) or sw.get("reverb_on") or sw.get("delay_on")
    want_delay = bool(sw.get("delay_on"))
    want_reverb = bool(sw.get("reverb_on")) or (has_tail and not want_delay)
    want_mod = bool(sw.get("mod_on"))

    def add_post_fx(blocks: List[Dict[str, Any]], tunables: List[Tuple[int, str, float, float]], allow_mod: bool = False) -> Dict[str, Any]:
        bl = copy.deepcopy(blocks)
        tu = list(tunables)
        if allow_mod and want_mod:
            bi = len(bl)
            bl.append({"plugin": "TAP Chorus/Flanger", "params": {"freq": 1.2, "depth": 35.0, "delay": 15.0, "contour": 100.0, "drylevel": 0.0, "wetlevel": -8.0}})
            tu.append((bi, "wetlevel", -20.0, -2.0))
        if has_tail:
            if want_delay:
                bi = len(bl)
                bl.append({"plugin": "TAP Stereo Echo", "params": {"l_delay": 340.0, "r_delay": 340.0, "l_fb": 20.0, "r_fb": 20.0, "l_haas": 0.0, "r_haas": 0.0}})
                tu.append((bi, "l_fb", 6.0, 42.0))
            if want_reverb:
                bi = len(bl)
                rev_name = "Dragonfly Hall Reverb" if bucket == "guitar_ambient_mod" else "Dragonfly Plate Reverb"
                bl.append({"plugin": rev_name, "params": {"dry_level": 86.0, "early_level": 6.0, "late_level": 14.0, "decay": 1.2 if bucket == "guitar_ambient_mod" else 0.9}})
                tu.append((bi, "late_level", 4.0, 32.0))
        return {"blocks": bl, "tunables": tu}

    pa: List[Dict[str, Any]] = []
    pb: List[Dict[str, Any]] = []

    if bucket == "guitar_high_gain":
        c1 = add_post_fx([
            {"plugin": "CollisionDrive", "params": {"DRIVE": 0.65, "LEVEL": 2.8, "BRIGHT": 0.62, "ATTACK": 3.0, "GATE": -76.0}},
            {"plugin": "GxEpic", "params": {"GAIN": 0.86, "BOOST": 1.0, "TONE": 0.58, "VOLUME": 0.52}},
            {"plugin": "GxUltraCab", "params": {"SIZE": 0.52, "GAIN": 0.46, "MIDS": 0.55, "PUNCH": 0.60, "RESONANCE": 0.40, "TOP": 0.54}},
        ], [(0, "DRIVE", 0.35, 0.92), (0, "LEVEL", 0.0, 4.0), (1, "GAIN", 0.65, 0.96), (1, "TONE", 0.25, 0.88), (2, "MIDS", 0.18, 0.88), (2, "PUNCH", 0.22, 0.88), (2, "TOP", 0.20, 0.82), (2, "SIZE", 0.22, 0.82)])
        c1["name"] = "A1_Collision_GxEpic_Cab"
        pa.append(c1)

        c2 = add_post_fx([
            {"plugin": "dm-TubeScreamer", "params": {"drive": 0.20, "tone": 0.64, "level": 0.82}},
            {"plugin": "MetalTone", "params": {"DIST": 0.80, "LEVEL": 0.64, "LOW": 0.54, "MIDDLE": 0.50, "MIDFREQ": 0.50, "HIGH": 0.58}},
            {"plugin": "GxUltraCab", "params": {"SIZE": 0.54, "GAIN": 0.46, "MIDS": 0.54, "PUNCH": 0.60, "RESONANCE": 0.38, "TOP": 0.54}},
        ], [(1, "DIST", 0.55, 0.95), (1, "LOW", 0.20, 0.85), (1, "MIDDLE", 0.15, 0.85), (1, "MIDFREQ", 0.20, 0.82), (1, "HIGH", 0.22, 0.85), (2, "MIDS", 0.18, 0.88), (2, "TOP", 0.20, 0.82), (2, "SIZE", 0.22, 0.82)])
        c2["name"] = "A2_TS_MetalTone_Cab"
        pa.append(c2)

        c3 = add_post_fx([
            {"plugin": "dm-TubeScreamer", "params": {"drive": 0.22, "tone": 0.66, "level": 0.84}},
            {"plugin": "dm-Shredmaster", "params": {"gain": 0.82, "bass": 0.52, "contour": 0.52, "treble": 0.60, "volume": 0.62}},
            {"plugin": "GxUltraCab", "params": {"SIZE": 0.54, "GAIN": 0.46, "MIDS": 0.55, "PUNCH": 0.60, "RESONANCE": 0.40, "TOP": 0.54}},
        ], [(1, "gain", 0.58, 0.95), (1, "bass", 0.20, 0.85), (1, "contour", 0.15, 0.88), (1, "treble", 0.22, 0.86), (2, "MIDS", 0.18, 0.88), (2, "TOP", 0.20, 0.82)])
        c3["name"] = "A3_TS_Shredmaster_Cab"
        pa.append(c3)

        c4 = add_post_fx([
            {"plugin": "dm-Rat", "params": {"distortion": 0.78, "filter": 0.44, "volume": 0.68}},
            {"plugin": "GxBottleRocket", "params": {"GAIN": 0.82, "BASS": 0.50, "TREBLE": 0.60, "VOLUME": 0.52}},
            {"plugin": "GxUltraCab", "params": {"SIZE": 0.52, "GAIN": 0.46, "MIDS": 0.56, "PUNCH": 0.60, "RESONANCE": 0.40, "TOP": 0.54}},
        ], [(0, "distortion", 0.52, 0.94), (0, "filter", 0.18, 0.78), (1, "GAIN", 0.62, 0.95), (1, "TREBLE", 0.25, 0.88), (2, "MIDS", 0.18, 0.88), (2, "TOP", 0.20, 0.82)])
        c4["name"] = "A4_Rat_BottleRocket_Cab"
        pa.append(c4)

        b1 = add_post_fx([
            {"plugin": "dm-TubeScreamer", "params": {"drive": 0.20, "tone": 0.64, "level": 0.82}},
            {"plugin": "Gxjcm800pre", "params": {"P6v": 0.80, "GAIN": 3.5, "WET_DRY": 85.0, "Bass": 0.48, "Middle": 0.56, "Treble": 0.64}},
            {"plugin": "GxUltraCab", "params": {"SIZE": 0.54, "GAIN": 0.46, "MIDS": 0.55, "PUNCH": 0.60, "RESONANCE": 0.40, "TOP": 0.54}},
        ], [(1, "P6v", 0.52, 0.90), (1, "GAIN", -4.0, 7.5), (1, "Bass", 0.20, 0.82), (1, "Middle", 0.18, 0.86), (1, "Treble", 0.22, 0.86), (2, "MIDS", 0.18, 0.86), (2, "TOP", 0.20, 0.82)])
        b1["name"] = "B1_TS_Gxjcm800pre_Cab"
        pb.append(b1)

        b2 = add_post_fx([
            {"plugin": "GxBooster", "params": {"fslider0_": 4.5, "fslider1_": 4.5}},
            {"plugin": "GxMetalAmp", "params": {"DRIVE": 13.5, "PREGAIN": 3.5, "GAIN1": -2.0, "TONE": 0.56}},
            {"plugin": "GxUltraCab", "params": {"SIZE": 0.54, "GAIN": 0.46, "MIDS": 0.55, "PUNCH": 0.60, "RESONANCE": 0.40, "TOP": 0.54}},
        ], [(1, "DRIVE", 7.0, 17.5), (1, "PREGAIN", -2.0, 8.5), (1, "TONE", 0.20, 0.86), (2, "MIDS", 0.18, 0.86), (2, "TOP", 0.20, 0.82), (2, "SIZE", 0.22, 0.82)])
        b2["name"] = "B2_GxBooster_GxMetalAmp_Cab"
        pb.append(b2)

        b3 = add_post_fx([
            {"plugin": "dm-TubeScreamer", "params": {"drive": 0.22, "tone": 0.64, "level": 0.82}},
            {"plugin": "GxShakaTube", "params": {"DRIVE": 0.72, "TONE": 0.58, "VOLUME": 0.50}},
            {"plugin": "GxUltraCab", "params": {"SIZE": 0.54, "GAIN": 0.46, "MIDS": 0.55, "PUNCH": 0.60, "RESONANCE": 0.40, "TOP": 0.54}},
        ], [(1, "DRIVE", 0.42, 0.92), (1, "TONE", 0.22, 0.88), (0, "tone", 0.25, 0.88), (2, "MIDS", 0.18, 0.88), (2, "TOP", 0.20, 0.82)])
        b3["name"] = "B3_TS_GxShakaTube_Cab"
        pb.append(b3)

    elif bucket == "guitar_overdrive_rock":
        c1 = add_post_fx([
            {"plugin": "dm-TubeScreamer", "params": {"drive": 0.40, "tone": 0.60, "level": 0.70}},
            {"plugin": "GxPlexi", "params": {"VOLUME": 0.68, "MASTER": 0.55, "BASS": 0.50, "MID": 0.56, "TREBLE": 0.60, "PRESENSE": 0.45}},
            {"plugin": "GxUltraCab", "params": {"SIZE": 0.52, "GAIN": 0.46, "MIDS": 0.55, "PUNCH": 0.55, "RESONANCE": 0.40, "TOP": 0.54}},
        ], [(0, "drive", 0.12, 0.85), (1, "VOLUME", 0.30, 0.90), (1, "BASS", 0.20, 0.85), (1, "MID", 0.20, 0.85), (1, "TREBLE", 0.22, 0.88), (2, "TOP", 0.22, 0.84)], allow_mod=True)
        c1["name"] = "A_TS_GxPlexi_Cab"
        pa.append(c1)

        c2 = add_post_fx([
            {"plugin": "GxBottleRocket", "params": {"GAIN": 0.62, "BASS": 0.50, "TREBLE": 0.58, "VOLUME": 0.54}},
            {"plugin": "GxUltraCab", "params": {"SIZE": 0.52, "GAIN": 0.46, "MIDS": 0.55, "PUNCH": 0.55, "RESONANCE": 0.40, "TOP": 0.54}},
        ], [(0, "GAIN", 0.28, 0.90), (0, "BASS", 0.20, 0.85), (0, "TREBLE", 0.22, 0.88), (1, "MIDS", 0.20, 0.86), (1, "TOP", 0.20, 0.84)], allow_mod=True)
        c2["name"] = "A_GxBottleRocket_Cab"
        pa.append(c2)

        b1 = add_post_fx([
            {"plugin": "Gxjcm800pre", "params": {"P6v": 0.62, "GAIN": 0.0, "WET_DRY": 65.0, "Bass": 0.50, "Middle": 0.58, "Treble": 0.60}},
            {"plugin": "GxUltraCab", "params": {"SIZE": 0.52, "GAIN": 0.46, "MIDS": 0.55, "PUNCH": 0.55, "RESONANCE": 0.40, "TOP": 0.54}},
        ], [(0, "P6v", 0.35, 0.85), (0, "GAIN", -8.0, 4.0), (0, "Bass", 0.20, 0.85), (0, "Middle", 0.20, 0.85), (0, "Treble", 0.22, 0.86)], allow_mod=True)
        b1["name"] = "B_Gxjcm800pre_Crunch_Cab"
        pb.append(b1)

    elif bucket == "guitar_fuzz":
        c1 = add_post_fx([
            {"plugin": "Open Big Muff", "params": {"SUSTAIN": 0.72, "TONE": 0.52, "LEVEL": 0.55}},
            {"plugin": "GxPlexi", "params": {"VOLUME": 0.55, "MASTER": 0.55, "BASS": 0.52, "MID": 0.55, "TREBLE": 0.55}},
            {"plugin": "GxUltraCab", "params": {"SIZE": 0.56, "GAIN": 0.45, "MIDS": 0.56, "PUNCH": 0.58, "TOP": 0.48}},
        ], [(0, "SUSTAIN", 0.35, 0.92), (0, "TONE", 0.18, 0.86), (1, "VOLUME", 0.25, 0.82), (2, "MIDS", 0.20, 0.85), (2, "TOP", 0.18, 0.76)])
        c1["name"] = "A_BigMuff_Plexi_Cab"
        pa.append(c1)

    elif bucket in ("guitar_clean", "guitar_ambient_mod"):
        c1 = add_post_fx([
            {"plugin": "GxSupersonic", "params": {"GAIN": 0.22, "BASS": 0.52, "MID": 0.52, "TREBLE": 0.58, "VOLUME": 0.55}},
            {"plugin": "GxUltraCab", "params": {"SIZE": 0.50, "GAIN": 0.45, "MIDS": 0.52, "PUNCH": 0.50, "TOP": 0.56}},
        ], [(0, "GAIN", 0.08, 0.55), (0, "BASS", 0.20, 0.85), (0, "MID", 0.20, 0.85), (0, "TREBLE", 0.20, 0.88), (1, "MIDS", 0.20, 0.85), (1, "TOP", 0.22, 0.86)], allow_mod=True)
        c1["name"] = "A_GxSupersonic_Clean_Cab"
        pa.append(c1)

        c2 = add_post_fx([
            {"plugin": "GxBlueAmp", "params": {"GAIN": 0.25, "BASS": 0.50, "MID": 0.55, "TREBLE": 0.58, "VOLUME": 0.55}},
            {"plugin": "GxUltraCab", "params": {"SIZE": 0.50, "GAIN": 0.45, "MIDS": 0.54, "PUNCH": 0.52, "TOP": 0.56}},
        ], [(0, "GAIN", 0.10, 0.60), (0, "BASS", 0.20, 0.85), (0, "TREBLE", 0.20, 0.88), (1, "TOP", 0.20, 0.86)], allow_mod=True)
        c2["name"] = "A_GxBlueAmp_Clean_Cab"
        pa.append(c2)

    else:  # bass_clean / bass_grit_fx
        if bucket == "bass_grit_fx":
            c1 = add_post_fx([
                {"plugin": "dm-TubeScreamer", "params": {"drive": 0.45, "tone": 0.55, "level": 0.72}},
                {"plugin": "GxSVT", "params": {"GAIN": 0.68, "BASS": 0.58, "MID": 0.54, "TREBLE": 0.60, "VOLUME": 0.55}},
                {"plugin": "GxUltraCab", "params": {"SIZE": 0.62, "GAIN": 0.46, "MIDS": 0.54, "PUNCH": 0.65, "TOP": 0.50}},
            ], [(0, "drive", 0.15, 0.88), (1, "GAIN", 0.35, 0.92), (1, "BASS", 0.25, 0.88), (1, "TREBLE", 0.22, 0.88), (2, "PUNCH", 0.25, 0.88)])
            c1["name"] = "A_TS_GxSVT_BassGrit"
            pa.append(c1)
        else:
            c1 = add_post_fx([
                {"plugin": "GxSVT", "params": {"GAIN": 0.28, "BASS": 0.58, "MID": 0.52, "TREBLE": 0.54, "VOLUME": 0.55}},
                {"plugin": "GxUltraCab", "params": {"SIZE": 0.62, "GAIN": 0.45, "MIDS": 0.52, "PUNCH": 0.60, "TOP": 0.48}},
            ], [(0, "GAIN", 0.10, 0.55), (0, "BASS", 0.25, 0.88), (0, "MID", 0.22, 0.85), (0, "TREBLE", 0.20, 0.85)])
            c1["name"] = "A_GxSVT_BassClean"
            pa.append(c1)

    return pa, pb


def _fit_one_cand(cand: Dict[str, Any], di_lr: np.ndarray, target_24k: np.ndarray, target_m: Dict[str, Any], sr: int, act_sec: float) -> Optional[Dict[str, Any]]:
    blocks = _clamp_blocks(cand["blocks"])

    def score_blks(blks: List[Dict[str, Any]]) -> Tuple[float, float, Optional[np.ndarray]]:
        try:
            wet = _W_HOST.run_serial_chain(blks, di_lr)
        except Exception:
            return 99.0, 9.9, None
        m = compute_guitar_qc_metrics(wet, di_lr, sr=sr, active_sec=act_sec)
        if not m["musical_qc_pass"]:
            return 99.0, 9.9, None
        w24 = to_24k_mono(wet)
        stft = mr_stft_24k(w24, target_24k, active_sec=act_sec, sr=24000)
        tb = target_m.get("bands_pct") or {}
        band_l1 = sum(abs(m["bands_pct"][k] - float(tb.get(k, 0.0))) for k in m["bands_pct"]) / 100.0
        crest_p = abs(m["wet_crest_db"] - float(target_m.get("wet_crest_db", 9.0))) * 0.03
        hf_p = abs(m["hf_2_6k_pct"] - float(target_m.get("hf_2_6k_pct", 3.0))) * 0.01
        tail_p = abs(max(-50.0, m["tail_vs_body_db"]) - max(-50.0, float(target_m.get("tail_vs_body_db", -45.0)))) * 0.008
        return float(stft + 0.35 * band_l1 + crest_p + hf_p + tail_p), float(stft), wet

    best_loss, best_stft, best_wet = score_blks(blocks)
    if best_wet is None:
        return None

    for frac in (0.28, 0.12):
        for bi, sym, lo, hi in cand["tunables"]:
            if bi >= len(blocks) or sym not in blocks[bi]["params"]:
                continue
            cur = float(blocks[bi]["params"][sym])
            span = hi - lo
            for d in (-1.0, 1.0):
                nv = round(max(lo, min(hi, cur + d * frac * span)), 3)
                if abs(nv - cur) < 1e-4:
                    continue
                blocks[bi]["params"][sym] = nv
                loss, stft, wet = score_blks(blocks)
                if wet is not None and loss < best_loss:
                    best_loss, best_stft, best_wet = loss, stft, wet
                    cur = nv
                else:
                    blocks[bi]["params"][sym] = cur

    # Final THD + full musical guitar QC check!
    swet = _W_HOST.run_serial_chain(blocks, _W_SINE)
    thd, hi_thd = compute_thd(swet, 220.0, sr)
    final_m = compute_guitar_qc_metrics(best_wet, di_lr, sr=sr, active_sec=act_sec, thd_pct=thd, hi_thd_pct=hi_thd)
    if not final_m["musical_qc_pass"]:
        return None
    return {
        "topology": cand["name"],
        "blocks": blocks,
        "dsl": _blocks_to_dsl(blocks),
        "total_loss": round(best_loss, 4),
        "mr_stft": round(best_stft, 4),
        "metrics": final_m,
    }


def _fit_one_ndsp_task(task: Tuple[Dict[str, Any], np.ndarray]) -> Optional[Dict[str, Any]]:
    rec, pcm16 = task
    di_key = rec["di_key"]
    if di_key not in _W_DIS:
        di_key = "gibson_chug"
    di_lr, sr, act_sec = _W_DIS[di_key]
    target_24k = pcm16.astype(np.float32) / 32767.0
    target_m = rec["ndsp_metrics"]
    bucket = rec["style_bucket"]
    sw = rec.get("switches") or {}

    pa_cands, pb_cands = _build_style_candidates(bucket, sw, float(target_m.get("tail_vs_body_db", -50.0)))

    # Quick screen Plan A -> refine winner
    def pick_best_from(cands: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not cands:
            return None
        scored = []
        for c in cands:
            blks = _clamp_blocks(c["blocks"])
            try:
                wet = _W_HOST.run_serial_chain(blks, di_lr)
                m = compute_guitar_qc_metrics(wet, di_lr, sr=sr, active_sec=act_sec)
                if not m["musical_qc_pass"]:
                    continue
                stft = mr_stft_24k(to_24k_mono(wet), target_24k, active_sec=act_sec, sr=24000)
                scored.append((stft, c))
            except Exception:
                continue
        if not scored:
            return None
        scored.sort(key=lambda x: x[0])
        return _fit_one_cand(scored[0][1], di_lr, target_24k, target_m, sr, act_sec)

    best_a = pick_best_from(pa_cands)
    best_b = pick_best_from(pb_cands) if pb_cands else None
    if best_a is None and best_b is None:
        return None

    # Enforce acoustic fidelity ceiling so terrible mismatches are excluded!
    max_stft = 0.46 if (bucket in ("guitar_ambient_mod", "guitar_fuzz") or di_key == "gibson_solo") else 0.40
    a_ok = best_a is not None and best_a["mr_stft"] <= max_stft
    b_ok = best_b is not None and best_b["mr_stft"] <= max_stft
    if not (a_ok or b_ok):
        return None

    best_plan = "plan_b" if (b_ok and (not a_ok or best_b["total_loss"] < best_a["total_loss"])) else "plan_a"
    return {
        "id": rec["id"],
        "source": "ndsp_full_translated",
        "ndsp_plugin": rec["ndsp_plugin"],
        "ndsp_preset": rec["ndsp_preset"],
        "ndsp_rel_path": rec["ndsp_rel_path"],
        "style_bucket": bucket,
        "instrument_family": rec["instrument_family"],
        "di_key": di_key,
        "di_file": rec["di_file"],
        "ndsp_metrics": target_m,
        "plan_a": best_a if a_ok else None,
        "plan_b": best_b if b_ok else None,
        "best_plan": best_plan,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--part", choices=["a", "b", "both"], default="both")
    parser.add_argument("--resume", action="store_true", help="Skip already-fitted NDSP IDs in ndsp_full_translated_mod.jsonl")
    args = parser.parse_args()

    t0 = time.perf_counter()
    cat136 = json.loads(CATALOG_136_PATH.read_text(encoding="utf-8"))

    repaired_comm: List[Dict[str, Any]] = []
    comm_rule_stats: Dict[str, Any] = {}
    comm_fail_reasons = Counter()
    plan_counts_comm = Counter()

    if args.part in ("a", "both"):
        # =========================================================================
        # PART A: MOD Community Heavy-Metal Repair + Rule/Physics Filtering
        # =========================================================================
        print("=== [PART A] Collecting & Filtering MOD Community Heavy-Metal Presets ===", flush=True)
        comm_cands, comm_rule_stats = collect_and_filter_community_metal(cat136)
        print(f"  Rule filter stats: {comm_rule_stats}", flush=True)

        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"), initializer=_init_worker) as ex:
            futs = [ex.submit(_repair_one_community_board, c) for c in comm_cands]
            for f in as_completed(futs):
                r = f.result()
                if r.get("ok"):
                    repaired_comm.append(r)
                else:
                    comm_fail_reasons[r.get("reason", "unknown").split(":")[0]] += 1

        repaired_comm.sort(key=lambda x: x["id"])
        comm_out = WORK_DIR / "repaired_community_high_gain.jsonl"
        with comm_out.open("w", encoding="utf-8") as f:
            for r in repaired_comm:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        plan_counts_comm = Counter(r["plan"] for r in repaired_comm)
        print(f"  DONE PART A: kept {len(repaired_comm)} / {len(comm_cands)} verified heavy-metal community boards | plans={dict(plan_counts_comm)} | fails={dict(comm_fail_reasons)}", flush=True)

    if args.part == "a":
        return

    # =========================================================================
    # PART B: Full-Library NDSP -> MOD LV2 Fitting (16 Cores)
    # =========================================================================
    print("\n=== [PART B] Full-Library NDSP -> MOD LV2 Acoustic Fitting ===", flush=True)
    ndsp_out = WORK_DIR / "ndsp_full_translated_mod.jsonl"
    existing_by_id: Dict[str, Dict[str, Any]] = {}
    if args.resume and ndsp_out.exists():
        for ln in ndsp_out.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    obj = json.loads(ln)
                    existing_by_id[obj["id"]] = obj
                except Exception:
                    pass

    meta_files = sorted(NDSP_TARGET_DIR.glob("*_meta.jsonl"))
    tasks: List[Tuple[Dict[str, Any], np.ndarray]] = []
    for mf in meta_files:
        slug = mf.name.replace("_meta.jsonl", "")
        npz_p = NDSP_TARGET_DIR / f"{slug}_audio24k.npz"
        if not npz_p.exists():
            continue
        arrs = np.load(npz_p)
        for ln in mf.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            rid = rec["id"]
            if rid in existing_by_id:
                continue
            if rid in arrs:
                tasks.append((rec, arrs[rid]))
    print(f"  Loaded {len(tasks)} new NDSP target presets ({len(existing_by_id)} already fitted) across {len(meta_files)} plugins", flush=True)

    ndsp_results: List[Dict[str, Any]] = list(existing_by_id.values())
    done = 0
    if tasks:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"), initializer=_init_worker) as ex:
            futs = [ex.submit(_fit_one_ndsp_task, t) for t in tasks]
            for f in as_completed(futs):
                done += 1
                res = f.result()
                if res is not None:
                    ndsp_results.append(res)
                if done % 150 == 0 or done == len(tasks):
                    print(f"  [NDSP Fit] {done}/{len(tasks)} processed | total_kept={len(ndsp_results)} ({round(time.perf_counter()-t0,1)}s)", flush=True)

    ndsp_results.sort(key=lambda x: x["id"])
    with ndsp_out.open("w", encoding="utf-8") as f:
        for r in ndsp_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Deduplicate & build unified annotation queue (both Plan A v5_124 and best-plan expanded)
    bucket_c = Counter(r["style_bucket"] for r in ndsp_results)
    plugin_c = Counter(r["ndsp_plugin"] for r in ndsp_results)
    plan_c = Counter(r["best_plan"] for r in ndsp_results)
    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "community_rule_stats": comm_rule_stats,
        "community_repaired_kept": len(repaired_comm),
        "community_repaired_plans": dict(plan_counts_comm),
        "community_fail_reasons": dict(comm_fail_reasons),
        "ndsp_total_targets": len(tasks),
        "ndsp_fitted_kept": len(ndsp_results),
        "ndsp_by_bucket": dict(bucket_c),
        "ndsp_by_plugin": dict(plugin_c),
        "ndsp_best_plan": dict(plan_c),
    }
    (WORK_DIR / "fit_and_repair_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
