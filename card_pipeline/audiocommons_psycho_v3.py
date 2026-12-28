#!/usr/bin/env python3
"""First-Principles Psychoacoustic Probing & Universal Slot-Agnostic Descriptor Engine (Psycho-Card v3.0).

Academically grounded in:
  1. AudioCommons Timbral Models (Pearce, Brookes & Mason, Univ. of Surrey IoSR, 2017-2019):
     7 continuous validated perceptual regression/psychoacoustic models (`Brightness`, `Warmth`,
     `Hardness`, `Depth`, `Roughness` [Vassilakis 2007], `Sharpness` [Fastl & Zwicker / von Bismarck 1974],
     `Boominess`) computed as loudness-matched (-18 dBFS Active-RMS) Dry -> Wet deltas across a
     Multi-Style Real-Performance Guitar/Bass DI Probe Bank (CC0 `Julian-br/GuitarJam` + User DIs).
  2. Zacharakis, Pastiadis & Reiss (Music Perception 2014/2015):
     Cross-language universal 3-axis semantic structure (`Luminance`, `Texture`, `Mass`).
  3. Pedersen & Zacharov (AES 2015, Sound Wheel) & Reymore & Huron (Psychomusicology 2020):
     Dynamics/Punch, Reverberation/Ringing Decay, and Spatial Envelopment/Fluidity.
  4. Cameron & Blackwell (arXiv:2603.16682, Semantic Timbre Dataset for the Electric Guitar):
     Guitar-specific semantic timbre lexicon grounded in empirical measurements.

Key First-Principles Guarantees:
  - ZERO slot-specific ad-hoc gain-tier schemas (no brittle 3-bin amp gain thresholds; reverb/delay
    naturally surface Space/Envelopment/Luminance axes instead of gain).
  - Cross-engine identical reference speaker cabinet IR (`neutral_ref_cab_ir.wav`) for auditioning
    cab-less amps/drives on BOTH LV2-121 and NDSP-113 -> eliminates raw uncabbed preamp fizz distortion.
  - Nominal real guitar pickup calibration (-26 dBFS Active-RMS multi-DI + -24 dBFS stepped sine THD)
    -> clean tube amps read genuinely clean instead of clipping under artificial -12 dBFS continuous sine.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import fftconvolve

SR = 48000
AC_KEYS: Tuple[str, ...] = (
    "brightness",
    "warmth",
    "hardness",
    "depth",
    "roughness",
    "sharpness",
    "boominess",
)


def _ensure_timbral_models(repo_root: Optional[Path] = None):
    cands = []
    if repo_root is not None:
        cands.append(repo_root / "third_party/timbral_models")
    here = Path(__file__).resolve()
    for anc in (here.parents[1], Path("/data/local/guitar_oia_train")):
        cands.append(anc / "third_party/timbral_models")
    for c in cands:
        if (c / "timbral_models").is_dir() and str(c) not in sys.path:
            sys.path.insert(0, str(c))
    import timbral_models as tm  # type: ignore
    return tm


def loudness_norm_mono(x: np.ndarray, sr: int = SR, act_sec: float = 3.0, target_rms_db: float = -18.0) -> np.ndarray:
    """Active-body RMS loudness normalization so pure gain never biases perceptual timbral models."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2:
        x = 0.5 * (x[0] + x[1]) if x.shape[0] <= 2 else 0.5 * (x[:, 0] + x[:, 1])
    n_act = min(len(x), int(act_sec * sr))
    body = x[:n_act]
    # Gate out near-silence frames inside active region (top 70% energy frames)
    fr = max(1, int(0.02 * sr))
    n_fr = len(body) // fr
    if n_fr >= 4:
        rms_fr = np.sqrt(np.mean(body[: n_fr * fr].reshape(n_fr, fr).astype(np.float64) ** 2, axis=1) + 1e-18)
        thr = float(np.percentile(rms_fr, 30))
        act_rms = float(np.sqrt(np.mean(rms_fr[rms_fr >= thr] ** 2)))
    else:
        act_rms = float(np.sqrt(np.mean(body.astype(np.float64) ** 2)) + 1e-12)
    if act_rms < 1e-6 or not np.isfinite(act_rms):
        return np.zeros_like(x, dtype=np.float32)
    gain = (10.0 ** (target_rms_db / 20.0)) / act_rms
    y = np.clip(x * gain, -0.99, 0.99).astype(np.float32)
    return y


def convolve_stereo_ir(y_lr: np.ndarray, ir_mono: np.ndarray) -> np.ndarray:
    """Apply unit-energy neutral guitar speaker IR identically to stereo [2, N] signal."""
    n = y_lr.shape[1]
    l = fftconvolve(y_lr[0].astype(np.float64), ir_mono.astype(np.float64), mode="full")[:n]
    r = fftconvolve(y_lr[1].astype(np.float64), ir_mono.astype(np.float64), mode="full")[:n]
    return np.vstack([l, r]).astype(np.float32)


def extract_audiocommons_7(mono_norm: np.ndarray, sr: int = SR, act_sec: float = 3.0) -> Dict[str, float]:
    """Compute all 7 continuous AudioCommons perceptual timbral scores (0..100 scale)."""
    tm = _ensure_timbral_models()
    seg = np.asarray(mono_norm[: min(len(mono_norm), int(act_sec * sr))], dtype=np.float64)
    if float(np.sqrt(np.mean(seg ** 2))) < 1e-6:
        return {k: 0.0 for k in AC_KEYS}
    out: Dict[str, float] = {}
    fns = {
        "brightness": tm.timbral_brightness,
        "warmth": tm.timbral_warmth,
        "hardness": tm.timbral_hardness,
        "depth": tm.timbral_depth,
        "roughness": tm.timbral_roughness,
        "sharpness": tm.timbral_sharpness,
        "boominess": tm.timbral_booming,
    }
    for k, fn in fns.items():
        try:
            val = float(fn(seg, fs=sr, clip_output=True))
            out[k] = round(val if np.isfinite(val) else 0.0, 2)
        except Exception:
            out[k] = 0.0
    return out


def compute_clip_aux_physics(y_lr: np.ndarray, sr: int = SR, act_sec: float = 3.0) -> Dict[str, float]:
    """Complementary exact physics on rendered stereo clip: crest (dB), stereo width (0..2), tail ratio (dB)."""
    y_lr = np.asarray(y_lr, dtype=np.float64)
    n_act = min(y_lr.shape[1], int(act_sec * sr))
    mono = 0.5 * (y_lr[0] + y_lr[1])
    body = mono[:n_act]
    rms = float(np.sqrt(np.mean(body ** 2)) + 1e-12)
    pk = float(np.percentile(np.abs(body), 99.5) + 1e-12)
    crest_db = float(20.0 * np.log10(pk / rms))

    l, r = y_lr[0, :n_act], y_lr[1, :n_act]
    if np.std(l) > 1e-7 and np.std(r) > 1e-7:
        corr = float(np.corrcoef(l, r)[0, 1])
        width = float(np.clip(1.0 - corr, 0.0, 2.0)) if np.isfinite(corr) else 0.0
    else:
        width = 0.0

    # Natural tail ratio in the 0.8s post-playing silence window
    tail_db = -60.0
    if y_lr.shape[1] > n_act + int(0.15 * sr):
        tail = mono[n_act + int(0.10 * sr) :]
        e_b = float(np.mean(body ** 2)) + 1e-18
        e_t = float(np.mean(tail ** 2)) + 1e-18
        tail_db = float(np.clip(10.0 * np.log10(e_t / e_b), -60.0, 6.0))
    return {
        "crest_db": round(crest_db, 2),
        "stereo_width": round(width, 3),
        "di_tail_db": round(tail_db, 2),
    }


def aggregate_multi_di_deltas(
    ref_metrics_list: Sequence[Dict[str, float]],
    wet_metrics_list: Sequence[Dict[str, float]],
) -> Dict[str, Any]:
    """Average Dry/Ref -> Wet perceptual deltas across all clips in the Multi-Style DI Probe Bank."""
    ac_delta: Dict[str, float] = {}
    ac_wet_mean: Dict[str, float] = {}
    for k in AC_KEYS:
        ds = [float(w[k]) - float(r[k]) for r, w in zip(ref_metrics_list, wet_metrics_list)]
        ws = [float(w[k]) for w in wet_metrics_list]
        ac_delta[k] = round(float(np.mean(ds)), 2) if ds else 0.0
        ac_wet_mean[k] = round(float(np.mean(ws)), 2) if ws else 0.0

    d_crest = [float(w["crest_db"]) - float(r["crest_db"]) for r, w in zip(ref_metrics_list, wet_metrics_list)]
    widths = [float(w["stereo_width"]) for w in wet_metrics_list]
    d_tail = [float(w["di_tail_db"]) - float(r["di_tail_db"]) for r, w in zip(ref_metrics_list, wet_metrics_list)]
    return {
        "ac_delta": ac_delta,
        "ac_wet_mean": ac_wet_mean,
        "delta_crest_db": round(float(np.mean(d_crest)), 2) if d_crest else 0.0,
        "di_stereo_width": round(float(np.mean(widths)), 3) if widths else 0.0,
        "delta_di_tail_db": round(float(np.mean(d_tail)), 2) if d_tail else 0.0,
    }


def compile_universal_psycho_tags(
    prof: Dict[str, Any],
    ac_v3: Optional[Dict[str, Any]] = None,
    max_tags: int = 3,
    sat_scale: float = 1.0,
) -> Dict[str, Any]:
    """Compile universal, slot-agnostic standardized psychoacoustic tags & continuous feature vector.

    Strictly surfaces ONLY dimensions that exceed perceptual JND above dry/reference.
    Never applies an amp-only gain schema to reverbs/delays/comps/EQs, and never bins
    amps into crude 3-tier gain buckets!
    """
    dp = prof.get("default_psycho") or {}
    sl = str(prof.get("slot") or "")
    acd = (ac_v3 or {}).get("ac_delta") or {}

    # 1) Universal perceptual deltas (AudioCommons 0..100 delta scale; fallback to legacy default_psycho if ac_v3 absent)
    has_ac = bool(acd)
    d_br = float(acd.get("brightness", 0.0)) if has_ac else float(dp.get("brightness", 0.0)) * 2.2
    d_wm = float(acd.get("warmth", 0.0)) if has_ac else float(dp.get("low_weight", 0.0)) * 1.4
    d_hd = float(acd.get("hardness", 0.0)) if has_ac else float(dp.get("mid_presence", 0.0)) * 1.5
    d_dp = float(acd.get("depth", 0.0)) if has_ac else float(dp.get("low_weight", 0.0)) * 1.5
    d_rg = float(acd.get("roughness", 0.0)) if has_ac else float(dp.get("saturation", 0.0)) * 1.3
    d_sh = float(acd.get("sharpness", 0.0)) if has_ac else float(dp.get("brightness", 0.0)) * 2.0
    d_bm = float(acd.get("boominess", 0.0)) if has_ac else 0.0

    # 2) Dual-level nonlinear THD combining sustained chord body (-24 dBFS) & pick-attack transient peak (-12 dBFS)
    #    Captures BOTH continuous high-gain amp saturation AND silicon/germanium diode clippers whose threshold sits near -18..-12 dBFS!
    thd24 = float((ac_v3 or {}).get("thd24", dp.get("_thd24", -1.0)))
    thd12 = float(dp.get("_thd12", 0.0))
    if thd24 < 0.0:
        sat_raw = float(dp.get("saturation", 0.0))
        thd_eff = min(65.0, 0.55 * thd12) if thd12 > 0 else (1.5 * sat_raw)
    else:
        thd_eff = 0.65 * thd24 + 0.35 * thd12
    # Continuous unclipped saturation intensity index (0..10 scale across 0%..80% THD; zero for linear reverbs/delays/EQs!)
    # Weight AudioCommons roughness only when nonlinear THD is genuinely present (prevents clean cab resonance boosting sat_idx).
    sat_idx = 0.0
    if thd_eff >= 1.2:
        sat_idx = min(10.0, (2.40 * math.log1p(thd_eff / 1.8) + 0.035 * max(0.0, d_rg) * min(1.0, thd_eff / 4.0)) * float(sat_scale))

    # 3) Exact spatial / dynamic / modulation physics
    rt60 = float(dp.get("_rt60", 0.0) or 0.0)
    echo = float(dp.get("_echo", 0.0) or 0.0)
    space_wet = float(dp.get("space_wet", 0.0) or 0.0)
    d_tail = float((ac_v3 or {}).get("delta_di_tail_db", 0.0))
    width = max(
        float((ac_v3 or {}).get("di_stereo_width", 0.0)),
        min(1.5, float(dp.get("mod_width", 0.0)) / 5.0),
    )
    mod_w = float(dp.get("mod_width", 0.0) or 0.0)
    comp = float(dp.get("compression", 0.0) or 0.0)
    d_crest = float((ac_v3 or {}).get("delta_crest_db", 0.0))

    # Candidate standardized psychoacoustic descriptors: (salience_jnd, axis_group, zh_tag)
    cands: List[Tuple[float, str, str]] = []

    # --- Axis A: Texture / Saturation / Roughness (Zacharakis Texture + AudioCommons Roughness + SAFE) ---
    if sat_idx >= 1.2:
        if sat_idx < 3.3:
            lbl = "轻暖微破"
        elif sat_idx < 5.3:
            lbl = "颗粒过载"
        elif sat_idx < 7.2:
            lbl = "浓密失真"
        elif sat_idx < 8.4:
            lbl = "重饱和失真" if sl == "amp" else "重饱和粗粝"
        else:
            lbl = "极高增益" if sl == "amp" else "极重法兹"
        cands.append((sat_idx * 1.15, "texture", f"{lbl}{sat_idx:.0f}"))
    elif sl in ("amp", "cab"):
        # Explicitly mark genuinely linear/clean amps & cabs (so clean amps stand out unmistakably!)
        cands.append((4.2, "texture", "纯净清音" if sl == "amp" else "线性洁净"))

    # --- Axis B: Space / Reverberation / Echo (AudioCommons Reverb + Reymore-Huron Ringing Decay) ---
    # Guard against high-gain distortion self-noise/hiss creating spurious Schroeder RT60 tails on drive/amp slots.
    allow_space_tag = (sl in ("reverb", "delay", "mod_pitch")) or (sat_idx < 3.0 and d_tail >= 6.0)
    if allow_space_tag:
        if echo >= 90.0:
            cands.append((7.5 + min(3.0, echo / 250.0), "space", f"回声{int(round(echo))}ms"))
        elif rt60 >= 0.25 and (space_wet >= 3.0 or d_tail >= 2.5 or sl in ("reverb", "delay")):
            if rt60 >= 2.8:
                cands.append((8.5 + min(2.0, rt60 / 3.0), "space", f"长混响{rt60:.1f}s"))
            elif rt60 >= 1.1:
                cands.append((7.5, "space", f"中混响{rt60:.1f}s"))
            else:
                cands.append((6.5, "space", f"短空间{rt60:.1f}s"))
        elif d_tail >= 4.0 or (sl in ("reverb", "delay") and space_wet >= 6.0):
            cands.append((6.0, "space", "带空间尾音"))

    # --- Axis C: Envelopment / Modulation / Width (Pedersen & Zacharov Sound Wheel) ---
    if sl == "mod_pitch" and mod_w >= 1.5:
        cands.append((6.8 + min(2.5, mod_w / 4.0), "envelop", "宽幅调制" if mod_w >= 4.5 else "柔幅摇曳"))
    elif width >= 0.45:
        cands.append((4.5 + min(2.5, width * 2.0), "envelop", "立体宽展"))

    # --- Axis D: Luminance / Brightness & Sharpness (Zacharakis Luminance + Fastl-Zwicker Sharpness) ---
    lum_score = 0.65 * d_br + 0.35 * d_sh
    if abs(lum_score) >= 3.0 or abs(d_sh) >= 4.5:
        if d_sh >= 6.5 and d_br >= 4.0:
            cands.append((abs(lum_score) * 0.55, "luminance", "尖锐穿透"))
        elif lum_score >= 3.0:
            cands.append((abs(lum_score) * 0.50, "luminance", "明亮透脆"))
        elif d_sh <= -7.0 or lum_score <= -7.0:
            cands.append((abs(lum_score) * 0.55, "luminance", "暗暖收刺"))
        else:
            cands.append((abs(lum_score) * 0.45, "luminance", "偏暗柔和"))

    # --- Axis E: Mass / Warmth / Depth / Boominess (Zacharakis Mass + AudioCommons Warmth/Depth/Booming) ---
    mass_score = 0.55 * d_dp + 0.45 * d_wm
    if d_bm >= 6.0:
        cands.append((d_bm * 0.48, "mass", "低频丰厚略轰"))
    elif mass_score >= 3.5:
        lbl = "低频厚重" if d_dp >= d_wm + 1.5 else "温暖饱满"
        cands.append((mass_score * 0.48, "mass", lbl))
    elif mass_score <= -3.5:
        cands.append((abs(mass_score) * 0.48, "mass", "收紧轻薄"))

    # --- Axis F: Hardness / Compression / Punch (AudioCommons Hardness + Sound Wheel Dynamics) ---
    if sl == "comp" or (comp >= 1.5 and sat_idx < 3.5) or (d_crest <= -2.5 and sat_idx < 3.0):
        cands.append((max(comp * 2.2, abs(d_crest) * 1.4, 5.0), "dynamics", "动态压实"))
    elif abs(d_hd) >= 4.0:
        cands.append((abs(d_hd) * 0.45, "dynamics", "起音硬朗" if d_hd > 0 else "音头柔和"))

    if bool(dp.get("_gated")) or sl == "gate":
        cands.append((7.0, "dynamics", "门限截噪"))

    # Deduplicate by axis_group and keep top `max_tags` by salience
    best_by_grp: Dict[str, Tuple[float, str]] = {}
    for sc, grp, lbl in cands:
        if grp not in best_by_grp or sc > best_by_grp[grp][0]:
            best_by_grp[grp] = (sc, lbl)
    chosen = sorted(best_by_grp.items(), key=lambda kv: -kv[1][0])[:max_tags]
    tags = [lbl for _, (_, lbl) in chosen]
    if not tags:
        tags = ["中性透明"]

    # Continuous physical feature vector for variance-driven automatic sorting inside ANY slot
    vec = {
        "sat": round(sat_idx, 3),
        "bright": round(d_br, 2),
        "warm": round(d_wm, 2),
        "hard": round(d_hd, 2),
        "depth": round(d_dp, 2),
        "rough": round(d_rg, 2),
        "sharp": round(d_sh, 2),
        "boom": round(d_bm, 2),
        "space": round(
            (rt60 if rt60 > 0 else (echo / 1000.0 if echo > 0 else max(0.0, d_tail / 10.0)))
            if allow_space_tag else 0.0,
            3,
        ),
        "width": round(width, 3),
        "comp": round(max(comp, max(0.0, -d_crest)), 2),
    }
    return {
        "compact_tags": tags,
        "compact_str": "/".join(tags),
        "vec": vec,
    }


def sort_slot_by_dominant_physical_axis(
    profs_in_slot: Sequence[Dict[str, Any]],
) -> Tuple[str, List[Dict[str, Any]]]:
    """Pure first-principles sorting: sort devices in a slot by that slot's highest-variance physical axis!

    Zero hardcoded slot-to-gain schemas:
      - Amps / Drives naturally exhibit max variance on `sat` (or `rough`)
      - Reverbs / Delays naturally exhibit max variance on `space` (RT60 / echo)
      - Cabs / EQs naturally exhibit max variance on `bright` / `depth`
      - Modulators naturally exhibit max variance on `width`
      - Compressors naturally exhibit max variance on `comp`
    """
    if len(profs_in_slot) <= 1:
        return "none", list(profs_in_slot)

    # Normalized scales per axis (~1/5 of full perceptual span) so variance comparison is truly dimensionless!
    norm_scales = {
        "sat": 1.8,      # span 0..9  -> ~5.0 units
        "space": 1.2,    # span 0..6s -> ~5.0 units
        "width": 0.30,   # span 0..1.5 -> ~5.0 units
        "comp": 2.0,     # span 0..10 -> ~5.0 units
        "bright": 14.0,  # span -30..+30 -> ~4.3 units
        "depth": 12.0,   # span -25..+25 -> ~4.2 units
        "warm": 12.0,    # span -25..+25 -> ~4.2 units
        "hard": 12.0,    # span -25..+25 -> ~4.2 units
    }
    vecs = [
        (p.get("psycho_v3") or compile_universal_psycho_tags(p, p.get("ac_v3")))["vec"]
        for p in profs_in_slot
    ]
    best_ax, best_var = "bright", -1.0
    for ax, sc in norm_scales.items():
        vals = [float(v.get(ax, 0.0)) / sc for v in vecs]
        vr = float(np.var(vals))
        if vr > best_var:
            best_var = vr
            best_ax = ax
    paired = sorted(zip(vecs, profs_in_slot), key=lambda vp: (float(vp[0].get(best_ax, 0.0)), vp[1]["name"]))
    return best_ax, [p for _, p in paired]


def calibrate_catalog_psycho_v3(
    rows: Sequence[Dict[str, Any]],
    ref_slot_p95: Optional[Dict[str, float]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """Unsupervised cross-ecosystem within-slot saturation range alignment.

    Maps a target plugin ecosystem's `[0, p95]` nonlinear saturation range onto the training
    catalog's reference `[0, ref_p95]` vocabulary (zero labels, zero device rules, pure affine
    range standardization so unseen commercial high-gain amps never become OOD tags!).
    """
    ref = dict(ref_slot_p95 or {"amp": 5.55, "drive": 8.15})
    raw_by_slot: Dict[str, List[float]] = {}
    for r in rows:
        sl = str(r.get("slot") or "")
        if sl in ref:
            pv = compile_universal_psycho_tags(r, r.get("ac_v3"), sat_scale=1.0)
            raw_by_slot.setdefault(sl, []).append(float(pv["vec"]["sat"]))
    scales: Dict[str, float] = {}
    for sl, vals in raw_by_slot.items():
        if len(vals) >= 4:
            p95 = float(np.percentile(vals, 95))
            if p95 > ref[sl] * 1.05:
                scales[sl] = round(ref[sl] / p95, 4)
            else:
                scales[sl] = 1.0
    out: List[Dict[str, Any]] = []
    for r in rows:
        rr = dict(r)
        sl = str(rr.get("slot") or "")
        sc = scales.get(sl, 1.0)
        rr["psycho_v3"] = compile_universal_psycho_tags(rr, rr.get("ac_v3"), sat_scale=sc)
        out.append(rr)
    return out, scales
