#!/usr/bin/env python3
"""Re-probe ALL 121 LV2 plugins with Calibrated Multi-DI Bank (CC0 GuitarJam + User DIs) + AudioCommons Timbral Models.

Computes for every plugin in Clean-121:
  1. Realistic nominal-level stepped-sine THD (`_thd24` at -24 dBFS, `_thd36` at -36 dBFS) matching NDSP-113.
  2. Multi-Style Real-Performance AudioCommons 7-Attribute Perceptual Deltas (`ac_v3`):
       - Brightness, Warmth, Hardness, Depth, Roughness (Vassilakis 2007), Sharpness (Fastl-Zwicker), Boominess
       - Averaged across 6 calibrated guitar DIs (2 public CC0 GuitarJam + 4 user DIs) or 2 bass DIs
       - Cab-less guitar amps/drives auditioned through `neutral_ref_cab_ir.wav` vs `convolve(DI, neutral_ref_cab_ir.wav)`
  3. Universal slot-agnostic psychoacoustic tags & continuous feature vector (`psycho_v3`).
  4. Saves to `/data/local/guitar_oia_train/card_pipeline/out/cards_v3/profiles_psycho.jsonl` (leaves `cards_v25` untouched!).
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import soundfile as sf

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline", ROOT / "third_party/timbral_models"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_level_calib as calib  # type: ignore
import common as card_common  # type: ignore
import lv2_engine_linux as eng  # type: ignore
from audiocommons_psycho_v3 import (  # type: ignore
    SR,
    aggregate_multi_di_deltas,
    compile_universal_psycho_tags,
    compute_clip_aux_physics,
    convolve_stereo_ir,
    extract_audiocommons_7,
    loudness_norm_mono,
)
import psycho_card as pc_mod  # type: ignore

PROBE_DIR = ROOT / "di_bank/probe_bank_v3"
IN_PATH = ROOT / "card_pipeline/out/cards_v25/profiles_psycho.jsonl"
RAW_V2_DIR = ROOT / "card_pipeline/out/cards_v2/raw"
CARDS_V2_PATH = ROOT / "card_pipeline/out/cards_v2/cards.jsonl"
OUT_DIR = ROOT / "card_pipeline/out/cards_v3_2"
BASS_EXCLUSIVE = {"GxSVT", "GxVBassPreAmp", "GxCabBass15", "GxAlembic"}

_W_HOST = None
_W_CLIPS: Dict[str, List[Tuple[str, np.ndarray, float]]] = {}
_W_IR: np.ndarray = np.array([1.0], dtype=np.float32)
_W_REFS: Dict[str, List[Dict[str, float]]] = {}
_W_SINE24: np.ndarray = np.zeros((2, 1), dtype=np.float32)
_W_SINE36: np.ndarray = np.zeros((2, 1), dtype=np.float32)


def _tone_thd_pct(seg: np.ndarray, f0: float = 220.0) -> float:
    n = len(seg)
    w = np.hanning(n)
    sp = np.abs(np.fft.rfft(seg * w))
    f = np.fft.rfftfreq(n, 1.0 / SR)
    df = f[1] - f[0]
    def amp(fr):
        i = int(round(fr / df))
        return float(np.max(sp[max(0, i - 2) : i + 3])) if i < len(sp) - 3 else 0.0
    h = [amp(f0 * k) for k in range(1, 11)]
    h1 = h[0] + 1e-12
    return round(100.0 * float(np.sqrt(sum(x * x for x in h[1:])) / h1), 2)


def _active_params(prof: Dict[str, Any]) -> Dict[str, float]:
    params: Dict[str, float] = {}
    req = prof.get("requires_enable")
    if req and req.get("symbol"):
        params[req["symbol"]] = float(req.get("enable_val", 1.0))
    sl = prof["slot"]
    if sl == "comp":
        for k in prof["knobs"]:
            sym = k["symbol"].lower()
            if "thresh" in sym or sym == "thr":
                params[k["symbol"]] = max(float(k["min"]), -24.0)
            elif "ratio" in sym or sym == "rat":
                params[k["symbol"]] = min(float(k["max"]), 5.0)
    elif sl == "gate":
        for k in prof["knobs"]:
            sym = k["symbol"].lower()
            if "thresh" in sym or sym == "thr":
                params[k["symbol"]] = -38.0
    return params


def _init_worker(ref_cache: Dict[str, List[Dict[str, float]]]) -> None:
    global _W_HOST, _W_CLIPS, _W_IR, _W_REFS, _W_SINE24, _W_SINE36
    _W_HOST = eng.LV2LinuxEngine(force_rebuild=False)
    _W_REFS = ref_cache
    man = json.loads((PROBE_DIR / "manifest.json").read_text(encoding="utf-8"))
    _W_IR, _ = sf.read(str(PROBE_DIR / "neutral_ref_cab_ir.wav"), dtype="float32")
    _W_CLIPS = {"guitar": [], "bass": []}
    for role in ("guitar", "bass"):
        for item in man[role]:
            y, sr = sf.read(str(PROBE_DIR / item["file"]), dtype="float32")
            lr = y.T if y.ndim == 2 else np.vstack([y, y])
            _W_CLIPS[role].append((item["tag"], lr.astype(np.float32), float(item["act_sec"])))
    # Build nominal -24 dBFS and -36 dBFS 220 Hz sine probes (0.55s)
    t = np.arange(int(0.55 * SR)) / SR
    s = np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)
    ramp = int(0.01 * SR)
    w = np.linspace(0.0, 1.0, ramp, dtype=np.float32)
    s[:ramp] *= w
    s[-ramp:] *= w[::-1]
    _W_SINE24 = np.vstack([s * (10.0 ** (-24.0 / 20.0)), s * (10.0 ** (-24.0 / 20.0))]).astype(np.float32)
    _W_SINE36 = np.vstack([s * (10.0 ** (-36.0 / 20.0)), s * (10.0 ** (-36.0 / 20.0))]).astype(np.float32)


def _detect_default_zero_activation(dev: Any, prof: Dict[str, Any], base_params: Dict[str, float], probe_lr: np.ndarray) -> Tuple[Dict[str, float], str]:
    """First-principles detection of modulation/reverb/delay plugins that are 100% dry/inactive at factory default.

    Triggers when `|wet(default) - dry| < 1e-4` OR a `mod_pitch` plugin has zero measured modulation width
    (`mod_width < 0.25`) because its depth/mix/delay knobs default to 0. Automatically activates them to a
    musical midpoint (~35% span) AND records an explicit activation note (`需调高...`).
    """
    sl = prof["slot"]
    if sl not in ("mod_pitch", "reverb", "delay"):
        return dict(base_params), ""
    dp = prof.get("default_psycho") or {}
    is_inactive = False
    try:
        y0 = np.asarray(dev.render(probe_lr, base_params), dtype=np.float32)
        n = min(y0.shape[1], probe_lr.shape[1])
        diff = float(np.sqrt(np.mean((y0[:, :n] - probe_lr[:, :n]).astype(np.float64) ** 2)))
        if diff < 1e-4:
            is_inactive = True
    except Exception:
        pass
    if (not is_inactive) and sl == "mod_pitch" and float(dp.get("mod_width", 0.0)) < 0.25:
        zero_depth = [
            k for k in prof["knobs"]
            if k.get("audible") and abs(float(k.get("default", 0.0))) < 1e-5
            and any(t in k["symbol"].lower() for t in ("amp", "depth", "mix", "mod_gain", "wet", "delay"))
        ]
        if zero_depth:
            is_inactive = True
    if not is_inactive:
        return dict(base_params), ""

    # Activate audible non-level knobs sitting at 0 (or min) to musical working midpoints
    act_p = dict(base_params)
    nudged: List[str] = []
    for k in prof["knobs"]:
        if not k.get("audible") or k.get("only_level") or k.get("hidden_bypass"):
            continue
        sym = k["symbol"]
        lo, hi, df = float(k["min"]), float(k["max"]), float(k["default"])
        if hi <= lo:
            continue
        sl_k = sym.lower()
        if abs(df) < 1e-5 or (abs(df - lo) < 1e-5 and hi > lo):
            val = lo + 0.35 * (hi - lo) if lo >= 0 else 0.45 * hi
            if "freq" in sl_k or "rate" in sl_k:
                val = min(hi, max(lo, 0.8))
            elif "section" in sl_k or "stage" in sl_k:
                val = min(hi, max(lo, round(lo + 0.25 * (hi - lo))))
            elif "delay" in sl_k:
                val = min(hi, max(lo, 10.0))
            elif "mix" in sl_k or "wet" in sl_k or "fb" in sl_k:
                val = min(hi, max(lo, 0.55 * hi))
            act_p[sym] = round(float(val), 3)
            nudged.append(sym)
        elif ("freq" in sl_k or "rate" in sl_k) and df <= lo + 0.02 * (hi - lo):
            act_p[sym] = round(float(min(hi, max(lo, 0.7))), 3)
    if not nudged:
        return dict(base_params), ""
    # Prioritize wet/mix/depth/amp/delay knobs first in the activation hint
    def _prio(s: str) -> int:
        sl_s = s.lower()
        if any(t in sl_s for t in ("mix", "wet", "mod_gain", "mod_amp", "depth")):
            return 0
        if any(t in sl_s for t in ("delay", "fb")):
            return 1
        return 2
    nudged.sort(key=_prio)
    note = "需调高" + "/".join(nudged[:3])
    return act_p, note


def _probe_one(prof: Dict[str, Any]) -> Dict[str, Any]:
    nm = prof["name"]
    sl = prof["slot"]
    is_bass = nm in BASS_EXCLUSIVE or ("bass" in nm.lower() and sl in ("amp", "cab"))
    role = "bass" if is_bass else "guitar"
    has_builtin_cab = any("自带箱体" in str(t) for t in (prof.get("topology_hints") or []))
    use_ref_cab = (sl in ("amp", "drive")) and (not is_bass) and (not has_builtin_cab)
    ref_key = f"{role}_cab" if use_ref_cab else f"{role}_dry"

    dev = card_common.Device(nm)
    base_params = _active_params(prof)
    params, dz_note = _detect_default_zero_activation(dev, prof, base_params, _W_CLIPS[role][0][1])

    # 1. Measure nominal -24 dBFS & -36 dBFS THD
    thd24 = thd36 = 0.0
    try:
        y24 = np.asarray(dev.render(_W_SINE24, params), dtype=np.float32)
        y36 = np.asarray(dev.render(_W_SINE36, params), dtype=np.float32)
        m24 = 0.5 * (y24[0] + y24[1])
        m36 = 0.5 * (y36[0] + y36[1])
        thd24 = _tone_thd_pct(m24[int(0.20 * SR) : int(0.45 * SR)])
        thd36 = _tone_thd_pct(m36[int(0.20 * SR) : int(0.45 * SR)])
    except Exception:
        pass

    # 2. Render Multi-Style DI Probe Bank & extract AudioCommons 7-Attribute scores
    wet_metrics: List[Dict[str, float]] = []
    ref_metrics = _W_REFS[ref_key]
    for idx, (tag, lr, act_sec) in enumerate(_W_CLIPS[role]):
        try:
            yw = np.asarray(dev.render(lr, params), dtype=np.float32)
            if not np.all(np.isfinite(yw)) or float(np.sqrt(np.mean(yw.astype(np.float64) ** 2))) < 1e-6:
                wet_metrics.append(dict(ref_metrics[idx]))
                continue
            if use_ref_cab:
                yw = convolve_stereo_ir(yw, _W_IR)
            mono_n = loudness_norm_mono(yw, sr=SR, act_sec=act_sec, target_rms_db=-18.0)
            ac7 = extract_audiocommons_7(mono_n, sr=SR, act_sec=act_sec)
            aux = compute_clip_aux_physics(yw, sr=SR, act_sec=act_sec)
            ac7.update(aux)
            wet_metrics.append(ac7)
        except Exception:
            wet_metrics.append(dict(ref_metrics[idx]))

    agg = aggregate_multi_di_deltas(ref_metrics, wet_metrics)
    agg["thd24"] = thd24
    agg["thd36"] = thd36
    agg["probe_role"] = role
    agg["used_ref_cab"] = use_ref_cab
    agg["n_probe_clips"] = len(wet_metrics)
    if dz_note:
        agg["active_probe_params"] = params

    prof2 = dict(prof)
    dp2 = dict(prof.get("default_psycho") or {})
    dp2["_thd24"] = thd24
    dp2["_thd36"] = thd36
    # If plugin was 100% bypassed at default and activated for probing, reflect measured active modulation width
    if dz_note and sl == "mod_pitch":
        # Measure active AM/FM modulation width directly on sustained 440Hz sine so compile_universal_psycho_tags sees true mod_width
        t_s = np.arange(int(1.6 * SR)) / SR
        s440 = (np.sin(2.0 * np.pi * 440.0 * t_s) * (10.0 ** (-20.0 / 20.0))).astype(np.float32)
        ym = np.asarray(dev.render(np.vstack([s440, s440]), params), dtype=np.float32)
        from scipy.signal import hilbert
        seg = 0.5 * (ym[0] + ym[1])[int(0.3 * SR) : int(1.5 * SR)]
        an = hilbert(seg)
        env = np.abs(an)[::240]
        am_db = float(20.0 * np.log10((np.percentile(env, 95) + 1e-9) / (np.percentile(env, 5) + 1e-9))) if np.max(env) > 1e-6 else 0.0
        inst = (np.diff(np.unwrap(np.angle(an))) * SR / (2.0 * np.pi))[::240]
        iv = inst[(inst > 200) & (inst < 900)]
        fm_c = float(1200.0 * np.log2((np.percentile(iv, 95) + 1e-9) / (np.percentile(iv, 5) + 1e-9)) / 2.0) if len(iv) > 20 else 0.0
        l_m, r_m = ym[0][int(0.3 * SR) : int(1.5 * SR)], ym[1][int(0.3 * SR) : int(1.5 * SR)]
        w_m = float(np.clip(1.0 - np.corrcoef(l_m, r_m)[0, 1], 0.0, 2.0)) if (np.std(l_m) > 1e-7 and np.std(r_m) > 1e-7) else 0.0
        dp2["mod_width"] = round(max(float(dp2.get("mod_width", 0.0)), min(am_db, 25.0) / 2.5 + min(fm_c, 80.0) / 7.5 + min(w_m, 1.2) * 3.5), 3)
        prof2["default_zero_note"] = dz_note
    elif dz_note:
        prof2["default_zero_note"] = dz_note
    prof2["default_psycho"] = dp2
    prof2["ac_v3"] = agg
    prof2["psycho_v3"] = compile_universal_psycho_tags(prof2, agg, max_tags=3)
    return prof2


def main() -> None:
    t0 = time.time()
    profs = [json.loads(l) for l in IN_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    man = json.loads((PROBE_DIR / "manifest.json").read_text(encoding="utf-8"))
    ir_mono, _ = sf.read(str(PROBE_DIR / "neutral_ref_cab_ir.wav"), dtype="float32")

    # Precompute Reference AudioCommons metrics once on main process
    ref_cache: Dict[str, List[Dict[str, float]]] = {}
    for role in ("guitar", "bass"):
        dry_list, cab_list = [], []
        for item in man[role]:
            y, sr = sf.read(str(PROBE_DIR / item["file"]), dtype="float32")
            lr = (y.T if y.ndim == 2 else np.vstack([y, y])).astype(np.float32)
            act = float(item["act_sec"])
            m_d = extract_audiocommons_7(loudness_norm_mono(lr, sr=SR, act_sec=act), sr=SR, act_sec=act)
            m_d.update(compute_clip_aux_physics(lr, sr=SR, act_sec=act))
            dry_list.append(m_d)
            if role == "guitar":
                lr_c = convolve_stereo_ir(lr, ir_mono)
                m_c = extract_audiocommons_7(loudness_norm_mono(lr_c, sr=SR, act_sec=act), sr=SR, act_sec=act)
                m_c.update(compute_clip_aux_physics(lr_c, sr=SR, act_sec=act))
                cab_list.append(m_c)
        ref_cache[f"{role}_dry"] = dry_list
        if cab_list:
            ref_cache[f"{role}_cab"] = cab_list
    print(f"Precomputed Reference AudioCommons metrics in {time.time()-t0:.1f}s. Probing {len(profs)} LV2 plugins with 12 workers...", flush=True)

    with ProcessPoolExecutor(max_workers=12, initializer=_init_worker, initargs=(ref_cache,)) as pool:
        out_profs = list(pool.map(_probe_one, profs))

    # Re-analyze all knob primary axes from raw 2-Pass probe measurements using upgraded first-principles psycho_card v3.2!
    if RAW_V2_DIR.is_dir() and CARDS_V2_PATH.exists():
        cards_by_nm = {json.loads(l)["name"]: json.loads(l) for l in CARDS_V2_PATH.open(encoding="utf-8") if l.strip()}
        raw_by_nm: Dict[str, Path] = {}
        for rf in RAW_V2_DIR.glob("*.json"):
            try:
                rd = json.loads(rf.read_text(encoding="utf-8"))
                raw_by_nm[rd.get("name") or rf.stem] = rf
            except Exception:
                pass
        re_cnt = 0
        for p in out_profs:
            nm = p["name"]
            if nm in raw_by_nm and nm in cards_by_nm:
                raw_d = json.loads(raw_by_nm[nm].read_text(encoding="utf-8"))
                new_p = pc_mod.build_psycho_profile(raw_d, cards_by_nm[nm])
                p["knobs"] = new_p["knobs"]
                re_cnt += 1
        print(f"Re-analyzed v3.2 first-principles knob axes for {re_cnt}/{len(out_profs)} LV2 plugins from raw 2-Pass probes.", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / "profiles_psycho.jsonl"
    out_p.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in out_profs) + "\n", encoding="utf-8")
    print(f"\nDONE probing {len(out_profs)} LV2 plugins in {time.time()-t0:.1f}s -> {out_p}", flush=True)

    # Print sample summary across slots
    for sl in ("amp", "cab", "drive", "comp", "delay", "reverb"):
        sub = [p for p in out_profs if p["slot"] == sl]
        print(f"\n--- LV2 {sl} (n={len(sub)}) ---")
        for p in sub[:6]:
            pv = p["psycho_v3"]
            ac = p["ac_v3"]
            print(f"  {p['name']:20s} | thd24={ac['thd24']:5.1f}% | tags={pv['compact_str']:24s} | Δbr={ac['ac_delta']['brightness']:+5.1f} Δwm={ac['ac_delta']['warmth']:+5.1f} Δrg={ac['ac_delta']['roughness']:+5.1f} Δsh={ac['ac_delta']['sharpness']:+5.1f}")


if __name__ == "__main__":
    main()
