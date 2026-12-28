#!/usr/bin/env python3
"""Perceptual-Manifold Isotropic Target Sampler (V14.2 Core Method).

Computes the exact local Perceptual Audio Jacobian `J(θ_0) = ∂Φ(x(θ)) / ∂θ` across all
Clean-121 LV2 devices using 64-band loudness-normalized log-Mel spectral features + dynamic
crest factor + reverb/delay tail ratio, performs SVD to prune the perceptual null-space
(dead-zone & level-only knobs), and samples multi-turn GT edit targets on an iso-perceptual
JND shell (`τ_JND ∈ [1.8, 4.5] dB`) rather than the distorted Euclidean knob hypercube:

    Δθ_i = (τ_JND / ||J(θ_0) u_i||_2) * u_i

where `u_i` mixes:
  - 60% sparse active cardinal knob axes (guaranteed surgical single-knob decoupling,
    with low-sensitivity musical knobs like mid/bass scaled up and hyper-sensitive knobs
    like preamp gain/volume scaled down to equal perceptual step size!)
  - 40% top-r SVD coupled principal sensitivity axes `v_1, ..., v_r` (holistic multi-knob
    timbral sculpting directions like bright+tight vs warm+thick).

Also includes `mode="euclidean_random"` for clean 1-flag ablation comparing Perceptual-Manifold
sampling against naive Euclidean uniform parameter perturbation.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_level_calib as calib  # type: ignore
import lv2_engine_linux as eng  # type: ignore

CARD_DIR = ROOT / "card_pipeline/out/cards_v25"
OUT_JAC_PATH = ROOT / "card_pipeline/out/cards_v25/perceptual_jacobian_clean121.json"
BASS_HINTS = ("bass", "svt", "alembic")

_W_HOST = None
_W_DIS: Dict[str, Tuple[np.ndarray, int, float]] = {}


def compute_perceptual_feature_vec(y_lr: np.ndarray, sr: int, act_sec: float) -> np.ndarray:
    """52-dim balanced 4-subdomain Stereo Spatio-Temporal perceptual feature vector:
      1. Body Spectral (24 log bands, 60Hz-12kHz, Mid channel, dB)        — amps/drives/EQ/cabs
      2. Tail Spectral (12 log bands, 80Hz-10kHz, ring-out rel body, dB)  — reverb/delay decay, mix, damp, high_cut
      3. Stereo Spatial (8 Side/Mid log bands + 2 L-R decorrelation dims) — stereo width, ping-pong, chorus/flanger
      4. Temporal/Dynamic (crest + body env STD + 4 LFO/echo mod bands)   — compression, tremolo/phaser rate, delay time
    """
    y_norm = calib.loudness_norm_body_stereo(y_lr, sr=sr, act_sec=act_sec, target_rms_db=-18.0)
    L, R = y_norm[0].astype(np.float64), y_norm[1].astype(np.float64)
    mid = 0.5 * (L + R)
    side = 0.5 * (L - R)
    n_act = min(len(mid), int(act_sec * sr))
    body_m = mid[:n_act]
    body_s = side[:n_act]
    nfft, hop = 2048, 512
    win = np.hanning(nfft)
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)

    def _avg_spec(sig: np.ndarray) -> np.ndarray:
        if len(sig) < nfft:
            sig = np.pad(sig, (0, nfft - len(sig)))
        frames = [np.abs(np.fft.rfft(sig[i : i + nfft] * win)) for i in range(0, len(sig) - nfft + 1, hop)]
        return np.mean(frames, axis=0) + 1e-7

    # 1. Body Spectral (24 log bands, 60Hz-12kHz)
    mag_m = _avg_spec(body_m)
    edges_body = np.geomspace(60.0, 12000.0, 25)
    feats: List[float] = []
    for a, b in zip(edges_body[:-1], edges_body[1:]):
        m = (freqs >= a) & (freqs < b)
        feats.append(float(20.0 * np.log10(np.mean(mag_m[m]) + 1e-7)) if np.any(m) else -100.0)

    # 2. Tail Spectral (12 log bands, 80Hz-10kHz, relative to active body RMS, dB)
    body_rms = float(np.sqrt(np.mean(body_m ** 2)) + 1e-7)
    t_start = n_act + int(0.08 * sr)
    t_end = min(len(mid), n_act + int(1.25 * sr))
    tail_m = mid[t_start:t_end]
    tail_L = L[t_start:t_end]
    tail_R = R[t_start:t_end]
    edges_tail = np.geomspace(80.0, 10000.0, 13)
    if len(tail_m) >= 512:
        mag_t = _avg_spec(tail_m)
        ref_scale = max(float(np.mean(mag_m)), 1e-7)
        for a, b in zip(edges_tail[:-1], edges_tail[1:]):
            m = (freqs >= a) & (freqs < b)
            val = float(20.0 * np.log10((np.mean(mag_t[m]) + 1e-7) / ref_scale)) if np.any(m) else -60.0
            feats.append(max(-60.0, val) * 0.75)
    else:
        feats.extend([-45.0] * 12)

    # 3. Stereo Spatial: 8 Side/Mid log bands (100Hz-10kHz) + 2 L-R decorrelation dims (body & tail)
    mag_s = _avg_spec(body_s)
    edges_st = np.geomspace(100.0, 10000.0, 9)
    for a, b in zip(edges_st[:-1], edges_st[1:]):
        m = (freqs >= a) & (freqs < b)
        if np.any(m):
            sm_db = float(20.0 * np.log10((np.mean(mag_s[m]) + 1e-6) / (np.mean(mag_m[m]) + 1e-6)))
            feats.append(max(-36.0, min(12.0, sm_db)) * 0.55)
        else:
            feats.append(-19.8)

    def _decorr_db(a_sig: np.ndarray, b_sig: np.ndarray) -> float:
        if len(a_sig) < 256:
            return 0.0
        na = float(np.linalg.norm(a_sig))
        nb = float(np.linalg.norm(b_sig))
        if na < 1e-6 or nb < 1e-6:
            return 0.0
        corr = float(np.clip(np.dot(a_sig, b_sig) / (na * nb), -1.0, 1.0))
        return 18.0 * (1.0 - corr)  # 0 (mono) -> 18 (uncorrelated stereo) -> 36 (out-of-phase)

    feats.append(_decorr_db(L[:n_act], R[:n_act]))
    feats.append(_decorr_db(tail_L, tail_R))

    # 4. Temporal Envelope & Modulation (6 dims: crest + env STD + 4 modulation-rate bands 1..14Hz)
    peak = float(np.percentile(np.abs(body_m), 99.5) + 1e-7)
    crest_db = float(20.0 * np.log10(peak / body_rms))
    feats.append(crest_db * 1.6)
    # Short-time RMS envelope (20ms hop -> 50Hz envelope sampling rate, captures tremolo/phaser/delay rhythm!)
    ehop = max(1, int(0.02 * sr))
    full_env = np.array([
        float(np.sqrt(np.mean(mid[i : i + ehop] ** 2)) + 1e-7)
        for i in range(0, max(ehop, len(mid) - ehop + 1), ehop)
    ], dtype=np.float64)
    env_db = 20.0 * np.log10(full_env / (np.mean(full_env) + 1e-7))
    feats.append(float(np.std(env_db[: int(act_sec / 0.02)])) * 1.4)
    # 4 modulation-rate bands (1-2.5Hz, 2.5-5Hz, 5-9Hz, 9-16Hz) on log-envelope spectrum
    env_ac = env_db - float(np.mean(env_db))
    mod_mag = np.abs(np.fft.rfft(env_ac)) / max(1.0, len(env_ac))
    mod_freqs = np.fft.rfftfreq(len(env_ac), d=0.02)
    for lo_f, hi_f in ((0.8, 2.5), (2.5, 5.0), (5.0, 9.0), (9.0, 16.0)):
        mm = (mod_freqs >= lo_f) & (mod_freqs < hi_f)
        feats.append(float(20.0 * np.log10(np.mean(mod_mag[mm]) + 1e-4)) * 0.45 if np.any(mm) else -36.0)

    return np.asarray(feats, dtype=np.float64)


def _init_jac_worker() -> None:
    global _W_HOST, _W_DIS
    _W_HOST = eng.LV2LinuxEngine(force_rebuild=False)
    di_dir = ROOT / "di_bank"
    specs = {
        "rock": ("Rock_strat.wav", 3.0, -26.0),
        "funk": ("Funk_strat.wav", 3.0, -26.0),
        "bass": ("fingering_bass.wav", 3.0, -26.0),
    }
    for k, (fn, mx, trms) in specs.items():
        y_lr, sr, act_sec = eng.load_di_wav(str(di_dir / fn), max_sec=mx, tail_sec=1.3)
        y_cal = calib.calibrate_di_active_rms(y_lr, sr=sr, act_sec=act_sec, target_act_rms_db=trms)
        _W_DIS[k] = (y_cal, int(sr), float(act_sec))


def _probe_device_jacobian(prof: Dict[str, Any]) -> Dict[str, Any]:
    """Compute real finite-difference perceptual Jacobian & SVD for one Clean-121 LV2 device."""
    nm = prof["name"]
    sl = prof["slot"]
    nl = nm.lower()
    is_bass = any(h in nl for h in BASS_HINTS)
    di_key = "bass" if is_bass else ("funk" if sl == "comp" else "rock")
    y_di, sr, act_sec = _W_DIS[di_key]

    has_builtin_cab = any("自带箱体" in t for t in (prof.get("topology_hints") or []))
    use_ref_cab = (sl in ("amp", "drive")) and (not is_bass) and (not has_builtin_cab)

    # Active operating point (enables bypass/comp/gate defaults cleanly)
    base_params: Dict[str, float] = {}
    req = prof.get("requires_enable")
    req_sym = req.get("symbol") if isinstance(req, dict) else None
    if req_sym:
        base_params[req_sym] = float(req.get("enable_val", 1.0))
    for k in prof.get("knobs") or []:
        sym = k["symbol"]
        mn, mx, df = float(k["min"]), float(k["max"]), float(k["default"])
        if sym == req_sym:
            continue
        if sl == "comp" and ("thresh" in sym.lower() or sym.lower() == "thr"):
            base_params[sym] = max(mn, min(mx, -20.0))
        elif sl == "comp" and ("ratio" in sym.lower() or sym.lower() == "rat"):
            base_params[sym] = max(mn, min(mx, 4.0))
        elif sl == "reverb" and any(w in sym.lower() for w in ("mix", "wet", "early", "late")):
            base_params[sym] = round(mn + 0.35 * (mx - mn), 4)
        else:
            base_params[sym] = df

    # Candidate continuous knobs (exclude toggle & enable switches)
    cont_knobs = [
        k for k in (prof.get("knobs") or [])
        if k.get("type") != "toggle"
        and k["symbol"] != req_sym
        and float(k["max"]) - float(k["min"]) > 1e-4
    ]

    def _render_feat(pdict: Dict[str, float]) -> Optional[np.ndarray]:
        blks = [{"plugin": nm, "params": pdict}]
        if use_ref_cab:
            blks.append({"plugin": "GxCabMarshall", "params": {"CBass": 0.0, "CTreble": 0.0}})
        r_blks, r_dag, _, _ = calib._resolve_board_on_host(_W_HOST, {"blocks": blks})
        if r_blks is None:
            return None
        try:
            y_out = _W_HOST.run_dag(r_dag, y_di) if r_dag is not None else _W_HOST.run_serial_chain(r_blks, y_di)
            y_out = np.asarray(y_out, dtype=np.float32)
            if y_out.size == 0 or not np.all(np.isfinite(y_out)):
                return None
            if float(np.sqrt(np.mean(y_out.astype(np.float64) ** 2))) < 1e-6:
                return None
            return compute_perceptual_feature_vec(y_out, sr, act_sec)
        except Exception:
            return None

    f0 = _render_feat(base_params)
    if f0 is None or not cont_knobs:
        return {
            "name": nm, "slot": sl, "knobs": [], "bounds": {}, "base_params": base_params,
            "knob_sens_db": {}, "active_knobs": [], "eff_rank": 0.0, "svd_axes": [],
        }

    ks_valid: List[str] = []
    cols: List[np.ndarray] = []
    knob_sens_db: Dict[str, float] = {}
    bounds: Dict[str, List[float]] = {}

    for k in cont_knobs:
        sym = k["symbol"]
        mn, mx = float(k["min"]), float(k["max"])
        cur = float(base_params.get(sym, float(k["default"])))
        step = 0.22 * (mx - mn)
        v_hi = min(mx, cur + step)
        v_lo = max(mn, cur - step)
        if v_hi - v_lo < 1e-5:
            continue
        p_hi = dict(base_params); p_hi[sym] = v_hi
        p_lo = dict(base_params); p_lo[sym] = v_lo
        f_hi = _render_feat(p_hi)
        f_lo = _render_feat(p_lo)
        if f_hi is None or f_lo is None:
            continue
        span_norm = (v_hi - v_lo) / (mx - mn)
        j_col = (f_hi - f_lo) / max(span_norm, 1e-6)
        rms_db = float(np.linalg.norm(j_col) / math.sqrt(len(j_col)))
        ks_valid.append(sym)
        cols.append(j_col)
        knob_sens_db[sym] = round(rms_db, 3)
        bounds[sym] = [mn, mx, round(cur, 4)]

    if not cols:
        return {
            "name": nm, "slot": sl, "knobs": [], "bounds": {}, "base_params": base_params,
            "knob_sens_db": {}, "active_knobs": [], "eff_rank": 0.0, "svd_axes": [],
        }

    J = np.stack(cols, axis=1)  # (66, D)
    _, S, Vt = np.linalg.svd(J, full_matrices=False)
    s_rms = S / math.sqrt(J.shape[0])  # RMS dB perceptual shift per unit normalized vector!
    ev = (S ** 2) / max(float(np.sum(S ** 2)), 1e-12)
    eff_rank = float(np.exp(-np.sum(ev * np.log(ev + 1e-12)))) if np.sum(S ** 2) > 1e-9 else 0.0

    # Active knobs: perceptual sensitivity >= 1.2 dB per full normalized sweep (prunes dead & level-only knobs!)
    active_knobs = [k for k in ks_valid if knob_sens_db[k] >= 1.2]
    # Active SVD coupled principal axes: keep top r <= 4 axes with s_rms >= 1.5 dB
    svd_axes = []
    for i in range(min(4, len(S))):
        if float(s_rms[i]) < 1.5:
            break
        svd_axes.append({
            "rank": i + 1,
            "sigma_rms_db": round(float(s_rms[i]), 3),
            "var_pct": round(float(ev[i]) * 100.0, 2),
            "weights": {ks_valid[j]: round(float(Vt[i, j]), 4) for j in range(len(ks_valid)) if abs(float(Vt[i, j])) >= 0.12},
        })

    return {
        "name": nm,
        "slot": sl,
        "knobs": ks_valid,
        "bounds": bounds,
        "base_params": {k: round(float(v), 4) for k, v in base_params.items()},
        "knob_sens_db": knob_sens_db,
        "active_knobs": active_knobs,
        "eff_rank": round(eff_rank, 3),
        "svd_axes": svd_axes,
    }


def build_clean121_jacobian_db(card_dir: Path = CARD_DIR, out_path: Path = OUT_JAC_PATH, workers: int = 8) -> Dict[str, Any]:
    t0 = time.time()
    profs = [json.loads(l) for l in (card_dir / "profiles_psycho.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_jac_worker) as ex:
        rows = list(ex.map(_probe_device_jacobian, profs))
    by_name = {r["name"]: r for r in rows}

    # Global diagnostics (paper table statistics!)
    tot_k = sum(len(r["knobs"]) for r in rows)
    act_k = sum(len(r["active_knobs"]) for r in rows)
    multi = [r for r in rows if len(r["knobs"]) >= 4 and r["eff_rank"] > 0]
    mean_er = float(np.mean([r["eff_rank"] / len(r["knobs"]) for r in multi])) if multi else 0.0
    top2_var = float(np.mean([sum(a["var_pct"] for a in r["svd_axes"][:2]) for r in multi if r["svd_axes"]])) if multi else 0.0

    summary = {
        "n_devices": len(rows),
        "total_cont_knobs": tot_k,
        "active_perceptual_knobs": act_k,
        "pruned_dead_or_level_pct": round(100.0 * (tot_k - act_k) / max(1, tot_k), 1),
        "multi_knob_devices_ge4": len(multi),
        "mean_eff_rank_ratio": round(mean_er, 3),
        "mean_top2_svd_var_pct": round(top2_var, 1),
        "elapsed_s": round(time.time() - t0, 1),
        "devices": by_name,
    }
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[Perceptual Jacobian Clean-121] {len(rows)} devices probed in {summary['elapsed_s']}s | "
        f"active={act_k}/{tot_k} (pruned {summary['pruned_dead_or_level_pct']}% dead/level-only) | "
        f"mean eff_rank/D={summary['mean_eff_rank_ratio']} | top-2 SVD var={summary['mean_top2_svd_var_pct']}% -> {out_path}",
        flush=True,
    )
    return summary


def sample_perceptual_manifold_edit(
    prev_board: Dict[str, Any],
    by_name: Dict[str, Dict[str, Any]],
    jac_devices: Dict[str, Dict[str, Any]],
    rng: random.Random,
    *,
    mode: str = "manifold",  # "manifold" | "euclidean_random"
    tau_jnd_range: Tuple[float, float] = (1.8, 4.8),
    compound_prob: float = 0.42,
) -> Optional[Dict[str, Any]]:
    """Perturb 1 or 2 active blocks/knobs of `prev_board` to synthesize a multi-turn GT target `B_target`.

    - `mode="manifold"` (V14.2 Unified):
        * ~58% single-block JND-calibrated iso-perceptual edit (cardinal active knob scaled by 1/||j_k||
          or top-3 SVD coupled principal axis scaled by 1/σ_i).
        * ~42% compound 2-way edit across TWO distinct blocks (e.g., amp/drive + reverb/delay/EQ) OR
          TWO distinct tone-shaping knobs on the same block (e.g., bass + treble), eliminating single-knob
          SFT overfitting!
        * Attaches exact measured `axis_label` & `direction` per edited knob so LLM-User verbalization
          stays semantically faithful to the actual physical parameter (no `volume` stealing `treble/bass`!).
    - `mode="euclidean_random"` (Ablation): uniform random perturbation in Euclidean knob space.
    """
    blocks = prev_board.get("blocks") or []
    cand_idxs = []
    for idx, blk in enumerate(blocks):
        nm = str(blk.get("plugin", "")).strip()
        jd = jac_devices.get(nm)
        if not jd:
            continue
        if mode == "manifold" and (jd.get("active_knobs") or jd.get("svd_axes")):
            cand_idxs.append(idx)
        elif mode == "euclidean_random" and jd.get("knobs"):
            cand_idxs.append(idx)
    if not cand_idxs:
        return None

    tgt_board = copy.deepcopy(prev_board)

    def _knob_axis_info(dev_nm: str, sym: str) -> Tuple[str, int]:
        for k in (by_name.get(dev_nm) or {}).get("knobs", []):
            if k["symbol"] == sym:
                return str(k.get("axis_label") or ""), int(k.get("direction", 0))
        return "", 0

    def _perturb_one_block(b_idx: int, allow_svd: bool, want_two_knobs: bool = False) -> Optional[Dict[str, Any]]:
        blk = tgt_board["blocks"][b_idx]
        nm = str(blk["plugin"]).strip()
        jd = jac_devices[nm]
        ps = dict(blk.get("params") or {})
        bounds = jd["bounds"]
        sens = jd["knob_sens_db"]
        changed: Dict[str, Tuple[float, float]] = {}
        changed_meta: Dict[str, Dict[str, Any]] = {}
        kind = mode

        if mode == "euclidean_random":
            n_pick = 2 if (want_two_knobs and len(jd["knobs"]) >= 2) else (1 if rng.random() < 0.65 else min(2, len(jd["knobs"])))
            for k in rng.sample(jd["knobs"], n_pick):
                mn, mx, df = bounds[k]
                cur = float(ps.get(k, df))
                sign = rng.choice([-1.0, 1.0])
                step = rng.uniform(0.15, 0.40) * (mx - mn)
                nv = max(mn, min(mx, cur + sign * step))
                if abs(nv - cur) < 0.08 * (mx - mn):
                    nv = max(mn, min(mx, cur - sign * step))
                nv = round(nv, 3)
                if abs(nv - cur) > 1e-4:
                    ps[k] = nv
                    changed[k] = (round(cur, 3), nv)
                    ax, dr = _knob_axis_info(nm, k)
                    changed_meta[k] = {"v0": round(cur, 3), "v1": nv, "axis": ax, "dir": dr}
        else:
            tau = rng.uniform(tau_jnd_range[0], tau_jnd_range[1])
            act_ks = list(jd.get("active_knobs") or [])
            if want_two_knobs and len(act_ks) >= 2:
                kind = "manifold_same_block_2way"
                # Prefer two knobs with DIFFERENT semantic axes (e.g. bass + treble or gain + treble)
                rng.shuffle(act_ks)
                picked_ks = [act_ks[0]]
                ax0, _ = _knob_axis_info(nm, act_ks[0])
                for cand_k in act_ks[1:]:
                    ax_c, _ = _knob_axis_info(nm, cand_k)
                    if ax_c != ax0 or not ax0:
                        picked_ks.append(cand_k)
                        break
                if len(picked_ks) < 2:
                    picked_ks.append(act_ks[1])
                for k in picked_ks:
                    mn, mx, df = bounds[k]
                    cur = float(ps.get(k, df))
                    s_k = max(float(sens.get(k, 2.0)), 0.8)
                    frac = min(0.55, max(0.10, (0.75 * tau) / s_k))
                    sign = rng.choice([-1.0, 1.0])
                    nv = max(mn, min(mx, cur + sign * frac * (mx - mn)))
                    if abs(nv - cur) < 0.06 * (mx - mn):
                        nv = max(mn, min(mx, cur - sign * frac * (mx - mn)))
                    nv = round(nv, 3)
                    if abs(nv - cur) > 1e-4:
                        ps[k] = nv
                        changed[k] = (round(cur, 3), nv)
                        ax, dr = _knob_axis_info(nm, k)
                        changed_meta[k] = {"v0": round(cur, 3), "v1": nv, "axis": ax, "dir": dr}
            else:
                use_svd = allow_svd and bool(jd.get("svd_axes")) and (len(act_ks) >= 2) and (rng.random() < 0.35)
                if use_svd:
                    kind = "manifold_svd_coupled"
                    ax_obj = rng.choice(jd["svd_axes"][:3])
                    sigma = max(float(ax_obj["sigma_rms_db"]), 0.8)
                    sign = rng.choice([-1.0, 1.0])
                    alpha = min(0.55, max(0.10, tau / sigma))
                    for try_sign in (sign, -sign):
                        for k, w in ax_obj["weights"].items():
                            if k not in bounds:
                                continue
                            mn, mx, df = bounds[k]
                            cur = float(ps.get(k, df))
                            delta = try_sign * alpha * float(w) * (mx - mn)
                            nv = round(max(mn, min(mx, cur + delta)), 3)
                            if abs(nv - cur) >= 0.025 * (mx - mn):
                                ps[k] = nv
                                changed[k] = (round(cur, 3), nv)
                                ax, dr = _knob_axis_info(nm, k)
                                changed_meta[k] = {"v0": round(cur, 3), "v1": nv, "axis": ax, "dir": dr}
                        if changed:
                            break
                elif act_ks:
                    kind = "manifold_cardinal_jnd"
                    # Balance selection across distinct semantic axes (avoid over-sampling 1st knob volume/gain!)
                    by_ax: Dict[str, List[str]] = {}
                    for k in act_ks:
                        ax_l, _ = _knob_axis_info(nm, k)
                        by_ax.setdefault(ax_l or k, []).append(k)
                    k = rng.choice(by_ax[rng.choice(list(by_ax.keys()))])
                    mn, mx, df = bounds[k]
                    cur = float(ps.get(k, df))
                    s_k = max(float(sens.get(k, 2.0)), 0.8)
                    frac = min(0.65, max(0.08, tau / s_k))
                    sign = rng.choice([-1.0, 1.0])
                    nv = max(mn, min(mx, cur + sign * frac * (mx - mn)))
                    if abs(nv - cur) < 0.05 * (mx - mn):
                        nv = max(mn, min(mx, cur - sign * frac * (mx - mn)))
                    nv = round(nv, 3)
                    if abs(nv - cur) > 1e-4:
                        ps[k] = nv
                        changed[k] = (round(cur, 3), nv)
                        ax, dr = _knob_axis_info(nm, k)
                        changed_meta[k] = {"v0": round(cur, 3), "v1": nv, "axis": ax, "dir": dr}

        if not changed:
            return None
        blk["params"] = ps
        return {"plugin": nm, "slot": jd["slot"], "changed": changed, "meta": changed_meta, "kind": kind}

    do_compound = (mode == "manifold") and (rng.random() < compound_prob)
    edited_blocks: List[Dict[str, Any]] = []
    if do_compound and len(cand_idxs) >= 2 and rng.random() < 0.72:
        # 2-Block Compound Edit (e.g., Amp/Drive + Reverb/Delay/EQ/Comp!)
        b1, b2 = rng.sample(cand_idxs, 2)
        e1 = _perturb_one_block(b1, allow_svd=False, want_two_knobs=False)
        e2 = _perturb_one_block(b2, allow_svd=False, want_two_knobs=False)
        if e1:
            edited_blocks.append(e1)
        if e2:
            edited_blocks.append(e2)
        edit_kind = "manifold_compound_2block" if len(edited_blocks) == 2 else (edited_blocks[0]["kind"] if edited_blocks else mode)
    elif do_compound:
        # Same-block 2-knob compound edit (e.g., bass + treble on amp!)
        b1 = rng.choice(cand_idxs)
        e1 = _perturb_one_block(b1, allow_svd=False, want_two_knobs=True)
        if e1:
            edited_blocks.append(e1)
        edit_kind = e1["kind"] if e1 else mode
    else:
        b1 = rng.choice(cand_idxs)
        e1 = _perturb_one_block(b1, allow_svd=True, want_two_knobs=False)
        if e1:
            edited_blocks.append(e1)
        edit_kind = e1["kind"] if e1 else mode

    if not edited_blocks:
        return None
    primary = edited_blocks[0]
    return {
        "prev_board": prev_board,
        "target_board": tgt_board,
        "target_plugin": primary["plugin"],
        "target_slot": primary["slot"],
        "changed_knobs": primary["changed"],
        "edited_blocks": edited_blocks,
        "edit_kind": edit_kind,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=OUT_JAC_PATH)
    args = ap.parse_args()
    build_clean121_jacobian_db(CARD_DIR, args.out, workers=args.workers)
