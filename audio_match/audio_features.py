#!/usr/bin/env python3
"""Shared 48 kHz Stereo Audio Feature Extraction, Separation Degradation Augmentation,
Acoustic Diagnosis CoT Formatter, and Content-Invariant Losses for PedaLM-Ear.

Single source of truth imported by:
  - build_audio_match_dataset.py
  - train_fx_encoder.py
  - train_pedalm_ear.py
  - optimize_chain.py
  - eval_end_to_end.py
"""
from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.signal as sps
import torch
import torch.nn.functional as F

SR = 48000
ACT_SEC = 3.00
TAIL_SEC = 0.84
TOT_SEC = ACT_SEC + TAIL_SEC  # 3.84s = 184,320 samples
ACT_SAMPLES = int(round(ACT_SEC * SR))
TOT_SAMPLES = int(round(TOT_SEC * SR))

N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
MAX_FRAMES = 360  # 184320 / 512 = 360 exactly
F_MIN = 30.0
F_MAX = 16000.0

SLOT_NAMES = ("gate", "comp", "drive", "amp", "cab", "eq_filter", "mod_pitch", "delay", "reverb")
SLOT_TO_IDX = {s: i for i, s in enumerate(SLOT_NAMES)}

_MEL_FB_CACHE: Dict[Tuple[int, int, int, float, float], np.ndarray] = {}
_HANN_CACHE: Dict[int, np.ndarray] = {}
_TORCH_MEL_CACHE: Dict[Tuple[int, int, int, float, float, str], Tuple[torch.Tensor, torch.Tensor]] = {}


def _build_slaney_mel_fb_np(
    sr: int = SR,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    fmin: float = F_MIN,
    fmax: float = F_MAX,
) -> np.ndarray:
    key = (sr, n_fft, n_mels, float(fmin), float(fmax))
    if key in _MEL_FB_CACHE:
        return _MEL_FB_CACHE[key]
    n_freqs = n_fft // 2 + 1
    freqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)
    hz_to_mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel_to_hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    m_pts = np.linspace(hz_to_mel(fmin), hz_to_mel(min(fmax, sr / 2.0)), n_mels + 2)
    f_pts = mel_to_hz(m_pts)
    fb = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        fl, fc, fr = f_pts[i], f_pts[i + 1], f_pts[i + 2]
        up = (freqs - fl) / max(fc - fl, 1e-12)
        down = (fr - freqs) / max(fr - fc, 1e-12)
        tri = np.clip(np.minimum(up, down), 0.0, None)
        tri *= 2.0 / max(fr - fl, 1e-12)
        fb[i] = tri
    fb32 = fb.astype(np.float32)
    _MEL_FB_CACHE[key] = fb32
    return fb32


def ensure_stereo_2xN(audio: np.ndarray, target_len: Optional[int] = TOT_SAMPLES) -> np.ndarray:
    arr = np.nan_to_num(np.asarray(audio, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim == 1:
        lr = np.vstack([arr, arr])
    elif arr.shape[0] == 2:
        lr = arr
    elif arr.shape[1] == 2:
        lr = arr.T
    else:
        m = arr[0] if arr.shape[0] <= arr.shape[1] else arr[:, 0]
        lr = np.vstack([m, m])
    if target_len is not None:
        n = lr.shape[1]
        if n > target_len:
            lr = lr[:, :target_len]
        elif n < target_len:
            lr = np.pad(lr, ((0, 0), (0, target_len - n)), mode="constant")
    return np.ascontiguousarray(lr, dtype=np.float32)


def loudness_norm_body_stereo(
    audio_lr: np.ndarray,
    sr: int = SR,
    act_sec: float = ACT_SEC,
    target_rms_db: float = -18.0,
) -> np.ndarray:
    lr = ensure_stereo_2xN(audio_lr, target_len=None)
    act_n = min(lr.shape[1], int(max(act_sec, 0.5) * sr))
    mono = 0.5 * (lr[0, :act_n] + lr[1, :act_n]).astype(np.float64)
    rms = float(np.sqrt(np.mean(mono ** 2)) + 1e-12)
    gain = min((10.0 ** (target_rms_db / 20.0)) / rms, 20.0)
    y = lr * float(gain)
    pk = float(np.max(np.abs(y)) + 1e-12)
    ceil = 10.0 ** (-1.0 / 20.0)
    if pk > ceil:
        y = y * (ceil / pk)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def _stft_mag_np(x: np.ndarray, n_fft: int = N_FFT, hop: int = HOP_LENGTH) -> np.ndarray:
    if n_fft not in _HANN_CACHE:
        _HANN_CACHE[n_fft] = np.hanning(n_fft).astype(np.float32)
    win = _HANN_CACHE[n_fft]
    pad = n_fft // 2
    xp = np.pad(x.astype(np.float32), (pad, pad), mode="reflect")
    n_frames = 1 + (len(xp) - n_fft) // hop
    if n_frames <= 0:
        return np.zeros((n_fft // 2 + 1, 1), dtype=np.float32)
    stride = xp.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        xp, shape=(n_frames, n_fft), strides=(hop * stride, stride)
    )
    spec = np.fft.rfft(frames * win[None, :], axis=1)
    return np.abs(spec).T.astype(np.float32)  # (F, T)


def audio_to_stereo_logmel(
    audio_lr: np.ndarray,
    sr: int = SR,
    act_sec: float = ACT_SEC,
    max_frames: int = MAX_FRAMES,
    as_fp16: bool = True,
) -> np.ndarray:
    """Loudness-normalized 48 kHz Stereo (Mid, Side) 128-bin Log-Mel `(2, 128, 360)`.

    Uses `log1p(10.0 * mel)` so quiet reverb tails & stereo chorus side energy remain
    high-SNR while pure silence stays cleanly at 0.0.
    """
    lr = ensure_stereo_2xN(audio_lr, target_len=TOT_SAMPLES)
    lr = loudness_norm_body_stereo(lr, sr=sr, act_sec=act_sec, target_rms_db=-18.0)
    mid = 0.5 * (lr[0] + lr[1])
    side = 0.5 * (lr[0] - lr[1])
    fb = _build_slaney_mel_fb_np(sr=sr, n_fft=N_FFT, n_mels=N_MELS, fmin=F_MIN, fmax=F_MAX)
    mag_m = _stft_mag_np(mid, n_fft=N_FFT, hop=HOP_LENGTH)
    mag_s = _stft_mag_np(side, n_fft=N_FFT, hop=HOP_LENGTH)
    mel_m = np.log1p(10.0 * (fb @ mag_m))
    mel_s = np.log1p(10.0 * (fb @ mag_s))
    feat = np.stack([mel_m, mel_s], axis=0)  # (2, 128, T)
    T = feat.shape[-1]
    if T >= max_frames:
        feat = feat[:, :, :max_frames]
    else:
        feat = np.pad(feat, ((0, 0), (0, 0), (0, max_frames - T)), mode="constant")
    return feat.astype(np.float16 if as_fp16 else np.float32)


def audio_to_stereo_logmel_torch(
    audio_lr: torch.Tensor,
    sr: int = SR,
    max_frames: int = MAX_FRAMES,
) -> torch.Tensor:
    """Fast GPU/CPU torch equivalent of `audio_to_stereo_logmel` for batch inference/eval."""
    dev = str(audio_lr.device)
    key = (sr, N_FFT, N_MELS, F_MIN, F_MAX, dev)
    if key not in _TORCH_MEL_CACHE:
        fb = torch.from_numpy(_build_slaney_mel_fb_np(sr, N_FFT, N_MELS, F_MIN, F_MAX)).to(audio_lr.device)
        win = torch.hann_window(N_FFT, device=audio_lr.device, dtype=torch.float32)
        _TORCH_MEL_CACHE[key] = (fb, win)
    fb, win = _TORCH_MEL_CACHE[key]
    if audio_lr.ndim == 2:
        audio_lr = audio_lr.unsqueeze(0)
    B, C, N = audio_lr.shape
    if N < TOT_SAMPLES:
        audio_lr = F.pad(audio_lr, (0, TOT_SAMPLES - N))
    else:
        audio_lr = audio_lr[:, :, :TOT_SAMPLES]
    mid = 0.5 * (audio_lr[:, 0] + audio_lr[:, 1])
    side = 0.5 * (audio_lr[:, 0] - audio_lr[:, 1])
    # Body RMS norm to -18 dBFS
    act_rms = torch.sqrt(mid[:, :ACT_SAMPLES].pow(2).mean(dim=-1, keepdim=True) + 1e-12)
    gain = torch.clamp((10.0 ** (-18.0 / 20.0)) / act_rms, max=20.0)
    mid = mid * gain
    side = side * gain
    spec_m = torch.stft(mid, N_FFT, hop_length=HOP_LENGTH, win_length=N_FFT, window=win, center=True, return_complex=True).abs()
    spec_s = torch.stft(side, N_FFT, hop_length=HOP_LENGTH, win_length=N_FFT, window=win, center=True, return_complex=True).abs()
    mel_m = torch.log1p(10.0 * torch.matmul(fb, spec_m))
    mel_s = torch.log1p(10.0 * torch.matmul(fb, spec_s))
    feat = torch.stack([mel_m, mel_s], dim=1)  # (B, 2, 128, T)
    if feat.shape[-1] >= max_frames:
        feat = feat[:, :, :, :max_frames]
    else:
        feat = F.pad(feat, (0, max_frames - feat.shape[-1]))
    return feat


def extract_acoustic_profile(audio_lr: np.ndarray, sr: int = SR, act_sec: float = ACT_SEC) -> Dict[str, Any]:
    """Deterministic psychoacoustic profile (dynamics, 6-band balance, tail, stereo, modulation)."""
    lr_raw = ensure_stereo_2xN(audio_lr, target_len=None)
    act_n = min(lr_raw.shape[1], int(act_sec * sr))
    act_raw = lr_raw[:, :act_n]
    mono_raw = 0.5 * (act_raw[0] + act_raw[1])
    rms_raw = float(np.sqrt(np.mean(mono_raw.astype(np.float64) ** 2)) + 1e-12)
    peak_raw = float(np.max(np.abs(act_raw.astype(np.float64))) + 1e-12)
    rms_db_raw = 20.0 * math.log10(rms_raw)
    peak_db_raw = 20.0 * math.log10(peak_raw)

    lr = loudness_norm_body_stereo(lr_raw, sr=sr, act_sec=act_sec, target_rms_db=-18.0)
    act = lr[:, :act_n]
    tail = lr[:, act_n:] if lr.shape[1] > act_n + 1024 else np.zeros((2, 1024), dtype=np.float32)

    mid = 0.5 * (act[0] + act[1])
    side = 0.5 * (act[0] - act[1])
    tail_mid = 0.5 * (tail[0] + tail[1])

    rms = float(np.sqrt(np.mean(mid.astype(np.float64) ** 2)) + 1e-12)
    p995 = float(np.percentile(np.abs(mid), 99.5) + 1e-12)
    crest_db = 20.0 * math.log10(p995 / rms)
    tail_rms = float(np.sqrt(np.mean(tail_mid.astype(np.float64) ** 2)) + 1e-12)
    tail_vs_body_db = 20.0 * math.log10(tail_rms / rms)
    stereo_width = float(np.sqrt(np.mean(side.astype(np.float64) ** 2)) / (rms + 1e-12))

    # Spectral stats from STFT magnitude
    S = _stft_mag_np(mid, n_fft=2048, hop=512) + 1e-8  # (1025, T)
    freqs = np.fft.rfftfreq(2048, 1.0 / sr)
    mag_mean = np.mean(S, axis=1)
    p_mean = np.mean(S ** 2, axis=1)
    ps = float(np.sum(p_mean) + 1e-12)
    centroid_hz = float(np.sum(freqs * mag_mean) / (np.sum(mag_mean) + 1e-12))
    flatness = float(np.exp(np.mean(np.log(mag_mean + 1e-12))) / (np.mean(mag_mean) + 1e-12))
    csum = np.cumsum(p_mean) / ps
    rolloff85_hz = float(freqs[min(len(freqs) - 1, int(np.searchsorted(csum, 0.85)))])

    bands = [
        float(np.sum(p_mean[freqs < 120.0]) / ps),
        float(np.sum(p_mean[(freqs >= 120.0) & (freqs < 300.0)]) / ps),
        float(np.sum(p_mean[(freqs >= 300.0) & (freqs < 800.0)]) / ps),
        float(np.sum(p_mean[(freqs >= 800.0) & (freqs < 2500.0)]) / ps),
        float(np.sum(p_mean[(freqs >= 2500.0) & (freqs < 6000.0)]) / ps),
        float(np.sum(p_mean[freqs >= 6000.0]) / ps),
    ]

    # Modulation spectrum on 350-4000 Hz sub-band envelope (detects chorus/phaser/tremolo/slapback)
    m_band = (freqs >= 350.0) & (freqs <= 4000.0)
    env = np.mean(S[m_band, :], axis=0)
    env_dc = float(np.mean(env) + 1e-8)
    env_ac = (env - env_dc) / env_dc
    frame_sr = sr / 512.0  # 93.75 Hz
    mod_fft = np.abs(np.fft.rfft(env_ac * np.hanning(len(env_ac))))
    mod_freqs = np.fft.rfftfreq(len(env_ac), 1.0 / frame_sr)
    mod_mask = (mod_freqs >= 0.5) & (mod_freqs <= 12.0)
    if np.any(mod_mask):
        mod_sub = mod_fft[mod_mask]
        mod_f_sub = mod_freqs[mod_mask]
        pk_i = int(np.argmax(mod_sub))
        mod_peak_ratio = float(mod_sub[pk_i] / (np.mean(mod_sub) + 1e-8))
        mod_rate_hz = float(mod_f_sub[pk_i])
    else:
        mod_peak_ratio, mod_rate_hz = 1.0, 0.0

    is_valid = not (rms_db_raw < -65.0 or peak_db_raw > 18.0 or (tail_vs_body_db > 5.0 and rms_db_raw > -25.0))

    # Compact numeric vector (13 dims) for auxiliary regression head in Guitar-FX-Encoder
    vec = [
        crest_db / 20.0,
        math.log1p(centroid_hz / 1000.0),
        math.log(flatness + 1e-5) / 10.0,
        rolloff85_hz / 10000.0,
        max(-40.0, min(5.0, tail_vs_body_db)) / 20.0,
        min(2.0, stereo_width),
        min(5.0, mod_peak_ratio) / 5.0,
        *bands,
    ]
    return {
        "valid": bool(is_valid),
        "rms_db_raw": round(rms_db_raw, 2),
        "crest_db": round(crest_db, 2),
        "centroid_hz": round(centroid_hz, 1),
        "flatness": round(flatness, 5),
        "rolloff85_hz": round(rolloff85_hz, 1),
        "tail_vs_body_db": round(tail_vs_body_db, 2),
        "stereo_width": round(stereo_width, 3),
        "mod_peak_ratio": round(mod_peak_ratio, 2),
        "mod_rate_hz": round(mod_rate_hz, 2),
        "bands_6": [round(b, 4) for b in bands],
        "reg_vec": [round(float(v), 5) for v in vec],
    }


def format_acoustic_cot(
    profile: Dict[str, Any],
    slots: Sequence[str],
    instrument: str = "electric guitar",
) -> str:
    """Compact, 100% acoustically grounded `<think>` block (~35 tokens) shared by all train/augmented rows."""
    crest = float(profile["crest_db"])
    flat = float(profile["flatness"])
    cent = float(profile["centroid_hz"])
    tail = float(profile["tail_vs_body_db"])
    sw = float(profile["stereo_width"])
    is_bass = "bass" in instrument.lower()

    if crest < 8.5 or flat > 0.004:
        gain_tag = "high_gain"
    elif crest < 11.2 or flat > 0.001:
        gain_tag = "crunch"
    else:
        gain_tag = "clean"

    if is_bass:
        bright_tag = "bright" if cent > 1100 else ("warm" if cent < 550 else "balanced")
    else:
        bright_tag = "bright" if cent > 1950 else ("dark" if cent < 1100 else "balanced")

    if tail > -15.5:
        space_tag = "wet_tail"
    elif tail > -24.0:
        space_tag = "ambience"
    else:
        space_tag = "dry"

    stereo_tag = "wide_stereo" if sw > 0.25 else ("mild_stereo" if sw > 0.05 else "mono")
    slot_str = " -> ".join(slots) if slots else "direct"
    return (
        f"gain={gain_tag} (crest={crest:.1f}dB), tone={bright_tag} (centroid={cent:.0f}Hz), "
        f"space={space_tag} (tail={tail:.1f}dB), width={stereo_tag} ({sw:.2f}). "
        f"chain_plan: {slot_str}."
    )


def apply_sep_degradation(audio_lr: np.ndarray, rng: random.Random, sr: int = SR) -> np.ndarray:
    """Simulate real BS-RoFormer-SW guitar stem separation artifacts:
    1) 5.5–11 kHz air-band attenuation (-2 to -11 dB, matching measured cymbal masking)
    2) Subtle colored backing bleed noise (18–32 dB SNR)
    3) Mild random stereo-width perturbation (+-12%) and micro time-shift (+-80ms)
    """
    y = ensure_stereo_2xN(audio_lr, target_len=TOT_SAMPLES).copy()

    # 1. Smooth high-shelf / low-pass attenuation above cutoff (5.5 - 11.5 kHz)
    fc = rng.uniform(5500.0, 11500.0)
    atten_db = rng.uniform(-11.0, -2.0)
    n_fft = 2048
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    # Smooth sigmoid transition in frequency domain -> minimum-phase-like zero-phase FIR
    trans = 1.0 / (1.0 + np.exp(-(freqs - fc) / 900.0))
    gain_lin = 10.0 ** ((atten_db * trans) / 20.0)
    ir = np.fft.irfft(gain_lin, n=n_fft).astype(np.float32)
    ir = np.fft.fftshift(ir)[n_fft // 2 - 128 : n_fft // 2 + 128]
    ir *= np.hanning(len(ir)).astype(np.float32)
    for c in range(2):
        y[c] = sps.fftconvolve(y[c], ir, mode="same").astype(np.float32)

    # 2. Subtle band-limited colored bleed (simulates faint drum/bass leakage)
    if rng.random() < 0.75:
        np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
        noise = np_rng.standard_normal(y.shape).astype(np.float32)
        # Pink-ish low-mid + cymbal residual shaping
        b_bp, a_bp = sps.butter(2, [120.0 / (sr / 2.0), 7500.0 / (sr / 2.0)], btype="band")
        for c in range(2):
            noise[c] = sps.lfilter(b_bp, a_bp, noise[c]).astype(np.float32)
        sig_rms = float(np.sqrt(np.mean(y[:, :ACT_SAMPLES] ** 2)) + 1e-8)
        n_rms = float(np.sqrt(np.mean(noise ** 2)) + 1e-8)
        snr_db = rng.uniform(18.0, 32.0)
        y = y + noise * (sig_rms / n_rms) * (10.0 ** (-snr_db / 20.0))

    # 3. Mild stereo width jitter
    mid = 0.5 * (y[0] + y[1])
    side = 0.5 * (y[0] - y[1]) * rng.uniform(0.88, 1.12)
    y = np.vstack([mid + side, mid - side]).astype(np.float32)

    # 4. Occasional mild timing jitter (+-60ms)
    if rng.random() < 0.5:
        shift = rng.randint(-int(0.06 * sr), int(0.06 * sr))
        if shift > 0:
            y = np.pad(y[:, :-shift], ((0, 0), (shift, 0)), mode="constant")
        elif shift < 0:
            y = np.pad(y[:, -shift:], ((0, 0), (0, -shift)), mode="constant")

    return np.clip(y, -1.0, 1.0).astype(np.float32)


def compute_ltas_32band(audio_lr: np.ndarray, sr: int = SR, f_lo: float = 80.0, f_hi: float = 7500.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """32 log-spaced bands (80 Hz - 7.5 kHz, robust to separation >8 kHz drop):
    returns (mean_db_centered, p25_db_centered, p85_db_centered)."""
    lr = loudness_norm_body_stereo(audio_lr, sr=sr, act_sec=ACT_SEC, target_rms_db=-18.0)
    mid = 0.5 * (lr[0, :ACT_SAMPLES] + lr[1, :ACT_SAMPLES])
    S = _stft_mag_np(mid, n_fft=2048, hop=512)
    freqs = np.fft.rfftfreq(2048, 1.0 / sr)
    db_tf = 20.0 * np.log10(S + 1e-6)  # (F, T)
    edges = np.geomspace(f_lo, f_hi, 33)
    b_mean = np.zeros(32, dtype=np.float32)
    b_p25 = np.zeros(32, dtype=np.float32)
    b_p85 = np.zeros(32, dtype=np.float32)
    for i in range(32):
        m = (freqs >= edges[i]) & (freqs < edges[i + 1])
        if not np.any(m):
            idx = int(np.argmin(np.abs(freqs - 0.5 * (edges[i] + edges[i + 1]))))
            vals = db_tf[idx]
        else:
            vals = np.mean(db_tf[m], axis=0)
        b_mean[i] = float(np.mean(vals))
        b_p25[i] = float(np.percentile(vals, 25))
        b_p85[i] = float(np.percentile(vals, 85))
    mu = float(np.mean(b_mean))
    return b_mean - mu, b_p25 - mu, b_p85 - mu


def compute_mod_spectrum(audio_lr: np.ndarray, sr: int = SR, n_bins: int = 16) -> np.ndarray:
    """Normalized 0.5-12 Hz envelope modulation spectrum on 350-4000 Hz band."""
    lr = loudness_norm_body_stereo(audio_lr, sr=sr, act_sec=ACT_SEC, target_rms_db=-18.0)
    mid = 0.5 * (lr[0, :ACT_SAMPLES] + lr[1, :ACT_SAMPLES])
    S = _stft_mag_np(mid, n_fft=2048, hop=512)
    freqs = np.fft.rfftfreq(2048, 1.0 / sr)
    env = np.mean(S[(freqs >= 350.0) & (freqs <= 4000.0)], axis=0)
    env = (env - np.mean(env)) / (np.mean(env) + 1e-8)
    frame_sr = sr / 512.0
    mfft = np.abs(np.fft.rfft(env * np.hanning(len(env))))
    mfreqs = np.fft.rfftfreq(len(env), 1.0 / frame_sr)
    edges = np.geomspace(0.5, 12.0, n_bins + 1)
    out = np.zeros(n_bins, dtype=np.float32)
    for i in range(n_bins):
        m = (mfreqs >= edges[i]) & (mfreqs < edges[i + 1])
        out[i] = float(np.mean(mfft[m])) if np.any(m) else 0.0
    return out / (float(np.sum(out)) + 1e-6)


def content_invariant_acoustic_loss(est_lr: np.ndarray, ref_lr: np.ndarray, sr: int = SR) -> Tuple[float, Dict[str, float]]:
    """Content-invariant multi-feature perceptual loss for Unpaired blind tone matching."""
    em, e25, e85 = compute_ltas_32band(est_lr, sr=sr)
    rm, r25, r85 = compute_ltas_32band(ref_lr, sr=sr)
    ltas_mae = float(np.mean(np.abs(em - rm)))
    q_mae = 0.5 * (float(np.mean(np.abs(e25 - r25))) + float(np.mean(np.abs(e85 - r85))))

    pe = extract_acoustic_profile(est_lr, sr=sr)
    pr = extract_acoustic_profile(ref_lr, sr=sr)
    crest_err = abs(pe["crest_db"] - pr["crest_db"])
    flat_err = abs(math.log(pe["flatness"] + 1e-6) - math.log(pr["flatness"] + 1e-6))
    stereo_err = abs(pe["stereo_width"] - pr["stereo_width"])
    tail_err = abs(max(-35.0, pe["tail_vs_body_db"]) - max(-35.0, pr["tail_vs_body_db"])) / 10.0

    mod_e = compute_mod_spectrum(est_lr, sr=sr)
    mod_r = compute_mod_spectrum(ref_lr, sr=sr)
    mod_err = float(np.mean(np.abs(mod_e - mod_r))) * 20.0

    total = (
        0.22 * ltas_mae
        + 0.12 * q_mae
        + 0.12 * crest_err
        + 0.12 * flat_err
        + 0.60 * stereo_err
        + 0.25 * tail_err
        + 0.15 * mod_err
    )
    return float(total), {
        "ltas_mae_db": round(ltas_mae, 3),
        "q_mae_db": round(q_mae, 3),
        "crest_err_db": round(crest_err, 3),
        "stereo_err": round(stereo_err, 3),
        "tail_err": round(tail_err, 3),
        "mod_err": round(mod_err, 3),
    }
