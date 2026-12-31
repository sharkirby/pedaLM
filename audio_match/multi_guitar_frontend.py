#!/usr/bin/env python3
"""Multi-Guitar Separation + STFT Spatial Panning Decomposition + Cleanest-Window Extractor.

Addresses real songs containing MULTIPLE guitar tracks (e.g. Hard-L Rhythm + Hard-R Rhythm
+ Centered Lead Solo):
  1. Runs `BS-RoFormer-SW` (6-stem SOTA) to extract the stereo `guitar` stem from the full mix.
  2. Applies STFT Inter-Channel Level / Panning Soft-Masking (Azimuth / Mid-Left-Right) to
     decompose the stereo guitar stem into distinct spatial guitar tracks:
       - `full_stereo`  : full stereo guitar (best for single stereo chorus/delay guitar)
       - `center_lead`  : center-panned guitar (isolates Lead Solos / center riffs)
       - `left_rhythm`  : left-panned guitar (isolates Hard-L Rhythm guitar)
       - `right_rhythm` : right-panned guitar (isolates Hard-R Rhythm guitar)
  3. Automatically locates the highest-SNR 3.84s tone-matching window per active spatial track
     and reports whether multiple distinct guitars are detected!
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf

ROOT = Path("/data/local/guitar_oia_train")
if str(ROOT / "audio_match") not in sys.path:
    sys.path.insert(0, str(ROOT / "audio_match"))

import audio_features as af  # type: ignore

SEP_VENV_PY = Path("/data/local/sound_match_exp/venv/bin/python")
SEP_MODEL_DIR = Path("/data/local/sound_match_exp/models/separator")
SEP_MODEL_NAME = "BS-Roformer-SW.ckpt"


def run_bs_roformer_guitar(mix_wav: Path, out_dir: Path) -> Path:
    """Invoke BS-RoFormer-SW via sound_match_exp venv (CPU-safe, never interrupts GPUs)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Match exact stem tag `_(guitar)_` / `_(Guitar)_` so input filenames containing "guitar" never false-match bass/drums!
    existing = sorted(out_dir.glob("*_(guitar)_*.wav")) + sorted(out_dir.glob("*_(Guitar)_*.wav"))
    if existing:
        return existing[0]

    helper = (
        "import os, sys; os.environ['CUDA_VISIBLE_DEVICES']=''; "
        "from audio_separator.separator import Separator; "
        f"sep = Separator(output_dir={str(out_dir)!r}, model_file_dir={str(SEP_MODEL_DIR)!r}, use_autocast=False); "
        f"sep.load_model(model_filename={SEP_MODEL_NAME!r}); "
        f"outs = sep.separate({str(mix_wav)!r}); "
        "print('SEP_OUTS:', outs)"
    )
    proc = subprocess.run([str(SEP_VENV_PY), "-c", helper], capture_output=True, text=True, check=True)
    cands = sorted(out_dir.glob("*_(guitar)_*.wav")) + sorted(out_dir.glob("*_(Guitar)_*.wav"))
    if not cands:
        raise RuntimeError(f"BS-RoFormer-SW produced no guitar stem. stdout={proc.stdout}\nstderr={proc.stderr}")
    return cands[0]


def decompose_stereo_guitar_panning(
    stereo_lr: np.ndarray,
    sr: int = af.SR,
    n_fft: int = 2048,
    hop: int = 512,
    sharpness: float = 1.35,
    mask_floor: float = 0.04,
) -> Dict[str, np.ndarray]:
    """STFT Panning / Azimuth Soft-Masking (Center vs Left vs Right) on stereo guitar stem.

    For each time-frequency bin (f, t):
      - `pan = (|L| - |R|) / (|L| + |R| + eps)` in [-1, +1]
      - `coh = Re(L * conj(R)) / (|L|*|R| + eps)` in [-1, +1] (in-phase center coherence)
      - Center mask favors `|pan| ~ 0` AND positive phase coherence `coh > 0`
      - Left mask favors `pan > 0.25`
      - Right mask favors `pan < -0.25`
    Masks are soft Wiener-normalized so tonal artifacts stay minimal!
    """
    lr = af.ensure_stereo_2xN(stereo_lr, target_len=None)
    L, R = lr[0], lr[1]
    SL = librosa.stft(L, n_fft=n_fft, hop_length=hop, window="hann")
    SR_stft = librosa.stft(R, n_fft=n_fft, hop_length=hop, window="hann")

    magL = np.abs(SL) + 1e-8
    magR = np.abs(SR_stft) + 1e-8
    pan = (magL - magR) / (magL + magR)  # +1 = hard left, -1 = hard right, 0 = center
    coh = np.real(SL * np.conj(SR_stft)) / (magL * magR)

    # Smooth pan & coherence gently over time (5 frames ~50ms) to avoid musical noise
    from scipy.ndimage import uniform_filter1d
    pan_s = uniform_filter1d(pan, size=5, axis=1)
    coh_s = uniform_filter1d(coh, size=5, axis=1)

    w_left = np.clip((pan_s - 0.12) / 0.55, 0.0, 1.0) ** sharpness
    w_right = np.clip((-pan_s - 0.12) / 0.55, 0.0, 1.0) ** sharpness
    w_center = (np.clip(1.0 - np.abs(pan_s) / 0.45, 0.0, 1.0) ** sharpness) * np.clip(0.5 * (coh_s + 1.0), 0.0, 1.0)

    denom = w_left + w_right + w_center + 1e-6
    m_left = mask_floor + (1.0 - mask_floor) * (w_left / denom)
    m_right = mask_floor + (1.0 - mask_floor) * (w_right / denom)
    m_center = mask_floor + (1.0 - mask_floor) * (w_center / denom)

    # Reconstruct time-domain mono->dual-mono candidates (cleanest for tone matching!)
    sig_left = librosa.istft(SL * m_left, hop_length=hop, window="hann", length=len(L)).astype(np.float32)
    sig_right = librosa.istft(SR_stft * m_right, hop_length=hop, window="hann", length=len(R)).astype(np.float32)
    sig_center = librosa.istft(0.5 * (SL + SR_stft) * m_center, hop_length=hop, window="hann", length=len(L)).astype(np.float32)

    return {
        "full_stereo": lr.astype(np.float32),
        "center_lead": np.vstack([sig_center, sig_center]),
        "left_rhythm": np.vstack([sig_left, sig_left]),
        "right_rhythm": np.vstack([sig_right, sig_right]),
    }


def pick_best_tone_window(
    audio_lr: np.ndarray,
    full_ref_lr: np.ndarray,
    sr: int = af.SR,
    win_sec: float = af.ACT_SEC,
    stride_sec: float = 0.5,
) -> Dict[str, Any]:
    """Find the cleanest active 3.0s window (+ 0.84s natural continuation/pad) for tone matching."""
    lr = af.ensure_stereo_2xN(audio_lr, target_len=None)
    ref = af.ensure_stereo_2xN(full_ref_lr, target_len=lr.shape[1])
    n = lr.shape[1]
    win_n = int(round(win_sec * sr))
    tot_n = af.TOT_SAMPLES
    stride_n = max(1, int(round(stride_sec * sr)))

    if n <= win_n:
        clip = af.ensure_stereo_2xN(lr, target_len=tot_n)
        rms = float(np.sqrt(np.mean(clip[:, :win_n] ** 2)) + 1e-12)
        ref_rms = float(np.sqrt(np.mean(ref[:, :min(n, win_n)] ** 2)) + 1e-12)
        return {
            "start_s": 0.0,
            "rms_db": round(20.0 * math.log10(rms), 2),
            "energy_share": round(float((rms ** 2) / (ref_rms ** 2 + 1e-12)), 3),
            "clip": clip,
        }

    best = None
    for s in range(0, n - win_n + 1, stride_n):
        seg = lr[:, s : s + win_n]
        ref_seg = ref[:, s : s + win_n]
        mono = 0.5 * (seg[0] + seg[1])
        rms = float(np.sqrt(np.mean(mono ** 2)) + 1e-12)
        ref_rms = float(np.sqrt(np.mean((0.5 * (ref_seg[0] + ref_seg[1])) ** 2)) + 1e-12)
        share = float((rms ** 2) / (ref_rms ** 2 + 1e-12))

        # Active frame ratio inside window
        fw = int(0.05 * sr)
        frms = [math.sqrt(float(np.mean(mono[i : i + fw] ** 2)) + 1e-12) for i in range(0, win_n - fw, fw)]
        pk = max(frms) if frms else 1e-6
        density = sum(1 for v in frms if v > pk * 0.2) / max(len(frms), 1)

        # Favor windows with high energy share, strong RMS, and steady active playing
        score = (rms ** 0.7) * (share ** 0.8) * (0.3 + 0.7 * density)
        if best is None or score > best["score"]:
            clip_raw = lr[:, s : min(n, s + tot_n)]
            clip = af.ensure_stereo_2xN(clip_raw, target_len=tot_n)
            best = {
                "score": float(score),
                "start_s": round(s / sr, 2),
                "rms_db": round(20.0 * math.log10(rms), 2),
                "energy_share": round(share, 3),
                "density": round(density, 3),
                "clip": clip,
            }
    assert best is not None
    return best


def extract_multi_guitar_tracks(
    mix_or_stem_wav: Path,
    out_dir: Path,
    already_separated: bool = False,
) -> Dict[str, Any]:
    """Full front-end: BS-RoFormer-SW -> Spatial Panning Decomposition -> Best Tone Windows."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if already_separated:
        guitar_wav = mix_or_stem_wav
    else:
        guitar_wav = run_bs_roformer_guitar(mix_or_stem_wav, out_dir / "bs_roformer")

    x, sr = sf.read(str(guitar_wav), always_2d=True, dtype="float32")
    if sr != af.SR:
        x = np.stack([librosa.resample(x[:, c], orig_sr=sr, target_sr=af.SR) for c in range(x.shape[1])], axis=1)
    lr = af.ensure_stereo_2xN(x, target_len=None)

    # Global stereo stats to detect multi-guitar panning vs single mono/stereo guitar
    decomposed = decompose_stereo_guitar_panning(lr, sr=af.SR)
    full_energy = float(np.mean(lr ** 2) + 1e-12)

    tracks: Dict[str, Any] = {}
    active_spatial_tracks: List[str] = []
    for name, sig in decomposed.items():
        e_share_global = float(np.mean(sig ** 2) / full_energy)
        win_info = pick_best_tone_window(sig, lr, sr=af.SR)
        wav_path = out_dir / f"track_{name}_bestwin.wav"
        clip_norm = af.loudness_norm_body_stereo(win_info["clip"], sr=af.SR)
        sf.write(str(wav_path), clip_norm.T, af.SR, subtype="FLOAT")

        is_active = (name == "full_stereo") or (e_share_global >= 0.08 and win_info["energy_share"] >= 0.15)
        if name != "full_stereo" and is_active:
            active_spatial_tracks.append(name)

        tracks[name] = {
            "active": bool(is_active),
            "global_energy_share": round(e_share_global, 3),
            "best_window_start_s": win_info["start_s"],
            "best_window_energy_share": win_info["energy_share"],
            "best_window_rms_db": win_info["rms_db"],
            "wav_path": str(wav_path),
            "profile": af.extract_acoustic_profile(clip_norm, sr=af.SR),
        }

    # Detect multi-guitar probability: >= 2 active spatial tracks with distinct acoustic profiles
    multi_detected = len(active_spatial_tracks) >= 2
    report = {
        "input_wav": str(mix_or_stem_wav),
        "guitar_stem_wav": str(guitar_wav),
        "multi_guitar_detected": multi_detected,
        "active_spatial_tracks": active_spatial_tracks,
        "tracks": tracks,
    }
    (out_dir / "multi_guitar_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input_wav")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--already-separated", action="store_true")
    args = ap.parse_args()
    rep = extract_multi_guitar_tracks(Path(args.input_wav), Path(args.out_dir), already_separated=args.already_separated)
    print(json.dumps({k: v for k, v in rep.items() if k != "tracks"}, indent=2))
    for tn, tv in rep["tracks"].items():
        print(f"  {tn:14s}: active={tv['active']} global_share={tv['global_energy_share']:.3f} win@{tv['best_window_start_s']}s share={tv['best_window_energy_share']:.3f} crest={tv['profile']['crest_db']}dB cent={tv['profile']['centroid_hz']}Hz")


if __name__ == "__main__":
    main()
