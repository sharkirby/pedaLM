#!/usr/bin/env python3
"""Build Calibrated Multi-DI Bank (48 kHz Stereo, 3.0s Active + 0.84s Tail = 3.84s)
with STRICT source-file-level Train / Unseen-Test Split for PedaLM-Ear Audio-to-Rig.

Sources:
  1. Existing User DIs in `/data/local/guitar_oia_train/di_bank/`
  2. Existing + Expanded CC0 `Julian-br/GuitarJam` clean electric guitar clips via HF
  3. Exact Active-RMS `-26.0 dBFS` calibration (matching `evaluation/audio_level_calib.py`)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import librosa
import numpy as np
import soundfile as sf

ROOT = Path("/data/local/guitar_oia_train")
DI_ROOT = ROOT / "di_bank"
PUB_GJ_DIR = DI_ROOT / "public_guitarjam"
OUT_ROOT = ROOT / "dataset/audio_match_v1/di_bank_split"

SR = 48000
ACT_SEC = 3.00
TAIL_SEC = 0.84
TOT_SEC = ACT_SEC + TAIL_SEC  # 3.84s = 184,320 samples = 360 STFT frames @ hop 512
ACT_SAMPLES = int(round(ACT_SEC * SR))
TAIL_SAMPLES = int(round(TAIL_SEC * SR))
TOT_SAMPLES = ACT_SAMPLES + TAIL_SAMPLES
TARGET_ACTIVE_RMS_DB = -26.0


def active_rms_50ms(mono: np.ndarray, sr: int = SR) -> float:
    x = np.asarray(mono, dtype=np.float64)
    win = max(1, int(0.05 * sr))
    frms = [
        math.sqrt(float(np.mean(x[i : i + win] ** 2)) + 1e-12)
        for i in range(0, max(1, len(x) - win + 1), win)
    ]
    if not frms:
        return math.sqrt(float(np.mean(x ** 2)) + 1e-12)
    pk = max(frms)
    act = [v for v in frms if v > pk * 0.15]
    return float(np.mean(act)) if act else math.sqrt(float(np.mean(x ** 2)) + 1e-12)


def active_fraction(mono: np.ndarray, sr: int = SR, floor_db: float = -42.0) -> float:
    x = np.asarray(mono, dtype=np.float64)
    win = max(1, int(0.05 * sr))
    thr = 10.0 ** (floor_db / 20.0)
    pk = float(np.max(np.abs(x)) + 1e-12)
    if pk < 1e-5:
        return 0.0
    xn = x / pk
    cnt = 0
    tot = 0
    for i in range(0, max(1, len(xn) - win + 1), win):
        tot += 1
        r = math.sqrt(float(np.mean(xn[i : i + win] ** 2)) + 1e-12)
        if r > thr:
            cnt += 1
    return cnt / max(tot, 1)


def calibrate_active_rms_stereo(
    lr: np.ndarray,
    sr: int = SR,
    act_n: int = ACT_SAMPLES,
    target_db: float = TARGET_ACTIVE_RMS_DB,
) -> np.ndarray:
    arr = np.asarray(lr, dtype=np.float32)
    mono = 0.5 * (arr[0, :act_n] + arr[1, :act_n])
    act_rms = active_rms_50ms(mono, sr=sr)
    gain = (10.0 ** (target_db / 20.0)) / (act_rms + 1e-12)
    y = (arr * float(gain)).astype(np.float32)
    pk = float(np.max(np.abs(y)) + 1e-12)
    max_pk = 10.0 ** (-4.0 / 20.0)
    if pk > max_pk:
        y = y * (max_pk / pk)
    return y.astype(np.float32)


def spectral_centroid_hz(mono: np.ndarray, sr: int = SR) -> float:
    S = np.abs(librosa.stft(mono.astype(np.float32), n_fft=2048, hop_length=512)) + 1e-8
    c = librosa.feature.spectral_centroid(S=S, sr=sr)
    return float(np.mean(c))


def load_as_48k_mono(path: Path) -> np.ndarray:
    x, sr = sf.read(str(path), always_2d=True, dtype="float32")
    mono = np.mean(x, axis=1).astype(np.float32)
    if sr != SR:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=SR).astype(np.float32)
    return mono


def make_calibrated_clip(seg_mono: np.ndarray) -> np.ndarray:
    n = len(seg_mono)
    if n < ACT_SAMPLES:
        reps = int(math.ceil(ACT_SAMPLES / max(n, 1)))
        seg = np.tile(seg_mono, reps)[:ACT_SAMPLES].copy()
    else:
        seg = seg_mono[:ACT_SAMPLES].copy()
    # Smooth 15ms fade-in/out to prevent clicks at slice boundaries
    fade = min(int(0.015 * SR), ACT_SAMPLES // 8)
    seg[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
    seg[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    lr = np.vstack([seg, seg]).astype(np.float32)
    lr = calibrate_active_rms_stereo(lr, sr=SR, act_n=ACT_SAMPLES, target_db=TARGET_ACTIVE_RMS_DB)
    tail = np.zeros((2, TAIL_SAMPLES), dtype=np.float32)
    return np.hstack([lr, tail]).astype(np.float32)


def expand_guitarjam(target_total: int = 44) -> List[Path]:
    """Download additional CC0 clean electric guitar tracks from Julian-br/GuitarJam via fast HF REST API."""
    PUB_GJ_DIR.mkdir(parents=True, exist_ok=True)
    existing = sorted(PUB_GJ_DIR.glob("gj_*.wav"))
    if len(existing) >= target_total:
        print(f"[GuitarJam] Already have {len(existing)} clips >= {target_total}, skipping download.", flush=True)
        return existing

    import urllib.request
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY") or "http://127.0.0.1:7890"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    opener.addheaders = [("User-Agent", "Mozilla/5.0")]

    print(f"[GuitarJam] Have {len(existing)} clips; fetching up to {target_total} via HF rows API...", flush=True)
    t0 = time.time()
    have_names = {p.name for p in existing}
    added = 0
    for offset in range(0, 480, 15):
        if len(existing) + added >= target_total or (time.time() - t0) > 60.0:
            break
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=Julian-br%2FGuitarJam&config=default&split=train&offset={offset}&length=10"
        )
        try:
            with opener.open(url, timeout=12) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            print(f"  [GuitarJam] rows offset={offset} skipped ({e})", flush=True)
            continue
        for item in data.get("rows") or []:
            if len(existing) + added >= target_total or (time.time() - t0) > 60.0:
                break
            ridx = int(item.get("row_idx", -1))
            if ridx < 0:
                continue
            fname = f"gj_{ridx:03d}.wav"
            if fname in have_names:
                continue
            row = item.get("row") or {}
            aud = row.get("audio")
            if isinstance(aud, list) and aud:
                aud = aud[0]
            if not isinstance(aud, dict) or not aud.get("src"):
                continue
            try:
                with opener.open(aud["src"], timeout=12) as r2:
                    raw_bytes = r2.read()
                tmp_p = PUB_GJ_DIR / f".tmp_{fname}"
                tmp_p.write_bytes(raw_bytes)
                arr, sr = sf.read(str(tmp_p), always_2d=True, dtype="float32")
                mono = np.mean(arr, axis=1).astype(np.float32)
                dur = len(mono) / max(sr, 1)
                rms = float(np.sqrt(np.mean(mono ** 2)) + 1e-12)
                p995 = float(np.percentile(np.abs(mono), 99.5) + 1e-12)
                crest = 20.0 * math.log10(p995 / rms)
                if dur >= 4.5 and dur <= 45.0 and active_fraction(mono, sr=sr) >= 0.45 and crest >= 9.5:
                    out_p = PUB_GJ_DIR / fname
                    sf.write(str(out_p), mono, sr, subtype="PCM_16")
                    have_names.add(fname)
                    added += 1
                    if added % 8 == 0:
                        print(f"  downloaded +{added} clean DI clips ({time.time()-t0:.1f}s)", flush=True)
                tmp_p.unlink(missing_ok=True)
            except Exception:
                continue
    print(f"[GuitarJam] Finished: +{added} new clips (total={len(existing)+added}) in {time.time()-t0:.1f}s", flush=True)
    return sorted(PUB_GJ_DIR.glob("gj_*.wav"))


def extract_best_slices(mono: np.ndarray, max_slices: int = 3, stride_sec: float = 3.2) -> List[Tuple[float, np.ndarray]]:
    """Extract up to `max_slices` non-overlapping, active 3.0s slices from a long DI clip."""
    n = len(mono)
    if n <= ACT_SAMPLES + int(0.5 * SR):
        return [(0.0, mono)]
    stride = int(stride_sec * SR)
    cands = []
    for s in range(0, max(1, n - ACT_SAMPLES + 1), stride):
        seg = mono[s : s + ACT_SAMPLES]
        af = active_fraction(seg, sr=SR)
        rms = active_rms_50ms(seg, sr=SR)
        if af >= 0.40 and rms > 1e-4:
            cands.append((af * math.log1p(rms * 100.0), s / SR, seg))
    cands.sort(key=lambda x: x[0], reverse=True)
    selected = cands[:max_slices]
    selected.sort(key=lambda x: x[1])
    if not selected:
        return [(0.0, mono[:ACT_SAMPLES])]
    return [(t_s, seg) for _, t_s, seg in selected]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-gj", type=int, default=68)
    ap.add_argument("--out-dir", default=str(OUT_ROOT))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    for sub in ("guitar_train", "guitar_val", "guitar_test_unseen", "guitar_probe", "bass_train", "bass_test_unseen", "bass_probe"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    gj_files = expand_guitarjam(target_total=args.target_gj)

    manifest: Dict[str, Any] = {
        "sr": SR,
        "act_sec": ACT_SEC,
        "tail_sec": TAIL_SEC,
        "tot_samples": TOT_SAMPLES,
        "target_active_rms_db": TARGET_ACTIVE_RMS_DB,
        "splits": {
            "guitar_train": [],
            "guitar_val": [],
            "guitar_test_unseen": [],
            "guitar_probe": [],
            "bass_train": [],
            "bass_test_unseen": [],
            "bass_probe": [],
        },
    }

    def save_entry(split_name: str, tag: str, seg_mono: np.ndarray, source_name: str, offset_s: float) -> None:
        clip = make_calibrated_clip(seg_mono)
        rel = f"{split_name}/{tag}.wav"
        dst = out_dir / rel
        sf.write(str(dst), clip.T, SR, subtype="FLOAT")
        act_mono = 0.5 * (clip[0, :ACT_SAMPLES] + clip[1, :ACT_SAMPLES])
        cent = spectral_centroid_hz(act_mono, sr=SR)
        act_db = 20.0 * math.log10(active_rms_50ms(act_mono, sr=SR) + 1e-12)
        manifest["splits"][split_name].append({
            "tag": tag,
            "file": rel,
            "abs_path": str(dst),
            "source": source_name,
            "offset_s": round(float(offset_s), 2),
            "centroid_hz": round(cent, 1),
            "active_rms_db": round(act_db, 2),
        })

    # 1. Canonical Probe DIs (used for paired-probe evaluation & optimizer)
    for fname, split_name, tag in [
        ("Composite_probe_strat.wav", "guitar_probe", "probe_strat"),
        ("Composite_probe_gibson.wav", "guitar_probe", "probe_gibson"),
        ("Composite_probe_bass.wav", "bass_probe", "probe_bass"),
    ]:
        p = DI_ROOT / fname
        if p.exists():
            save_entry(split_name, tag, load_as_48k_mono(p), fname, 0.0)

    # 2. User Guitar DIs (strict split: Gibson_rock_solo held out for Unseen Test!)
    user_guitar_splits = [
        ("Funk_strat.wav", "guitar_train", 2),
        ("Rock_strat.wav", "guitar_train", 1),
        ("Gibson_chug.wav", "guitar_train", 2),
        ("Gibson_jazz.wav", "guitar_train", 2),
        ("Single_note_strat.wav", "guitar_val", 1),
        ("Gibson_rock_solo.wav", "guitar_test_unseen", 2),
    ]
    for fname, sp, max_sl in user_guitar_splits:
        p = DI_ROOT / fname
        if not p.exists():
            continue
        mono = load_as_48k_mono(p)
        slices = extract_best_slices(mono, max_slices=max_sl, stride_sec=3.1)
        for si, (off_s, seg) in enumerate(slices):
            save_entry(sp, f"usr_{p.stem.lower()}_s{si}", seg, fname, off_s)

    # 3. User Bass DIs
    user_bass_splits = [
        ("fingering_bass.wav", "bass_train", 2),
        ("Funky_slap_bass.wav", "bass_train", 1),
        ("Single_note_bass.wav", "bass_test_unseen", 1),
    ]
    for fname, sp, max_sl in user_bass_splits:
        p = DI_ROOT / fname
        if not p.exists():
            continue
        mono = load_as_48k_mono(p)
        slices = extract_best_slices(mono, max_slices=max_sl, stride_sec=3.1)
        for si, (off_s, seg) in enumerate(slices):
            save_entry(sp, f"usr_{p.stem.lower()}_s{si}", seg, fname, off_s)

    # 4. Public CC0 GuitarJam DIs (strict file-level split: ~75% train, ~10% val, ~15% unseen test)
    n_gj = len(gj_files)
    for i, p in enumerate(gj_files):
        mono = load_as_48k_mono(p)
        # Deterministic stratified file split
        mod = i % 10
        if mod in (8, 9):
            sp = "guitar_test_unseen"
            max_sl = 2
        elif mod == 7:
            sp = "guitar_val"
            max_sl = 2
        else:
            sp = "guitar_train"
            max_sl = 3
        slices = extract_best_slices(mono, max_slices=max_sl, stride_sec=3.2)
        for si, (off_s, seg) in enumerate(slices):
            save_entry(sp, f"pub_{p.stem}_s{si}", seg, f"GuitarJam/{p.name}", off_s)

    man_path = out_dir / "manifest.json"
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== CALIBRATED MULTI-DI BANK SUMMARY ===", flush=True)
    for sp, items in manifest["splits"].items():
        cents = [x["centroid_hz"] for x in items]
        c_str = f"centroid={min(cents):.0f}..{max(cents):.0f}Hz" if cents else "empty"
        print(f"  {sp:20s}: {len(items):3d} clips ({c_str})", flush=True)
    print(f"Saved manifest -> {man_path}", flush=True)


if __name__ == "__main__":
    main()
