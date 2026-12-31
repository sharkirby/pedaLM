#!/usr/bin/env python3
"""CPU Verification of:
  1) Multi-Guitar Full-Mix Frontend (BS-RoFormer-SW + STFT Panning Soft-Masking + Best Window)
     on a realistic 3-guitar rock/metal mix (Hard-L Metal Rhythm + Hard-R Clean Chorus + Center Crunch Lead + Drums + Bass).
  2) Parallel Hierarchical CMA-ES Optimizer (`optimize_chain.py`) in BOTH `paired` (auraloss)
     and `unpaired` (ContentInv) modes on a held-out `seen140` test board!
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import soundfile as sf

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "audio_match", ROOT / "lv2_env", ROOT / "evaluation"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_features as af  # type: ignore
import auraloss_full as al  # type: ignore
import lv2_engine_linux as eng  # type: ignore
from multi_guitar_frontend import extract_multi_guitar_tracks  # type: ignore
from optimize_chain import optimize_board_parallel  # type: ignore
from eval_end_to_end import synth_backing_drums_bass  # type: ignore

DATA_DIR = ROOT / "dataset/audio_match_v1/dataset_v1"
OUT_DIR = ROOT / "dataset/audio_match_v1/frontend_and_opt_selftest"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def si_sdr_db(est_lr: np.ndarray, ref_lr: np.ndarray) -> float:
    e = 0.5 * (est_lr[0] + est_lr[1])
    r = 0.5 * (ref_lr[0] + ref_lr[1])
    n = min(len(e), len(r))
    e = e[:n].astype(np.float64) - np.mean(e[:n])
    r = r[:n].astype(np.float64) - np.mean(r[:n])
    alpha = float(np.dot(e, r) / (np.dot(r, r) + 1e-12))
    proj = alpha * r
    noise = e - proj
    return float(10.0 * math.log10((np.dot(proj, proj) + 1e-12) / (np.dot(noise, noise) + 1e-12)))


def load_loop(p: Path, dur_s: float) -> np.ndarray:
    x, sr = sf.read(str(p), always_2d=True, dtype="float32")
    lr = af.ensure_stereo_2xN(x, target_len=None)
    n = int(round(dur_s * af.SR))
    if lr.shape[1] < n:
        lr = np.tile(lr, (1, int(math.ceil(n / lr.shape[1]))))[:, :n]
    else:
        lr = lr[:, :n]
    mono = 0.5 * (lr[0] + lr[1])
    rms = float(np.sqrt(np.mean(mono ** 2)) + 1e-12)
    return (lr * ((10.0 ** (-26.0 / 20.0)) / rms)).astype(np.float32)


def main() -> None:
    engine = eng.LV2LinuxEngine(sample_rate=af.SR, force_rebuild=False)
    test_metas = [json.loads(l) for l in (DATA_DIR / "test_meta.jsonl").read_text().splitlines() if l.strip()]
    g_items = [m for m in test_metas if "bass" not in m["instrument"].lower()]
    g_sorted = sorted(g_items, key=lambda m: m["profile_probe"]["crest_db"])

    b_left = g_sorted[0]                       # High-gain rhythm
    b_right = g_sorted[-1]                     # Clean / ambient guitar
    b_center = g_sorted[len(g_sorted) // 2]    # Crunch lead

    print("=== TEST 1: Multi-Guitar 3-Track Full-Mix Separation + Panning Frontend ===", flush=True)
    dur_s = 8.0
    n_tot = int(round(dur_s * af.SR))
    di_root = ROOT / "di_bank"
    di_L = load_loop(di_root / "Gibson_chug.wav", dur_s)
    di_R = load_loop(di_root / "Funk_strat.wav", dur_s)
    di_C = load_loop(di_root / "Gibson_rock_solo.wav", dur_s)

    wet_L = af.loudness_norm_body_stereo(engine.run_serial_chain(b_left["board"]["blocks"], di_L), sr=af.SR, target_rms_db=-18.0)
    wet_R = af.loudness_norm_body_stereo(engine.run_serial_chain(b_right["board"]["blocks"], di_R), sr=af.SR, target_rms_db=-18.0)
    wet_C = af.loudness_norm_body_stereo(engine.run_serial_chain(b_center["board"]["blocks"], di_C), sr=af.SR, target_rms_db=-17.0)

    mono_L = 0.5 * (wet_L[0] + wet_L[1])
    mono_R = 0.5 * (wet_R[0] + wet_R[1])
    mono_C = 0.5 * (wet_C[0] + wet_C[1])

    # Lead enters at 3.8s -> 8.0s so 0..3.8s has dual hard-panned L/R guitars, 3.8..8.0s has ALL 3 guitars!
    lead_env = np.zeros(n_tot, dtype=np.float32)
    s_lead = int(3.8 * af.SR)
    lead_env[s_lead:] = 1.0
    lead_env[s_lead : s_lead + 2400] = np.linspace(0.0, 1.0, 2400, dtype=np.float32)

    mix = synth_backing_drums_bass(dur_s, bpm=122.0)
    mix[0] += 0.88 * mono_L + 0.12 * mono_R + 0.78 * mono_C * lead_env
    mix[1] += 0.12 * mono_L + 0.88 * mono_R + 0.78 * mono_C * lead_env
    mix = af.loudness_norm_body_stereo(mix, sr=af.SR, act_sec=dur_s, target_rms_db=-14.0)

    mix_path = OUT_DIR / "mix_3guitars.wav"
    sf.write(str(mix_path), mix.T, af.SR, subtype="FLOAT")

    t0 = time.time()
    rep = extract_multi_guitar_tracks(mix_path, OUT_DIR / "fe", already_separated=False)
    print(f"Frontend finished in {time.time()-t0:.1f}s | multi_guitar_detected={rep['multi_guitar_detected']} | active={rep['active_spatial_tracks']}", flush=True)

    full_stem, _ = sf.read(rep["guitar_stem_wav"], always_2d=True, dtype="float32")
    full_lr = af.ensure_stereo_2xN(full_stem, target_len=n_tot)

    gt_map = {
        "left_rhythm": ("Hard-L HighGain", b_left["id"], wet_L),
        "right_rhythm": ("Hard-R Clean", b_right["id"], wet_R),
        "center_lead": ("Center Lead (t>=3.8s)", b_center["id"], wet_C),
    }
    for sp_name, (label, bid, gt_full) in gt_map.items():
        tr = rep["tracks"][sp_name]
        w_start = int(round(tr["best_window_start_s"] * af.SR))
        gt_win = gt_full[:, w_start : w_start + af.TOT_SAMPLES]
        gt_win = af.ensure_stereo_2xN(gt_win, target_len=af.TOT_SAMPLES)
        naive_win = full_lr[:, w_start : w_start + af.TOT_SAMPLES]
        naive_win = af.ensure_stereo_2xN(naive_win, target_len=af.TOT_SAMPLES)
        ext_x, _ = sf.read(tr["wav_path"], always_2d=True, dtype="float32")
        ext_win = af.ensure_stereo_2xN(ext_x, target_len=af.TOT_SAMPLES)

        sdr_naive = si_sdr_db(naive_win, gt_win)
        sdr_ext = si_sdr_db(ext_win, gt_win)
        _, ac_naive = af.content_invariant_acoustic_loss(naive_win, gt_win)
        _, ac_ext = af.content_invariant_acoustic_loss(ext_win, gt_win)
        print(
            f"  [{sp_name:12s}] {label:22s} (win@{tr['best_window_start_s']:4.1f}s) | "
            f"SI-SDR: naive {sdr_naive:+5.2f} -> pan_ext {sdr_ext:+5.2f} dB | "
            f"LTAS MAE: naive {ac_naive['ltas_mae_db']:.2f} -> pan_ext {ac_ext['ltas_mae_db']:.2f} dB | "
            f"Crest err: naive {ac_naive['crest_err_db']:.2f} -> pan_ext {ac_ext['crest_err_db']:.2f} dB",
            flush=True,
        )

    print("\n=== TEST 2: Parallel Hierarchical Optimizer Smoke Test (Paired Auraloss & Unpaired ContentInv) ===", flush=True)
    m0 = b_center
    wdir = Path(m0["wav_dir"])
    probe_di, _ = sf.read(str(wdir / "probe_di.wav"), always_2d=True, dtype="float32")
    unseen_di, _ = sf.read(str(wdir / "unseen_di.wav"), always_2d=True, dtype="float32")
    gt_probe, _ = sf.read(str(wdir / "target_paired_probe.wav"), always_2d=True, dtype="float32")
    gt_unseen, _ = sf.read(str(wdir / "target_unseen_clean.wav"), always_2d=True, dtype="float32")
    probe_di_lr = af.ensure_stereo_2xN(probe_di)
    unseen_di_lr = af.ensure_stereo_2xN(unseen_di)
    gt_probe_lr = af.ensure_stereo_2xN(gt_probe)
    gt_unseen_lr = af.ensure_stereo_2xN(gt_unseen)

    # Deliberately scramble initial knobs to midpoints (bad init) to test recovery
    import copy
    bad_board = copy.deepcopy(m0["board"])
    for blk in bad_board["blocks"]:
        blk["params"] = {}

    res_p = optimize_board_parallel(bad_board, probe_di_lr, gt_probe_lr, mode="paired", max_evals=48, workers=6)
    print(f"  [Paired Auraloss]   init_loss={res_p['init_loss']:.4f} -> final_loss={res_p['final_loss']:.4f} ({res_p['evals']} evals, {res_p['time_s']}s, {res_p['n_knobs']} knobs)", flush=True)

    res_u = optimize_board_parallel(bad_board, probe_di_lr, gt_unseen_lr, mode="unpaired", fx_encoder=None, max_evals=48, workers=6)
    # Oracle check on unseen_di
    aura = al.AuralossEvaluator(sr=af.SR, device="cpu")
    wet_bad = engine.run_serial_chain(bad_board["blocks"], unseen_di_lr)
    wet_opt = engine.run_serial_chain(res_u["board"]["blocks"], unseen_di_lr)
    a_bad = aura.evaluate(wet_bad, gt_unseen_lr)
    a_opt = aura.evaluate(wet_opt, gt_unseen_lr)
    print(
        f"  [Unpaired ContentInv] init_loss={res_u['init_loss']:.4f} -> final_loss={res_u['final_loss']:.4f} "
        f"({res_u['evals']} evals, {res_u['time_s']}s) | Oracle SD-Mel-AW: {a_bad['sd_mel_aw_mr_stft']:.4f} -> {a_opt['sd_mel_aw_mr_stft']:.4f}",
        flush=True,
    )
    print("SELFTEST_COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
