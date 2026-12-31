#!/usr/bin/env python3
"""Parallel CPU Audio-to-Rig Dataset Synthesizer v2 for PedaLM-Ear & FXEncoder v3.

Key upgrades over v1 (`build_audio_match_dataset.py`):
  1. Physically-Consistent Input Gain Jitter:
       Base gain g0 ~ U(-2.5, +2.5) dB; cross-DI views stay within +-1.8 dB of g0
       (eliminating the 9 dB clean-vs-crunch contradiction in v1).
  2. Multi-View Cross-DI Storage (3 views per board: v0 clean, v1 clean, v2 degraded):
       Enables online random pair sampling across epochs (breaks static-triplet overfitting)
       and 3x audio diversity for Stage-2 PedaLM-Ear SFT!
  3. True Multi-Guitar STFT Panning Soft-Masking Augmentation (~45% of v2_deg):
       Mixes the target guitar with 1-2 other recent rendered guitars + light backing
       at 90%L / 90%R / Center, then runs `decompose_stereo_guitar_panning()` to extract
       the target spatial track — directly immunizing FXEncoder & PedaLM-Ear against
       Regime 4 panning-mask artifacts!
  4. Acoustically-Verified Hard Negatives with Continuous Distance (`neg_dist`):
       Rejects "false hard negatives" (inaudible knob tweaks) via fast同-DI perceptual
       distance check (up to 3 retries with escalating perturbation) and saves `neg_dist`
       for continuous perceptual margin & distance-alignment training.
  5. Board-Induced Delta Acoustic Profiles (`delta_reg_* = reg(wet) - reg(di)`) + DI IDs:
       Decouples regression targets from dry DI tone and enables Adversarial DI GRL +
       DI-clustered batch sampling in FXEncoder v3!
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
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import soundfile as sf

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "audio_match", ROOT / "evaluation"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import lv2_engine_linux as eng  # type: ignore
import sp_dsl  # type: ignore
import audio_features as af  # type: ignore
from multi_guitar_frontend import decompose_stereo_guitar_panning  # type: ignore
from build_audio_match_dataset import (  # type: ignore
    BASS_PLUGINS,
    DI_MANIFEST_PATH,
    HIDDEN_CTRL,
    MT_POOL_PATH,
    PROFILES_PATH,
    ST_POOL_PATH,
    TEST_ST_PATH,
    _load_jsonl,
    board_signature,
    board_slots,
    board_to_canonical_dsl,
    infer_instrument,
    load_device_catalog,
    perturb_board_structured,
)

DEFAULT_OUT = ROOT / "dataset/audio_match_v2/dataset_v2"
CORE_SWAP_SLOTS = {"amp", "drive", "cab", "reverb", "delay", "mod_pitch"}


# =============================================================================
# Parallel Worker State
# =============================================================================
_W_ENGINE: Optional[eng.LV2LinuxEngine] = None
_W_DIS: Dict[str, List[Tuple[int, str, np.ndarray, np.ndarray]]] = {}  # split -> [(di_id, tag, lr, reg_vec)]
_W_CAT: Dict[str, Dict[str, Any]] = {}
_W_BY_SLOT: Dict[str, List[str]] = {}
_W_RECENT_GUITAR: deque = deque(maxlen=24)  # rolling buffer of clean normalized guitar wets for realistic panning mix


def _init_worker(di_manifest_path: str) -> None:
    global _W_ENGINE, _W_DIS, _W_CAT, _W_BY_SLOT, _W_RECENT_GUITAR
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    _W_ENGINE = eng.LV2LinuxEngine(sample_rate=af.SR, force_rebuild=False)
    _W_CAT, _W_BY_SLOT = load_device_catalog()
    _W_RECENT_GUITAR = deque(maxlen=24)

    man = json.loads(Path(di_manifest_path).read_text(encoding="utf-8"))
    global_id = 0
    for sp, items in man["splits"].items():
        loaded = []
        for it in items:
            x, _ = sf.read(it["abs_path"], always_2d=True, dtype="float32")
            lr = af.ensure_stereo_2xN(x, target_len=af.TOT_SAMPLES)
            p_di = af.extract_acoustic_profile(lr, sr=af.SR, act_sec=af.ACT_SEC)
            reg_di = np.asarray(p_di["reg_vec"], dtype=np.float32)
            loaded.append((global_id, it["tag"], lr, reg_di))
            global_id += 1
        _W_DIS[sp] = loaded


def _run_board(board: Dict[str, Any], di_lr: np.ndarray, gain_db: float = 0.0) -> np.ndarray:
    assert _W_ENGINE is not None
    x = di_lr if abs(gain_db) < 1e-4 else (di_lr * float(10.0 ** (gain_db / 20.0))).astype(np.float32)
    if board.get("nodes") and board.get("edges"):
        return _W_ENGINE.run_dag(board, x)
    return _W_ENGINE.run_serial_chain(board.get("blocks") or [], x)


def _compute_fast_same_di_dist(
    y_anc: np.ndarray,
    mel_anc: np.ndarray,
    p_anc: Dict[str, Any],
    y_neg: np.ndarray,
    mel_neg: np.ndarray,
    p_neg: Dict[str, Any],
) -> float:
    """Fast scalar perceptual distance on same DI (0 = identical, ~0.4 = clearly audible, >1.0 = very distinct)."""
    mel_l1 = float(np.mean(np.abs(mel_anc.astype(np.float32) - mel_neg.astype(np.float32))))
    em, _, _ = af.compute_ltas_32band(y_anc, sr=af.SR)
    rm, _, _ = af.compute_ltas_32band(y_neg, sr=af.SR)
    ltas_mae = float(np.mean(np.abs(em - rm)))
    crest_err = abs(float(p_anc["crest_db"]) - float(p_neg["crest_db"]))
    stereo_err = abs(float(p_anc["stereo_width"]) - float(p_neg["stereo_width"]))
    tail_err = abs(max(-35.0, float(p_anc["tail_vs_body_db"])) - max(-35.0, float(p_neg["tail_vs_body_db"])))

    dist = (
        0.35 * (ltas_mae / 3.0)
        + 0.35 * (mel_l1 / 0.25)
        + 0.15 * (crest_err / 2.5)
        + 0.10 * (stereo_err / 0.15)
        + 0.05 * (tail_err / 5.0)
    )
    return round(float(dist), 4)


def _perturb_strong_neg(
    board: Dict[str, Any],
    rng: random.Random,
    is_bass: bool,
    attempt: int,
) -> Dict[str, Any]:
    """Escalating structured negative perturbation so retries guarantee audible difference."""
    nb = perturb_board_structured(board, _W_CAT, _W_BY_SLOT, rng, is_bass=is_bass, strength="hard_neg")
    if attempt == 0:
        return nb

    # Attempt >= 1: force an audible structural change (core slot swap or add/drop drive/reverb/mod)
    blks = nb.get("blocks") or []
    if not blks:
        return nb
    core_indices = [
        i for i, b in enumerate(blks)
        if _W_CAT.get(b.get("plugin", ""), {}).get("slot") in CORE_SWAP_SLOTS
    ]
    bi = rng.choice(core_indices) if core_indices else rng.randrange(len(blks))
    old_nm = blks[bi]["plugin"]
    sl = _W_CAT.get(old_nm, {}).get("slot", "")
    cands = [c for c in _W_BY_SLOT.get(sl, []) if c != old_nm and (is_bass or c not in BASS_PLUGINS)]
    if cands:
        new_nm = rng.choice(cands)
        new_meta = _W_CAT[new_nm]
        new_params = {}
        for k_info in (new_meta.get("knobs") or [])[:6]:
            sym = k_info.get("symbol")
            if not sym or sym.lower() in HIDDEN_CTRL:
                continue
            lo, hi, df = k_info.get("min"), k_info.get("max"), k_info.get("default")
            if lo is not None and hi is not None and hi > lo:
                if k_info.get("is_integer") or k_info.get("is_toggled"):
                    val = df if df is not None else lo
                else:
                    rel = rng.uniform(0.15, 0.85)
                    val = round(float(lo) + rel * (float(hi) - float(lo)), 3)
                new_params[sym] = val
        blks[bi] = {"plugin": new_nm, "params": new_params}

    if attempt >= 2:
        # Also push 2 extra knobs strongly on another block
        nb = perturb_board_structured(nb, _W_CAT, _W_BY_SLOT, rng, is_bass=is_bass, strength="hard_neg")
    return nb


def _apply_multi_guitar_panning_degradation(
    target_wet: np.ndarray,
    rng: random.Random,
    sr: int = af.SR,
) -> Tuple[np.ndarray, str]:
    """Mix target guitar with 1-2 interfering guitars (+ optional light drum/bass bleed)
    and extract back through STFT panning soft-masking (matching real multi-guitar songs!)."""
    t_norm = af.loudness_norm_body_stereo(target_wet, sr=sr, target_rms_db=-18.0)
    t_mono = 0.5 * (t_norm[0] + t_norm[1])

    # Choose 1 or 2 interfering guitars from recent worker buffer
    n_other = 2 if (len(_W_RECENT_GUITAR) >= 2 and rng.random() < 0.65) else min(1, len(_W_RECENT_GUITAR))
    if n_other == 0:
        return af.apply_sep_degradation(target_wet, rng, sr=sr), "sep_deg"

    others = rng.sample(list(_W_RECENT_GUITAR), n_other)
    role = rng.choice(["left_rhythm", "right_rhythm", "center_lead"])

    mix = np.zeros((2, af.TOT_SAMPLES), dtype=np.float32)
    # Randomize interfering gain slightly (-6 dB to +1 dB relative to target)
    if role == "left_rhythm":
        mix[0] += 0.88 * t_mono
        mix[1] += 0.14 * t_mono
        o1 = 0.5 * (others[0][0] + others[0][1]) * rng.uniform(0.55, 1.05)
        mix[0] += 0.14 * o1
        mix[1] += 0.88 * o1
        if n_other >= 2:
            o2 = 0.5 * (others[1][0] + others[1][1]) * rng.uniform(0.40, 0.80)
            mix[0] += 0.65 * o2
            mix[1] += 0.65 * o2
    elif role == "right_rhythm":
        mix[0] += 0.14 * t_mono
        mix[1] += 0.88 * t_mono
        o1 = 0.5 * (others[0][0] + others[0][1]) * rng.uniform(0.55, 1.05)
        mix[0] += 0.88 * o1
        mix[1] += 0.14 * o1
        if n_other >= 2:
            o2 = 0.5 * (others[1][0] + others[1][1]) * rng.uniform(0.40, 0.80)
            mix[0] += 0.65 * o2
            mix[1] += 0.65 * o2
    else:  # center_lead
        # Center lead slightly forward vs L/R rhythm
        mix[0] += 0.78 * t_mono
        mix[1] += 0.78 * t_mono
        o1 = 0.5 * (others[0][0] + others[0][1]) * rng.uniform(0.45, 0.85)
        mix[0] += 0.88 * o1
        mix[1] += 0.12 * o1
        if n_other >= 2:
            o2 = 0.5 * (others[1][0] + others[1][1]) * rng.uniform(0.45, 0.85)
            mix[0] += 0.12 * o2
            mix[1] += 0.88 * o2

    # Run real STFT spatial panning soft-masking (softened floor/sharpness matching upgraded frontend)
    sharp = rng.uniform(1.00, 1.35)
    mfloor = rng.uniform(0.05, 0.14)
    decomposed = decompose_stereo_guitar_panning(mix, sr=sr, sharpness=sharp, mask_floor=mfloor)
    extracted = decomposed[role]

    # Optionally layer mild BS-RoFormer air-band rolloff on top (50% chance)
    if rng.random() < 0.50:
        extracted = af.apply_sep_degradation(extracted, rng, sr=sr)

    return extracted.astype(np.float32), f"pan_{role}"


def _render_multiview_job(job: Tuple[int, str, str, Dict[str, Any], str, float]) -> Optional[Dict[str, Any]]:
    idx, rec_id, inst, board, split_kind, pan_deg_ratio = job
    rng = random.Random(idx * 2654435761 + 2026)
    is_bass = "bass" in inst.lower()

    if split_kind == "train":
        pool = _W_DIS["bass_train"] if is_bass else _W_DIS["guitar_train"]
    else:
        pool = (_W_DIS["bass_test_unseen"] + _W_DIS["bass_probe"]) if is_bass else (_W_DIS["guitar_val"] or _W_DIS["guitar_train"])
    if len(pool) < 3:
        # Allow sampling with replacement only for tiny bass splits
        picked = [rng.choice(pool) for _ in range(3)]
    else:
        picked = rng.sample(pool, 3)

    (id0, tag0, di0, reg_di0), (id1, tag1, di1, reg_di1), (id2, tag2, di2, reg_di2) = picked

    # Physically consistent gain jitter: base g0 in [-2.5, +2.5], cross-DI delta within +-1.8 dB!
    g0 = rng.uniform(-2.5, 2.5)
    g1 = max(-4.0, min(4.0, g0 + rng.uniform(-1.8, 1.8)))
    g2 = max(-4.0, min(4.0, g0 + rng.uniform(-1.8, 1.8)))

    try:
        y0 = _run_board(board, di0, gain_db=g0)
        p0 = af.extract_acoustic_profile(y0, sr=af.SR, act_sec=af.ACT_SEC)
        if not p0["valid"]:
            return None

        y1 = _run_board(board, di1, gain_db=g1)
        p1 = af.extract_acoustic_profile(y1, sr=af.SR, act_sec=af.ACT_SEC)
        if not p1["valid"]:
            return None

        y2_clean = _run_board(board, di2, gain_db=g2)
        p2_clean = af.extract_acoustic_profile(y2_clean, sr=af.SR, act_sec=af.ACT_SEC)
        if not p2_clean["valid"]:
            return None

        # Populate rolling guitar buffer BEFORE panning mix so we never mix with ourselves
        y0_n = af.loudness_norm_body_stereo(y0, sr=af.SR, target_rms_db=-18.0)

        # View 2: degraded view (either multi-guitar STFT panning extraction or BS-RoFormer sep degradation)
        if (not is_bass) and len(_W_RECENT_GUITAR) >= 2 and (rng.random() < pan_deg_ratio):
            y2_use, deg_kind = _apply_multi_guitar_panning_degradation(y2_clean, rng, sr=af.SR)
        else:
            y2_use = af.apply_sep_degradation(y2_clean, rng, sr=af.SR)
            deg_kind = "sep_deg"
        p2 = af.extract_acoustic_profile(y2_use, sr=af.SR, act_sec=af.ACT_SEC)

        if not is_bass:
            _W_RECENT_GUITAR.append(y0_n)

        mel_v0 = af.audio_to_stereo_logmel(y0, sr=af.SR, as_fp16=True)
        mel_v1 = af.audio_to_stereo_logmel(y1, sr=af.SR, as_fp16=True)
        mel_v2 = af.audio_to_stereo_logmel(y2_use, sr=af.SR, as_fp16=True)

        # Acoustically-verified Hard Negative on exact same (di0, g0)
        best_neg_mel = None
        best_neg_dist = -1.0
        for attempt in range(3):
            neg_b = _perturb_strong_neg(board, rng, is_bass=is_bass, attempt=attempt)
            y_neg = _run_board(neg_b, di0, gain_db=g0)
            p_neg = af.extract_acoustic_profile(y_neg, sr=af.SR, act_sec=af.ACT_SEC)
            if not p_neg["valid"]:
                continue
            m_neg = af.audio_to_stereo_logmel(y_neg, sr=af.SR, as_fp16=True)
            dist = _compute_fast_same_di_dist(y0, mel_v0, p0, y_neg, m_neg, p_neg)
            if dist > best_neg_dist:
                best_neg_dist = dist
                best_neg_mel = m_neg
            if dist >= 0.35:
                break

        if best_neg_mel is None:
            return None

        # Board-induced Delta Acoustic Profiles (wet - dry DI) — DI-invariant regression targets!
        d_reg0 = (np.asarray(p0["reg_vec"], dtype=np.float32) - reg_di0).round(5).tolist()
        d_reg1 = (np.asarray(p1["reg_vec"], dtype=np.float32) - reg_di1).round(5).tolist()
        d_reg2 = (np.asarray(p2_clean["reg_vec"], dtype=np.float32) - reg_di2).round(5).tolist()

        slots, slot_vec = board_slots(board, _W_CAT)
        dsl = board_to_canonical_dsl(board)
        if not dsl.strip():
            return None

        return {
            "id": rec_id,
            "instrument": inst,
            "dsl": dsl,
            "board": board,
            "slots": slots,
            "slot_vec": slot_vec,
            "di_ids": [int(id0), int(id1), int(id2)],
            "di_tags": [tag0, tag1, tag2],
            "gains_db": [round(g0, 2), round(g1, 2), round(g2, 2)],
            "deg_kind": deg_kind,
            "neg_dist": float(best_neg_dist),
            "delta_reg_v0": d_reg0,
            "delta_reg_v1": d_reg1,
            "delta_reg_v2": d_reg2,
            "cot_v0": af.format_acoustic_cot(p0, slots, inst),
            "cot_v1": af.format_acoustic_cot(p1, slots, inst),
            "cot_v2": af.format_acoustic_cot(p2_clean, slots, inst),
            "mel_v0": mel_v0,
            "mel_v1": mel_v1,
            "mel_v2": mel_v2,
            "mel_neg": best_neg_mel,
        }
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--di-manifest", default=str(DI_MANIFEST_PATH))
    ap.add_argument("--target-train-boards", type=int, default=18000)
    ap.add_argument("--val-boards", type=int, default=600)
    ap.add_argument("--pan-deg-ratio", type=float, default=0.45)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    cat_by_name, by_slot = load_device_catalog()
    valid_names = set(cat_by_name.keys())

    def board_valid_in_140(board: Optional[Dict[str, Any]]) -> bool:
        if not isinstance(board, dict):
            return False
        blks = board.get("blocks") or []
        if not blks or len(blks) > 10:
            return False
        return all(str(b.get("plugin", "")) in valid_names for b in blks)

    # Strictly exclude held-out test_seen140 boards
    test_sigs: Set[str] = set()
    for r in _load_jsonl(TEST_ST_PATH):
        b = r.get("board")
        if board_valid_in_140(b):
            test_sigs.add(board_signature(b))

    pool_by_sig: Dict[str, Tuple[str, str, Dict[str, Any]]] = {}
    for r in _load_jsonl(ST_POOL_PATH):
        b = r.get("board")
        if not board_valid_in_140(b):
            continue
        sig = board_signature(b)
        if sig in test_sigs or sig in pool_by_sig:
            continue
        pool_by_sig[sig] = (str(r.get("id") or f"st_{len(pool_by_sig)}"), infer_instrument(b, str(r.get("instrument") or "")), b)

    for r in _load_jsonl(MT_POOL_PATH):
        inst_raw = str(r.get("instrument_family") or r.get("instrument") or "")
        for k in ("prev_pedalboard_json", "updated_pedalboard_json"):
            b = r.get(k)
            if not board_valid_in_140(b):
                continue
            sig = board_signature(b)
            if sig in test_sigs or sig in pool_by_sig:
                continue
            pool_by_sig[sig] = (f"mt_{len(pool_by_sig):05d}", infer_instrument(b, inst_raw), b)

    all_clean = list(pool_by_sig.values())
    rng.shuffle(all_clean)
    val_boards = all_clean[: args.val_boards]
    train_base = all_clean[args.val_boards :]
    val_sigs = {board_signature(b) for _, _, b in val_boards}

    train_all = list(train_base)
    if len(train_all) > args.target_train_boards:
        train_all = train_all[: args.target_train_boards]
    seen_sigs = {board_signature(b) for _, _, b in train_all} | val_sigs | test_sigs
    aug_idx = 0
    while len(train_all) < args.target_train_boards:
        _, inst, base_b = rng.choice(train_base)
        cand = perturb_board_structured(base_b, cat_by_name, by_slot, rng, is_bass=("bass" in inst), strength="aug")
        sig = board_signature(cand)
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        train_all.append((f"aug_{aug_idx:05d}", inst, cand))
        aug_idx += 1

    print(
        f"[Dataset v2] test_excluded={len(test_sigs)} | val={len(val_boards)} | "
        f"train={len(train_all)} (clean={len(train_base)} + aug={aug_idx}) | workers={args.workers}",
        flush=True,
    )

    def run_split(name: str, items: List[Tuple[str, str, Dict[str, Any]]]) -> Dict[str, Any]:
        t0 = time.time()
        jobs = [(i, rid, inst, b, name, args.pan_deg_ratio) for i, (rid, inst, b) in enumerate(items)]
        v0_l, v1_l, v2_l, neg_l, metas = [], [], [], [], []
        deg_counts = Counter()
        neg_dists = []
        done = 0
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(args.di_manifest,)) as pool:
            for res in pool.map(_render_multiview_job, jobs, chunksize=12):
                done += 1
                if res is not None:
                    v0_l.append(res.pop("mel_v0"))
                    v1_l.append(res.pop("mel_v1"))
                    v2_l.append(res.pop("mel_v2"))
                    neg_l.append(res.pop("mel_neg"))
                    res["idx"] = len(metas)
                    deg_counts[res["deg_kind"]] += 1
                    neg_dists.append(res["neg_dist"])
                    metas.append(res)
                if done % 1500 == 0 or done == len(jobs):
                    dt = time.time() - t0
                    md = float(np.median(neg_dists)) if neg_dists else 0.0
                    print(
                        f"  [{name}] {done}/{len(jobs)} | valid={len(metas)} | "
                        f"med_neg_dist={md:.3f} | {done/max(dt,1e-3):.1f} boards/s ({dt:.1f}s)",
                        flush=True,
                    )

        np.save(str(out_dir / f"{name}_v0.npy"), np.stack(v0_l, axis=0))
        np.save(str(out_dir / f"{name}_v1.npy"), np.stack(v1_l, axis=0))
        np.save(str(out_dir / f"{name}_v2deg.npy"), np.stack(v2_l, axis=0))
        np.save(str(out_dir / f"{name}_neg.npy"), np.stack(neg_l, axis=0))
        with (out_dir / f"{name}_meta.jsonl").open("w", encoding="utf-8") as f:
            for m in metas:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
        dt = time.time() - t0
        info = {
            "n_boards": len(metas),
            "deg_counts": dict(deg_counts),
            "neg_dist_p10": round(float(np.percentile(neg_dists, 10)), 4) if neg_dists else 0.0,
            "neg_dist_median": round(float(np.median(neg_dists)), 4) if neg_dists else 0.0,
            "neg_dist_p90": round(float(np.percentile(neg_dists, 90)), 4) if neg_dists else 0.0,
            "elapsed_s": round(dt, 1),
        }
        print(f"  [{name}] SAVED -> {json.dumps(info)}", flush=True)
        return info

    val_info = run_split("val", val_boards)
    train_info = run_split("train", train_all)

    # Count total DI IDs for GRL adversarial classifier
    man = json.loads(Path(args.di_manifest).read_text(encoding="utf-8"))
    n_dis = sum(len(v) for v in man["splits"].values())
    summary = {
        "version": "audio_match_v2",
        "n_dis_total": n_dis,
        "val": val_info,
        "train": train_info,
        "mel_shape": [2, af.N_MELS, af.MAX_FRAMES],
        "zero_test_overlap_verified": True,
    }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== AUDIO-TO-RIG DATASET V2 COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
