#!/usr/bin/env python3
"""Parallel CPU Audio-to-Rig Dataset Synthesizer for PedaLM-Ear (v1).

Builds in ONE parallel 24-worker LV2+AIDA-X render pass (ZERO GPU usage):
  1. Strictly leakage-free Train / Val / Held-Out Seen-140 Test board splits
     from PedaLM v3.3 (`clean_st_pool_v33_full140` + `clean_mt_pool_v33_full140`,
     deduplicated by exact board signature & strictly disjoint from `test_st_seen140`).
  2. Structured augmentation (legal knob jitter + same-slot swaps across all 140 devices)
     to scale unique train boards up to `--target-train-boards` (default 18,000).
  3. Cross-DI + Hard-Negative triplets (`anc`, `pos` with 40% BS-RoFormer sep-degradation,
     `neg` with same-DI knob/block perturbation) stored as memory-mapped `float16`
     `(N, 2, 128, 360)` 48 kHz Stereo Mid/Side Log-Mels -> feeds BOTH:
       - Stage 1: 48 kHz Stereo `Guitar-FX-Encoder v2`
       - Stage 2: `PedaLM-Ear-0.6B` LALM (36,000 Audio-to-Rig pairs!)
  4. Full WAV + Log-Mel Held-Out Test Benchmark (`seen140_test_v33`, 119 unique boards)
     rendered in 3 conditions: `paired_probe`, `unseen_di_clean`, `unseen_di_sep_deg`.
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
from collections import Counter, defaultdict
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

ST_POOL_PATH = ROOT / "dataset/audit_v33_full140/clean_st_pool_v33_full140.jsonl"
MT_POOL_PATH = ROOT / "dataset/audit_v33_full140/clean_mt_pool_v33_full140.jsonl"
TEST_ST_PATH = ROOT / "dataset/seen140_test_v33/test_st_seen140.jsonl"
PROFILES_PATH = ROOT / "card_pipeline/out/cards_v3_3_140/profiles_psycho.jsonl"
DI_MANIFEST_PATH = ROOT / "dataset/audio_match_v1/di_bank_split/manifest.json"
DEFAULT_OUT = ROOT / "dataset/audio_match_v1/dataset_v1"

HIDDEN_CTRL = {"lv2_enabled", "bypass", "enabled", "enable", "active"}
BASS_PLUGINS = {"GxSVT", "GxVBassPreAmp", "GxCabBass15", "GxAlembic", "AidaBassDarkglass", "AidaBassGK700"}


def _load_jsonl(p: Path) -> List[Dict[str, Any]]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _fmt_num(v: Any) -> str:
    if isinstance(v, (int, float)):
        fv = float(v)
        if abs(fv) < 1e-5:
            return "0"
        s = f"{fv:.3f}".rstrip("0").rstrip(".")
        return "0" if s in ("", "-0") else s
    return str(v)


def board_to_canonical_dsl(board: Dict[str, Any]) -> str:
    """Serialize serial or SP-Tree board cleanly into canonical SP-DSL."""
    if board.get("nodes") and board.get("edges"):
        try:
            return sp_dsl.board_json_to_sp_dsl(board, omit_defaults=False)
        except Exception:
            pass
    lines: List[str] = []
    for blk in board.get("blocks") or []:
        nm = str(blk.get("plugin", "")).strip()
        if not nm:
            continue
        ps = blk.get("params") or {}
        vis = {k: v for k, v in ps.items() if k.lower() not in HIDDEN_CTRL and isinstance(v, (int, float, bool))}
        if vis:
            args = ", ".join(f"{k}={_fmt_num(v)}" for k, v in vis.items())
            lines.append(f"{nm}({args})")
        else:
            lines.append(f"{nm}()")
    return "\n".join(lines)


def board_signature(board: Optional[Dict[str, Any]]) -> str:
    if not isinstance(board, dict):
        return ""
    blks = board.get("blocks") or []
    norm = []
    for b in blks:
        nm = str(b.get("plugin", "")).strip()
        ps = {
            k: round(float(v), 3)
            for k, v in sorted((b.get("params") or {}).items())
            if isinstance(v, (int, float)) and k.lower() not in HIDDEN_CTRL
        }
        norm.append((nm, ps))
    return json.dumps(norm, sort_keys=True)


def infer_instrument(board: Dict[str, Any], raw_inst: str = "") -> str:
    ri = (raw_inst or "").lower()
    if "bass" in ri:
        return "electric bass"
    for b in board.get("blocks") or []:
        if str(b.get("plugin", "")) in BASS_PLUGINS:
            return "electric bass"
    return "electric guitar"


def load_device_catalog() -> Tuple[Dict[str, Dict[str, Any]], Dict[str, List[str]]]:
    profs = _load_jsonl(PROFILES_PATH)
    by_name: Dict[str, Dict[str, Any]] = {}
    by_slot: Dict[str, List[str]] = defaultdict(list)
    for p in profs:
        nm = str(p["name"])
        by_name[nm] = p
        slot = str(p.get("slot") or p.get("group") or "other")
        by_slot[slot].append(nm)
    return by_name, dict(by_slot)


def board_slots(board: Dict[str, Any], cat_by_name: Dict[str, Dict[str, Any]]) -> Tuple[List[str], List[int]]:
    slots: List[str] = []
    vec = [0] * len(af.SLOT_NAMES)
    for b in board.get("blocks") or []:
        nm = str(b.get("plugin", ""))
        p = cat_by_name.get(nm)
        sl = str(p.get("slot", "")) if p else ""
        if sl:
            slots.append(sl)
            if sl in af.SLOT_TO_IDX:
                vec[af.SLOT_TO_IDX[sl]] = 1
    return slots, vec


def perturb_board_structured(
    board: Dict[str, Any],
    cat_by_name: Dict[str, Dict[str, Any]],
    by_slot: Dict[str, List[str]],
    rng: random.Random,
    is_bass: bool,
    strength: str = "medium",
) -> Dict[str, Any]:
    """Create a physically valid perturbed board (knob jitter + optional same-slot swap/add/drop)."""
    nb = copy.deepcopy(board)
    blks = nb.get("blocks") or []
    if not blks:
        return nb

    # 1. Optional same-slot device swap (preserves valid signal flow!)
    swap_prob = 0.45 if strength == "aug" else 0.35
    if rng.random() < swap_prob:
        bi = rng.randrange(len(blks))
        old_nm = blks[bi]["plugin"]
        old_meta = cat_by_name.get(old_nm)
        if old_meta:
            sl = old_meta.get("slot", "")
            cands = [
                c for c in by_slot.get(sl, [])
                if c != old_nm and (is_bass or c not in BASS_PLUGINS)
            ]
            if cands:
                new_nm = rng.choice(cands)
                new_meta = cat_by_name[new_nm]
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
                            # Sample reasonably near musical range (0.15..0.85)
                            rel = rng.uniform(0.15, 0.85)
                            val = round(float(lo) + rel * (float(hi) - float(lo)), 3)
                        new_params[sym] = val
                blks[bi] = {"plugin": new_nm, "params": new_params}

    # 2. For hard-neg: optionally drop a noticeable block (drive/mod/delay/reverb)
    if strength == "hard_neg" and len(blks) >= 2 and rng.random() < 0.30:
        drop_cands = [
            i for i, b in enumerate(blks)
            if (cat_by_name.get(b["plugin"], {}).get("slot") not in ("cab",))
        ]
        if drop_cands:
            blks.pop(rng.choice(drop_cands))
            return nb

    # 3. Perturb 1-3 continuous knobs across blocks
    n_knobs_to_move = rng.choice([1, 2, 3]) if strength == "aug" else rng.choice([1, 2])
    for _ in range(n_knobs_to_move):
        bi = rng.randrange(len(blks))
        nm = blks[bi]["plugin"]
        meta = cat_by_name.get(nm)
        if not meta:
            continue
        knobs = [
            k for k in (meta.get("knobs") or [])
            if k.get("symbol") and k["symbol"].lower() not in HIDDEN_CTRL
            and k.get("min") is not None and k.get("max") is not None and float(k["max"]) > float(k["min"])
            and not k.get("is_toggled")
        ]
        if not knobs:
            continue
        k = rng.choice(knobs)
        sym = k["symbol"]
        lo, hi = float(k["min"]), float(k["max"])
        df = float(k.get("default", 0.5 * (lo + hi)))
        cur = float((blks[bi].get("params") or {}).get(sym, df))
        span = hi - lo
        rel = (cur - lo) / max(span, 1e-6)
        if strength == "hard_neg":
            # Push strongly toward opposite half
            new_rel = rng.uniform(0.72, 0.95) if rel < 0.5 else rng.uniform(0.05, 0.28)
        else:
            delta = rng.uniform(-0.35, 0.35)
            new_rel = max(0.02, min(0.98, rel + delta))
        new_val = lo + new_rel * span
        if k.get("is_integer"):
            new_val = float(round(new_val))
        else:
            new_val = round(new_val, 3)
        blks[bi].setdefault("params", {})[sym] = new_val
    return nb


# =============================================================================
# Parallel Worker State & Rendering
# =============================================================================
_W_ENGINE: Optional[eng.LV2LinuxEngine] = None
_W_DIS: Dict[str, List[Tuple[str, np.ndarray]]] = {}
_W_CAT: Dict[str, Dict[str, Any]] = {}
_W_BY_SLOT: Dict[str, List[str]] = {}


def _init_worker(di_manifest_path: str) -> None:
    global _W_ENGINE, _W_DIS, _W_CAT, _W_BY_SLOT
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    _W_ENGINE = eng.LV2LinuxEngine(sample_rate=af.SR, force_rebuild=False)
    _W_CAT, _W_BY_SLOT = load_device_catalog()
    man = json.loads(Path(di_manifest_path).read_text(encoding="utf-8"))
    for sp, items in man["splits"].items():
        loaded = []
        for it in items:
            x, sr = sf.read(it["abs_path"], always_2d=True, dtype="float32")
            lr = af.ensure_stereo_2xN(x, target_len=af.TOT_SAMPLES)
            loaded.append((it["tag"], lr))
        _W_DIS[sp] = loaded


def _run_board(board: Dict[str, Any], di_lr: np.ndarray, gain_db: float = 0.0) -> np.ndarray:
    assert _W_ENGINE is not None
    x = di_lr if abs(gain_db) < 1e-4 else (di_lr * float(10.0 ** (gain_db / 20.0))).astype(np.float32)
    if board.get("nodes") and board.get("edges"):
        return _W_ENGINE.run_dag(board, x)
    return _W_ENGINE.run_serial_chain(board.get("blocks") or [], x)


def _render_triplet_job(job: Tuple[int, str, str, Dict[str, Any], str, float]) -> Optional[Dict[str, Any]]:
    idx, rec_id, inst, board, split_kind, sep_deg_prob = job
    rng = random.Random(idx * 2654435761 + 1337)
    is_bass = "bass" in inst.lower()

    if split_kind == "train":
        pool = _W_DIS["bass_train"] if is_bass else _W_DIS["guitar_train"]
    else:
        pool = (_W_DIS["bass_test_unseen"] + _W_DIS["bass_probe"]) if is_bass else (_W_DIS["guitar_val"] or _W_DIS["guitar_train"])
    if len(pool) < 2:
        pool = _W_DIS["guitar_train"]

    (di1_tag, di1_lr), (di2_tag, di2_lr) = rng.sample(pool, 2)
    g1 = rng.uniform(-4.5, 4.5)
    g2 = rng.uniform(-4.5, 4.5)

    try:
        y_anc = _run_board(board, di1_lr, gain_db=g1)
        p_anc = af.extract_acoustic_profile(y_anc, sr=af.SR, act_sec=af.ACT_SEC)
        if not p_anc["valid"]:
            return None

        y_pos = _run_board(board, di2_lr, gain_db=g2)
        p_pos_clean = af.extract_acoustic_profile(y_pos, sr=af.SR, act_sec=af.ACT_SEC)
        if not p_pos_clean["valid"]:
            return None

        pos_degraded = rng.random() < sep_deg_prob
        y_pos_use = af.apply_sep_degradation(y_pos, rng, sr=af.SR) if pos_degraded else y_pos
        p_pos = af.extract_acoustic_profile(y_pos_use, sr=af.SR, act_sec=af.ACT_SEC) if pos_degraded else p_pos_clean

        neg_board = perturb_board_structured(board, _W_CAT, _W_BY_SLOT, rng, is_bass=is_bass, strength="hard_neg")
        y_neg = _run_board(neg_board, di1_lr, gain_db=g1)

        mel_anc = af.audio_to_stereo_logmel(y_anc, sr=af.SR, as_fp16=True)
        mel_pos = af.audio_to_stereo_logmel(y_pos_use, sr=af.SR, as_fp16=True)
        mel_neg = af.audio_to_stereo_logmel(y_neg, sr=af.SR, as_fp16=True)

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
            "di_anc": di1_tag,
            "di_pos": di2_tag,
            "gain_anc_db": round(g1, 2),
            "gain_pos_db": round(g2, 2),
            "pos_degraded": bool(pos_degraded),
            "profile_anc": p_anc,
            "profile_pos": p_pos,
            "cot_anc": af.format_acoustic_cot(p_anc, slots, inst),
            "cot_pos": af.format_acoustic_cot(p_pos, slots, inst),
            "mel_anc": mel_anc,
            "mel_pos": mel_pos,
            "mel_neg": mel_neg,
        }
    except Exception:
        return None


def _render_test_job(job: Tuple[int, str, str, Dict[str, Any], str, str]) -> Optional[Dict[str, Any]]:
    idx, rec_id, inst, board, prompt_txt, wav_out_dir = job
    rng = random.Random(idx * 919393 + 77)
    is_bass = "bass" in inst.lower()

    # Probe DI (paired evaluation)
    if is_bass:
        probe_tag, probe_lr = _W_DIS["bass_probe"][0]
        unseen_pool = _W_DIS["bass_test_unseen"]
    else:
        # Use gibson probe for high-gain/metal/aida metal, strat probe otherwise
        dsl_lo = board_to_canonical_dsl(board).lower()
        use_gib = any(k in dsl_lo for k in ("metal", "5150", "jcm", "rect", "dual", "bogner", "engl", "rat", "fuzz", "muff"))
        probe_idx = 1 if (use_gib and len(_W_DIS["guitar_probe"]) > 1) else 0
        probe_tag, probe_lr = _W_DIS["guitar_probe"][probe_idx]
        unseen_pool = _W_DIS["guitar_test_unseen"]

    unseen_tag, unseen_lr = unseen_pool[idx % len(unseen_pool)]

    try:
        y_probe = _run_board(board, probe_lr, gain_db=0.0)
        y_unseen = _run_board(board, unseen_lr, gain_db=0.0)
        y_unseen_deg = af.apply_sep_degradation(y_unseen, rng, sr=af.SR)

        p_probe = af.extract_acoustic_profile(y_probe, sr=af.SR)
        p_unseen = af.extract_acoustic_profile(y_unseen, sr=af.SR)
        if not p_probe["valid"]:
            return None

        # Save real 48kHz stereo WAVs (loudness-normalized to -18 dBFS) for exact auraloss / CLAP / opt eval
        wdir = Path(wav_out_dir) / rec_id
        wdir.mkdir(parents=True, exist_ok=True)
        y_probe_n = af.loudness_norm_body_stereo(y_probe, sr=af.SR)
        y_unseen_n = af.loudness_norm_body_stereo(y_unseen, sr=af.SR)
        y_deg_n = af.loudness_norm_body_stereo(y_unseen_deg, sr=af.SR)

        sf.write(str(wdir / "probe_di.wav"), probe_lr.T, af.SR, subtype="FLOAT")
        sf.write(str(wdir / "unseen_di.wav"), unseen_lr.T, af.SR, subtype="FLOAT")
        sf.write(str(wdir / "target_paired_probe.wav"), y_probe_n.T, af.SR, subtype="FLOAT")
        sf.write(str(wdir / "target_unseen_clean.wav"), y_unseen_n.T, af.SR, subtype="FLOAT")
        sf.write(str(wdir / "target_unseen_sepdeg.wav"), y_deg_n.T, af.SR, subtype="FLOAT")

        slots, slot_vec = board_slots(board, _W_CAT)
        dsl = board_to_canonical_dsl(board)

        return {
            "id": rec_id,
            "instrument": inst,
            "prompt": prompt_txt,
            "dsl": dsl,
            "board": board,
            "slots": slots,
            "slot_vec": slot_vec,
            "probe_di_tag": probe_tag,
            "unseen_di_tag": unseen_tag,
            "wav_dir": str(wdir),
            "profile_probe": p_probe,
            "profile_unseen": p_unseen,
            "mel_probe": af.audio_to_stereo_logmel(y_probe_n, sr=af.SR, as_fp16=True),
            "mel_unseen": af.audio_to_stereo_logmel(y_unseen_n, sr=af.SR, as_fp16=True),
            "mel_sepdeg": af.audio_to_stereo_logmel(y_deg_n, sr=af.SR, as_fp16=True),
        }
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--di-manifest", default=str(DI_MANIFEST_PATH))
    ap.add_argument("--target-train-boards", type=int, default=18000)
    ap.add_argument("--val-boards", type=int, default=600)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    test_wav_dir = out_dir / "test_seen140_wavs"
    test_wav_dir.mkdir(parents=True, exist_ok=True)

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

    # 1. Load held-out Test boards (seen140_test_v33)
    test_rows_raw = _load_jsonl(TEST_ST_PATH)
    test_boards: List[Tuple[str, str, Dict[str, Any], str]] = []
    test_sigs: Set[str] = set()
    for i, r in enumerate(test_rows_raw):
        b = r.get("board")
        if not board_valid_in_140(b):
            continue
        sig = board_signature(b)
        if sig in test_sigs:
            continue
        test_sigs.add(sig)
        rec_id = str(r.get("id") or f"test_{i:03d}")
        inst = infer_instrument(b, str(r.get("instrument") or ""))
        test_boards.append((rec_id, inst, b, str(r.get("prompt") or "")))

    # 2. Collect ALL unique clean boards from ST + MT pools, strictly excluding test_sigs!
    pool_by_sig: Dict[str, Tuple[str, str, Dict[str, Any]]] = {}
    for r in _load_jsonl(ST_POOL_PATH):
        b = r.get("board")
        if not board_valid_in_140(b):
            continue
        sig = board_signature(b)
        if sig in test_sigs or sig in pool_by_sig:
            continue
        inst = infer_instrument(b, str(r.get("instrument") or ""))
        pool_by_sig[sig] = (str(r.get("id") or f"st_{len(pool_by_sig)}"), inst, b)

    for r in _load_jsonl(MT_POOL_PATH):
        inst_raw = str(r.get("instrument_family") or r.get("instrument") or "")
        for k in ("prev_pedalboard_json", "updated_pedalboard_json"):
            b = r.get(k)
            if not board_valid_in_140(b):
                continue
            sig = board_signature(b)
            if sig in test_sigs or sig in pool_by_sig:
                continue
            inst = infer_instrument(b, inst_raw)
            pool_by_sig[sig] = (f"mt_{len(pool_by_sig):05d}", inst, b)

    all_clean = list(pool_by_sig.values())
    rng.shuffle(all_clean)
    val_boards = all_clean[: args.val_boards]
    train_base = all_clean[args.val_boards :]
    val_sigs = {board_signature(b) for _, _, b in val_boards}

    print(
        f"[Pools] test_unique={len(test_boards)}, val_unique={len(val_boards)}, "
        f"train_clean_unique={len(train_base)} (ZERO overlap with test!)",
        flush=True,
    )

    # 3. Expand train boards with structured perturbations up to target_train_boards
    train_all = list(train_base)
    seen_train_sigs = {board_signature(b) for _, _, b in train_all} | val_sigs | test_sigs
    aug_idx = 0
    while len(train_all) < args.target_train_boards:
        _, inst, base_b = rng.choice(train_base)
        cand = perturb_board_structured(base_b, cat_by_name, by_slot, rng, is_bass=("bass" in inst), strength="aug")
        sig = board_signature(cand)
        if sig in seen_train_sigs:
            continue
        seen_train_sigs.add(sig)
        train_all.append((f"aug_{aug_idx:05d}", inst, cand))
        aug_idx += 1

    print(
        f"[Plan] Rendering train={len(train_all)} boards (x3 -> {len(train_all)*3} LV2 renders), "
        f"val={len(val_boards)} boards, test={len(test_boards)} boards on {args.workers} CPU workers...",
        flush=True,
    )

    def run_split_render(name: str, items: List[Tuple[str, str, Dict[str, Any]]], sep_deg_prob: float) -> int:
        t0 = time.time()
        jobs = [(i, rid, inst, b, name, sep_deg_prob) for i, (rid, inst, b) in enumerate(items)]
        anc_list, pos_list, neg_list, metas = [], [], [], []
        done = 0
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(args.di_manifest,)) as pool:
            for res in pool.map(_render_triplet_job, jobs, chunksize=16):
                done += 1
                if res is not None:
                    anc_list.append(res.pop("mel_anc"))
                    pos_list.append(res.pop("mel_pos"))
                    neg_list.append(res.pop("mel_neg"))
                    res["idx"] = len(metas)
                    metas.append(res)
                if done % 2000 == 0 or done == len(jobs):
                    dt = time.time() - t0
                    rate = done / max(dt, 1e-3)
                    print(f"  [{name}] {done}/{len(jobs)} done | valid={len(metas)} | {rate:.1f} boards/s ({dt:.1f}s)", flush=True)

        np.save(str(out_dir / f"{name}_anc.npy"), np.stack(anc_list, axis=0))
        np.save(str(out_dir / f"{name}_pos.npy"), np.stack(pos_list, axis=0))
        np.save(str(out_dir / f"{name}_neg.npy"), np.stack(neg_list, axis=0))
        with (out_dir / f"{name}_meta.jsonl").open("w", encoding="utf-8") as f:
            for m in metas:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
        print(f"  [{name}] SAVED {len(metas)} triplets -> {out_dir}/{name}_{{anc,pos,neg}}.npy in {time.time()-t0:.1f}s", flush=True)
        return len(metas)

    # Render Test FIRST (fast, ~10s, verifies end-to-end immediately!)
    t0 = time.time()
    test_jobs = [(i, rid, inst, b, pr, str(test_wav_dir)) for i, (rid, inst, b, pr) in enumerate(test_boards)]
    t_probe, t_unseen, t_deg, t_metas = [], [], [], []
    with ProcessPoolExecutor(max_workers=min(args.workers, 16), initializer=_init_worker, initargs=(args.di_manifest,)) as pool:
        for res in pool.map(_render_test_job, test_jobs, chunksize=4):
            if res is not None:
                t_probe.append(res.pop("mel_probe"))
                t_unseen.append(res.pop("mel_unseen"))
                t_deg.append(res.pop("mel_sepdeg"))
                res["idx"] = len(t_metas)
                t_metas.append(res)
    np.save(str(out_dir / "test_probe.npy"), np.stack(t_probe, axis=0))
    np.save(str(out_dir / "test_unseen.npy"), np.stack(t_unseen, axis=0))
    np.save(str(out_dir / "test_sepdeg.npy"), np.stack(t_deg, axis=0))
    with (out_dir / "test_meta.jsonl").open("w", encoding="utf-8") as f:
        for m in t_metas:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    print(f"  [test_seen140] SAVED {len(t_metas)}/{len(test_boards)} held-out boards + WAVs in {time.time()-t0:.1f}s", flush=True)

    # Render Val & Train
    n_val = run_split_render("val", val_boards, sep_deg_prob=0.35)
    n_train = run_split_render("train", train_all, sep_deg_prob=0.40)

    summary = {
        "n_train_boards": n_train,
        "n_train_audio_pairs": n_train * 2,
        "n_val_boards": n_val,
        "n_test_boards": len(t_metas),
        "mel_shape": [2, af.N_MELS, af.MAX_FRAMES],
        "sr": af.SR,
        "act_sec": af.ACT_SEC,
        "tail_sec": af.TAIL_SEC,
        "zero_board_overlap_verified": True,
    }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== AUDIO-TO-RIG DATASET V1 COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
