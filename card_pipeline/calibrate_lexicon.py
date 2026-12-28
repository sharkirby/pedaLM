"""Lexicon & Psychoacoustic Axis Calibration (v2.0, Active-RMS -26.0 dBFS).

Validates that Card-Psycho v2's measured psychoacoustic axes (`psycho_vec` from calibrated probes
+ Active-RMS -26.0 dBFS DI) accurately predict listener-style perceptual attributes on real
Clean-121 pedalboards (zero plugin-name leakage!).

Usage:
  python calibrate_lexicon.py --n 600 --workers 16 --out out/cards_v2/lexicon_calibration.json
"""
import argparse
import json
import math
import os
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Optional

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = Path("/data/local/guitar_oia_train")
sys.path.insert(0, str(ROOT / "card_pipeline"))
sys.path.insert(0, str(ROOT / "lv2_env"))
sys.path.insert(0, str(ROOT / "scripts"))

import audio_level_calib as calib
import sp_dsl
from common import DI_DIR, OUT, RAW_V5, SR, eng, engine, load_jsonl
from psycho_card import psycho_vec

# Listener perceptual keyword polarity (clean disambiguated patterns)
WEAK = {
    "brightness": (
        r"(明亮|通透|清脆|高频亮|偏亮|穿透|泛音丰富|亮一些|玻璃感|铃铛|脆亮|高频突出)",
        r"(偏暗|暗暖|柔和|圆润|温暖|闷|高频收|削掉高频|厚暖|爵士暖)",
    ),
    "low_weight": (
        r"(低频厚|厚实|低频饱满|低音重|浑厚|下潜|饱满的低频|低频充足|沉重低频)",
        r"(低频收紧|低频干净|紧致|低频克制|低频收敛|不浑浊|切掉低频|紧薄|干脆利落|单线圈清脆)",
    ),
    "saturation": (
        r"(高增益|重失真|金属|浓烈|重型|法兹|粗粝|凶猛|强失真|失真感强)",
        r"(清音|干净|无失真|几乎没有失真|纯净|透明清音|清澈)",
    ),
    "compression": (
        r"(压缩|压实|动态稳|均匀紧凑|紧实延音|放克切音|颗粒均匀)",
        None,
    ),
    "space_wet": (
        r"(混响|空间感|余韵|回声|延迟|氛围|厅堂|弥散|湿润|尾音长)",
        r"(干声|干爽|贴脸|不加混响|无混响|干净直接|零混响)",
    ),
    "mod_width": (
        r"(合唱|颤音|相位|镶边|波动|摇曳|晃动|宽广立体声|声场宽)",
        r"(干爽|单声道|直给|贴脸|紧凑|干脆)",
    ),
}


class _ChainDevice:
    """Adapter that lets ProbeSet.measure() probe an entire pedalboard chain identically to a single device."""

    def __init__(self, board: Dict[str, Any]):
        self.board = board
        self.e = engine()
        self.has_dag = bool(board.get("nodes") and board.get("edges") and board.get("topology") in ("dag", "sp_tree"))

    def render(self, x_lr: np.ndarray, vparams: Optional[Dict[str, float]] = None) -> np.ndarray:
        if self.has_dag:
            return self.e.run_dag(self.board, x_lr)
        return self.e.run_serial_chain(self.board["blocks"], x_lr)


_PS = {}


def _get_ps(inst: str):
    if inst not in _PS:
        from probes import ProbeSet
        _PS[inst] = ProbeSet(inst)
    return _PS[inst]


def _measure_board(args):
    board, inst = args
    try:
        ps = _get_ps(inst)
        m = ps.measure(_ChainDevice(board), {})
        if not m.get("valid", True) or m["di"]["rms_db"] < -65.0:
            return None
        pv = psycho_vec(m)
        # Also compute clean continuous saturation & compression scores for AUC
        return {
            "brightness": pv["brightness"],
            "low_weight": pv["low_weight"],
            "saturation": pv["saturation"],
            "compression": pv["compression"],
            "space_wet": pv["space_wet"] + 0.5 * pv["tail_length"],
            "mod_width": pv["mod_width"],
            "thd12": m["thd_pct"]["-12"],
            "tail_db": m["tail_db"],
            "centroid_hz": m["di"]["centroid_hz"],
        }
    except Exception:
        return None


def auc(pos, neg):
    pos, neg = np.asarray(pos, dtype=float), np.asarray(neg, dtype=float)
    if len(pos) < 10 or len(neg) < 10:
        return None
    allv = np.concatenate([pos, neg])
    # tie-aware rank (average ranks via scipy)
    from scipy.stats import rankdata
    ranks = rankdata(allv)
    rp = ranks[: len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def _load_boards(max_n: int, seed: int = 42):
    """Prefer Clean-121 canonical single-turn dataset; fallback to raw_v5."""
    cands = [
        ROOT / "dataset" / "v7_full_canonical_sp_dsl" / "train_single_turn.jsonl",
        ROOT / "dataset" / "v8_multiturn_sp_dsl" / "train_single_turn.jsonl",
        RAW_V5 / "train_single_turn.jsonl",
    ]
    src = next((p for p in cands if p.exists()), None)
    if src is None:
        raise FileNotFoundError("No single-turn dataset found for lexicon calibration")

    rows = load_jsonl(src)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(rows))
    items = []
    for i in idx:
        r = rows[int(i)]
        prompt = r.get("user_prompt") or r.get("prompt") or ""
        if not prompt:
            continue
        board = r.get("target_pedalboard_json")
        if board is None and r.get("target_dsl"):
            board, err = sp_dsl.parse_sp_dsl_to_board(r["target_dsl"])
            if board is None:
                continue
        if board is None and r.get("assistant_response"):
            dsl_blk = sp_dsl.extract_dsl_block(r["assistant_response"])
            if dsl_blk:
                board, err = sp_dsl.parse_sp_dsl_to_board(dsl_blk)
        if not board or not board.get("blocks"):
            continue
        inst_raw = str(r.get("instrument_family") or r.get("instrument") or "").lower()
        inst = "bass" if "bass" in inst_raw else "guitar"
        items.append((prompt, board, inst))
        if len(items) >= max_n:
            break
    return str(src), items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default=str(OUT / "cards_v2" / "lexicon_calibration.json"))
    a = ap.parse_args()

    t0 = time.time()
    src_path, items = _load_boards(a.n)
    print(f"[calibrate_lexicon v2] source={src_path} n={len(items)} workers={a.workers}", flush=True)

    import multiprocessing as mp
    with mp.get_context("spawn").Pool(a.workers) as pool:
        feats = pool.map(_measure_board, [(b, inst) for _, b, inst in items])

    n_valid = sum(1 for f in feats if f is not None)
    rep: Dict[str, Any] = {
        "source": src_path,
        "n_sampled": len(items),
        "n_valid": n_valid,
        "di_calib_active_rms_db": -26.0,
        "axes": {},
    }
    for attr, (pp, nn) in WEAK.items():
        pos, neg, other = [], [], []
        for (txt, _, _), f in zip(items, feats):
            if f is None:
                continue
            hp = bool(re.search(pp, txt))
            hn = bool(re.search(nn, txt)) if nn else False
            v = float(f[attr])
            if hp and not hn:
                pos.append(v)
            elif hn and not hp:
                neg.append(v)
            elif not hp and not hn:
                other.append(v)
        if nn is None or (attr == "mod_width" and len(neg) < 20):
            neg = other
        score = auc(pos, neg)
        rep["axes"][attr] = {
            "auc": round(score, 4) if score is not None else None,
            "n_pos": len(pos),
            "n_neg": len(neg),
            "pos_median": round(float(np.median(pos)), 3) if pos else None,
            "neg_median": round(float(np.median(neg)), 3) if neg else None,
        }
    rep["elapsed_s"] = round(time.time() - t0, 1)
    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
