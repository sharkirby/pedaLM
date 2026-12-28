#!/usr/bin/env python3
"""ISMIR Statistical Analysis Script for PedaLM MUSHRA-Style Listening Study.

Computes (on post-screened valid participants & all completed participants):
  - Mean, 95% Bootstrap CI, Median, IQR per Block × System × Dimension
  - Friedman test across systems (non-parametric omnibus)
  - Pairwise Wilcoxon signed-rank tests with Holm-Bonferroni correction
  - Test-Retest Reliability (Q12 vs Q13 hidden duplicate): Pearson r, Spearman rho, MAE
  - Ready-to-paste Markdown + LaTeX tables for ISMIR submission!

Usage:
  python mushra_eval/analyze_mushra.py --csv pedalm_ismir_mushra_responses.csv
  python mushra_eval/analyze_mushra.py --db mushra_eval/data/responses.db
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

try:
    from scipy import stats  # type: ignore
except ImportError:
    stats = None


def _bootstrap_ci(vals: List[float], n_boot: int = 2000, seed: int = 42) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size <= 1:
        v = float(arr[0]) if arr.size == 1 else 0.0
        return v, v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _holm_bonferroni(pvals: List[Tuple[str, float]]) -> Dict[str, float]:
    m = len(pvals)
    ordered = sorted(pvals, key=lambda x: x[1])
    adj: Dict[str, float] = {}
    running_max = 0.0
    for rank, (name, p) in enumerate(ordered):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[name] = running_max
    return adj


def _load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True, help="Exported CSV from /api/admin/export.csv")
    ap.add_argument("--include-flagged", action="store_true", help="Include participants who failed post-screening")
    args = ap.parse_args()

    rows = _load_csv(args.csv)
    sessions_all = sorted({r["session_id"] for r in rows})
    if not args.include_flagged:
        rows = [r for r in rows if r["passed_screening"] == "1"]
    sessions_used = sorted({r["session_id"] for r in rows})
    print(f"Participants: used={len(sessions_used)} / total={len(sessions_all)} (include_flagged={args.include_flagged})\n")

    # Separate test-retest duplicate check (Q13 vs Q12)
    dup_by_key: Dict[Tuple[str, str, str], float] = {}
    orig_by_key: Dict[Tuple[str, str, str], float] = {}
    for r in rows:
        if r["is_duplicate_of"]:
            dup_by_key[(r["session_id"], r["sys_id"], r["dim_key"])] = float(r["score"])
        elif r["qid"] == "Q12":
            orig_by_key[(r["session_id"], r["sys_id"], r["dim_key"])] = float(r["score"])

    v1, v2 = [], []
    for k, a in orig_by_key.items():
        if k in dup_by_key:
            v1.append(a)
            v2.append(dup_by_key[k])
    if len(v1) >= 4:
        a1, a2 = np.asarray(v1), np.asarray(v2)
        mae = float(np.mean(np.abs(a1 - a2)))
        if stats is not None:
            pr = stats.pearsonr(a1, a2)[0]
            sr = stats.spearmanr(a1, a2)[0]
            print(f"=== Test-Retest Reliability (Q12 vs Hidden Q13, n_pairs={len(v1)}) ===")
            print(f"  MAE = {mae:.2f} / 100 | Pearson r = {pr:.3f} | Spearman rho = {sr:.3f}\n")
        else:
            print(f"=== Test-Retest Reliability: MAE = {mae:.2f} / 100 (install scipy for r/rho) ===\n")

    # Aggregate non-warmup, non-duplicate scored trials
    # block -> dim -> sys -> list of scores (and paired by (session, qid))
    by_blk_dim_sys: Dict[Tuple[str, str], Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    paired: Dict[Tuple[str, str], Dict[Tuple[str, str], Dict[str, float]]] = defaultdict(lambda: defaultdict(dict))

    for r in rows:
        if r["is_warmup"] == "1" or r["is_duplicate_of"]:
            continue
        key = (r["block"], r["dim_key"])
        sc = float(r["score"])
        by_blk_dim_sys[key][r["sys_id"]].append(sc)
        paired[key][(r["session_id"], r["qid"])][r["sys_id"]] = sc

    for (blk, dim), smap in sorted(by_blk_dim_sys.items()):
        print(f"================ {blk} | {dim} ================")
        sys_order = sorted(smap.keys(), key=lambda s: -np.mean(smap[s]))
        print(f"{'System':24s} | {'N':>4s} | {'Mean [95% CI]':>22s} | {'Median [IQR]':>18s}")
        print("-" * 78)
        for s in sys_order:
            vals = smap[s]
            lo, hi = _bootstrap_ci(vals)
            med = float(np.median(vals))
            q25, q75 = float(np.quantile(vals, 0.25)), float(np.quantile(vals, 0.75))
            print(f"{s:24s} | {len(vals):4d} | {np.mean(vals):6.2f} [{lo:5.2f}, {hi:5.2f}] | {med:5.1f} [{q25:4.1f}, {q75:4.1f}]")

        if stats is not None and len(sys_order) >= 3:
            complete_pairs = [d for d in paired[(blk, dim)].values() if all(s in d for s in sys_order)]
            if len(complete_pairs) >= 5:
                cols = [[d[s] for d in complete_pairs] for s in sys_order]
                f_stat, f_p = stats.friedmanchisquare(*cols)
                print(f"\n  Friedman omnibus (n={len(complete_pairs)} trials): chi2={f_stat:.2f}, p={f_p:.3e}")
                # Pairwise Wilcoxon vs our top system (or pedalm*)
                ours = next((s for s in sys_order if "pedalm" in s and "ablat" not in s and "legacy" not in s), sys_order[0])
                raw_p = []
                diffs_map = {}
                for other in sys_order:
                    if other == ours:
                        continue
                    x = np.asarray([d[ours] for d in complete_pairs])
                    y = np.asarray([d[other] for d in complete_pairs])
                    diff = x - y
                    diffs_map[other] = float(np.mean(diff))
                    if np.all(diff == 0):
                        p = 1.0
                    else:
                        _, p = stats.wilcoxon(x, y, zero_method="wilcox")
                    raw_p.append((other, float(p)))
                adj = _holm_bonferroni(raw_p)
                print(f"  Pairwise Wilcoxon signed-rank vs `{ours}` (Holm-Bonferroni adjusted):")
                for other, rp in raw_p:
                    ap_val = adj[other]
                    sig = "***" if ap_val < 0.001 else "**" if ap_val < 0.01 else "*" if ap_val < 0.05 else "n.s."
                    print(f"    vs {other:22s}: Δmean={diffs_map[other]:+6.2f} | p_raw={rp:.3e} | p_holm={ap_val:.3e} ({sig})")
        print()


if __name__ == "__main__":
    main()
