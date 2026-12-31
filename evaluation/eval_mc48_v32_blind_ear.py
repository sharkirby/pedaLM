#!/usr/bin/env python3
"""Bidirectional Debiased Blind-Ear Audio Judge (gpt-6.3-astra) on MC48 (exact 24 odd IDs MC_01..MC_47).

Reuses the exact loudness-matched (-18.0 dBFS Active-Body RMS) 3-segment MP3 strip + LR/RL order swap
protocol from `eval_ndsp113_blind_ear_judge.py` and `mc48_blind_ear_uncal_24.json`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import soundfile as sf

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_astra_mt20_fair_and_judge import CONN_PATH  # type: ignore
from eval_ndsp113_blind_ear_judge import (  # type: ignore
    _load_lr,
    call_astra_blind_judge_proxy,
    make_blind_strip,
)

WAV_DIR = ROOT / "checkpoints/eval_unseen_debiased/mc48_wavs"
DI_DIR = ROOT / "checkpoints/eval_ndsp113/dry_di_wavs"
MC48_PATH = ROOT / "dataset/unseen_benchmarks/musiccaps_guitar_48_test.json"

DI_MAP = {
    "funk_strat": "funk_strat.wav",
    "single_strat": "single_strat.wav",
    "rock_strat": "rock_strat.wav",
    "gibson_chug": "gibson_chug.wav",
    "gibson_solo": "gibson_solo.wav",
    "gibson_jazz": "gibson_jazz.wav",
}

ODD_24_IDS = [f"MC_{i:02d}" for i in range(1, 48, 2)]


def _find_wav(wav_dirs: List[Path], fname: str) -> Path:
    for wd in wav_dirs:
        p = wd / fname
        if p.exists():
            return p
    return wav_dirs[0] / fname


def run_matchup(
    conn: Dict[str, str],
    name: str,
    prefix_a: str,
    prefix_b: str,
    mc_by_id: Dict[str, Dict[str, Any]],
    strip_dir: Path,
    wav_dirs: List[Path] | None = None,
    workers: int = 8,
) -> Dict[str, Any]:
    t0 = time.time()
    strip_dir.mkdir(parents=True, exist_ok=True)
    search_dirs = wav_dirs if wav_dirs else [WAV_DIR]

    jobs: List[Tuple[str, str, str, Path]] = []
    avail: Dict[str, Tuple[bool, bool]] = {}
    for cid in ODD_24_IDS:
        item = mc_by_id[cid]
        wa = _find_wav(search_dirs, f"{prefix_a}__{cid}.wav")
        wb = _find_wav(search_dirs, f"{prefix_b}__{cid}.wav")
        ha, hb = wa.exists(), wb.exists()
        avail[cid] = (ha, hb)
        if not (ha and hb):
            continue
        di_p = DI_DIR / DI_MAP.get(item["di_style"], "Rock_strat.wav")
        dry_lr, sr = _load_lr(di_p)
        a_lr, _ = _load_lr(wa)
        b_lr, _ = _load_lr(wb)
        mp3_lr = strip_dir / f"{name}__{cid}__LR.mp3"
        mp3_rl = strip_dir / f"{name}__{cid}__RL.mp3"
        if not mp3_lr.exists():
            make_blind_strip(dry_lr, a_lr, b_lr, sr, mp3_lr)
        if not mp3_rl.exists():
            make_blind_strip(dry_lr, b_lr, a_lr, sr, mp3_rl)
        jobs.append((cid, "LR", item["prompt_zh"], mp3_lr))
        jobs.append((cid, "RL", item["prompt_zh"], mp3_rl))

    def _exec(job):
        cid, order, q, mp3p = job
        res = call_astra_blind_judge_proxy(conn, q, mp3p, f"v32_{name}_{cid}_{order}")
        return cid, order, res["parsed"]

    by_id: Dict[str, Dict[str, Dict[str, Any]]] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for cid, order, parsed in ex.map(_exec, jobs):
            by_id.setdefault(cid, {})[order] = parsed

    a_wins = b_wins = ties = exact_same = n_both = 0
    ov_a: List[float] = []
    ov_b: List[float] = []
    pm_a: List[float] = []
    pm_b: List[float] = []
    rows = []

    for cid in ODD_24_IDS:
        ha, hb = avail[cid]
        q = mc_by_id[cid]["prompt_zh"]
        if not (ha and hb):
            if ha and not hb:
                a_wins += 1
                rows.append({"id": cid, "q": q, "final": "A", "note": "B_missing"})
            elif hb and not ha:
                b_wins += 1
                rows.append({"id": cid, "q": q, "final": "B", "note": "A_missing"})
            else:
                ties += 1
                rows.append({"id": cid, "q": q, "final": "tie", "note": "both_missing"})
            continue
        n_both += 1
        p_lr = by_id[cid]["LR"]
        p_rl = by_id[cid]["RL"]
        w_lr = p_lr["winner"]  # "A" -> A, "B" -> B, "tie"
        raw_rl = p_rl["winner"]
        w_rl = "B" if raw_rl == "A" else ("A" if raw_rl == "B" else "tie")
        if w_lr == w_rl:
            exact_same += 1
        if (w_lr == "A" and w_rl in ("A", "tie")) or (w_rl == "A" and w_lr == "tie"):
            fin = "A"
            a_wins += 1
        elif (w_lr == "B" and w_rl in ("B", "tie")) or (w_rl == "B" and w_lr == "tie"):
            fin = "B"
            b_wins += 1
        else:
            fin = "tie"
            ties += 1

        # Map scores back to A and B cleanly
        for ord_tag, p in (("LR", p_lr), ("RL", p_rl)):
            sa, sb = (p["score_A"], p["score_B"]) if ord_tag == "LR" else (p["score_B"], p["score_A"])
            ov_a.append(float(sa["overall_score"]))
            ov_b.append(float(sb["overall_score"]))
            pm_a.append(float(sa["prompt_match"]))
            pm_b.append(float(sb["prompt_match"]))
        rows.append({
            "id": cid, "q": q, "w_lr": w_lr, "w_rl": w_rl, "final": fin,
            "reason_lr": p_lr.get("reason_zh", ""), "reason_rl": p_rl.get("reason_zh", ""),
        })

    n = len(ODD_24_IDS)
    dec = a_wins + b_wins
    out = {
        "n": n,
        "A_wins": a_wins,
        "B_wins": b_wins,
        "ties": ties,
        "A_win_pct_all": round(100.0 * (a_wins + 0.5 * ties) / max(1, n), 1),
        "A_win_pct_decisive": round(100.0 * a_wins / max(1, dec), 1) if dec else 50.0,
        "consistency_pct": round(100.0 * exact_same / max(1, n_both), 1),
        "mean_overall_A": round(float(np.mean(ov_a)), 2) if ov_a else 0.0,
        "mean_overall_B": round(float(np.mean(ov_b)), 2) if ov_b else 0.0,
        "mean_pm_A": round(float(np.mean(pm_a)), 2) if pm_a else 0.0,
        "mean_pm_B": round(float(np.mean(pm_b)), 2) if pm_b else 0.0,
        "elapsed_s": round(time.time() - t0, 1),
        "rows": rows,
    }
    print(
        f"  [{name:42s}] A={a_wins:2d} B={b_wins:2d} T={ties:2d} | win_all={out['A_win_pct_all']:5.1f}% "
        f"(dec={out['A_win_pct_decisive']:5.1f}%) | cons={out['consistency_pct']:5.1f}% | "
        f"ov={out['mean_overall_A']:.2f} vs {out['mean_overall_B']:.2f} | "
        f"pm={out['mean_pm_A']:.2f} vs {out['mean_pm_B']:.2f} ({out['elapsed_s']}s)",
        flush=True,
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--strip-dir", type=Path, default=ROOT / "checkpoints/eval_unseen_psycho_v3_2/blind_ear_strips")
    ap.add_argument("--wav-dir", type=Path, action="append", default=None, help="Repeatable WAV lookup dirs (default: eval_unseen_debiased/mc48_wavs)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--matchup",
        action="append",
        required=True,
        help="Format: NAME=PREFIX_A::PREFIX_B (e.g. GRPO_v3.2_vs_SFT_v3.2=GRPO_v3_2_cal__MC48_free::SFT_v3_2_cal_1408__MC48_trie)",
    )
    args = ap.parse_args()

    conn = json.loads(CONN_PATH.read_text(encoding="utf-8"))
    mc48 = json.loads(MC48_PATH.read_text(encoding="utf-8"))
    mc_by_id = {x["id"]: x for x in mc48}

    wav_dirs = args.wav_dir if args.wav_dir else [WAV_DIR]
    results = json.loads(args.out.read_text(encoding="utf-8")).get("results", {}) if args.out.exists() else {}
    for m in args.matchup:
        name, pair = m.split("=", 1)
        pa, pb = pair.split("::", 1)
        results[name] = run_matchup(conn, name, pa, pb, mc_by_id, args.strip_dir, wav_dirs=wav_dirs, workers=args.workers)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DONE Blind-Ear Judge -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
