#!/usr/bin/env python3
"""Quantitative Validation: Local Surrogate (LV2 Progressive Deltas + Card-Psycho v2.5 + Qwen3.8-27B)
vs Audio-Listening LALM (Astra 6.3) for Pedal-Isolated CoT & Whole-Board Aesthetic QC.

Evaluates 4 hard quantitative metrics on 20 real chains (~82 isolated blocks: 16 DeepSeek ST-16 + 4 planted inert traps)
plus 32 whole-board chains (16 V12 + 16 DeepSeek with existing Astra blind-ear 1-10 scores):
  1. Per-Block Physical Ground-Truth Accuracy (7 axes: gain, low, mid, high, comp, tail, width):
       - Directional Precision, Hard Sign-Flip Hallucination Rate, 3-way Exact Accuracy vs exact LV2 math.
  2. Inert / Placebo Block Detection Precision, Recall, F1 (planted + incidental inert blocks).
  3. Bidirectional Audio-Grounded Blind CoT Audit (20 x 2 = 40 calls on full progressive audio strip):
       - Factual Audio Alignment, Timbre Texture Richness, Training CoT Clarity, Overall 1-10, Win Rate.
  4. Whole-Board Aesthetic QC Correlation (n=32 chains vs Astra blind-ear 1-10 ground truth):
       - Spearman rho, Pearson r, Pairwise Agreement % (16 V12 vs DS pairs), Bottom-25% Bad-Chain Recall
         for (a) CLAP(text, audio), (b) Local Qwen3.8-27B Card+DSP score, (c) Combined Surrogate QC!
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import torch

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_level_calib as calib  # type: ignore
import auraloss_full as al  # type: ignore
import lv2_engine_linux as eng  # type: ignore
import sp_dsl  # type: ignore
from dense_catalog_v12 import DenseCatalogV12, render_card_v12  # type: ignore
from eval_astra_mt20_fair_and_judge import (  # type: ignore
    ASTRA_MODEL,
    CONN_PATH as ASTRA_CONN_PATH,
    _try_parse_json,
    write_mp3_stereo,
)
from eval_v10_card_suite import CLAP_DIR, V8_DIR, _load_jsonl  # type: ignore

VS_DS_SUMMARY = ROOT / "checkpoints/eval_v12/vs_deepseek/v12_vs_deepseek_summary.json"
CARD_DIR_V25 = ROOT / "card_pipeline/out/cards_v25"
QWEN_URL = "http://127.0.0.1:8008/v1/chat/completions"
QWEN_MODEL = "Qwen3.8-27B-FP8"


def _joint_peak_norm_strip(segs: List[np.ndarray], sr: int, gap_sec: float = 0.45, max_seg_sec: Optional[float] = None) -> np.ndarray:
    """Peak-normalize a list of stereo segments JOINTLY (preserving exact relative gain dB across stages!)."""
    proc_segs = []
    for s in segs:
        a = np.asarray(s, dtype=np.float32)
        if a.ndim == 1:
            a = np.stack([a, a], axis=0)
        if max_seg_sec is not None:
            n_max = int(max_seg_sec * sr)
            if a.shape[1] > n_max:
                a = a[:, :n_max]
        proc_segs.append(a)
    max_pk = max(float(np.max(np.abs(a))) for a in proc_segs) + 1e-9
    target_pk = float(10.0 ** (-1.0 / 20.0))  # -1.0 dBFS ceiling
    scale = target_pk / max_pk
    gap = np.zeros((2, int(gap_sec * sr)), dtype=np.float32)
    out = []
    for idx, a in enumerate(proc_segs):
        if idx > 0:
            out.append(gap)
        out.append(np.clip(a * scale, -0.99, 0.99))
    return np.concatenate(out, axis=1)


def compute_progressive_deltas(board: Dict[str, Any], di_key: str) -> Dict[str, Any]:
    """Render Stage 0 (Dry DI) -> Stage 1..K locally on LV2 and compute exact physical deltas."""
    _, dry_lr, sr, act_sec = calib.get_calibrated_engine_and_di(di_key)
    dry_lr = dry_lr.astype(np.float32)
    m0 = eng.compute_guitar_psychoacoustics(dry_lr, sr=sr, active_sec=act_sec)

    stages_aud = [dry_lr]
    stages_met = [m0]
    blocks = board["blocks"]

    for i in range(1, len(blocks) + 1):
        sub_b = {"blocks": blocks[:i]}
        r = calib.validate_and_render_calibrated(sub_b, di_key=di_key, input_trim_db=0.0)
        if r.get("ok") and r["audio"] is not None:
            aud = r["audio"].astype(np.float32)
            met = r["metrics"]
        else:
            # Fallback raw render if intermediate stage is hot/quiet before amp/cab
            host, di_in, sr2, act2 = calib.get_calibrated_engine_and_di(di_key)
            res_blks, res_dag, _, _ = calib._resolve_board_on_host(host, sub_b)
            aud = (host.run_dag(res_dag, di_in) if res_dag is not None else host.run_serial_chain(res_blks, di_in)).astype(np.float32)
            aud = np.nan_to_num(aud, nan=0.0, posinf=0.0, neginf=0.0)
            met = eng.compute_guitar_psychoacoustics(aud, sr=sr2, active_sec=act2)
        stages_aud.append(aud)
        stages_met.append(met)

    per_block = []
    for i, blk in enumerate(blocks, 1):
        pm, cm = stages_met[i - 1], stages_met[i]
        pa, ca = stages_aud[i - 1], stages_aud[i]
        pb6 = pm["bands_6"]
        cb6 = cm["bands_6"]

        def _band_db(e0: float, e1: float) -> float:
            return round(10.0 * math.log10((float(e1) + 1e-7) / (float(e0) + 1e-7)), 2)

        d_gain = round(float(cm["rms_db"]) - float(pm["rms_db"]), 2)
        d_low = _band_db(pb6[0] + pb6[1], cb6[0] + cb6[1])
        d_mid = _band_db(pb6[2] + pb6[3], cb6[2] + cb6[3])
        d_high = _band_db(pb6[4] + pb6[5], cb6[4] + cb6[5])
        d_crest = round(float(cm["crest_db"]) - float(pm["crest_db"]), 2)
        t0 = max(float(pm["tail_vs_body_db"]), -80.0)
        t1 = max(float(cm["tail_vs_body_db"]), -80.0)
        d_tail = round(t1 - t0, 2)
        d_width = round(float(cm["stereo_width"]) - float(pm["stereo_width"]), 3)
        d_cent_pct = round(100.0 * (float(cm["centroid_hz"]) - float(pm["centroid_hz"])) / max(float(pm["centroid_hz"]), 1.0), 1)
        am = al.evaluate_pair_auraloss(ca, pa, sr=sr, align_lufs=True, target_lufs=-18.0, device="cpu")
        mr_step = round(float(am["mr_stft"]), 3)

        gt_inert = (abs(d_gain) < 0.30) and (mr_step < 0.08)
        gt = {
            "is_inert": gt_inert,
            "gain_dir": "flat" if abs(d_gain) < 1.0 else ("up" if d_gain > 0 else "down"),
            "low_dir": "flat" if abs(d_low) < 1.2 else ("up" if d_low > 0 else "down"),
            "mid_dir": "flat" if abs(d_mid) < 1.2 else ("up" if d_mid > 0 else "down"),
            "high_dir": "flat" if abs(d_high) < 1.2 else ("up" if d_high > 0 else "down"),
            "comp_dir": "flat" if abs(d_crest) < 0.8 else ("more" if d_crest < 0 else "less"),
            "tail_dir": "more" if (d_tail >= 3.0 and t1 > -55.0) else ("less" if d_tail <= -3.0 else "flat"),
            "width_dir": "more" if d_width >= 0.04 else "flat",
        }
        per_block.append({
            "block_idx": i,
            "plugin": blk["plugin"],
            "params": blk.get("params") or {},
            "deltas": {
                "d_gain_db": d_gain,
                "d_low_db": d_low,
                "d_mid_db": d_mid,
                "d_high_db": d_high,
                "d_crest_db": d_crest,
                "d_tail_db": d_tail,
                "tail_after_db": round(t1, 1),
                "d_width": d_width,
                "d_centroid_pct": d_cent_pct,
                "mr_stft_step": mr_step,
            },
            "gt": gt,
        })

    return {"sr": sr, "act_sec": act_sec, "stages_aud": stages_aud, "stages_met": stages_met, "per_block": per_block}


def call_qwen27(prompt: str, max_tokens: int = 1600) -> Dict[str, Any]:
    payload = {
        "model": QWEN_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        QWEN_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.loads(r.read().decode("utf-8"))
            txt = (data["choices"][0]["message"].get("content") or "").strip()
            parsed = _try_parse_json(txt)
            if parsed is not None:
                return {"ok": True, "parsed": parsed, "raw": txt, "elapsed_s": round(time.time() - t0, 2)}
        except Exception as e:
            if attempt == 3:
                return {"ok": False, "error": repr(e), "parsed": None, "elapsed_s": round(time.time() - t0, 2)}
            time.sleep(1.0)
    return {"ok": False, "error": "unparseable_qwen_json", "parsed": None, "elapsed_s": round(time.time() - t0, 2)}


def call_astra_audio_json(conn: Dict[str, str], prompt: str, mp3_path: Path, cache_key: str) -> Dict[str, Any]:
    url = conn["url"].rstrip("/") + "/v1/responses"
    key = conn["key"]
    b64 = base64.b64encode(mp3_path.read_bytes()).decode("ascii")
    payload = {
        "model": ASTRA_MODEL,
        "prompt_cache_key": cache_key,
        "input": [{
            "role": "user",
            "content": [
                {"type": "input_text", "text": prompt},
                {"type": "input_audio", "audio_url": f"data:audio/mpeg;base64,{b64}"},
            ],
        }],
        "max_output_tokens": 900,
    }
    t0 = time.time()
    for attempt in range(12):
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "curl/8.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.loads(r.read().decode("utf-8"))
            text = "\n".join(
                c["text"]
                for item in data.get("output", [])
                if item.get("type") == "message"
                for c in item.get("content", [])
                if "text" in c
            ).strip()
            parsed = _try_parse_json(text)
            if parsed is not None:
                return {"ok": True, "parsed": parsed, "elapsed_s": round(time.time() - t0, 2)}
            payload["prompt_cache_key"] = f"{cache_key}_p{attempt}"
            time.sleep(0.8)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:200]
            payload["prompt_cache_key"] = f"{cache_key}_h{attempt}"
            if e.code in (400, 429, 500, 502, 503, 504) and attempt < 11:
                time.sleep(min(18.0, 1.5 * (1.4 ** min(attempt, 5))))
                continue
            return {"ok": False, "error": f"HTTP {e.code}: {body}", "parsed": None}
        except Exception as e:
            payload["prompt_cache_key"] = f"{cache_key}_e{attempt}"
            if attempt < 11:
                time.sleep(min(10.0, 1.2 * (attempt + 1)))
                continue
            return {"ok": False, "error": repr(e), "parsed": None}
    return {"ok": False, "error": "max_retries", "parsed": None}


def _norm_dir3(val: Any, pos_tok: str, neg_tok: str) -> str:
    s = str(val or "").strip().lower()
    if s in (pos_tok, "up", "more", "increase", "higher", "boost"):
        return pos_tok
    if s in (neg_tok, "down", "less", "decrease", "lower", "cut"):
        return neg_tok
    return "flat"


def score_per_block_physics(chains: List[Dict[str, Any]], pred_key: str) -> Dict[str, Any]:
    """Compare structured per-block claims (`pred_key`: 'surr_blocks' or 'astra_blocks') vs exact LV2 ground truth."""
    axes = [
        ("gain_dir", "up", "down"),
        ("low_dir", "up", "down"),
        ("mid_dir", "up", "down"),
        ("high_dir", "up", "down"),
        ("comp_dir", "more", "less"),
        ("tail_dir", "more", "less"),
    ]
    stats: Dict[str, Dict[str, int]] = {
        ax: {"n": 0, "exact": 0, "claimed": 0, "dir_ok": 0, "sign_flip": 0, "gt_active": 0, "active_hit": 0}
        for ax, _, _ in axes
    }
    inert_tp = inert_fp = inert_fn = inert_tn = 0

    for ch in chains:
        gt_blks = ch["lv2"]["per_block"]
        pr_blks = ch[pred_key]
        for gb, pb in zip(gt_blks, pr_blks):
            gt = gb["gt"]
            p_in = bool(pb.get("is_inert", False))
            g_in = bool(gt["is_inert"])
            if g_in and p_in: inert_tp += 1
            elif (not g_in) and p_in: inert_fp += 1
            elif g_in and (not p_in): inert_fn += 1
            else: inert_tn += 1

            for ax, pos_t, neg_t in axes:
                gv = gt[ax]
                pv = _norm_dir3(pb.get(ax), pos_t, neg_t)
                st = stats[ax]
                st["n"] += 1
                if pv == gv:
                    st["exact"] += 1
                if gv != "flat":
                    st["gt_active"] += 1
                    if pv == gv:
                        st["active_hit"] += 1
                if pv != "flat":
                    st["claimed"] += 1
                    if pv == gv:
                        st["dir_ok"] += 1
                    elif gv != "flat" and pv != gv:
                        st["sign_flip"] += 1

    out_axes = {}
    tot_n = tot_ex = tot_cl = tot_ok = tot_fl = tot_ga = tot_ah = 0
    for ax, _, _ in axes:
        st = stats[ax]
        tot_n += st["n"]; tot_ex += st["exact"]; tot_cl += st["claimed"]; tot_ok += st["dir_ok"]
        tot_fl += st["sign_flip"]; tot_ga += st["gt_active"]; tot_ah += st["active_hit"]
        out_axes[ax] = {
            "exact_3way_pct": round(100.0 * st["exact"] / max(st["n"], 1), 1),
            "claimed_dir_prec_pct": round(100.0 * st["dir_ok"] / max(st["claimed"], 1), 1),
            "sign_flip_pct": round(100.0 * st["sign_flip"] / max(st["claimed"], 1), 1),
            "active_recall_pct": round(100.0 * st["active_hit"] / max(st["gt_active"], 1), 1),
            "n_claimed": st["claimed"],
            "n_gt_active": st["gt_active"],
        }

    prec_in = inert_tp / max(inert_tp + inert_fp, 1)
    rec_in = inert_tp / max(inert_tp + inert_fn, 1)
    f1_in = 2 * prec_in * rec_in / max(prec_in + rec_in, 1e-9)
    return {
        "overall": {
            "exact_3way_pct": round(100.0 * tot_ex / max(tot_n, 1), 1),
            "claimed_dir_prec_pct": round(100.0 * tot_ok / max(tot_cl, 1), 1),
            "sign_flip_pct": round(100.0 * tot_fl / max(tot_cl, 1), 1),
            "active_recall_pct": round(100.0 * tot_ah / max(tot_ga, 1), 1),
            "n_blocks": len(chains) and sum(len(c["lv2"]["per_block"]) for c in chains),
            "n_total_claims": tot_cl,
        },
        "inert_detection": {
            "tp": inert_tp, "fp": inert_fp, "fn": inert_fn, "tn": inert_tn,
            "precision_pct": round(100.0 * prec_in, 1),
            "recall_pct": round(100.0 * rec_in, 1),
            "f1_pct": round(100.0 * f1_in, 1),
        },
        "by_axis": out_axes,
    }


def _spearman(x: List[float], y: List[float]) -> float:
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    rx = np.argsort(np.argsort(ax)).astype(np.float64)
    ry = np.argsort(np.argsort(ay)).astype(np.float64)
    # Handle ties with average ranks
    for arr, r in ((ax, rx), (ay, ry)):
        for v in np.unique(arr):
            mask = arr == v
            if mask.sum() > 1:
                r[mask] = r[mask].mean()
    rx -= rx.mean(); ry -= ry.mean()
    denom = float(np.sqrt((rx ** 2).sum() * (ry ** 2).sum()))
    return round(float((rx * ry).sum() / denom), 4) if denom > 1e-12 else 0.0


def _pearson(x: List[float], y: List[float]) -> float:
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    ax -= ax.mean(); ay -= ay.mean()
    denom = float(np.sqrt((ax ** 2).sum() * (ay ** 2).sum()))
    return round(float((ax * ay).sum() / denom), 4) if denom > 1e-12 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--astra-workers", type=int, default=8)
    ap.add_argument("--out-dir", default=str(ROOT / "checkpoints/eval_v12/surrogate_vs_astra"))
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    strips_dir = out_dir / "strips"
    strips_dir.mkdir(parents=True, exist_ok=True)

    astra_conn = json.loads(ASTRA_CONN_PATH.read_text(encoding="utf-8"))
    cat = DenseCatalogV12(CARD_DIR_V25)
    vs_ds = json.loads(VS_DS_SUMMARY.read_text(encoding="utf-8"))
    v8_st = {r["sample_id"]: r for r in _load_jsonl(V8_DIR / "test_single_turn.jsonl")}

    # === 1. Assemble 20 Chains (16 DeepSeek ST-16 + 4 Planted Inert-Block Traps) ===
    chains: List[Dict[str, Any]] = []
    for row in vs_ds["st16_dsls"]:
        sid = row["id"]
        src = v8_st[sid]
        b, _ = sp_dsl.extract_board_from_text("```dsl\n" + row["ds"] + "\n```", allow_json_fallback=False)
        dk = calib.select_di_key(src.get("instrument_family", "electric guitar"), src.get("style_bucket", ""))
        chains.append({
            "id": sid,
            "kind": "deepseek_st16",
            "instrument_family": src.get("instrument_family", "electric guitar"),
            "di_key": dk,
            "prompt": row["prompt"],
            "dsl": row["ds"],
            "board": b,
        })

    traps = [
        ("trap_01_inert_comp", "electric guitar", "strat", "温暖清脆美式布鲁斯清音，适度压缩",
         "InvadaCompMono(threshold=0, ratio=1)\nGxBlueAmp(TONE=0.6, VOLUME=0.4, MASTER=0.55)\nGxCabTwin(CTreble=1.5, CBass=-1.0)"),
        ("trap_02_bypass_ojd", "electric guitar", "gibson", "厚实英式摇滚过载",
         "SchrammelOJD(lv2_enabled=0, drive=0.8)\nGxPlexi(VOLUME=0.45, TREBLE=0.6, MID=0.65)\nGxCabMarshall(CBass=1.0)"),
        ("trap_03_dry_reverb", "electric guitar", "strat", "美式清音带一点板式混响",
         "GxSupersonic(GAIN=0.3, TREBLE=0.58, VOLUME=0.35)\nGxUltraCab(TOP=0.55)\nDragonflyPlate(early_level=0, dry_level=100, decay=0.4)"),
        ("trap_04_flat_eq", "electric bass", "bass", "厚实清音电贝斯",
         "GxSVT(BASS=0.6, MIDDLE=0.5, VOLUME=0.35)\nGxCabBass15(CBass=1.5, CLevel=1.0)\nZamEQ2(boostl=0, boost1=0, boost2=0, boosth=0, outputgain=0)"),
    ]
    for tid, inst, dk, prm, dsl in traps:
        b, _ = sp_dsl.extract_board_from_text("```dsl\n" + dsl + "\n```", allow_json_fallback=False)
        chains.append({"id": tid, "kind": "inert_trap", "instrument_family": inst, "di_key": dk, "prompt": prm, "dsl": dsl, "board": b})

    print(f"[1/5] Computing local LV2 progressive per-block ground-truth deltas for {len(chains)} chains ...", flush=True)
    t1 = time.time()
    n_blks_tot = 0
    n_gt_inert = 0
    for ch in chains:
        ch["lv2"] = compute_progressive_deltas(ch["board"], ch["di_key"])
        n_blks_tot += len(ch["lv2"]["per_block"])
        n_gt_inert += sum(1 for x in ch["lv2"]["per_block"] if x["gt"]["is_inert"])
    print(f"  Done in {time.time()-t1:.1f}s: {n_blks_tot} total blocks, {n_gt_inert} LV2 ground-truth inert blocks!", flush=True)

    # === 2. Local Surrogate Annotator (LV2 Deltas + Dense-V12 Cards + Local Qwen3.8-27B, $0!) ===
    print("[2/5] Running Local Surrogate (LV2 Deltas + Cards + Qwen3.8-27B) on 20 chains ...", flush=True)
    t2 = time.time()

    def _run_surr_one(ch: Dict[str, Any]) -> Dict[str, Any]:
        card_lines = []
        delta_lines = []
        for pb in ch["lv2"]["per_block"]:
            nm = pb["plugin"]
            if nm in cat.by_name:
                card_lines.append(render_card_v12(cat.by_name[nm], include_l0=True, max_k=8))
            d = pb["deltas"]
            delta_lines.append(
                f"Block {pb['block_idx']} {nm}({pb['params']}): "
                f"d_gain={d['d_gain_db']:+.2f}dB, d_low={d['d_low_db']:+.2f}dB, d_mid={d['d_mid_db']:+.2f}dB, "
                f"d_high={d['d_high_db']:+.2f}dB, d_crest={d['d_crest_db']:+.2f}dB(负=压实动态), "
                f"d_tail={d['d_tail_db']:+.2f}dB(after={d['tail_after_db']}dB), d_width={d['d_width']:+.3f}, "
                f"d_centroid={d['d_centroid_pct']:+.1f}%, mr_stft_step={d['mr_stft_step']:.3f}"
            )
        prompt = f"""你是严谨的吉他/贝斯音频信号链分析师。请严格依据下面“本地 LV2 逐块实测物理差分表”和“效果器声学卡片”，对这条信号链的每一个单块做精确归因，并写出一段 150–240 字的 Pedal-Isolated 思维链（`cot_zh`）。

## 乐手需求
{ch['prompt']}

## 完整效果器链
```dsl
{ch['dsl']}
```

## 涉及效果器声学卡片
{chr(10).join(card_lines)}

## 本地 LV2 逐块实测物理差分（严格客观真值）
{chr(10).join(delta_lines)}

## 判定规则（严格遵守，绝不臆造）
- `is_inert`: 若 `|d_gain| < 0.30 dB` 且 `mr_stft_step < 0.08`，则必为 `true`（几乎无声学贡献/旁通/无效块），否则 `false`。
- `gain_dir`: `d_gain >= +1.0` -> `"up"`, `d_gain <= -1.0` -> `"down"`, 否则 `"flat"`。
- `low_dir` / `mid_dir` / `high_dir`: 对应 `d_low` / `d_mid` / `d_high` `>= +1.2` -> `"up"`, `<= -1.2` -> `"down"`, 否则 `"flat"`。
- `comp_dir`: `d_crest <= -0.8` -> `"more"`（动态压实）, `>= +0.8` -> `"less"`, 否则 `"flat"`。
- `tail_dir`: `d_tail >= +3.0` 且 `tail_after > -55` -> `"more"`, `d_tail <= -3.0` -> `"less"`, 否则 `"flat"`。
- `cot_zh`: 按信号流顺序逐块说明每块带来的真实增益/动态/频段/质地/空间变化（若某块为无效块须如实指出无明显变化），用真实中文音频制作人语言，不要直接照抄英文指标变量名。

请仅输出合法 JSON：
{{
  "per_block": [
    {{"block_idx": 1, "plugin": "名", "is_inert": false, "gain_dir": "flat", "low_dir": "flat", "mid_dir": "flat", "high_dir": "flat", "comp_dir": "flat", "tail_dir": "flat", "summary_zh": "一句话说明该块实际听感贡献"}}
  ],
  "cot_zh": "150-240字完整逐块中文思维链"
}}"""
        return call_qwen27(prompt, max_tokens=1600)

    with ThreadPoolExecutor(max_workers=8) as pool:
        surr_outs = list(pool.map(_run_surr_one, chains))
    for ch, res in zip(chains, surr_outs):
        p = res.get("parsed") or {}
        ch["surr_blocks"] = p.get("per_block") or [{"is_inert": False} for _ in ch["lv2"]["per_block"]]
        ch["surr_cot"] = str(p.get("cot_zh") or "")
    print(f"  Local Surrogate finished 20 chains in {time.time()-t2:.1f}s ($0 API cost!)", flush=True)

    # === 3. Astra 6.3 Progressive Audio-Only Annotator (~82 audio calls + 20 CoT merges) ===
    print(f"[3/5] Running Astra 6.3 Progressive Audio-Only Annotation ({n_blks_tot} audio calls) ...", flush=True)
    t3 = time.time()
    astra_step_jobs = []
    for ci, ch in enumerate(chains):
        sr = ch["lv2"]["sr"]
        for pb in ch["lv2"]["per_block"]:
            bi = pb["block_idx"]
            mp3_p = strips_dir / f"step_{ch['id']}_b{bi}.mp3"
            strip = _joint_peak_norm_strip([ch["lv2"]["stages_aud"][bi - 1], ch["lv2"]["stages_aud"][bi]], sr=sr, gap_sec=0.45)
            write_mp3_stereo(strip, sr, mp3_p)
            astra_step_jobs.append((ci, bi - 1, ch, pb, mp3_p))

    def _run_astra_step(job):
        ci, b_pos, ch, pb, mp3_p = job
        inst_lbl = "电贝斯" if "bass" in ch["instrument_family"].lower() else "电吉他"
        prompt = f"""你是专业音频母带工程师。请**仅凭耳朵听附带的两段对比音频**（两段使用**完全相同的统一缩放系数**，因此两段之间的相对响度/增益差异被真实保留！中间间隔 0.45 秒静音）：
- Segment 1（0.0s–4.0s）：接入第 {pb['block_idx']} 个单块之前的声音（BEFORE）
- Segment 2（4.45s–8.45s）：接入 `{pb['plugin']}({pb['params']})` 之后的声音（AFTER）

乐器：{inst_lbl}。请判断接入该单块后，AFTER 相比 BEFORE 的真实可听变化（如果两段听起来几乎完全一致、没有任何可分辨的音量/音色/空间变化，请务必诚实标 `is_inert: true`！）：
- `is_inert`: true 或 false（几乎听不出任何差别）
- `gain_dir`: `"up"`（明显变响）/ `"down"`（明显变小声）/ `"flat"`（音量基本一致）
- `low_dir` / `mid_dir` / `high_dir`: `"up"` / `"down"` / `"flat"`（相对频段平衡变化）
- `comp_dir`: `"more"`（动态更压实/起音收紧）/ `"less"` / `"flat"`
- `tail_dir`: `"more"`（明显增加混响或延迟尾音）/ `"less"` / `"flat"`
- `summary_zh`: 用 1–2 句中文具体描述耳朵听到的变化（增益、质感、频段、动态或空间）。

请仅输出合法 JSON：
{{"is_inert": false, "gain_dir": "flat", "low_dir": "flat", "mid_dir": "flat", "high_dir": "flat", "comp_dir": "flat", "tail_dir": "flat", "summary_zh": "..."}}"""
        res = call_astra_audio_json(astra_conn, prompt, mp3_p, f"surr_astra_step_{ch['id']}_b{pb['block_idx']}")
        return ci, b_pos, res

    with ThreadPoolExecutor(max_workers=args.astra_workers) as pool:
        step_outs = list(pool.map(_run_astra_step, astra_step_jobs))

    for ch in chains:
        ch["astra_blocks"] = [{} for _ in ch["lv2"]["per_block"]]
    for ci, b_pos, res in step_outs:
        ch = chains[ci]
        p = res.get("parsed") or {"is_inert": False, "summary_zh": "(audio parse failed)"}
        p["block_idx"] = b_pos + 1
        p["plugin"] = ch["lv2"]["per_block"][b_pos]["plugin"]
        ch["astra_blocks"][b_pos] = p

    # Compose Astra's cohesive 150-240 char Pedal-Isolated CoT directly from its per-block ear notes
    def _merge_astra_cot(ch: Dict[str, Any]) -> str:
        notes = "\n".join(
            f"{b['block_idx']}. {b['plugin']}: (inert={b.get('is_inert')}) {b.get('summary_zh', '')}"
            for b in ch["astra_blocks"]
        )
        res = call_qwen27(
            f"请把下面由音频专家逐块试听写出的分块听感笔记，忠实整理成一段 150–240 字连贯的中文 Pedal-Isolated 思维链（严禁增删或篡改专家的判断，包括无效块结论），仅输出 JSON {{\"cot_zh\": \"...\"}}：\n\n乐手需求：{ch['prompt']}\n逐块听感笔记：\n{notes}",
            max_tokens=600,
        )
        if res.get("parsed") and res["parsed"].get("cot_zh"):
            return str(res["parsed"]["cot_zh"])
        return " ".join(f"{b['plugin']}：{b.get('summary_zh', '')}" for b in ch["astra_blocks"])

    with ThreadPoolExecutor(max_workers=8) as pool:
        astra_cots = list(pool.map(_merge_astra_cot, chains))
    for ch, ac in zip(chains, astra_cots):
        ch["astra_cot"] = ac
    print(f"  Astra 6.3 Progressive Audio Annotation finished in {time.time()-t3:.1f}s!", flush=True)

    # === Score Metric 1 & 2: Physical Ground-Truth Accuracy & Inert Detection F1 ===
    phys_surr = score_per_block_physics(chains, "surr_blocks")
    phys_astra = score_per_block_physics(chains, "astra_blocks")
    print(f"  [METRIC 1+2 SURROGATE] overall={phys_surr['overall']} | inert={phys_surr['inert_detection']}", flush=True)
    print(f"  [METRIC 1+2 ASTRA    ] overall={phys_astra['overall']} | inert={phys_astra['inert_detection']}", flush=True)

    # === 4. Bidirectional Audio-Grounded Blind CoT Audit (20 x 2 = 40 calls on full progressive strip!) ===
    print("[4/5] Running Bidirectional Audio-Grounded Blind CoT Audit (40 calls) ...", flush=True)
    t4 = time.time()
    audit_jobs = []
    for ch in chains:
        sr = ch["lv2"]["sr"]
        n_st = len(ch["lv2"]["stages_aud"])
        # Compact progressive strip: 2.2s per stage so 5-6 stages fit in ~13-16s MP3!
        prog_wav = _joint_peak_norm_strip(ch["lv2"]["stages_aud"], sr=sr, gap_sec=0.35, max_seg_sec=2.2)
        prog_mp3 = strips_dir / f"prog_{ch['id']}.mp3"
        write_mp3_stereo(prog_wav, sr, prog_mp3)
        stage_desc = " -> ".join(
            ["Seg1: 干琴声(Dry)"] + [f"Seg{i+1}: 叠加{pb['plugin']}" for i, pb in enumerate(ch["lv2"]["per_block"], 1)]
        )
        for order, (cot_a, cot_b) in (("SA", (ch["surr_cot"], ch["astra_cot"])), ("AS", (ch["astra_cot"], ch["surr_cot"]))):
            audit_jobs.append((ch, order, stage_desc, cot_a, cot_b, prog_mp3))

    def _run_audit(job):
        ch, order, stage_desc, cot_a, cot_b, mp3_p = job
        prompt = f"""你是音频教学与数据标注质量评审专家。附带的音频是这条效果器链**逐块叠加的真实试听条**（各段统一缩放，真实保留每块增益差，每段约 2.2 秒，间隔 0.35 秒静音）：
{stage_desc}

效果器链：
```dsl
{ch['dsl']}
```

现有两位匿名标注员（A 和 B）为这条链撰写的逐块思维链解释，请**严格对照你耳朵听到的逐段真实音频变化**，对 A 和 B 做盲评打分（1-10 分）：
- **CoT A**：{cot_a}
- **CoT B**：{cot_b}

评分维度：
1. `factual_audio_alignment`：每块描述的增益、频段、压缩、尾音变化（以及是否有无效/无变化块）是否与音频里实际听到的变化一致、不瞎编？
2. `timbre_texture_richness`：对真实可听质地、颗粒感、弹性、乐感的刻画是否生动准确、不止于干瘪术语？
3. `training_cot_clarity`：逻辑是否精炼清晰，适合作为模型训练思维链？
4. `overall_score`：综合总分（1-10），并给出 `winner` (`"A"` | `"B"` | `"tie"`，差距 <0.5 选 tie)。

请仅输出合法 JSON：
{{
  "score_A": {{"factual_audio_alignment": 8.0, "timbre_texture_richness": 8.0, "training_cot_clarity": 8.0, "overall_score": 8.0}},
  "score_B": {{"factual_audio_alignment": 8.0, "timbre_texture_richness": 8.0, "training_cot_clarity": 8.0, "overall_score": 8.0}},
  "winner": "A",
  "reason_zh": "2句说明关键差异"
}}"""
        res = call_astra_audio_json(astra_conn, prompt, mp3_p, f"surr_audit_{ch['id']}_{order}")
        return ch["id"], order, res

    with ThreadPoolExecutor(max_workers=args.astra_workers) as pool:
        audit_outs = list(pool.map(_run_audit, audit_jobs))

    # Aggregate bidirectional blind CoT audit
    skeys = ("factual_audio_alignment", "timbre_texture_richness", "training_cot_clarity", "overall_score")
    by_id: Dict[str, Dict[str, Any]] = {}
    sc_s, sc_a = {k: [] for k in skeys}, {k: [] for k in skeys}
    for sid, order, res in audit_outs:
        p = res.get("parsed") or {"winner": "tie", "score_A": {}, "score_B": {}, "reason_zh": ""}
        w = str(p.get("winner", "tie")).strip().upper()
        if w == "A": mapped = "surrogate" if order == "SA" else "astra"
        elif w == "B": mapped = "astra" if order == "SA" else "surrogate"
        else: mapped = "tie"
        by_id.setdefault(sid, {})[order] = {"mapped": mapped, "reason": p.get("reason_zh", "")}
        sa, sb = p.get("score_A") or {}, p.get("score_B") or {}
        ss, sa_d = (sa, sb) if order == "SA" else (sb, sa)
        for k in skeys:
            if k in ss: sc_s[k].append(float(ss[k]))
            if k in sa_d: sc_a[k].append(float(sa_d[k]))

    sw = aw = ti = eq = 0
    for sid, pair in by_id.items():
        m1, m2 = pair["SA"]["mapped"], pair["AS"]["mapped"]
        if m1 == m2: eq += 1
        if (m1 == "surrogate" and m2 in ("surrogate", "tie")) or (m2 == "surrogate" and m1 == "tie"): sw += 1
        elif (m1 == "astra" and m2 in ("astra", "tie")) or (m2 == "astra" and m1 == "tie"): aw += 1
        else: ti += 1
    n_p = max(len(by_id), 1)
    cot_audit = {
        "n_chains": len(by_id),
        "surrogate_win": sw, "astra_win": aw, "tie": ti,
        "surrogate_eff_wr_pct": round(100.0 * (sw + 0.5 * ti) / n_p, 1),
        "astra_eff_wr_pct": round(100.0 * (aw + 0.5 * ti) / n_p, 1),
        "order_consistency_pct": round(100.0 * eq / n_p, 1),
        "scores_1_10": {
            "surrogate": {k: round(float(np.mean(v)), 2) for k, v in sc_s.items() if v},
            "astra": {k: round(float(np.mean(v)), 2) for k, v in sc_a.items() if v},
        },
        "elapsed_s": round(time.time() - t4, 1),
    }
    print(f"  [METRIC 3 BLIND CoT AUDIT] Surr={sw}W / Astra={aw}W / {ti}T (eff WR Surr={cot_audit['surrogate_eff_wr_pct']}%) | scores={cot_audit['scores_1_10']}", flush=True)

    # === 5. Metric 4: Whole-Board Aesthetic QC Correlation (n=32 chains: 16 V12 + 16 DeepSeek!) ===
    print("[5/5] Evaluating Whole-Board Aesthetic QC Correlation on 32 ST-16 chains (16 V12 + 16 DS) ...", flush=True)
    # Extract exact per-chain Astra blind-ear overall score from v12_vs_deepseek jsonl!
    st_jsonl = ROOT / "checkpoints/eval_v12/vs_deepseek/ST16__v12_vs_ds.jsonl"
    astra_gt_scores: Dict[Tuple[str, str], List[float]] = {}
    for line in st_jsonl.open(encoding="utf-8"):
        if not line.strip(): continue
        rec = json.loads(line)
        sid, order, p = rec["sample_id"], rec["order"], rec["parsed"]
        sa, sb = float((p.get("score_A") or {}).get("overall_score", 7.5)), float((p.get("score_B") or {}).get("overall_score", 7.5))
        sv12, sds = (sa, sb) if order == "LR" else (sb, sa)
        astra_gt_scores.setdefault((sid, "v12"), []).append(sv12)
        astra_gt_scores.setdefault((sid, "ds"), []).append(sds)

    # Build 32 records + compute CLAP(text, audio) + Qwen27B Card+DSP score!
    from transformers import ClapModel, ClapProcessor
    proc = ClapProcessor.from_pretrained(CLAP_DIR)
    clap_m = ClapModel.from_pretrained(CLAP_DIR).to(args.device).eval()

    qc_rows = []
    for row in vs_ds["st16_dsls"]:
        sid = row["id"]
        src = v8_st[sid]
        dk = calib.select_di_key(src.get("instrument_family", "electric guitar"), src.get("style_bucket", ""))
        style_en = f"{src.get('instrument_family', 'electric guitar')} {src.get('style_bucket', '').replace('_', ' ')}"
        for tag in ("v12", "ds"):
            dsl = row[tag]
            b, _ = sp_dsl.extract_board_from_text("```dsl\n" + dsl + "\n```", allow_json_fallback=False)
            rr = calib.validate_and_render_calibrated(b, di_key=dk, input_trim_db=0.0)
            wav = calib.loudness_norm_body_mono(rr["audio"], sr=48000, act_sec=rr["act_sec"])
            with torch.no_grad():
                ea = clap_m.get_audio_features(**{k: v.to(args.device) for k, v in proc(audio=[wav], sampling_rate=48000, return_tensors="pt", padding=True).items()})
                et = clap_m.get_text_features(**{k: v.to(args.device) for k, v in proc(text=[style_en], return_tensors="pt", padding=True).items()})
                if hasattr(ea, "pooler_output"): ea = ea.pooler_output
                if hasattr(et, "pooler_output"): et = et.pooler_output
                clap_ta = float((torch.nn.functional.normalize(ea.float(), dim=-1) * torch.nn.functional.normalize(et.float(), dim=-1)).sum().item())
            qc_rows.append({
                "id": sid, "tag": tag, "prompt": row["prompt"], "instrument": src.get("instrument_family", "electric guitar"),
                "dsl": dsl, "board": b, "metrics": rr["metrics"], "clap_text_audio": clap_ta,
                "astra_blind_score": float(np.mean(astra_gt_scores[(sid, tag)])),
            })
    del clap_m
    torch.cuda.empty_cache()

    def _qwen_qc_one(qr: Dict[str, Any]) -> float:
        cards_s = "\n".join(render_card_v12(cat.by_name[x["plugin"]], include_l0=True, max_k=6) for x in qr["board"]["blocks"] if x["plugin"] in cat.by_name)
        m = qr["metrics"]
        p = f"""你是专业吉他/贝斯音色质检评审（不听音频，只读效果器卡片与实测 LV2 物理参数）。请严格打分 1.0–10.0（精确到 0.5），重点扣分项：贝斯挂吉他箱体、法兹选尖刺鼻音型号、负向约束违约、增益太保守或频段严重失衡。
乐器：{qr['instrument']}
乐手需求：{qr['prompt']}
效果器链：
```dsl
{qr['dsl']}
```
涉及卡片：
{cards_s}
实测 LV2 指标：rms={m['rms_db']}dB, crest={m['crest_db']}dB, centroid={m['centroid_hz']}Hz, flatness={m['flatness']}, tail_vs_body={m['tail_vs_body_db']}dB, stereo_width={m['stereo_width']}, bands_6={m['bands_6']}

仅输出合法 JSON：{{"qc_score": 7.5, "issue": "简短评价"}}"""
        res = call_qwen27(p, max_tokens=200)
        return float((res.get("parsed") or {}).get("qc_score", 7.0))

    with ThreadPoolExecutor(max_workers=8) as pool:
        qwen_qcs = list(pool.map(_qwen_qc_one, qc_rows))
    for qr, qs in zip(qc_rows, qwen_qcs):
        qr["qwen_card_dsp_score"] = qs

    y_gt = [r["astra_blind_score"] for r in qc_rows]
    x_clap = [r["clap_text_audio"] for r in qc_rows]
    x_qwen = [r["qwen_card_dsp_score"] for r in qc_rows]
    # Standardized blend
    zc = (np.asarray(x_clap) - np.mean(x_clap)) / (np.std(x_clap) + 1e-6)
    zq = (np.asarray(x_qwen) - np.mean(x_qwen)) / (np.std(x_qwen) + 1e-6)
    x_comb = (0.75 * zq + 0.25 * zc).tolist()

    def _qc_metrics(preds: List[float]) -> Dict[str, Any]:
        # Pairwise agreement on the 16 (V12 vs DS) pairs where Astra had a clear >0.1 score gap
        by_sid: Dict[str, Dict[str, Tuple[float, float]]] = {}
        for r, pv in zip(qc_rows, preds):
            by_sid.setdefault(r["id"], {})[r["tag"]] = (r["astra_blind_score"], pv)
        pw_ok = pw_tot = 0
        for sid, d_pair in by_sid.items():
            g_diff = d_pair["ds"][0] - d_pair["v12"][0]
            p_diff = d_pair["ds"][1] - d_pair["v12"][1]
            if abs(g_diff) >= 0.25:
                pw_tot += 1
                if (g_diff > 0 and p_diff > 0) or (g_diff < 0 and p_diff < 0):
                    pw_ok += 1
        # Bottom-25% (worst 8 chains by Astra) recall among predicted bottom-25%
        gt_bot8 = set(np.argsort(y_gt)[:8].tolist())
        pr_bot8 = set(np.argsort(preds)[:8].tolist())
        return {
            "spearman_rho": _spearman(preds, y_gt),
            "pearson_r": _pearson(preds, y_gt),
            "pairwise_agree_pct": round(100.0 * pw_ok / max(pw_tot, 1), 1),
            "pairwise_n": pw_tot,
            "bottom25_bad_recall_pct": round(100.0 * len(gt_bot8 & pr_bot8) / 8.0, 1),
        }

    qc_corr = {
        "n_chains": len(qc_rows),
        "clap_text_audio_only": _qc_metrics(x_clap),
        "qwen27b_card_dsp_only": _qc_metrics(x_qwen),
        "combined_surrogate_qc": _qc_metrics(x_comb),
    }
    print(f"  [METRIC 4 QC CORRELATION] {json.dumps(qc_corr, ensure_ascii=False)}", flush=True)

    report = {
        "elapsed_s": round(time.time() - t0, 1),
        "n_chains": len(chains),
        "n_blocks": n_blks_tot,
        "n_gt_inert_blocks": n_gt_inert,
        "metric1_2_physics_and_inert": {"surrogate": phys_surr, "astra": phys_astra},
        "metric3_blind_cot_audit": cot_audit,
        "metric4_whole_board_qc_correlation": qc_corr,
        "sample_chains": [
            {
                "id": ch["id"], "kind": ch["kind"], "dsl": ch["dsl"],
                "gt_inert_blocks": [pb["plugin"] for pb in ch["lv2"]["per_block"] if pb["gt"]["is_inert"]],
                "surr_inert_blocks": [pb["plugin"] for pb in ch["surr_blocks"] if pb.get("is_inert")],
                "astra_inert_blocks": [pb["plugin"] for pb in ch["astra_blocks"] if pb.get("is_inert")],
                "surr_cot": ch["surr_cot"],
                "astra_cot": ch["astra_cot"],
            }
            for ch in chains
        ],
    }
    out_json = out_dir / "surrogate_vs_astra_report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nALL DONE! Saved report -> {out_json} in {report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
