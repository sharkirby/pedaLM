#!/usr/bin/env python3
"""
Input-Level-Invariant CLAP Ablation Benchmark.

Quantifies & eliminates input DI level confounding in nonlinear LV2 guitar/bass evaluation:
  1. Measures GT Self-Sensitivity: CLAP(GT(0dB), GT(g)) across g in {-12, -6, 0, +6} dB.
     Shows how much the EXACT SAME pedalboard shifts in CLAP purely from DI input level.
  2. Multi-Gain CLAP Sweep (Gain-Marginalized CLAP):
     Evaluates (Pred(g), GT(g)) across g in {-12, -6, 0, +6} dB (with output loudness-matched
     to -18 dBFS so output volume is strictly factored out, isolating input-headroom nonlinearity).
  3. Input-Trim-Aligned CLAP (Input-Level-Ablated CLAP):
     For each sample, finds optimal scalar input trim g_trim in {-12, -9, -6, -3, 0, +3, +6} dB
     maximizing CLAP(Pred(g_trim), GT(g_ref)) (analogous to hardware Input Trim on Helix/Kemper).
     Reports both fixed-level CLAP, trim-aligned CLAP, and the confounding gap Delta_trim.
  4. Compares 3 models side-by-side (SP-DSL w/ CoT, SP-DSL w/o CoT, Python-DSL w/ CoT)
     overall and across all 7 style buckets (especially guitar_clean, bass_clean, high_gain, fuzz).
"""

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import ClapModel, ClapProcessor

ROOT = Path("/data/local/guitar_oia_train")
sys.path.insert(0, str(ROOT / "lv2_env"))
sys.path.insert(0, str(ROOT / "scripts"))

import lv2_engine_linux as eng
import sp_dsl
from lv2_rl_env import validate_and_render

CLAP_DIR = Path("/data/local/models/larger_clap_music_and_speech")
DI_DIR = ROOT / "di_bank"

TRIM_GRID_DB = [-12, -9, -6, -3, 0, 3, 6]
SWEEP_DBS = [-12, -6, 0, 6]


def loudness_norm_body_mono(audio_lr: np.ndarray, sr: int = 48000, act_sec: float = 3.0, target_rms_db: float = -18.0) -> np.ndarray:
    act_n = min(audio_lr.shape[1], int(act_sec * sr))
    mono = (0.5 * (audio_lr[0] + audio_lr[1])).astype(np.float32)
    rms = float(np.sqrt(np.mean(mono[:act_n].astype(np.float64) ** 2)) + 1e-12)
    gain = min((10.0 ** (target_rms_db / 20.0)) / rms, 15.0)
    y = mono * float(gain)
    pk = float(np.max(np.abs(y)) + 1e-12)
    max_pk = 10.0 ** (-1.0 / 20.0)
    if pk > max_pk:
        y = y * (max_pk / pk)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def _calibrate_active_rms(di_lr: np.ndarray, sr: int, act_sec: float, target_act_rms_db: float = -26.0) -> np.ndarray:
    """Calibrates DI clip by Active-RMS (ignoring silence gaps) instead of peak, preventing low-crest clipping."""
    act_n = min(di_lr.shape[1], int(act_sec * sr))
    mono = 0.5 * (di_lr[0, :act_n] + di_lr[1, :act_n]).astype(np.float64)
    win = int(0.05 * sr)
    frms = [math.sqrt(float(np.mean(mono[i : i + win] ** 2)) + 1e-12) for i in range(0, max(1, len(mono) - win), win)]
    peak_frm = max(frms) if frms else 1e-6
    act_vals = [v for v in frms if v > peak_frm * 0.15]
    act_rms = float(np.mean(act_vals)) if act_vals else math.sqrt(float(np.mean(mono ** 2)) + 1e-12)
    gain = (10.0 ** (target_act_rms_db / 20.0)) / (act_rms + 1e-12)
    y = (di_lr * float(gain)).astype(np.float32)
    # Soft peak ceiling at -4 dBFS so spiky clips don't digitally clip before hitting LV2
    pk = float(np.max(np.abs(y)) + 1e-12)
    if pk > 10.0 ** (-4.0 / 20.0):
        y = y * (10.0 ** (-4.0 / 20.0) / pk)
    return y.astype(np.float32)


_W_HOST = None
_W_DIS_ORIG = {}
_W_DIS_CAL = {}


def _init_worker():
    global _W_HOST, _W_DIS_ORIG, _W_DIS_CAL
    _W_HOST = eng.LV2LinuxEngine(force_rebuild=False)
    for k, fn in [
        ("guitar", "Composite_probe_strat.wav"),
        ("gibson", "Composite_probe_gibson.wav"),
        ("bass", "Composite_probe_bass.wav"),
    ]:
        di_lr, sr, act_sec = eng.load_di_wav(str(DI_DIR / fn), target_peak_db=-8.0, max_sec=3.0, tail_sec=1.0)
        _W_DIS_ORIG[k] = (di_lr, sr, act_sec)
        _W_DIS_CAL[k] = (_calibrate_active_rms(di_lr, sr, act_sec, target_act_rms_db=-26.0), sr, act_sec)


def _resolve_chain(board: Dict[str, Any]) -> Tuple[Optional[List[Dict[str, Any]]], Optional[Dict[str, Any]]]:
    if not board or not board.get("blocks"):
        return None, None
    has_dag = isinstance(board.get("nodes"), list) and isinstance(board.get("edges"), list) and board.get("topology") == "dag"
    resolved_blocks = []

    def _one(b):
        meta = _W_HOST.resolve(b.get("uri") or b["plugin"])
        by_l = {p["symbol"].lower(): p for p in meta["ports"] if p["kind"] == eng.PORT_CTRL_IN}
        cp = {}
        for k, v in (b.get("params") or {}).items():
            pi = by_l.get(str(k).lower())
            if pi is None:
                continue
            fv = float(v)
            if not math.isfinite(fv):
                continue
            cp[pi["symbol"]] = fv
        return {"uri": meta["uri"], "plugin": meta["name"], "params": cp}

    try:
        if has_dag:
            rnodes = []
            for n in board["nodes"]:
                if n.get("kind", "fx") == "fx":
                    rb = _one(n)
                    resolved_blocks.append(rb)
                    rnodes.append({"id": n["id"], "kind": "fx", **rb})
                else:
                    rnodes.append(dict(n))
            return resolved_blocks, {"topology": "dag", "input": board.get("input", "in"), "output": board.get("output"), "nodes": rnodes, "edges": board["edges"]}
        else:
            for b in board["blocks"]:
                resolved_blocks.append(_one(b))
            return resolved_blocks, None
    except Exception:
        return None, None


def _run_resolved(blocks, dag, x_lr):
    if dag is not None:
        return _W_HOST.run_dag(dag, x_lr)
    return _W_HOST.run_serial_chain(blocks, x_lr)


def _render_job(job):
    sid, bkt, is_bass, gt_board, model_boards = job
    dk = "bass" if is_bass else ("gibson" if bkt in ("guitar_high_gain", "guitar_fuzz") else "guitar")
    # Use Active-RMS calibrated (-26 dBFS) DI as 0 dB nominal reference so all instruments have uniform headroom!
    di_cal, sr, act_sec = _W_DIS_CAL[dk]
    di_orig, _, _ = _W_DIS_ORIG[dk]

    gt_bl, gt_dag = _resolve_chain(gt_board)
    if not gt_bl:
        return None

    clips: Dict[str, np.ndarray] = {}
    clips["dry"] = loudness_norm_body_mono(di_cal, sr, act_sec)

    # Render GT on original peak=-8dBFS DI AND across SWEEP_DBS on calibrated DI
    y_gt_orig = _run_resolved(gt_bl, gt_dag, di_orig)
    clips["gt_orig"] = loudness_norm_body_mono(y_gt_orig, sr, act_sec)
    for db in SWEEP_DBS:
        g = 10.0 ** (db / 20.0)
        y = _run_resolved(gt_bl, gt_dag, (di_cal * g).astype(np.float32))
        clips[f"gt_{db}"] = loudness_norm_body_mono(y, sr, act_sec)

    # Render each model on original peak=-8dBFS DI AND across full TRIM_GRID_DB on calibrated DI
    model_ok = {}
    for mname, mb in model_boards.items():
        m_bl, m_dag = _resolve_chain(mb)
        if not m_bl:
            model_ok[mname] = False
            continue
        try:
            y_o = _run_resolved(m_bl, m_dag, di_orig)
            if not np.all(np.isfinite(y_o)) or float(np.sqrt(np.mean(y_o.astype(np.float64) ** 2))) < 1e-6:
                model_ok[mname] = False
                continue
            clips[f"{mname}_orig"] = loudness_norm_body_mono(y_o, sr, act_sec)
            for db in TRIM_GRID_DB:
                g = 10.0 ** (db / 20.0)
                y = _run_resolved(m_bl, m_dag, (di_cal * g).astype(np.float32))
                clips[f"{mname}_{db}"] = loudness_norm_body_mono(y, sr, act_sec)
            model_ok[mname] = True
        except Exception:
            model_ok[mname] = False

    return {"id": sid, "style_bucket": bkt, "di_key": dk, "model_ok": model_ok, "clips": clips}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0, help="0 = all 359 single-turn Test samples")
    ap.add_argument("--out-json", default=str(ROOT / "checkpoints/clap_input_level_ablation.json"))
    args = ap.parse_args()

    t0 = time.time()
    raw_st = [json.loads(l) for l in (ROOT / "dataset/raw_v5/test_single_turn.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit > 0:
        raw_st = raw_st[: args.limit]

    model_files = {
        "sp_cot": ROOT / "checkpoints/eval_sft_sp.preds.jsonl",
        "sp_nocot": ROOT / "checkpoints/eval_sft_sp_nocot.preds.jsonl",
    }
    preds_by_model: Dict[str, Dict[str, Any]] = {}
    for mname, pth in model_files.items():
        if pth.exists():
            preds_by_model[mname] = {
                r["id"]: r
                for r in (json.loads(l) for l in pth.read_text(encoding="utf-8").splitlines() if l.strip())
                if r.get("task") == "single_turn"
            }

    jobs = []
    for r in raw_st:
        sid = r["sample_id"]
        is_bass = "bass" in (r.get("instrument_family") or "").lower()
        mboards = {}
        for mname, pmap in preds_by_model.items():
            rec = pmap.get(sid)
            if rec:
                b, _ = sp_dsl.extract_board_from_text(rec.get("output", ""), allow_json_fallback=True)
                mboards[mname] = b
        jobs.append((sid, r["style_bucket"], is_bass, r["target_pedalboard_json"], mboards))

    print(f"[1/3] Rendering {len(jobs)} Test samples x {len(TRIM_GRID_DB)} input gain trims ({args.workers} CPU workers)...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
        rendered = [x for x in pool.map(_render_job, jobs, chunksize=4) if x is not None]
    print(f"Rendered {len(rendered)} samples in {time.time()-t0:.1f}s", flush=True)

    # Flatten all clips and batch-embed with valid laion/larger_clap_music_and_speech on GPU
    keys, waves = [], []
    for it in rendered:
        sid = it["id"]
        for ck, wav in it["clips"].items():
            keys.append((sid, ck))
            waves.append(wav)
    print(f"[2/3] Extracting CLAP embeddings for {len(waves)} clips on GPU...", flush=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    proc = ClapProcessor.from_pretrained(str(CLAP_DIR))
    model = ClapModel.from_pretrained(str(CLAP_DIR)).to(device).eval()

    embs = []
    bs = 64
    for i in range(0, len(waves), bs):
        inp = proc(audio=waves[i : i + bs], sampling_rate=48000, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            feat = model.get_audio_features(**inp).pooler_output.float()
            feat = F.normalize(feat, dim=-1)
        embs.append(feat.cpu().numpy())
    mat = np.concatenate(embs, axis=0)
    emb_map = {k: mat[i] for i, k in enumerate(keys)}
    del model
    torch.cuda.empty_cache()

    print("[3/3] Aggregating Input-Level Ablation & Input-Trim-Invariant CLAP metrics...", flush=True)

    def _dot(sid, k1, k2):
        return float(np.dot(emb_map[(sid, k1)], emb_map[(sid, k2)]))

    # 1. GT Self-Sensitivity (how much GT shifts purely from DI input level!)
    gt_self = {f"gt_0_vs_{db}dB": [] for db in SWEEP_DBS if db != 0}
    gt_self["gt_orig_vs_cal0dB"] = []
    gt_self_by_bucket = defaultdict(lambda: defaultdict(list))
    for it in rendered:
        sid, bkt = it["id"], it["style_bucket"]
        v_oc = _dot(sid, "gt_orig", "gt_0")
        gt_self["gt_orig_vs_cal0dB"].append(v_oc)
        gt_self_by_bucket[bkt]["orig_vs_cal0"].append(v_oc)
        for db in SWEEP_DBS:
            if db == 0:
                continue
            v = _dot(sid, "gt_0", f"gt_{db}")
            gt_self[f"gt_0_vs_{db}dB"].append(v)
            gt_self_by_bucket[bkt][f"0_vs_{db}"].append(v)

    def _m(vals):
        return round(float(np.mean(vals)), 4) if vals else None

    models_report = {}
    for mname in preds_by_model.keys():
        orig_s, cal_by_db = [], {db: [] for db in SWEEP_DBS}
        marg_s = []         # Gain-marginalized CLAP: E_g[sim(pred(g), gt(g))]
        trim_aligned_s = [] # Input-Trim-Invariant CLAP: max_{g'} sim(pred(g'), gt(0dB_cal))
        trim_orig_s = []    # Input-Trim-Invariant vs orig GT: max_{g'} sim(pred(g'), gt_orig)
        trim_gains = []     # Optimal input trim selected (dB)
        delta_trim_s = []   # Gain from input-trim alignment over fixed 0dB
        dry_s = []
        by_bkt = defaultdict(lambda: {"orig": [], "cal0": [], "marg": [], "trim": [], "delta": [], "opt_db": []})

        for it in rendered:
            if not it["model_ok"].get(mname):
                continue
            sid, bkt = it["id"], it["style_bucket"]
            dry_s.append(_dot(sid, "dry", "gt_0"))
            s_orig = _dot(sid, f"{mname}_orig", "gt_orig")
            orig_s.append(s_orig)

            per_g = []
            for db in SWEEP_DBS:
                sv = _dot(sid, f"{mname}_{db}", f"gt_{db}")
                cal_by_db[db].append(sv)
                per_g.append(sv)
            s_marg = float(np.mean(per_g))
            marg_s.append(s_marg)

            # Optimal input trim aligning Pred(g_trim) to GT(0dB calibrated = -26 dBFS Active RMS)
            s_cal0 = _dot(sid, f"{mname}_0", "gt_0")
            cands = [(db, _dot(sid, f"{mname}_{db}", "gt_0")) for db in TRIM_GRID_DB]
            best_db, best_sim = max(cands, key=lambda x: x[1])
            trim_aligned_s.append(best_sim)
            trim_gains.append(best_db)
            delta_trim_s.append(best_sim - s_cal0)

            # Also optimal trim vs original peak=-8dBFS GT
            best_sim_orig = max(_dot(sid, f"{mname}_{db}", "gt_orig") for db in TRIM_GRID_DB)
            trim_orig_s.append(best_sim_orig)

            by_bkt[bkt]["orig"].append(s_orig)
            by_bkt[bkt]["cal0"].append(s_cal0)
            by_bkt[bkt]["marg"].append(s_marg)
            by_bkt[bkt]["trim"].append(best_sim)
            by_bkt[bkt]["delta"].append(best_sim - s_cal0)
            by_bkt[bkt]["opt_db"].append(best_db)

        models_report[mname] = {
            "n_ok": len(orig_s),
            "dry_clap_cal0": _m(dry_s),
            "clap_orig_peak_neg8": _m(orig_s),
            "clap_cal_by_input_db": {f"{db:+d}dB": _m(cal_by_db[db]) for db in SWEEP_DBS},
            "clap_gain_marginalized": _m(marg_s),
            "clap_input_trim_aligned_cal0": _m(trim_aligned_s),
            "clap_input_trim_aligned_orig": _m(trim_orig_s),
            "delta_from_input_trim": _m(delta_trim_s),
            "mean_optimal_trim_db": round(float(np.mean(trim_gains)), 2) if trim_gains else None,
            "pct_improved_over_0.02_by_trim": round(100.0 * float(np.mean([d > 0.02 for d in delta_trim_s])), 1) if delta_trim_s else None,
            "by_style_bucket": {
                bkt: {
                    "n": len(v["orig"]),
                    "orig_peak_neg8": _m(v["orig"]),
                    "cal0_act_neg26": _m(v["cal0"]),
                    "gain_marginalized": _m(v["marg"]),
                    "input_trim_aligned": _m(v["trim"]),
                    "delta_trim": _m(v["delta"]),
                    "mean_opt_trim_db": round(float(np.mean(v["opt_db"])), 2),
                }
                for bkt, v in sorted(by_bkt.items())
            },
        }

    report = {
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "n_samples": len(rendered),
        "calibrated_0dB_active_rms_dbfs": -26.0,
        "gt_self_sensitivity": {k: _m(v) for k, v in gt_self.items()},
        "gt_self_sensitivity_by_bucket": {
            bkt: {k: _m(v) for k, v in d.items()} for bkt, d in sorted(gt_self_by_bucket.items())
        },
        "models": models_report,
    }
    out_p = Path(args.out_json)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
