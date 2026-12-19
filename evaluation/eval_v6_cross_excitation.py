#!/usr/bin/env python3
"""
V6 Style-Matched & Cross-Excitation Probe Ablation Evaluator.

Ablates out playing-style dynamics, transient density, crest factor, and pitch register
confounding by evaluating predicted vs GT LV2 chains across:
  1. Generic Composite Probe (In-Probe baseline: Composite_probe_{strat,gibson,bass})
  2. Style-Matched Real Performance OOD Probe (each style_bucket paired with an unseen
     real performance DI matching its articulation & transient profile!)
  3. Multi-Excitation Marginalized Eval (averaged across all orthogonal playing-style
     probes spanning Crest 11.2..23.4 dB & Centroid 295..1135 Hz, + any external public DI
     clips under di_bank_ood_public/)

All probes are strictly Active-RMS calibrated (-26.0 dBFS, -4 dBFS soft peak ceiling)
and all rendered outputs are body loudness-matched (-18.0 dBFS, -1 dBFS ceiling).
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
import soundfile as sf
import torch
from transformers import ClapModel, ClapProcessor

ROOT = Path("/data/local/guitar_oia_train")
DI_DIR = ROOT / "di_bank"
PUB_DI_DIR = ROOT / "di_bank_ood_public"
CLAP_DIR = Path("/data/local/models/larger_clap_music_and_speech")

sys.path.insert(0, str(ROOT / "lv2_env"))
sys.path.insert(0, str(ROOT / "scripts"))

import lv2_engine_linux as eng
import lv2_rl_env as env
import sp_dsl
import audio_level_calib as calib


# Style-matched unseen real performance DI per style bucket
STYLE_MATCHED_DI: Dict[str, str] = {
    "guitar_clean":          "Funk_strat.wav",        # high-crest clean percussive (21.0 dB)
    "guitar_overdrive_rock": "Rock_strat.wav",        # mid-crest rock rhythm strumming (17.4 dB)
    "guitar_high_gain":      "Gibson_chug.wav",       # aggressive palm-mute chug (20.1 dB)
    "guitar_fuzz":           "Gibson_rock_solo.wav",  # high-register lead solo (23.4 dB)
    "guitar_ambient_mod":    "Single_note_strat.wav", # low-transient sustained notes (11.2 dB)
    "bass_clean":            "fingering_bass.wav",    # smooth fingerstyle bass (13.2 dB)
    "bass_grit_fx":          "Funky_slap_bass.wav",   # high-transient slap bass (21.0 dB)
}

GUITAR_OOD_PANEL = [
    ("single_note_sustained", DI_DIR / "Single_note_strat.wav"),
    ("jazz_chords_warm",      DI_DIR / "Gibson_jazz.wav"),
    ("rock_rhythm_strum",     DI_DIR / "Rock_strat.wav"),
    ("metal_palm_chug",       DI_DIR / "Gibson_chug.wav"),
    ("funk_percussive",       DI_DIR / "Funk_strat.wav"),
    ("lead_high_solo",        DI_DIR / "Gibson_rock_solo.wav"),
]

BASS_OOD_PANEL = [
    ("bass_fingerstyle",      DI_DIR / "fingering_bass.wav"),
    ("bass_sustained_low",    DI_DIR / "Single_note_bass.wav"),
    ("bass_slap_transient",   DI_DIR / "Funky_slap_bass.wav"),
]


def discover_public_ood_probes() -> Tuple[List[Tuple[str, Path]], List[Tuple[str, Path]]]:
    g_ext, b_ext = [], []
    if PUB_DI_DIR.exists():
        for p in sorted(PUB_DI_DIR.glob("*.wav")):
            key = f"pub_{p.stem}"
            if "bass" in p.stem.lower():
                b_ext.append((key, p))
            else:
                g_ext.append((key, p))
    return g_ext, b_ext


def _load_cal_probe(path: Path, max_sec: float = 3.0, tail_sec: float = 1.0) -> Tuple[np.ndarray, int, float]:
    raw_lr, sr, act_sec = eng.load_di_wav(str(path), target_peak_db=-8.0, max_sec=max_sec, tail_sec=tail_sec)
    # Resample to 48000 if external public WAV is 44.1kHz
    if sr != 48000:
        n_new = int(round(raw_lr.shape[1] * 48000.0 / sr))
        t_old = np.linspace(0.0, 1.0, raw_lr.shape[1], endpoint=False)
        t_new = np.linspace(0.0, 1.0, n_new, endpoint=False)
        raw_lr = np.vstack([
            np.interp(t_new, t_old, raw_lr[0]).astype(np.float32),
            np.interp(t_new, t_old, raw_lr[1]).astype(np.float32),
        ])
        sr = 48000
    cal_lr = calib.calibrate_di_active_rms(raw_lr, sr=sr, act_sec=act_sec, target_act_rms_db=calib.TARGET_DI_ACTIVE_RMS_DB)
    return cal_lr, sr, act_sec


_W_HOST = None
_W_PROBES: Dict[str, Tuple[np.ndarray, int, float]] = {}


def _init_worker(probe_paths: Dict[str, str]):
    global _W_HOST, _W_PROBES
    _W_HOST = eng.LV2LinuxEngine(force_rebuild=False)
    for k, pstr in probe_paths.items():
        p = Path(pstr)
        if p.exists():
            _W_PROBES[k] = _load_cal_probe(p)


def _render_on_probe(board: Dict[str, Any], probe_key: str) -> Dict[str, Any]:
    di_lr, sr, act_sec = _W_PROBES[probe_key]
    blocks, dag, valid_score, reason = calib._resolve_board_on_host(_W_HOST, board)
    if blocks is None:
        return {"ok": False, "reason": reason}
    try:
        y = _W_HOST.run_dag(dag, di_lr) if dag is not None else _W_HOST.run_serial_chain(blocks, di_lr)
    except Exception as e:
        return {"ok": False, "reason": f"lv2_err:{e}"}
    if not np.all(np.isfinite(y)):
        return {"ok": False, "reason": "nan"}
    rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)) + 1e-12)
    if rms < 1e-6:
        return {"ok": False, "reason": "silent"}
    m = eng.compute_guitar_psychoacoustics(y, sr=sr, active_sec=act_sec)
    return {"ok": True, "audio": y, "metrics": m, "sr": sr, "act_sec": act_sec}


def _eval_st_batch(batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for item in batch:
        sid = item["id"]
        st = item["style_bucket"]
        is_bass = item["is_bass"]
        gt_b = item["gt_board"]
        model_boards = item["model_boards"]
        probes = item["probes"]  # list of probe_keys to evaluate

        gt_renders = {}
        clips = {}
        for pk in probes:
            rg = _render_on_probe(gt_b, pk)
            if rg["ok"]:
                gt_renders[pk] = rg
                clips[f"gt::{pk}"] = calib.loudness_norm_body_mono(rg["audio"], rg["sr"], rg["act_sec"])
                di_lr, sr, act_sec = _W_PROBES[pk]
                clips[f"dry::{pk}"] = calib.loudness_norm_body_mono(di_lr, sr, act_sec)

        per_model = {}
        for mname, mb in model_boards.items():
            per_probe_phi = {}
            if mb is not None:
                for pk, rg in gt_renders.items():
                    rp = _render_on_probe(mb, pk)
                    if rp["ok"]:
                        d = env.composite_sound_matching_distance(rp["audio"], rp["metrics"], rg["audio"], rg["metrics"], sr=rg["sr"], act_sec=rg["act_sec"])
                        per_probe_phi[pk] = {
                            "phi": round(d["phi"], 4),
                            "d_act": round(d["d_act"], 4),
                            "d_tail": round(d["d_tail"], 4),
                            "d_phys": round(d["d_phys"], 4),
                        }
                        clips[f"{mname}::{pk}"] = calib.loudness_norm_body_mono(rp["audio"], rp["sr"], rp["act_sec"])
            per_model[mname] = per_probe_phi

        out.append({
            "id": sid, "style_bucket": st, "is_bass": is_bass,
            "style_matched_probe": item["style_matched_probe"],
            "generic_probe": item["generic_probe"],
            "probes": list(gt_renders.keys()),
            "per_model_phi": per_model,
            "clips": clips,
        })
    return out


def _eval_mt_batch(batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Multi-turn style-matched OOD probe evaluation."""
    out = []
    for item in batch:
        pid = item["id"]
        pk = item["style_matched_probe"]
        prev_r = _render_on_probe(item["prev_board"], pk)
        gt_r = _render_on_probe(item["gt_board"], pk)
        if not prev_r["ok"] or not gt_r["ok"]:
            continue
        d_prev = env.composite_sound_matching_distance(prev_r["audio"], prev_r["metrics"], gt_r["audio"], gt_r["metrics"], sr=gt_r["sr"], act_sec=gt_r["act_sec"])
        clips = {
            "prev": calib.loudness_norm_body_mono(prev_r["audio"], prev_r["sr"], prev_r["act_sec"]),
            "gt": calib.loudness_norm_body_mono(gt_r["audio"], gt_r["sr"], gt_r["act_sec"]),
        }
        per_model = {}
        for mname, mb in item["model_boards"].items():
            if mb is None:
                continue
            rp = _render_on_probe(mb, pk)
            if not rp["ok"]:
                continue
            d_cand = env.composite_sound_matching_distance(rp["audio"], rp["metrics"], gt_r["audio"], gt_r["metrics"], sr=gt_r["sr"], act_sec=gt_r["act_sec"])
            da, dt = eng.split_active_tail_mr_stft(rp["audio"], prev_r["audio"], gt_r["sr"], gt_r["act_sec"])
            ds, _ = env.verify_text_edit_direction(item["user_followup"], prev_r["metrics"], rp["metrics"], da, dt)
            gt_map = {b["plugin"]: b.get("params", {}) for b in item["gt_board"].get("blocks", [])}
            exp_pres = [b["plugin"] for b in item["prev_board"].get("blocks", []) if b["plugin"] in gt_map and gt_map[b["plugin"]] == b.get("params", {})]
            pres = env.minimal_edit_preservation_score(item["prev_board"]["blocks"], mb["blocks"], exp_pres)
            per_model[mname] = {
                "phi_prev": round(d_prev["phi"], 4),
                "phi_cand": round(d_cand["phi"], 4),
                "improved": bool(d_cand["phi"] < d_prev["phi"]),
                "dir_score": round(float(ds), 4),
                "pres_score": round(float(pres), 4),
            }
            clips[mname] = calib.loudness_norm_body_mono(rp["audio"], rp["sr"], rp["act_sec"])
        out.append({
            "id": pid, "edit_tier": item["edit_tier"], "style_bucket": item["style_bucket"],
            "style_matched_probe": pk, "per_model": per_model, "clips": clips,
        })
    return out


@torch.no_grad()
def compute_clap_embs(all_items: List[Dict[str, Any]], device: str = "cuda:0", bs: int = 64) -> List[Dict[str, np.ndarray]]:
    proc = ClapProcessor.from_pretrained(str(CLAP_DIR))
    mdl = ClapModel.from_pretrained(str(CLAP_DIR)).to(device).eval()

    keys, waves = [], []
    for idx, it in enumerate(all_items):
        for k, w in it.get("clips", {}).items():
            keys.append((idx, k))
            waves.append(w)

    embs_chunks = []
    for i in range(0, len(waves), bs):
        inp = proc(audio=waves[i : i + bs], sampling_rate=48000, return_tensors="pt", padding=True).to(device)
        out = mdl.get_audio_features(**inp)
        e = out.pooler_output if hasattr(out, "pooler_output") else out
        e = e / (e.norm(dim=-1, keepdim=True) + 1e-9)
        embs_chunks.append(e.detach().cpu().numpy())
    mat = np.concatenate(embs_chunks, axis=0) if embs_chunks else np.zeros((0, 512), dtype=np.float32)

    by_idx = [{} for _ in range(len(all_items))]
    for (idx, k), v in zip(keys, mat):
        by_idx[idx][k] = v

    del mdl
    torch.cuda.empty_cache()
    return by_idx


def _m(vals: List[float]) -> Optional[float]:
    return round(float(np.mean(vals)), 4) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(ROOT / "dataset/v6_sp_dsl"))
    ap.add_argument("--models", nargs="+", required=True, help="Pairs like v6_ours=/path/to/preds.jsonl v6_nocot=...")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    t0 = time.time()
    raw_dir = Path(args.raw_dir)
    st_rows = [json.loads(l) for l in (raw_dir / "test_single_turn.jsonl").open(encoding="utf-8") if l.strip()]
    mt_rows = [json.loads(l) for l in (raw_dir / "test_multi_turn.jsonl").open(encoding="utf-8") if l.strip()]

    # Load model predictions
    model_names = []
    preds_by_model: Dict[str, Dict[str, Optional[Dict[str, Any]]]] = {}
    for spec in args.models:
        mname, ppath = spec.split("=", 1)
        model_names.append(mname)
        pmap = {}
        for l in Path(ppath).open(encoding="utf-8"):
            if not l.strip():
                continue
            r = json.loads(l)
            raw_out = r.get("raw_output", "")
            b, _ = sp_dsl.extract_board_from_text(raw_out) if raw_out else (None, "empty")
            pmap[r["id"]] = b
        preds_by_model[mname] = pmap

    # Build full probe registry (Generic + Style-Matched + Full OOD Panel + Any External Public DI)
    g_ext, b_ext = discover_public_ood_probes()
    guitar_panel = list(GUITAR_OOD_PANEL) + g_ext
    bass_panel = list(BASS_OOD_PANEL) + b_ext

    probe_paths: Dict[str, str] = {
        "generic_strat":  str(DI_DIR / "Composite_probe_strat.wav"),
        "generic_gibson": str(DI_DIR / "Composite_probe_gibson.wav"),
        "generic_bass":   str(DI_DIR / "Composite_probe_bass.wav"),
    }
    file_to_key = {}
    for k, p in guitar_panel + bass_panel:
        probe_paths[k] = str(p)
        file_to_key[p.name] = k

    print(f"Loaded probe bank: {len(guitar_panel)} guitar OOD probes ({len(g_ext)} external public) + {len(bass_panel)} bass OOD probes ({len(b_ext)} external public)", flush=True)

    # Build ST jobs
    st_jobs = []
    for r in st_rows:
        sid = r["sample_id"]
        st = r["style_bucket"]
        is_bass = ("bass" in r["instrument_family"].lower()) or st.startswith("bass")
        gen_k = "generic_bass" if is_bass else ("generic_gibson" if st in ("guitar_high_gain", "guitar_fuzz") else "generic_strat")
        sm_k = file_to_key[STYLE_MATCHED_DI[st]]
        panel_keys = [k for k, _ in (bass_panel if is_bass else guitar_panel)]
        probes = [gen_k] + panel_keys
        st_jobs.append({
            "id": sid, "style_bucket": st, "is_bass": is_bass,
            "gt_board": r["target_pedalboard_json"],
            "model_boards": {m: preds_by_model[m].get(sid) for m in model_names},
            "generic_probe": gen_k, "style_matched_probe": sm_k, "probes": probes,
        })

    # Build MT jobs (evaluated on Style-Matched OOD real performance probe!)
    mt_jobs = []
    for r in mt_rows:
        pid = r["pair_id"]
        st = r["style_bucket"]
        sm_k = file_to_key[STYLE_MATCHED_DI[st]]
        mt_jobs.append({
            "id": pid, "edit_tier": r.get("edit_tier", ""), "style_bucket": st,
            "user_followup": r["user_followup"],
            "prev_board": r["prev_pedalboard_json"], "gt_board": r["updated_pedalboard_json"],
            "model_boards": {m: preds_by_model[m].get(pid) for m in model_names},
            "style_matched_probe": sm_k,
        })

    print(f"[1/2] Rendering {len(st_jobs)} ST x multi-probe + {len(mt_jobs)} MT x style-matched OOD probe ({args.workers} CPU workers)...", flush=True)
    st_res, mt_res = [], []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(probe_paths,)) as ex:
        for b in ex.map(_eval_st_batch, [st_jobs[i :: args.workers] for i in range(args.workers)]):
            st_res.extend(b)
        for b in ex.map(_eval_mt_batch, [mt_jobs[i :: args.workers] for i in range(args.workers)]):
            mt_res.extend(b)

    print(f"[2/2] Computing LAION CLAP across all rendered probe clips on {args.device}...", flush=True)
    st_embs = compute_clap_embs(st_res, device=args.device)
    mt_embs = compute_clap_embs(mt_res, device=args.device)

    # Aggregate ST report per model
    st_report = {}
    for mname in model_names:
        gen_phi, gen_clap = [], []
        sm_phi, sm_clap = [], []
        marg_phi, marg_clap, cross_probe_std = [], [], []
        per_probe_stats = defaultdict(lambda: {"phi": [], "clap": [], "dry_clap": []})
        per_style_sm = defaultdict(lambda: {"phi": [], "clap": []})

        for rec, em in zip(st_res, st_embs):
            pm = rec["per_model_phi"].get(mname, {})
            gen_k = rec["generic_probe"]
            sm_k = rec["style_matched_probe"]
            ood_keys = [k for k in rec["probes"] if not k.startswith("generic_")]

            if gen_k in pm and f"{mname}::{gen_k}" in em and f"gt::{gen_k}" in em:
                gen_phi.append(pm[gen_k]["phi"])
                gen_clap.append(float(np.dot(em[f"{mname}::{gen_k}"], em[f"gt::{gen_k}"])))

            if sm_k in pm and f"{mname}::{sm_k}" in em and f"gt::{sm_k}" in em:
                c_sm = float(np.dot(em[f"{mname}::{sm_k}"], em[f"gt::{sm_k}"]))
                sm_phi.append(pm[sm_k]["phi"])
                sm_clap.append(c_sm)
                per_style_sm[rec["style_bucket"]]["phi"].append(pm[sm_k]["phi"])
                per_style_sm[rec["style_bucket"]]["clap"].append(c_sm)

            sample_ood_phis, sample_ood_claps = [], []
            for pk in ood_keys:
                if pk in pm and f"{mname}::{pk}" in em and f"gt::{pk}" in em:
                    c_pk = float(np.dot(em[f"{mname}::{pk}"], em[f"gt::{pk}"]))
                    sample_ood_phis.append(pm[pk]["phi"])
                    sample_ood_claps.append(c_pk)
                    per_probe_stats[pk]["phi"].append(pm[pk]["phi"])
                    per_probe_stats[pk]["clap"].append(c_pk)
                    if f"dry::{pk}" in em:
                        per_probe_stats[pk]["dry_clap"].append(float(np.dot(em[f"dry::{pk}"], em[f"gt::{pk}"])))
            if sample_ood_phis:
                marg_phi.append(float(np.mean(sample_ood_phis)))
                marg_clap.append(float(np.mean(sample_ood_claps)))
                if len(sample_ood_claps) >= 2:
                    cross_probe_std.append(float(np.std(sample_ood_claps)))

        st_report[mname] = {
            "in_probe_generic": {"n": len(gen_phi), "mean_phi": _m(gen_phi), "mean_clap": _m(gen_clap)},
            "ood_style_matched": {"n": len(sm_phi), "mean_phi": _m(sm_phi), "mean_clap": _m(sm_clap)},
            "ood_excitation_marginalized": {
                "n": len(marg_phi), "mean_phi": _m(marg_phi), "mean_clap": _m(marg_clap),
                "mean_cross_probe_clap_std": _m(cross_probe_std),
            },
            "by_ood_probe": {
                pk: {"n": len(v["phi"]), "mean_phi": _m(v["phi"]), "mean_clap": _m(v["clap"]), "dry_clap": _m(v["dry_clap"])}
                for pk, v in sorted(per_probe_stats.items())
            },
            "style_matched_by_bucket": {
                st: {"n": len(v["phi"]), "probe": STYLE_MATCHED_DI[st], "mean_phi": _m(v["phi"]), "mean_clap": _m(v["clap"])}
                for st, v in sorted(per_style_sm.items())
            },
        }

    # Aggregate MT Style-Matched OOD report per model
    mt_report = {}
    for mname in model_names:
        phis, impr, dirs, press, claps, clap_cl = [], [], [], [], [], []
        by_tier = defaultdict(lambda: {"impr": [], "clap_cl": [], "pres": []})
        for rec, em in zip(mt_res, mt_embs):
            if mname not in rec["per_model"]:
                continue
            pm = rec["per_model"][mname]
            phis.append(pm["phi_cand"])
            impr.append(1.0 if pm["improved"] else 0.0)
            dirs.append(pm["dir_score"])
            press.append(pm["pres_score"])
            by_tier[rec["edit_tier"]]["impr"].append(1.0 if pm["improved"] else 0.0)
            by_tier[rec["edit_tier"]]["pres"].append(pm["pres_score"])
            if mname in em and "gt" in em and "prev" in em:
                cp = float(np.dot(em[mname], em["gt"]))
                c0 = float(np.dot(em["prev"], em["gt"]))
                claps.append(cp)
                clap_cl.append(1.0 if cp > c0 else 0.0)
                by_tier[rec["edit_tier"]]["clap_cl"].append(1.0 if cp > c0 else 0.0)
        mt_report[mname] = {
            "n": len(phis),
            "mean_phi_cand": _m(phis),
            "closer_to_gt_pct": round(100.0 * float(np.mean(impr)), 2) if impr else None,
            "mean_dir": _m(dirs),
            "mean_pres_pct": round(100.0 * float(np.mean(press)), 2) if press else None,
            "mean_clap": _m(claps),
            "clap_closer_pct": round(100.0 * float(np.mean(clap_cl)), 2) if clap_cl else None,
            "by_edit_tier": {
                t: {
                    "n": len(v["impr"]),
                    "closer_pct": round(100.0 * float(np.mean(v["impr"])), 2),
                    "clap_closer_pct": round(100.0 * float(np.mean(v["clap_cl"])), 2) if v["clap_cl"] else None,
                    "pres_pct": round(100.0 * float(np.mean(v["pres"])), 2),
                }
                for t, v in sorted(by_tier.items())
            },
        }

    report = {
        "calibrated_di_active_rms_dbfs": calib.TARGET_DI_ACTIVE_RMS_DB,
        "output_body_rms_dbfs": calib.TARGET_OUT_BODY_RMS_DB,
        "guitar_ood_probes": [k for k, _ in guitar_panel],
        "bass_ood_probes": [k for k, _ in bass_panel],
        "elapsed_sec": round(time.time() - t0, 1),
        "single_turn_cross_excitation": st_report,
        "multi_turn_style_matched_ood": mt_report,
    }
    Path(args.out_json).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== CROSS-EXCITATION ABLATION SUMMARY ===")
    for mname in model_names:
        s = st_report[mname]
        mt = mt_report[mname]
        print(f"[{mname}] ST generic={s['in_probe_generic']} | style_matched={s['ood_style_matched']} | marginalized={s['ood_excitation_marginalized']}")
        print(f"[{mname}] MT style_matched: closer={mt['closer_to_gt_pct']}% clap_closer={mt['clap_closer_pct']}% pres={mt['mean_pres_pct']}%")


if __name__ == "__main__":
    main()
