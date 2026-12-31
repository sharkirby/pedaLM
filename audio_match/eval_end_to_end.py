#!/usr/bin/env python3
"""End-to-End Evaluation Benchmark for PedaLM-Ear (Audio-to-Rig LALM + Hierarchical Optimizer
+ Multi-Guitar BS-RoFormer-SW Panning Frontend).

Evaluates on strictly held-out `seen140_test_v33` boards (ZERO board overlap with train):
  Regime 1: Paired (Same Probe DI)
      - PedaLM-Ear-0.6B Zero-Opt (Trie-Constrained single pass)
      - PedaLM-Ear-0.6B + Parallel Auraloss CMA-ES (SD-Mel-AW MR-STFT + pre-emp ESR)
  Regime 2: Unpaired Clean (Completely Unseen Guitarist / Riff DI!)
      - PedaLM-Ear-0.6B Zero-Opt
      - PedaLM-Ear-0.6B + Parallel Unpaired CMA-ES (GuitarFXEncoderV2 + ContentInv,
        Oracle-scored on unseen GT DI!)
  Regime 3: Unpaired BS-RoFormer-Degraded (Unseen DI + Separation Artifacts)
      - PedaLM-Ear-0.6B Zero-Opt
      - PedaLM-Ear-0.6B + Parallel Unpaired CMA-ES
  Regime 4 (--run-multi-guitar): Multi-Guitar Full-Mix Stress Test
      - 3 realistic full-mix tracks each containing MULTIPLE guitars
        (Hard-L Rhythm + Hard-R Clean/Crunch + Centered Lead Solo + Drums + Bass)
      - Extracts spatial guitar tracks via BS-RoFormer-SW + STFT Panning Soft-Masking
      - Runs PedaLM-Ear-0.6B + Unpaired Optimizer on each extracted track and reports Oracle fidelity!
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
from transformers import LogitsProcessorList

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "audio_match", ROOT / "lv2_env", ROOT / "evaluation"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_features as af  # type: ignore
import auraloss_full as al  # type: ignore
import lv2_engine_linux as eng  # type: ignore
import sp_dsl  # type: ignore
from sp_dsl_trie import SPDSLTrieIndex  # type: ignore
from train_pedalm_ear import load_pedalm_ear_checkpoint  # type: ignore
from train_fx_encoder import GuitarFXEncoderV2  # type: ignore
from optimize_chain import optimize_board_parallel  # type: ignore
from multi_guitar_frontend import extract_multi_guitar_tracks  # type: ignore

PROFILES_PATH = ROOT / "card_pipeline/out/cards_v3_3_140/profiles_psycho.jsonl"
DEFAULT_DATA_DIR = ROOT / "dataset/audio_match_v1/dataset_v1"
DEFAULT_CKPT_DIR = ROOT / "checkpoints/pedalm_ear_0.6b_v1/best"
DEFAULT_FX_CKPT = ROOT / "checkpoints/guitar_fx_encoder_v2/guitar_fx_encoder_v2_best.pt"
DEFAULT_OUT = ROOT / "checkpoints/pedalm_ear_0.6b_v1/eval_end_to_end_report_v2.json"
CLAP_PATH = "/data/local/models/larger_clap_music_and_speech"

_DSL_BLOCK_RE = re.compile(r"```(?:dsl|sp|chain)?\s*\n(.*?)```", re.S | re.I)


def extract_dsl_text(raw: str) -> str:
    m = _DSL_BLOCK_RE.search(raw or "")
    if m:
        return m.group(1).strip()
    # Fallback: strip <think>...</think>
    cleaned = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S).strip()
    return cleaned.strip("`").strip()


def parse_dsl_to_board(raw_or_dsl: str, engine: eng.LV2LinuxEngine) -> Optional[Dict[str, Any]]:
    if not (raw_or_dsl or "").strip():
        return None
    try:
        board, _ = sp_dsl.extract_board_from_text(raw_or_dsl)
        if board is None:
            board, _ = sp_dsl.parse_sp_dsl(raw_or_dsl)
        if board is None:
            return None
        blks = board.get("blocks") or [n for n in (board.get("nodes") or []) if n.get("kind", "fx") == "fx"]
        if not blks:
            return None
        # Ensure serial `blocks` list is populated for optimizer compatibility
        if not board.get("blocks"):
            board["blocks"] = [{"plugin": n["plugin"], "params": dict(n.get("params") or {})} for n in blks]
        for b in board["blocks"]:
            engine.resolve(b.get("uri") or b["plugin"])
        return board
    except Exception:
        return None


def set_f1(pred_set: set, gt_set: set) -> float:
    if not pred_set and not gt_set:
        return 1.0
    if not pred_set or not gt_set:
        return 0.0
    inter = len(pred_set & gt_set)
    return 2.0 * inter / (len(pred_set) + len(gt_set))


def load_clap(device: torch.device):
    from transformers import ClapModel, ClapProcessor
    proc = ClapProcessor.from_pretrained(CLAP_PATH)
    model = ClapModel.from_pretrained(CLAP_PATH).to(device).eval()

    @torch.no_grad()
    def embed(audio_lr: np.ndarray) -> np.ndarray:
        norm = af.loudness_norm_body_stereo(audio_lr, sr=af.SR, act_sec=af.ACT_SEC, target_rms_db=-18.0)
        mono = 0.5 * (norm[0] + norm[1])
        inp = proc(audio=[mono], sampling_rate=af.SR, return_tensors="pt")
        inp = {k: v.to(device) for k, v in inp.items()}
        out = model.get_audio_features(**inp)
        if not isinstance(out, torch.Tensor):
            out = out.pooler_output
        out = torch.nn.functional.normalize(out.float(), dim=-1)
        return out[0].cpu().numpy()

    return embed


@torch.no_grad()
def fx_cosine(fx_encoder, a_lr: np.ndarray, b_lr: np.ndarray, device: torch.device) -> float:
    ma = torch.from_numpy(af.audio_to_stereo_logmel(a_lr, as_fp16=False)).unsqueeze(0).to(device)
    mb = torch.from_numpy(af.audio_to_stereo_logmel(b_lr, as_fp16=False)).unsqueeze(0).to(device)
    za = fx_encoder(ma)["emb"]
    zb = fx_encoder(mb)["emb"]
    return float((za * zb).sum(dim=-1).item())


def score_oracle_pair(
    pred_board: Dict[str, Any],
    gt_wet_lr: np.ndarray,
    oracle_di_lr: np.ndarray,
    engine: eng.LV2LinuxEngine,
    aura_eval: al.AuralossEvaluator,
    fx_encoder,
    clap_fn,
    device: torch.device,
) -> Dict[str, float]:
    pred_wet = engine.run_serial_chain(pred_board.get("blocks") or [], oracle_di_lr)
    pred_wet = af.loudness_norm_body_stereo(pred_wet, sr=af.SR)
    gt_n = af.loudness_norm_body_stereo(gt_wet_lr, sr=af.SR)

    am = aura_eval.evaluate(pred_wet, gt_n, align_lufs=True)
    _, ac = af.content_invariant_acoustic_loss(pred_wet, gt_n, sr=af.SR)
    fxc = fx_cosine(fx_encoder, pred_wet, gt_n, device)
    clap_c = float(np.dot(clap_fn(pred_wet), clap_fn(gt_n)))
    return {
        "sd_mel_aw": round(float(am["sd_mel_aw_mr_stft"]), 4),
        "mr_stft": round(float(am["mr_stft"]), 4),
        "ltas_mae_db": round(float(ac["ltas_mae_db"]), 3),
        "crest_err_db": round(float(ac["crest_err_db"]), 3),
        "stereo_err": round(float(ac["stereo_err"]), 3),
        "fx_cos": round(fxc, 4),
        "clap_cos": round(clap_c, 4),
    }


def synth_backing_drums_bass(dur_s: float, bpm: float = 120.0, seed: int = 7) -> np.ndarray:
    """Synthesize punchy drum + bass backing to stress-test multi-guitar separation."""
    n = int(round(dur_s * af.SR))
    t = np.arange(n, dtype=np.float32) / af.SR
    beat_s = 60.0 / bpm
    mix = np.zeros((2, n), dtype=np.float32)
    rng = np.random.default_rng(seed)

    # Kick on beats 0, 2; Snare on beats 1, 3; Hi-hat on 8ths
    step_8th = int(round(0.5 * beat_s * af.SR))
    for i, pos in enumerate(range(0, n - 4000, step_8th)):
        sub = i % 8
        # Kick
        if sub in (0, 4, 6):
            kl = min(int(0.18 * af.SR), n - pos)
            tk = np.arange(kl, dtype=np.float32) / af.SR
            f_inst = 48.0 + 95.0 * np.exp(-tk * 28.0)
            k = 0.55 * np.sin(2.0 * np.pi * np.cumsum(f_inst) / af.SR) * np.exp(-tk * 14.0)
            mix[0, pos : pos + kl] += k
            mix[1, pos : pos + kl] += k
        # Snare
        if sub in (2, 6):
            sl = min(int(0.16 * af.SR), n - pos)
            ts = np.arange(sl, dtype=np.float32) / af.SR
            sn = (0.30 * rng.standard_normal(sl) + 0.25 * np.sin(2.0 * np.pi * 190.0 * ts)) * np.exp(-ts * 18.0)
            mix[0, pos : pos + sl] += sn * 0.9
            mix[1, pos : pos + sl] += sn * 1.1
        # Hi-hat
        hl = min(int(0.06 * af.SR), n - pos)
        th = np.arange(hl, dtype=np.float32) / af.SR
        hh = 0.14 * np.diff(rng.standard_normal(hl + 1)) * np.exp(-th * 45.0)
        mix[0, pos : pos + hl] += hh * 1.1
        mix[1, pos : pos + hl] += hh * 0.9

    # Simple sub-bass root pulse (E1 = 41.2 Hz / A1 = 55 Hz)
    bass_f = np.where((t % 4.0) < 2.0, 82.41, 110.0).astype(np.float32)
    bass = 0.22 * np.sin(2.0 * np.pi * np.cumsum(bass_f) / af.SR) + 0.08 * np.sin(4.0 * np.pi * np.cumsum(bass_f) / af.SR)
    mix[0] += bass
    mix[1] += bass
    return af.loudness_norm_body_stereo(mix, sr=af.SR, act_sec=min(dur_s, 3.0), target_rms_db=-19.0)


def run_multi_guitar_stress_test(
    model,
    frozen_fx_encoder,
    tokenizer,
    trie: SPDSLTrieIndex,
    test_metas: List[Dict[str, Any]],
    engine: eng.LV2LinuxEngine,
    aura_eval: al.AuralossEvaluator,
    clap_fn,
    cat_by_name: Dict[str, Dict[str, Any]],
    out_dir: Path,
    device: torch.device,
    opt_evals: int = 64,
    opt_workers: int = 8,
) -> Dict[str, Any]:
    """Create a realistic 8s multi-guitar mix (Hard-L High-Gain Rhythm + Hard-R Clean/Crunch
    + Centered Lead Solo + Drums + Bass), separate via BS-RoFormer-SW + Panning Frontend,
    and tone-match each guitar track end-to-end!"""
    mg_dir = out_dir / "multi_guitar_stress_v2"
    mg_dir.mkdir(parents=True, exist_ok=True)

    # Pick 3 realistic full-rig electric guitar boards (>= 3 blocks with amp/cab!) from held-out test set
    g_items = [
        m for m in test_metas
        if "bass" not in m["instrument"].lower()
        and len(m["board"].get("blocks") or []) >= 3
        and ("amp" in m.get("slots", []) or "cab" in m.get("slots", []))
    ]
    g_sorted = sorted(g_items, key=lambda m: m["profile_probe"]["crest_db"])
    if len(g_sorted) < 3:
        return {"skipped": "fewer than 3 full-rig guitar test boards"}

    board_rhythm_L = g_sorted[0]                       # High-Gain Full Rig (Hard Left)
    board_clean_R = g_sorted[-1]                       # Clean / Ambient Full Rig (Hard Right)
    board_lead_C = g_sorted[len(g_sorted) // 2]        # Crunch Lead Full Rig (Center, enters at t=3.5s)

    di_root = ROOT / "di_bank"
    def load_loop(p: Path, dur_s: float) -> np.ndarray:
        x, sr = sf.read(str(p), always_2d=True, dtype="float32")
        lr = af.ensure_stereo_2xN(x, target_len=None)
        n = int(round(dur_s * af.SR))
        if lr.shape[1] < n:
            lr = np.tile(lr, (1, int(math.ceil(n / lr.shape[1]))))[:, :n]
        else:
            lr = lr[:, :n]
        # Calibrate active RMS to -26 dBFS
        mono = 0.5 * (lr[0] + lr[1])
        rms = float(np.sqrt(np.mean(mono ** 2)) + 1e-12)
        return (lr * ((10.0 ** (-26.0 / 20.0)) / rms)).astype(np.float32)

    dur_s = 8.0
    n_tot = int(round(dur_s * af.SR))
    di_L = load_loop(di_root / "Gibson_chug.wav", dur_s)
    di_R = load_loop(di_root / "Funk_strat.wav", dur_s)
    di_C = load_loop(di_root / "Gibson_rock_solo.wav", dur_s)

    wet_L = af.loudness_norm_body_stereo(engine.run_serial_chain(board_rhythm_L["board"]["blocks"], di_L), sr=af.SR, target_rms_db=-18.0)
    wet_R = af.loudness_norm_body_stereo(engine.run_serial_chain(board_clean_R["board"]["blocks"], di_R), sr=af.SR, target_rms_db=-18.0)
    wet_C = af.loudness_norm_body_stereo(engine.run_serial_chain(board_lead_C["board"]["blocks"], di_C), sr=af.SR, target_rms_db=-17.0)

    # Panning: Rhythm L at 90% Left (0..8s), Clean R at 90% Right (0..8s), Lead Solo Center (3.5..8s)
    mono_L = 0.5 * (wet_L[0] + wet_L[1])
    mono_R = 0.5 * (wet_R[0] + wet_R[1])
    mono_C = 0.5 * (wet_C[0] + wet_C[1])
    lead_env = np.zeros(n_tot, dtype=np.float32)
    s_lead = int(3.5 * af.SR)
    lead_env[s_lead:] = 1.0
    lead_env[s_lead : s_lead + 2400] = np.linspace(0.0, 1.0, 2400, dtype=np.float32)

    backing = synth_backing_drums_bass(dur_s, bpm=122.0)
    mix = backing.copy()
    mix[0] += 0.85 * mono_L + 0.15 * mono_R + 0.72 * mono_C * lead_env
    mix[1] += 0.15 * mono_L + 0.85 * mono_R + 0.72 * mono_C * lead_env
    mix = af.loudness_norm_body_stereo(mix, sr=af.SR, act_sec=dur_s, target_rms_db=-14.0)
    mix_path = mg_dir / "multi_guitar_full_mix.wav"
    sf.write(str(mix_path), mix.T, af.SR, subtype="FLOAT")

    print("\n=== REGIME 4: Multi-Guitar Full-Mix Frontend (BS-RoFormer-SW + STFT Panning) ===", flush=True)
    fe_rep = extract_multi_guitar_tracks(mix_path, mg_dir / "frontend", already_separated=False)

    # Match each extracted spatial track -> Oracle score against true isolated guitar track!
    probe_strat, _ = sf.read(str(ROOT / "dataset/audio_match_v1/di_bank_split/guitar_probe/probe_strat.wav"), always_2d=True, dtype="float32")
    probe_gibson, _ = sf.read(str(ROOT / "dataset/audio_match_v1/di_bank_split/guitar_probe/probe_gibson.wav"), always_2d=True, dtype="float32")
    multi_probes_g = [
        af.ensure_stereo_2xN(probe_strat, target_len=af.TOT_SAMPLES),
        af.ensure_stereo_2xN(probe_gibson, target_len=af.TOT_SAMPLES),
    ]

    role_map = [
        ("left_rhythm", board_rhythm_L, di_L[:, :af.TOT_SAMPLES], wet_L[:, :af.TOT_SAMPLES]),
        ("right_rhythm", board_clean_R, di_R[:, :af.TOT_SAMPLES], wet_R[:, :af.TOT_SAMPLES]),
        ("center_lead", board_lead_C, di_C[:, s_lead : s_lead + af.TOT_SAMPLES], wet_C[:, s_lead : s_lead + af.TOT_SAMPLES]),
    ]
    results = {
        "multi_guitar_detected": fe_rep["multi_guitar_detected"],
        "active_spatial_tracks": fe_rep["active_spatial_tracks"],
        "tracks": {},
    }
    for sp_name, gt_meta, gt_di_seg, gt_wet_seg in role_map:
        tr_wav = Path(fe_rep["tracks"][sp_name]["wav_path"])
        x, _ = sf.read(str(tr_wav), always_2d=True, dtype="float32")
        ext_lr = af.ensure_stereo_2xN(x, target_len=af.TOT_SAMPLES)
        mel = torch.from_numpy(af.audio_to_stereo_logmel(ext_lr, as_fp16=False)).unsqueeze(0)

        proc = trie.make_processor(prompt_len=0)
        raw_out = model.generate_dsl(
            mel, tokenizer, instrument="electric guitar",
            logits_processor=LogitsProcessorList([proc]), max_new_tokens=448, temperature=0.0,
        )[0]
        pred_dsl = extract_dsl_text(raw_out)
        pred_board = parse_dsl_to_board(raw_out, engine)

        if pred_board is None:
            results["tracks"][sp_name] = {"executable": False, "gt_id": gt_meta["id"], "raw_out": raw_out[:400]}
            continue

        sc_zero = score_oracle_pair(pred_board, gt_wet_seg, gt_di_seg, engine, aura_eval, frozen_fx_encoder, clap_fn, device)
        opt_res = optimize_board_parallel(
            pred_board, multi_probes_g, ext_lr, mode="unpaired",
            fx_encoder=frozen_fx_encoder, cat_by_name=cat_by_name,
            device=str(device), max_evals=opt_evals, workers=opt_workers,
        )
        sc_opt = score_oracle_pair(opt_res["board"], gt_wet_seg, gt_di_seg, engine, aura_eval, frozen_fx_encoder, clap_fn, device)

        results["tracks"][sp_name] = {
            "executable": True,
            "gt_id": gt_meta["id"],
            "gt_dsl": gt_meta["dsl"],
            "pred_dsl_zero": pred_dsl,
            "frontend_win_s": fe_rep["tracks"][sp_name]["best_window_start_s"],
            "zero_opt_oracle": sc_zero,
            "after_opt_oracle": sc_opt,
            "opt_time_s": opt_res["time_s"],
        }
        print(
            f"  [{sp_name:12s}] gt={gt_meta['id']} | Zero-Opt: LTAS={sc_zero['ltas_mae_db']:.2f}dB FX={sc_zero['fx_cos']:.3f} CLAP={sc_zero['clap_cos']:.3f} "
            f"-> Opt ({opt_res['time_s']:.1f}s): LTAS={sc_opt['ltas_mae_db']:.2f}dB FX={sc_opt['fx_cos']:.3f} CLAP={sc_opt['clap_cos']:.3f}",
            flush=True,
        )
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--ckpt-dir", default=str(DEFAULT_CKPT_DIR))
    ap.add_argument("--fx-ckpt", default=str(DEFAULT_FX_CKPT))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--max-items", type=int, default=119)
    ap.add_argument("--opt-subset", type=int, default=24, help="Number of test items to run full Stage-2 CMA-ES optimization on")
    ap.add_argument("--opt-evals", type=int, default=72)
    ap.add_argument("--opt-workers", type=int, default=8)
    ap.add_argument("--run-multi-guitar", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    data_dir = Path(args.data_dir)
    ckpt_dir = Path(args.ckpt_dir)

    print(f"[Eval] Loading PedaLM-Ear-0.6B from {ckpt_dir} on {device}...", flush=True)
    model, tokenizer = load_pedalm_ear_checkpoint(ckpt_dir, device=device, torch_dtype=torch.bfloat16)

    # Load dedicated FROZEN Stage-1 Contrastive GuitarFXEncoderV2/V3 for Unpaired Optimization & Oracle FX-Cos!
    frozen_fx_encoder = GuitarFXEncoderV2().to(device).eval()
    fx_ck = torch.load(args.fx_ckpt, map_location="cpu", weights_only=False)
    frozen_fx_encoder.load_state_dict(fx_ck["state_dict"], strict=True)
    print(f"[Eval] Loaded frozen contrastive GuitarFXEncoder from {args.fx_ckpt}", flush=True)

    # Load multi-probe DIs for unbiased Unpaired optimization
    di_split_dir = ROOT / "dataset/audio_match_v1/di_bank_split"
    p_strat, _ = sf.read(str(di_split_dir / "guitar_probe/probe_strat.wav"), always_2d=True, dtype="float32")
    p_gib, _ = sf.read(str(di_split_dir / "guitar_probe/probe_gibson.wav"), always_2d=True, dtype="float32")
    p_bass, _ = sf.read(str(di_split_dir / "bass_probe/probe_bass.wav"), always_2d=True, dtype="float32")
    multi_probes_guitar = [af.ensure_stereo_2xN(p_strat), af.ensure_stereo_2xN(p_gib)]
    multi_probes_bass = [af.ensure_stereo_2xN(p_bass)]

    profiles = [json.loads(l) for l in PROFILES_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    cat_by_name = {str(p["name"]): p for p in profiles}
    trie = SPDSLTrieIndex.from_catalog(tokenizer, profiles, constrain_params=True)
    engine = eng.LV2LinuxEngine(sample_rate=af.SR, force_rebuild=False)
    aura_eval = al.AuralossEvaluator(sr=af.SR, device=str(device))
    clap_fn = load_clap(device)

    test_metas = [json.loads(l) for l in (data_dir / "test_meta.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    test_metas = test_metas[: args.max_items]
    mels_probe = np.load(str(data_dir / "test_probe.npy"))
    mels_unseen = np.load(str(data_dir / "test_unseen.npy"))
    mels_sepdeg = np.load(str(data_dir / "test_sepdeg.npy"))

    def eval_regime(
        regime_name: str,
        mel_arr: np.ndarray,
        target_wav_name: str,
        oracle_di_name: str,
        opt_mode: str,
    ) -> Dict[str, Any]:
        print(f"\n=== {regime_name} (n={len(test_metas)}, opt_subset={args.opt_subset}) ===", flush=True)
        rows = []
        opt_indices = set(np.linspace(0, len(test_metas) - 1, min(args.opt_subset, len(test_metas)), dtype=int).tolist())

        for i, m in enumerate(test_metas):
            wdir = Path(m["wav_dir"])
            gt_wet, _ = sf.read(str(wdir / target_wav_name), always_2d=True, dtype="float32")
            gt_wet_lr = af.ensure_stereo_2xN(gt_wet, target_len=af.TOT_SAMPLES)
            oracle_di, _ = sf.read(str(wdir / oracle_di_name), always_2d=True, dtype="float32")
            oracle_di_lr = af.ensure_stereo_2xN(oracle_di, target_len=af.TOT_SAMPLES)
            probe_di, _ = sf.read(str(wdir / "probe_di.wav"), always_2d=True, dtype="float32")
            probe_di_lr = af.ensure_stereo_2xN(probe_di, target_len=af.TOT_SAMPLES)

            # For unpaired regimes, oracle target is clean unseen wet rendered from GT board on unseen_di
            gt_clean_wet, _ = sf.read(str(wdir / ("target_paired_probe.wav" if opt_mode == "paired" else "target_unseen_clean.wav")), always_2d=True, dtype="float32")
            gt_clean_lr = af.ensure_stereo_2xN(gt_clean_wet, target_len=af.TOT_SAMPLES)

            t_gen = time.time()
            mel_t = torch.from_numpy(np.array(mel_arr[m["idx"]], dtype=np.float32)).unsqueeze(0)
            proc = trie.make_processor(prompt_len=0)
            raw = model.generate_dsl(
                mel_t, tokenizer, instrument=m["instrument"],
                logits_processor=LogitsProcessorList([proc]), max_new_tokens=448, temperature=0.0,
            )[0]
            gen_ms = (time.time() - t_gen) * 1000.0
            pred_dsl = extract_dsl_text(raw)
            pred_board = parse_dsl_to_board(raw, engine)

            rec: Dict[str, Any] = {
                "id": m["id"],
                "instrument": m["instrument"],
                "gen_ms": round(gen_ms, 1),
                "executable": pred_board is not None,
                "pred_dsl": pred_dsl,
                "gt_dsl": m["dsl"],
            }
            if pred_board is not None:
                gt_plugins = {b["plugin"] for b in m["board"]["blocks"]}
                pred_plugins = {b["plugin"] for b in pred_board["blocks"]}
                gt_slots = set(m["slots"])
                pred_slots = {str(cat_by_name.get(p, {}).get("slot", "")) for p in pred_plugins} - {""}
                rec["plugin_f1"] = round(set_f1(pred_plugins, gt_plugins), 4)
                rec["slot_f1"] = round(set_f1(pred_slots, gt_slots), 4)
                rec["zero_opt"] = score_oracle_pair(pred_board, gt_clean_lr, oracle_di_lr, engine, aura_eval, frozen_fx_encoder, clap_fn, device)

                if i in opt_indices:
                    if opt_mode == "paired":
                        opt_di = probe_di_lr
                    else:
                        opt_di = multi_probes_bass if "bass" in m["instrument"].lower() else multi_probes_guitar
                    opt_res = optimize_board_parallel(
                        pred_board, opt_di, gt_wet_lr, mode=opt_mode,
                        fx_encoder=frozen_fx_encoder, cat_by_name=cat_by_name,
                        device=str(device), max_evals=args.opt_evals, workers=args.opt_workers,
                    )
                    rec["after_opt"] = score_oracle_pair(opt_res["board"], gt_clean_lr, oracle_di_lr, engine, aura_eval, frozen_fx_encoder, clap_fn, device)
                    rec["opt_time_s"] = opt_res["time_s"]
                    rec["opt_evals"] = opt_res["evals"]
            rows.append(rec)

        exec_rows = [r for r in rows if r["executable"]]
        opt_rows = [r for r in exec_rows if "after_opt" in r]

        def avg(rs, path):
            vals = []
            for r in rs:
                cur = r
                for k in path:
                    cur = cur[k]
                vals.append(float(cur))
            return round(float(np.mean(vals)), 4) if vals else None

        summary = {
            "n_total": len(rows),
            "exec_rate_pct": round(100.0 * len(exec_rows) / max(len(rows), 1), 2),
            "avg_gen_ms": avg(rows, ["gen_ms"]),
            "zero_opt_all": {
                "slot_f1": avg(exec_rows, ["slot_f1"]),
                "plugin_f1": avg(exec_rows, ["plugin_f1"]),
                "sd_mel_aw": avg(exec_rows, ["zero_opt", "sd_mel_aw"]),
                "mr_stft": avg(exec_rows, ["zero_opt", "mr_stft"]),
                "ltas_mae_db": avg(exec_rows, ["zero_opt", "ltas_mae_db"]),
                "fx_cos": avg(exec_rows, ["zero_opt", "fx_cos"]),
                "clap_cos": avg(exec_rows, ["zero_opt", "clap_cos"]),
            },
            "opt_subset_before": {
                "n": len(opt_rows),
                "sd_mel_aw": avg(opt_rows, ["zero_opt", "sd_mel_aw"]),
                "mr_stft": avg(opt_rows, ["zero_opt", "mr_stft"]),
                "ltas_mae_db": avg(opt_rows, ["zero_opt", "ltas_mae_db"]),
                "fx_cos": avg(opt_rows, ["zero_opt", "fx_cos"]),
                "clap_cos": avg(opt_rows, ["zero_opt", "clap_cos"]),
            },
            "opt_subset_after": {
                "n": len(opt_rows),
                "avg_opt_time_s": avg(opt_rows, ["opt_time_s"]),
                "sd_mel_aw": avg(opt_rows, ["after_opt", "sd_mel_aw"]),
                "mr_stft": avg(opt_rows, ["after_opt", "mr_stft"]),
                "ltas_mae_db": avg(opt_rows, ["after_opt", "ltas_mae_db"]),
                "fx_cos": avg(opt_rows, ["after_opt", "fx_cos"]),
                "clap_cos": avg(opt_rows, ["after_opt", "clap_cos"]),
            },
        }
        print(json.dumps(summary, indent=2), flush=True)
        return {"summary": summary, "rows": rows}

    report: Dict[str, Any] = {"ckpt": str(ckpt_dir), "data_dir": str(data_dir)}
    report["regime1_paired_probe"] = eval_regime(
        "REGIME 1: Paired Same-DI (Auraloss Opt)", mels_probe,
        target_wav_name="target_paired_probe.wav", oracle_di_name="probe_di.wav", opt_mode="paired",
    )
    report["regime2_unpaired_unseen_clean"] = eval_regime(
        "REGIME 2: Unpaired Unseen-DI Clean (FX-Enc+ContentInv Opt)", mels_unseen,
        target_wav_name="target_unseen_clean.wav", oracle_di_name="unseen_di.wav", opt_mode="unpaired",
    )
    report["regime3_unpaired_unseen_sepdeg"] = eval_regime(
        "REGIME 3: Unpaired Unseen-DI BS-RoFormer-Degraded (FX-Enc+ContentInv Opt)", mels_sepdeg,
        target_wav_name="target_unseen_sepdeg.wav", oracle_di_name="unseen_di.wav", opt_mode="unpaired",
    )

    if args.run_multi_guitar:
        report["regime4_multi_guitar_mix"] = run_multi_guitar_stress_test(
            model, frozen_fx_encoder, tokenizer, trie, test_metas, engine, aura_eval, clap_fn,
            cat_by_name, Path(args.out).parent, device,
            opt_evals=args.opt_evals, opt_workers=args.opt_workers,
        )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nALL END-TO-END EVALUATIONS SAVED -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
