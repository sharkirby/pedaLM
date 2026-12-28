#!/usr/bin/env python3
"""Scores locally rendered 48 kHz Neural DSP 113-device WAVs on `nitze_684` using
`/data/local/models/larger_clap_music_and_speech` (CLAP Audio-to-Text + Audio-to-Audio)
and `auraloss_full` (`MR-STFT`, `Mel-AW`) against Dry DI & Trained Clean-121 LV2 Reference."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import soundfile as sf
import torch
from transformers import ClapModel, ClapProcessor

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import auraloss_full as al  # type: ignore

CLAP_DIR = "/data/local/models/larger_clap_music_and_speech"


def _load_lr(p: Path) -> np.ndarray:
    arr, _ = sf.read(str(p), dtype="float32")
    if arr.ndim == 1:
        return np.stack([arr, arr], axis=0)
    return arr.T


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=Path, default=ROOT / "checkpoints/eval_ndsp113")
    ap.add_argument("--infer-json", type=Path, default=None)
    ap.add_argument("--lv2-dir", type=Path, default=ROOT / "checkpoints/eval_ndsp113/lv2_ref_wavs")
    ap.add_argument("--dry-dir", type=Path, default=None)
    ap.add_argument("--device", default="cuda:1")
    args = ap.parse_args()

    infer_p = args.infer_json or (args.eval_dir / "ndsp113_infer_outputs.json")
    infer = json.loads(infer_p.read_text(encoding="utf-8"))
    cases_s = infer["suite_s_cases"]
    ndsp_dir = args.eval_dir / "ndsp_wavs"
    dry_dir = args.dry_dir or (args.eval_dir / "dry_di_wavs")
    lv2_dir = args.lv2_dir

    proc = ClapProcessor.from_pretrained(CLAP_DIR)
    clap_m = ClapModel.from_pretrained(CLAP_DIR).to(args.device).eval()

    def _audio_emb(arr_lr: np.ndarray) -> torch.Tensor:
        mono = 0.5 * (arr_lr[0] + arr_lr[1])
        with torch.no_grad():
            inp = {k: v.to(args.device) for k, v in proc(audio=[mono], sampling_rate=48000, return_tensors="pt", padding=True).items()}
            e = clap_m.get_audio_features(**inp)
            if hasattr(e, "pooler_output"):
                e = e.pooler_output
            return torch.nn.functional.normalize(e.float(), dim=-1)

    def _text_emb(txt: str) -> torch.Tensor:
        with torch.no_grad():
            inp = {k: v.to(args.device) for k, v in proc(text=[txt], return_tensors="pt", padding=True).items()}
            e = clap_m.get_text_features(**inp)
            if hasattr(e, "pooler_output"):
                e = e.pooler_output
            return torch.nn.functional.normalize(e.float(), dim=-1)

    # Precompute text embeddings, dry DI embeddings, and LV2 ref embeddings
    t_embs = {c["id"]: _text_emb(c["en_clap"]) for c in cases_s}
    dry_embs = {}
    for c in cases_s:
        dp = dry_dir / f"{c['di']}.wav"
        if dp.exists():
            dry_embs[c["id"]] = _audio_emb(_load_lr(dp))

    lv2_wavs, lv2_embs = {}, {}
    for c in cases_s:
        lp = lv2_dir / f"LV2_Ref__{c['id']}.wav"
        if lp.exists():
            arr = _load_lr(lp)
            lv2_wavs[c["id"]] = arr
            lv2_embs[c["id"]] = _audio_emb(arr)

    summary: Dict[str, Any] = {}
    summary["Dry_DI_Baseline"] = {
        "n": len(dry_embs),
        "clap_a2t": round(float(np.mean([float((dry_embs[cid] * t_embs[cid]).sum()) for cid in dry_embs])), 4),
    }
    summary["Trained_121_LV2_Ref"] = {
        "n": len(lv2_embs),
        "clap_a2t": round(float(np.mean([float((lv2_embs[cid] * t_embs[cid]).sum()) for cid in lv2_embs])), 4),
    }

    # Discover every (model, mode) prefix present in ndsp_wavs
    prefixes = sorted({p.stem.rsplit("__S_", 1)[0] for p in ndsp_dir.glob("*__S_*.wav")})
    for pref in prefixes:
        a2ts, a2as, mrs, mels = [], [], [], []
        per_case = []
        for c in cases_s:
            cid = c["id"]
            wp = ndsp_dir / f"{pref}__{cid}.wav"
            if not wp.exists():
                continue
            arr = _load_lr(wp)
            emb = _audio_emb(arr)
            s_a2t = float((emb * t_embs[cid]).sum())
            a2ts.append(s_a2t)
            s_a2a = s_mr = s_mel = None
            if cid in lv2_embs:
                s_a2a = float((emb * lv2_embs[cid]).sum())
                am = al.evaluate_pair_auraloss(arr, lv2_wavs[cid], sr=48000, align_lufs=True, target_lufs=-18.0, device="cpu")
                s_mr, s_mel = float(am["mr_stft"]), float(am["mel_aw"])
                a2as.append(s_a2a)
                mrs.append(s_mr)
                mels.append(s_mel)
            per_case.append({
                "id": cid,
                "clap_a2t": round(s_a2t, 4),
                "clap_a2a_vs_lv2": round(s_a2a, 4) if s_a2a is not None else None,
                "mr_stft_vs_lv2": round(s_mr, 3) if s_mr is not None else None,
                "mel_aw_vs_lv2": round(s_mel, 3) if s_mel is not None else None,
            })
        summary[pref] = {
            "n": len(a2ts),
            "clap_a2t": round(float(np.mean(a2ts)), 4) if a2ts else None,
            "clap_a2a_vs_lv2": round(float(np.mean(a2as)), 4) if a2as else None,
            "mr_stft_vs_lv2": round(float(np.mean(mrs)), 3) if mrs else None,
            "mel_aw_vs_lv2": round(float(np.mean(mels)), 3) if mels else None,
            "per_case": per_case,
        }

    out_p = args.eval_dir / "ndsp113_clap_auraloss_summary.json"
    out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_case"} for k, v in summary.items()}, ensure_ascii=False, indent=2))
    print(f"Saved -> {out_p}")


if __name__ == "__main__":
    main()
