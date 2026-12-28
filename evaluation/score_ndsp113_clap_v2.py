#!/usr/bin/env python3
"""Clean MusicCaps-Style Multi-Template CLAP A2T v2 + ΔCLAP Scorer & Judge Correlation Auditor.

Fixes all 4 biases of raw tag-soup `en_clap`:
  1. Zero negation tokens (never writes 'no reverb' / 'no delay'; uses positive acoustic cues
     like 'completely dry close-miked studio sound').
  2. Zero obscure boutique hardware jargon (removes 'klon', 'dumble', 'matchless', '5150', '4x12',
     'djent', replacing with pure perceptual timbre descriptors aligned with AudioCaps/MusicCaps).
  3. 4-template prompt ensembling (averages L2-normalized text embeddings across 4 neutral templates).
  4. Reports net semantic gain `ΔCLAP = CLAP_v2(wet) - CLAP_v2(dry_di)` per case so cross-prompt
     baseline offset (metal ~0.45 vs ambient clean ~0.15) is cancelled out!
  5. Also computes exact per-case & system-level correlation (Spearman/Pearson) against our
     Bidirectional Blind-Ear Audio Judge 1-10 scores!
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import soundfile as sf
import torch
from scipy.stats import pearsonr, spearmanr
from transformers import ClapModel, ClapProcessor

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import auraloss_full as al  # type: ignore
from eval_ndsp113_zeroshot_gpu import build_suite_s_ndsp113_scratch  # type: ignore

CLAP_DIR = "/data/local/models/larger_clap_music_and_speech"

CLEAN_ACOUSTIC_TEXTS: Dict[str, str] = {
    "S_01": "crisp punchy funk rhythm clean electric guitar with tight compression and subtle short room ambience",
    "S_02": "tight aggressive heavy metal palm muted distorted electric guitar rhythm, completely dry close-miked studio sound",
    "S_03": "warm vintage blues electric guitar clean edge of breakup light overdrive with subtle spring reverb",
    "S_04": "80s classic hard rock singing high gain distorted electric guitar lead solo with stereo delay and spacious reverb",
    "S_05": "dreamy spacious 80s clean electric guitar arpeggios with lush stereo chorus modulation and wide ambient reverb",
    "S_06": "warm smooth mellow clean electric guitar with gentle light breakup, soft tape echo delay and subtle plate reverb",
    "S_07": "thick heavy fuzzy psychedelic distorted electric guitar rhythm with analog phaser swirl, completely dry close-miked sound",
    "S_08": "vintage 60s surf blues clean electric guitar with pulsing harmonic tremolo modulation and classic spring reverb",
    "S_09": "smooth singing high gain distorted progressive metal electric guitar lead solo with stereo delay and lush reverb",
    "S_10": "punchy mid-focused british classic rock crunch electric guitar rhythm, tight bass, completely dry direct studio sound",
    "S_11": "funky rhythmic clean electric guitar with expressive auto wah envelope filter and tight compression, completely dry studio sound",
    "S_12": "ethereal atmospheric post-rock clean electric guitar swells with stereo ping pong delay and huge lush ambient reverb",
    "S_13": "warm round mellow clean jazz electric guitar chords with full high headroom and subtle soft room reverb",
    "S_14": "brutal heavy modern metal high gain distorted electric guitar riff with tight low end, completely dry close-miked sound",
    "S_15": "bright chimey jangly british indie pop clean electric guitar strumming with light breakup and shimmering stereo chorus",
    "S_16": "psychedelic ambient spacey electric guitar lead with tape echo delay, swirling chorus and ethereal shimmering reverb",
}

TEMPLATES = [
    "A studio recording of {desc}.",
    "Solo electric guitar tone: {desc}.",
    "An electric guitar playing with {desc}.",
    "{desc}",
]


def _load_lr(p: Path) -> np.ndarray:
    arr, _ = sf.read(str(p), dtype="float32")
    if arr.ndim == 1:
        return np.stack([arr, arr], axis=0)
    return arr.T


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--out-json", type=Path, default=ROOT / "checkpoints/eval_ndsp113_v25compact/ndsp113_clap_v2_all_rounds.json")
    args = ap.parse_args()

    cases_s = build_suite_s_ndsp113_scratch()
    dry_dir = ROOT / "checkpoints/eval_ndsp113/dry_di_wavs"
    lv2_dir = ROOT / "checkpoints/eval_ndsp113/lv2_ref_wavs"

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

    def _text_emb_single(txt: str) -> torch.Tensor:
        with torch.no_grad():
            inp = {k: v.to(args.device) for k, v in proc(text=[txt], return_tensors="pt", padding=True).items()}
            e = clap_m.get_text_features(**inp)
            if hasattr(e, "pooler_output"):
                e = e.pooler_output
            return torch.nn.functional.normalize(e.float(), dim=-1)

    def _text_emb_ensemble(desc: str) -> torch.Tensor:
        txts = [t.format(desc=desc) for t in TEMPLATES]
        with torch.no_grad():
            inp = {k: v.to(args.device) for k, v in proc(text=txts, return_tensors="pt", padding=True).items()}
            e = clap_m.get_text_features(**inp)
            if hasattr(e, "pooler_output"):
                e = e.pooler_output
            e = torch.nn.functional.normalize(e.float(), dim=-1)
            return torch.nn.functional.normalize(e.mean(dim=0, keepdim=True), dim=-1)

    t_old = {c["id"]: _text_emb_single(c["en_clap"]) for c in cases_s}
    t_v2 = {c["id"]: _text_emb_ensemble(CLEAN_ACOUSTIC_TEXTS[c["id"]]) for c in cases_s}

    dry_embs = {c["id"]: _audio_emb(_load_lr(dry_dir / f"{c['di']}.wav")) for c in cases_s}
    dry_old = {cid: float((dry_embs[cid] * t_old[cid]).sum()) for cid in dry_embs}
    dry_v2 = {cid: float((dry_embs[cid] * t_v2[cid]).sum()) for cid in dry_embs}

    lv2_wavs, lv2_embs = {}, {}
    for c in cases_s:
        lp = lv2_dir / f"LV2_Ref__{c['id']}.wav"
        if lp.exists():
            arr = _load_lr(lp)
            lv2_wavs[c["id"]] = arr
            lv2_embs[c["id"]] = _audio_emb(arr)

    # All candidate systems across rounds
    SYSTEMS: List[Tuple[str, Path, str]] = [
        ("Trained_121_LV2_Ref", lv2_dir, "LV2_Ref"),
        ("Astra_6.3__R2", ROOT / "checkpoints/eval_ndsp113_realhw/ndsp_wavs", "Astra_6.3__S_scratch_free"),
        ("DeepSeek_V4.1__R2", ROOT / "checkpoints/eval_ndsp113_realhw/ndsp_wavs", "DeepSeek_V4.1__S_scratch_free"),
        ("V13_GRPO__R2_stripped", ROOT / "checkpoints/eval_ndsp113_realhw/ndsp_wavs", "V13_GRPO__S_scratch_trie"),
        ("V14_GRPO_v2__R2_stripped", ROOT / "checkpoints/eval_ndsp113_realhw/ndsp_wavs", "V14_GRPO_v2__S_scratch_trie"),
        ("V14.1_VarBind__R2_stripped", ROOT / "checkpoints/eval_ndsp113_realhw/ndsp_wavs", "V14.1_VarBind__S_scratch_trie"),
        ("V13_GRPO__R3_v25full", ROOT / "checkpoints/eval_ndsp113_v25full/ndsp_wavs", "V13_GRPO__S_scratch_trie"),
        ("V14_GRPO_v2__R3_v25full", ROOT / "checkpoints/eval_ndsp113_v25full/ndsp_wavs", "V14_GRPO_v2__S_scratch_trie"),
        ("V14.1_VarBind__R3_v25full", ROOT / "checkpoints/eval_ndsp113_v25full/ndsp_wavs", "V14.1_VarBind__S_scratch_trie"),
        ("V13_GRPO__R4_v25compact", ROOT / "checkpoints/eval_ndsp113_v25compact/ndsp_wavs", "V13_GRPO__S_scratch_trie"),
        ("V14_GRPO_v2__R4_v25compact", ROOT / "checkpoints/eval_ndsp113_v25compact/ndsp_wavs", "V14_GRPO_v2__S_scratch_trie"),
        ("V14.1_VarBind__R4_v25compact", ROOT / "checkpoints/eval_ndsp113_v25compact/ndsp_wavs", "V14.1_VarBind__S_scratch_trie"),
    ]

    summary: Dict[str, Any] = {
        "Dry_DI_Baseline": {
            "n": len(cases_s),
            "clap_old": round(float(np.mean(list(dry_old.values()))), 4),
            "clap_v2": round(float(np.mean(list(dry_v2.values()))), 4),
            "delta_clap_v2": 0.0,
        }
    }

    per_sys_case_scores: Dict[str, Dict[str, Tuple[float, float, float]]] = {}
    for label, wdir, pref in SYSTEMS:
        if not wdir.exists():
            continue
        olds, v2s, dv2s, a2as, mrs, mels = [], [], [], [], [], []
        per_case = []
        cmap: Dict[str, Tuple[float, float, float]] = {}
        for c in cases_s:
            cid = c["id"]
            wp = wdir / f"{pref}__{cid}.wav"
            if not wp.exists():
                continue
            arr = _load_lr(wp)
            emb = _audio_emb(arr)
            s_old = float((emb * t_old[cid]).sum())
            s_v2 = float((emb * t_v2[cid]).sum())
            d_v2 = s_v2 - dry_v2[cid]
            olds.append(s_old)
            v2s.append(s_v2)
            dv2s.append(d_v2)
            cmap[cid] = (s_old, s_v2, d_v2)
            s_a2a = s_mr = s_mel = None
            if label != "Trained_121_LV2_Ref" and cid in lv2_embs:
                s_a2a = float((emb * lv2_embs[cid]).sum())
                am = al.evaluate_pair_auraloss(arr, lv2_wavs[cid], sr=48000, align_lufs=True, target_lufs=-18.0, device="cpu")
                s_mr, s_mel = float(am["mr_stft"]), float(am["mel_aw"])
                a2as.append(s_a2a)
                mrs.append(s_mr)
                mels.append(s_mel)
            per_case.append({
                "id": cid,
                "clap_old": round(s_old, 4),
                "clap_v2": round(s_v2, 4),
                "delta_clap_v2": round(d_v2, 4),
                "clap_a2a_vs_lv2": round(s_a2a, 4) if s_a2a is not None else None,
                "mr_stft_vs_lv2": round(s_mr, 3) if s_mr is not None else None,
                "mel_aw_vs_lv2": round(s_mel, 3) if s_mel is not None else None,
            })
        if not v2s:
            continue
        per_sys_case_scores[label] = cmap
        summary[label] = {
            "n": len(v2s),
            "clap_old": round(float(np.mean(olds)), 4),
            "clap_v2": round(float(np.mean(v2s)), 4),
            "delta_clap_v2": round(float(np.mean(dv2s)), 4),
            "clap_a2a_vs_lv2": round(float(np.mean(a2as)), 4) if a2as else None,
            "mr_stft_vs_lv2": round(float(np.mean(mrs)), 3) if mrs else None,
            "mel_aw_vs_lv2": round(float(np.mean(mels)), 3) if mels else None,
            "per_case": per_case,
        }

    # Correlate CLAP_old, CLAP_v2, and ΔCLAP_v2 against Blind-Ear Judge pairwise differences!
    corr_report: Dict[str, Any] = {}
    judge_files = [
        ROOT / "checkpoints/eval_ndsp113_blind_judge/ndsp113_blind_ear_winrates.json",
        ROOT / "checkpoints/eval_ndsp113_blind_judge_r4/ndsp113_blind_ear_winrates_r4.json",
    ]
    TAG_TO_SYS = {
        "V13_NDSP_R2": "V13_GRPO__R2_stripped",
        "V141_NDSP_R2": "V14.1_VarBind__R2_stripped",
        "V141_NDSP_R3": "V14.1_VarBind__R3_v25full",
        "V13_NDSP_R4": "V13_GRPO__R4_v25compact",
        "V14_NDSP_R4": "V14_GRPO_v2__R4_v25compact",
        "V141_NDSP_R4": "V14.1_VarBind__R4_v25compact",
        "Astra63_NDSP": "Astra_6.3__R2",
        "DeepSeek_NDSP": "DeepSeek_V4.1__R2",
        "LV2_Ref": "Trained_121_LV2_Ref",
    }
    diffs_j, diffs_old, diffs_v2 = [], [], []
    agree_old = agree_v2 = n_dec = 0
    for jf in judge_files:
        if not jf.exists():
            continue
        jd = json.loads(jf.read_text(encoding="utf-8"))
        for mname, m in (jd.get("matchups") or {}).items():
            lsys = TAG_TO_SYS.get(m["left"])
            rsys = TAG_TO_SYS.get(m["right"])
            if not (lsys in per_sys_case_scores and rsys in per_sys_case_scores):
                continue
            for c in m["per_case"]:
                if "note" in c:
                    continue
                cid = c["id"]
                if cid not in per_sys_case_scores[lsys] or cid not in per_sys_case_scores[rsys]:
                    continue
                lo = c[f"{m['left']}_overall"]
                ro = c[f"{m['right']}_overall"]
                so_l, sv_l, _ = per_sys_case_scores[lsys][cid]
                so_r, sv_r, _ = per_sys_case_scores[rsys][cid]
                diffs_j.append(lo - ro)
                diffs_old.append(so_l - so_r)
                diffs_v2.append(sv_l - sv_r)
                if c["verdict"] in (m["left"], m["right"]):
                    n_dec += 1
                    sign_j = 1 if c["verdict"] == m["left"] else -1
                    if (so_l - so_r) * sign_j > 0:
                        agree_old += 1
                    if (sv_l - sv_r) * sign_j > 0:
                        agree_v2 += 1

    if len(diffs_j) >= 5:
        corr_report = {
            "n_pairs": len(diffs_j),
            "n_decisive_pairs": n_dec,
            "clap_old_vs_judge_diff": {
                "pearson_r": round(float(pearsonr(diffs_j, diffs_old)[0]), 4),
                "spearman_rho": round(float(spearmanr(diffs_j, diffs_old)[0]), 4),
                "pairwise_agreement_pct": round(100.0 * agree_old / max(1, n_dec), 1),
            },
            "clap_v2_vs_judge_diff": {
                "pearson_r": round(float(pearsonr(diffs_j, diffs_v2)[0]), 4),
                "spearman_rho": round(float(spearmanr(diffs_j, diffs_v2)[0]), 4),
                "pairwise_agreement_pct": round(100.0 * agree_v2 / max(1, n_dec), 1),
            },
        }

    out = {"systems": summary, "judge_correlation": corr_report}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    compact = {k: {kk: vv for kk, vv in v.items() if kk != "per_case"} for k, v in summary.items()}
    print(json.dumps({"systems": compact, "judge_correlation": corr_report}, ensure_ascii=False, indent=2))
    print(f"Saved -> {args.out_json}")


if __name__ == "__main__":
    main()
