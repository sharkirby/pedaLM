#!/usr/bin/env python3
"""Exact 4-Template CLAP-A2T scorer matching `score_mc48_clap.py` for Bridge-rendered MC48 runs.

100% apples-to-apples with `checkpoints/eval_unseen_debiased/mc48_all_clap.json`
(`GRPO_v3.2` 0.4236, `DeepSeek V4.1` 0.4128, `Astra 6.3` 0.4270).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import soundfile as sf
import torch
from transformers import ClapModel, ClapProcessor

ROOT = Path("/data/local/guitar_oia_train")
DI_DIR = ROOT / "dataset/di_bank"
CLAP_DIR = "/data/local/models/larger_clap_music_and_speech"
MC48_PATH = ROOT / "dataset/unseen_benchmarks/musiccaps_guitar_48_test.json"

TEMPLATES = [
    "A studio recording of {desc}.",
    "Solo electric guitar tone: {desc}.",
    "An electric guitar playing with {desc}.",
    "{desc}",
]
DI_MAP = {
    "funk_strat": "Funk_strat.wav",
    "single_strat": "Single_strat.wav",
    "rock_strat": "Rock_strat.wav",
    "gibson_chug": "Gibson_chug.wav",
    "gibson_solo": "Gibson_solo.wav",
    "gibson_jazz": "Gibson_jazz.wav",
}


def load_mono(p: Path) -> np.ndarray:
    y, _ = sf.read(str(p), dtype="float32")
    if y.ndim == 2:
        y = 0.5 * (y[:, 0] + y[:, 1])
    return y[: 48000 * 5]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-json", type=Path, required=True)
    ap.add_argument("--wav-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    proc = ClapProcessor.from_pretrained(CLAP_DIR)
    m = ClapModel.from_pretrained(CLAP_DIR).to(args.device).eval()

    def emb_audio(arrs: List[np.ndarray]) -> torch.Tensor:
        out = []
        for s in range(0, len(arrs), 24):
            inp = {
                k: v.to(args.device)
                for k, v in proc(audio=arrs[s : s + 24], sampling_rate=48000, return_tensors="pt", padding=True).items()
            }
            with torch.no_grad():
                e = m.get_audio_features(**inp)
                if hasattr(e, "pooler_output"):
                    e = e.pooler_output
                out.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu())
        return torch.cat(out, dim=0)

    def emb_text(desc: str) -> torch.Tensor:
        txts = [t.format(desc=desc) for t in TEMPLATES]
        inp = {k: v.to(args.device) for k, v in proc(text=txts, return_tensors="pt", padding=True).items()}
        with torch.no_grad():
            e = m.get_text_features(**inp)
            if hasattr(e, "pooler_output"):
                e = e.pooler_output
            e = torch.nn.functional.normalize(e.float(), dim=-1).cpu()
        return torch.nn.functional.normalize(e.mean(dim=0, keepdim=True), dim=-1)[0]

    mc48_by_id = {x["id"]: x for x in json.loads(MC48_PATH.read_text(encoding="utf-8"))}
    rep = json.loads(args.report_json.read_text(encoding="utf-8"))

    t_cache: Dict[str, torch.Tensor] = {}
    dry_cache: Dict[str, torch.Tensor] = {}
    for k, fn in DI_MAP.items():
        p = DI_DIR / fn
        if p.exists():
            dry_cache[k] = emb_audio([load_mono(p)])[0]

    summary: Dict[str, Any] = {}
    models = rep.get("models", rep)
    for mtag, modes in models.items():
        if not isinstance(modes, dict):
            continue
        for mk in ("MC48_free", "MC48_trie"):
            if mk not in modes:
                continue
            md = modes[mk]
            samps = md.get("samples", [])
            ok_s = []
            for s in samps:
                if not s.get("audio_ok"):
                    continue
                wname = s.get("wav") or f"{mtag}__{mk}__{s['id']}.wav"
                wp = args.wav_dir / Path(wname).name
                if wp.exists():
                    ok_s.append((s, wp))
            if not ok_s:
                continue
            a_embs = emb_audio([load_mono(wp) for _, wp in ok_s])
            sc_w, sc_d = [], []
            for idx, (s, _) in enumerate(ok_s):
                cid = s.get("id", "")
                mc_item = mc48_by_id.get(cid, {})
                ce = s.get("clap_en") or mc_item.get("clap_en", "")
                di_k = s.get("di") or mc_item.get("di_style", "rock_strat")
                if ce not in t_cache:
                    t_cache[ce] = emb_text(ce)
                et = t_cache[ce]
                cw = float((a_embs[idx] @ et).item())
                cd = float((dry_cache[di_k] @ et).item()) if di_k in dry_cache else 0.3387
                sc_w.append(cw)
                sc_d.append(cw - cd)
            key = f"{mtag}__{mk}"
            summary[key] = {
                "n_ok": len(ok_s),
                "n": len(samps),
                "exec_pct": md.get("exec_pct"),
                "bad_param_pct": md.get("bad_param_pct"),
                "uniq_ndsp": md.get("uniq_ndsp"),
                "clap_a2t": round(float(np.mean(sc_w)), 4),
                "delta_clap_a2t": round(float(np.mean(sc_d)), 4),
            }
            print(
                f"  [{key:38s}] Exec={md.get('exec_pct', 0):5.1f}% ({len(ok_s)}/{len(samps)}) | "
                f"BadP={md.get('bad_param_pct', 0):5.2f}% | uniq={md.get('uniq_ndsp', 0):2d} | "
                f"CLAP-A2T={summary[key]['clap_a2t']:.4f} (Δ{summary[key]['delta_clap_a2t']:+.4f})",
                flush=True,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
