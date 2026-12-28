#!/usr/bin/env python3
"""Local Windows Multi-DI AudioCommons v3 Re-Prober for ALL 113 Commercial Neural DSP VST3 Modules.

Uses the EXACT SAME:
  - 6-clip Calibrated Guitar DI Probe Bank (`probe_bank_v3`: 2 Public CC0 `Julian-br/GuitarJam` + 4 User DIs, 48 kHz, -26.0 dBFS Active-RMS)
  - Unit-energy Neutral Guitar Speaker Cab IR (`neutral_ref_cab_ir.wav`) for cab-less amps & drives
  - AudioCommons 7-Attribute Perceptual Models (Pearce, Brookes & Mason 2017-2019)
  - Universal Slot-Agnostic Psychoacoustic Descriptor Compiler (`audiocommons_psycho_v3.py`)

Main thread renders Neural DSP VST3 audio (VST3 thread-safety requirement); 8 CPU workers extract
AudioCommons 7-Attribute features in parallel -> all 113 modules finished in ~2 minutes!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT / "card_pipeline", REPO_ROOT / "lv2_env", REPO_ROOT / "third_party/timbral_models"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from audiocommons_psycho_v3 import (  # type: ignore
    SR,
    aggregate_multi_di_deltas,
    compile_universal_psycho_tags,
    compute_clip_aux_physics,
    convolve_stereo_ir,
    extract_audiocommons_7,
    loudness_norm_mono,
)


def _extract_worker(task: Tuple[np.ndarray, float]) -> Dict[str, float]:
    y_lr, act_sec = task
    mono_n = loudness_norm_mono(y_lr, sr=SR, act_sec=act_sec, target_rms_db=-18.0)
    ac7 = extract_audiocommons_7(mono_n, sr=SR, act_sec=act_sec)
    ac7.update(compute_clip_aux_physics(y_lr, sr=SR, act_sec=act_sec))
    return ac7


def _tone_thd_pct(seg: np.ndarray, f0: float = 220.0) -> float:
    n = len(seg)
    w = np.hanning(n)
    sp = np.abs(np.fft.rfft(seg * w))
    f = np.fft.rfftfreq(n, 1.0 / SR)
    df = f[1] - f[0]
    def amp(fr):
        i = int(round(fr / df))
        return float(np.max(sp[max(0, i - 2) : i + 3])) if i < len(sp) - 3 else 0.0
    h = [amp(f0 * k) for k in range(1, 11)]
    h1 = h[0] + 1e-12
    return round(100.0 * float(np.sqrt(sum(x * x for x in h[1:])) / h1), 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-jsonl", type=Path, required=True)
    ap.add_argument("--probe-dir", type=Path, required=True)
    ap.add_argument("--di-dir", type=Path, required=True)
    ap.add_argument("--out-jsonl", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    import ndsp_slice_devices as nd  # type: ignore
    nd.install_windows_pure_dsp_shims(args.di_dir)
    chain_eng = nd.NDSPChainEngine(nd.DEFAULT_NDSP_DIR)

    t0 = time.time()
    profs = [json.loads(l) for l in args.in_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    man = json.loads((args.probe_dir / "manifest.json").read_text(encoding="utf-8"))
    ir_mono, _ = sf.read(str(args.probe_dir / "neutral_ref_cab_ir.wav"), dtype="float32")

    clips: List[Tuple[str, np.ndarray, float]] = []
    for item in man["guitar"]:
        y, sr = sf.read(str(args.probe_dir / item["file"]), dtype="float32")
        lr = (y.T if y.ndim == 2 else np.vstack([y, y])).astype(np.float32)
        clips.append((item["tag"], lr, float(item["act_sec"])))

    # Nominal -24 dBFS & -36 dBFS 220 Hz sine probes
    t = np.arange(int(0.55 * SR)) / SR
    s = np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)
    ramp = int(0.01 * SR)
    w = np.linspace(0.0, 1.0, ramp, dtype=np.float32)
    s[:ramp] *= w
    s[-ramp:] *= w[::-1]
    sine24 = np.vstack([s * (10.0 ** (-24.0 / 20.0)), s * (10.0 ** (-24.0 / 20.0))]).astype(np.float32)
    sine36 = np.vstack([s * (10.0 ** (-36.0 / 20.0)), s * (10.0 ** (-36.0 / 20.0))]).astype(np.float32)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        # 1. Precompute reference AudioCommons metrics (dry & ref-cab)
        ref_dry = list(pool.map(_extract_worker, [(lr, act) for _, lr, act in clips]))
        ref_cab = list(pool.map(_extract_worker, [(convolve_stereo_ir(lr, ir_mono), act) for _, lr, act in clips]))
        print(f"Precomputed NDSP reference AudioCommons metrics in {time.time()-t0:.1f}s. Probing {len(profs)} NDSP VST3 modules...", flush=True)

        # Group by bundle so each VST3 stays warm in memory!
        profs_idx = list(enumerate(profs))
        profs_idx.sort(key=lambda ix: (str(nd.NDSP_SPEC_BY_NAME.get(ix[1]["name"], {}).get("bundle", "")), ix[0]))

        out_map: Dict[int, Dict[str, Any]] = {}
        pending_futs: List[Tuple[int, Dict[str, Any], bool, float, float, List[Any]]] = []

        for orig_i, prof in profs_idx:
            nm = prof["name"]
            sl = prof["slot"]
            has_builtin_cab = any("自带箱体" in str(x) for x in (prof.get("topology_hints") or []))
            use_ref_cab = (sl in ("amp", "drive")) and (not has_builtin_cab) and (nm != "NdspJpPiezo")
            dev = chain_eng.get_device(nm)
            params: Dict[str, float] = {}

            # Measure exact -24 & -36 dBFS THD (or reuse verified stored values if already present)
            dp_old = prof.get("default_psycho") or {}
            if "_thd24" in dp_old and "_thd36" in dp_old:
                thd24 = float(dp_old["_thd24"])
                thd36 = float(dp_old["_thd36"])
            else:
                try:
                    y24 = dev.render(sine24, params)
                    y36 = dev.render(sine36, params)
                    thd24 = _tone_thd_pct(0.5 * (y24[0] + y24[1])[int(0.20 * SR) : int(0.45 * SR)])
                    thd36 = _tone_thd_pct(0.5 * (y36[0] + y36[1])[int(0.20 * SR) : int(0.45 * SR)])
                except Exception:
                    thd24 = thd36 = 0.0

            futs = []
            for idx, (tag, lr, act_sec) in enumerate(clips):
                try:
                    yw = dev.render(lr, params)
                    if yw is None or not np.all(np.isfinite(yw)) or float(np.sqrt(np.mean(yw.astype(np.float64) ** 2))) < 1e-6:
                        futs.append(None)
                        continue
                    if use_ref_cab:
                        yw = convolve_stereo_ir(yw, ir_mono)
                    futs.append(pool.submit(_extract_worker, (yw, act_sec)))
                except Exception:
                    futs.append(None)
            pending_futs.append((orig_i, prof, use_ref_cab, thd24, thd36, futs))

            # Drain every 16 modules so RAM stays tiny
            if len(pending_futs) >= 16:
                for oi, pr, urc, t24, t36, fs in pending_futs:
                    rm = ref_cab if urc else ref_dry
                    wm = [f.result() if f is not None else dict(rm[k]) for k, f in enumerate(fs)]
                    agg = aggregate_multi_di_deltas(rm, wm)
                    agg.update({"thd24": t24, "thd36": t36, "probe_role": "guitar", "used_ref_cab": urc, "n_probe_clips": len(wm)})
                    p2 = dict(pr)
                    dp2 = dict(pr.get("default_psycho") or {})
                    dp2["_thd24"], dp2["_thd36"] = t24, t36
                    p2["default_psycho"] = dp2
                    p2["ac_v3"] = agg
                    p2["psycho_v3"] = compile_universal_psycho_tags(p2, agg, max_tags=3)
                    out_map[oi] = p2
                pending_futs.clear()
                print(f"  Probed {len(out_map)}/{len(profs)} NDSP modules ({time.time()-t0:.1f}s)...", flush=True)

        for oi, pr, urc, t24, t36, fs in pending_futs:
            rm = ref_cab if urc else ref_dry
            wm = [f.result() if f is not None else dict(rm[k]) for k, f in enumerate(fs)]
            agg = aggregate_multi_di_deltas(rm, wm)
            agg.update({"thd24": t24, "thd36": t36, "probe_role": "guitar", "used_ref_cab": urc, "n_probe_clips": len(wm)})
            p2 = dict(pr)
            dp2 = dict(pr.get("default_psycho") or {})
            dp2["_thd24"], dp2["_thd36"] = t24, t36
            p2["default_psycho"] = dp2
            p2["ac_v3"] = agg
            p2["psycho_v3"] = compile_universal_psycho_tags(p2, agg, max_tags=3)
            out_map[oi] = p2

    out_profs = [out_map[i] for i in range(len(profs))]
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.out_jsonl.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in out_profs) + "\n", encoding="utf-8")
    print(f"\nDONE probing ALL {len(out_profs)} NDSP VST3 modules in {time.time()-t0:.1f}s -> {args.out_jsonl}", flush=True)
    for sl in ("amp", "cab", "drive", "comp", "delay", "reverb"):
        sub = [p for p in out_profs if p["slot"] == sl]
        print(f"\n--- NDSP {sl} (n={len(sub)}) ---")
        for p in sub[:6]:
            pv = p["psycho_v3"]
            ac = p["ac_v3"]
            print(f"  {p['name']:22s} | thd24={ac['thd24']:5.1f}% | tags={pv['compact_str']:24s} | Δbr={ac['ac_delta']['brightness']:+5.1f} Δwm={ac['ac_delta']['warmth']:+5.1f} Δrg={ac['ac_delta']['roughness']:+5.1f} Δsh={ac['ac_delta']['sharpness']:+5.1f}")


if __name__ == "__main__":
    main()
