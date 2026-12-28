"""Build L3 offline acoustic & CLAP grounding embeddings for Card-Psycho v2 devices.

Renders each device at its calibrated Active Operating Point on Active-RMS -26.0 dBFS DI,
loudness-matches output to -18.0 dBFS Active-Body RMS, and extracts:
  - 512D `larger_clap_music_and_speech` audio embedding (for Stage 2 GearRAG & audio-to-tone retrieval)
  - 11D psychoacoustic vector z_psycho (default & active)
  - 12D normalized acoustic fingerprint

Usage (on GPU server nitze_684):
  python build_l3_clap.py --card-dir out/cards_v2 --device cuda:0
"""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from scipy.signal import resample_poly

ROOT = Path("/data/local/guitar_oia_train")
sys.path.insert(0, str(ROOT / "card_pipeline"))
sys.path.insert(0, str(ROOT / "lv2_env"))
sys.path.insert(0, str(ROOT / "scripts"))

import audio_level_calib as calib
from common import DI_DIR, SR, eng, load_jsonl
from card_gen import make_device, _instrument_for
from psycho_card import AXES

CLAP_DIR = Path("/data/local/models/larger_clap_music_and_speech")


def _active_params_for_clap(card: Dict[str, Any], dev) -> Dict[str, float]:
    """Choose a representative active operating point so default-flat devices (comp/gate/chorus/phaser)
    produce their characteristic audible timbre rather than dry bypass."""
    vp = dev.defaults()
    req = card["static"].get("requires_enable")
    if req:
        vp[req["symbol"]] = float(req["active_value"])
    if card["static"].get("no_effect_default"):
        # For non-EQ default-flat devices (comp/gate/chorus/phaser), pick the richest Pass-2 operating context
        nm_l = card["name"].lower()
        is_eq = card["group"] == "dynamics_eq_filter" and not any(w in nm_l for w in ("comp", "gate"))
        if not is_eq:
            ctxs = [k["probe_context"] for k in card["knobs"] if k.get("probe_context")]
            if ctxs:
                best_ctx = max(ctxs, key=len)
                for ck, cv in best_ctx.items():
                    if ck in vp:
                        vp[ck] = float(cv)
    return vp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--card-dir", default=str(ROOT / "card_pipeline" / "out" / "cards_v2"))
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    t0 = time.time()
    cdir = Path(args.card_dir)
    cards = load_jsonl(cdir / "cards.jsonl")
    profiles = {p["device_id"]: p for p in load_jsonl(cdir / "profiles_psycho.jsonl")}

    # Load calibrated DI probes (-26.0 dBFS Active-RMS)
    dis = {}
    for inst, fn in [("guitar", "Composite_probe_strat.wav"), ("bass", "Composite_probe_bass.wav")]:
        raw_lr, sr, act_sec = eng.load_di_wav(str(DI_DIR / fn), target_peak_db=-8.0, max_sec=3.0, tail_sec=1.0)
        cal_lr = calib.calibrate_di_active_rms(raw_lr, sr=sr, act_sec=act_sec, target_act_rms_db=-26.0)
        dis[inst] = (cal_lr, sr, act_sec)

    # Render all devices
    names: List[str] = []
    device_ids: List[str] = []
    slots: List[str] = []
    groups: List[str] = []
    audios_48k: List[np.ndarray] = []
    z_list: List[List[float]] = []
    ax_keys = list(AXES.keys())
    fp_keys = ["shape_125", "shape_250", "shape_1000", "shape_2000", "shape_4000", "shape_8000",
               "thd_db", "comp_slope", "tail_db", "width", "centroid_log", "crest_db"]
    fp_list: List[List[float]] = []

    for c in cards:
        dev = make_device(c["spec"])
        inst = _instrument_for(dev)
        di_lr, sr, act_sec = dis[inst]
        vp = _active_params_for_clap(c, dev)
        y_lr = dev.render(di_lr, vp)
        y_mono = calib.loudness_norm_body_mono(y_lr, sr=sr, act_sec=act_sec, target_rms_db=-18.0)
        audios_48k.append(y_mono.astype(np.float32))
        names.append(c["name"])
        device_ids.append(c["device_id"])
        prof = profiles[c["device_id"]]
        slots.append(prof.get("slot", ""))
        groups.append(c["group"])
        pv = prof["default_psycho"]
        z_list.append([float(pv.get(k, 0.0)) for k in ax_keys])
        fp_list.append([float(c["fingerprint"].get(k, 0.0)) for k in fp_keys])

    print(f"[L3] rendered {len(cards)} devices in {time.time()-t0:.1f}s; loading CLAP from {CLAP_DIR} ...", flush=True)
    from transformers import ClapModel, ClapProcessor

    proc = ClapProcessor.from_pretrained(str(CLAP_DIR))
    model = ClapModel.from_pretrained(str(CLAP_DIR)).to(args.device).eval()

    # Extract 512D audio embeddings (normalized) in batches of 16
    embs = []
    bs = 16
    with torch.no_grad():
        for i in range(0, len(audios_48k), bs):
            batch = audios_48k[i : i + bs]
            inp = proc(audio=batch, sampling_rate=SR, return_tensors="pt", padding=True)
            inp = {k: v.to(args.device) for k, v in inp.items()}
            out = model.get_audio_features(**inp)
            if hasattr(out, "pooler_output"):
                out = out.pooler_output
            out = torch.nn.functional.normalize(out.float(), dim=-1)
            embs.append(out.cpu().numpy())
    clap_mat = np.concatenate(embs, axis=0).astype(np.float32)

    # Also embed concise text descriptions with CLAP text encoder for sanity check
    z_mat = np.asarray(z_list, dtype=np.float32)
    fp_mat = np.asarray(fp_list, dtype=np.float32)

    np.savez_compressed(
        cdir / "l3_embeddings.npz",
        names=np.array(names),
        device_ids=np.array(device_ids),
        slots=np.array(slots),
        groups=np.array(groups),
        clap_audio=clap_mat,
        z_psycho=z_mat,
        z_keys=np.array(ax_keys),
        fingerprint=fp_mat,
        fp_keys=np.array(fp_keys),
    )
    meta = {
        "n_devices": len(names),
        "clap_model": str(CLAP_DIR),
        "clap_dim": int(clap_mat.shape[1]),
        "z_keys": ax_keys,
        "fp_keys": fp_keys,
        "di_calib_active_rms_db": -26.0,
        "out_norm_body_rms_db": -18.0,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (cdir / "l3_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[L3] saved {cdir / 'l3_embeddings.npz'} shape={clap_mat.shape} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
