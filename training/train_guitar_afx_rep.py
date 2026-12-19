"""
Stage 2A: Self-Supervised Cross-DI Guitar/Bass Audio Effects Representation (Guitar-AFx-Rep).
Learns a 256-dim content/guitar-invariant, FX/knob-hyper-sensitive audio embedding on RTX 5090
using real Linux LV2 offline renders across Strat, Gibson, and Bass DIs ($0 API cost!).

Two sub-steps (can run in one command):
  1. --render-pairs : Uses 24 CPU workers + lv2_offline_host.so to precompute mel-spectrogram
                      triplets (Anchor DI1, Positive DI2 same board, Hard-Neg DI1 perturbed board)
                      from V5 train boards (~3-5 min on 32 cores).
  2. --train        : Trains Conv2D ResNet-Lite + Active/Tail Attentive Pooling encoder with
                      Symmetric InfoNCE + Hard-Negative Contrastive Loss (~15-20 min on RTX 5090).
"""

import argparse
import copy
import json
import math
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/data/local/guitar_oia_train/lv2_env")
import lv2_engine_linux as eng

DI_DIR = Path("/data/local/guitar_oia_train/di_bank")
GUITAR_DIS = [
    DI_DIR / "Composite_probe_strat.wav",
    DI_DIR / "Composite_probe_gibson.wav",
    DI_DIR / "Rock_strat.wav",
    DI_DIR / "Funk_strat.wav",
    DI_DIR / "Gibson_chug.wav",
    DI_DIR / "Gibson_jazz.wav",
    DI_DIR / "Gibson_rock_solo.wav",
]
BASS_DIS = [
    DI_DIR / "Composite_probe_bass.wav",
    DI_DIR / "Funky_slap_bass.wav",
    DI_DIR / "fingering_bass.wav",
]


def audio_to_logmel(audio_lr: np.ndarray, sr: int = 48000, n_mels: int = 96, max_frames: int = 384) -> np.ndarray:
    """Loudness-normalized 2-channel (Mid + Side) log-mel spectrogram preserving stereo & tail cues."""
    mid = 0.5 * (audio_lr[0] + audio_lr[1])
    side = 0.5 * (audio_lr[0] - audio_lr[1])
    rms = float(np.sqrt(np.mean(mid ** 2)) + 1e-8)
    mid_n = torch.from_numpy((mid / rms).astype(np.float32)).unsqueeze(0)
    side_n = torch.from_numpy((side / rms).astype(np.float32)).unsqueeze(0)
    mel_tf = torchaudio.transforms.MelSpectrogram(
        sample_rate=sr, n_fft=2048, hop_length=512, n_mels=n_mels, f_min=40.0, f_max=14000.0, power=1.0
    )
    m_mid = torch.log1p(mel_tf(mid_n).squeeze(0))
    m_side = torch.log1p(mel_tf(side_n).squeeze(0))
    feat = torch.stack([m_mid, m_side], dim=0).numpy()  # (2, n_mels, T)
    T = feat.shape[-1]
    if T >= max_frames:
        feat = feat[:, :, :max_frames]
    else:
        feat = np.pad(feat, ((0, 0), (0, 0), (0, max_frames - T)), mode="constant")
    return feat.astype(np.float16)


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.skip = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm2d(c_out)) if (stride != 1 or c_in != c_out) else nn.Identity()

    def forward(self, x):
        h = F.gelu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.gelu(h + self.skip(x))


class GuitarAFxRepEncoder(nn.Module):
    """Lightweight (~4.5M param) Stereo Mid/Side + Active/Tail Split Guitar FX Representation Encoder."""
    def __init__(self, emb_dim: int = 256):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(2, 48, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
        )
        self.stage1 = nn.Sequential(ConvBlock(48, 64, stride=2), ConvBlock(64, 64, stride=1))
        self.stage2 = nn.Sequential(ConvBlock(64, 128, stride=2), ConvBlock(128, 128, stride=1))
        self.stage3 = nn.Sequential(ConvBlock(128, 256, stride=2), ConvBlock(256, 256, stride=1))
        self.stage4 = nn.Sequential(ConvBlock(256, 384, stride=2), ConvBlock(384, 384, stride=1))
        # Pool Active-Body (first 75% frames) + Decay-Tail (last 25% frames) separately with mean+std!
        self.proj = nn.Sequential(
            nn.Linear(384 * 4, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, emb_dim),
        )

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        # mel: (B, 2, 96, 384)
        h = self.stage4(self.stage3(self.stage2(self.stage1(self.stem(mel)))))  # (B, 384, F', T')
        h = h.mean(dim=2)  # average over frequency bins -> (B, 384, T')
        split_t = max(1, int(h.shape[-1] * 0.75))
        h_act = h[:, :, :split_t]
        h_tail = h[:, :, split_t:] if split_t < h.shape[-1] else h
        pooled = torch.cat([
            h_act.mean(dim=-1),
            h_act.std(dim=-1, unbiased=False),
            h_tail.mean(dim=-1),
            h_tail.std(dim=-1, unbiased=False),
        ], dim=-1)
        return F.normalize(self.proj(pooled), dim=-1)


# ---- Parallel CPU LV2 Triplet Generator ----
_WORKER_HOST = None
_WORKER_DIS = {}


def _init_worker():
    global _WORKER_HOST, _WORKER_DIS
    _WORKER_HOST = eng.LV2LinuxEngine(force_rebuild=False)
    for p in GUITAR_DIS + BASS_DIS:
        if p.exists():
            lr, sr, _ = eng.load_di_wav(str(p), max_sec=3.0, tail_sec=1.0)
            _WORKER_DIS[p.name] = (lr, sr)


def _perturb_board_hard_neg(blocks: List[Dict[str, Any]], host: eng.LV2LinuxEngine, rng: random.Random) -> List[Dict[str, Any]]:
    """Create a realistic hard negative by strongly perturbing 1-2 knobs or dropping/adding 1 block."""
    nb = copy.deepcopy(blocks)
    if not nb:
        return nb
    if len(nb) >= 2 and rng.random() < 0.30:
        # Drop a non-amp block (e.g. reverb/drive/mod) for sharp FX-presence discrimination
        idx = rng.randrange(len(nb))
        nb.pop(idx)
        return nb
    # Strongly move 1-2 control knobs away from their actual value
    for _ in range(rng.choice([1, 2])):
        bi = rng.randrange(len(nb))
        try:
            meta = host.resolve(nb[bi].get("uri") or nb[bi]["plugin"])
        except Exception:
            continue
        ctrls = [p for p in meta["ports"] if p["kind"] == eng.PORT_CTRL_IN and p["min"] is not None and p["max"] is not None and p["max"] > p["min"]]
        if not ctrls:
            continue
        p = rng.choice(ctrls)
        cur = float(nb[bi].get("params", {}).get(p["symbol"], p["default"]))
        span = p["max"] - p["min"]
        rel = (cur - p["min"]) / span
        # Push to opposite side of range
        new_rel = rng.uniform(0.75, 0.95) if rel < 0.5 else rng.uniform(0.05, 0.25)
        nb[bi].setdefault("params", {})[p["symbol"]] = round(p["min"] + new_rel * span, 4)
    return nb


def _render_one_triplet(args_tuple):
    idx, board_id, inst, blocks = args_tuple
    rng = random.Random(idx * 9973 + 17)
    pool_names = [p.name for p in (BASS_DIS if "bass" in inst.lower() else GUITAR_DIS) if p.name in _WORKER_DIS]
    if len(pool_names) < 2:
        return None
    di1_name, di2_name = rng.sample(pool_names, 2)
    di1, sr = _WORKER_DIS[di1_name]
    di2, _ = _WORKER_DIS[di2_name]
    try:
        y_anc = _WORKER_HOST.run_serial_chain(blocks, di1)
        y_pos = _WORKER_HOST.run_serial_chain(blocks, di2)
        neg_blocks = _perturb_board_hard_neg(blocks, _WORKER_HOST, rng)
        y_neg = _WORKER_HOST.run_serial_chain(neg_blocks, di1)
        m_anc = eng.compute_guitar_psychoacoustics(y_anc, sr, 3.0)
        m_pos = eng.compute_guitar_psychoacoustics(y_pos, sr, 3.0)
        if not (m_anc["valid"] and m_pos["valid"]):
            return None
        return (
            board_id,
            audio_to_logmel(y_anc, sr),
            audio_to_logmel(y_pos, sr),
            audio_to_logmel(y_neg, sr),
        )
    except Exception:
        return None


class TripletDataset(Dataset):
    def __init__(self, npz_path: Path):
        data = np.load(npz_path)
        self.anc = data["anc"]
        self.pos = data["pos"]
        self.neg = data["neg"]

    def __len__(self):
        return len(self.anc)

    def __getitem__(self, i):
        return (
            torch.from_numpy(self.anc[i].astype(np.float32)),
            torch.from_numpy(self.pos[i].astype(np.float32)),
            torch.from_numpy(self.neg[i].astype(np.float32)),
        )


def contrastive_loss_with_hard_neg(z_anc: torch.Tensor, z_pos: torch.Tensor, z_neg: torch.Tensor, temp: float = 0.07) -> torch.Tensor:
    """Symmetric Cross-DI InfoNCE + explicit Same-DI Hard-Negative separation."""
    B = z_anc.size(0)
    # Candidates for each anchor: all positives in batch + all hard negatives in batch
    cand = torch.cat([z_pos, z_neg], dim=0)  # (2B, D)
    logits_a2p = (z_anc @ cand.T) / temp     # (B, 2B); ground truth index = 0..B-1
    labels = torch.arange(B, device=z_anc.device)
    loss_a = F.cross_entropy(logits_a2p, labels)

    # Reverse direction: pos -> anc (against all anc + hard neg)
    cand_rev = torch.cat([z_anc, z_neg], dim=0)
    logits_p2a = (z_pos @ cand_rev.T) / temp
    loss_p = F.cross_entropy(logits_p2a, labels)

    # Explicit margin ensuring sim(anc, pos_cross_di) > sim(anc, neg_same_di) + 0.15
    sim_pos = (z_anc * z_pos).sum(dim=-1)
    sim_neg = (z_anc * z_neg).sum(dim=-1)
    margin_loss = F.relu(0.15 - (sim_pos - sim_neg)).mean()
    return 0.5 * (loss_a + loss_p) + 0.5 * margin_loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-v5", default="/data/local/guitar_oia_train/dataset/raw_v5")
    ap.add_argument("--work-dir", default="/data/local/guitar_oia_train/checkpoints/guitar_afx_rep")
    ap.add_argument("--render-pairs", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--repeats", type=int, default=2, help="Cross-DI triplet repeats per unique train board")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    args = ap.parse_args()

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    train_npz = work / "afx_triplets_train.npz"
    val_npz = work / "afx_triplets_val.npz"

    if args.render_pairs:
        raw_dir = Path(args.raw_v5)
        for sp, out_npz, reps in [("train", train_npz, args.repeats), ("val", val_npz, 1)]:
            seen = {}
            for l in (raw_dir / f"{sp}_single_turn.jsonl").read_text(encoding="utf-8").splitlines():
                if not l.strip():
                    continue
                r = json.loads(l)
                if r["board_id"] not in seen:
                    seen[r["board_id"]] = (r["instrument_family"], r["target_pedalboard_json"]["blocks"])
            jobs = []
            idx = 0
            for rep in range(reps):
                for bid, (inst, blocks) in seen.items():
                    jobs.append((idx, bid, inst, blocks))
                    idx += 1
            t0 = time.time()
            print(f"Rendering {len(jobs)} Cross-DI triplets for {sp} using {args.workers} CPU workers...", flush=True)
            ancs, poss, negs = [], [], []
            with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
                for res in pool.map(_render_one_triplet, jobs, chunksize=8):
                    if res is not None:
                        ancs.append(res[1])
                        poss.append(res[2])
                        negs.append(res[3])
            np.savez_compressed(out_npz, anc=np.stack(ancs), pos=np.stack(poss), neg=np.stack(negs))
            print(f"Saved {len(ancs)}/{len(jobs)} triplets to {out_npz} in {time.time()-t0:.1f}s", flush=True)

    if args.train:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ds_tr = TripletDataset(train_npz)
        ds_va = TripletDataset(val_npz)
        dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
        dl_va = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

        model = GuitarAFxRepEncoder(emb_dim=256).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        best_acc = 0.0

        for ep in range(1, args.epochs + 1):
            model.train()
            tr_loss = 0.0
            for anc, pos, neg in dl_tr:
                anc, pos, neg = anc.to(device), pos.to(device), neg.to(device)
                opt.zero_grad()
                loss = contrastive_loss_with_hard_neg(model(anc), model(pos), model(neg))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tr_loss += float(loss.item())
            sched.step()

            model.eval()
            hits, tot = 0, 0
            pos_sims, neg_sims = [], []
            with torch.no_grad():
                for anc, pos, neg in dl_va:
                    za, zp, zn = model(anc.to(device)), model(pos.to(device)), model(neg.to(device))
                    sp = (za * zp).sum(dim=-1)
                    sn = (za * zn).sum(dim=-1)
                    hits += int((sp > sn).sum().item())
                    tot += za.size(0)
                    pos_sims.extend(sp.cpu().tolist())
                    neg_sims.extend(sn.cpu().tolist())
            acc = hits / max(tot, 1)
            print(f"[Epoch {ep:02d}/{args.epochs}] loss={tr_loss/max(len(dl_tr),1):.4f} | val_crossDI_vs_hardNeg_acc={100*acc:.1f}% | pos_sim={np.mean(pos_sims):.3f} vs neg_sim={np.mean(neg_sims):.3f}", flush=True)
            if acc >= best_acc:
                best_acc = acc
                torch.save({"state_dict": model.state_dict(), "emb_dim": 256, "val_acc": best_acc}, work / "guitar_afx_rep_best.pt")
        print(f"Best Guitar-AFx-Rep saved (val_acc={100*best_acc:.1f}%) -> {work / 'guitar_afx_rep_best.pt'}")


if __name__ == "__main__":
    main()
