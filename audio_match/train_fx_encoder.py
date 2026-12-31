#!/usr/bin/env python3
"""Stage 1: 48 kHz Stereo Mid/Side Content-Invariant Guitar-FX-Encoder v2.

Serves TWO critical roles in PedaLM-Ear:
  1. Audio Frontend for `PedaLM-Ear-0.6B` LALM: outputs temporal sequence tokens
     `H_seq: (B, 45, 512)` (preserving 4 learned frequency super-bands x 45 time steps)
     + global FX embedding `z_fx: (B, 256)` + 9-slot effect probability vector.
  2. Unpaired Content-Invariant Perceptual Metric for Stage-2 Black-Box Chain Optimization
     (hyper-sensitive to amp/drive/cab/EQ/mod/delay/reverb knobs while invariant to playing
      content & BS-RoFormer-SW separation degradation!).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path("/data/local/guitar_oia_train")
if str(ROOT / "audio_match") not in sys.path:
    sys.path.insert(0, str(ROOT / "audio_match"))

import audio_features as af  # type: ignore

DEFAULT_DATA_DIR = ROOT / "dataset/audio_match_v1/dataset_v1"
DEFAULT_OUT_DIR = ROOT / "checkpoints/guitar_fx_encoder_v2"


class ResBlock2D(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: Tuple[int, int] = (1, 1)):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        if stride != (1, 1) or c_in != c_out:
            self.skip = nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False),
                nn.BatchNorm2d(c_out),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.gelu(h + self.skip(x))


class GuitarFXEncoderV2(nn.Module):
    """48 kHz Stereo (Mid, Side) ResNet-Transformer Guitar FX Encoder (~12M params).

    Input:  `(B, 2, 128, 360)` Stereo Log-Mel
    Output dict:
      - `seq`:         `(B, 45, 512)` frequency-aware temporal token sequence for LALM
      - `emb`:         `(B, 256)` L2-normalized content-invariant global FX embedding
      - `slot_logits`: `(B, 9)` multi-label slot presence logits
      - `reg_pred`:    `(B, 13)` acoustic profile regression prediction
    """

    def __init__(
        self,
        d_model: int = 512,
        emb_dim: int = 256,
        n_slots: int = len(af.SLOT_NAMES),
        n_reg: int = 13,
        n_layers: int = 2,
        n_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.emb_dim = emb_dim
        self.n_slots = n_slots
        self.n_reg = n_reg

        # (B, 2, 128, 360) -> (B, 48, 64, 180)
        self.stem = nn.Sequential(
            nn.Conv2d(2, 48, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
        )
        # -> (B, 64, 32, 90)
        self.stage1 = nn.Sequential(ResBlock2D(48, 64, (2, 2)), ResBlock2D(64, 64))
        # -> (B, 128, 16, 45)
        self.stage2 = nn.Sequential(ResBlock2D(64, 128, (2, 2)), ResBlock2D(128, 128))
        # -> (B, 256, 8, 45) (keep temporal resolution 45!)
        self.stage3 = nn.Sequential(ResBlock2D(128, 256, (2, 1)), ResBlock2D(256, 256))
        # -> (B, 384, 4, 45) (keep 4 distinct frequency super-bands: sub/low, low-mid, high-mid, air!)
        self.stage4 = nn.Sequential(ResBlock2D(256, 384, (2, 1)), ResBlock2D(384, 384))

        # Preserve all 4 frequency super-bands when projecting to temporal tokens!
        self.freq_proj = nn.Sequential(
            nn.Linear(384 * 4, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, 45, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 3,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_enc = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.seq_norm = nn.LayerNorm(d_model)

        # Active (first 35 frames = 3.0s) + Tail (last 10 frames = 0.84s) mean & std pooling -> 4 * d_model
        self.emb_head = nn.Sequential(
            nn.Linear(d_model * 4, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, emb_dim),
        )
        self.slot_head = nn.Linear(d_model * 4, n_slots)
        self.reg_head = nn.Linear(d_model * 4, n_reg)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def forward(self, mel: torch.Tensor) -> Dict[str, torch.Tensor]:
        # mel: (B, 2, 128, 360)
        h = self.stage4(self.stage3(self.stage2(self.stage1(self.stem(mel)))))  # (B, 384, 4, 45)
        B, C, Fb, T = h.shape
        # (B, T, C*Fb)
        h_seq = h.permute(0, 3, 1, 2).reshape(B, T, C * Fb)
        h_seq = self.freq_proj(h_seq)
        if T == self.pos_emb.shape[1]:
            h_seq = h_seq + self.pos_emb
        else:
            pos = F.interpolate(self.pos_emb.transpose(1, 2), size=T, mode="linear", align_corners=False).transpose(1, 2)
            h_seq = h_seq + pos
        h_seq = self.seq_norm(self.temporal_enc(h_seq))  # (B, T, d_model)

        split_t = max(1, min(T - 1, int(round(T * (af.ACT_SEC / af.TOT_SEC)))))
        h_act = h_seq[:, :split_t, :]
        h_tail = h_seq[:, split_t:, :] if split_t < T else h_seq
        pooled = torch.cat(
            [
                h_act.mean(dim=1),
                h_act.std(dim=1, unbiased=False),
                h_tail.mean(dim=1),
                h_tail.std(dim=1, unbiased=False),
            ],
            dim=-1,
        )  # (B, 4 * d_model)

        emb = F.normalize(self.emb_head(pooled), dim=-1)
        slot_logits = self.slot_head(pooled)
        reg_pred = self.reg_head(pooled)
        return {
            "seq": h_seq,
            "emb": emb,
            "slot_logits": slot_logits,
            "reg_pred": reg_pred,
        }


class TripletFXDataset(Dataset):
    def __init__(self, data_dir: Path, split: str, augment: bool = False):
        self.anc = np.load(str(data_dir / f"{split}_anc.npy"), mmap_mode="r")
        self.pos = np.load(str(data_dir / f"{split}_pos.npy"), mmap_mode="r")
        self.neg = np.load(str(data_dir / f"{split}_neg.npy"), mmap_mode="r")
        self.metas = [
            json.loads(l)
            for l in (data_dir / f"{split}_meta.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        assert len(self.metas) == len(self.anc) == len(self.pos) == len(self.neg)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.metas)

    def _aug_mel(self, x: torch.Tensor) -> torch.Tensor:
        if not self.augment:
            return x
        # Gentle loudness/tilt jitter & occasional short time mask (preserves spectral FX identity)
        if random.random() < 0.5:
            scale = random.uniform(0.94, 1.06)
            x = x * scale
        if random.random() < 0.3:
            t0 = random.randint(0, max(0, x.shape[-1] - 24))
            tw = random.randint(6, 20)
            x = x.clone()
            x[:, :, t0 : t0 + tw] *= 0.2
        return x

    def __getitem__(self, i: int):
        m = self.metas[i]
        anc = self._aug_mel(torch.from_numpy(np.array(self.anc[i], dtype=np.float32)))
        pos = self._aug_mel(torch.from_numpy(np.array(self.pos[i], dtype=np.float32)))
        neg = torch.from_numpy(np.array(self.neg[i], dtype=np.float32))
        slots = torch.tensor(m["slot_vec"], dtype=torch.float32)
        reg_anc = torch.tensor(m["profile_anc"]["reg_vec"], dtype=torch.float32)
        reg_pos = torch.tensor(m["profile_pos"]["reg_vec"], dtype=torch.float32)
        return anc, pos, neg, slots, reg_anc, reg_pos


def compute_fx_loss(
    out_anc: Dict[str, torch.Tensor],
    out_pos: Dict[str, torch.Tensor],
    out_neg: Dict[str, torch.Tensor],
    slots: torch.Tensor,
    reg_anc: torch.Tensor,
    reg_pos: torch.Tensor,
    logit_scale: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    za, zp, zn = out_anc["emb"], out_pos["emb"], out_neg["emb"]
    B = za.size(0)
    scale = logit_scale.exp().clamp(min=5.0, max=30.0)
    labels = torch.arange(B, device=za.device)

    # Symmetric Cross-DI InfoNCE with same-DI hard negatives
    logits_a2p = scale * (za @ torch.cat([zp, zn], dim=0).T)
    logits_p2a = scale * (zp @ torch.cat([za, zn], dim=0).T)
    loss_nce = 0.5 * (F.cross_entropy(logits_a2p, labels) + F.cross_entropy(logits_p2a, labels))

    # Explicit margin ensuring Cross-DI same-board > Same-DI perturbed-board
    sim_pos = (za * zp).sum(dim=-1)
    sim_neg = (za * zn).sum(dim=-1)
    loss_margin = F.relu(0.18 - (sim_pos - sim_neg)).mean()

    # Auxiliary slot presence & acoustic regression losses (stabilizes H_seq for LALM!)
    loss_slot = 0.5 * (
        F.binary_cross_entropy_with_logits(out_anc["slot_logits"], slots)
        + F.binary_cross_entropy_with_logits(out_pos["slot_logits"], slots)
    )
    loss_reg = 0.5 * (
        F.smooth_l1_loss(out_anc["reg_pred"], reg_anc)
        + F.smooth_l1_loss(out_pos["reg_pred"], reg_pos)
    )

    total = loss_nce + 0.6 * loss_margin + 0.5 * loss_slot + 0.25 * loss_reg
    return total, {
        "nce": float(loss_nce.item()),
        "margin": float(loss_margin.item()),
        "slot": float(loss_slot.item()),
        "reg": float(loss_reg.item()),
    }


@torch.no_grad()
def evaluate_encoder(model: GuitarFXEncoderV2, dl: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    za_all, zp_all, zn_all = [], [], []
    slot_preds, slot_tgts = [], []
    for anc, pos, neg, slots, _, _ in dl:
        oa = model(anc.to(device))
        op = model(pos.to(device))
        on = model(neg.to(device))
        za_all.append(oa["emb"].cpu())
        zp_all.append(op["emb"].cpu())
        zn_all.append(on["emb"].cpu())
        slot_preds.append((torch.sigmoid(oa["slot_logits"]).cpu() > 0.5).float())
        slot_tgts.append(slots)

    za = torch.cat(za_all, dim=0)
    zp = torch.cat(zp_all, dim=0)
    zn = torch.cat(zn_all, dim=0)
    sp = (za * zp).sum(dim=-1)
    sn = (za * zn).sum(dim=-1)
    tri_acc = float((sp > sn).float().mean().item())

    # Full-gallery cross-DI retrieval accuracy (out of N unseen boards!)
    sim_mat = za @ zp.T  # (N, N)
    ranks = torch.argsort(sim_mat, dim=-1, descending=True)
    gt = torch.arange(len(za)).unsqueeze(1)
    top1 = float((ranks[:, :1] == gt).any(dim=1).float().mean().item())
    top5 = float((ranks[:, :5] == gt).any(dim=1).float().mean().item())

    # Macro slot F1
    P = torch.cat(slot_preds, dim=0)
    Y = torch.cat(slot_tgts, dim=0)
    tp = (P * Y).sum(dim=0)
    fp = (P * (1 - Y)).sum(dim=0)
    fn = ((1 - P) * Y).sum(dim=0)
    f1 = (2 * tp + 1e-6) / (2 * tp + fp + fn + 1e-6)
    active_slots = Y.sum(dim=0) > 0
    macro_f1 = float(f1[active_slots].mean().item()) if active_slots.any() else 0.0

    model.train()
    return {
        "tri_acc": round(100.0 * tri_acc, 2),
        "ret_top1": round(100.0 * top1, 2),
        "ret_top5": round(100.0 * top5, 2),
        "pos_sim": round(float(sp.mean().item()), 4),
        "neg_sim": round(float(sn.mean().item()), 4),
        "slot_f1": round(100.0 * macro_f1, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds_tr = TripletFXDataset(data_dir, "train", augment=True)
    ds_va = TripletFXDataset(data_dir, "val", augment=False)
    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = GuitarFXEncoderV2().to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[GuitarFXEncoderV2] params={n_params:.2f}M | train={len(ds_tr)} | val={len(ds_va)} | device={device}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    total_steps = args.epochs * len(dl_tr)
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_score = -1.0
    history: List[Dict[str, Any]] = []
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        n_b = 0
        for anc, pos, neg, slots, reg_anc, reg_pos in dl_tr:
            anc = anc.to(device, non_blocking=True)
            pos = pos.to(device, non_blocking=True)
            neg = neg.to(device, non_blocking=True)
            slots = slots.to(device, non_blocking=True)
            reg_anc = reg_anc.to(device, non_blocking=True)
            reg_pos = reg_pos.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                oa = model(anc)
                op = model(pos)
                on = model(neg)
                loss, _ = compute_fx_loss(oa, op, on, slots, reg_anc, reg_pos, model.logit_scale)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ep_loss += float(loss.item())
            n_b += 1

        val_m = evaluate_encoder(model, dl_va, device)
        score = 0.45 * val_m["tri_acc"] + 0.35 * val_m["ret_top1"] + 0.20 * val_m["slot_f1"]
        rec = {"epoch": ep, "train_loss": round(ep_loss / max(n_b, 1), 4), **val_m, "score": round(score, 2), "elapsed_s": round(time.time() - t0, 1)}
        history.append(rec)
        print(
            f"[Ep {ep:02d}/{args.epochs}] loss={rec['train_loss']:.4f} | tri_acc={val_m['tri_acc']:.1f}% "
            f"| ret@1={val_m['ret_top1']:.1f}% ret@5={val_m['ret_top5']:.1f}% | slotF1={val_m['slot_f1']:.1f}% "
            f"| pos={val_m['pos_sim']:.3f} vs neg={val_m['neg_sim']:.3f} ({rec['elapsed_s']:.0f}s)",
            flush=True,
        )
        if score > best_score:
            best_score = score
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "config": {
                        "d_model": model.d_model,
                        "emb_dim": model.emb_dim,
                        "n_slots": model.n_slots,
                        "n_reg": model.n_reg,
                    },
                    "val_metrics": val_m,
                    "epoch": ep,
                },
                out_dir / "guitar_fx_encoder_v2_best.pt",
            )

    (out_dir / "train_log.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"\nDONE GuitarFXEncoderV2 -> {out_dir / 'guitar_fx_encoder_v2_best.pt'} (best_score={best_score:.2f})", flush=True)


if __name__ == "__main__":
    main()
