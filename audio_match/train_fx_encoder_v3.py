#!/usr/bin/env python3
"""Stage 1 (v3): Content-Invariant, Smooth-Landscape `GuitarFXEncoderV2` Trainer.

100% DROP-IN COMPATIBLE with `GuitarFXEncoderV2` state_dict, `train_pedalm_ear.py`,
`export_native_ear_assets.py`, and RigBot C++ `PedaLMEarWorker.exe` (`fx_encoder_v2_fp16.onnx`)!

Key Algorithmic Upgrades over `train_fx_encoder.py` (v2):
  1. Multi-View Online Pair Sampling (v0 / v1 clean + v2 degraded/multi-guitar-panned):
       Randomizes `(anc, pos)` views every epoch + rich online Mel augmentations
       (spectral tilt, high-shelf air droop, SpecAugment time/freq masking).
  2. DI-Clustered Batch Sampling (`DIClusteredBatchSampler`):
       Builds each batch of B=96 from only ~10 active DIs so every batch is packed with
       ~8-12 SAME-DI DIFFERENT-BOARD negatives inside InfoNCE — killing DI-shortcut learning!
  3. Continuous Perceptual Margin + Distance Alignment Loss:
       Uses verified same-DI `neg_dist` to scale triplet margin dynamically AND align
       `1 - cos(z_a, z_n)` monotonically with true perceptual distance (smooth ES/CMA-ES landscape!).
  4. Board-Induced Delta Acoustic Regression (`delta_reg = reg(wet) - reg(di)`):
       Stops `reg_head` from pulling DI identity back into the pooled representation!
  5. Training-Only Adversarial DI Classifier with Gradient Reversal Layer (GRL):
       Scrubs residual DI/riff identity out of the 256-d `emb` without adding ANY params
       to exported `GuitarFXEncoderV2`!
  6. Dual Benchmark Evaluation:
       Evaluates every epoch on BOTH `dataset_v2/val` (true filtered hard-negs + multi-guitar)
       AND legacy `dataset_v1/val` (exact apples-to-apples comparison vs v2's 54.9% tri_acc / 61.4% ret@1!).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
from torch.utils.data import DataLoader, Dataset, Sampler

ROOT = Path("/data/local/guitar_oia_train")
if str(ROOT / "audio_match") not in sys.path:
    sys.path.insert(0, str(ROOT / "audio_match"))

import audio_features as af  # type: ignore
from train_fx_encoder import GuitarFXEncoderV2, TripletFXDataset, evaluate_encoder  # type: ignore

DEFAULT_DATA_V2 = ROOT / "dataset/audio_match_v2/dataset_v2"
DEFAULT_DATA_V1 = ROOT / "dataset/audio_match_v1/dataset_v1"
DEFAULT_OUT_DIR = ROOT / "checkpoints/guitar_fx_encoder_v3"


# =============================================================================
# Training-Only Adversarial DI Classifier with Gradient Reversal (GRL)
# =============================================================================
class _GradReverseFn(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float):
        ctx.alpha = float(alpha)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.alpha * grad_output, None


class AdversarialDIClassifier(nn.Module):
    """Training-only head (NOT saved into GuitarFXEncoderV2 state_dict)."""

    def __init__(self, emb_dim: int, n_dis: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, n_dis),
        )

    def forward(self, emb: torch.Tensor, alpha: float) -> torch.Tensor:
        h = _GradReverseFn.apply(emb, alpha)
        return self.net(h)


# =============================================================================
# Multi-View Dataset + DI-Clustered Batch Sampler
# =============================================================================
class MultiViewFXDatasetV2(Dataset):
    def __init__(self, data_dir: Path, split: str, augment: bool = False):
        self.v0 = np.load(str(data_dir / f"{split}_v0.npy"), mmap_mode="r")
        self.v1 = np.load(str(data_dir / f"{split}_v1.npy"), mmap_mode="r")
        self.v2 = np.load(str(data_dir / f"{split}_v2deg.npy"), mmap_mode="r")
        self.neg = np.load(str(data_dir / f"{split}_neg.npy"), mmap_mode="r")
        self.metas = [
            json.loads(l)
            for l in (data_dir / f"{split}_meta.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        assert len(self.metas) == len(self.v0) == len(self.v1) == len(self.v2) == len(self.neg)
        self.augment = augment
        self.split = split

        # Precompute frequency-bin linear ramp for online air-band droop & spectral tilt jitter
        self._freq_ramp = torch.linspace(0.0, 1.0, af.N_MELS, dtype=torch.float32).view(1, af.N_MELS, 1)

    def __len__(self) -> int:
        return len(self.metas)

    def _aug_mel(self, x: torch.Tensor, is_pos: bool = False) -> torch.Tensor:
        if not self.augment:
            return x
        x = x.clone()
        # 1. Mild overall amplitude jitter (keeps relative spectral shape)
        if random.random() < 0.45:
            x = x * random.uniform(0.95, 1.05)
        # 2. Online BS-RoFormer-like upper-mel air droop (above bin ~88 -> ~5 kHz) on pos view
        if is_pos and random.random() < 0.35:
            cut = random.randint(84, 108)
            droop = random.uniform(0.72, 0.94)
            ramp = torch.clamp((torch.arange(af.N_MELS, dtype=torch.float32) - cut) / 14.0, 0.0, 1.0)
            att = (1.0 - (1.0 - droop) * ramp).view(1, af.N_MELS, 1)
            x = x * att
        # 3. Short time mask (prevents memorizing specific riff onset positions)
        if random.random() < 0.35:
            t0 = random.randint(0, max(0, x.shape[-1] - 28))
            tw = random.randint(8, 24)
            x[:, :, t0 : t0 + tw] *= random.uniform(0.15, 0.45)
        # 4. Narrow SpecAugment freq mask (teaches robustness to comb/panning notches!)
        if random.random() < 0.25:
            f0 = random.randint(10, af.N_MELS - 16)
            fw = random.randint(3, 8)
            x[:, f0 : f0 + fw, :] *= random.uniform(0.45, 0.80)
        return x

    def __getitem__(self, i: int):
        m = self.metas[i]
        di_ids = m["di_ids"]
        d_regs = (m["delta_reg_v0"], m["delta_reg_v1"], m["delta_reg_v2"])

        if self.split == "train":
            # Always anchor on v0 so `neg` (rendered on exact di_0) is a TRUE same-DI hard negative!
            # Randomly pick `pos` from {v1 (clean cross-DI), v2 (sep/pan-degraded cross-DI)} 50/50!
            pos_choice = 1 if random.random() < 0.50 else 2
            anc_arr = self.v0[i]
            pos_arr = self.v1[i] if pos_choice == 1 else self.v2[i]
            di_anc, di_pos = int(di_ids[0]), int(di_ids[pos_choice])
            dreg_anc = d_regs[0]
            dreg_pos = d_regs[pos_choice]
        else:
            # Deterministic val: v0 vs v2_deg on odd idx, v0 vs v1 on even idx (tests both clean & pan-deg!)
            pos_choice = 2 if (i % 2 == 1) else 1
            anc_arr = self.v0[i]
            pos_arr = self.v1[i] if pos_choice == 1 else self.v2[i]
            di_anc, di_pos = int(di_ids[0]), int(di_ids[pos_choice])
            dreg_anc = d_regs[0]
            dreg_pos = d_regs[pos_choice]

        anc = self._aug_mel(torch.from_numpy(np.array(anc_arr, dtype=np.float32)), is_pos=False)
        pos = self._aug_mel(torch.from_numpy(np.array(pos_arr, dtype=np.float32)), is_pos=True)
        neg = torch.from_numpy(np.array(self.neg[i], dtype=np.float32))
        if self.augment and random.random() < 0.30:
            neg = neg * random.uniform(0.96, 1.04)

        slots = torch.tensor(m["slot_vec"], dtype=torch.float32)
        dreg_a_t = torch.tensor(dreg_anc, dtype=torch.float32)
        dreg_p_t = torch.tensor(dreg_pos, dtype=torch.float32)
        neg_dist = torch.tensor(float(m["neg_dist"]), dtype=torch.float32)
        return anc, pos, neg, slots, dreg_a_t, dreg_p_t, neg_dist, torch.tensor(di_anc, dtype=torch.long), torch.tensor(di_pos, dtype=torch.long)


class DIClusteredBatchSampler(Sampler[List[int]]):
    """Packs each batch of `batch_size` from only `dis_per_batch` active DIs (~8-12 boards per DI!),
    so standard in-batch InfoNCE naturally contains dense SAME-DI DIFFERENT-BOARD negatives!"""

    def __init__(self, metas: List[Dict[str, Any]], batch_size: int = 96, dis_per_batch: int = 10, seed: int = 42):
        self.batch_size = batch_size
        self.dis_per_batch = dis_per_batch
        self.seed = seed
        self.epoch = 0
        self.by_di: Dict[int, List[int]] = defaultdict(list)
        for idx, m in enumerate(metas):
            self.by_di[int(m["di_ids"][0])].append(idx)
        self.n_samples = len(metas)

    def set_epoch(self, ep: int) -> None:
        self.epoch = ep

    def __len__(self) -> int:
        return self.n_samples // self.batch_size

    def __iter__(self) -> Iterator[List[int]]:
        rng = random.Random(self.seed + self.epoch * 9973)
        buckets: Dict[int, List[int]] = {}
        for di, idxs in self.by_di.items():
            c = list(idxs)
            rng.shuffle(c)
            buckets[di] = c

        active_dis = [di for di, c in buckets.items() if c]
        batches: List[List[int]] = []
        per_di_target = max(2, self.batch_size // self.dis_per_batch)

        while len(active_dis) > 0:
            rng.shuffle(active_dis)
            chosen_dis = active_dis[: self.dis_per_batch]
            batch: List[int] = []
            for di in chosen_dis:
                take = min(per_di_target, len(buckets[di]), self.batch_size - len(batch))
                if take > 0:
                    batch.extend(buckets[di][-take:])
                    del buckets[di][-take:]
            # Fill any remainder from remaining non-empty DIs
            if len(batch) < self.batch_size:
                rem_dis = [di for di in active_dis if buckets[di]]
                rng.shuffle(rem_dis)
                for di in rem_dis:
                    need = self.batch_size - len(batch)
                    if need <= 0:
                        break
                    take = min(need, len(buckets[di]))
                    batch.extend(buckets[di][-take:])
                    del buckets[di][-take:]
            active_dis = [di for di in active_dis if buckets[di]]
            if len(batch) == self.batch_size:
                batches.append(batch)

        rng.shuffle(batches)
        for b in batches:
            yield b


# =============================================================================
# Upgraded V3 Loss Function
# =============================================================================
def compute_fx_loss_v3(
    out_anc: Dict[str, torch.Tensor],
    out_pos: Dict[str, torch.Tensor],
    out_neg: Dict[str, torch.Tensor],
    slots: torch.Tensor,
    dreg_anc: torch.Tensor,
    dreg_pos: torch.Tensor,
    neg_dist: torch.Tensor,
    di_anc: torch.Tensor,
    di_pos: torch.Tensor,
    logit_scale: torch.Tensor,
    di_clf: AdversarialDIClassifier,
    grl_alpha: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    za, zp, zn = out_anc["emb"], out_pos["emb"], out_neg["emb"]
    B = za.size(0)
    scale = logit_scale.exp().clamp(min=6.0, max=35.0)
    labels = torch.arange(B, device=za.device)

    # 1. Symmetric Cross-DI InfoNCE (with DI-clustered batch + explicit same-DI hard negatives!)
    logits_a2p = scale * (za @ torch.cat([zp, zn], dim=0).T)
    logits_p2a = scale * (zp @ torch.cat([za, zn], dim=0).T)
    loss_nce = 0.5 * (F.cross_entropy(logits_a2p, labels) + F.cross_entropy(logits_p2a, labels))

    # 2. Perceptually-Adaptive Continuous Margin: harder/larger audible neg -> larger margin!
    sim_pos = (za * zp).sum(dim=-1)
    sim_neg = (za * zn).sum(dim=-1)
    target_margin = torch.clamp(0.12 + 0.24 * torch.clamp(neg_dist, 0.0, 1.5), min=0.12, max=0.45)
    loss_margin = F.relu(target_margin - (sim_pos - sim_neg)).mean()

    # 3. Monotonic Perceptual Distance Alignment (smooth landscape for CMA-ES / Antithetic ES!)
    # Map neg_dist in [0, 1.5] -> target cosine distance in [0.05, 0.65]
    pred_cos_dist = (1.0 - sim_neg).clamp(0.0, 2.0)
    tgt_cos_dist = 0.65 * (1.0 - torch.exp(-1.1 * neg_dist.clamp(min=0.0)))
    loss_align = F.smooth_l1_loss(pred_cos_dist, tgt_cos_dist, beta=0.05)

    # 4. Multi-label 9-slot BCE (anc + pos)
    loss_slot = 0.5 * (
        F.binary_cross_entropy_with_logits(out_anc["slot_logits"], slots)
        + F.binary_cross_entropy_with_logits(out_pos["slot_logits"], slots)
    )

    # 5. Board-Induced Delta Acoustic Regression (DI-invariant!)
    loss_dreg = 0.5 * (
        F.smooth_l1_loss(out_anc["reg_pred"], dreg_anc)
        + F.smooth_l1_loss(out_pos["reg_pred"], dreg_pos)
    )

    # 6. Adversarial DI Scrubbing via GRL
    di_logits_a = di_clf(za, grl_alpha)
    di_logits_p = di_clf(zp, grl_alpha)
    loss_di_adv = 0.5 * (
        F.cross_entropy(di_logits_a, di_anc) + F.cross_entropy(di_logits_p, di_pos)
    )

    total = (
        loss_nce
        + 0.85 * loss_margin
        + 0.50 * loss_align
        + 0.45 * loss_slot
        + 0.25 * loss_dreg
        + 0.15 * loss_di_adv
    )
    return total, {
        "nce": float(loss_nce.item()),
        "margin": float(loss_margin.item()),
        "align": float(loss_align.item()),
        "slot": float(loss_slot.item()),
        "dreg": float(loss_dreg.item()),
        "di_adv": float(loss_di_adv.item()),
    }


@torch.no_grad()
def evaluate_encoder_v2_val(model: GuitarFXEncoderV2, dl: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    za_all, zp_all, zn_all = [], [], []
    nd_all, slot_preds, slot_tgts = [], [], []
    for anc, pos, neg, slots, _, _, neg_dist, _, _ in dl:
        oa = model(anc.to(device))
        op = model(pos.to(device))
        on = model(neg.to(device))
        za_all.append(oa["emb"].cpu())
        zp_all.append(op["emb"].cpu())
        zn_all.append(on["emb"].cpu())
        nd_all.append(neg_dist)
        slot_preds.append((torch.sigmoid(oa["slot_logits"]).cpu() > 0.5).float())
        slot_tgts.append(slots)

    za = torch.cat(za_all, dim=0)
    zp = torch.cat(zp_all, dim=0)
    zn = torch.cat(zn_all, dim=0)
    nd = torch.cat(nd_all, dim=0).numpy()
    sp = (za * zp).sum(dim=-1)
    sn = (za * zn).sum(dim=-1)
    tri_acc = float((sp > sn).float().mean().item())

    # Spearman-like Pearson corr between (1 - sim_neg) and physical neg_dist
    cd = (1.0 - sn).numpy()
    corr = float(np.corrcoef(cd, nd)[0, 1]) if len(cd) > 2 else 0.0

    sim_mat = za @ zp.T
    ranks = torch.argsort(sim_mat, dim=-1, descending=True)
    gt = torch.arange(len(za)).unsqueeze(1)
    top1 = float((ranks[:, :1] == gt).any(dim=1).float().mean().item())
    top5 = float((ranks[:, :5] == gt).any(dim=1).float().mean().item())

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
        "dist_corr": round(corr, 4),
        "slot_f1": round(100.0 * macro_f1, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-v2", default=str(DEFAULT_DATA_V2))
    ap.add_argument("--data-v1", default=str(DEFAULT_DATA_V1))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--dis-per-batch", type=int, default=10)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_v2 = Path(args.data_v2)
    data_v1 = Path(args.data_v1)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_v2 = json.loads((data_v2 / "dataset_summary.json").read_text(encoding="utf-8"))
    n_dis = int(summary_v2.get("n_dis_total", 200)) + 8

    ds_tr = MultiViewFXDatasetV2(data_v2, "train", augment=True)
    ds_va2 = MultiViewFXDatasetV2(data_v2, "val", augment=False)
    sampler = DIClusteredBatchSampler(ds_tr.metas, batch_size=args.batch_size, dis_per_batch=args.dis_per_batch, seed=args.seed)
    dl_tr = DataLoader(ds_tr, batch_sampler=sampler, num_workers=args.workers, pin_memory=True)
    dl_va2 = DataLoader(ds_va2, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    dl_va1 = None
    if (data_v1 / "val_anc.npy").exists():
        ds_va1 = TripletFXDataset(data_v1, "val", augment=False)
        dl_va1 = DataLoader(ds_va1, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = GuitarFXEncoderV2().to(device)
    di_clf = AdversarialDIClassifier(model.emb_dim, n_dis=n_dis).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"[GuitarFXEncoderV3] params={n_params:.2f}M (100% V2 drop-in!) | "
        f"train={len(ds_tr)} | val_v2={len(ds_va2)} | n_dis={n_dis} | device={device}",
        flush=True,
    )

    opt = torch.optim.AdamW(
        [
            {"params": model.parameters(), "lr": args.lr},
            {"params": di_clf.parameters(), "lr": args.lr * 1.5},
        ],
        weight_decay=1e-2,
    )
    total_steps = args.epochs * len(dl_tr)
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best_score = -1.0
    history: List[Dict[str, Any]] = []
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        sampler.set_epoch(ep)
        # Ramp GRL strength smoothly after encoder forms initial representations
        grl_alpha = 0.0 if ep <= 2 else min(0.18, 0.18 * (ep - 2) / 12.0)

        model.train()
        di_clf.train()
        ep_loss = 0.0
        n_b = 0
        for anc, pos, neg, slots, dreg_a, dreg_p, neg_dist, di_a, di_p in dl_tr:
            anc = anc.to(device, non_blocking=True)
            pos = pos.to(device, non_blocking=True)
            neg = neg.to(device, non_blocking=True)
            slots = slots.to(device, non_blocking=True)
            dreg_a = dreg_a.to(device, non_blocking=True)
            dreg_p = dreg_p.to(device, non_blocking=True)
            neg_dist = neg_dist.to(device, non_blocking=True)
            di_a = di_a.to(device, non_blocking=True)
            di_p = di_p.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                oa = model(anc)
                op = model(pos)
                on = model(neg)
                loss, _ = compute_fx_loss_v3(
                    oa, op, on, slots, dreg_a, dreg_p, neg_dist, di_a, di_p,
                    model.logit_scale, di_clf, grl_alpha,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(di_clf.parameters()), 1.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())
            n_b += 1

        v2_m = evaluate_encoder_v2_val(model, dl_va2, device)
        v1_m = evaluate_encoder(model, dl_va1, device) if dl_va1 is not None else None
        score = 0.45 * v2_m["tri_acc"] + 0.35 * v2_m["ret_top1"] + 0.15 * v2_m["slot_f1"] + 5.0 * max(0.0, v2_m["dist_corr"])
        rec: Dict[str, Any] = {
            "epoch": ep,
            "train_loss": round(ep_loss / max(n_b, 1), 4),
            "grl_alpha": round(grl_alpha, 3),
            "val_v2": v2_m,
            "val_v1_apples": v1_m,
            "score": round(score, 2),
            "elapsed_s": round(time.time() - t0, 1),
        }
        history.append(rec)
        v1_str = (
            f" || v1_val: tri={v1_m['tri_acc']:.1f}% ret@1={v1_m['ret_top1']:.1f}% pos={v1_m['pos_sim']:.3f}/neg={v1_m['neg_sim']:.3f}"
            if v1_m else ""
        )
        print(
            f"[Ep {ep:02d}/{args.epochs}] loss={rec['train_loss']:.4f} | "
            f"v2_val: tri={v2_m['tri_acc']:.1f}% ret@1={v2_m['ret_top1']:.1f}% ret@5={v2_m['ret_top5']:.1f}% "
            f"pos={v2_m['pos_sim']:.3f}/neg={v2_m['neg_sim']:.3f} corr={v2_m['dist_corr']:.3f} slot={v2_m['slot_f1']:.1f}%"
            f"{v1_str} ({rec['elapsed_s']:.0f}s)",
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
                    "val_metrics_v2": v2_m,
                    "val_metrics_v1": v1_m,
                    "epoch": ep,
                    "version": "fx_encoder_v3",
                },
                out_dir / "guitar_fx_encoder_v3_best.pt",
            )

    (out_dir / "train_log.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"\nDONE GuitarFXEncoderV3 -> {out_dir / 'guitar_fx_encoder_v3_best.pt'} (best_score={best_score:.2f})", flush=True)


if __name__ == "__main__":
    main()
