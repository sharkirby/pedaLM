#!/usr/bin/env python3
"""Stage 2 (v2): Train `PedaLM-Ear-0.6B-v2` on 3-View Dataset v2 (Clean + Multi-Guitar Panning).

100% DROP-IN COMPATIBLE with `PedaLMEarModel`, `eval_end_to_end.py`, `export_native_ear_assets.py`,
and RigBot C++ `PedaLMEarWorker.exe`!

Upgrades over v1:
  1. Initialized from upgraded `GuitarFXEncoderV3` (high DI-invariance & smooth perceptual landscape).
  2. Trained on ALL 3 views per board (`v0` clean, `v1` clean, `v2deg` BS-RoFormer + real multi-guitar
     STFT panning soft-masking!) -> ~54,000 audio-to-DSL pairs.
  3. Mild online Mel augmentation (narrow comb/notch masks) to further immunize against separation
     and panning phase artifacts.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "audio_match", ROOT / "lv2_env"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_features as af  # type: ignore
from train_pedalm_ear import (  # type: ignore
    DEFAULT_BASE_LLM,
    SYSTEM_PROMPT,
    PedaLMEarModel,
    eval_val_loss,
    get_digit_token_ids,
    make_collate_fn,
    save_pedalm_ear_checkpoint,
)

DEFAULT_DATA_V2 = ROOT / "dataset/audio_match_v2/dataset_v2"
DEFAULT_FX_V3 = ROOT / "checkpoints/guitar_fx_encoder_v3/guitar_fx_encoder_v3_best.pt"
DEFAULT_OUT_V2 = ROOT / "checkpoints/pedalm_ear_0.6b_v2"


class MultiViewAudioToRigDataset(Dataset):
    """Serves ALL 3 views (`v0`, `v1`, `v2deg`) per board -> 3x audio diversity (~54k pairs!)."""

    def __init__(self, data_dir: Path, split: str, tokenizer, max_suf_len: int = 384, augment: bool = False):
        self.v0 = np.load(str(data_dir / f"{split}_v0.npy"), mmap_mode="r")
        self.v1 = np.load(str(data_dir / f"{split}_v1.npy"), mmap_mode="r")
        self.v2 = np.load(str(data_dir / f"{split}_v2deg.npy"), mmap_mode="r")
        self.metas = [
            json.loads(l)
            for l in (data_dir / f"{split}_meta.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        self.augment = augment
        self.max_suf_len = max_suf_len

        self.items: List[Tuple[int, int, List[int], List[int]]] = []  # (board_idx, view 0/1/2, ids, labels)
        for i, m in enumerate(self.metas):
            inst = m.get("instrument", "electric guitar")
            dsl = m["dsl"].strip()
            for view, cot_key in ((0, "cot_v0"), (1, "cot_v1"), (2, "cot_v2")):
                cot = m[cot_key]
                prompt_suf = (
                    f"<|audio_end|>\nInstrument: {inst}\n"
                    f"Match the target tone into a canonical LV2/AIDA-X SP-DSL pedalboard chain."
                    f"<|im_end|>\n<|im_start|>assistant\n"
                )
                comp = f"<think>\n{cot}\n</think>\n```dsl\n{dsl}\n```<|im_end|>"
                p_ids = tokenizer(prompt_suf, add_special_tokens=False)["input_ids"]
                c_ids = tokenizer(comp, add_special_tokens=False)["input_ids"]
                ids = (p_ids + c_ids)[:max_suf_len]
                lbl = ([-100] * len(p_ids) + c_ids)[:max_suf_len]
                self.items.append((i, view, ids, lbl))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        bi, view, ids, lbl = self.items[idx]
        arr = self.v0[bi] if view == 0 else (self.v1[bi] if view == 1 else self.v2[bi])
        mel = torch.from_numpy(np.array(arr, dtype=np.float32))
        if self.augment:
            if random.random() < 0.40:
                mel = mel * random.uniform(0.95, 1.05)
            if view != 2 and random.random() < 0.20:
                f0 = random.randint(12, af.N_MELS - 14)
                fw = random.randint(2, 6)
                mel = mel.clone()
                mel[:, f0 : f0 + fw, :] *= random.uniform(0.55, 0.85)
        return mel, ids, lbl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_V2))
    ap.add_argument("--fx-ckpt", default=str(DEFAULT_FX_V3))
    ap.add_argument("--base-llm", default=str(DEFAULT_BASE_LLM))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_V2))
    ap.add_argument("--stage1-epochs", type=int, default=1)
    ap.add_argument("--stage2-epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr-stage1", type=float, default=5e-4)
    ap.add_argument("--lr-llm", type=float, default=3.2e-5)
    ap.add_argument("--lr-proj", type=float, default=1.4e-4)
    ap.add_argument("--lr-enc", type=float, default=4.0e-5)
    ap.add_argument("--ntl-weight", type=float, default=0.20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_llm)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)
    digit_tids = get_digit_token_ids(tokenizer).to(device)

    prefix_str = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n<|audio_start|>"
    prefix_ids = tokenizer(prefix_str, add_special_tokens=False, return_tensors="pt")["input_ids"].squeeze(0).to(device)

    ds_tr = MultiViewAudioToRigDataset(data_dir, "train", tokenizer, augment=True)
    ds_va = MultiViewAudioToRigDataset(data_dir, "val", tokenizer, augment=False)
    collate = make_collate_fn(pad_id)
    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True, collate_fn=collate, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate)

    print(
        f"[PedaLM-Ear-0.6B-v2] train_pairs={len(ds_tr)} | val_pairs={len(ds_va)} | "
        f"base_llm={args.base_llm} | fx_ckpt={args.fx_ckpt}",
        flush=True,
    )

    model = PedaLMEarModel(args.base_llm, fx_ckpt_path=args.fx_ckpt, torch_dtype=torch.bfloat16).to(device)
    model.llm.gradient_checkpointing_enable()

    history: List[Dict[str, Any]] = []
    best_val_ce = 1e9
    t0 = time.time()

    def run_stage(stage_name: str, epochs: int, param_groups: List[Dict[str, Any]]):
        nonlocal best_val_ce
        if epochs <= 0:
            return
        opt = torch.optim.AdamW(param_groups, weight_decay=0.01)
        steps_per_ep = max(1, len(dl_tr) // args.grad_accum)
        total_steps = epochs * steps_per_ep
        warmup = max(1, int(0.05 * total_steps))

        def lr_fn(st: int) -> float:
            if st < warmup:
                return float(st + 1) / float(warmup)
            p = (st - warmup) / max(1, total_steps - warmup)
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
        global_step = 0

        for ep in range(1, epochs + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            acc_ce, acc_ntl, n_step = 0.0, 0.0, 0
            for bi, (mel, s_ids, s_msk, s_lbl) in enumerate(dl_tr, start=1):
                mel = mel.to(device, non_blocking=True)
                s_ids = s_ids.to(device, non_blocking=True)
                s_msk = s_msk.to(device, non_blocking=True)
                s_lbl = s_lbl.to(device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    loss, st = model(
                        mel, prefix_ids, s_ids, s_msk, s_lbl,
                        digit_tids=digit_tids, ntl_weight=args.ntl_weight,
                    )
                    loss_scaled = loss / args.grad_accum
                loss_scaled.backward()
                acc_ce += st["ce"]
                acc_ntl += st["ntl"]
                n_step += 1

                if bi % args.grad_accum == 0 or bi == len(dl_tr):
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], 1.0
                    )
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                    global_step += 1
                    if global_step % 200 == 0:
                        print(
                            f"  [{stage_name} Ep {ep}/{epochs} step {global_step}/{total_steps}] "
                            f"ce={acc_ce/n_step:.4f} ntl={acc_ntl/n_step:.4f} ({time.time()-t0:.0f}s)",
                            flush=True,
                        )

            val_m = eval_val_loss(model, dl_va, prefix_ids, digit_tids, device)
            rec = {
                "stage": stage_name,
                "epoch": ep,
                "train_ce": round(acc_ce / max(n_step, 1), 4),
                "train_ntl": round(acc_ntl / max(n_step, 1), 4),
                **val_m,
                "elapsed_s": round(time.time() - t0, 1),
            }
            history.append(rec)
            print(
                f"[{stage_name} Ep {ep}/{epochs}] train_ce={rec['train_ce']:.4f} | "
                f"val_ce={val_m['val_ce']:.4f} val_ntl={val_m['val_ntl']:.4f} ({rec['elapsed_s']:.0f}s)",
                flush=True,
            )
            if val_m["val_ce"] < best_val_ce:
                best_val_ce = val_m["val_ce"]
                save_pedalm_ear_checkpoint(model, tokenizer, out_dir / "best", rec)

    for p in model.llm.parameters():
        p.requires_grad = False
    for p in model.audio_encoder.parameters():
        p.requires_grad = False
    for p in model.projector.parameters():
        p.requires_grad = True
    print("\n=== STAGE 1: Projector Alignment (LLM Frozen) ===", flush=True)
    run_stage("stage1_align", args.stage1_epochs, [{"params": model.projector.parameters(), "lr": args.lr_stage1}])

    for p in model.parameters():
        p.requires_grad = True
    print("\n=== STAGE 2: Joint Multimodal SFT v2 (Encoder + Projector + Qwen3-0.6B) ===", flush=True)
    run_stage(
        "stage2_joint",
        args.stage2_epochs,
        [
            {"params": model.llm.parameters(), "lr": args.lr_llm},
            {"params": model.projector.parameters(), "lr": args.lr_proj},
            {"params": model.audio_encoder.parameters(), "lr": args.lr_enc},
        ],
    )

    save_pedalm_ear_checkpoint(model, tokenizer, out_dir / "final", history[-1] if history else {})
    (out_dir / "train_log.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"\nDONE PedaLM-Ear-0.6B-v2 -> {out_dir / 'best'} (best_val_ce={best_val_ce:.4f})", flush=True)


if __name__ == "__main__":
    main()
