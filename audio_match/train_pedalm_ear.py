#!/usr/bin/env python3
"""Stage 2: Train `PedaLM-Ear-0.6B` — Lightweight Audio-to-Rig LALM built on Qwen3-0.6B.

Architecture:
  48 kHz Stereo Log-Mel `(B, 2, 128, 360)`
    -> `GuitarFXEncoderV2` (`seq: (B, 45, 512)`, `emb: (B, 256)`, `slot_probs: (B, 9)`)
    -> `AudioToQwenProjector` (`47` audio prefix tokens in Qwen3 hidden space, dim=1024)
    -> Hot-started PedaLM v3.3 `Qwen3-0.6B`
    -> `<think>Acoustic diagnosis & slot plan</think>\n```dsl\n<140-device LV2+AIDA-X SP-DSL>\n````

Key Research Features:
  1. Two-stage multimodal training:
     - Stage A (Alignment, 1 ep): Freeze LLM, train Projector + top Audio Encoder layer.
     - Stage B (Joint SFT, 3 ep): Unfreeze full LLM (bf16 + grad ckpt) + Projector + Audio Encoder.
  2. Number Token Loss (NTL, inspired by LLM2Fx-Tools): differentiable expected-digit L1
     auxiliary loss on single-digit numeric tokens `'0'..'9'` inside the completion!
  3. Zero-hallucination inference using existing `lv2_env/sp_dsl_trie.py` BPE-Safe Trie!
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
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "audio_match", ROOT / "lv2_env"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_features as af  # type: ignore
from train_fx_encoder import GuitarFXEncoderV2  # type: ignore

DEFAULT_DATA_DIR = ROOT / "dataset/audio_match_v1/dataset_v1"
DEFAULT_FX_CKPT = ROOT / "checkpoints/guitar_fx_encoder_v2/guitar_fx_encoder_v2_best.pt"
DEFAULT_BASE_LLM = ROOT / "checkpoints/qwen3_0.6b_sft_v3_3_full140"
DEFAULT_OUT_DIR = ROOT / "checkpoints/pedalm_ear_0.6b_v1"

SYSTEM_PROMPT = (
    "You are PedaLM-Ear, a neural guitar and bass audio-to-rig tone-matching assistant. "
    "Given target audio representations and the instrument type, diagnose the acoustic timbre "
    "(gain, EQ balance, space, stereo width, signal chain slots) in <think>...</think> and "
    "output the matching canonical 140-device LV2/AIDA-X SP-DSL pedalboard chain in ```dsl ... ```."
)


class AudioToQwenProjector(nn.Module):
    """Maps 45 temporal audio tokens (512-d) + global FX embedding (256-d) + slot probs (9-d)
    into 47 prefix embeddings matching Qwen3-0.6B hidden dimension."""

    def __init__(self, d_audio: int = 512, d_emb: int = 256, n_slots: int = len(af.SLOT_NAMES), d_llm: int = 1024):
        super().__init__()
        self.n_audio_tokens = 47
        self.seq_proj = nn.Sequential(
            nn.LayerNorm(d_audio),
            nn.Linear(d_audio, d_llm),
            nn.GELU(),
            nn.Linear(d_llm, d_llm),
            nn.LayerNorm(d_llm),
        )
        self.global_proj = nn.Sequential(
            nn.Linear(d_emb + n_slots, d_llm),
            nn.GELU(),
            nn.Linear(d_llm, d_llm * 2),
        )
        self.global_norm = nn.LayerNorm(d_llm)
        self.mod_pos = nn.Parameter(torch.randn(1, 47, d_llm) * 0.02)

    def forward(self, enc_out: Dict[str, torch.Tensor]) -> torch.Tensor:
        seq_toks = self.seq_proj(enc_out["seq"])  # (B, 45, d_llm)
        g_in = torch.cat([enc_out["emb"], torch.sigmoid(enc_out["slot_logits"])], dim=-1)
        g_toks = self.global_norm(self.global_proj(g_in).view(g_in.size(0), 2, -1))  # (B, 2, d_llm)
        toks = torch.cat([g_toks, seq_toks], dim=1)  # (B, 47, d_llm)
        return toks + self.mod_pos


class PedaLMEarModel(nn.Module):
    def __init__(
        self,
        llm_path: str,
        fx_ckpt_path: Optional[str] = None,
        torch_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.llm = AutoModelForCausalLM.from_pretrained(
            llm_path,
            dtype=torch_dtype,
            attn_implementation="sdpa",
        )
        d_llm = int(self.llm.config.hidden_size)
        self.audio_encoder = GuitarFXEncoderV2()
        if fx_ckpt_path and Path(fx_ckpt_path).exists():
            ck = torch.load(fx_ckpt_path, map_location="cpu", weights_only=False)
            self.audio_encoder.load_state_dict(ck["state_dict"], strict=True)
        self.projector = AudioToQwenProjector(
            d_audio=self.audio_encoder.d_model,
            d_emb=self.audio_encoder.emb_dim,
            n_slots=self.audio_encoder.n_slots,
            d_llm=d_llm,
        )
        self.d_llm = d_llm
        self.n_audio_tokens = self.projector.n_audio_tokens

    def encode_audio_prefix(self, mel: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        enc_out = self.audio_encoder(mel)
        aud_emb = self.projector(enc_out)
        return aud_emb, enc_out

    def build_multimodal_inputs(
        self,
        mel: torch.Tensor,
        prefix_ids: torch.Tensor,
        suffix_ids: torch.Tensor,
        suffix_mask: torch.Tensor,
        suffix_labels: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Dict[str, torch.Tensor]]:
        """Concatenate `[text_prefix_emb, audio_prefix_emb (47), text_suffix_emb]`."""
        emb_layer = self.llm.get_input_embeddings()
        llm_dtype = emb_layer.weight.dtype

        aud_emb, enc_out = self.encode_audio_prefix(mel)
        aud_emb = aud_emb.to(dtype=llm_dtype)

        B = mel.size(0)
        if prefix_ids.ndim == 1:
            prefix_ids = prefix_ids.unsqueeze(0).expand(B, -1)
        pref_emb = emb_layer(prefix_ids)
        suf_emb = emb_layer(suffix_ids)

        inputs_embeds = torch.cat([pref_emb, aud_emb, suf_emb], dim=1)
        n_fixed = pref_emb.size(1) + aud_emb.size(1)
        fixed_mask = torch.ones((B, n_fixed), dtype=suffix_mask.dtype, device=suffix_mask.device)
        attention_mask = torch.cat([fixed_mask, suffix_mask], dim=1)

        labels = None
        if suffix_labels is not None:
            ignore = torch.full((B, n_fixed), -100, dtype=suffix_labels.dtype, device=suffix_labels.device)
            labels = torch.cat([ignore, suffix_labels], dim=1)
        return inputs_embeds, attention_mask, labels, enc_out

    def forward(
        self,
        mel: torch.Tensor,
        prefix_ids: torch.Tensor,
        suffix_ids: torch.Tensor,
        suffix_mask: torch.Tensor,
        suffix_labels: torch.Tensor,
        digit_tids: Optional[torch.Tensor] = None,
        ntl_weight: float = 0.15,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        inputs_embeds, attention_mask, labels, enc_out = self.build_multimodal_inputs(
            mel, prefix_ids, suffix_ids, suffix_mask, suffix_labels
        )
        out = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
            use_cache=False,
        )
        ce_loss = out.loss
        ntl_val = torch.zeros((), device=ce_loss.device, dtype=torch.float32)

        # Differentiable Expected-Digit Number Token Loss (NTL) on `'0'..'9'` targets
        if digit_tids is not None and ntl_weight > 0.0:
            shift_logits = out.logits[:, :-1, :]  # (B, L-1, V)
            shift_labels = labels[:, 1:]          # (B, L-1)
            # Match targets belonging to digit_tids (10 tokens: '0'..'9')
            # digit_tids: (10,)
            matches = shift_labels.unsqueeze(-1) == digit_tids.view(1, 1, 10)  # (B, L-1, 10)
            is_digit = matches.any(dim=-1)
            if is_digit.any():
                d_logits = shift_logits[is_digit][:, digit_tids].float()  # (M, 10)
                d_probs = F.softmax(d_logits, dim=-1)
                digits = torch.arange(10, device=ce_loss.device, dtype=torch.float32)
                pred_d = (d_probs * digits.unsqueeze(0)).sum(dim=-1)
                true_d = matches[is_digit].float().argmax(dim=-1).float()
                # Normalize by 9.0 so scale is O(0.1..1.0)
                ntl_val = F.smooth_l1_loss(pred_d / 9.0, true_d / 9.0, beta=0.1)

        total = ce_loss + ntl_weight * ntl_val
        return total, {
            "ce": float(ce_loss.item()),
            "ntl": float(ntl_val.item()),
        }

    @torch.no_grad()
    def generate_dsl(
        self,
        mel: torch.Tensor,
        tokenizer,
        instrument: str = "electric guitar",
        logits_processor=None,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
    ) -> List[str]:
        self.eval()
        device = next(self.parameters()).device
        mel = mel.to(device=device, dtype=torch.float32)
        if mel.ndim == 3:
            mel = mel.unsqueeze(0)
        B = mel.size(0)

        prefix_str = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n<|audio_start|>"
        suffix_str = (
            f"<|audio_end|>\nInstrument: {instrument}\n"
            f"Match the target tone into a canonical LV2/AIDA-X SP-DSL pedalboard chain."
            f"<|im_end|>\n<|im_start|>assistant\n"
        )
        prefix_ids = tokenizer(prefix_str, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        suffix_ids = tokenizer(suffix_str, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device).expand(B, -1)
        suffix_mask = torch.ones_like(suffix_ids)

        inputs_embeds, attention_mask, _, _ = self.build_multimodal_inputs(
            mel, prefix_ids.squeeze(0), suffix_ids, suffix_mask, suffix_labels=None
        )
        gen_kwargs: Dict[str, Any] = {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "max_new_tokens": max_new_tokens,
            "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "do_sample": temperature > 0.0,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.9
        if logits_processor is not None:
            gen_kwargs["logits_processor"] = logits_processor

        out_ids = self.llm.generate(**gen_kwargs)
        texts = tokenizer.batch_decode(out_ids, skip_special_tokens=True)
        return texts


def get_digit_token_ids(tokenizer) -> torch.Tensor:
    tids = []
    for d in "0123456789":
        ids = tokenizer(d, add_special_tokens=False)["input_ids"]
        assert len(ids) == 1, f"Digit {d} tokenized into multiple IDs: {ids}"
        tids.append(ids[0])
    return torch.tensor(tids, dtype=torch.long)


class AudioToRigDataset(Dataset):
    """Serves BOTH `anc` (clean) and `pos` (cross-DI + 40% BS-RoFormer degraded) renders
    for every unique board -> 2x training diversity (e.g. 36,000 audio-to-DSL pairs!)."""

    def __init__(self, data_dir: Path, split: str, tokenizer, max_suf_len: int = 384, augment: bool = False):
        self.anc = np.load(str(data_dir / f"{split}_anc.npy"), mmap_mode="r")
        self.pos = np.load(str(data_dir / f"{split}_pos.npy"), mmap_mode="r")
        self.metas = [
            json.loads(l)
            for l in (data_dir / f"{split}_meta.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        self.augment = augment
        self.max_suf_len = max_suf_len
        self.eos_id = tokenizer.eos_token_id

        # Pre-tokenize all suffix prompt+completion pairs for both anc and pos views
        self.items: List[Tuple[int, int, List[int], List[int]]] = []  # (board_idx, view 0/1, ids, labels)
        for i, m in enumerate(self.metas):
            inst = m.get("instrument", "electric guitar")
            dsl = m["dsl"].strip()
            for view, cot_key in ((0, "cot_anc"), (1, "cot_pos")):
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
        arr = self.anc[bi] if view == 0 else self.pos[bi]
        mel = torch.from_numpy(np.array(arr, dtype=np.float32))
        if self.augment and random.random() < 0.45:
            mel = mel * random.uniform(0.95, 1.05)
        return mel, ids, lbl


def make_collate_fn(pad_id: int):
    def _collate(batch):
        mels = torch.stack([b[0] for b in batch], dim=0)
        max_l = max(len(b[1]) for b in batch)
        max_l = ((max_l + 7) // 8) * 8
        B = len(batch)
        s_ids = torch.full((B, max_l), pad_id, dtype=torch.long)
        s_msk = torch.zeros((B, max_l), dtype=torch.long)
        s_lbl = torch.full((B, max_l), -100, dtype=torch.long)
        for i, (_, ids, lbl) in enumerate(batch):
            L = len(ids)
            s_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
            s_msk[i, :L] = 1
            s_lbl[i, :L] = torch.tensor(lbl, dtype=torch.long)
        return mels, s_ids, s_msk, s_lbl
    return _collate


@torch.no_grad()
def eval_val_loss(
    model: PedaLMEarModel,
    dl: DataLoader,
    prefix_ids: torch.Tensor,
    digit_tids: torch.Tensor,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    tot_ce, tot_ntl, n_b = 0.0, 0.0, 0
    for mel, s_ids, s_msk, s_lbl in dl:
        mel = mel.to(device, non_blocking=True)
        s_ids = s_ids.to(device, non_blocking=True)
        s_msk = s_msk.to(device, non_blocking=True)
        s_lbl = s_lbl.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, stats = model(mel, prefix_ids, s_ids, s_msk, s_lbl, digit_tids=digit_tids, ntl_weight=0.15)
        tot_ce += stats["ce"]
        tot_ntl += stats["ntl"]
        n_b += 1
    model.train()
    return {
        "val_ce": round(tot_ce / max(n_b, 1), 4),
        "val_ntl": round(tot_ntl / max(n_b, 1), 4),
    }


def save_pedalm_ear_checkpoint(model: PedaLMEarModel, tokenizer, out_dir: Path, meta: Dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.llm.save_pretrained(str(out_dir / "llm"))
    tokenizer.save_pretrained(str(out_dir / "llm"))
    torch.save(
        {
            "audio_encoder": model.audio_encoder.state_dict(),
            "projector": model.projector.state_dict(),
            "config": {
                "d_audio": model.audio_encoder.d_model,
                "d_emb": model.audio_encoder.emb_dim,
                "n_slots": model.audio_encoder.n_slots,
                "n_reg": model.audio_encoder.n_reg,
                "d_llm": model.d_llm,
                "n_audio_tokens": model.n_audio_tokens,
            },
            "meta": meta,
        },
        out_dir / "audio_frontend.pt",
    )


def load_pedalm_ear_checkpoint(ckpt_dir: Path, device: torch.device, torch_dtype: torch.dtype = torch.bfloat16):
    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir / "llm"))
    model = PedaLMEarModel(str(ckpt_dir / "llm"), fx_ckpt_path=None, torch_dtype=torch_dtype)
    fe = torch.load(ckpt_dir / "audio_frontend.pt", map_location="cpu", weights_only=False)
    model.audio_encoder.load_state_dict(fe["audio_encoder"], strict=True)
    model.projector.load_state_dict(fe["projector"], strict=True)
    model.to(device)
    model.eval()
    return model, tokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--fx-ckpt", default=str(DEFAULT_FX_CKPT))
    ap.add_argument("--base-llm", default=str(DEFAULT_BASE_LLM))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--stage1-epochs", type=int, default=1)
    ap.add_argument("--stage2-epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr-stage1", type=float, default=5e-4)
    ap.add_argument("--lr-llm", type=float, default=3.5e-5)
    ap.add_argument("--lr-proj", type=float, default=1.5e-4)
    ap.add_argument("--lr-enc", type=float, default=5e-5)
    ap.add_argument("--ntl-weight", type=float, default=0.20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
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

    ds_tr = AudioToRigDataset(data_dir, "train", tokenizer, augment=True)
    ds_va = AudioToRigDataset(data_dir, "val", tokenizer, augment=False)
    collate = make_collate_fn(pad_id)
    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True, collate_fn=collate, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate)

    print(
        f"[PedaLM-Ear-0.6B] train_pairs={len(ds_tr)} | val_pairs={len(ds_va)} | "
        f"base_llm={args.base_llm} | fx_ckpt={args.fx_ckpt}",
        flush=True,
    )

    model = PedaLMEarModel(args.base_llm, fx_ckpt_path=args.fx_ckpt, torch_dtype=torch.bfloat16).to(device)
    model.llm.gradient_checkpointing_enable()

    # Quick forward + generate sanity check before training!
    with torch.no_grad():
        dummy_mel = torch.zeros((1, 2, af.N_MELS, af.MAX_FRAMES), device=device)
        sample_out = model.generate_dsl(dummy_mel, tokenizer, max_new_tokens=16)
        print(f"[Sanity Check] generate_dsl OK -> {sample_out[0][:60]!r}", flush=True)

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
                    if global_step % 150 == 0:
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

    # ---- Stage 1: Freeze LLM, align Audio Projector ----
    for p in model.llm.parameters():
        p.requires_grad = False
    for p in model.audio_encoder.parameters():
        p.requires_grad = False
    for p in model.projector.parameters():
        p.requires_grad = True
    print("\n=== STAGE 1: Projector Alignment (LLM Frozen) ===", flush=True)
    run_stage("stage1_align", args.stage1_epochs, [{"params": model.projector.parameters(), "lr": args.lr_stage1}])

    # ---- Stage 2: Full Joint Fine-Tuning (Audio Encoder + Projector + Qwen3-0.6B) ----
    for p in model.parameters():
        p.requires_grad = True
    print("\n=== STAGE 2: Joint Multimodal SFT (Encoder + Projector + Qwen3-0.6B) ===", flush=True)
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
    print(f"\nDONE PedaLM-Ear-0.6B -> {out_dir / 'best'} (best_val_ce={best_val_ce:.4f})", flush=True)


if __name__ == "__main__":
    main()
