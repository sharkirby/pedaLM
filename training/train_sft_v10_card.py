#!/usr/bin/env python3
"""
V10 Card-Grounded Full-Context Multi-Turn SFT for Qwen3-0.6B (BF16 + SDPA, max_length=4096).

Trains on TRL native `prompt` / `completion` format with `completion_only_loss=True`:
  - System prompt carries dynamic `<cards>...</cards>` bank (Card-Psycho v2 via Slot-Stratified GearRAG)
  - Multi-turn chat history stays clean (no duplicated cards in old turns)
  - Active turn supervises `<think>...</think> + SP-DSL` exclusively
"""
import argparse
import os
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data/local/models/Qwen3-0.6B")
    ap.add_argument("--data-dir", default="/data/local/guitar_oia_train/dataset/packed_qwen06b_v10_card_sp")
    ap.add_argument("--output-dir", default="/data/local/guitar_oia_train/checkpoints/qwen3_0.6b_sft_v10_card")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3.5e-5)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--group-by-length", action="store_true", default=True)
    ap.add_argument("--save-strategy", default="epoch")
    ap.add_argument("--eval-strategy", default="epoch")
    ap.add_argument("--save-total-limit", type=int, default=3)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    ds = load_dataset(
        "json",
        data_files={"train": str(data_dir / "train.jsonl"), "eval": str(data_dir / "val.jsonl")},
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )

    os.environ.setdefault("TENSORBOARD_LOGGING_DIR", str(Path(args.output_dir) / "tb_logs"))
    cfg = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=40,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_length=args.max_len,
        bf16=True,
        tf32=True,
        optim="adamw_torch_fused",
        ddp_find_unused_parameters=False,
        gradient_checkpointing=args.grad_ckpt,
        gradient_checkpointing_kwargs={"use_reentrant": False} if args.grad_ckpt else None,
        train_sampling_strategy="group_by_length" if args.group_by_length else "random",
        logging_steps=20,
        eval_strategy=args.eval_strategy,
        save_strategy=args.save_strategy,
        save_total_limit=args.save_total_limit,
        report_to="tensorboard",
        completion_only_loss=True,
        packing=False,
        dataloader_num_workers=4,
    )

    trainer = SFTTrainer(
        model=model,
        args=cfg,
        train_dataset=ds["train"],
        eval_dataset=ds["eval"],
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"V10 Card-Grounded SFT complete -> {args.output_dir}")


if __name__ == "__main__":
    main()
