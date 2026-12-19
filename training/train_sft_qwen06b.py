"""
Full-Parameter Cold-Start SFT for Qwen3-0.6B on 2x RTX 5090 (BF16 + Flash/SDPA).
Launch via:
  accelerate launch --num_processes 2 --mixed_precision bf16 train_sft_qwen06b.py
"""

import argparse
import json
import os
from pathlib import Path
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data/local/models/Qwen3-0.6B")
    ap.add_argument("--data-dir", default="/data/local/guitar_oia_train/dataset/packed_qwen06b_sp")
    ap.add_argument("--output-dir", default="/data/local/guitar_oia_train/checkpoints/qwen3_0.6b_sft_v5_sp")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--save-strategy", default="steps")
    ap.add_argument("--eval-strategy", default="steps")
    ap.add_argument("--save-total-limit", type=int, default=4)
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
        warmup_steps=30,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_length=args.max_len,
        bf16=True,
        logging_steps=10,
        eval_strategy=args.eval_strategy,
        eval_steps=100,
        save_strategy=args.save_strategy,
        save_steps=200,
        save_total_limit=args.save_total_limit,
        report_to="tensorboard",
        assistant_only_loss=True,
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
    if trainer.is_world_process_zero():
        (Path(args.output_dir) / 'train_history.json').write_text(
            json.dumps(trainer.state.log_history, ensure_ascii=False, indent=2), encoding='utf-8'
        )


if __name__ == "__main__":
    main()
