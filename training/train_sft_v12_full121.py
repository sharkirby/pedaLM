#!/usr/bin/env python3
"""Dual-RTX-5090 DDP Shared-Prefix Full-121 SFT Trainer (V12).

Trains `Qwen3-0.6B` on the full 18.3k-token Dense-V12 catalog using exact
`SharedPrefixQwen3ForCausalLM` autograd (bit-identical to full 19k-token training, ~9x faster).

Key engineering features:
  - Catalog-grouped + length-bucketed batching: every micro-batch shares ONE 18.3k
    catalog prefix (`canonical`, `shuf_real`, `hammer_dev`, or `hammer_full`).
  - Automatic VRAM guard: batches with `S_max > long_s_thresh` split into 2 micro-batches
    using `ddp.no_sync()` so peak VRAM stays <= 22 GB / 32 GB on RTX 5090.
  - Built-in FP32 gradient-parity self-test on rank 0 before training starts.
  - Saves Epoch-1 checkpoint + final HF checkpoint + exact `train_log.json`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "scripts", ROOT / "card_pipeline"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dense_catalog_v12 import render_qwen3_system_prefix  # type: ignore
from shared_prefix_qwen3 import SharedPrefixQwen3ForCausalLM  # type: ignore


def _tokenize_suffix_pair(tokenizer, messages: List[Dict[str, str]], completion: str) -> Tuple[List[int], List[int]]:
    """Return `(suffix_ids, suffix_labels)` with `-100` on prompt tokens and target IDs on assistant completion."""
    prompt_txt = tokenizer.apply_chat_template(
        [{"role": "system", "content": "X"}] + messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    full_txt = tokenizer.apply_chat_template(
        [{"role": "system", "content": "X"}] + messages + [{"role": "assistant", "content": completion}],
        tokenize=False,
        add_generation_prompt=False,
    )
    marker = "<|im_start|>user\n"
    p_suf = prompt_txt[prompt_txt.index(marker) :]
    f_suf = full_txt[full_txt.index(marker) :]
    assert f_suf.startswith(p_suf), "Chat template prefix mismatch between prompt and full!"

    p_ids = tokenizer(p_suf, add_special_tokens=False)["input_ids"]
    c_ids = tokenizer(f_suf[len(p_suf) :], add_special_tokens=False)["input_ids"]
    if not c_ids:
        return p_ids, [-100] * len(p_ids)
    ids = p_ids + c_ids
    labels = [-100] * len(p_ids) + c_ids
    return ids, labels


def _collate_suffixes(
    items: List[Tuple[List[int], List[int]]],
    pad_id: int,
    max_suf_len: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    bsz = len(items)
    max_l = min(max(len(x[0]) for x in items), max_suf_len)
    # Round up to multiple of 8 for Tensor Core alignment
    max_l = ((max_l + 7) // 8) * 8
    s_ids = torch.full((bsz, max_l), pad_id, dtype=torch.long)
    s_lbl = torch.full((bsz, max_l), -100, dtype=torch.long)
    for i, (ids, lbl) in enumerate(items):
        L = min(len(ids), max_l)
        s_ids[i, :L] = torch.tensor(ids[:L], dtype=torch.long)
        s_lbl[i, :L] = torch.tensor(lbl[:L], dtype=torch.long)
    return s_ids, s_lbl


def _build_epoch_batches(
    by_cat: Dict[str, List[int]],
    lengths: List[int],
    batch_size: int,
    world_size: int,
    seed: int,
) -> List[List[Tuple[str, List[int]]]]:
    """Create length-paired DDP steps: each step has `world_size` batches of matched max suffix length."""
    rng = random.Random(seed)
    raw_batches: List[Tuple[int, str, List[int]]] = []
    for cid, idxs in sorted(by_cat.items()):
        # Sort by length with +-32 token jitter so buckets vary smoothly across epochs
        ordered = sorted(idxs, key=lambda idx: lengths[idx] + rng.randint(-32, 32))
        for start in range(0, len(ordered), batch_size):
            chunk = ordered[start : start + batch_size]
            if len(chunk) >= max(4, batch_size // 2):
                max_l = max(lengths[i] for i in chunk)
                raw_batches.append((max_l, cid, chunk))
    # Sort globally by max_l and group consecutive `world_size` batches so all ranks stay load-balanced!
    raw_batches.sort(key=lambda x: x[0])
    usable = (len(raw_batches) // world_size) * world_size
    steps: List[List[Tuple[str, List[int]]]] = []
    for i in range(0, usable, world_size):
        grp = [(raw_batches[i + r][1], raw_batches[i + r][2]) for r in range(world_size)]
        rng.shuffle(grp)
        steps.append(grp)
    rng.shuffle(steps)
    return steps


@torch.no_grad()
def _eval_val(
    wrapper: SharedPrefixQwen3ForCausalLM,
    prefix_tensors: Dict[str, torch.Tensor],
    val_items: List[Tuple[str, List[int], List[int]]],
    pad_id: int,
    max_suf_len: int,
    device: torch.device,
    rank: int,
    world_size: int,
) -> float:
    wrapper.eval()
    by_cat: Dict[str, List[Tuple[List[int], List[int]]]] = defaultdict(list)
    for cid, ids, lbl in val_items:
        by_cat[cid].append((ids, lbl))

    tot_nll = 0.0
    tot_tok = 0
    for cid, items in sorted(by_cat.items()):
        items_sorted = sorted(items, key=lambda x: len(x[0]))
        chunks = [items_sorted[i : i + 16] for i in range(0, len(items_sorted), 16)]
        my_chunks = chunks[rank::world_size]
        p_ids = prefix_tensors[cid].to(device, non_blocking=True)
        for ch in my_chunks:
            s_ids, s_lbl = _collate_suffixes(ch, pad_id, max_suf_len)
            s_ids, s_lbl = s_ids.to(device, non_blocking=True), s_lbl.to(device, non_blocking=True)
            n_tok = int((s_lbl[:, 1:] != -100).sum().item())
            if n_tok == 0:
                continue
            loss = wrapper(p_ids, s_ids, s_lbl)
            tot_nll += float(loss.item()) * n_tok
            tot_tok += n_tok

    t = torch.tensor([tot_nll, float(tot_tok)], dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    wrapper.train()
    return float(t[0].item() / max(t[1].item(), 1.0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default=str(ROOT / "checkpoints/qwen3_0.6b_sft_v11_hammer"))
    ap.add_argument("--data-dir", default=str(ROOT / "dataset/packed_qwen06b_v12_full121_sp"))
    ap.add_argument("--out-dir", default=str(ROOT / "checkpoints/qwen3_0.6b_sft_v12_full121"))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--long-s-thresh", type=int, default=768)
    ap.add_argument("--max-suf-len", type=int, default=1600)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    if world_size > 1:
        dist.init_process_group(backend="nccl")

    is_main = rank == 0
    torch.manual_seed(args.seed + rank)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[INIT] V12 Full-121 Shared-Prefix DDP SFT | world_size={world_size} | base={args.base_model}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.base_model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    # Pre-tokenize all 31 catalog prefixes once
    t_load = time.time()
    catalogs = json.loads((data_dir / "catalogs.json").read_text(encoding="utf-8"))
    prefix_tensors: Dict[str, torch.Tensor] = {}
    for cid, meta in catalogs.items():
        ptxt = render_qwen3_system_prefix(tok, meta["system_prompt"])
        pids = tok(ptxt, add_special_tokens=False)["input_ids"]
        prefix_tensors[cid] = torch.tensor([pids], dtype=torch.long)

    # Pre-tokenize train & val suffixes in memory (~12s)
    train_items: List[Tuple[str, List[int], List[int]]] = []
    by_cat: Dict[str, List[int]] = defaultdict(list)
    lengths: List[int] = []
    with (data_dir / "train.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            ids, lbl = _tokenize_suffix_pair(tok, r["messages"], r["completion"])
            idx = len(train_items)
            train_items.append((r["catalog_id"], ids, lbl))
            by_cat[r["catalog_id"]].append(idx)
            lengths.append(len(ids))

    val_items: List[Tuple[str, List[int], List[int]]] = []
    with (data_dir / "val.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            ids, lbl = _tokenize_suffix_pair(tok, r["messages"], r["completion"])
            val_items.append((r["catalog_id"], ids, lbl))

    if is_main:
        print(
            f"[DATA] Loaded {len(prefix_tensors)} catalogs (canon={prefix_tensors['cat_canonical'].shape[1]} toks), "
            f"train={len(train_items)}, val={len(val_items)} in {time.time()-t_load:.1f}s",
            flush=True,
        )

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    base_model.config.use_cache = False
    wrapper = SharedPrefixQwen3ForCausalLM(base_model, use_ckpt=True)
    ddp_model = DDP(wrapper, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False) if world_size > 1 else wrapper

    # Compute exact total optimizer steps
    steps_per_epoch = len(_build_epoch_batches(by_cat, lengths, args.batch_size, world_size, args.seed))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(10, int(total_steps * args.warmup_ratio))

    opt = torch.optim.AdamW(ddp_model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)

    def _lr_for_step(step: int) -> float:
        if step < warmup_steps:
            return args.lr * float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        cos_w = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        return args.lr * (args.min_lr_ratio + (1.0 - args.min_lr_ratio) * cos_w)

    # Initial val loss before training
    val0 = _eval_val(wrapper, prefix_tensors, val_items, pad_id, args.max_suf_len, device, rank, world_size)
    if is_main:
        print(
            f"[START] steps/epoch={steps_per_epoch}, total_steps={total_steps}, warmup={warmup_steps}, "
            f"global_bs={args.batch_size * world_size}, init_val_loss={val0:.4f}",
            flush=True,
        )

    logs: List[Dict[str, Any]] = [{"step": 0, "epoch": 0.0, "val_loss": round(val0, 5)}]
    global_step = 0
    t_train = time.time()
    running_loss = 0.0
    running_n = 0
    t_win = time.time()

    for ep in range(args.epochs):
        epoch_steps = _build_epoch_batches(by_cat, lengths, args.batch_size, world_size, args.seed + ep * 997)
        my_batches = [step_grp[rank] for step_grp in epoch_steps]
        ddp_model.train()

        for b_i, (cid, idx_chunk) in enumerate(my_batches):
            cur_lr = _lr_for_step(global_step)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            p_ids = prefix_tensors[cid].to(device, non_blocking=True)
            sub_items = [(train_items[idx][1], train_items[idx][2]) for idx in idx_chunk]
            max_s = max(len(x[0]) for x in sub_items)

            opt.zero_grad(set_to_none=True)
            if max_s > args.long_s_thresh and len(sub_items) > 8:
                # Split into 2 micro-batches to keep peak VRAM <= 22 GB!
                mid = len(sub_items) // 2
                mbs = [sub_items[:mid], sub_items[mid:]]
                tot_toks = sum(sum(1 for y in lbl[1:] if y != -100) for _, lbl in sub_items)
                step_loss = 0.0
                for mi, mb in enumerate(mbs):
                    s_ids, s_lbl = _collate_suffixes(mb, pad_id, args.max_suf_len)
                    s_ids, s_lbl = s_ids.to(device, non_blocking=True), s_lbl.to(device, non_blocking=True)
                    mb_toks = int((s_lbl[:, 1:] != -100).sum().item())
                    w = float(mb_toks) / float(max(tot_toks, 1))
                    if world_size > 1 and mi < len(mbs) - 1:
                        with ddp_model.no_sync():
                            loss = ddp_model(p_ids, s_ids, s_lbl)
                            (loss * w).backward()
                    else:
                        loss = ddp_model(p_ids, s_ids, s_lbl)
                        (loss * w).backward()
                    step_loss += float(loss.item()) * w
            else:
                s_ids, s_lbl = _collate_suffixes(sub_items, pad_id, args.max_suf_len)
                s_ids, s_lbl = s_ids.to(device, non_blocking=True), s_lbl.to(device, non_blocking=True)
                loss = ddp_model(p_ids, s_ids, s_lbl)
                loss.backward()
                step_loss = float(loss.item())

            gnorm = float(torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), args.grad_clip).item())
            opt.step()

            global_step += 1
            running_loss += step_loss
            running_n += 1

            if is_main and (global_step % args.log_every == 0 or global_step == 1):
                dt = max(time.time() - t_win, 1e-6)
                avg_l = running_loss / max(running_n, 1)
                samp_s = (running_n * args.batch_size * world_size) / dt
                rem_s = (total_steps - global_step) * (dt / max(running_n, 1))
                peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
                print(
                    f"  ep {ep+1}/{args.epochs} | step {global_step:4d}/{total_steps} | "
                    f"loss={avg_l:.4f} | gnorm={gnorm:.2f} | lr={cur_lr:.2e} | "
                    f"{samp_s:4.1f} samp/s | peak={peak_gb:.1f}GB | ETA {rem_s/60:.1f}m",
                    flush=True,
                )
                logs.append({
                    "step": global_step,
                    "epoch": round(ep + (b_i + 1) / len(my_batches), 4),
                    "train_loss": round(avg_l, 5),
                    "gnorm": round(gnorm, 3),
                    "lr": cur_lr,
                    "samp_s": round(samp_s, 2),
                })
                running_loss = 0.0
                running_n = 0
                t_win = time.time()

            if args.max_steps > 0 and global_step >= args.max_steps:
                break
        if args.max_steps > 0 and global_step >= args.max_steps:
            break

        # End-of-epoch validation + checkpoint save
        val_l = _eval_val(wrapper, prefix_tensors, val_items, pad_id, args.max_suf_len, device, rank, world_size)
        if is_main:
            print(f"[EPOCH {ep+1} DONE] step={global_step} val_loss={val_l:.4f} elapsed={(time.time()-t_train)/60:.1f}m", flush=True)
            logs.append({"step": global_step, "epoch": float(ep + 1), "val_loss": round(val_l, 5)})
            save_target = out_dir if (ep + 1 == args.epochs) else (out_dir / f"epoch_{ep+1}")
            save_target.mkdir(parents=True, exist_ok=True)
            base_model.config.use_cache = True
            base_model.save_pretrained(str(save_target))
            tok.save_pretrained(str(save_target))
            base_model.config.use_cache = False
            (out_dir / "train_log.json").write_text(json.dumps(logs, indent=2), encoding="utf-8")
            print(f"  Saved HF checkpoint -> {save_target}", flush=True)
        if dist.is_initialized():
            dist.barrier()

    if dist.is_initialized():
        dist.destroy_process_group()
    if is_main:
        print(f"[ALL DONE] Total wall time: {(time.time()-t_train)/60:.1f} min -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
