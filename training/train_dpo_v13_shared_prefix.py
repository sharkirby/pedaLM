#!/usr/bin/env python3
"""V13 Shared-Prefix Exact Same-Prompt Acoustic DPO Trainer (Bit-Exact 19k Prefix Autograd, Single- or Dual-5090).

Trains directly on pure blind-ear `(prompt, chosen_winner, rejected_loser)` preference pairs from
the 2,200-prompt Same-Prompt Tournament-4pack arena:
  - Precomputes exact reference model log-probabilities ONCE (`ref_chosen_avg_lp`, `ref_rejected_avg_lp`)
    via Shared-Prefix forward pass (no grad -> frees ref model VRAM completely before optimization!).
  - Uses length-normalized DPO (`avg logp` over completion tokens, preventing length hacking)
    + small NLL anchor on `chosen` (`nll_weight=0.15`) to preserve SP-DSL syntax & CoT faithfulness.
  - Margin-weighted loss (`1.0 + 0.15 * min(margin - 1.5, 3.0)`) so clear acoustic wins carry stronger signal.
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
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "scripts", ROOT / "card_pipeline"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dense_catalog_v12 import render_qwen3_system_prefix  # type: ignore
from shared_prefix_qwen3 import SharedPrefixQwen3ForCausalLM  # type: ignore
from train_sft_v12_full121 import _collate_suffixes, _tokenize_suffix_pair  # type: ignore


def _seq_avg_logp(
    wrapper: SharedPrefixQwen3ForCausalLM,
    prefix_ids: torch.Tensor,
    suf_ids: torch.Tensor,
    suf_lbl: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-sequence mean log-prob on target completion tokens (`suf_lbl != -100`) and sum NLL."""
    tok_lp, valid = wrapper(prefix_ids, suf_ids, suf_lbl, return_token_logprobs=True)
    n_tok = valid.float().sum(dim=-1).clamp(min=1.0)
    avg_lp = (tok_lp * valid.float()).sum(dim=-1) / n_tok
    nll = -avg_lp
    return avg_lp, nll


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-model", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--pairs-per-step", type=int, default=4, help="Number of (chosen, rejected) pairs per shared-prefix step (2*N suffixes)")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3.5e-6)
    ap.add_argument("--beta", type=float, default=0.12)
    ap.add_argument("--nll-weight", type=float, default=0.15)
    ap.add_argument("--max-suf-len", type=int, default=1400)
    ap.add_argument("--seed", type=int, default=20261223)
    args = ap.parse_args()

    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.sft_model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)

    catalogs = json.loads((data_dir / "catalogs.json").read_text(encoding="utf-8"))
    prefix_tensors: Dict[str, torch.Tensor] = {}
    for cid, meta in catalogs.items():
        ptxt = render_qwen3_system_prefix(tok, meta["system_prompt"])
        pids = tok(ptxt, add_special_tokens=False)["input_ids"]
        prefix_tensors[cid] = torch.tensor([pids], dtype=torch.long)

    raw_pairs = [json.loads(ln) for ln in (data_dir / "dpo_pairs.jsonl").open(encoding="utf-8") if ln.strip()]
    print(f"[V13 DPO] Loaded {len(raw_pairs)} same-prompt acoustic pairs across {len(prefix_tensors)} catalogs.", flush=True)

    # Tokenize all pairs
    tok_pairs: List[Dict[str, Any]] = []
    for p in raw_pairs:
        c_ids, c_lbl = _tokenize_suffix_pair(tok, p["messages"], p["chosen"])
        r_ids, r_lbl = _tokenize_suffix_pair(tok, p["messages"], p["rejected"])
        if sum(1 for x in c_lbl if x != -100) < 10 or sum(1 for x in r_lbl if x != -100) < 10:
            continue
        tok_pairs.append({
            "cid": p["catalog_id"],
            "c_ids": c_ids, "c_lbl": c_lbl,
            "r_ids": r_ids, "r_lbl": r_lbl,
            "margin": float(p.get("margin", 2.0)),
            "is_vs_v12": bool(p.get("loser_arm") == "v12_full121"),
        })
    print(f"[V13 DPO] Valid tokenized pairs={len(tok_pairs)} (vs_v12={sum(1 for x in tok_pairs if x['is_vs_v12'])})", flush=True)

    # Load model once -> precompute exact reference logprobs (no grad!) -> then optimize in-place!
    base = AutoModelForCausalLM.from_pretrained(args.sft_model, dtype=torch.bfloat16, trust_remote_code=True).to(device)
    base.config.use_cache = False
    wrap = SharedPrefixQwen3ForCausalLM(base)

    # 1. Precompute reference avg_lp grouped by catalog_id
    t_ref = time.time()
    by_cat: Dict[str, List[int]] = defaultdict(list)
    for i, item in enumerate(tok_pairs):
        by_cat[item["cid"]].append(i)

    wrap.eval()
    ref_c_lp = [0.0] * len(tok_pairs)
    ref_r_lp = [0.0] * len(tok_pairs)
    with torch.no_grad():
        for cid, idxs in by_cat.items():
            pids = prefix_tensors[cid].to(device)
            for s in range(0, len(idxs), 4):
                chunk = idxs[s : s + 4]
                suf_items = []
                for idx in chunk:
                    suf_items.append((tok_pairs[idx]["c_ids"], tok_pairs[idx]["c_lbl"]))
                    suf_items.append((tok_pairs[idx]["r_ids"], tok_pairs[idx]["r_lbl"]))
                s_ids, s_lbl = _collate_suffixes(suf_items, pad_id, args.max_suf_len)
                avg_lp, _ = _seq_avg_logp(wrap, pids, s_ids.to(device), s_lbl.to(device))
                vals = avg_lp.detach().cpu().tolist()
                for k, idx in enumerate(chunk):
                    ref_c_lp[idx] = vals[2 * k]
                    ref_r_lp[idx] = vals[2 * k + 1]
    torch.cuda.empty_cache()
    print(f"[V13 DPO] Precomputed exact reference logprobs in {time.time()-t_ref:.1f}s.", flush=True)

    # 2. Shared-Prefix DPO Optimization
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    wrap.train()
    opt = torch.optim.AdamW(base.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))

    # Build catalog-grouped microbatches per epoch
    all_steps: List[Tuple[str, List[int]]] = []
    for ep in range(args.epochs):
        rng = random.Random(args.seed + ep * 97)
        ep_batches: List[Tuple[str, List[int]]] = []
        for cid, idxs in by_cat.items():
            shuf = list(idxs)
            rng.shuffle(shuf)
            for s in range(0, len(shuf), args.pairs_per_step):
                ep_batches.append((cid, shuf[s : s + args.pairs_per_step]))
        rng.shuffle(ep_batches)
        all_steps.extend(ep_batches)

    total_opt_steps = max(1, math.ceil(len(all_steps) / args.grad_accum))
    warmup_steps = max(5, int(0.08 * total_opt_steps))

    def _lr_scale(step_i: int) -> float:
        if step_i < warmup_steps:
            return float(step_i + 1) / float(warmup_steps)
        prog = float(step_i - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    opt.zero_grad(set_to_none=True)
    log_rows: List[Dict[str, Any]] = []
    acc_loss = acc_dpo = acc_nll = acc_acc = acc_margin = 0.0
    acc_n = 0
    opt_step = 0

    print(f"[V13 DPO] Training {len(all_steps)} micro-batches ({total_opt_steps} opt steps, epochs={args.epochs})...", flush=True)
    for mb_i, (cid, idxs) in enumerate(all_steps, 1):
        pids = prefix_tensors[cid].to(device)
        suf_items = []
        rc_t, rr_t, wt_t = [], [], []
        for idx in idxs:
            suf_items.append((tok_pairs[idx]["c_ids"], tok_pairs[idx]["c_lbl"]))
            suf_items.append((tok_pairs[idx]["r_ids"], tok_pairs[idx]["r_lbl"]))
            rc_t.append(ref_c_lp[idx])
            rr_t.append(ref_r_lp[idx])
            w = 1.0 + 0.15 * max(0.0, min(tok_pairs[idx]["margin"] - 1.5, 3.0))
            if tok_pairs[idx]["is_vs_v12"]:
                w *= 1.15
            wt_t.append(w)

        s_ids, s_lbl = _collate_suffixes(suf_items, pad_id, args.max_suf_len)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            avg_lp, nll = _seq_avg_logp(wrap, pids, s_ids.to(device), s_lbl.to(device))
            pol_c = avg_lp[0::2]
            pol_r = avg_lp[1::2]
            nll_c = nll[0::2]

            ref_c = torch.tensor(rc_t, dtype=torch.float32, device=device)
            ref_r = torch.tensor(rr_t, dtype=torch.float32, device=device)
            wts = torch.tensor(wt_t, dtype=torch.float32, device=device)
            wts = wts / wts.mean().clamp(min=1e-6)

            # Length-normalized DPO reward margin (scaled by ~35 avg completion factor -> effective beta*delta)
            # Using raw avg_lp scale with beta=2.5 (equivalent to sum_lp beta~0.01 * 250 tokens!)
            eff_beta = args.beta * 25.0
            delta_c = pol_c - ref_c
            delta_r = pol_r - ref_r
            logits_dpo = eff_beta * (delta_c - delta_r)
            dpo_loss = (-F.logsigmoid(logits_dpo) * wts).mean()
            nll_loss = nll_c.mean()
            loss = (dpo_loss + args.nll_weight * nll_loss) / args.grad_accum

        loss.backward()
        acc_loss += float(loss.item() * args.grad_accum)
        acc_dpo += float(dpo_loss.item())
        acc_nll += float(nll_loss.item())
        acc_acc += float((logits_dpo > 0).float().mean().item())
        acc_margin += float((delta_c - delta_r).mean().item())
        acc_n += 1

        if mb_i % args.grad_accum == 0 or mb_i == len(all_steps):
            torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0)
            lr_cur = args.lr * _lr_scale(opt_step)
            for pg in opt.param_groups:
                pg["lr"] = lr_cur
            opt.step()
            opt.zero_grad(set_to_none=True)
            opt_step += 1

            if opt_step % 10 == 0 or opt_step == total_opt_steps:
                rec = {
                    "step": opt_step,
                    "loss": round(acc_loss / max(1, acc_n), 4),
                    "dpo_loss": round(acc_dpo / max(1, acc_n), 4),
                    "nll": round(acc_nll / max(1, acc_n), 4),
                    "pref_acc": round(100.0 * acc_acc / max(1, acc_n), 1),
                    "logp_margin": round(acc_margin / max(1, acc_n), 4),
                    "lr": round(lr_cur, 8),
                    "elapsed_m": round((time.time() - t0) / 60.0, 2),
                }
                log_rows.append(rec)
                print(
                    f"  [DPO step {opt_step:3d}/{total_opt_steps}] loss={rec['loss']:.4f} dpo={rec['dpo_loss']:.4f} "
                    f"nll={rec['nll']:.4f} pref_acc={rec['pref_acc']:.1f}% margin={rec['logp_margin']:+.4f} "
                    f"lr={rec['lr']:.2e} ({rec['elapsed_m']:.1f}m)",
                    flush=True,
                )
                acc_loss = acc_dpo = acc_nll = acc_acc = acc_margin = 0.0
                acc_n = 0

    base.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    (out_dir / "v13_dpo_train_log.json").write_text(json.dumps(log_rows, indent=2), encoding="utf-8")
    print(f"[V13 DPO DONE] Saved to {out_dir} in {(time.time()-t0)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
