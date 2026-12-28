#!/usr/bin/env python3
"""
V8.1 On-Policy Prefix-Forked Multi-Turn GRPO (2x RTX 5090 DDP, TRL 1.14.2).

Directly upgrades V8 GRPO on the two remaining gaps identified in V8 evaluation:
  1. On-Policy T2->T3 Prefix Harvest (Solves Turn-3 Exposure Bias):
     Uses `qwen3_0.6b_grpo_v8_multiturn` to roll out real policy Turn-2 SP-DSL chains on train
     3-turn episodes (`seq_multi_intent`, `overshoot_interp`, `rollback_restore`, `topo_jump`,
     `mod_polish`), computes exact T3 targets relative to the policy's OWN Turn-2 state (e.g.
     exact midpoint `0.5*(v1 + pred_v2)` for overshoot!), and trains Turn-3 GRPO on those real
     on-policy histories!
  2. Restores Classic MT Closer >= 80%+ + Tighter Anti-OOB + Healthy Entropy:
     - Starts fresh from `qwen3_0.6b_sft_v8_multiturn_sp` (high initial entropy)
     - Expands 1-step MT RL bank (450 -> 650) with extra coverage of `tier4_compound_2way/3way`,
       `tier2_slot_swap`, `tier5_compound_struct_param` alongside IF/mod/remove tiers
     - Tightens OOB param penalty (`0.35 -> 0.95`) to prevent slight OOB overshoots (e.g. 20.29 > 20.0)
     - Uses `lr=8e-7`, `beta=0.18`, `sft_mix_weight=0.22`, `max_steps=240`, `epsilon_high=0.28`.
"""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_level_calib as calib  # type: ignore
import lv2_engine_linux as eng  # type: ignore
import lv2_rl_env as env  # type: ignore
import sp_dsl  # type: ignore
from build_v7_6_mt_recovery import AMP_PLUGINS, PLUGIN_TO_REM_CAT  # type: ignore
from train_grpo_v8_multiturn import (  # type: ignore
    _HG_AMP_SET,
    _load_registry,
    _prerender_chunk,
    _pval,
    _score_one_worker as _v8_score_worker,
    load_system_prompt,
    stratified_pick,
)
import train_grpo_v8_multiturn as v8m  # type: ignore


def harvest_onpolicy_t3_prefixes(
    ep_all: List[Dict[str, Any]],
    rollout_model_dir: str,
    sys_prompt: str,
    cache_path: Path,
    max_episodes: int = 420,
    seed: int = 202612,
) -> List[Dict[str, Any]]:
    """
    Runs rollout_model_dir (on a single GPU BEFORE DDP starts, or reuses cached file across ranks!)
    to harvest real on-policy Turn-2 SP-DSL chains and build exact Turn-3 targets relative to pred_B2.
    """
    if cache_path.exists():
        rows = [json.loads(l) for l in cache_path.open(encoding="utf-8") if l.strip()]
        if rows:
            return rows

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rng = random.Random(seed)
    cands = [ep for ep in ep_all if len(ep["turns"]) >= 3]
    sel = stratified_pick(
        cands, max_episodes,
        key_fn=lambda ep: ep["pattern"],
        priority_fn=lambda ep: (2 if ep["pattern"] in ("seq_multi_intent", "overshoot_interp") else 1),
        seed=seed,
    )

    dev = "cuda:1" if torch.cuda.device_count() > 1 else ("cuda:0" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(rollout_model_dir, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(rollout_model_dir, dtype=torch.bfloat16).to(dev).eval()

    t2_prompts = []
    t2_msgs_list = []
    for ep in sel:
        m2 = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": ep["turns"][0]["user"]},
            {"role": "assistant", "content": sp_dsl.format_sp_dsl_fenced(ep["turns"][0]["sp_dsl"])},
            {"role": "user", "content": ep["turns"][1]["user"]},
        ]
        t2_msgs_list.append(m2)
        t2_prompts.append(tok.apply_chat_template(m2, tokenize=False, add_generation_prompt=True))

    t2_outs: List[str] = []
    with torch.no_grad():
        for i in range(0, len(t2_prompts), 32):
            batch = t2_prompts[i : i + 32]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(dev)
            gen = model.generate(
                **enc, max_new_tokens=640, do_sample=True, temperature=0.55, top_p=0.92,
                pad_token_id=tok.pad_token_id,
            )
            in_len = enc["input_ids"].shape[1]
            for j in range(len(batch)):
                t2_outs.append(tok.decode(gen[j][in_len:], skip_special_tokens=True))

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    host = eng.LV2LinuxEngine(force_rebuild=False)
    harvested: List[Dict[str, Any]] = []
    for ep, m2, o2 in zip(sel, t2_msgs_list, t2_outs):
        b2, _ = sp_dsl.extract_board_from_text(o2, allow_json_fallback=False)
        if b2 is None or not b2.get("blocks"):
            continue
        d2_code = sp_dsl.extract_sp_dsl_code(o2)
        if not d2_code:
            continue

        # Recompute exact Turn-3 target board relative to the policy's OWN Turn-2 state `b2`!
        t1_blocks = [{"plugin": b["plugin"], "params": b.get("params", {})} for b in ep["turns"][0]["board"]["blocks"]]
        t3_meta = copy.deepcopy(ep["turns"][2]["meta"])
        kop = t3_meta.get("op", "")
        gt_b3 = copy.deepcopy(b2)
        valid_rel = True

        if kop == "interp":
            pl, kn = t3_meta["plugin"], t3_meta["knob"]
            v1 = _pval(t1_blocks, pl, kn)
            v2_pred = _pval(b2["blocks"], pl, kn)
            if v1 is None or v2_pred is None or abs(v2_pred - v1) < 0.04:
                valid_rel = False
            else:
                v3_mid = round(0.5 * (v1 + v2_pred), 3)
                for blk in gt_b3["blocks"]:
                    if blk["plugin"] == pl:
                        blk.setdefault("params", {})[kn] = v3_mid
                        break
                t3_meta["v1"] = v1
                t3_meta["v2"] = v2_pred
                t3_meta["target"] = v3_mid
        elif kop == "knob":
            pl, kn, val = t3_meta["plugin"], t3_meta["knob"], t3_meta["val"]
            found = False
            for blk in gt_b3["blocks"]:
                if blk["plugin"] == pl:
                    blk.setdefault("params", {})[kn] = val
                    found = True
                    break
            if not found:
                valid_rel = False
        elif kop == "restore":
            gt_b3 = copy.deepcopy(ep["turns"][0]["board"])
        elif kop in ("topo_add_drive", "topo_swap_amp"):
            gt_b3 = copy.deepcopy(ep["turns"][2]["board"])
        else:
            valid_rel = False

        if not valid_rel:
            continue
        # Quick port sanity check
        try:
            for blk in b2["blocks"]:
                host.resolve(blk["plugin"])
            for blk in gt_b3["blocks"]:
                host.resolve(blk["plugin"])
        except Exception:
            continue

        prompt_t3 = m2 + [
            {"role": "assistant", "content": sp_dsl.format_sp_dsl_fenced(d2_code)},
            {"role": "user", "content": ep["turns"][2]["user"]},
        ]
        harvested.append({
            "prompt_id": f"{ep['episode_id']}__onpol_t3",
            "pattern": ep["pattern"],
            "turn_num": 3,
            "style_bucket": ep["style_bucket"],
            "instrument_family": ep["instrument_family"],
            "prev_board": b2,
            "gt_board": gt_b3,
            "user_followup": ep["turns"][2]["user"],
            "kturn_meta": t3_meta,
            "t1_blocks": t1_blocks,
            "prompt": prompt_t3,
        })

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as fh:
        for r in harvested:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return harvested


def _score_v81_worker(arg: Tuple[str, str]) -> Dict[str, Any]:
    """V8.1 worker: reuses V8 4-gate scorer + extra strict OOB parameter penalty."""
    info = _v8_score_worker(arg)
    if info["parse_ok"] and info["bad_param"]:
        # Enforce stricter OOB/bad-param suppression (cures e.g. GxMetalAmp DRIVE=20.29 > 20.0)
        info["reward"] = round(max(-3.0, min(info["reward"] - 0.55, -0.35)), 4)
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-model", default=str(ROOT / "checkpoints/qwen3_0.6b_sft_v8_multiturn_sp"))
    ap.add_argument("--rollout-model", default=str(ROOT / "checkpoints/qwen3_0.6b_grpo_v8_multiturn"))
    ap.add_argument("--raw-dir", default=str(ROOT / "dataset/v8_multiturn_sp_dsl"))
    ap.add_argument("--packed-train", default=str(ROOT / "dataset/packed_qwen06b_v8_multiturn_sp/train.jsonl"))
    ap.add_argument("--onpolicy-cache", default=str(ROOT / "dataset/v8_multiturn_sp_dsl/v8_1_onpolicy_t3_cache.jsonl"))
    ap.add_argument("--output-dir", default=str(ROOT / "checkpoints/qwen3_0.6b_grpo_v8_1_onpolicy"))
    ap.add_argument("--harvest-only", action="store_true", help="Pre-harvest on-policy T3 prefixes on 1 GPU then exit")
    ap.add_argument("--n-st", type=int, default=350)
    ap.add_argument("--n-mt1", type=int, default=650)
    ap.add_argument("--n-kturn-onpol", type=int, default=360)
    ap.add_argument("--n-kturn-gt", type=int, default=240)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=240)
    ap.add_argument("--lr", type=float, default=8e-7)
    ap.add_argument("--beta", type=float, default=0.18)
    ap.add_argument("--sft-mix-weight", type=float, default=0.22)
    ap.add_argument("--sft-batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lv2-workers", type=int, default=10)
    ap.add_argument("--min-unique-plugins", type=int, default=28)
    ap.add_argument("--max-top-amp-share", type=float, default=0.40)
    ap.add_argument("--seed", type=int, default=202621)
    args = ap.parse_args()

    os.environ["TRL_EXPERIMENTAL_SILENCE"] = "1"
    rank = int(os.environ.get("RANK", "0"))
    sys_prompt = load_system_prompt(Path(args.packed_train))
    raw_dir = Path(args.raw_dir)
    ep_all = [json.loads(l) for l in (raw_dir / "train_kturn_dialogues.jsonl").open(encoding="utf-8") if l.strip()]

    if args.harvest_only:
        t0 = time.time()
        harv = harvest_onpolicy_t3_prefixes(ep_all, args.rollout_model, sys_prompt, Path(args.onpolicy_cache), max_episodes=440, seed=args.seed)
        print(f"[V8.1 Harvest] Harvested {len(harv)} on-policy T2->T3 prefixes ({Counter(x['pattern'] for x in harv)}) in {time.time()-t0:.1f}s -> {args.onpolicy_cache}", flush=True)
        return

    v8m._REG = _load_registry()
    st_all = [json.loads(l) for l in (raw_dir / "train_single_turn.jsonl").open(encoding="utf-8") if l.strip()]
    mt_all = [json.loads(l) for l in (raw_dir / "train_multi_turn.jsonl").open(encoding="utf-8") if l.strip()]
    onpol_all = [json.loads(l) for l in Path(args.onpolicy_cache).open(encoding="utf-8") if l.strip()]

    st_sel = stratified_pick(
        st_all, args.n_st,
        key_fn=lambda r: r.get("style_bucket", "other"),
        priority_fn=lambda r: (2 if r.get("plan") == "plan_b" else 0),
        seed=args.seed,
    )
    # Give extra weight to classic compound/swap tiers so classic MT Closer climbs past 80%+!
    mt_sel = stratified_pick(
        mt_all, args.n_mt1,
        key_fn=lambda r: r.get("edit_tier", "other"),
        priority_fn=lambda r: (
            3 if r.get("edit_tier") in ("tier4_compound_2way", "tier4_compound_3way", "tier2_slot_swap", "tier5_compound_struct_param")
            else (2 if len(r["user_followup"].strip()) <= 8 else 1)
        ),
        seed=args.seed + 1,
    )
    onpol_sel = stratified_pick(
        onpol_all, min(args.n_kturn_onpol, len(onpol_all)),
        key_fn=lambda r: r["pattern"],
        priority_fn=lambda r: (2 if r["pattern"] in ("seq_multi_intent", "overshoot_interp") else 1),
        seed=args.seed + 2,
    )

    # Supplement with GT T2 & T4 prefixes
    gt_kturn_cands: List[Dict[str, Any]] = []
    for ep in ep_all:
        turns = ep["turns"]
        hist: List[Dict[str, str]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": turns[0]["user"]},
            {"role": "assistant", "content": sp_dsl.format_sp_dsl_fenced(turns[0]["sp_dsl"])},
        ]
        t1_blocks = [{"plugin": b["plugin"], "params": b.get("params", {})} for b in turns[0]["board"]["blocks"]]
        for t_idx in range(1, len(turns)):
            pm = hist + [{"role": "user", "content": turns[t_idx]["user"]}]
            if t_idx == 1 or t_idx == 3:  # T2 and T4
                gt_kturn_cands.append({
                    "prompt_id": f"{ep['episode_id']}__gt_t{t_idx+1}",
                    "pattern": ep["pattern"], "turn_num": t_idx + 1,
                    "style_bucket": ep["style_bucket"], "instrument_family": ep["instrument_family"],
                    "prev_board": turns[t_idx - 1]["board"], "gt_board": turns[t_idx]["board"],
                    "user_followup": turns[t_idx]["user"], "kturn_meta": turns[t_idx]["meta"],
                    "t1_blocks": t1_blocks, "prompt": pm,
                })
            hist = pm + [{"role": "assistant", "content": sp_dsl.format_sp_dsl_fenced(turns[t_idx]["sp_dsl"])}]

    gt_kt_sel = stratified_pick(
        gt_kturn_cands, args.n_kturn_gt,
        key_fn=lambda r: r["pattern"],
        priority_fn=lambda r: (2 if r["turn_num"] == 4 else 1),
        seed=args.seed + 3,
    )

    pre_items: List[Dict[str, Any]] = []
    prompt_records: Dict[str, Dict[str, Any]] = {}
    for r in st_sel:
        pid = r["sample_id"]
        pre_items.append({"prompt_id": pid, "task": "single_turn", "style_bucket": r["style_bucket"], "instrument_family": r["instrument_family"], "gt_board": r["target_pedalboard_json"]})
        prompt_records[pid] = {"prompt": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": r["user_prompt"].strip()}], "prompt_id": pid, "task_type": "single_turn"}
    for r in mt_sel:
        pid = r["pair_id"]
        pre_items.append({
            "prompt_id": pid, "task": "multi_turn_1step",
            "edit_tier": r.get("edit_tier", ""), "ops": r.get("ops") or [],
            "style_bucket": r["style_bucket"], "instrument_family": r["instrument_family"],
            "prev_board": r["prev_pedalboard_json"], "gt_board": r["updated_pedalboard_json"],
            "user_followup": r["user_followup"].strip(),
        })
        prompt_records[pid] = {
            "prompt": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": f"当前 LV2 音色链：\n```dsl\n{r['prev_sp_dsl']}\n```\n\n修改需求：{r['user_followup'].strip()}"}],
            "prompt_id": pid, "task_type": "multi_turn_1step",
        }
    for r in onpol_sel + gt_kt_sel:
        pid = r["prompt_id"]
        pre_items.append({
            "prompt_id": pid, "task": "multi_turn_chat",
            "edit_tier": f"kturn_{r['pattern']}",
            "style_bucket": r["style_bucket"], "instrument_family": r["instrument_family"],
            "prev_board": r["prev_board"], "gt_board": r["gt_board"],
            "user_followup": r["user_followup"], "kturn_meta": r["kturn_meta"], "t1_blocks": r["t1_blocks"],
        })
        prompt_records[pid] = {"prompt": r["prompt"], "prompt_id": pid, "task_type": "multi_turn_chat"}

    t0 = time.time()
    if rank == 0:
        print(f"[V8.1 On-Policy GRPO] Pre-rendering {len(pre_items)} targets (ST={len(st_sel)}, MT1={len(mt_sel)}, OnPol_T3={len(onpol_sel)}, GT_T2T4={len(gt_kt_sel)})...", flush=True)
    chunks = [pre_items[i :: args.lv2_workers] for i in range(args.lv2_workers) if pre_items[i :: args.lv2_workers]]
    with ProcessPoolExecutor(max_workers=args.lv2_workers) as pre_pool:
        for res in pre_pool.map(_prerender_chunk, chunks):
            for pid, entry in res:
                v8m._GT_CACHE[pid] = entry
    if rank == 0:
        print(f"[V8.1 On-Policy GRPO] Cached {len(v8m._GT_CACHE)}/{len(pre_items)} calibrated targets in {time.time() - t0:.1f}s", flush=True)

    reward_pool = ProcessPoolExecutor(max_workers=args.lv2_workers)

    import torch
    import torch.distributed as dist
    from datasets import Dataset
    from transformers import AutoTokenizer, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    valid_items = [prompt_records[pid] for pid in v8m._GT_CACHE.keys()]
    rng = random.Random(args.seed)
    rng.shuffle(valid_items)
    ds_tr = Dataset.from_list(valid_items)

    sft_rows_raw = [json.loads(l) for l in Path(args.packed_train).open(encoding="utf-8") if l.strip()]
    tok = AutoTokenizer.from_pretrained(args.sft_model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    class InfiniteSFTAnchor:
        def __init__(self, rows, tokenizer, batch_size: int, max_len: int = 2304, seed: int = 42):
            self.data, self.tok, self.bs, self.max_len = rows, tokenizer, batch_size, max_len
            self.rng = random.Random(seed)
            self.order = list(range(len(self.data)))
            self.rng.shuffle(self.order)
            self.pos = 0

        def next_batch(self, device: torch.device) -> Dict[str, torch.Tensor]:
            seqs, lbls = [], []
            for _ in range(self.bs):
                if self.pos >= len(self.order):
                    self.rng.shuffle(self.order)
                    self.pos = 0
                row = self.data[self.order[self.pos]]
                self.pos += 1
                p_msgs = row.get("prompt") or row["messages"][:-1]
                c_msgs = row.get("completion") or row["messages"][-1:]
                p_txt = self.tok.apply_chat_template(p_msgs, tokenize=False, add_generation_prompt=True)
                f_txt = self.tok.apply_chat_template(p_msgs + c_msgs, tokenize=False, add_generation_prompt=False)
                p_ids = self.tok(p_txt, add_special_tokens=False)["input_ids"]
                f_ids = self.tok(f_txt, add_special_tokens=False)["input_ids"][: self.max_len]
                p_len = min(len(p_ids), len(f_ids))
                seqs.append(f_ids)
                lbls.append([-100] * p_len + f_ids[p_len:])
            ml = max(len(s) for s in seqs)
            pad_id = self.tok.pad_token_id
            return {
                "input_ids": torch.tensor([s + [pad_id] * (ml - len(s)) for s in seqs], dtype=torch.long, device=device),
                "attention_mask": torch.tensor([[1] * len(s) + [0] * (ml - len(s)) for s in seqs], dtype=torch.long, device=device),
                "labels": torch.tensor([l + [-100] * (ml - len(l)) for l in lbls], dtype=torch.long, device=device),
            }

    sft_anchor = InfiniteSFTAnchor(sft_rows_raw, tok, batch_size=args.sft_batch_size, seed=args.seed + rank * 1009)
    div_state: Dict[str, Any] = {"st_plugins": deque(maxlen=200), "st_amps": deque(maxlen=200), "b": 0, "stop": False, "why": ""}

    def v81_reward(completions, prompt_id, **kwargs) -> List[float]:
        texts = [str(c[-1].get("content", "")) if (isinstance(c, list) and c and isinstance(c[-1], dict)) else str(c) for c in completions]
        outs = list(reward_pool.map(_score_v81_worker, list(zip(texts, prompt_id))))
        amp_hist = Counter(a for al in div_state["st_amps"] for a in al)
        n_ah = max(1, len(div_state["st_amps"]))
        rewards = []
        for o in outs:
            r = o["reward"]
            if o["task"] == "single_turn":
                if o["plugins"]:
                    div_state["st_plugins"].append(o["plugins"])
                if o["amps"]:
                    div_state["st_amps"].append(o["amps"])
                    if o["hygiene_ok"] and (not o["cot_unfaithful"]) and o["phi"] is not None and o["phi"] <= 0.22 and n_ah >= 60:
                        share = amp_hist[o["amps"][0]] / n_ah
                        if share > 0.26:
                            r -= min(0.18, (share - 0.26) * 1.0)
                        elif share < 0.05:
                            r += 0.14
            rewards.append(round(max(-3.0, min(2.4, r)), 4))

        div_state["b"] += 1
        if div_state["b"] % 10 == 0:
            n = max(1, len(outs))
            mr = sum(rewards) / n
            hyg = sum(1 for o in outs if o["hygiene_ok"]) / n * 100.0
            bp = sum(1 for o in outs if o["bad_param"]) / n * 100.0
            iff = sum(1 for o in outs if o["if_fail"]) / n * 100.0
            fa = [a for al in div_state["st_amps"] for a in al]
            fp = [p for pl in div_state["st_plugins"] for p in pl]
            if fp and fa and len(div_state["st_plugins"]) >= 80:
                up = len(set(fp))
                ta, tc = Counter(fa).most_common(1)[0]
                ts = tc / max(1, len(div_state["st_amps"]))
                print(f"  [V8.1 b={div_state['b']}] R={mr:+.3f} | hyg={hyg:.1f}% | badp={bp:.1f}% | if_fail={iff:.1f}% | uniq={up}, top_amp={ta}({ts*100:.1f}%)", flush=True)
                if div_state["b"] >= 50 and (up < args.min_unique_plugins or ts > args.max_top_amp_share):
                    div_state["stop"] = True
                    div_state["why"] = f"uniq={up}, {ta}={ts:.2f}"
            else:
                print(f"  [V8.1 b={div_state['b']}] R={mr:+.3f} | hyg={hyg:.1f}% | badp={bp:.1f}% | if_fail={iff:.1f}%", flush=True)
        return rewards

    class GuardCB(TrainerCallback):
        def on_step_end(self, args_cb, state, control, **kwargs):
            trig = 1 if div_state["stop"] else 0
            if dist.is_available() and dist.is_initialized():
                dev = torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', '0'))}")
                t = torch.tensor([trig], dtype=torch.int32, device=dev)
                dist.all_reduce(t, op=dist.ReduceOp.MAX)
                trig = int(t.item())
            if trig:
                if rank == 0:
                    print(f"[V8.1 GUARD] Early stop at step {state.global_step}: {div_state['why']}", flush=True)
                control.should_training_stop = True
            return control

    class AnchoredTrainer(GRPOTrainer):
        def __init__(self, *ta, sft_mix_weight: float = 0.22, sft_sampler=None, **tk):
            super().__init__(*ta, **tk)
            self.sft_mix_weight = float(sft_mix_weight)
            self.sft_sampler = sft_sampler

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            gl = super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
            if self.sft_mix_weight > 0.0 and self.sft_sampler is not None and model.training:
                sl = model(**self.sft_sampler.next_batch(self.accelerator.device)).loss
                return gl + self.sft_mix_weight * sl
            return gl

    cfg_kw: Dict[str, Any] = dict(
        output_dir=args.output_dir, num_train_epochs=1.0, max_steps=args.max_steps,
        learning_rate=args.lr, lr_scheduler_type="cosine", warmup_steps=15,
        per_device_train_batch_size=4, gradient_accumulation_steps=args.grad_accum,
        num_generations=args.num_generations, max_completion_length=896, temperature=0.85,
        beta=args.beta, loss_type="dapo", scale_rewards="batch", mask_truncated_completions=True,
        bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False, logging_steps=5, save_strategy="steps", save_steps=80,
        save_total_limit=3, report_to="none", seed=args.seed,
    )
    sig = inspect.signature(GRPOConfig.__init__).parameters
    if "epsilon_high" in sig:
        cfg_kw["epsilon_high"] = 0.28
    if "max_prompt_length" in sig:
        cfg_kw["max_prompt_length"] = 2048

    trainer = AnchoredTrainer(
        model=args.sft_model, processing_class=tok, reward_funcs=[v81_reward],
        args=GRPOConfig(**cfg_kw), train_dataset=ds_tr, callbacks=[GuardCB()],
        sft_mix_weight=args.sft_mix_weight, sft_sampler=sft_anchor,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    if trainer.is_world_process_zero():
        tok.save_pretrained(args.output_dir)
        print(f"[V8.1 On-Policy GRPO] SAVED -> {args.output_dir}", flush=True)
    reward_pool.shutdown(wait=False)


if __name__ == "__main__":
    main()
