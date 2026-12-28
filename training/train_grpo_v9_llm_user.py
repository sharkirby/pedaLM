#!/usr/bin/env python3
"""
V9 Online Interactive Multi-Turn GRPO with Acoustic-Grounded LLM-as-User (P1-1 / Mode B).

True On-Policy Multi-Turn RL (K <= 3 interactive turns per episode):
  - Co-resident architecture on 2x RTX 5090 (32GB each):
      * Local vLLM Qwen3.8-27B-FP8 (TP=2, gpu-mem=0.56, :8008) as $0 Acoustic-Grounded User Simulator
      * Policy Qwen3-0.6B (bf16 + grad checkpointing) on cuda:0 (~6.5 GB)
      * Frozen Reference Qwen3-0.6B + larger_clap_music_and_speech on cuda:1 (~2.0 GB)
  - 50% Scenario A (Scratch -> 3-Turn Sculpt) + 50% Scenario B (Board-Edit -> 3-Turn Converge)
  - Turn-Decomposed Discounted Return-to-Go G_t (gamma=0.85) with Episode-Group Normalization:
      * Per-turn verifiable LV2 DSP rewards (Clean-121 hygiene + CoT faithfulness + potential-based
        Phi & CLAP progress + deterministic LLM-User direction obedience + overshoot recovery)
      * Terminal trajectory convergence plateau + CLAP + early-convergence speed bonus
  - Clean Domain-Agnostic Anti-Collapse (ZERO hardcoded AMP lists or magic thresholds!):
      1. Satisficing Plateau (Phi <= 0.13 flat-top)
      2. Prior-Normalized Marginal Bonus across ALL Clean-121 plugins: -λ * clip(log(π̄/π̄_ref), -1, 1)
      3. Feasible-Set Group Diversity (within-group Jaccard penalty among feasible candidates)
      4. Light Forward-KL SFT Anchor (sft_mix=0.08) + DAPO Clip-Higher (eps_low=0.20, eps_high=0.28)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_level_calib as calib  # type: ignore
import lv2_engine_linux as eng  # type: ignore
import lv2_rl_env as env  # type: ignore
import sp_dsl  # type: ignore
from build_v8_multiturn_sft import (  # type: ignore
    check_cot_faithfulness,
    detect_dead_dry_blocks,
    is_bare_non_amp_chain,
)
from llm_user_sim import (  # type: ignore
    PERSONAS,
    QwenAcousticUserSim,
    board_is_dry,
    compute_acoustic_gap,
    verify_phys_axes_obedience,
)
from pack_sft_dataset import format_multi_turn_user_msg, get_system_prompt  # type: ignore
from train_grpo_v8_multiturn import _detect_think_loop, _load_registry  # type: ignore

CLAP_DIR = "/data/local/models/larger_clap_music_and_speech"
_WORKER_HOST = None
_WORKER_REG = None


def _init_lv2_worker():
    global _WORKER_HOST, _WORKER_REG
    _WORKER_HOST = eng.LV2LinuxEngine(force_rebuild=False)
    _WORKER_REG = _load_registry()


def _eval_turn_lv2_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    """Parallel CPU worker: parses SP-DSL, runs Clean-121 hygiene + CoT faith + calibrated LV2 render."""
    global _WORKER_HOST, _WORKER_REG
    if _WORKER_HOST is None:
        _init_lv2_worker()
    host = _WORKER_HOST
    reg = _WORKER_REG

    text = job["text"].strip()
    di_key = job["di_key"]
    is_scratch_t1 = bool(job["is_scratch_t1"])
    prev_blocks = job.get("prev_blocks") or []

    out: Dict[str, Any] = {
        "idx": job["idx"],
        "parse_ok": False,
        "hygiene_ok": False,
        "undef_node": False,
        "bad_param": False,
        "dead_fx": False,
        "cot_unfaithful": False,
        "lv2_ok": False,
        "hyg_pen": 2.0,
        "cot_score": -0.5,
        "board": None,
        "blocks": [],
        "plugins": [],
        "clean_dsl": "",
        "audio": None,
        "metrics": None,
        "sr": 48000,
        "act_sec": 3.0,
    }

    think_loop = _detect_think_loop(text)
    dsl_code = sp_dsl.extract_sp_dsl_code(text)
    if not dsl_code:
        return out
    board, _ = sp_dsl.extract_board_from_text(text, allow_json_fallback=False)
    if board is None or not board.get("blocks"):
        return out

    out["parse_ok"] = True
    blocks = board["blocks"]
    used_names = [str(b.get("plugin", "")).strip() for b in blocks]
    out["board"] = board
    out["blocks"] = blocks
    out["plugins"] = used_names
    out["clean_dsl"] = sp_dsl.format_sp_dsl_fenced(sp_dsl.board_json_to_sp_dsl(board, omit_defaults=True))

    n_undef = n_zombie = n_dup = n_legacy = n_case = 0
    n_bad_param = n_fixed_param = n_oob_param = n_non_core = 0
    fused_syntax = False
    for line in dsl_code.splitlines():
        m_p = re.search(r"\(([^)]*)\)", line)
        if m_p and m_p.group(1).strip():
            for tok in m_p.group(1).split(","):
                tok = tok.strip()
                if tok and "=" not in tok:
                    fused_syntax = True

    for b in blocks:
        nm = str(b.get("plugin", "")).strip()
        if nm in reg["active"]:
            pass
        elif nm in reg["zombies"]:
            n_zombie += 1
        elif nm in reg["dup_map"] or nm.lower() in reg["dup_lower"]:
            n_dup += 1
        elif nm in reg["legacy_map"] or nm.lower() in reg["legacy_lower"]:
            n_legacy += 1
        elif nm.lower() in reg["active_lower"]:
            n_case += 1
        else:
            n_undef += 1

        try:
            meta = host.resolve(nm)
        except Exception:
            if nm not in reg["zombies"]:
                n_undef += 1
            continue
        fixed_p = set((meta.get("fixed_params") or {}).keys())
        allowed_core = reg["core_knobs"].get(nm)
        by_sym = {p["symbol"]: p for p in meta["ports"] if p["kind"] == eng.PORT_CTRL_IN}
        for k, v in (b.get("params") or {}).items():
            pi = by_sym.get(str(k).strip())
            if pi is None:
                n_bad_param += 1
                continue
            if pi["symbol"] in fixed_p:
                n_fixed_param += 1
                continue
            try:
                fv = float(v)
                if not math.isfinite(fv):
                    n_bad_param += 1
                    continue
            except Exception:
                n_bad_param += 1
                continue
            lo, hi = pi.get("min"), pi.get("max")
            if (lo is not None and fv < float(lo) - 1e-3) or (hi is not None and fv > float(hi) + 1e-3):
                n_oob_param += 1
            if allowed_core is not None and pi["symbol"] not in allowed_core:
                n_non_core += 1

    out["undef_node"] = bool(n_undef > 0 or n_zombie > 0)
    out["bad_param"] = bool(n_bad_param > 0 or n_fixed_param > 0 or n_oob_param > 0 or fused_syntax)
    if out["undef_node"]:
        return out

    dead_issues = detect_dead_dry_blocks(blocks)
    bare_st = is_scratch_t1 and is_bare_non_amp_chain(blocks)
    out["dead_fx"] = bool(dead_issues)

    hyg_pen = min(
        2.4,
        1.0 * n_dup + 0.8 * n_legacy + 0.35 * n_case
        + 0.75 * n_bad_param + 0.75 * n_fixed_param + 0.85 * n_oob_param + 0.30 * n_non_core
        + (0.80 if fused_syntax else 0.0)
        + (1.00 if think_loop else 0.0)
        + (0.85 if dead_issues else 0.0)
        + (0.85 if bare_st else 0.0),
    )
    out["hyg_pen"] = round(float(hyg_pen), 4)
    out["hygiene_ok"] = (hyg_pen == 0.0)

    # CoT <-> DSL Faithfulness
    m_cot = re.search(r"<think>(.*?)</think>", text, flags=re.S)
    cot = m_cot.group(1).strip() if m_cot else ""
    faith_issues = check_cot_faithfulness(cot, prev_blocks, blocks, reg["active"], host) if (cot and not think_loop) else ["missing_cot"]
    out["cot_unfaithful"] = bool(faith_issues)
    if faith_issues:
        out["cot_score"] = -0.75
    else:
        covered = sum(1 for nm in used_names if nm in cot)
        out["cot_score"] = 0.12 if (35 <= len(cot) <= 950 and covered == len(used_names)) else (-0.15 if covered < len(used_names) else 0.05)

    # Calibrated LV2 Render
    pr = calib.validate_and_render_calibrated(board, di_key=di_key, input_trim_db=0.0)
    if not pr.get("ok"):
        return out
    out["lv2_ok"] = True
    out["audio"] = pr["audio"].astype(np.float32)
    out["metrics"] = pr["metrics"]
    out["sr"] = pr["sr"]
    out["act_sec"] = pr["act_sec"]
    return out


def _render_ref_worker(job: Tuple[str, Dict[str, Any], str]) -> Tuple[str, Optional[Dict[str, Any]]]:
    global _WORKER_HOST
    if _WORKER_HOST is None:
        _init_lv2_worker()
    key, board, di_key = job
    r = calib.validate_and_render_calibrated(board, di_key=di_key, input_trim_db=0.0)
    if not r.get("ok"):
        return key, None
    return key, {"audio": r["audio"].astype(np.float32), "metrics": r["metrics"], "sr": r["sr"], "act_sec": r["act_sec"]}


class FastCLAP:
    def __init__(self, device: str = "cuda:1"):
        from transformers import ClapModel, ClapProcessor

        self.dev = torch.device(device if torch.cuda.is_available() else "cpu")
        self.proc = ClapProcessor.from_pretrained(CLAP_DIR)
        self.model = ClapModel.from_pretrained(CLAP_DIR).to(self.dev).eval()

    @torch.no_grad()
    def embed(self, items: List[Tuple[np.ndarray, int, float]]) -> np.ndarray:
        if not items:
            return np.zeros((0, 512), dtype=np.float32)
        wavs = [calib.loudness_norm_body_mono(a, sr=sr, act_sec=act, target_rms_db=-18.0) for a, sr, act in items]
        embs = []
        for i in range(0, len(wavs), 16):
            inp = self.proc(audio=wavs[i : i + 16], sampling_rate=48000, return_tensors="pt", padding=True).to(self.dev)
            f = self.model.get_audio_features(**inp)
            if not isinstance(f, torch.Tensor):
                f = f.pooler_output
            f = F.normalize(f.float(), dim=-1)
            embs.append(f.cpu().numpy())
        return np.concatenate(embs, axis=0)


def _satisficing_phi(phi: float, plateau: float = 0.13, zero_at: float = 0.40, max_r: float = 1.35) -> float:
    if phi <= plateau:
        return max_r
    if phi < zero_at:
        return max_r * (zero_at - phi) / (zero_at - plateau)
    return -0.75 * min(1.0, (phi - zero_at) / 0.25)


def _jaccard(a: List[str], b: List[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(1, len(sa | sb))


def _token_logprobs_for_response(
    model,
    prompt_ids: List[int],
    resp_ids: List[int],
    device: torch.device,
) -> torch.Tensor:
    """Computes exact per-token log P(resp_t | prompt, resp_<t) on `device`. Shape: (len(resp_ids),)."""
    full = prompt_ids + resp_ids
    inp = torch.tensor([full], dtype=torch.long, device=device)
    logits = model(input_ids=inp, use_cache=False).logits[0]  # (L, V)
    p_len = len(prompt_ids)
    # Token at position p_len + k is predicted from logits[p_len + k - 1]
    shift_logits = logits[p_len - 1 : p_len + len(resp_ids) - 1].float()
    shift_labels = inp[0, p_len : p_len + len(resp_ids)]
    log_p = F.log_softmax(shift_logits, dim=-1)
    tok_lp = log_p.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
    return tok_lp


def load_training_pools(
    st_path: Path,
    mt_path: Path,
    n_st_pool: int = 320,
    n_mt_pool: int = 320,
    seed: int = 20261221,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, float]]:
    rng = random.Random(seed)
    st_all = [json.loads(l) for l in st_path.open(encoding="utf-8") if l.strip()]
    mt_all = [json.loads(l) for l in mt_path.open(encoding="utf-8") if l.strip()]

    # Compute exact SFT marginal plugin prior π̄_ref(a) across ALL single-turn training boards
    prior_cnt = Counter()
    total_occ = 0
    for r in st_all:
        for b in r["target_pedalboard_json"].get("blocks", []):
            prior_cnt[b["plugin"]] += 1
            total_occ += 1
    prior_dist = {k: v / max(1, total_occ) for k, v in prior_cnt.items()}

    # Stratified sample ST episodes
    by_st = defaultdict(list)
    for r in st_all:
        by_st[r.get("style_bucket", "other")].append(r)
    for k in by_st:
        rng.shuffle(by_st[k])
    st_pool = []
    bks = sorted(by_st.keys())
    bi = 0
    while len(st_pool) < n_st_pool and any(by_st[b] for b in bks):
        b = bks[bi % len(bks)]
        if by_st[b]:
            r = by_st[b].pop()
            dk = calib.select_di_key(r.get("instrument_family", "electric guitar"), r.get("style_bucket", ""))
            st_pool.append({
                "ep_id": f"st__{r['sample_id']}",
                "scenario": "scratch",
                "style_bucket": r.get("style_bucket", "other"),
                "instrument_family": r.get("instrument_family", "electric guitar"),
                "di_key": dk,
                "u1": r["user_prompt"].strip(),
                "goal_desc": r["user_prompt"].strip(),
                "prev_board": None,
                "target_board": r["target_pedalboard_json"],
            })
        bi += 1

    # Stratified sample MT episodes (prioritizing tier1_param, tier2_slot_swap, tier3_add_remove, tier4/5!)
    by_mt = defaultdict(list)
    for r in mt_all:
        by_mt[r.get("edit_tier", "other")].append(r)
    for k in by_mt:
        rng.shuffle(by_mt[k])
    mt_pool = []
    tiers = sorted(by_mt.keys())
    ti = 0
    while len(mt_pool) < n_mt_pool and any(by_mt[t] for t in tiers):
        t = tiers[ti % len(tiers)]
        if by_mt[t]:
            r = by_mt[t].pop()
            dk = calib.select_di_key(r.get("instrument_family", "electric guitar"), r.get("style_bucket", ""))
            mt_pool.append({
                "ep_id": f"mt__{r['pair_id']}",
                "scenario": "edit",
                "edit_tier": t,
                "style_bucket": r.get("style_bucket", "other"),
                "instrument_family": r.get("instrument_family", "electric guitar"),
                "di_key": dk,
                "u1": r["user_followup"].strip(),
                "goal_desc": f"从初始音色出发实现：{r['user_followup'].strip()}",
                "prev_board": r["prev_pedalboard_json"],
                "target_board": r["updated_pedalboard_json"],
            })
        ti += 1

    return st_pool, mt_pool, prior_dist


class SFTAnchorLoader:
    def __init__(self, path: Path, tok, max_len: int = 2048, seed: int = 42):
        self.rows = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
        self.tok = tok
        self.max_len = max_len
        self.rng = random.Random(seed)
        self.order = list(range(len(self.rows)))
        self.rng.shuffle(self.order)
        self.pos = 0

    def next_pair(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.pos >= len(self.order):
            self.rng.shuffle(self.order)
            self.pos = 0
        row = self.rows[self.order[self.pos]]
        self.pos += 1
        p_msgs = row.get("prompt") or row["messages"][:-1]
        c_msgs = row.get("completion") or row["messages"][-1:]
        p_txt = self.tok.apply_chat_template(p_msgs, tokenize=False, add_generation_prompt=True)
        f_txt = self.tok.apply_chat_template(p_msgs + c_msgs, tokenize=False, add_generation_prompt=False)
        p_ids = self.tok(p_txt, add_special_tokens=False)["input_ids"]
        f_ids = self.tok(f_txt, add_special_tokens=False)["input_ids"][: self.max_len]
        p_len = min(len(p_ids), len(f_ids))
        inp = torch.tensor([f_ids], dtype=torch.long, device=device)
        lbl = torch.tensor([[-100] * p_len + f_ids[p_len:]], dtype=torch.long, device=device)
        return inp, lbl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-model", default=str(ROOT / "checkpoints/qwen3_0.6b_grpo_v8_1_onpolicy"))
    ap.add_argument("--ref-model", default=str(ROOT / "checkpoints/qwen3_0.6b_grpo_v8_1_onpolicy"))
    ap.add_argument("--output-dir", default=str(ROOT / "checkpoints/qwen3_0.6b_grpo_v9_llm_user"))
    ap.add_argument("--train-st", default=str(ROOT / "dataset/v8_multiturn_sp_dsl/train_single_turn.jsonl"))
    ap.add_argument("--train-mt", default=str(ROOT / "dataset/v8_multiturn_sp_dsl/train_multi_turn.jsonl"))
    ap.add_argument("--packed-sft", default=str(ROOT / "dataset/packed_qwen06b_v8_multiturn_sp/train.jsonl"))
    ap.add_argument("--max-steps", type=int, default=80)
    ap.add_argument("--episodes-per-step", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=3)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=7e-7)
    ap.add_argument("--beta", type=float, default=0.06)
    ap.add_argument("--gamma", type=float, default=0.85)
    ap.add_argument("--eps-low", type=float, default=0.20)
    ap.add_argument("--eps-high", type=float, default=0.28)
    ap.add_argument("--sft-mix-weight", type=float, default=0.08)
    ap.add_argument("--marginal-bal-lambda", type=float, default=0.14)
    ap.add_argument("--group-div-alpha", type=float, default=0.16)
    ap.add_argument("--temperature", type=float, default=0.80)
    ap.add_argument("--max-new-tokens", type=int, default=576)
    ap.add_argument("--lv2-workers", type=int, default=8)
    ap.add_argument("--policy-device", default="cuda:0")
    ap.add_argument("--ref-device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=20261221)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sys_prompt = get_system_prompt("sp_dsl")

    # 1. Verify Qwen3.8-27B User Simulator health
    user_sim = QwenAcousticUserSim(max_workers=24)
    assert user_sim.health_check(), "Local Qwen3.8-27B-FP8 User Simulator (:8008) is not reachable!"
    print("[V9] Local Qwen3.8-27B-FP8 User Simulator (:8008) READY!", flush=True)

    # 2. Load training episode pools + exact SFT marginal prior π̄_ref(a)
    st_pool, mt_pool, prior_dist = load_training_pools(Path(args.train_st), Path(args.train_mt), seed=args.seed)
    print(f"[V9] Loaded episode pools: Scratch={len(st_pool)}, Edit={len(mt_pool)}, PriorVocab={len(prior_dist)}", flush=True)

    # 3. Pre-render reference targets & prev boards in parallel
    t_pre = time.time()
    clap = FastCLAP(device=args.ref_device)
    ref_pool = ProcessPoolExecutor(max_workers=args.lv2_workers, initializer=_init_lv2_worker)

    ref_jobs: List[Tuple[str, Dict[str, Any], str]] = []
    for ep in st_pool + mt_pool:
        ref_jobs.append((f"tgt::{ep['ep_id']}", ep["target_board"], ep["di_key"]))
        if ep["prev_board"] is not None:
            ref_jobs.append((f"prev::{ep['ep_id']}", ep["prev_board"], ep["di_key"]))
    ref_cache = {k: v for k, v in ref_pool.map(_render_ref_worker, ref_jobs) if v is not None}

    # Filter pools to valid cached refs and precompute CLAP embeddings for all targets
    st_pool = [ep for ep in st_pool if f"tgt::{ep['ep_id']}" in ref_cache]
    mt_pool = [ep for ep in mt_pool if f"tgt::{ep['ep_id']}" in ref_cache and f"prev::{ep['ep_id']}" in ref_cache]
    all_eps = st_pool + mt_pool
    tgt_embs = clap.embed([(ref_cache[f"tgt::{ep['ep_id']}"]["audio"], ref_cache[f"tgt::{ep['ep_id']}"]["sr"], ref_cache[f"tgt::{ep['ep_id']}"]["act_sec"]) for ep in all_eps])
    for ep, emb in zip(all_eps, tgt_embs):
        ref_cache[f"tgt::{ep['ep_id']}"]["emb"] = emb
    prev_mt_embs = clap.embed([(ref_cache[f"prev::{ep['ep_id']}"]["audio"], ref_cache[f"prev::{ep['ep_id']}"]["sr"], ref_cache[f"prev::{ep['ep_id']}"]["act_sec"]) for ep in mt_pool])
    for ep, emb in zip(mt_pool, prev_mt_embs):
        ref_cache[f"prev::{ep['ep_id']}"]["emb"] = emb
    print(f"[V9] Pre-rendered & CLAP-cached {len(st_pool)} Scratch + {len(mt_pool)} Edit episodes in {time.time()-t_pre:.1f}s", flush=True)

    # 4. Load Policy (cuda:0) and Frozen Ref (cuda:1)
    pol_dev = torch.device(args.policy_device)
    ref_dev = torch.device(args.ref_device)
    tok = AutoTokenizer.from_pretrained(args.init_model, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    policy = AutoModelForCausalLM.from_pretrained(args.init_model, dtype=torch.bfloat16).to(pol_dev)
    ref_model = AutoModelForCausalLM.from_pretrained(args.ref_model, dtype=torch.bfloat16).to(ref_dev).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=0.01)
    sft_loader = SFTAnchorLoader(Path(args.packed_sft), tok, seed=args.seed)

    # Rolling window of ALL plugins used in feasible Scratch T1 outputs (for Prior-Normalized Marginal Bonus)
    marginal_window: deque = deque(maxlen=240)
    rng = random.Random(args.seed + 7)
    st_idx = 0
    mt_idx = 0
    rng.shuffle(st_pool)
    rng.shuffle(mt_pool)

    history_log: List[Dict[str, Any]] = []
    t_train_start = time.time()

    for step in range(1, args.max_steps + 1):
        t_step = time.time()
        # Cosine LR schedule with 10% linear warmup
        warmup_steps = max(4, int(0.10 * args.max_steps))
        if step <= warmup_steps:
            cur_lr = args.lr * (step / warmup_steps)
        else:
            prog_lr = (step - warmup_steps) / max(1, args.max_steps - warmup_steps)
            cur_lr = args.lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog_lr)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        # Sample B_ep episodes (50% Scratch, 50% Edit)
        n_st_step = args.episodes_per_step // 2
        n_mt_step = args.episodes_per_step - n_st_step
        batch_eps: List[Dict[str, Any]] = []
        for _ in range(n_st_step):
            if st_idx >= len(st_pool):
                rng.shuffle(st_pool)
                st_idx = 0
            batch_eps.append(st_pool[st_idx])
            st_idx += 1
        for _ in range(n_mt_step):
            if mt_idx >= len(mt_pool):
                rng.shuffle(mt_pool)
                mt_idx = 0
            batch_eps.append(mt_pool[mt_idx])
            mt_idx += 1

        # Initialize B_ep * G trajectories
        trajs: List[Dict[str, Any]] = []
        for ep_i, ep in enumerate(batch_eps):
            tr = ref_cache[f"tgt::{ep['ep_id']}"]
            tgt_is_dry = board_is_dry(ep["target_board"])
            pr0 = ref_cache.get(f"prev::{ep['ep_id']}")
            if ep["scenario"] == "edit" and pr0 is not None:
                init_user_msg = format_multi_turn_user_msg(ep["prev_board"], ep["u1"], fmt="sp_dsl")
                d0 = env.composite_sound_matching_distance(pr0["audio"], pr0["metrics"], tr["audio"], tr["metrics"], tr["sr"], tr["act_sec"])
                init_phi = float(d0["phi"])
                init_clap = float(np.dot(pr0["emb"], tr["emb"]))
                init_metrics = pr0["metrics"]
                init_blocks = ep["prev_board"]["blocks"]
            else:
                init_user_msg = ep["u1"]
                init_phi = None
                init_clap = None
                init_metrics = None
                init_blocks = []

            for g_i in range(args.group_size):
                trajs.append({
                    "ep_i": ep_i,
                    "g_i": g_i,
                    "ep": ep,
                    "persona": PERSONAS[(step * 7 + ep_i * 3 + g_i) % len(PERSONAS)],
                    "tgt_ref": tr,
                    "tgt_is_dry": tgt_is_dry,
                    "msgs": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": init_user_msg},
                    ],
                    "user_msgs_raw": [ep["u1"]],
                    "done": False,
                    "converged_turn": None,
                    "turns": [],  # list of dicts with prompt_ids, resp_ids, r_turn, ...
                    "last_phi": init_phi,
                    "last_clap": init_clap,
                    "last_metrics": init_metrics,
                    "last_blocks": init_blocks,
                    "pending_axes": [],
                    "pending_must_rem": [],
                    "pending_overshoot": False,
                })

        # --- ONLINE MULTI-TURN ROLLOUT (Turns 1 .. K) ---
        policy.eval()
        policy.gradient_checkpointing_disable()
        for turn in range(1, args.max_turns + 1):
            active = [tj for tj in trajs if not tj["done"]]
            if not active:
                break

            prompts_txt = [tok.apply_chat_template(tj["msgs"], tokenize=False, add_generation_prompt=True) for tj in active]
            enc = tok(prompts_txt, return_tensors="pt", padding=True, truncation=True, max_length=2400).to(pol_dev)
            in_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                gen_ids = policy.generate(
                    **enc,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=0.92,
                    pad_token_id=tok.pad_token_id,
                    use_cache=True,
                )

            # Extract exact per-sample unpadded prompt_ids & response_ids
            gen_texts: List[str] = []
            turn_prompt_ids: List[List[int]] = []
            turn_resp_ids: List[List[int]] = []
            for j in range(len(active)):
                attn = enc["attention_mask"][j].bool()
                p_ids = enc["input_ids"][j][attn].tolist()
                r_raw = gen_ids[j, in_len:].tolist()
                # Trim trailing pad_token_id after first eos
                r_clean: List[int] = []
                for tid in r_raw:
                    r_clean.append(tid)
                    if tid == tok.eos_token_id:
                        break
                if not r_clean:
                    r_clean = [tok.eos_token_id]
                turn_prompt_ids.append(p_ids)
                turn_resp_ids.append(r_clean)
                gen_texts.append(tok.decode(r_clean, skip_special_tokens=True))

            # Parallel LV2 DSP + Hygiene + CoT Faithfulness
            lv2_jobs = [
                {
                    "idx": j,
                    "text": gen_texts[j],
                    "di_key": active[j]["ep"]["di_key"],
                    "is_scratch_t1": (active[j]["ep"]["scenario"] == "scratch" and turn == 1),
                    "prev_blocks": active[j]["last_blocks"],
                }
                for j in range(len(active))
            ]
            lv2_outs = list(ref_pool.map(_eval_turn_lv2_worker, lv2_jobs))

            # Batch CLAP embedding on cuda:1
            valid_js = [j for j, o in enumerate(lv2_outs) if o["lv2_ok"]]
            clap_sims: Dict[int, float] = {}
            if valid_js:
                embs = clap.embed([(lv2_outs[j]["audio"], lv2_outs[j]["sr"], lv2_outs[j]["act_sec"]) for j in valid_js])
                for k, j in enumerate(valid_js):
                    clap_sims[j] = float(np.dot(embs[k], active[j]["tgt_ref"]["emb"]))

            # Score each turn & prepare Qwen3.8-27B User Simulator calls
            user_reqs: List[Tuple[int, Dict[str, Any]]] = []
            for j, (tj, lo) in enumerate(zip(active, lv2_outs)):
                tr = tj["tgt_ref"]
                if not lo["lv2_ok"]:
                    r_t = -2.2 if lo["undef_node"] else (-1.8 - 0.3 * lo["hyg_pen"])
                    tj["turns"].append({
                        "turn": turn, "prompt_ids": turn_prompt_ids[j], "resp_ids": turn_resp_ids[j],
                        "r_turn": float(r_t), "lv2_ok": False, "hygiene_ok": False,
                        "cot_faithful": False, "phi": None, "clap": None, "plugins": lo["plugins"],
                        "dir_score": None, "inverted": False, "feasible_st1": False,
                    })
                    tj["done"] = True
                    continue

                d_gt = env.composite_sound_matching_distance(lo["audio"], lo["metrics"], tr["audio"], tr["metrics"], tr["sr"], tr["act_sec"])
                phi_cur = float(d_gt["phi"])
                clap_cur = clap_sims.get(j, 0.80)

                # Turn reward computation
                is_scratch_t1 = (tj["ep"]["scenario"] == "scratch" and turn == 1)
                dir_score = None
                any_inv = False
                if is_scratch_t1:
                    r_ac = _satisficing_phi(phi_cur, plateau=0.13, zero_at=0.40, max_r=1.25)
                    r_cl = 0.55 * max(-0.4, min(1.0, (clap_cur - 0.78) / 0.20))
                    r_t = r_ac + r_cl + lo["cot_score"] - lo["hyg_pen"]
                else:
                    # Potential-based acoustic progress + CLAP progress + LLM-User direction obedience
                    prev_phi = tj["last_phi"] if tj["last_phi"] is not None else phi_cur
                    prev_clap = tj["last_clap"] if tj["last_clap"] is not None else clap_cur
                    d_phi = max(-0.25, min(0.30, prev_phi - phi_cur))
                    d_clap = max(-0.12, min(0.18, clap_cur - prev_clap))
                    r_prog = 2.8 * d_phi + 1.6 * d_clap

                    # Check no-op
                    prev_c = [{"plugin": b["plugin"], "params": b.get("params", {})} for b in tj["last_blocks"]]
                    cur_c = [{"plugin": b["plugin"], "params": b.get("params", {})} for b in lo["blocks"]]
                    if prev_c == cur_c:
                        r_dir_term = -0.55
                    else:
                        if turn >= 2 and tj["last_metrics"] is not None and (tj["pending_axes"] or tj["pending_must_rem"]):
                            dir_score, any_inv = verify_phys_axes_obedience(
                                tj["last_metrics"], lo["metrics"], tj["pending_axes"], tj["pending_must_rem"], lo["plugins"]
                            )
                            r_dir_term = 0.65 * dir_score - (0.55 if any_inv else 0.0)
                        else:
                            # Scenario B Turn 1: verify direction against u1 via env.verify_text_edit_direction
                            if tj["last_metrics"] is not None:
                                da, dt = 0.05, 0.05
                                ds1, _ = env.verify_text_edit_direction(tj["ep"]["u1"], tj["last_metrics"], lo["metrics"], da, dt)
                                dir_score = float(ds1)
                                any_inv = dir_score < -0.35
                                r_dir_term = 0.55 * dir_score - (0.45 if any_inv else 0.0)
                            else:
                                r_dir_term = 0.0

                        # Overshoot recovery bonus
                        if tj["pending_overshoot"] and phi_cur < prev_phi - 0.008:
                            r_dir_term += 0.35

                    # Preservation bonus only when actually moving in the right direction
                    pres_bonus = 0.0
                    if prev_c != cur_c and (d_phi > 0.004 or (dir_score is not None and dir_score > 0.15)):
                        prev_p_set = {b["plugin"] for b in prev_c}
                        cur_p_set = {b["plugin"] for b in cur_c}
                        overlap = len(prev_p_set & cur_p_set) / max(1, len(prev_p_set))
                        pres_bonus = 0.20 * overlap

                    r_t = r_prog + r_dir_term + pres_bonus + lo["cot_score"] - lo["hyg_pen"]

                gap = compute_acoustic_gap(
                    lo["metrics"], tr["metrics"], phi_cur, clap_cur=clap_cur,
                    prev_metrics=tj["last_metrics"], phi_prev=tj["last_phi"],
                    cur_plugins=lo["plugins"], tgt_is_dry=tj["tgt_is_dry"],
                )
                feasible_st1 = bool(is_scratch_t1 and lo["hygiene_ok"] and (not lo["cot_unfaithful"]) and phi_cur <= 0.24)

                tj["turns"].append({
                    "turn": turn,
                    "prompt_ids": turn_prompt_ids[j],
                    "resp_ids": turn_resp_ids[j],
                    "r_turn": float(r_t),
                    "lv2_ok": True,
                    "hygiene_ok": lo["hygiene_ok"],
                    "cot_faithful": not lo["cot_unfaithful"],
                    "phi": phi_cur,
                    "clap": clap_cur,
                    "plugins": lo["plugins"],
                    "dir_score": dir_score,
                    "inverted": any_inv,
                    "feasible_st1": feasible_st1,
                })

                # Update conversation history with clean fenced SP-DSL
                tj["msgs"].append({"role": "assistant", "content": lo["clean_dsl"]})
                tj["last_phi"] = phi_cur
                tj["last_clap"] = clap_cur
                tj["last_metrics"] = lo["metrics"]
                tj["last_blocks"] = lo["blocks"]
                tj["pending_axes"] = gap["expected_phys_axes"]
                tj["pending_must_rem"] = gap["must_remove_cats"]
                tj["pending_overshoot"] = bool(gap["overshot_axes"])

                if gap["satisfied"]:
                    tj["done"] = True
                    tj["converged_turn"] = turn
                elif turn < args.max_turns:
                    user_reqs.append((j, {
                        "gap": gap,
                        "persona": tj["persona"],
                        "instrument": tj["ep"]["instrument_family"],
                        "goal_desc": tj["ep"]["goal_desc"],
                        "prev_user_msgs": tj["user_msgs_raw"],
                        "turn_idx": turn,
                    }))

            # Call Qwen3.8-27B User Simulator concurrently
            if user_reqs:
                fbs = user_sim.generate_batch([r for _, r in user_reqs])
                for (j, _), fb in zip(user_reqs, fbs):
                    tj = active[j]
                    tj["user_msgs_raw"].append(fb)
                    tj["msgs"].append({"role": "user", "content": fb})

        # --- CLEAN DOMAIN-AGNOSTIC ANTI-COLLAPSE (Prior-Normalized Marginal + Feasible Group Diversity) ---
        # Snapshot rolling marginal distribution across ALL plugins before appending this step
        marg_cnt = Counter(p for pl in marginal_window for p in pl)
        marg_tot = sum(marg_cnt.values())

        # Group feasible Scratch T1 candidates per episode for within-group Jaccard diversity
        st1_by_ep: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for tj in trajs:
            if tj["turns"] and tj["turns"][0].get("feasible_st1"):
                st1_by_ep[tj["ep_i"]].append(tj["turns"][0])

        for ep_i, feas_list in st1_by_ep.items():
            # 1. Within-group Feasible-Set Diversity (Jaccard overlap penalty)
            if len(feas_list) >= 2 and args.group_div_alpha > 0.0:
                for i_f, t0_rec in enumerate(feas_list):
                    mean_jacc = float(np.mean([_jaccard(t0_rec["plugins"], feas_list[k_f]["plugins"]) for k_f in range(len(feas_list)) if k_f != i_f]))
                    t0_rec["r_turn"] -= args.group_div_alpha * mean_jacc
            # 2. Prior-Normalized Marginal Bonus across ALL Clean-121 plugins
            if marg_tot >= 80 and args.marginal_bal_lambda > 0.0:
                eps_m = 1e-3
                for t0_rec in feas_list:
                    plgs = t0_rec["plugins"]
                    if plgs:
                        log_ratios = [
                            max(-1.0, min(1.0, math.log(((marg_cnt[a] / marg_tot) + eps_m) / (prior_dist.get(a, eps_m) + eps_m))))
                            for a in plgs
                        ]
                        t0_rec["r_turn"] -= args.marginal_bal_lambda * float(np.mean(log_ratios))

        for tj in trajs:
            if tj["turns"] and tj["turns"][0].get("feasible_st1") and tj["turns"][0]["plugins"]:
                marginal_window.append(tj["turns"][0]["plugins"])

        # --- TERMINAL REWARD & TURN-DECOMPOSED RETURN-TO-GO G_t ---
        for tj in trajs:
            if not tj["turns"]:
                continue
            last_tr = tj["turns"][-1]
            if last_tr["lv2_ok"] and last_tr["phi"] is not None:
                r_term = _satisficing_phi(last_tr["phi"], plateau=0.13, zero_at=0.40, max_r=1.35)
                if last_tr["clap"] is not None:
                    r_term += 0.80 * max(-0.5, min(1.0, (last_tr["clap"] - 0.78) / 0.20))
                if tj["converged_turn"] is not None:
                    r_term += {1: 0.30, 2: 0.20, 3: 0.10}.get(tj["converged_turn"], 0.05)
            else:
                r_term = -1.0

            T = len(tj["turns"])
            g_acc = r_term
            for idx_t in range(T - 1, -1, -1):
                g_acc = tj["turns"][idx_t]["r_turn"] + args.gamma * g_acc
                tj["turns"][idx_t]["ret_to_go"] = float(g_acc)

        # Episode-Group Advantage Normalization per (ep_i, turn)
        samples: List[Dict[str, Any]] = []
        for ep_i in range(len(batch_eps)):
            ep_trajs = [tj for tj in trajs if tj["ep_i"] == ep_i and tj["turns"]]
            if not ep_trajs:
                continue
            # Baseline fallback from Turn-1 returns across the group
            g1_vals = [tj["turns"][0]["ret_to_go"] for tj in ep_trajs]
            g1_mu, g1_sd = float(np.mean(g1_vals)), float(np.std(g1_vals))
            for turn in range(1, args.max_turns + 1):
                t_recs = [tj["turns"][turn - 1] for tj in ep_trajs if len(tj["turns"]) >= turn]
                if not t_recs:
                    continue
                vals = [r["ret_to_go"] for r in t_recs]
                if len(vals) >= 2 and float(np.std(vals)) > 1e-4:
                    mu, sd = float(np.mean(vals)), float(np.std(vals))
                else:
                    mu, sd = g1_mu, max(g1_sd, 0.25)
                for r in t_recs:
                    adv = max(-3.0, min(3.0, (r["ret_to_go"] - mu) / (sd + 1e-6)))
                    if abs(adv) > 1e-4:
                        samples.append({
                            "prompt_ids": r["prompt_ids"],
                            "resp_ids": r["resp_ids"],
                            "adv": float(adv),
                        })

        if not samples:
            print(f"[V9 step={step:03d}] Skipping update (zero-variance group)", flush=True)
            continue

        # --- PRECOMPUTE OLD LOGPROBS (policy) & REF LOGPROBS (cuda:1) ---
        policy.eval()
        with torch.no_grad():
            for s in samples:
                s["old_lp"] = _token_logprobs_for_response(policy, s["prompt_ids"], s["resp_ids"], pol_dev).detach()
                s["ref_lp"] = _token_logprobs_for_response(ref_model, s["prompt_ids"], s["resp_ids"], ref_dev).to(pol_dev).detach()

        # --- PPO / DAPO MULTI-TURN UPDATE ---
        policy.train()
        policy.gradient_checkpointing_enable()
        n_samp = len(samples)
        last_pg_loss = 0.0
        last_kl = 0.0
        last_sft = 0.0

        for ppo_ep in range(args.ppo_epochs):
            opt.zero_grad(set_to_none=True)
            pg_acc = 0.0
            kl_acc = 0.0
            for s in samples:
                cur_lp = _token_logprobs_for_response(policy, s["prompt_ids"], s["resp_ids"], pol_dev)
                old_lp = s["old_lp"]
                ref_lp = s["ref_lp"]
                ratio = torch.exp(torch.clamp(cur_lp - old_lp, -10.0, 10.0))
                adv_t = torch.tensor(s["adv"], dtype=torch.float32, device=pol_dev)
                surr1 = ratio * adv_t
                surr2 = torch.clamp(ratio, 1.0 - args.eps_low, 1.0 + args.eps_high) * adv_t
                pg_loss = -torch.min(surr1, surr2).mean()

                # Schulman non-negative KL estimator
                log_r = torch.clamp(ref_lp - cur_lp, -10.0, 10.0)
                kl_val = (torch.exp(log_r) - log_r - 1.0).mean()
                loss_i = (pg_loss + args.beta * kl_val) / n_samp
                loss_i.backward()
                pg_acc += float(pg_loss.item()) / n_samp
                kl_acc += float(kl_val.item()) / n_samp

            # Light Forward-KL SFT Anchor on last PPO epoch
            sft_val = 0.0
            if args.sft_mix_weight > 0.0 and ppo_ep == args.ppo_epochs - 1:
                for _ in range(2):
                    s_inp, s_lbl = sft_loader.next_pair(pol_dev)
                    s_loss = policy(input_ids=s_inp, labels=s_lbl, use_cache=False).loss
                    (args.sft_mix_weight * s_loss / 2.0).backward()
                    sft_val += float(s_loss.item()) / 2.0

            grad_norm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0).item())
            opt.step()
            last_pg_loss, last_kl, last_sft = pg_acc, kl_acc, sft_val

        # Step telemetry
        all_t_recs = [r for tj in trajs for r in tj["turns"]]
        t1_phis = [tj["turns"][0]["phi"] for tj in trajs if tj["turns"] and tj["turns"][0]["phi"] is not None]
        fin_phis = [tj["turns"][-1]["phi"] for tj in trajs if tj["turns"] and tj["turns"][-1]["phi"] is not None]
        fin_claps = [tj["turns"][-1]["clap"] for tj in trajs if tj["turns"] and tj["turns"][-1]["clap"] is not None]
        conv_rate = sum(1 for tj in trajs if tj["converged_turn"] is not None) / max(1, len(trajs)) * 100.0
        hyg_rate = sum(1 for r in all_t_recs if r["hygiene_ok"]) / max(1, len(all_t_recs)) * 100.0
        faith_rate = sum(1 for r in all_t_recs if r["cot_faithful"]) / max(1, len(all_t_recs)) * 100.0
        dirs = [r["dir_score"] for r in all_t_recs if r["dir_score"] is not None]
        uniq_m = len(set(p for pl in marginal_window for p in pl))

        row_log = {
            "step": step,
            "lr": round(cur_lr, 9),
            "n_turns_upd": n_samp,
            "t1_phi": round(float(np.mean(t1_phis)), 4) if t1_phis else None,
            "fin_phi": round(float(np.mean(fin_phis)), 4) if fin_phis else None,
            "fin_clap": round(float(np.mean(fin_claps)), 4) if fin_claps else None,
            "conv_pct": round(conv_rate, 1),
            "dir_obey": round(float(np.mean(dirs)), 3) if dirs else None,
            "hyg_pct": round(hyg_rate, 1),
            "faith_pct": round(faith_rate, 1),
            "kl": round(last_kl, 5),
            "sft_loss": round(last_sft, 4),
            "uniq_plg": uniq_m,
            "step_s": round(time.time() - t_step, 1),
        }
        history_log.append(row_log)
        if step == 1 or step % 5 == 0 or step == args.max_steps:
            print(
                f"  [V9 step={step:03d}/{args.max_steps}] turns={n_samp:2d} | "
                f"Phi: T1={row_log['t1_phi']}->Fin={row_log['fin_phi']} | CLAP={row_log['fin_clap']} | "
                f"Conv={row_log['conv_pct']:.1f}% | Dir={row_log['dir_obey']} | "
                f"Hyg={row_log['hyg_pct']:.1f}% Faith={row_log['faith_pct']:.1f}% | "
                f"KL={row_log['kl']:.4f} Uniq={uniq_m} | {row_log['step_s']}s",
                flush=True,
            )

        if step == args.max_steps // 2:
            mid_dir = out_dir / f"checkpoint-step{step}"
            mid_dir.mkdir(parents=True, exist_ok=True)
            policy.save_pretrained(str(mid_dir))
            tok.save_pretrained(str(mid_dir))

    # Save final checkpoint + Clean-121 Trie files
    policy.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    for fn in ("allowed_names.json", "allowed_uris.json"):
        src = Path(args.init_model) / fn
        if src.exists():
            shutil.copy2(src, out_dir / fn)
    (out_dir / "v9_train_log.json").write_text(json.dumps(history_log, ensure_ascii=False, indent=2), encoding="utf-8")
    ref_pool.shutdown(wait=False)
    print(f"[V9 Online Multi-Turn GRPO] DONE in {(time.time()-t_train_start)/60.0:.1f} min -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
