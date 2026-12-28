#!/usr/bin/env python3
"""V12 First-Principles Full-121 Shared-Prefix Online Interactive Multi-Turn GRPO (`auraloss`).

Zero GearRAG in the loop:
  - 80% steps use the exact Canonical Fixed-Order Dense-V12 Full-121 catalog (~18.3k tokens).
  - 20% steps use a freshly sampled Shuffled Hammer-Aliased Full-121 catalog (`12% anon_dev`,
    `8% anon_full`, `include_l0=False`) to reinforce unseen-gear zero-shot acoustic reading!
  - Rollout generation uses `StaticPrefixGenerator` (prefill 18.3k prefix ONCE per step,
    then batched KV-cached rollout generation with ~42ms TTFT!).
  - Exact policy/ref logprobs and PPO backward use `SharedPrefixQwen3ForCausalLM` (bit-exact
    shared-prefix autograd across micro-batches of 6 turns, ~8x faster than naive 19k RL!).
  - Strict acoustic + hygiene reward:
      * Standard `auraloss` (0.5 MR-STFT + 0.5 MelAW, BS.1770 -18 LUFS) + `CLAP` (`music_and_speech`)
      * Multi-turn physical-axis direction obedience + overshoot recovery + untouched preservation
      * Strict hygiene: zero tolerance for `undef_node`, `bad_param`, `dead_fx`, `multi_amp`/`multi_cab`/`multi_reverb`,
        and `guitar_bass_amp` (mixing bass-only amp/cab onto electric guitar)!
      * Anti-collapse: Feasible-Set Jaccard diversity + Prior-Normalized Marginal balance.
"""
from __future__ import annotations

import argparse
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
from typing import Any, Dict, List, Optional, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_level_calib as calib  # type: ignore
import auraloss_full as al  # type: ignore
import lv2_engine_linux as eng  # type: ignore
import lv2_rl_env as env  # type: ignore
import sp_dsl  # type: ignore
from build_v8_multiturn_sft import (  # type: ignore
    check_cot_faithfulness,
    detect_dead_dry_blocks,
    is_bare_non_amp_chain,
)
from dense_catalog_v12 import DenseCatalogV12, render_qwen3_system_prefix  # type: ignore
from hammer_alias import HammerAliasMap, prompt_mentions_real_brand  # type: ignore
from llm_user_sim import (  # type: ignore
    PERSONAS,
    QwenAcousticUserSim,
    board_is_dry,
    compute_acoustic_gap,
    verify_phys_axes_obedience,
)
from shared_prefix_qwen3 import SharedPrefixQwen3ForCausalLM, StaticPrefixGenerator  # type: ignore
from train_grpo_v8_multiturn import _detect_think_loop, _load_registry  # type: ignore
from train_grpo_v9_llm_user import FastCLAP, _jaccard, _render_ref_worker, load_training_pools  # type: ignore
from train_grpo_v11_hammer_auraloss import _aura_dist, _satisficing_aura  # type: ignore
from train_sft_v12_full121 import _collate_suffixes, _tokenize_suffix_pair  # type: ignore

CARD_DIR = ROOT / "card_pipeline/out/cards_v25"
V12_DATA_DIR = ROOT / "dataset/packed_qwen06b_v12_full121_sp"
BASS_ONLY_AMPS = {"GxSVT", "GxVBassPreAmp", "GxCabBass15", "GxAlembic"}

_W_HOST = None
_W_REG = None


def _init_worker_v12():
    global _W_HOST, _W_REG
    _W_HOST = eng.LV2LinuxEngine(force_rebuild=False)
    _W_REG = _load_registry()


def _eval_turn_v12_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    global _W_HOST, _W_REG
    if _W_HOST is None:
        _init_worker_v12()
    host, reg = _W_HOST, _W_REG

    text = job["text"].strip()
    di_key = job["di_key"]
    inst_k = job.get("inst_k", "guitar")
    is_scratch_t1 = bool(job["is_scratch_t1"])
    prev_blocks = job.get("prev_blocks") or []
    h_mode = job.get("h_mode", "real")
    hmap = HammerAliasMap(job.get("dev_to_alias") or {}, job.get("knob_to_alias") or {}, mode=h_mode)

    out: Dict[str, Any] = {
        "idx": job["idx"],
        "parse_ok": False,
        "hygiene_ok": False,
        "undef_node": False,
        "bad_param": False,
        "dead_fx": False,
        "multi_amp": False,
        "guitar_bass_amp": False,
        "cot_unfaithful": False,
        "lv2_ok": False,
        "hyg_pen": 2.0,
        "cot_score": -0.5,
        "board": None,
        "blocks": [],
        "plugins": [],
        "clean_dsl_aliased": "",
        "audio": None,
        "metrics": None,
        "sr": 48000,
        "act_sec": 3.0,
    }

    think_loop = _detect_think_loop(text)
    dsl_code = sp_dsl.extract_sp_dsl_code(text)
    if not dsl_code:
        return out
    raw_board, _ = sp_dsl.extract_board_from_text(text, allow_json_fallback=False)
    if raw_board is None or not raw_board.get("blocks"):
        return out

    if h_mode != "real":
        valid_aliases = {a.lower() for a in hmap.alias_to_dev.keys()}
        for b in raw_board["blocks"]:
            if str(b.get("plugin", "")).strip().lower() not in valid_aliases:
                out["parse_ok"] = True
                out["undef_node"] = True
                return out
    board = hmap.unalias_board(raw_board)
    assert board is not None

    out["parse_ok"] = True
    blocks = board["blocks"]
    used_names = [str(b.get("plugin", "")).strip() for b in blocks]
    out["board"] = board
    out["blocks"] = blocks
    out["plugins"] = used_names
    clean_real_dsl = sp_dsl.board_json_to_sp_dsl(board, omit_defaults=True)
    out["clean_dsl_aliased"] = sp_dsl.format_sp_dsl_fenced(hmap.alias_dsl_text(clean_real_dsl))

    n_undef = n_zombie = n_dup = n_legacy = n_case = 0
    n_bad_param = n_fixed_param = n_oob_param = n_inert_trap = 0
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
        by_sym = {p["symbol"]: p for p in meta["ports"] if p["kind"] == eng.PORT_CTRL_IN}
        ps = b.get("params") or {}
        for k, v in ps.items():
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

        if nm == "SchrammelOJD" and float(ps.get("lv2_enabled", 0.0)) < 0.5:
            n_inert_trap += 1
        if nm == "InvadaCompMono" and (float(ps.get("threshold", 0.0)) > -4.0 or float(ps.get("ratio", 1.0)) <= 1.1):
            n_inert_trap += 1
        if nm == "ZamComp" and float(ps.get("thr", 0.0)) > -4.0:
            n_inert_trap += 1

    out["undef_node"] = bool(n_undef > 0 or n_zombie > 0)
    out["bad_param"] = bool(n_bad_param > 0 or n_fixed_param > 0 or n_oob_param > 0 or fused_syntax)
    if out["undef_node"]:
        return out

    dead_issues = detect_dead_dry_blocks(blocks)
    bare_st = is_scratch_t1 and is_bare_non_amp_chain(blocks)
    out["dead_fx"] = bool(dead_issues)

    n_amps = n_cabs = n_revs = 0
    has_bass_only = False
    for nm in used_names:
        if nm in BASS_ONLY_AMPS:
            has_bass_only = True
        try:
            grp = str(host.resolve(nm).get("group", "")).lower()
            if grp == "amp" or nm.startswith(("GxSupersonic", "GxPlexi", "GxBlueAmp", "GxSVT", "GxVBassPreAmp", "GxHotBox", "GxCreamMachine", "GxRedeye", "GxStudioPre", "GxBottleRocket", "GxMetalAmp", "GxEpic", "GxMicroAmp", "GxAmpX", "GxVMK2", "GxUVox", "GxJcm800", "GxAlembic", "GxBoobTube")):
                n_amps += 1
            elif grp == "cab" or nm.startswith(("GxCab", "GxUltraCab")):
                n_cabs += 1
            elif grp == "reverb" or "reverb" in nm.lower() or nm in ("Roomy", "MVerb", "Shiroverb", "DragonflyPlate", "DragonflyHall", "DragonflyRoom", "DragonflyER", "CapsPlate", "CapsPlateX2", "Freaktail"):
                n_revs += 1
        except Exception:
            pass
    out["multi_amp"] = bool(is_scratch_t1 and n_amps >= 2)
    out["guitar_bass_amp"] = bool(is_scratch_t1 and inst_k == "guitar" and has_bass_only)
    redundant_stack = is_scratch_t1 and (n_amps >= 2 or n_cabs >= 2 or n_revs >= 2)

    m_cot = re.search(r"<think>(.*?)</think>", text, flags=re.S)
    cot = m_cot.group(1).strip() if m_cot else ""
    if h_mode == "real":
        faith_issues = check_cot_faithfulness(cot, prev_blocks, blocks, reg["active"], host) if (cot and not think_loop) else ["missing_cot"]
        if "GxBlueAmp" in used_names and re.search(r"GxBlueAmp[^。\n]{0,30}\b(GAIN|TOP)\b", cot):
            faith_issues.append("fake_knob_in_cot")
        expected_cot_names = used_names
    else:
        expected_cot_names = [hmap.dev_to_alias.get(nm, nm) for nm in used_names]
        faith_issues = [] if (cot and not think_loop) else ["missing_cot"]

    out["cot_unfaithful"] = len(faith_issues) > 0
    hyg_pen = 0.0
    if n_dup or n_legacy or n_case:
        hyg_pen += 0.50
    if out["bad_param"]:
        hyg_pen += 0.90  # Strict penalty against cross-card knob bleed!
    if n_inert_trap:
        hyg_pen += 0.70
    if dead_issues:
        hyg_pen += 0.85
    if bare_st:
        hyg_pen += 0.55
    if redundant_stack:
        hyg_pen += 0.75
    if out["guitar_bass_amp"]:
        hyg_pen += 0.80
    if think_loop:
        hyg_pen += 0.80
    if out["cot_unfaithful"]:
        hyg_pen += 0.35

    out["hyg_pen"] = hyg_pen
    out["hygiene_ok"] = (
        (n_dup == 0) and (n_legacy == 0) and (n_case == 0) and (not out["bad_param"])
        and (n_inert_trap == 0) and (not dead_issues) and (not bare_st)
        and (not redundant_stack) and (not out["guitar_bass_amp"]) and (not think_loop)
    )
    if cot and not think_loop and not out["cot_unfaithful"]:
        mentioned = sum(1 for nm in expected_cot_names if nm in cot)
        out["cot_score"] = 0.15 if (mentioned >= 1 and 20 <= len(cot) <= 550) else 0.05
    else:
        out["cot_score"] = -0.35

    rend = calib.validate_and_render_calibrated(board, di_key=di_key, input_trim_db=0.0)
    if not rend.get("ok"):
        return out
    out["lv2_ok"] = True
    out["audio"] = rend["audio"].astype(np.float32)
    out["metrics"] = rend["metrics"]
    out["sr"] = rend["sr"]
    out["act_sec"] = rend["act_sec"]
    return out


def _pack_rl_sample(prompt_suf_ids: List[int], resp_ids: List[int]) -> Tuple[List[int], List[int]]:
    """Combine suffix prompt token IDs and response token IDs into `(ids, labels)` where only resp is unmasked."""
    ids = list(prompt_suf_ids) + list(resp_ids)
    labels = [-100] * len(prompt_suf_ids) + list(resp_ids)
    return ids, labels


@torch.no_grad()
def _compute_group_logprobs_shared(
    wrapper: SharedPrefixQwen3ForCausalLM,
    prefix_ids: torch.Tensor,
    samples: List[Dict[str, Any]],
    pad_id: int,
    device: torch.device,
    mb_size: int = 6,
) -> List[torch.Tensor]:
    """Compute exact per-token response logprobs for N samples sharing ONE prefix in fast micro-batches."""
    wrapper.eval()
    p_dev = prefix_ids.to(device, non_blocking=True)
    # Sort indices by total suffix length to minimize padding
    order = sorted(range(len(samples)), key=lambda i: len(samples[i]["suf_ids"]))
    out_lps: List[Optional[torch.Tensor]] = [None] * len(samples)

    for st in range(0, len(order), mb_size):
        idxs = order[st : st + mb_size]
        items = [(samples[i]["suf_ids"], samples[i]["suf_lbl"]) for i in idxs]
        s_ids, s_lbl = _collate_suffixes(items, pad_id, max_suf_len=2400)
        s_ids, s_lbl = s_ids.to(device, non_blocking=True), s_lbl.to(device, non_blocking=True)
        lp_mat, valid_mat = wrapper(p_dev, s_ids, s_lbl, return_token_logprobs=True)
        for loc_j, orig_i in enumerate(idxs):
            v = valid_mat[loc_j]
            out_lps[orig_i] = lp_mat[loc_j][v].detach().cpu()
    return [x for x in out_lps if x is not None]


class CanonicalSFTAnchorV12:
    """Fast canonical-prefix SFT anchor loader for V12 GRPO KL/format stability."""

    def __init__(self, data_dir: Path, tok, seed: int = 42):
        self.tok = tok
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        self.rng = random.Random(seed)
        cats = json.loads((data_dir / "catalogs.json").read_text(encoding="utf-8"))
        ptxt = render_qwen3_system_prefix(tok, cats["cat_canonical"]["system_prompt"])
        self.prefix_ids = torch.tensor([tok(ptxt, add_special_tokens=False)["input_ids"]], dtype=torch.long)
        self.rows: List[Dict[str, Any]] = []
        with (data_dir / "train.jsonl").open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("catalog_id") == "cat_canonical":
                    self.rows.append(r)
        self.rng.shuffle(self.rows)
        self.ptr = 0

    def next_batch(self, n: int = 6) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        items = []
        for _ in range(n):
            if self.ptr >= len(self.rows):
                self.rng.shuffle(self.rows)
                self.ptr = 0
            r = self.rows[self.ptr]
            self.ptr += 1
            items.append(_tokenize_suffix_pair(self.tok, r["messages"], r["completion"]))
        s_ids, s_lbl = _collate_suffixes(items, self.pad_id, max_suf_len=1400)
        return self.prefix_ids, s_ids, s_lbl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-model", default=str(ROOT / "checkpoints/qwen3_0.6b_sft_v12_full121"))
    ap.add_argument("--out-dir", default=str(ROOT / "checkpoints/qwen3_0.6b_grpo_v12_full121_auraloss"))
    ap.add_argument("--card-dir", default=str(CARD_DIR))
    ap.add_argument("--v12-data-dir", default=str(V12_DATA_DIR))
    ap.add_argument("--policy-device", default="cuda:0")
    ap.add_argument("--ref-device", default="cuda:1")
    ap.add_argument("--clap-device", default="cuda:1")
    ap.add_argument("--max-steps", type=int, default=80)
    ap.add_argument("--batch-episodes", type=int, default=2)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--max-turns", type=int, default=3)
    ap.add_argument("--max-new-tokens", type=int, default=560)
    ap.add_argument("--temperature", type=float, default=0.80)
    ap.add_argument("--lr", type=float, default=1.5e-6)
    ap.add_argument("--beta", type=float, default=0.025)
    ap.add_argument("--gamma", type=float, default=0.75)
    ap.add_argument("--eps-low", type=float, default=0.2)
    ap.add_argument("--eps-high", type=float, default=0.28)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--ppo-mb-size", type=int, default=3)
    ap.add_argument("--rollout-chunk", type=int, default=2)
    ap.add_argument("--sft-mix-weight", type=float, default=0.03)
    ap.add_argument("--p-canonical-step", type=float, default=0.80)
    ap.add_argument("--group-div-alpha", type=float, default=0.22)
    ap.add_argument("--marginal-bal-lambda", type=float, default=0.14)
    ap.add_argument("--lv2-workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261223)
    args = ap.parse_args()

    t_train_start = time.time()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pol_dev = torch.device(args.policy_device)
    ref_dev = torch.device(args.ref_device)

    cat = DenseCatalogV12(args.card_dir)
    canon_sys_prompt = cat.canonical_system_prompt(max_k=8)
    canon_hmap = HammerAliasMap({nm: nm for nm in cat.canonical_names}, {}, mode="real")

    print(f"[V12-GRPO] Loading pools, policy ({pol_dev}), ref ({ref_dev}), CLAP ({args.clap_device}) ...", flush=True)
    v8_dir = ROOT / "dataset/v8_multiturn_sp_dsl"
    st_pool, mt_pool, prior_dist = load_training_pools(
        v8_dir / "train_single_turn.jsonl", v8_dir / "train_multi_turn.jsonl", seed=args.seed
    )
    print(f"  Pools: ST={len(st_pool)}, MT={len(mt_pool)}, prior_vocab={len(prior_dist)}", flush=True)

    clap = FastCLAP(device=args.clap_device)
    user_sim = QwenAcousticUserSim(max_workers=24)
    assert user_sim.health_check(), "Local Qwen3.8-27B-FP8 UserSim (:8008) not reachable!"
    ref_pool = ProcessPoolExecutor(max_workers=args.lv2_workers, initializer=_init_worker_v12)

    # Pre-render and CLAP-cache ALL reference boards ONCE at startup (~15s)!
    t_pre = time.time()
    all_ref_jobs = []
    for ep in st_pool + mt_pool:
        all_ref_jobs.append((f"tgt::{ep['ep_id']}", ep["target_board"], ep["di_key"]))
        if ep["prev_board"] is not None:
            all_ref_jobs.append((f"prev::{ep['ep_id']}", ep["prev_board"], ep["di_key"]))
    ref_cache = {k: v for k, v in ref_pool.map(_render_ref_worker, all_ref_jobs) if v is not None}
    st_pool = [ep for ep in st_pool if f"tgt::{ep['ep_id']}" in ref_cache]
    mt_pool = [ep for ep in mt_pool if f"tgt::{ep['ep_id']}" in ref_cache and f"prev::{ep['ep_id']}" in ref_cache]
    all_eps = st_pool + mt_pool
    t_embs = clap.embed([(ref_cache[f"tgt::{ep['ep_id']}"]["audio"], ref_cache[f"tgt::{ep['ep_id']}"]["sr"], ref_cache[f"tgt::{ep['ep_id']}"]["act_sec"]) for ep in all_eps])
    for ep, emb in zip(all_eps, t_embs):
        ref_cache[f"tgt::{ep['ep_id']}"]["emb"] = emb
    p_embs = clap.embed([(ref_cache[f"prev::{ep['ep_id']}"]["audio"], ref_cache[f"prev::{ep['ep_id']}"]["sr"], ref_cache[f"prev::{ep['ep_id']}"]["act_sec"]) for ep in mt_pool])
    for ep, emb in zip(mt_pool, p_embs):
        ref_cache[f"prev::{ep['ep_id']}"]["emb"] = emb
    print(f"  Pre-rendered & CLAP-cached {len(st_pool)} ST + {len(mt_pool)} MT refs in {time.time()-t_pre:.1f}s", flush=True)

    tok = AutoTokenizer.from_pretrained(args.sft_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    pad_id = tok.pad_token_id

    policy_base = AutoModelForCausalLM.from_pretrained(args.sft_model, dtype=torch.bfloat16, attn_implementation="sdpa").to(pol_dev)
    ref_base = AutoModelForCausalLM.from_pretrained(args.sft_model, dtype=torch.bfloat16, attn_implementation="sdpa").to(ref_dev).eval()
    for p in ref_base.parameters():
        p.requires_grad_(False)

    policy_wrap = SharedPrefixQwen3ForCausalLM(policy_base, use_ckpt=True)
    ref_wrap = SharedPrefixQwen3ForCausalLM(ref_base, use_ckpt=False)
    sft_anchor = CanonicalSFTAnchorV12(Path(args.v12_data_dir), tok, seed=args.seed)

    opt = torch.optim.AdamW(policy_base.parameters(), lr=args.lr, weight_decay=0.01)

    marginal_window: deque = deque(maxlen=200)
    history_log: List[Dict[str, Any]] = []
    st_idx = mt_idx = 0

    for step in range(1, args.max_steps + 1):
        t_step = time.time()
        prog = (step - 1) / max(1, args.max_steps - 1)
        cur_lr = args.lr * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        # Sample step episodes (balanced 50% Scratch / 50% Edit)
        batch_eps = []
        for b_i in range(args.batch_episodes):
            if (step + b_i) % 2 == 0:
                batch_eps.append(st_pool[st_idx % len(st_pool)])
                st_idx += 1
            else:
                batch_eps.append(mt_pool[mt_idx % len(mt_pool)])
                mt_idx += 1

        # Decide ONE shared Full-121 catalog for this entire step (80% canonical real, 20% Hammer shuffled)!
        any_brand = any(prompt_mentions_real_brand(ep["u1"]) for ep in batch_eps)
        if any_brand or rng.random() < args.p_canonical_step:
            step_sys_prompt = canon_sys_prompt
            step_hmap = canon_hmap
            step_regime = "canonical"
        else:
            hm_mode = "anon_dev" if rng.random() < 0.60 else "anon_full"
            step_sys_prompt, step_hmap = cat.sample_shuffled_catalog(rng, mode=hm_mode, namespace="train", max_k=8)
            step_regime = hm_mode

        step_prefix_txt = render_qwen3_system_prefix(tok, step_sys_prompt)
        step_prefix_ids = torch.tensor([tok(step_prefix_txt, add_special_tokens=False)["input_ids"]], dtype=torch.long)

        # Lookup pre-rendered reference audio & CLAP embeddings
        trajs: List[Dict[str, Any]] = []
        ep_init_non_sys: Dict[int, List[Dict[str, str]]] = {}
        for ep_i, ep in enumerate(batch_eps):
            tr = ref_cache.get(f"tgt::{ep['ep_id']}")
            if tr is None:
                continue
            pr0 = ref_cache.get(f"prev::{ep['ep_id']}") if ep["prev_board"] is not None else None
            tgt_is_dry = board_is_dry(ep["target_board"])
            inst_k = "bass" if "bass" in str(ep.get("instrument_family", "")).lower() else "guitar"

            if ep["scenario"] == "edit" and pr0 is not None:
                d0 = env.composite_sound_matching_distance(pr0["audio"], pr0["metrics"], tr["audio"], tr["metrics"], tr["sr"], tr["act_sec"])
                init_phi = float(d0["phi"])
                init_aura, _, _ = _aura_dist(pr0["audio"], tr["audio"], sr=tr["sr"])
                init_clap = float(np.dot(pr0["emb"], tr["emb"]))
                init_metrics = pr0["metrics"]
                init_blocks = ep["prev_board"]["blocks"]
                prev_al_dsl = step_hmap.alias_dsl_text(sp_dsl.board_json_to_sp_dsl(ep["prev_board"], omit_defaults=True))
                init_non_sys = [{"role": "user", "content": f"当前 LV2 音色链：\n```dsl\n{prev_al_dsl}\n```\n\n修改需求：{ep['u1']}"}]
            else:
                init_phi = init_aura = init_clap = init_metrics = None
                init_blocks = []
                init_non_sys = [{"role": "user", "content": ep["u1"]}]

            ep_init_non_sys[ep_i] = init_non_sys
            for g_i in range(args.group_size):
                trajs.append({
                    "ep_i": ep_i, "g_i": g_i, "ep": ep, "inst_k": inst_k,
                    "persona": PERSONAS[(step * 7 + ep_i * 3 + g_i) % len(PERSONAS)],
                    "tgt_ref": tr, "tgt_is_dry": tgt_is_dry,
                    "msgs": [dict(m) for m in init_non_sys],  # non-system messages only!
                    "user_msgs_raw": [ep["u1"]],
                    "done": False, "converged_turn": None, "turns": [],
                    "last_phi": init_phi, "last_aura": init_aura, "last_clap": init_clap,
                    "last_metrics": init_metrics, "last_blocks": init_blocks,
                    "pending_axes": [], "pending_must_rem": [], "pending_overshoot": False,
                })

        if not trajs:
            continue

        # === ROLLOUT PHASE (Static KV-Cache prefilled ONCE for the entire step, offloaded to CPU!) ===
        opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        policy_base.eval()
        policy_base.config.use_cache = True
        runner = StaticPrefixGenerator(policy_base, tok, step_sys_prompt, offload_base_cache=True)

        for turn in range(1, args.max_turns + 1):
            active = [tj for tj in trajs if not tj["done"]]
            if not active:
                break

            gen_texts: List[str] = []
            turn_suf_prompt_ids: List[List[int]] = []
            turn_resp_ids: List[List[int]] = []

            if turn == 1:
                # Batched G-way parallel rollout per episode sharing prefix + initial prompt KV-cache!
                by_ep: Dict[int, List[int]] = defaultdict(list)
                for j, tj in enumerate(active):
                    by_ep[tj["ep_i"]].append(j)
                gen_texts = [""] * len(active)
                turn_suf_prompt_ids = [[] for _ in range(len(active))]
                turn_resp_ids = [[] for _ in range(len(active))]
                for ep_i, js in by_ep.items():
                    all_txts, all_seqs = [], []
                    suf_p_list: List[int] = []
                    for ci in range(0, len(js), args.rollout_chunk):
                        sub_n = min(args.rollout_chunk, len(js) - ci)
                        txts, suf_p_t, seqs = runner.generate_group_sampled(
                            ep_init_non_sys[ep_i],
                            num_samples=sub_n,
                            max_new_tokens=args.max_new_tokens,
                            temperature=args.temperature,
                            top_p=0.92,
                        )
                        all_txts.extend(txts)
                        all_seqs.extend(seqs)
                        suf_p_list = suf_p_t.tolist()
                    for loc_k, j in enumerate(js):
                        gen_texts[j] = all_txts[loc_k]
                        turn_suf_prompt_ids[j] = suf_p_list
                        turn_resp_ids[j] = all_seqs[loc_k]
            else:
                for tj in active:
                    txts, suf_p_t, seqs = runner.generate_group_sampled(
                        tj["msgs"],
                        num_samples=1,
                        max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature,
                        top_p=0.92,
                    )
                    gen_texts.append(txts[0])
                    turn_suf_prompt_ids.append(suf_p_t.tolist())
                    turn_resp_ids.append(seqs[0])

            lv2_jobs = [
                {
                    "idx": j,
                    "text": gen_texts[j],
                    "di_key": active[j]["ep"]["di_key"],
                    "inst_k": active[j]["inst_k"],
                    "is_scratch_t1": (active[j]["ep"]["scenario"] == "scratch" and turn == 1),
                    "prev_blocks": active[j]["last_blocks"],
                    "h_mode": step_hmap.mode,
                    "dev_to_alias": step_hmap.dev_to_alias,
                    "knob_to_alias": step_hmap.knob_to_alias,
                }
                for j in range(len(active))
            ]
            lv2_outs = list(ref_pool.map(_eval_turn_v12_worker, lv2_jobs))

            valid_js = [j for j, o in enumerate(lv2_outs) if o["lv2_ok"]]
            clap_sims: Dict[int, float] = {}
            if valid_js:
                embs = clap.embed([(lv2_outs[j]["audio"], lv2_outs[j]["sr"], lv2_outs[j]["act_sec"]) for j in valid_js])
                for k, j in enumerate(valid_js):
                    clap_sims[j] = float(np.dot(embs[k], active[j]["tgt_ref"]["emb"]))

            user_reqs: List[Tuple[int, Dict[str, Any]]] = []
            for j, (tj, lo) in enumerate(zip(active, lv2_outs)):
                tr = tj["tgt_ref"]
                if not lo["lv2_ok"]:
                    r_t = -2.2 if lo["undef_node"] else (-1.8 - 0.3 * lo["hyg_pen"])
                    tj["turns"].append({
                        "turn": turn, "suf_prompt_ids": turn_suf_prompt_ids[j], "resp_ids": turn_resp_ids[j],
                        "r_turn": float(r_t), "lv2_ok": False, "hygiene_ok": False, "cot_faithful": False,
                        "phi": None, "d_aura": None, "mr_stft": None, "clap": None, "plugins": lo["plugins"],
                        "dir_score": None, "inverted": False, "feasible_st1": False,
                        "bad_param": lo["bad_param"], "multi_amp": lo["multi_amp"],
                    })
                    tj["done"] = True
                    continue

                d_gt = env.composite_sound_matching_distance(lo["audio"], lo["metrics"], tr["audio"], tr["metrics"], tr["sr"], tr["act_sec"])
                phi_cur = float(d_gt["phi"])
                d_aura, mr_cur, mel_cur = _aura_dist(lo["audio"], tr["audio"], sr=tr["sr"])
                clap_cur = clap_sims.get(j, 0.80)

                is_scratch_t1 = (tj["ep"]["scenario"] == "scratch" and turn == 1)
                dir_score = None
                any_inv = False
                if is_scratch_t1:
                    r_ac = _satisficing_aura(d_aura, plateau=0.48, zero_at=1.25, max_r=1.35)
                    r_cl = 0.75 * max(-0.4, min(1.0, (clap_cur - 0.78) / 0.20))
                    r_t = r_ac + r_cl + lo["cot_score"] - lo["hyg_pen"]
                else:
                    prev_aura = tj["last_aura"] if tj["last_aura"] is not None else d_aura
                    prev_clap = tj["last_clap"] if tj["last_clap"] is not None else clap_cur
                    da = max(-0.45, min(0.55, prev_aura - d_aura))
                    d_clap = max(-0.12, min(0.18, clap_cur - prev_clap))
                    r_prog = 2.0 * da + 1.6 * d_clap

                    prev_c = [{"plugin": b["plugin"], "params": b.get("params", {})} for b in tj["last_blocks"]]
                    cur_c = [{"plugin": b["plugin"], "params": b.get("params", {})} for b in lo["blocks"]]
                    if prev_c == cur_c:
                        r_dir_term = -0.55
                    else:
                        if turn >= 2 and tj["last_metrics"] is not None and (tj["pending_axes"] or tj["pending_must_rem"]):
                            dir_score, any_inv = verify_phys_axes_obedience(
                                tj["last_metrics"], lo["metrics"], tj["pending_axes"], tj["pending_must_rem"], lo["plugins"]
                            )
                            r_dir_term = 0.75 * dir_score - (0.65 if any_inv else 0.0)
                        elif tj["last_metrics"] is not None:
                            ds1, _ = env.verify_text_edit_direction(tj["ep"]["u1"], tj["last_metrics"], lo["metrics"], 0.05, 0.05)
                            dir_score = float(ds1)
                            any_inv = dir_score < -0.35
                            r_dir_term = 0.65 * dir_score - (0.55 if any_inv else 0.0)
                        else:
                            r_dir_term = 0.0
                        if tj["pending_overshoot"] and d_aura < prev_aura - 0.025:
                            r_dir_term += 0.35

                    pres_bonus = 0.0
                    if prev_c != cur_c and (da > 0.015 or (dir_score is not None and dir_score > 0.15)):
                        prev_ps = {b["plugin"] for b in prev_c}
                        cur_ps = {b["plugin"] for b in cur_c}
                        pres_bonus = 0.22 * (len(prev_ps & cur_ps) / max(1, len(prev_ps)))

                    r_t = r_prog + r_dir_term + pres_bonus + lo["cot_score"] - lo["hyg_pen"]

                gap = compute_acoustic_gap(
                    lo["metrics"], tr["metrics"], phi_cur, clap_cur=clap_cur,
                    prev_metrics=tj["last_metrics"], phi_prev=tj["last_phi"],
                    cur_plugins=lo["plugins"], tgt_is_dry=tj["tgt_is_dry"],
                    prev_expected_axes=tj["pending_axes"] if turn >= 2 else None,
                )
                feasible_st1 = bool(is_scratch_t1 and lo["hygiene_ok"] and (not lo["cot_unfaithful"]) and d_aura <= 0.85)

                tj["turns"].append({
                    "turn": turn, "suf_prompt_ids": turn_suf_prompt_ids[j], "resp_ids": turn_resp_ids[j],
                    "r_turn": float(r_t), "lv2_ok": True, "hygiene_ok": lo["hygiene_ok"],
                    "cot_faithful": not lo["cot_unfaithful"], "phi": phi_cur, "d_aura": d_aura,
                    "mr_stft": mr_cur, "mel_aw": mel_cur, "clap": clap_cur, "plugins": lo["plugins"],
                    "dir_score": dir_score, "inverted": any_inv, "feasible_st1": feasible_st1,
                    "bad_param": lo["bad_param"], "multi_amp": lo["multi_amp"],
                })

                tj["msgs"].append({"role": "assistant", "content": lo["clean_dsl_aliased"]})
                tj["last_phi"] = phi_cur
                tj["last_aura"] = d_aura
                tj["last_clap"] = clap_cur
                tj["last_metrics"] = lo["metrics"]
                tj["last_blocks"] = lo["blocks"]
                tj["pending_axes"] = gap["expected_phys_axes"]
                tj["pending_must_rem"] = gap["must_remove_cats"]
                tj["pending_overshoot"] = bool(gap["overshot_axes"])

                if gap["satisfied"] or (d_aura <= 0.45 and not gap["must_remove_cats"]):
                    tj["done"] = True
                    tj["converged_turn"] = turn
                elif turn < args.max_turns:
                    user_reqs.append((j, {
                        "gap": gap, "persona": tj["persona"],
                        "instrument": tj["ep"]["instrument_family"],
                        "goal_desc": tj["ep"]["goal_desc"],
                        "prev_user_msgs": tj["user_msgs_raw"], "turn_idx": turn,
                    }))

            if user_reqs:
                fbs = user_sim.generate_batch([r for _, r in user_reqs])
                for (j, _), fb in zip(user_reqs, fbs):
                    tj = active[j]
                    tj["user_msgs_raw"].append(fb)
                    tj["msgs"].append({"role": "user", "content": fb})
                    # ZERO system-prompt rebuild! Static Full-121 KV-cache stays 100% intact across all turns!

        del runner
        torch.cuda.empty_cache()

        # Anti-collapse diversity & prior-normalized marginal balance
        marg_cnt = Counter(p for pl in marginal_window for p in pl)
        marg_tot = sum(marg_cnt.values())
        st1_by_ep: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for tj in trajs:
            if tj["turns"] and tj["turns"][0].get("feasible_st1"):
                st1_by_ep[tj["ep_i"]].append(tj["turns"][0])

        for ep_i, feas_list in st1_by_ep.items():
            if len(feas_list) >= 2 and args.group_div_alpha > 0.0:
                for i_f, t0_rec in enumerate(feas_list):
                    mean_jacc = float(np.mean([_jaccard(t0_rec["plugins"], feas_list[k_f]["plugins"]) for k_f in range(len(feas_list)) if k_f != i_f]))
                    t0_rec["r_turn"] -= args.group_div_alpha * mean_jacc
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

        # Return-to-go & group-normalized advantages
        for tj in trajs:
            if not tj["turns"]:
                continue
            last_tr = tj["turns"][-1]
            if last_tr["lv2_ok"] and last_tr["d_aura"] is not None:
                r_term = _satisficing_aura(last_tr["d_aura"], plateau=0.48, zero_at=1.25, max_r=1.35)
                if last_tr["clap"] is not None:
                    r_term += 0.85 * max(-0.5, min(1.0, (last_tr["clap"] - 0.78) / 0.20))
                if tj["converged_turn"] is not None:
                    r_term += {1: 0.30, 2: 0.20, 3: 0.10}.get(tj["converged_turn"], 0.05)
            else:
                r_term = -1.0
            g_acc = r_term
            for idx_t in range(len(tj["turns"]) - 1, -1, -1):
                g_acc = tj["turns"][idx_t]["r_turn"] + args.gamma * g_acc
                tj["turns"][idx_t]["ret_to_go"] = float(g_acc)

        samples: List[Dict[str, Any]] = []
        for ep_i in range(len(batch_eps)):
            ep_trajs = [tj for tj in trajs if tj["ep_i"] == ep_i and tj["turns"]]
            if not ep_trajs:
                continue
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
                        s_ids, s_lbl = _pack_rl_sample(r["suf_prompt_ids"], r["resp_ids"])
                        samples.append({"suf_ids": s_ids, "suf_lbl": s_lbl, "adv": float(adv)})

        if not samples:
            continue

        # === SHARED-PREFIX LOGPROBS (old_lp + ref_lp) ===
        policy_base.config.use_cache = False
        old_lps = _compute_group_logprobs_shared(policy_wrap, step_prefix_ids, samples, pad_id, pol_dev, mb_size=args.ppo_mb_size)
        ref_lps = _compute_group_logprobs_shared(ref_wrap, step_prefix_ids, samples, pad_id, ref_dev, mb_size=args.ppo_mb_size)
        for i in range(len(samples)):
            samples[i]["old_lp"] = old_lps[i]
            samples[i]["ref_lp"] = ref_lps[i]
        torch.cuda.empty_cache()

        # === SHARED-PREFIX EXACT PPO BACKWARD ===
        policy_wrap.train()
        n_samp = len(samples)
        order = sorted(range(n_samp), key=lambda i: len(samples[i]["suf_ids"]))
        p_pol = step_prefix_ids.to(pol_dev, non_blocking=True)
        last_kl = last_sft = 0.0

        for ppo_ep in range(args.ppo_epochs):
            opt.zero_grad(set_to_none=True)
            kl_acc = 0.0
            for st in range(0, len(order), args.ppo_mb_size):
                idxs = order[st : st + args.ppo_mb_size]
                items = [(samples[i]["suf_ids"], samples[i]["suf_lbl"]) for i in idxs]
                s_ids, s_lbl = _collate_suffixes(items, pad_id, max_suf_len=2400)
                s_ids, s_lbl = s_ids.to(pol_dev, non_blocking=True), s_lbl.to(pol_dev, non_blocking=True)
                lp_mat, valid_mat = policy_wrap(p_pol, s_ids, s_lbl, return_token_logprobs=True)

                mb_loss = torch.zeros((), dtype=torch.float32, device=pol_dev)
                for loc_j, orig_i in enumerate(idxs):
                    cur_lp = lp_mat[loc_j][valid_mat[loc_j]]
                    old_lp = samples[orig_i]["old_lp"].to(pol_dev)
                    ref_lp = samples[orig_i]["ref_lp"].to(pol_dev)
                    # Guard against rare truncation mismatch
                    L = min(cur_lp.numel(), old_lp.numel(), ref_lp.numel())
                    if L == 0:
                        continue
                    cur_lp, old_lp, ref_lp = cur_lp[:L], old_lp[:L], ref_lp[:L]
                    ratio = torch.exp(torch.clamp(cur_lp - old_lp, -10.0, 10.0))
                    adv_t = torch.tensor(samples[orig_i]["adv"], dtype=torch.float32, device=pol_dev)
                    pg_loss = -torch.min(ratio * adv_t, torch.clamp(ratio, 1.0 - args.eps_low, 1.0 + args.eps_high) * adv_t).mean()
                    log_r = torch.clamp(ref_lp - cur_lp, -10.0, 10.0)
                    kl_val = (torch.exp(log_r) - log_r - 1.0).mean()
                    mb_loss = mb_loss + (pg_loss + args.beta * kl_val) / float(n_samp)
                    kl_acc += float(kl_val.item()) / float(n_samp)
                mb_loss.backward()

            sft_val = 0.0
            if args.sft_mix_weight > 0.0 and ppo_ep == args.ppo_epochs - 1:
                ap_ids, as_ids, as_lbl = sft_anchor.next_batch(n=args.ppo_mb_size)
                s_loss = policy_wrap(ap_ids.to(pol_dev), as_ids.to(pol_dev), as_lbl.to(pol_dev))
                (args.sft_mix_weight * s_loss).backward()
                sft_val = float(s_loss.item())

            torch.nn.utils.clip_grad_norm_(policy_base.parameters(), 1.0)
            opt.step()
            last_kl, last_sft = kl_acc, sft_val

        all_t = [r for tj in trajs for r in tj["turns"]]
        t1_mrs = [tj["turns"][0]["mr_stft"] for tj in trajs if tj["turns"] and tj["turns"][0].get("mr_stft") is not None]
        fin_mrs = [tj["turns"][-1]["mr_stft"] for tj in trajs if tj["turns"] and tj["turns"][-1].get("mr_stft") is not None]
        fin_claps = [tj["turns"][-1]["clap"] for tj in trajs if tj["turns"] and tj["turns"][-1].get("clap") is not None]
        conv_rate = sum(1 for tj in trajs if tj["converged_turn"] is not None) / max(1, len(trajs)) * 100.0
        hyg_rate = sum(1 for r in all_t if r["hygiene_ok"]) / max(1, len(all_t)) * 100.0
        faith_rate = sum(1 for r in all_t if r["cot_faithful"]) / max(1, len(all_t)) * 100.0
        dirs = [r["dir_score"] for r in all_t if r["dir_score"] is not None]
        uniq_m = len(set(p for pl in marginal_window for p in pl))

        row_log = {
            "step": step, "regime": step_regime, "lr": round(cur_lr, 9), "n_turns_upd": n_samp,
            "t1_mr_stft": round(float(np.mean(t1_mrs)), 4) if t1_mrs else None,
            "fin_mr_stft": round(float(np.mean(fin_mrs)), 4) if fin_mrs else None,
            "fin_clap": round(float(np.mean(fin_claps)), 4) if fin_claps else None,
            "conv_pct": round(conv_rate, 1),
            "dir_obey": round(float(np.mean(dirs)), 3) if dirs else None,
            "hyg_pct": round(hyg_rate, 1), "faith_pct": round(faith_rate, 1),
            "kl": round(last_kl, 5), "sft_loss": round(last_sft, 4),
            "uniq_plg": uniq_m, "step_s": round(time.time() - t_step, 1),
        }
        history_log.append(row_log)
        if step == 1 or step % 5 == 0 or step == args.max_steps:
            print(
                f"  [V12-GRPO step={step:03d}/{args.max_steps} {step_regime:9s}] turns={n_samp:2d} | "
                f"MR: T1={row_log['t1_mr_stft']}->Fin={row_log['fin_mr_stft']} | CLAP={row_log['fin_clap']} | "
                f"Conv={row_log['conv_pct']:.1f}% | Dir={row_log['dir_obey']} | "
                f"Hyg={row_log['hyg_pct']:.1f}% Faith={row_log['faith_pct']:.1f}% | "
                f"KL={row_log['kl']:.4f} Uniq={uniq_m} | {row_log['step_s']}s",
                flush=True,
            )

        if step == args.max_steps // 2:
            mid_dir = out_dir / f"checkpoint-step{step}"
            mid_dir.mkdir(parents=True, exist_ok=True)
            policy_base.config.use_cache = True
            policy_base.save_pretrained(str(mid_dir))
            tok.save_pretrained(str(mid_dir))

    policy_base.config.use_cache = True
    policy_base.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    (out_dir / "v12_grpo_train_log.json").write_text(json.dumps(history_log, ensure_ascii=False, indent=2), encoding="utf-8")
    ref_pool.shutdown(wait=False)
    print(f"[V12 Full-121 GRPO] DONE in {(time.time()-t_train_start)/60.0:.1f} min -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
