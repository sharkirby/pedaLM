#!/usr/bin/env python3
"""
V11 Hammer + Higher-KL Online Interactive Multi-Turn GRPO with Standard `auraloss` + Dynamic GearRAG (Stage 3).

Upgrades over V10 (`train_grpo_v10_card_auraloss.py`):
  1. Higher KL Optimization Budget: `lr=2.0e-6` (was `7e-7`), `beta=0.025` (was `0.06`),
     `sft_mix_weight=0.03` (was `0.08`) -> healthy `KL ~ 0.005-0.015` to truly sharpen
     Scratch `auraloss` MR-STFT/CLAP AND Multi-Turn T2/T3 convergence!
  2. Online Hammer Rollouts (70% Real / 20% AnonDev / 10% AnonFull):
       - During anonymized episodes, `<cards>`, history, and rollouts use unseen synthetic
         device/knob aliases (`include_l0=False`), and `_eval_turn_v11_worker` cleanly inverts
         the alias bijection back to LV2 before rendering real audio for `auraloss` + `CLAP`!
       - Delivers real acoustic RL gradients on anonymized unseen hardware & knobs!
  3. Zero-Peeking `GearRAG v2.3` (`k=9` Scratch, `k_add=3, max_total=10` MT) + redundant
     multi-amp/cab/reverb stacking hygiene guard + targeted `GxSaturator` & native `multi_turn_chat`
     2-way EQ episodes in `mt_pool`.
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
from build_v11_hammer_sft import format_hammer_system_prompt  # type: ignore
from gear_rag import SlotStratifiedGearRAG  # type: ignore
from hammer_alias import HammerAliasMap, prompt_mentions_real_brand  # type: ignore
from llm_user_sim import (  # type: ignore
    PERSONAS,
    QwenAcousticUserSim,
    board_is_dry,
    compute_acoustic_gap,
    verify_phys_axes_obedience,
)
from pack_sft_dataset import format_multi_turn_user_msg  # type: ignore
from train_grpo_v8_multiturn import _detect_think_loop, _load_registry  # type: ignore
from train_grpo_v9_llm_user import (  # type: ignore
    FastCLAP,
    SFTAnchorLoader,
    _jaccard,
    _render_ref_worker,
    _token_logprobs_for_response,
    load_training_pools,
)

CARD_DIR = ROOT / "card_pipeline/out/cards_v25"
_W_HOST = None
_W_REG = None


def _init_worker_v11():
    global _W_HOST, _W_REG
    _W_HOST = eng.LV2LinuxEngine(force_rebuild=False)
    _W_REG = _load_registry()


def _eval_turn_v11_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    global _W_HOST, _W_REG
    if _W_HOST is None:
        _init_worker_v11()
    host, reg = _W_HOST, _W_REG

    text = job["text"].strip()
    di_key = job["di_key"]
    is_scratch_t1 = bool(job["is_scratch_t1"])
    prev_blocks = job.get("prev_blocks") or []
    h_mode = job.get("h_mode", "real")
    dev_to_alias = job.get("dev_to_alias") or {}
    knob_to_alias = job.get("knob_to_alias") or {}
    hmap = HammerAliasMap(dev_to_alias, knob_to_alias, mode=h_mode)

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

    # In Hammer mode, invert aliases back to real Clean-121 LV2 names/knobs!
    # Also enforce that anonymized outputs actually used aliases from the card bank (not leaked real names!)
    if h_mode != "real":
        valid_aliases = set(hmap.alias_to_dev.keys())
        for b in raw_board["blocks"]:
            bnm = str(b.get("plugin", "")).strip()
            if bnm not in valid_aliases and bnm.lower() not in {a.lower() for a in valid_aliases}:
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
    n_bad_param = n_fixed_param = n_oob_param = n_inert_card_trap = 0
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
            n_inert_card_trap += 1
        if nm == "InvadaCompMono" and (float(ps.get("threshold", 0.0)) > -4.0 or float(ps.get("ratio", 1.0)) <= 1.1):
            n_inert_card_trap += 1
        if nm == "ZamComp" and float(ps.get("thr", 0.0)) > -4.0:
            n_inert_card_trap += 1

    out["undef_node"] = bool(n_undef > 0 or n_zombie > 0)
    out["bad_param"] = bool(n_bad_param > 0 or n_fixed_param > 0 or n_oob_param > 0 or fused_syntax)
    if out["undef_node"]:
        return out

    dead_issues = detect_dead_dry_blocks(blocks)
    bare_st = is_scratch_t1 and is_bare_non_amp_chain(blocks)
    out["dead_fx"] = bool(dead_issues)

    # Guard against redundant multi-amp / multi-cab / multi-reverb stacking on Scratch T1
    n_amps_used = n_cabs_used = n_revs_used = 0
    if is_scratch_t1:
        for nm in used_names:
            try:
                m_u = host.resolve(nm)
                grp = str(m_u.get("group", "")).lower()
                if grp == "amp" or nm.startswith(("GxSupersonic", "GxPlexi", "GxBlueAmp", "GxSVT", "GxVBassPreAmp", "GxHotBox", "GxCreamMachine", "GxRedeye", "GxStudioPre", "GxBottleRocket", "GxMetalAmp", "GxEpic", "GxMicroAmp", "GxAmpX", "GxVMK2", "GxUVox", "GxJcm800", "GxAlembic", "GxBoobTube")):
                    n_amps_used += 1
                elif grp == "cab" or nm.startswith(("GxCab", "GxUltraCab")):
                    n_cabs_used += 1
                elif grp == "reverb" or "reverb" in nm.lower() or nm in ("Roomy", "MVerb", "Shiroverb", "DragonflyPlate", "DragonflyHall", "DragonflyRoom", "DragonflyER", "CapsPlate", "CapsPlateX2", "Freaktail"):
                    n_revs_used += 1
            except Exception:
                pass
    redundant_stack = is_scratch_t1 and (n_amps_used >= 2 or n_cabs_used >= 2 or n_revs_used >= 2)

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
        # Ensure anonymized CoT mentions used alias names and doesn't leak real LV2 names
        for real_nm in used_names:
            if real_nm != hmap.dev_to_alias.get(real_nm, real_nm) and re.search(rf"(?<![A-Za-z0-9_]){re.escape(real_nm)}(?![A-Za-z0-9_])", cot):
                faith_issues.append("leaked_real_name_in_anon_cot")
                break

    hyg_pen = min(
        2.5,
        1.0 * n_dup + 0.8 * n_legacy + 0.35 * n_case
        + 0.85 * n_bad_param + 0.75 * n_fixed_param + 0.85 * n_oob_param
        + 0.75 * n_inert_card_trap
        + (0.80 if fused_syntax else 0.0)
        + (1.00 if think_loop else 0.0)
        + (0.85 if dead_issues else 0.0)
        + (0.85 if bare_st else 0.0)
        + (0.80 if redundant_stack else 0.0),
    )
    out["hyg_pen"] = round(float(hyg_pen), 4)
    out["hygiene_ok"] = (hyg_pen == 0.0)
    out["cot_unfaithful"] = bool(faith_issues)
    if faith_issues:
        out["cot_score"] = -0.80
    else:
        covered = sum(1 for nm in expected_cot_names if nm in cot)
        out["cot_score"] = 0.12 if (35 <= len(cot) <= 950 and covered == len(expected_cot_names)) else (-0.15 if covered < len(expected_cot_names) else 0.05)

    pr = calib.validate_and_render_calibrated(board, di_key=di_key, input_trim_db=0.0)
    if not pr.get("ok"):
        return out
    out["lv2_ok"] = True
    out["audio"] = pr["audio"].astype(np.float32)
    out["metrics"] = pr["metrics"]
    out["sr"] = pr["sr"]
    out["act_sec"] = pr["act_sec"]
    return out


def _aura_dist(pred_lr: np.ndarray, tgt_lr: np.ndarray, sr: int = 48000) -> Tuple[float, float, float]:
    am = al.evaluate_pair_auraloss(pred_lr, tgt_lr, sr=sr, align_lufs=True, target_lufs=-18.0, device="cpu")
    mr = float(am["mr_stft"])
    mel = float(am["mel_aw"])
    d_aura = 0.55 * (mr / 2.2) + 0.45 * (mel / 1.8)
    return d_aura, mr, mel


def _satisficing_aura(d_aura: float, plateau: float = 0.50, zero_at: float = 1.25, max_r: float = 1.35) -> float:
    if d_aura <= plateau:
        return max_r
    if d_aura < zero_at:
        return max_r * (zero_at - d_aura) / (zero_at - plateau)
    return -0.80 * min(1.0, (d_aura - zero_at) / 0.65)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-model", default=str(ROOT / "checkpoints/qwen3_0.6b_sft_v11_hammer"))
    ap.add_argument("--ref-model", default=str(ROOT / "checkpoints/qwen3_0.6b_sft_v11_hammer"))
    ap.add_argument("--output-dir", default=str(ROOT / "checkpoints/qwen3_0.6b_grpo_v11_hammer_auraloss"))
    ap.add_argument("--train-st", default=str(ROOT / "dataset/v8_multiturn_sp_dsl/train_single_turn.jsonl"))
    ap.add_argument("--train-mt", default=str(ROOT / "dataset/v8_multiturn_sp_dsl/train_multi_turn.jsonl"))
    ap.add_argument("--packed-sft", default=str(ROOT / "dataset/packed_qwen06b_v11_hammer_sp/train.jsonl"))
    ap.add_argument("--card-dir", default=str(CARD_DIR))
    ap.add_argument("--scratch-k", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=80)
    ap.add_argument("--episodes-per-step", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=3)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2.0e-6)
    ap.add_argument("--beta", type=float, default=0.025)
    ap.add_argument("--gamma", type=float, default=0.85)
    ap.add_argument("--eps-low", type=float, default=0.20)
    ap.add_argument("--eps-high", type=float, default=0.28)
    ap.add_argument("--sft-mix-weight", type=float, default=0.03)
    ap.add_argument("--marginal-bal-lambda", type=float, default=0.14)
    ap.add_argument("--group-div-alpha", type=float, default=0.16)
    ap.add_argument("--p-hammer-anon", type=float, default=0.30)
    ap.add_argument("--temperature", type=float, default=0.82)
    ap.add_argument("--max-new-tokens", type=int, default=640)
    ap.add_argument("--lv2-workers", type=int, default=8)
    ap.add_argument("--policy-device", default="cuda:0")
    ap.add_argument("--ref-device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=20261223)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rag = SlotStratifiedGearRAG(args.card_dir)

    user_sim = QwenAcousticUserSim(max_workers=24)
    assert user_sim.health_check(), "Local Qwen3.8-27B-FP8 User Simulator (:8008) is not reachable!"
    print("[V11-GRPO] Local Qwen3.8-27B-FP8 User Simulator (:8008) READY!", flush=True)

    st_pool, mt_pool, prior_dist = load_training_pools(Path(args.train_st), Path(args.train_mt), seed=args.seed)

    # Small targeted bug-fix slice (strictly train-only synthetic seeds, zero test leakage)
    bf_eps: List[Dict[str, Any]] = []
    bf_rng = random.Random(args.seed + 99)
    sat_qs = ["失真度不够", "失真度不够，颗粒再凶一点", "过载太轻了，把饱和度拉高些"]
    for idx_s in range(12):
        s0 = bf_rng.choice([25.0, 35.0, 40.0, 48.0])
        i0 = bf_rng.choice([4.5, 6.0, 7.5, 8.0])
        s1 = min(98.0, round(s0 + bf_rng.uniform(22.0, 36.0), 1))
        i1 = min(10.0, round(i0 + bf_rng.uniform(1.0, 2.0), 1))
        pb = {"blocks": [{"plugin": "GxSaturator", "params": {"INTENSITY": i0, "SATURATE": s0}}]}
        tb = {"blocks": [{"plugin": "GxSaturator", "params": {"INTENSITY": i1, "SATURATE": s1}}]}
        bf_eps.append({
            "ep_id": f"v11_bf_sat_{idx_s:02d}", "scenario": "edit", "instrument_family": "electric guitar",
            "style_bucket": "rock", "di_key": calib.select_di_key("electric guitar", "rock"),
            "u1": sat_qs[idx_s % len(sat_qs)], "goal_desc": "提升失真密度与饱和度",
            "prev_board": pb, "target_board": tb,
        })
    eq_qs = ["低频低一点，高频要很亮很突出", "低频收紧一些，高频再亮更突出"]
    for idx_e in range(12):
        cb0, ct0 = round(bf_rng.uniform(0.0, 3.0), 1), round(bf_rng.uniform(-1.0, 2.0), 1)
        cb1, ct1 = round(max(-9.0, cb0 - bf_rng.uniform(4.5, 7.0)), 1), round(min(9.0, ct0 + bf_rng.uniform(4.0, 6.5)), 1)
        v0 = round(bf_rng.uniform(0.45, 0.65), 2)
        pb = {"blocks": [
            {"plugin": "GxBlueAmp", "params": {"VOLUME": v0}},
            {"plugin": "GxCabAC30", "params": {"CBass": cb0, "CTreble": ct0}},
            {"plugin": "TapChorusFlanger", "params": {"Depth": 35.0, "Delay": 15.0}},
            {"plugin": "DragonflyPlate", "params": {"early_level": 6.0, "dry_level": 86.0}},
        ]}
        tb = {"blocks": [
            {"plugin": "GxBlueAmp", "params": {"VOLUME": v0}},
            {"plugin": "GxCabAC30", "params": {"CBass": cb1, "CTreble": ct1}},
            {"plugin": "TapChorusFlanger", "params": {"Depth": 35.0, "Delay": 15.0}},
            {"plugin": "DragonflyPlate", "params": {"early_level": 6.0, "dry_level": 86.0}},
        ]}
        bf_eps.append({
            "ep_id": f"v11_bf_eq_{idx_e:02d}", "scenario": "edit", "chat_init": (idx_e % 2 == 1),
            "instrument_family": "electric guitar", "style_bucket": "funk",
            "di_key": calib.select_di_key("electric guitar", "funk"),
            "u1": eq_qs[idx_e % len(eq_qs)], "goal_desc": "同时收紧低频并大幅提亮高频",
            "prev_board": pb, "target_board": tb,
        })
    mt_pool = mt_pool + bf_eps
    print(f"[V11-GRPO] Loaded pools: Scratch={len(st_pool)}, Edit={len(mt_pool)}, PriorVocab={len(prior_dist)} | lr={args.lr} beta={args.beta} sft_w={args.sft_mix_weight}", flush=True)

    t_pre = time.time()
    clap = FastCLAP(device=args.ref_device)
    ref_pool = ProcessPoolExecutor(max_workers=args.lv2_workers, initializer=_init_worker_v11)

    ref_jobs: List[Tuple[str, Dict[str, Any], str]] = []
    for ep in st_pool + mt_pool:
        ref_jobs.append((f"tgt::{ep['ep_id']}", ep["target_board"], ep["di_key"]))
        if ep["prev_board"] is not None:
            ref_jobs.append((f"prev::{ep['ep_id']}", ep["prev_board"], ep["di_key"]))
    ref_cache = {k: v for k, v in ref_pool.map(_render_ref_worker, ref_jobs) if v is not None}

    st_pool = [ep for ep in st_pool if f"tgt::{ep['ep_id']}" in ref_cache]
    mt_pool = [ep for ep in mt_pool if f"tgt::{ep['ep_id']}" in ref_cache and f"prev::{ep['ep_id']}" in ref_cache]
    all_eps = st_pool + mt_pool
    tgt_embs = clap.embed([(ref_cache[f"tgt::{ep['ep_id']}"]["audio"], ref_cache[f"tgt::{ep['ep_id']}"]["sr"], ref_cache[f"tgt::{ep['ep_id']}"]["act_sec"]) for ep in all_eps])
    for ep, emb in zip(all_eps, tgt_embs):
        ref_cache[f"tgt::{ep['ep_id']}"]["emb"] = emb
    prev_mt_embs = clap.embed([(ref_cache[f"prev::{ep['ep_id']}"]["audio"], ref_cache[f"prev::{ep['ep_id']}"]["sr"], ref_cache[f"prev::{ep['ep_id']}"]["act_sec"]) for ep in mt_pool])
    for ep, emb in zip(mt_pool, prev_mt_embs):
        ref_cache[f"prev::{ep['ep_id']}"]["emb"] = emb
    print(f"[V11-GRPO] Pre-rendered & CLAP-cached {len(st_pool)} Scratch + {len(mt_pool)} Edit in {time.time()-t_pre:.1f}s", flush=True)

    pol_dev = torch.device(args.policy_device)
    ref_dev = torch.device(args.ref_device)
    tok = AutoTokenizer.from_pretrained(args.init_model, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    policy = AutoModelForCausalLM.from_pretrained(args.init_model, dtype=torch.bfloat16, attn_implementation="sdpa").to(pol_dev)
    ref_model = AutoModelForCausalLM.from_pretrained(args.ref_model, dtype=torch.bfloat16, attn_implementation="sdpa").to(ref_dev).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=0.01)
    sft_loader = SFTAnchorLoader(Path(args.packed_sft), tok, max_len=3584, seed=args.seed)

    marginal_window: deque = deque(maxlen=240)
    rng = random.Random(args.seed + 7)
    st_idx = mt_idx = 0
    rng.shuffle(st_pool)
    rng.shuffle(mt_pool)

    history_log: List[Dict[str, Any]] = []
    t_train_start = time.time()

    for step in range(1, args.max_steps + 1):
        t_step = time.time()
        warmup_steps = max(4, int(0.10 * args.max_steps))
        if step <= warmup_steps:
            cur_lr = args.lr * (step / warmup_steps)
        else:
            prog_lr = (step - warmup_steps) / max(1, args.max_steps - warmup_steps)
            cur_lr = args.lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog_lr)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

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

        trajs: List[Dict[str, Any]] = []
        for ep_i, ep in enumerate(batch_eps):
            tr = ref_cache[f"tgt::{ep['ep_id']}"]
            tgt_is_dry = board_is_dry(ep["target_board"])
            pr0 = ref_cache.get(f"prev::{ep['ep_id']}")
            inst_k = "bass" if "bass" in str(ep.get("instrument_family", "")).lower() else "guitar"

            # Sample Real (70%) vs Hammer AnonDev (20%) vs AnonFull (10%) per episode!
            allow_anon = not prompt_mentions_real_brand(ep["u1"])
            u_h = rng.random()
            if allow_anon and u_h < args.p_hammer_anon:
                h_mode = "anon_dev" if u_h < (args.p_hammer_anon * 0.67) else "anon_full"
            else:
                h_mode = "real"

            if ep["scenario"] == "edit" and pr0 is not None:
                d0 = env.composite_sound_matching_distance(pr0["audio"], pr0["metrics"], tr["audio"], tr["metrics"], tr["sr"], tr["act_sec"])
                init_phi = float(d0["phi"])
                init_aura, _, _ = _aura_dist(pr0["audio"], tr["audio"], sr=tr["sr"])
                init_clap = float(np.dot(pr0["emb"], tr["emb"]))
                init_metrics = pr0["metrics"]
                init_blocks = ep["prev_board"]["blocks"]
                c_nms = rag.retrieve_multiturn(ep["u1"], [b["plugin"] for b in init_blocks], instrument=inst_k, k_add=3, max_total=10, include_l0=(h_mode == "real"))
            else:
                init_phi = init_aura = init_clap = init_metrics = None
                init_blocks = []
                c_nms = rag.retrieve_scratch(ep["u1"], instrument=inst_k, k=args.scratch_k, include_l0=(h_mode == "real"))

            # Pre-sample episode-consistent HammerAliasMap over all 121 devices so dynamic Turn 2-3 additions share consistent aliases!
            hmap = HammerAliasMap.sample(list(rag.by_name.keys()), rag.by_name, rng, mode=h_mode, namespace="train")
            ep_sys = format_hammer_system_prompt(rag, c_nms, hmap, include_l0=(h_mode == "real"), max_knobs=6)

            if ep["scenario"] == "edit" and pr0 is not None:
                prev_al_dsl = hmap.alias_dsl_text(sp_dsl.board_json_to_sp_dsl(ep["prev_board"], omit_defaults=True))
                if ep.get("chat_init"):
                    init_msgs = [
                        {"role": "system", "content": ep_sys},
                        {"role": "user", "content": "做一个清脆紧致的放克切音电吉他音色"},
                        {"role": "assistant", "content": sp_dsl.format_sp_dsl_fenced(prev_al_dsl)},
                        {"role": "user", "content": ep["u1"]},
                    ]
                else:
                    init_msgs = [
                        {"role": "system", "content": ep_sys},
                        {"role": "user", "content": f"当前 LV2 音色链：\n```dsl\n{prev_al_dsl}\n```\n\n修改需求：{ep['u1']}"},
                    ]
            else:
                init_msgs = [
                    {"role": "system", "content": ep_sys},
                    {"role": "user", "content": ep["u1"]},
                ]

            for g_i in range(args.group_size):
                trajs.append({
                    "ep_i": ep_i, "g_i": g_i, "ep": ep, "inst_k": inst_k, "hmap": hmap,
                    "persona": PERSONAS[(step * 7 + ep_i * 3 + g_i) % len(PERSONAS)],
                    "tgt_ref": tr, "tgt_is_dry": tgt_is_dry,
                    "msgs": [dict(m) for m in init_msgs],
                    "user_msgs_raw": [ep["u1"]],
                    "done": False, "converged_turn": None, "turns": [],
                    "last_phi": init_phi, "last_aura": init_aura, "last_clap": init_clap,
                    "last_metrics": init_metrics, "last_blocks": init_blocks,
                    "pending_axes": [], "pending_must_rem": [], "pending_overshoot": False,
                })

        policy.eval()
        policy.gradient_checkpointing_disable()
        for turn in range(1, args.max_turns + 1):
            active = [tj for tj in trajs if not tj["done"]]
            if not active:
                break

            prompts_txt = [tok.apply_chat_template(tj["msgs"], tokenize=False, add_generation_prompt=True) for tj in active]
            torch.cuda.empty_cache()
            gen_texts, turn_prompt_ids, turn_resp_ids = [], [], []
            gen_chunk = 8
            for ci in range(0, len(prompts_txt), gen_chunk):
                sub_p = prompts_txt[ci : ci + gen_chunk]
                enc = tok(sub_p, return_tensors="pt", padding=True, truncation=True, max_length=4096).to(pol_dev)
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
                for j_loc in range(len(sub_p)):
                    attn = enc["attention_mask"][j_loc].bool()
                    p_ids = enc["input_ids"][j_loc][attn].tolist()
                    r_raw = gen_ids[j_loc, in_len:].tolist()
                    r_clean = []
                    for tid in r_raw:
                        r_clean.append(tid)
                        if tid == tok.eos_token_id:
                            break
                    if not r_clean:
                        r_clean = [tok.eos_token_id]
                    turn_prompt_ids.append(p_ids)
                    turn_resp_ids.append(r_clean)
                    gen_texts.append(tok.decode(r_clean, skip_special_tokens=True))
                del enc, gen_ids
            torch.cuda.empty_cache()

            lv2_jobs = [
                {
                    "idx": j,
                    "text": gen_texts[j],
                    "di_key": active[j]["ep"]["di_key"],
                    "is_scratch_t1": (active[j]["ep"]["scenario"] == "scratch" and turn == 1),
                    "prev_blocks": active[j]["last_blocks"],
                    "h_mode": active[j]["hmap"].mode,
                    "dev_to_alias": active[j]["hmap"].dev_to_alias,
                    "knob_to_alias": active[j]["hmap"].knob_to_alias,
                }
                for j in range(len(active))
            ]
            lv2_outs = list(ref_pool.map(_eval_turn_v11_worker, lv2_jobs))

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
                        "turn": turn, "prompt_ids": turn_prompt_ids[j], "resp_ids": turn_resp_ids[j],
                        "r_turn": float(r_t), "lv2_ok": False, "hygiene_ok": False,
                        "cot_faithful": False, "phi": None, "d_aura": None, "mr_stft": None,
                        "clap": None, "plugins": lo["plugins"],
                        "dir_score": None, "inverted": False, "feasible_st1": False,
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
                    r_ac = _satisficing_aura(d_aura, plateau=0.50, zero_at=1.25, max_r=1.35)
                    r_cl = 0.70 * max(-0.4, min(1.0, (clap_cur - 0.78) / 0.20))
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
                        prev_p_set = {b["plugin"] for b in prev_c}
                        cur_p_set = {b["plugin"] for b in cur_c}
                        pres_bonus = 0.22 * (len(prev_p_set & cur_p_set) / max(1, len(prev_p_set)))

                    r_t = r_prog + r_dir_term + pres_bonus + lo["cot_score"] - lo["hyg_pen"]

                gap = compute_acoustic_gap(
                    lo["metrics"], tr["metrics"], phi_cur, clap_cur=clap_cur,
                    prev_metrics=tj["last_metrics"], phi_prev=tj["last_phi"],
                    cur_plugins=lo["plugins"], tgt_is_dry=tj["tgt_is_dry"],
                    prev_expected_axes=tj["pending_axes"] if turn >= 2 else None,
                )
                feasible_st1 = bool(is_scratch_t1 and lo["hygiene_ok"] and (not lo["cot_unfaithful"]) and d_aura <= 0.85)

                tj["turns"].append({
                    "turn": turn, "prompt_ids": turn_prompt_ids[j], "resp_ids": turn_resp_ids[j],
                    "r_turn": float(r_t), "lv2_ok": True, "hygiene_ok": lo["hygiene_ok"],
                    "cot_faithful": not lo["cot_unfaithful"], "phi": phi_cur, "d_aura": d_aura,
                    "mr_stft": mr_cur, "mel_aw": mel_cur, "clap": clap_cur, "plugins": lo["plugins"],
                    "dir_score": dir_score, "inverted": any_inv, "feasible_st1": feasible_st1,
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
                    hmap = tj["hmap"]
                    c_nms = rag.retrieve_multiturn(
                        fb, [b["plugin"] for b in tj["last_blocks"]],
                        instrument=tj["inst_k"], k_add=3, max_total=10, include_l0=(hmap.mode == "real"),
                    )
                    tj["msgs"][0] = {
                        "role": "system",
                        "content": format_hammer_system_prompt(rag, c_nms, hmap, include_l0=(hmap.mode == "real"), max_knobs=6),
                    }

        # Anti-collapse (Feasible-Set Jaccard Diversity + Prior-Normalized Marginal Bonus)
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

        for tj in trajs:
            if not tj["turns"]:
                continue
            last_tr = tj["turns"][-1]
            if last_tr["lv2_ok"] and last_tr["d_aura"] is not None:
                r_term = _satisficing_aura(last_tr["d_aura"], plateau=0.50, zero_at=1.25, max_r=1.35)
                if last_tr["clap"] is not None:
                    r_term += 0.85 * max(-0.5, min(1.0, (last_tr["clap"] - 0.78) / 0.20))
                if tj["converged_turn"] is not None:
                    r_term += {1: 0.30, 2: 0.20, 3: 0.10}.get(tj["converged_turn"], 0.05)
            else:
                r_term = -1.0

            T = len(tj["turns"])
            g_acc = r_term
            for idx_t in range(T - 1, -1, -1):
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
                        samples.append({"prompt_ids": r["prompt_ids"], "resp_ids": r["resp_ids"], "adv": float(adv)})

        if not samples:
            continue

        policy.eval()
        with torch.no_grad():
            for s in samples:
                s["old_lp"] = _token_logprobs_for_response(policy, s["prompt_ids"], s["resp_ids"], pol_dev).detach()
                s["ref_lp"] = _token_logprobs_for_response(ref_model, s["prompt_ids"], s["resp_ids"], ref_dev).to(pol_dev).detach()

        policy.train()
        policy.gradient_checkpointing_enable()
        n_samp = len(samples)
        last_kl = last_sft = 0.0

        for ppo_ep in range(args.ppo_epochs):
            opt.zero_grad(set_to_none=True)
            kl_acc = 0.0
            for s in samples:
                cur_lp = _token_logprobs_for_response(policy, s["prompt_ids"], s["resp_ids"], pol_dev)
                ratio = torch.exp(torch.clamp(cur_lp - s["old_lp"], -10.0, 10.0))
                adv_t = torch.tensor(s["adv"], dtype=torch.float32, device=pol_dev)
                pg_loss = -torch.min(ratio * adv_t, torch.clamp(ratio, 1.0 - args.eps_low, 1.0 + args.eps_high) * adv_t).mean()
                log_r = torch.clamp(s["ref_lp"] - cur_lp, -10.0, 10.0)
                kl_val = (torch.exp(log_r) - log_r - 1.0).mean()
                ((pg_loss + args.beta * kl_val) / n_samp).backward()
                kl_acc += float(kl_val.item()) / n_samp

            sft_val = 0.0
            if args.sft_mix_weight > 0.0 and ppo_ep == args.ppo_epochs - 1:
                for _ in range(2):
                    s_inp, s_lbl = sft_loader.next_pair(pol_dev)
                    s_loss = policy(input_ids=s_inp, labels=s_lbl, use_cache=False).loss
                    (args.sft_mix_weight * s_loss / 2.0).backward()
                    sft_val += float(s_loss.item()) / 2.0

            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            last_kl, last_sft = kl_acc, sft_val

        all_t_recs = [r for tj in trajs for r in tj["turns"]]
        t1_mrs = [tj["turns"][0]["mr_stft"] for tj in trajs if tj["turns"] and tj["turns"][0].get("mr_stft") is not None]
        fin_mrs = [tj["turns"][-1]["mr_stft"] for tj in trajs if tj["turns"] and tj["turns"][-1].get("mr_stft") is not None]
        fin_claps = [tj["turns"][-1]["clap"] for tj in trajs if tj["turns"] and tj["turns"][-1].get("clap") is not None]
        conv_rate = sum(1 for tj in trajs if tj["converged_turn"] is not None) / max(1, len(trajs)) * 100.0
        hyg_rate = sum(1 for r in all_t_recs if r["hygiene_ok"]) / max(1, len(all_t_recs)) * 100.0
        faith_rate = sum(1 for r in all_t_recs if r["cot_faithful"]) / max(1, len(all_t_recs)) * 100.0
        dirs = [r["dir_score"] for r in all_t_recs if r["dir_score"] is not None]
        uniq_m = len(set(p for pl in marginal_window for p in pl))

        row_log = {
            "step": step, "lr": round(cur_lr, 9), "n_turns_upd": n_samp,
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
                f"  [V11-GRPO step={step:03d}/{args.max_steps}] turns={n_samp:2d} | "
                f"MR-STFT: T1={row_log['t1_mr_stft']}->Fin={row_log['fin_mr_stft']} | CLAP={row_log['fin_clap']} | "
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

    policy.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    (out_dir / "v11_grpo_train_log.json").write_text(json.dumps(history_log, ensure_ascii=False, indent=2), encoding="utf-8")
    ref_pool.shutdown(wait=False)
    print(f"[V11 Hammer+Auraloss Online Multi-Turn GRPO] DONE in {(time.time()-t_train_start)/60.0:.1f} min -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
