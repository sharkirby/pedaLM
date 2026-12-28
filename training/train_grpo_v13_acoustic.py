#!/usr/bin/env python3
"""V13 Online Reference-Free Blind-Ear `Tournament-4pack` Acoustic GRPO (+ Surgical Multi-Turn Preservation).

Zero community-GT cloning on Single-Turn:
  - For each single-turn prompt x, policy generates G=4 rollouts sharing the cached ~19.2k DenseCatalogV13 prefix.
  - All 4 rollouts render via real LV2 on genre-matched Active-RMS calibrated DIs, loudness-match to -18 dBFS,
    permute randomly into ONE 12.4s MP3, and receive blind-ear scores [s1..s4] via 1 `Tournament-4pack` Astra call
    (ZERO plugin names / ZERO DSL shown!).
  - Group-relative advantages A_i = (R_i - mean(R)) / (std(R) + 0.25) drive pure acoustic self-improvement,
    combined with strict LV2 hygiene penalties (0% bad_param, dead_fx, multi_amp, guitar_bass_amp).
  - Interleaved 50/50 with local $0 surgical Multi-Turn edit groups (physical-axis direction obedience +
    untouched-block preservation + Auraloss closer-to-target + 15% Hammer unseen-gear steps) so multi-turn
    precision stays >=98%!
  - Works seamlessly on 1 single 32 GB RTX 5090 (by swapping frozen ref weights cleanly to CPU during rollout/opt)
    OR across 2 GPUs!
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
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import torch
import torch.nn.functional as F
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
from dense_catalog_v12 import render_qwen3_system_prefix  # type: ignore
from dense_catalog_v13 import DenseCatalogV13  # type: ignore
from eval_astra_mt20_fair_and_judge import CONN_PATH as ASTRA_CONN_PATH, write_mp3_stereo  # type: ignore
from eval_micro_astra_calib import _clip_28s_norm, call_micro_astra  # type: ignore
from hammer_alias import HammerAliasMap  # type: ignore
from ood_procedural_mt import (  # type: ignore
    CHORUS_SET,
    COMP_SET,
    FUZZ_SET,
    GATE_SET,
    sample_ood_compound_edit_task,
    score_ood_compound_edit,
)
from shared_prefix_qwen3 import SharedPrefixQwen3ForCausalLM, StaticPrefixGenerator  # type: ignore
from synth_v13_acoustic_tournament import DI_DIR, DI_SPEC, SLOT_SUB_POOLS, get_usage_usd, pick_di_key  # type: ignore
from train_grpo_v8_multiturn import _detect_think_loop  # type: ignore
from train_sft_v12_full121 import _collate_suffixes  # type: ignore

CARD_DIR = ROOT / "card_pipeline/out/cards_v25"
OOD_ST_PATH = ROOT / "dataset/v13_ood_rl/ood_st_queries_3500.jsonl"
FALLBACK_ST_PATH = ROOT / "dataset/v13_studio_data/prompts_2200.jsonl"
BASS_ONLY_AMPS = {"GxSVT", "GxVBassPreAmp", "GxCabBass15", "GxAlembic"}

_W_HOST = None
_W_DIS = None


def _init_worker():
    global _W_HOST, _W_DIS
    _W_HOST = eng.LV2LinuxEngine(force_rebuild=False)
    _W_DIS = {}
    for k, (fn, max_sec, target_rms) in DI_SPEC.items():
        y_lr, sr, act_sec = eng.load_di_wav(str(DI_DIR / fn), max_sec=max_sec, tail_sec=1.5)
        y_cal = calib.calibrate_di_active_rms(y_lr, sr=sr, act_sec=act_sec, target_act_rms_db=target_rms)
        _W_DIS[k] = (y_cal, sr, act_sec)


def _eval_rollout_lv2(task: Tuple[str, str, str, Dict[str, Any], Optional[Dict[str, Any]]]) -> Dict[str, Any]:
    """Worker: parse, hygiene check, and render one rollout (single-turn or multi-turn)."""
    text, di_key, inst, extra, hmap_dict = task
    y_di, sr, act_sec = _W_DIS[di_key]
    raw_b, perr = sp_dsl.extract_board_from_text(text, allow_json_fallback=False)
    if not raw_b or not raw_b.get("blocks"):
        return {"ok": False, "err": f"parse:{perr}", "clip": None}

    if hmap_dict is not None:
        a2d = hmap_dict["alias_to_dev"]
        a2d_l = {k.lower(): v for k, v in a2d.items()}
        for blk in raw_b.get("blocks") or []:
            nm = str(blk.get("plugin", "")).strip()
            blk["plugin"] = a2d.get(nm) or a2d_l.get(nm.lower()) or nm

    blocks = raw_b.get("blocks") or []
    plgs = [str(b.get("plugin", "")).strip() for b in blocks if b.get("plugin")]
    dead_fx = list(detect_dead_dry_blocks(blocks))
    think_loop = _detect_think_loop(text)

    # Check bad_param & resolve on host
    r_blks, r_dag, valid_score, rsn = calib._resolve_board_on_host(_W_HOST, raw_b)
    if r_blks is None:
        return {"ok": False, "err": f"resolve:{rsn}", "clip": None}

    bad_param = valid_score < 0.99
    try:
        y_out = _W_HOST.run_dag(r_dag, y_di) if r_dag is not None else _W_HOST.run_serial_chain(r_blks, y_di)
        y_out = np.asarray(y_out, dtype=np.float32)
        if y_out.size == 0 or not np.all(np.isfinite(y_out)):
            return {"ok": False, "err": "nan", "clip": None}
        rms = float(np.sqrt(np.mean(y_out.astype(np.float64) ** 2)) + 1e-12)
        if rms < 1e-6:
            return {"ok": False, "err": "silent", "clip": None}
    except Exception as e:
        return {"ok": False, "err": f"lv2:{e}", "clip": None}

    clip = _clip_28s_norm(y_out, sr=sr, act_sec=act_sec)
    metrics = eng.compute_guitar_psychoacoustics(y_out, sr=sr, active_sec=act_sec)
    slots = extra.get("slot_map") or {}
    amps = [p for p in plgs if slots.get(p) == "amp"]
    cabs = [p for p in plgs if slots.get(p) == "cab"]
    multi_amp = len(amps) >= 2
    g_bass_amp = (inst == "guitar") and any(p in BASS_ONLY_AMPS for p in plgs)

    # Check CoT faithfulness (only on real names)
    cot_ok = True
    if hmap_dict is None:
        try:
            faith = check_cot_faithfulness(text, blocks)
            cot_ok = bool(faith.get("faithful", True)) if isinstance(faith, dict) else bool(faith)
        except Exception:
            cot_ok = True

    out: Dict[str, Any] = {
        "ok": True,
        "err": "ok",
        "clip": clip,
        "metrics": metrics,
        "plugins": plgs,
        "blocks": blocks,
        "amps": amps,
        "cabs": cabs,
        "bad_param": bad_param,
        "dead_fx": bool(dead_fx),
        "multi_amp": multi_amp,
        "g_bass_amp": g_bass_amp,
        "think_loop": think_loop,
        "cot_ok": cot_ok,
    }

    # For P1-A ST tasks: deterministic negative & positive constraint verifier ($0)
    if extra.get("mode") == "st":
        forbid_slots = set(extra.get("forbid_slots") or [])
        req_slots = list(extra.get("req_slots") or [])
        space_id = str(extra.get("space_id") or "")
        plg_slots = {slots.get(p, "") for p in plgs}
        neg_viol = False
        if "reverb" in forbid_slots:
            if "reverb" in plg_slots or float(metrics.get("tail_vs_body_db", -40.0)) > -25.0:
                neg_viol = True
        if "delay" in forbid_slots and "delay" in plg_slots:
            neg_viol = True
        if "chorus" in forbid_slots and any(p in CHORUS_SET for p in plgs):
            neg_viol = True
        if space_id == "mono_focused" and float(metrics.get("stereo_width", 0.0)) > 0.25:
            neg_viol = True
        req_miss = 0
        for rsl in req_slots:
            if rsl in SLOT_SUB_POOLS:
                if not any(p in SLOT_SUB_POOLS[rsl] for p in plgs):
                    req_miss += 1
            elif rsl not in plg_slots:
                req_miss += 1
        out["neg_viol"] = neg_viol
        out["req_miss"] = req_miss

    # For P1-B Procedural OOD multi-turn edit tasks: exact Zero-GT before/after LV2 physics + untouched!
    if extra.get("mode") == "ood_mt":
        prev_b = extra["prev_board"]
        rb0, rd0, _, _ = calib._resolve_board_on_host(_W_HOST, prev_b)
        if rb0 is None:
            return {"ok": False, "err": "prev_resolve_fail", "clip": None}
        y_prev = _W_HOST.run_dag(rd0, y_di) if rd0 is not None else _W_HOST.run_serial_chain(rb0, y_di)
        m_prev = eng.compute_guitar_psychoacoustics(np.asarray(y_prev, dtype=np.float32), sr=sr, active_sec=act_sec)
        mt_eval = score_ood_compound_edit(prev_b, blocks, m_prev, metrics, extra["intents"], slots)
        out["ood_mt_eval"] = mt_eval
    return out


def _safe_lv2_eval_batch(
    lv2_pool: ProcessPoolExecutor,
    tasks: List[Tuple[str, str, str, Dict[str, Any], Optional[Dict[str, Any]]]],
    max_workers: int = 8,
) -> Tuple[ProcessPoolExecutor, List[Dict[str, Any]]]:
    """Run LV2 rollout batch with automatic recovery if a C LV2 plugin segfaults a worker."""
    try:
        return lv2_pool, list(lv2_pool.map(_eval_rollout_lv2, tasks))
    except BrokenProcessPool:
        print("  [LV2-WARN] BrokenProcessPool during GRPO rollout; salvaging rollouts individually...", flush=True)
        try:
            lv2_pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        outs: List[Dict[str, Any]] = []
        for t in tasks:
            sub = ProcessPoolExecutor(max_workers=1, initializer=_init_worker)
            try:
                outs.append(sub.submit(_eval_rollout_lv2, t).result(timeout=45))
            except Exception as e:
                outs.append({"ok": False, "err": f"segfault:{type(e).__name__}", "clip": None})
            finally:
                try:
                    sub.shutdown(wait=False, cancel_futures=True)
                except Exception:
                    pass
        fresh_pool = ProcessPoolExecutor(max_workers=max_workers, initializer=_init_worker)
        return fresh_pool, outs


def _pack_rl_sample(prompt_ids: List[int], resp_ids: List[int]) -> Tuple[List[int], List[int]]:
    ids = prompt_ids + resp_ids
    lbl = [-100] * len(prompt_ids) + resp_ids
    return ids, lbl


def _seq_token_logprobs(
    wrapper: SharedPrefixQwen3ForCausalLM,
    prefix_ids: torch.Tensor,
    suf_ids: torch.Tensor,
    suf_lbl: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(tok_lp [B, S-1], valid_mask [B, S-1])` via memory-efficient SharedPrefix wrapper."""
    tok_lp, valid = wrapper(prefix_ids, suf_ids, suf_lbl, return_token_logprobs=True)
    return tok_lp * valid.float(), valid


@torch.no_grad()
def _compute_logprobs_chunked(
    wrapper: SharedPrefixQwen3ForCausalLM,
    prefix_ids: torch.Tensor,
    samples: List[Dict[str, Any]],
    pad_id: int,
    device: torch.device,
    mb_size: int = 4,
    max_suf_len: int = 1600,
) -> List[torch.Tensor]:
    out_lps: List[torch.Tensor] = []
    wrapper.eval()
    for s in range(0, len(samples), mb_size):
        chunk = samples[s : s + mb_size]
        s_ids, s_lbl = _collate_suffixes([(x["suf_ids"], x["suf_lbl"]) for x in chunk], pad_id, max_suf_len)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lp, _ = _seq_token_logprobs(wrapper, prefix_ids, s_ids.to(device), s_lbl.to(device))
        for i in range(len(chunk)):
            L = min(len(chunk[i]["suf_ids"]), s_ids.shape[1]) - 1
            out_lps.append(lp[i, :L].detach().cpu())
    return out_lps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-model", required=True, help="V13 DPO (or SFT) checkpoint")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-steps", type=int, default=100)
    ap.add_argument("--st-per-step", type=int, default=2, help="OOD random ST blind-ear Tournament-4pack prompts per step")
    ap.add_argument("--mt-per-step", type=int, default=2, help="Procedural OOD compound-edit MT tasks per step ($0)")
    ap.add_argument("--ood-st-path", default=str(OOD_ST_PATH))
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--ppo-mb-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.2e-6)
    ap.add_argument("--beta", type=float, default=0.03)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--max-usd", type=float, default=2.5)
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    mp3_tmp = out_dir / "grpo_mp3_tmp"
    out_dir.mkdir(parents=True, exist_ok=True)
    mp3_tmp.mkdir(parents=True, exist_ok=True)

    conn = json.loads(ASTRA_CONN_PATH.read_text(encoding="utf-8"))
    u_start = get_usage_usd(conn)
    print(f"[V13 Acoustic GRPO] Start usage=${u_start or 0:.3f} | max_usd=${args.max_usd:.2f} | steps={args.max_steps}", flush=True)

    cat = DenseCatalogV13(CARD_DIR)
    slot_map = {p["name"]: p["slot"] for p in cat.profiles}
    canon_sys = cat.canonical_system_prompt(max_k=8)

    tok = AutoTokenizer.from_pretrained(args.init_model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)

    # Load 100% Unseen OOD Random Single-Turn Query Pool (P1-A: decoupled from SFT!)
    st_src = Path(args.ood_st_path) if Path(args.ood_st_path).exists() else FALLBACK_ST_PATH
    st_pool = [json.loads(ln) for ln in st_src.open(encoding="utf-8") if ln.strip()]
    rng.shuffle(st_pool)
    print(f"[V13 Acoustic GRPO] P1-A OOD ST Pool={len(st_pool)} ({st_src.name}) | P1-B MT=100% Procedural OOD Zero-GT", flush=True)

    # Load policy on GPU and keep frozen reference weights on CPU (swapped only for brief no-grad logp pass -> fits 1x 5090!)
    policy_base = AutoModelForCausalLM.from_pretrained(args.init_model, dtype=torch.bfloat16, trust_remote_code=True).to(device)
    policy_base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    policy_wrap = SharedPrefixQwen3ForCausalLM(policy_base)
    ref_state_cpu = {k: v.detach().cpu().clone() for k, v in policy_base.state_dict().items()}

    opt = torch.optim.AdamW(policy_base.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    lv2_pool = ProcessPoolExecutor(max_workers=8, initializer=_init_worker)
    log_rows: List[Dict[str, Any]] = []
    st_ptr = mt_ptr = 0

    try:
        for step in range(1, args.max_steps + 1):
            t_step = time.time()
            # Budget guard every 10 steps
            if step % 10 == 1:
                u_now = get_usage_usd(conn)
                if u_now is not None and u_start is not None and (u_now - u_start) >= args.max_usd:
                    print(f"[WATCHDOG] Reached spent=${u_now-u_start:.2f} >= ${args.max_usd:.2f} at step {step}. Stopping cleanly.", flush=True)
                    break

            # 85% canonical V13 catalog, 15% freshly shuffled Hammer anon_dev catalog (on MT + non-brand ST)
            use_hammer = (step % 7 == 0)
            if use_hammer:
                step_sys, hmap = cat.sample_shuffled_catalog(random.Random(args.seed + step), mode="anon_dev", namespace="train", max_k=8)
                hmap_dict = {"alias_to_dev": hmap.alias_to_dev}
            else:
                step_sys, hmap, hmap_dict = canon_sys, None, None

            step_prefix_txt = render_qwen3_system_prefix(tok, step_sys)
            step_prefix_ids = torch.tensor([tok(step_prefix_txt, add_special_tokens=False)["input_ids"]], dtype=torch.long, device=device)

            # 1. Sample rollouts via StaticPrefixGenerator (fast KV-cached G=4 parallel rollouts!)
            policy_base.gradient_checkpointing_disable()
            policy_base.eval()
            policy_base.config.use_cache = True
            sp_gen = StaticPrefixGenerator(policy_base, tok, step_sys, offload_base_cache=True)

            st_batch = [st_pool[(st_ptr + i) % len(st_pool)] for i in range(args.st_per_step)]
            st_ptr += args.st_per_step
            # P1-B: Synthesize 100% fresh procedural OOD starting boards + compound edit intents!
            mt_batch = [sample_ood_compound_edit_task(cat.by_name, cat.by_slot, rng) for _ in range(args.mt_per_step)]

            # Rollout ST groups (G=4)
            st_groups = []
            for r in st_batch:
                msgs = [{"role": "user", "content": r["prompt"]}]
                p_suf_ids = sp_gen._suffix_ids(msgs)[0].tolist()
                texts, _lps, resp_id_lists = sp_gen.generate_group_sampled(
                    msgs, num_samples=args.group_size, max_new_tokens=640, temperature=0.82, top_p=0.94
                )
                st_groups.append({"row": r, "suf_prompt_ids": p_suf_ids, "texts": texts, "resp_ids": resp_id_lists})

            # Rollout Procedural OOD MT groups (G=4)
            mt_groups = []
            for r in mt_batch:
                prev_dsl = sp_dsl.board_json_to_sp_dsl(r["prev_board"])
                if hmap is not None:
                    prev_dsl = hmap.alias_dsl_text(prev_dsl)
                u_msg = f"当前 LV2 音色链：\n```dsl\n{prev_dsl}\n```\n\n修改需求：{r['followup'].strip()}"
                msgs = [{"role": "user", "content": u_msg}]
                p_suf_ids = sp_gen._suffix_ids(msgs)[0].tolist()
                texts, _lps, resp_id_lists = sp_gen.generate_group_sampled(
                    msgs, num_samples=args.group_size, max_new_tokens=560, temperature=0.75, top_p=0.92
                )
                mt_groups.append({"row": r, "suf_prompt_ids": p_suf_ids, "texts": texts, "resp_ids": resp_id_lists})

            del sp_gen
            torch.cuda.empty_cache()

            # 2. Parallel LV2 render of ALL rollouts (ST + Procedural OOD MT)
            lv2_tasks = []
            for g in st_groups:
                r = g["row"]
                dk = r.get("di_key") if r.get("di_key") in DI_SPEC else pick_di_key(r)
                inst = r.get("instrument", "guitar")
                st_extra = {
                    "mode": "st", "slot_map": slot_map,
                    "forbid_slots": r.get("forbid_slots") or [],
                    "req_slots": r.get("req_slots") or [],
                    "space_id": r.get("space_id") or "",
                }
                for txt in g["texts"]:
                    lv2_tasks.append((txt, dk, inst, st_extra, hmap_dict))
            for g in mt_groups:
                r = g["row"]
                inst = r["instrument"]
                dk = "fbass" if inst == "bass" else "rock"
                extra = {
                    "mode": "ood_mt", "slot_map": slot_map,
                    "prev_board": r["prev_board"],
                    "intents": r["intents"],
                }
                for txt in g["texts"]:
                    lv2_tasks.append((txt, dk, inst, extra, hmap_dict))

            lv2_pool, lv2_outs = _safe_lv2_eval_batch(lv2_pool, lv2_tasks, max_workers=8)
            st_lv2 = [lv2_outs[i * args.group_size : (i + 1) * args.group_size] for i in range(len(st_groups))]
            off_mt = len(st_groups) * args.group_size
            mt_lv2 = [lv2_outs[off_mt + i * args.group_size : off_mt + (i + 1) * args.group_size] for i in range(len(mt_groups))]

            # 3. Online Blind-Ear `Tournament-4pack` Astra scoring for ST groups (parallel threads!)
            def _score_st_group(g_idx: int) -> List[float]:
                g = st_groups[g_idx]
                l_outs = st_lv2[g_idx]
                valid_cnt = sum(1 for x in l_outs if x["ok"])
                if valid_cnt < 2:
                    return [0.0 if x["ok"] else -1.5 for x in l_outs]

                perm = list(range(args.group_size))
                random.Random(args.seed + step * 31 + g_idx).shuffle(perm)
                gap = np.zeros((2, int(0.4 * 48000)), dtype=np.float32)
                sil = np.zeros((2, int(2.8 * 48000)), dtype=np.float32)
                segs = []
                for pos, ri in enumerate(perm):
                    if pos > 0:
                        segs.append(gap)
                    segs.append(l_outs[ri]["clip"] if l_outs[ri]["ok"] else sil)
                mp3_p = mp3_tmp / f"s{step:03d}_g{g_idx}.mp3"
                write_mp3_stereo(np.concatenate(segs, axis=1), 48000, mp3_p)

                inst_zh = "电贝斯" if g["row"].get("instrument") == "bass" else "电吉他"
                jp = (
                    f"你是严苛的电吉他/贝斯棚录母带裁判。音频含同一目标下的 4 个匿名候选音色（每段2.8秒，间隔0.4秒静音，已-18dBFS对齐）。\n"
                    f"乐器:{inst_zh}｜目标:{g['row']['prompt']}\n"
                    f"请逐一仔细聆听 Seg1-Seg4 并严格拉开差距打分（1.0-10.0，精准到0.5；无声/尖刺/闷糊/过载错位/漏需求效果器/违背负向约束打<=6.5；棚录级好听打>=8.5），给出rank。\n"
                    f'仅输出紧凑JSON:{{"c1":{{"s":8.0,"tag":"<=10字","bug":"无"}},"c2":{{...}},"c3":{{...}},"c4":{{...}},"rank":[1,2,3,4]}}'
                )
                res = call_micro_astra(conn, jp, mp3_p, f"v13grpo_s{step}_{g_idx}", max_out=560)
                mp3_p.unlink(missing_ok=True)
                raw_sc = [6.5] * args.group_size
                if res.get("ok") and res.get("parsed"):
                    p_obj = res["parsed"]
                    for pos, ri in enumerate(perm, 1):
                        val = p_obj.get(f"c{pos}")
                        if isinstance(val, dict):
                            raw_sc[ri] = float(val.get("s", 6.5))
                        elif isinstance(val, (int, float)):
                            raw_sc[ri] = float(val)

                # Combine pure blind-ear score (normalized to [-1, +2]) + strict hygiene penalties
                rewards = []
                for ri, lo in enumerate(l_outs):
                    if not lo["ok"]:
                        rewards.append(-2.0)
                        continue
                    r_ear = (raw_sc[ri] - 6.5) / 2.0  # 8.5 -> +1.0, 9.5 -> +1.5, 4.5 -> -1.0
                    pen = 0.0
                    if lo["bad_param"]:
                        pen += 0.9
                    if lo["dead_fx"]:
                        pen += 0.7
                    if lo["multi_amp"]:
                        pen += 0.8
                    if lo["g_bass_amp"]:
                        pen += 0.9
                    if lo["think_loop"]:
                        pen += 0.6
                    if not lo["cot_ok"]:
                        pen += 0.35
                    if lo.get("neg_viol"):
                        pen += 0.85
                    if lo.get("req_miss", 0) > 0:
                        pen += 0.35 * min(2, int(lo["req_miss"]))
                    rewards.append(r_ear - pen)
                return rewards

            with ThreadPoolExecutor(max_workers=len(st_groups)) as tpool:
                st_rewards = list(tpool.map(_score_st_group, range(len(st_groups))))

            # 4. Score Procedural OOD MT groups locally ($0 Zero-GT LV2 physics + untouched preservation!)
            mt_rewards = []
            for g_idx, l_outs in enumerate(mt_lv2):
                rews = []
                for lo in l_outs:
                    if not lo["ok"] or "ood_mt_eval" not in lo:
                        rews.append(-2.0)
                        continue
                    me = lo["ood_mt_eval"]
                    pen = (0.9 if lo["bad_param"] else 0.0) + (0.7 if lo["dead_fx"] else 0.0) + (0.6 if lo["think_loop"] else 0.0) + (0.35 if not lo["cot_ok"] else 0.0)
                    rews.append(me["reward"] - pen)
                mt_rewards.append(rews)

            # 5. Build GRPO advantage samples
            samples: List[Dict[str, Any]] = []
            all_st_r, all_mt_r = [], []
            for g, rews in zip(st_groups, st_rewards):
                all_st_r.extend(rews)
                mu, sd = float(np.mean(rews)), float(np.std(rews))
                for i in range(args.group_size):
                    adv = max(-2.5, min(2.5, (rews[i] - mu) / (sd + 0.25)))
                    if abs(adv) > 1e-3 and g["resp_ids"][i]:
                        s_ids, s_lbl = _pack_rl_sample(g["suf_prompt_ids"], g["resp_ids"][i])
                        samples.append({"suf_ids": s_ids, "suf_lbl": s_lbl, "adv": float(adv)})

            for g, rews in zip(mt_groups, mt_rewards):
                all_mt_r.extend(rews)
                mu, sd = float(np.mean(rews)), float(np.std(rews))
                for i in range(args.group_size):
                    adv = max(-2.5, min(2.5, (rews[i] - mu) / (sd + 0.25)))
                    if abs(adv) > 1e-3 and g["resp_ids"][i]:
                        s_ids, s_lbl = _pack_rl_sample(g["suf_prompt_ids"], g["resp_ids"][i])
                        samples.append({"suf_ids": s_ids, "suf_lbl": s_lbl, "adv": float(adv)})

            if not samples:
                print(f"  [Step {step:3d}] Zero-variance group, skipping update.", flush=True)
                continue

            # 6. Compute old_lp (current policy) & ref_lp (temporary weight swap on GPU -> 0 extra GPU VRAM!)
            policy_base.config.use_cache = False
            policy_base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            old_lps = _compute_logprobs_chunked(policy_wrap, step_prefix_ids, samples, pad_id, device, mb_size=args.ppo_mb_size)

            pol_state_cpu = {k: v.detach().cpu() for k, v in policy_base.state_dict().items()}
            policy_base.load_state_dict(ref_state_cpu, strict=True)
            ref_lps = _compute_logprobs_chunked(policy_wrap, step_prefix_ids, samples, pad_id, device, mb_size=args.ppo_mb_size)
            policy_base.load_state_dict(pol_state_cpu, strict=True)
            del pol_state_cpu
            torch.cuda.empty_cache()

            for i in range(len(samples)):
                samples[i]["old_lp"] = old_lps[i]
                samples[i]["ref_lp"] = ref_lps[i]

            # 7. Exact Shared-Prefix GRPO PPO-Clip + KL Update
            policy_wrap.train()
            opt.zero_grad(set_to_none=True)
            n_mbs = math.ceil(len(samples) / args.ppo_mb_size)
            tot_loss = tot_kl = 0.0
            for s in range(0, len(samples), args.ppo_mb_size):
                chunk = samples[s : s + args.ppo_mb_size]
                s_ids, s_lbl = _collate_suffixes([(x["suf_ids"], x["suf_lbl"]) for x in chunk], pad_id, 1600)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    cur_lp, valid = _seq_token_logprobs(policy_wrap, step_prefix_ids, s_ids.to(device), s_lbl.to(device))
                    mb_loss = torch.tensor(0.0, device=device)
                    mb_kl = 0.0
                    for i, x in enumerate(chunk):
                        L = len(x["old_lp"])
                        m_i = valid[i, :L]
                        n_v = m_i.float().sum().clamp(min=1.0)
                        c_i = cur_lp[i, :L]
                        o_i = x["old_lp"].to(device)
                        r_i = x["ref_lp"].to(device)
                        ratio = torch.exp((c_i - o_i).clamp(-10.0, 10.0))
                        adv = x["adv"]
                        surr1 = ratio * adv
                        surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv
                        pg_loss = -(torch.minimum(surr1, surr2) * m_i.float()).sum() / n_v
                        # Schulman k3 KL estimator
                        log_r = (r_i - c_i).clamp(-10.0, 10.0)
                        kl_tok = torch.exp(log_r) - log_r - 1.0
                        kl_i = (kl_tok * m_i.float()).sum() / n_v
                        mb_loss = mb_loss + (pg_loss + args.beta * kl_i) / len(chunk)
                        mb_kl += float(kl_i.detach().item()) / len(chunk)
                    (mb_loss / n_mbs).backward()
                    tot_loss += float(mb_loss.detach().item()) / n_mbs
                    tot_kl += mb_kl / n_mbs

            torch.nn.utils.clip_grad_norm_(policy_base.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)

            st_ok = sum(1 for g in st_lv2 for x in g if x["ok"])
            mt_ok = sum(1 for g in mt_lv2 for x in g if x["ok"])
            rec = {
                "step": step,
                "hammer": use_hammer,
                "st_r_mean": round(float(np.mean(all_st_r)), 3) if all_st_r else 0.0,
                "mt_r_mean": round(float(np.mean(all_mt_r)), 3) if all_mt_r else 0.0,
                "st_ok": f"{st_ok}/{len(st_groups)*args.group_size}",
                "mt_ok": f"{mt_ok}/{len(mt_groups)*args.group_size}",
                "loss": round(tot_loss, 4),
                "kl": round(tot_kl, 4),
                "step_s": round(time.time() - t_step, 1),
            }
            log_rows.append(rec)
            print(
                f"  [GRPO {step:3d}/{args.max_steps}{' H' if use_hammer else ' C'}] "
                f"st_r={rec['st_r_mean']:+.3f}({rec['st_ok']}) mt_r={rec['mt_r_mean']:+.3f}({rec['mt_ok']}) "
                f"loss={rec['loss']:.4f} kl={rec['kl']:.4f} ({rec['step_s']:.1f}s)",
                flush=True,
            )
            if step % 20 == 0:
                ck = out_dir / f"checkpoint-step{step}"
                policy_base.save_pretrained(str(ck))
                tok.save_pretrained(str(ck))
    finally:
        lv2_pool.shutdown(wait=False)

    policy_base.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    (out_dir / "v13_grpo_train_log.json").write_text(json.dumps(log_rows, indent=2), encoding="utf-8")
    u_end = get_usage_usd(conn)
    spent = (u_end - u_start) if (u_end is not None and u_start is not None) else 0.0
    print(f"[V13 Acoustic GRPO DONE] Saved to {out_dir} in {(time.time()-t0)/60:.1f}m | Astra spent=${spent:.3f}", flush=True)


if __name__ == "__main__":
    main()
