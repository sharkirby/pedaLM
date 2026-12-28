#!/usr/bin/env python3
"""V14 P2-A $0 Online Hammer + Counterfactual Polarity + Procedural-MT Shared-Prefix GRPO.

Designed to run right after V14 P2-A SFT (`qwen3_0.6b_sft_v14_p2a`) on 1x RTX 5090 ($0 API cost!):
  - 45% steps: Fresh unseen-catalog Hammer (`anon_dev` / `anon_full`, disjoint train namespace)
      * 2 OOD ST queries + 2 Procedural OOD Multi-Turn edits
      * STRICT catalog alias legality (zero real-name leakage, zero hallucinated aliases) +
        strict knob symbol legality + real LV2 QC + OOD constraint verifier + LV2 physical delta + untouched!
  - 30% steps: Zero-render Counterfactual Polarity-Symmetry (`↑` vs `↓反`) & Knob-Swap (compact + Full-121)
      * Exact sign-multiplication verifier `(user_intent x card_polarity)` + sibling knob preservation!
  - 25% steps: Canonical V13 Anchor (`cat_canonical`, 19,175 tokens)
      * Procedural OOD MT + OOD ST hygiene/constraint anchor to guarantee ZERO regression on `R_canonical`!

Fits comfortably in ~16-18 GB VRAM via CPU-swapped frozen reference weights (`ref_state_cpu`) and
`SharedPrefixQwen3ForCausalLM` gradient checkpointing.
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
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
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
import lv2_engine_linux as eng  # type: ignore
import sp_dsl  # type: ignore
from build_v8_multiturn_sft import detect_dead_dry_blocks  # type: ignore
from build_v14_p2a_dataset import (  # type: ignore
    _CFR_AXIS_SPECS,
    _DISTRACTOR_AXES,
    _fmt_num,
    _format_cfr_sys_prompt,
    _sample_train_alias,
)
from dense_catalog_v12 import render_qwen3_system_prefix  # type: ignore
from dense_catalog_v13 import DenseCatalogV13  # type: ignore
import hammer_alias as ha  # type: ignore
from hammer_alias import HammerAliasMap, prompt_mentions_real_brand  # type: ignore
from ood_procedural_mt import (  # type: ignore
    CHORUS_SET,
    sample_ood_compound_edit_task,
    score_ood_compound_edit,
)
from shared_prefix_qwen3 import SharedPrefixQwen3ForCausalLM, StaticPrefixGenerator  # type: ignore
from synth_v13_acoustic_tournament import DI_DIR, DI_SPEC, SLOT_SUB_POOLS, pick_di_key  # type: ignore
from train_grpo_v8_multiturn import _detect_think_loop  # type: ignore
from train_grpo_v13_acoustic import _compute_logprobs_chunked, _pack_rl_sample, _seq_token_logprobs  # type: ignore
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


def _detect_anchor_or_think_loop(text: str) -> bool:
    """Catch both general think loops AND repeated `→ Alias[...]` anchor loops."""
    if _detect_think_loop(text):
        return True
    head = text.split("```")[0]
    if head.count("→") >= 7:
        return True
    # Repeated identical `Alias[...]` token >= 3 times
    toks = re.findall(r"([A-Za-z0-9_\-]+\[[^\]]+\])", head)
    if len(toks) >= 4 and len(set(toks)) <= max(1, len(toks) // 2):
        return True
    return False


def _eval_rollout_strict(task: Tuple[str, str, str, Dict[str, Any], Optional[Dict[str, Any]]]) -> Dict[str, Any]:
    """Strict Hammer-aware LV2 rollout evaluator: enforces 100% alias AND knob symbol legality!"""
    text, di_key, inst, extra, hmap_dict = task
    y_di, sr, act_sec = _W_DIS[di_key]
    think_loop = _detect_anchor_or_think_loop(text)
    raw_b, perr = sp_dsl.extract_board_from_text(text, allow_json_fallback=False)
    if not raw_b or not raw_b.get("blocks"):
        return {"ok": False, "err": f"parse:{perr}", "alias_ok": False, "bad_param": True, "think_loop": think_loop}

    alias_ok = True
    bad_knob_alias = False
    n_blks = len(raw_b.get("blocks") or [])
    n_alias_valid = 0
    if hmap_dict is not None:
        mode = hmap_dict["mode"]
        a2d = hmap_dict["alias_to_dev"]
        a2k = hmap_dict.get("alias_to_knob") or {}
        for blk in raw_b.get("blocks") or []:
            anm = str(blk.get("plugin", "")).strip()
            real_nm = a2d.get(anm)
            if real_nm:
                n_alias_valid += 1
        alias_frac = float(n_alias_valid) / float(max(n_blks, 1))
        if n_alias_valid < n_blks:
            alias_ok = False
            raw_plgs = [str(b.get("plugin", "")).strip() for b in (raw_b.get("blocks") or [])]
            dup_raw = len(raw_plgs) != len(set(raw_plgs))
            return {
                "ok": False, "err": "partial_alias", "alias_ok": False,
                "alias_frac": alias_frac, "dup_block": dup_raw,
                "bad_param": True, "think_loop": think_loop,
            }
        for blk in raw_b.get("blocks") or []:
            anm = str(blk.get("plugin", "")).strip()
            real_nm = a2d[anm]
            blk["plugin"] = real_nm
            if mode == "anon_full":
                akm = a2k.get(real_nm) or {}
                ps = blk.get("params") or {}
                new_ps = {}
                for k, v in ps.items():
                    if k not in akm:
                        bad_knob_alias = True
                        new_ps[k] = v
                    else:
                        new_ps[akm[k]] = v
                blk["params"] = new_ps
    else:
        alias_frac = 1.0

    blocks = raw_b.get("blocks") or []
    plgs = [str(b.get("plugin", "")).strip() for b in blocks if b.get("plugin")]
    dead_fx = bool(detect_dead_dry_blocks(blocks))
    dup_block = len(plgs) != len(set(plgs))

    r_blks, r_dag, valid_score, rsn = calib._resolve_board_on_host(_W_HOST, raw_b)
    if r_blks is None:
        return {"ok": False, "err": f"resolve:{rsn}", "alias_ok": alias_ok, "bad_param": True}

    bad_param = bad_knob_alias or (valid_score < 0.99)
    try:
        y_out = _W_HOST.run_dag(r_dag, y_di) if r_dag is not None else _W_HOST.run_serial_chain(r_blks, y_di)
        y_out = np.asarray(y_out, dtype=np.float32)
        if y_out.size == 0 or not np.all(np.isfinite(y_out)):
            return {"ok": False, "err": "nan", "alias_ok": alias_ok, "bad_param": bad_param}
        rms = float(np.sqrt(np.mean(y_out.astype(np.float64) ** 2)) + 1e-12)
        if rms < 1e-6:
            return {"ok": False, "err": "silent", "alias_ok": alias_ok, "bad_param": bad_param}
    except Exception as e:
        return {"ok": False, "err": f"lv2:{e}", "alias_ok": alias_ok, "bad_param": bad_param}

    metrics = eng.compute_guitar_psychoacoustics(y_out, sr=sr, active_sec=act_sec)
    slots = extra.get("slot_map") or {}
    amps = [p for p in plgs if slots.get(p) == "amp"]
    cabs = [p for p in plgs if slots.get(p) == "cab"]
    multi_amp = len(amps) >= 2
    g_bass_amp = (inst == "guitar") and any(p in BASS_ONLY_AMPS for p in plgs)
    has_amp = len(amps) >= 1
    has_cab = len(cabs) >= 1

    out: Dict[str, Any] = {
        "ok": True,
        "err": "ok",
        "alias_ok": alias_ok,
        "bad_param": bad_param,
        "dead_fx": dead_fx,
        "dup_block": dup_block,
        "multi_amp": multi_amp,
        "g_bass_amp": g_bass_amp,
        "has_amp": has_amp,
        "has_cab": has_cab,
        "think_loop": think_loop,
        "plugins": plgs,
        "metrics": metrics,
    }

    if extra.get("mode") == "st":
        forbid_slots = set(extra.get("forbid_slots") or [])
        req_slots = list(extra.get("req_slots") or [])
        space_id = str(extra.get("space_id") or "")
        plg_slots = {slots.get(p, "") for p in plgs}
        neg_viol = False
        if "reverb" in forbid_slots and ("reverb" in plg_slots or float(metrics.get("tail_vs_body_db", -40.0)) > -25.0):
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

    if extra.get("mode") == "ood_mt":
        prev_b = extra["prev_board"]
        rb0, rd0, _, _ = calib._resolve_board_on_host(_W_HOST, prev_b)
        if rb0 is None:
            return {"ok": False, "err": "prev_resolve_fail", "alias_ok": alias_ok, "bad_param": bad_param}
        y_prev = _W_HOST.run_dag(rd0, y_di) if rd0 is not None else _W_HOST.run_serial_chain(rb0, y_di)
        m_prev = eng.compute_guitar_psychoacoustics(np.asarray(y_prev, dtype=np.float32), sr=sr, active_sec=act_sec)
        out["ood_mt_eval"] = score_ood_compound_edit(prev_b, blocks, m_prev, metrics, extra["intents"], slots)

    return out


def _safe_eval_batch(pool: ProcessPoolExecutor, tasks, max_workers: int = 8):
    try:
        return pool, list(pool.map(_eval_rollout_strict, tasks))
    except BrokenProcessPool:
        try:
            pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        outs = []
        for t in tasks:
            sub = ProcessPoolExecutor(max_workers=1, initializer=_init_worker)
            try:
                outs.append(sub.submit(_eval_rollout_strict, t).result(timeout=45))
            except Exception as e:
                outs.append({"ok": False, "err": f"segfault:{type(e).__name__}", "alias_ok": False, "bad_param": True})
            finally:
                try:
                    sub.shutdown(wait=False, cancel_futures=True)
                except Exception:
                    pass
        return ProcessPoolExecutor(max_workers=max_workers, initializer=_init_worker), outs


def _build_online_cfr_step(rng: random.Random, cat: DenseCatalogV13, full121: bool) -> Tuple[str, List[Dict[str, Any]]]:
    """Build 1 online counterfactual GRPO catalog + 4 tasks (balanced 1st/2nd knob swap + ↑/↓反 polarity!)."""
    used: Set[str] = set()
    ax_map = {s["axis"]: s for s in _CFR_AXIS_SPECS}

    if not full121:
        # 50% pure 1-device 2-knob Swap+Polarity (directly breaks 1st-knob positional bias!)
        # 50% 8-device compact catalog with balanced 1st/2nd knob positions + 60% ↓反
        if rng.random() < 0.55:
            swap_pairs = [
                ("CAB/箱体", "低频", "亮度"),
                ("AMP/箱头", "饱和", "亮度"),
                ("REVERB/混响", "湿润", "尾音"),
                ("MOD/调制音高", "调制", "低频"),
                ("COMP/压缩", "压实", "亮度"),
                ("EQ/滤波均衡", "低频", "中频"),
                ("DRIVE/过载失真", "饱和", "中频"),
                ("REVERB/混响", "湿润", "亮度"),
            ]
            sl, ax1, ax2 = rng.choice(swap_pairs)
            dev = _sample_train_alias(rng, used)
            kpool = list(rng.choice(ha._TRAIN_KNOB_POOLS))
            rng.shuffle(kpool)
            k1, k2 = kpool[0], kpool[1]
            # Randomly assign ↑ or ↓反 independently to k1 and k2 (50% negative each)
            neg1 = (rng.random() < 0.5)
            neg2 = (rng.random() < 0.5)
            pol1 = "↓反" if neg1 else "↑"
            pol2 = "↓反" if neg2 else "↑"
            mn, mx = rng.choice([(0.0, 1.0), (-10.0, 10.0), (0.0, 10.0)])
            dv = round(mn + 0.5 * (mx - mn), 3)
            rng_s = f"{_fmt_num(mn)}..{_fmt_num(mx)}"
            card = f"## {sl}\n[{dev}|M] 实测可控\n  {k1}={_fmt_num(dv)}[{rng_s}]{ax1}{pol1}; {k2}={_fmt_num(dv)}[{rng_s}]{ax2}{pol2}"
            sys_p = _format_cfr_sys_prompt(card, use_v13_style=(rng.random() < 0.35), dev_slots=[(sl, dev)])
            # 4 tasks: 2 targeting k2 (2nd knob!) and 2 targeting k1 (1st knob!), testing both up & down!
            tasks = []
            for ti in range(4):
                pick_second = (ti % 2 == 0)  # 50% 2nd knob, 50% 1st knob!
                want_up = (ti < 2)
                tgt_ax = ax2 if pick_second else ax1
                tgt_k = k2 if pick_second else k1
                keep_k = k1 if pick_second else k2
                is_neg = neg2 if pick_second else neg1
                q = rng.choice(ax_map[tgt_ax]["up_q"] if want_up else ax_map[tgt_ax]["dn_q"])
                iv1 = round(mn + rng.uniform(0.35, 0.65) * (mx - mn), 3)
                iv2 = round(mn + rng.uniform(0.35, 0.65) * (mx - mn), 3)
                u_msg = f"当前 LV2 音色链：\n```dsl\n{dev}({k1}={_fmt_num(iv1)}, {k2}={_fmt_num(iv2)})\n```\n\n修改需求：{q}"
                move_up = (not want_up) if is_neg else want_up
                tasks.append({
                    "u_msg": u_msg, "dev": dev, "k_tgt": tgt_k, "k_keep": keep_k,
                    "iv": iv2 if pick_second else iv1, "v_keep": iv1 if pick_second else iv2,
                    "mn": mn, "mx": mx, "move_up": move_up, "is_neg": is_neg,
                })
            return sys_p, tasks

        # Compact 8-device catalog with balanced 1st/2nd knob positions + 65% ↓反
        blocks, dev_slots, specs = [], [], []
        order = list(range(len(_CFR_AXIS_SPECS)))
        rng.shuffle(order)
        for idx, oi in enumerate(order):
            spec = _CFR_AXIS_SPECS[oi]
            ax, sl = spec["axis"], spec["slot"]
            mn, mx = rng.choice(spec["ranges"])
            def_v = round(mn + 0.5 * (mx - mn), 3)
            dev = _sample_train_alias(rng, used)
            kpool = list(rng.choice(ha._TRAIN_KNOB_POOLS))
            rng.shuffle(kpool)
            k1, k2 = kpool[0], kpool[1]
            # Pick a REAL musical distractor axis too!
            dis_spec = rng.choice([s for s in _CFR_AXIS_SPECS if s["axis"] != ax])
            dis_ax = dis_spec["axis"]
            is_neg = (idx % 3 != 0)
            pol = "↓反" if is_neg else "↑"
            rng_s = f"{_fmt_num(mn)}..{_fmt_num(mx)}"
            parts = [f"{k1}={_fmt_num(def_v)}[{rng_s}]{ax}{pol}", f"{k2}=0.5[0..1]{dis_ax}↑"]
            # Put target knob in 2nd position 60% of the time!
            if rng.random() < 0.60:
                parts.reverse()
            blocks.append(f"## {sl}\n[{dev}|M] 实测可控\n  " + "; ".join(parts))
            dev_slots.append((sl, dev))
            specs.append((spec, dev, k1, k2, mn, mx, is_neg))

        sys_p = _format_cfr_sys_prompt("\n".join(blocks), use_v13_style=(rng.random() < 0.5), dev_slots=dev_slots)
        tasks = []
        for spec, dev, k1, k2, mn, mx, is_neg in specs[:4]:
            want_up = (rng.random() < 0.55)
            q = rng.choice(spec["up_q"] if want_up else spec["dn_q"])
            iv = round(mn + rng.uniform(0.35, 0.65) * (mx - mn), 3)
            v2 = round(rng.uniform(0.3, 0.7), 2)
            # Also randomize DSL knob listing order!
            dsl_args = f"{k2}={_fmt_num(v2)}, {k1}={_fmt_num(iv)}" if rng.random() < 0.5 else f"{k1}={_fmt_num(iv)}, {k2}={_fmt_num(v2)}"
            u_msg = f"当前 LV2 音色链：\n```dsl\n{dev}({dsl_args})\n```\n\n修改需求：{q}"
            move_up = (not want_up) if is_neg else want_up
            tasks.append({
                "u_msg": u_msg, "dev": dev, "k_tgt": k1, "k_keep": k2,
                "iv": iv, "v_keep": v2, "mn": mn, "mx": mx, "move_up": move_up, "is_neg": is_neg,
            })
        return sys_p, tasks

    # Full-121 anonymous catalog with 4 flipped/verified target devices
    mode = "anon_full" if rng.random() < 0.6 else "anon_dev"
    base_sys, _ = cat.sample_shuffled_catalog(rng, mode=mode, namespace="train", max_k=8)
    ax_map = {s["axis"]: s for s in _CFR_AXIS_SPECS}
    knob_line_re = re.compile(r"^\[([^\]|]+)\|(?:M|S)\][^\n]*\n  ([^\n]+)$", re.M)
    tok_re = re.compile(r"([A-Za-z0-9_.\-]+)=([\-0-9.]+)\[([\-0-9.]+)\.\.([\-0-9.]+)\]([^\s;!(]+?)(↑|↓反)")
    cands = []
    for m in knob_line_re.finditer(base_sys):
        dev = m.group(1).strip()
        all_k = list(tok_re.finditer(m.group(2)))
        rng.shuffle(all_k)
        for km in all_k:
            ksym, dv_s, mn_s, mx_s, ax, pol = km.groups()
            if ax not in ax_map:
                continue
            try:
                mn, mx = float(mn_s), float(mx_s)
            except Exception:
                continue
            if mx - mn < 0.2:
                continue
            sib = next(((sk.group(1), sk.group(2)) for sk in all_k if sk.group(1) != ksym), None)
            cands.append((dev, ksym, km.group(0), mn, mx, ax, pol, sib))
            break
    rng.shuffle(cands)
    picked = cands[:4]
    sys_p = base_sys
    tasks = []
    for idx, (dev, ksym, orig_tok, mn, mx, ax, orig_pol, sib) in enumerate(picked):
        is_neg = (idx % 3 != 0)
        new_tok = (orig_tok[:-1] + "↓反" if orig_pol == "↑" else orig_tok) if is_neg else (orig_tok[:-2] + "↑" if orig_pol == "↓反" else orig_tok)
        sys_p = sys_p.replace(orig_tok, new_tok, 1)
        want_up = (rng.random() < 0.55)
        q = rng.choice(ax_map[ax]["up_q"] if want_up else ax_map[ax]["dn_q"])
        iv = round(mn + rng.uniform(0.35, 0.65) * (mx - mn), 3)
        if sib:
            u_msg = f"当前 LV2 音色链：\n```dsl\n{dev}({ksym}={_fmt_num(iv)}, {sib[0]}={sib[1]})\n```\n\n修改需求：{q}"
            k_keep, v_keep = sib[0], float(sib[1])
        else:
            u_msg = f"当前 LV2 音色链：\n```dsl\n{dev}({ksym}={_fmt_num(iv)})\n```\n\n修改需求：{q}"
            k_keep, v_keep = None, None
        move_up = (not want_up) if is_neg else want_up
        tasks.append({
            "u_msg": u_msg, "dev": dev, "k_tgt": ksym, "k_keep": k_keep,
            "iv": iv, "v_keep": v_keep, "mn": mn, "mx": mx, "move_up": move_up, "is_neg": is_neg,
        })
    return sys_p, tasks


def _score_cfr_rollout(text: str, task: Dict[str, Any]) -> float:
    if _detect_think_loop(text):
        return -1.8
    b, _ = sp_dsl.extract_board_from_text(text, allow_json_fallback=False)
    if not b or not b.get("blocks") or len(b["blocks"]) != 1:
        return -1.6
    blk = b["blocks"][0]
    if str(blk.get("plugin", "")).strip() != task["dev"]:
        return -1.5
    ps = blk.get("params") or {}
    kt = task["k_tgt"]
    if kt not in ps:
        return -1.2
    try:
        nv = float(ps[kt])
    except Exception:
        return -1.2
    span = max(task["mx"] - task["mn"], 1e-3)
    delta = nv - task["iv"]
    min_step = 0.04 * span
    in_bounds = (task["mn"] - 1e-3 <= nv <= task["mx"] + 1e-3)
    dir_ok = (delta >= min_step) if task["move_up"] else (delta <= -min_step)
    dir_wrong = (delta <= -min_step) if task["move_up"] else (delta >= min_step)

    # Check untouched sibling knob & no fabricated extra knobs
    allowed_keys = {kt} | ({task["k_keep"]} if task["k_keep"] else set())
    extra_keys = set(ps.keys()) - allowed_keys
    keep_ok = True
    if task["k_keep"] and task["k_keep"] in ps:
        try:
            keep_ok = abs(float(ps[task["k_keep"]]) - float(task["v_keep"])) <= 1e-2
        except Exception:
            keep_ok = False

    if dir_wrong:
        return -1.5
    if not dir_ok:
        # Extra penalty if model accidentally moved the WRONG sibling knob (`k_keep`)!
        return -1.4 if not keep_ok else -0.8
    r = 1.3
    if not in_bounds:
        r -= 0.5
    if not keep_ok:
        r -= 0.9
    if extra_keys:
        r -= 0.5
    # Small CoT groundedness bonus if polarity reasoning appears in <think>
    cot = text.split("```")[0]
    if task["is_neg"] and any(w in cot for w in ("↓反", "反向", "极性", "调小" if not task["move_up"] else "调大")):
        r += 0.2
    elif (not task["is_neg"]) and any(w in cot for w in ("↑", "正向", "极性")):
        r += 0.1
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-steps", type=int, default=80)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--ppo-mb-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.0e-6)
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=20261225)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cat = DenseCatalogV13(CARD_DIR)
    slot_map = {p["name"]: p["slot"] for p in cat.profiles}
    canon_sys = cat.canonical_system_prompt(max_k=8)

    tok = AutoTokenizer.from_pretrained(args.init_model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)

    st_src = OOD_ST_PATH if OOD_ST_PATH.exists() else FALLBACK_ST_PATH
    st_pool = [json.loads(ln) for ln in st_src.open(encoding="utf-8") if ln.strip()]
    st_nonbrand = [r for r in st_pool if not prompt_mentions_real_brand(r.get("prompt", ""))]
    rng.shuffle(st_pool)
    rng.shuffle(st_nonbrand)
    print(f"[V14 P2-A GRPO] $0 Online Hammer + Polarity + Procedural-MT | steps={args.max_steps} | nonbrand_ST={len(st_nonbrand)}", flush=True)

    policy_base = AutoModelForCausalLM.from_pretrained(args.init_model, dtype=torch.bfloat16, trust_remote_code=True).to(device)
    policy_base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    policy_wrap = SharedPrefixQwen3ForCausalLM(policy_base)
    ref_state_cpu = {k: v.detach().cpu().clone() for k, v in policy_base.state_dict().items()}

    opt = torch.optim.AdamW(policy_base.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    lv2_pool = ProcessPoolExecutor(max_workers=8, initializer=_init_worker)
    log_rows: List[Dict[str, Any]] = []
    st_ptr = nb_ptr = 0

    # High-signal schedule (10-step cycle: 6 Hammer [60%], 2 Counterfactual [20%], 2 Canonical [20%])
    cycle = [
        "hdev", "hfull", "cfr_c", "hdev", "canon",
        "hfull", "hdev", "cfr_121", "hfull", "canon",
    ]

    try:
        for step in range(1, args.max_steps + 1):
            t_step = time.time()
            regime = cycle[(step - 1) % len(cycle)]

            policy_base.gradient_checkpointing_disable()
            policy_base.eval()
            policy_base.config.use_cache = True

            samples: List[Dict[str, Any]] = []
            step_metrics: Dict[str, Any] = {"step": step, "regime": regime}

            if regime in ("cfr_c", "cfr_121"):
                step_sys, cfr_tasks = _build_online_cfr_step(rng, cat, full121=(regime == "cfr_121"))
                step_prefix_txt = render_qwen3_system_prefix(tok, step_sys)
                step_prefix_ids = torch.tensor([tok(step_prefix_txt, add_special_tokens=False)["input_ids"]], dtype=torch.long, device=device)

                sp_gen = StaticPrefixGenerator(policy_base, tok, step_sys, offload_base_cache=(regime == "cfr_121"))
                all_r = []
                n_pos_ok = n_tot = 0
                for ct in cfr_tasks:
                    msgs = [{"role": "user", "content": ct["u_msg"]}]
                    p_suf = sp_gen._suffix_ids(msgs)[0].tolist()
                    texts, _, resp_lists = sp_gen.generate_group_sampled(
                        msgs, num_samples=args.group_size, max_new_tokens=360, temperature=0.75, top_p=0.92
                    )
                    rews = [_score_cfr_rollout(tx, ct) for tx in texts]
                    all_r.extend(rews)
                    n_pos_ok += sum(1 for r in rews if r > 0.5)
                    n_tot += len(rews)
                    mu, sd = float(np.mean(rews)), float(np.std(rews))
                    for i in range(args.group_size):
                        adv = max(-2.5, min(2.5, (rews[i] - mu) / (sd + 0.20)))
                        if abs(adv) > 1e-3 and resp_lists[i]:
                            s_ids, s_lbl = _pack_rl_sample(p_suf, resp_lists[i])
                            samples.append({"suf_ids": s_ids, "suf_lbl": s_lbl, "adv": float(adv)})
                del sp_gen
                torch.cuda.empty_cache()
                step_metrics["cfr_r"] = round(float(np.mean(all_r)), 3)
                step_metrics["cfr_acc"] = f"{n_pos_ok}/{n_tot}"

            else:
                if regime == "canon":
                    step_sys, hmap, hmap_dict = canon_sys, None, None
                    st_batch = [st_pool[(st_ptr + i) % len(st_pool)] for i in range(2)]
                    st_ptr += 2
                else:
                    hmode = "anon_dev" if regime == "hdev" else "anon_full"
                    hrng = random.Random(args.seed + step * 17)
                    # 50% standard disjoint train prefixes + 50% freshly invented 2-syllable train-initial words
                    # (strictly starting with disjoint {B,F,G,I,J,K,L,Q,U,W,Y} -> ZERO test overlap, impossible to memorize!)
                    if step % 4 in (1, 3):
                        tr_init = ("B", "F", "G", "I", "J", "K", "L", "Q", "U", "W", "Y")
                        syls = ("al", "an", "ar", "ek", "el", "en", "in", "ir", "ok", "ol", "on", "or", "ul", "un", "ur", "ax", "ix", "ox")
                        sufs = ("01", "02", "03", "04", "07", "09", "A1", "B2", "K3", "M4", "P5", "V6", "X7", "Lab", "Box", "Pre", "Sim")
                        used_a = set()
                        dmap = {}
                        kmaps = {}
                        for nm in sorted(cat.canonical_names):
                            for _ in range(64):
                                w = hrng.choice(tr_init) + hrng.choice(syls) + hrng.choice(("a", "e", "i", "o", "u", "")) + "_" + hrng.choice(sufs)
                                if w not in used_a:
                                    used_a.add(w)
                                    dmap[nm] = w
                                    break
                            if hmode == "anon_full" and nm in cat.by_name:
                                kp = list(hrng.choice(ha._TRAIN_KNOB_POOLS))
                                hrng.shuffle(kp)
                                kmaps[nm] = {k["symbol"]: (kp[i] if i < len(kp) else f"k_{i+1}") for i, k in enumerate(cat.by_name[nm].get("knobs", []))}
                        hmap = HammerAliasMap(dmap, kmaps, mode=hmode)
                        sl_o = list(cat.by_slot.keys())
                        hrng.shuffle(sl_o)
                        obs = {}
                        for sl in sl_o:
                            nms = list(cat.by_slot[sl])
                            hrng.shuffle(nms)
                            obs[sl] = nms
                        step_sys = cat.build_system_prompt(slot_order=sl_o, card_orders_by_slot=obs, include_l0=False, max_k=8, hmap=hmap)
                    else:
                        step_sys, hmap = cat.sample_shuffled_catalog(hrng, mode=hmode, namespace="train", max_k=8)
                    hmap_dict = {"mode": hmode, "alias_to_dev": hmap.alias_to_dev, "alias_to_knob": hmap.alias_to_knob}
                    st_batch = [st_nonbrand[(nb_ptr + i) % len(st_nonbrand)] for i in range(2)]
                    nb_ptr += 2

                step_prefix_txt = render_qwen3_system_prefix(tok, step_sys)
                step_prefix_ids = torch.tensor([tok(step_prefix_txt, add_special_tokens=False)["input_ids"]], dtype=torch.long, device=device)
                sp_gen = StaticPrefixGenerator(policy_base, tok, step_sys, offload_base_cache=True)

                mt_batch = [sample_ood_compound_edit_task(cat.by_name, cat.by_slot, rng) for _ in range(2)]
                st_groups, mt_groups = [], []
                for r in st_batch:
                    msgs = [{"role": "user", "content": r["prompt"]}]
                    p_suf = sp_gen._suffix_ids(msgs)[0].tolist()
                    texts, _, resp_lists = sp_gen.generate_group_sampled(
                        msgs, num_samples=args.group_size, max_new_tokens=640, temperature=0.92, top_p=0.95
                    )
                    st_groups.append({"row": r, "suf_prompt_ids": p_suf, "texts": texts, "resp_ids": resp_lists})
                for r in mt_batch:
                    prev_dsl = sp_dsl.board_json_to_sp_dsl(r["prev_board"])
                    if hmap is not None:
                        prev_dsl = hmap.alias_dsl_text(prev_dsl)
                    u_msg = f"当前 LV2 音色链：\n```dsl\n{prev_dsl}\n```\n\n修改需求：{r['followup'].strip()}"
                    msgs = [{"role": "user", "content": u_msg}]
                    p_suf = sp_gen._suffix_ids(msgs)[0].tolist()
                    texts, _, resp_lists = sp_gen.generate_group_sampled(
                        msgs, num_samples=args.group_size, max_new_tokens=560, temperature=0.75, top_p=0.92
                    )
                    mt_groups.append({"row": r, "suf_prompt_ids": p_suf, "texts": texts, "resp_ids": resp_lists})
                del sp_gen
                torch.cuda.empty_cache()

                lv2_tasks = []
                for g in st_groups:
                    r = g["row"]
                    dk = r.get("di_key") if r.get("di_key") in DI_SPEC else pick_di_key(r)
                    inst = r.get("instrument", "guitar")
                    extra = {
                        "mode": "st", "slot_map": slot_map,
                        "forbid_slots": r.get("forbid_slots") or [],
                        "req_slots": r.get("req_slots") or [],
                        "space_id": r.get("space_id") or "",
                    }
                    for tx in g["texts"]:
                        lv2_tasks.append((tx, dk, inst, extra, hmap_dict))
                for g in mt_groups:
                    r = g["row"]
                    inst = r["instrument"]
                    dk = "fbass" if inst == "bass" else "rock"
                    extra = {"mode": "ood_mt", "slot_map": slot_map, "prev_board": r["prev_board"], "intents": r["intents"]}
                    for tx in g["texts"]:
                        lv2_tasks.append((tx, dk, inst, extra, hmap_dict))

                lv2_pool, lv2_outs = _safe_eval_batch(lv2_pool, lv2_tasks, max_workers=8)
                st_lv2 = [lv2_outs[i * args.group_size : (i + 1) * args.group_size] for i in range(len(st_groups))]
                off = len(st_groups) * args.group_size
                mt_lv2 = [lv2_outs[off + i * args.group_size : off + (i + 1) * args.group_size] for i in range(len(mt_groups))]

                all_st_r, all_mt_r = [], []
                for g, los in zip(st_groups, st_lv2):
                    r_prompt = str(g["row"].get("prompt") or "")
                    is_clean_or_bass = (g["row"].get("instrument") == "bass") or any(
                        w in r_prompt for w in ("清音", "干净", "爵士", "洁净", "clean", "jazz", "funk", "放克")
                    )
                    rews = []
                    for lo in los:
                        if lo.get("think_loop"):
                            rews.append(-2.2)
                            continue
                        if not lo["ok"]:
                            if not lo.get("alias_ok"):
                                # Smooth alias-fraction reward shaping: 0/3 -> -2.0, 2/3 -> -1.0, plus dup penalty!
                                af = float(lo.get("alias_frac", 0.0))
                                r_fail = -2.0 + 1.4 * af - (0.5 if lo.get("dup_block") else 0.0)
                                rews.append(r_fail)
                            else:
                                rews.append(-1.2)
                            continue
                        r_val = 1.4
                        if lo["bad_param"]: r_val -= 1.0
                        if lo["dead_fx"]: r_val -= 0.7
                        if lo.get("dup_block"): r_val -= 0.9
                        if lo["multi_amp"]: r_val -= 0.8
                        if lo["g_bass_amp"]: r_val -= 0.9
                        if not lo["has_amp"]: r_val -= 0.35
                        if not lo["has_cab"]: r_val -= 0.25
                        if lo.get("neg_viol"): r_val -= 0.85
                        if lo.get("req_miss", 0) > 0: r_val -= 0.45 * min(2, int(lo["req_miss"]))
                        # Measured-LV2 acoustic rule from DenseCatalogV13: avoid gritty cab (GxUltraCab) on clean/jazz/bass
                        if is_clean_or_bass and "GxUltraCab" in (lo.get("plugins") or []):
                            r_val -= 0.45
                        rews.append(r_val)
                    all_st_r.extend(rews)
                    mu, sd = float(np.mean(rews)), float(np.std(rews))
                    for i in range(args.group_size):
                        adv = max(-2.5, min(2.5, (rews[i] - mu) / (sd + 0.25)))
                        if abs(adv) > 1e-3 and g["resp_ids"][i]:
                            s_ids, s_lbl = _pack_rl_sample(g["suf_prompt_ids"], g["resp_ids"][i])
                            samples.append({"suf_ids": s_ids, "suf_lbl": s_lbl, "adv": float(adv)})

                for g, los in zip(mt_groups, mt_lv2):
                    rews = []
                    for lo in los:
                        if lo.get("think_loop"):
                            rews.append(-2.2)
                            continue
                        if not lo["ok"] or "ood_mt_eval" not in lo:
                            rews.append(-2.0 if not lo.get("alias_ok") else -1.5)
                            continue
                        me = lo["ood_mt_eval"]
                        pen = (1.0 if lo["bad_param"] else 0.0) + (0.7 if lo["dead_fx"] else 0.0) + (0.8 if lo.get("dup_block") else 0.0)
                        rews.append(me["reward"] - pen)
                    all_mt_r.extend(rews)
                    mu, sd = float(np.mean(rews)), float(np.std(rews))
                    for i in range(args.group_size):
                        adv = max(-2.5, min(2.5, (rews[i] - mu) / (sd + 0.25)))
                        if abs(adv) > 1e-3 and g["resp_ids"][i]:
                            s_ids, s_lbl = _pack_rl_sample(g["suf_prompt_ids"], g["resp_ids"][i])
                            samples.append({"suf_ids": s_ids, "suf_lbl": s_lbl, "adv": float(adv)})

                step_metrics["st_r"] = round(float(np.mean(all_st_r)), 3)
                step_metrics["mt_r"] = round(float(np.mean(all_mt_r)), 3)
                step_metrics["st_ok"] = f"{sum(1 for g in st_lv2 for x in g if x['ok'] and not x['bad_param'])}/{len(st_groups)*args.group_size}"
                step_metrics["mt_ok"] = f"{sum(1 for g in mt_lv2 for x in g if x['ok'] and not x['bad_param'])}/{len(mt_groups)*args.group_size}"

            if not samples:
                print(f"  [Step {step:3d} {regime:7s}] Zero-variance group, skip. {step_metrics}", flush=True)
                continue

            # Compute old_lp & ref_lp with CPU weight swap (0 extra GPU VRAM!)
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

            step_metrics["loss"] = round(tot_loss, 4)
            step_metrics["kl"] = round(tot_kl, 4)
            step_metrics["step_s"] = round(time.time() - t_step, 1)
            log_rows.append(step_metrics)
            print(f"  [GRPO {step:3d}/{args.max_steps} {regime:7s}] {step_metrics}", flush=True)
            if step % 20 == 0:
                ck = out_dir / f"checkpoint-step{step}"
                policy_base.save_pretrained(str(ck))
                tok.save_pretrained(str(ck))
    finally:
        lv2_pool.shutdown(wait=False)

    policy_base.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    (out_dir / "v14_p2a_grpo_log.json").write_text(json.dumps(log_rows, indent=2), encoding="utf-8")
    print(f"[V14 P2-A GRPO DONE] Saved to {out_dir} in {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
