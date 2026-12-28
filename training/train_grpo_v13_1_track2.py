#!/usr/bin/env python3
"""V13.1 P1-B Track 2 ($0): Native 2-3 Turn Overshoot Pull-Back + Manual-Edit-Preservation + Subtle-Add/Compound GRPO.

Directly targets the exact 3 multi-turn gaps measured on V13 OOD-GRPO while anchoring V13's blind-ear ST gains (KL beta=0.045):
  1. **Track 2A (40%) — 2-3 Turn Overshoot Pull-Back RL**:
     Procedurally synthesizes an overshoot Turn 1 (`B_0 -> B_over` pushed too far along bright/low/drive/tail/comp)
     and asks Turn 2/3 to pull back halfway ("调过头了，往回收回来一半，别动其他单块").
     Verifies real LV2 physics lands strictly inside the bracket `(m(B_0), m(B_over))` + 100% untouched preservation!
  2. **Track 2B (45%) — Deep Turn-2/3 Native-History Compound + Subtle-Add + Manual-Edit-Preservation**:
     Builds realistic 2-3 turn native chat histories, mutates `last_asst` to simulate user manual knob tweaks/add/remove
     (including edits contradicting Turn 1), and issues qualified atomic adds ("加一点点/极克制的房间混响"),
     2-way compound edits ("去掉混响同时低频收紧"), or directional tweaks.
     Enforces 100% retention of user's manual knobs + exact LV2 physical delta + CsChorus1 dead-mod hygiene!
  3. **Track 2C (15%) — V13 Single-Turn Hygiene & Negative/Required Constraint Anchor ($0)**:
     Samples unseen OOD ST queries to keep V13's ST hygiene (0% bad_param, 0% CsChorus1 dead_fx, 0 multi_amp, 0 g_bass)
     and blind-ear policy distribution locked via tight reference KL (`beta=0.045`).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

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
from build_v8_multiturn_sft import check_cot_faithfulness, detect_dead_dry_blocks  # type: ignore
from dense_catalog_v12 import render_qwen3_system_prefix  # type: ignore
from dense_catalog_v13 import DenseCatalogV13  # type: ignore
from ood_procedural_mt import (  # type: ignore
    CHORUS_SET,
    COMP_SET,
    _sample_active_params,
    sample_ood_starting_board,
    score_ood_compound_edit,
)
from shared_prefix_qwen3 import SharedPrefixQwen3ForCausalLM, StaticPrefixGenerator  # type: ignore
from synth_v13_acoustic_tournament import DI_DIR, DI_SPEC, SLOT_SUB_POOLS, pick_di_key  # type: ignore
from train_grpo_v8_multiturn import _detect_think_loop  # type: ignore
from train_sft_v12_full121 import _collate_suffixes  # type: ignore

CARD_DIR = ROOT / "card_pipeline/out/cards_v25"
OOD_ST_PATH = ROOT / "dataset/v13_ood_rl/ood_st_queries_3500.jsonl"
BASS_ONLY_AMPS = {"GxSVT", "GxVBassPreAmp", "GxCabBass15", "GxAlembic"}

_W_HOST = None
_W_DIS = None


def _fenced(board_or_dsl: Any) -> str:
    s = board_or_dsl if isinstance(board_or_dsl, str) else sp_dsl.board_json_to_sp_dsl(board_or_dsl, omit_defaults=True)
    return f"```dsl\n{s.strip()}\n```"


def _init_worker():
    global _W_HOST, _W_DIS
    _W_HOST = eng.LV2LinuxEngine(force_rebuild=False)
    _W_DIS = {}
    for k, (fn, max_sec, target_rms) in DI_SPEC.items():
        y_lr, sr, act_sec = eng.load_di_wav(str(DI_DIR / fn), max_sec=max_sec, tail_sec=1.5)
        y_cal = calib.calibrate_di_active_rms(y_lr, sr=sr, act_sec=act_sec, target_act_rms_db=target_rms)
        _W_DIS[k] = (y_cal, sr, act_sec)


def _find_knob_by_axis(profile: Dict[str, Any], axis: str) -> Optional[Dict[str, Any]]:
    """Find a continuous audible knob on `profile` that strongly controls `axis`."""
    knobs = profile.get("knobs") or []
    pats = {
        "bright": ("ctreble", "treble", "tone", "bright", "top", "presense", "presence", "high"),
        "low": ("cbass", "bass", "low"),
        "drive": ("drive", "gain", "saturate", "pregain", "dist", "sustain", "volume"),
        "tail": ("late_level", "early_level", "mix", "blend", "dry_wet", "decay", "tail"),
        "comp": ("threshold", "thr", "ratio", "rat"),
    }.get(axis, ())
    for pat in pats:
        for k in knobs:
            if k.get("type") == "toggle" or not k.get("audible"):
                continue
            if pat == k["symbol"].lower() or pat in k["symbol"].lower():
                return k
    return None


def sample_overshoot_pullback_task(
    by_name: Dict[str, Dict[str, Any]],
    by_slot: Dict[str, List[str]],
    rng: random.Random,
) -> Dict[str, Any]:
    """Track 2A: Synthesize a realistic 2-3 turn native chat history where Turn 1 OVERSHOT an axis,
    and Turn 2/3 asks to pull back halfway without touching other blocks!"""
    b0, inst = sample_ood_starting_board(by_name, by_slot, rng)
    # Choose an axis supported by b0
    axis_opts = []
    for bi, blk in enumerate(b0["blocks"]):
        prof = by_name.get(blk["plugin"])
        if not prof:
            continue
        sl = prof["slot"]
        if sl in ("cab", "amp", "drive"):
            for ax in ("bright", "low", "drive"):
                if ax == "drive" and sl == "cab":
                    continue
                k = _find_knob_by_axis(prof, ax)
                if k is not None:
                    axis_opts.append((bi, blk["plugin"], k, ax))
        elif sl == "reverb":
            k = _find_knob_by_axis(prof, "tail")
            if k is not None:
                axis_opts.append((bi, blk["plugin"], k, "tail"))
        elif sl == "comp":
            k = _find_knob_by_axis(prof, "comp")
            if k is not None:
                axis_opts.append((bi, blk["plugin"], k, "comp"))

    if not axis_opts:
        return sample_overshoot_pullback_task(by_name, by_slot, rng)

    bi, plg, kinfo, axis = rng.choice(axis_opts)
    sym = kinfo["symbol"]
    mn, mx, df = float(kinfo["min"]), float(kinfo["max"]), float(kinfo["default"])
    span = max(1e-4, mx - mn)

    # Set clean moderate B_0 value and strongly overshot B_over value
    b_start = copy.deepcopy(b0)
    b_over = copy.deepcopy(b0)

    if axis == "comp" and sym.lower() in ("threshold", "thr"):
        # Pushing compression harder = LOWER threshold!
        push_dir = +1  # physical direction of Turn 1 (more comp = crest drops)
        v0 = round(mn + 0.65 * span, 2)
        v_over = round(mn + 0.08 * span, 2)
        t1_req = rng.choice(["压缩感再强一点，动态压紧些", "把压缩器压得更实一点"])
        t2_req = rng.choice([
            "刚才压缩调过头了，声音太扁太死，往回松回来一半，其余单块别动",
            "压缩压过头了，往回收回来一点，大概退回刚才一半的程度",
        ])
    elif axis == "bright":
        push_dir = rng.choice([+1, -1])
        if push_dir > 0:
            v0 = round(mn + 0.40 * span, 2)
            v_over = round(mn + 0.94 * span, 2)
            t1_req = rng.choice(["高频再亮一点，穿透力强些", "提亮一点高频"])
            t2_req = rng.choice([
                "高频刚才推过头了有点刺耳，往回收回来一半，其他单块保持原样",
                "太亮太尖了，把高频往回降一半，留一点亮度就行",
            ])
        else:
            v0 = round(mn + 0.62 * span, 2)
            v_over = round(mn + 0.06 * span, 2)
            t1_req = rng.choice(["高频收暗圆润一点", "把高频降一点别太刺"])
            t2_req = rng.choice([
                "刚才暗过头了声音发闷，把高频往回提回来一半，别动其他单块",
                "高频砍太多有点闷，往回拉回来一点到中间位置",
            ])
    elif axis == "low":
        push_dir = rng.choice([+1, -1])
        if push_dir > 0:
            v0 = round(mn + 0.42 * span, 2)
            v_over = round(mn + 0.95 * span, 2)
            t1_req = rng.choice(["低频再厚重饱满一点", "把低频推厚一点"])
            t2_req = rng.choice([
                "低频推过头了有点轰头浑浊，往回削回来一半，别动其他单块",
                "刚才低频加太多糊了，往回收回来一半",
            ])
        else:
            v0 = round(mn + 0.60 * span, 2)
            v_over = round(mn + 0.05 * span, 2)
            t1_req = rng.choice(["低频收紧削低一些", "削掉一点低频"])
            t2_req = rng.choice([
                "低频削过头了声音太薄，往回补回来一半，其余单块保持原样",
                "刚才低频收太狠有点发瘦，往回拉回一半厚度",
            ])
    elif axis == "drive":
        push_dir = +1
        v0 = round(mn + 0.25 * span, 2)
        v_over = round(mn + 0.95 * span, 2)
        t1_req = rng.choice(["失真度再加狠一点，多点饱和颗粒", "增益推高一点更有咬劲"])
        t2_req = rng.choice([
            "刚才失真推过头太糊太吵了，增益往回收回来一半，其余单块别动",
            "过载推太猛了，往回降回来一半，保留适度颗粒感就行",
        ])
    else:  # tail (reverb)
        push_dir = +1
        v0 = round(mn + 0.16 * span, 2)
        v_over = round(mn + 0.85 * span, 2)
        t1_req = rng.choice(["混响再湿一点、空间感拉大些", "加一点混响尾音"])
        t2_req = rng.choice([
            "混响刚才拉过头了声音发虚发远，往回收干一半，其余单块保持不变",
            "混响太湿盖住干琴了，往回撤回一半保留克制空间感",
        ])

    b_start["blocks"][bi].setdefault("params", {})[sym] = v0
    b_over["blocks"][bi].setdefault("params", {})[sym] = v_over

    inst_zh = "电贝斯" if inst == "bass" else "电吉他"
    t0_prompt = rng.choice([
        f"做一个自然均衡的{inst_zh}音色",
        f"帮我搭一条实用的{inst_zh}棚录效果器链",
        f"来个动态清晰的{inst_zh}音色",
    ])
    msgs = [
        {"role": "user", "content": t0_prompt},
        {"role": "assistant", "content": _fenced(b_start)},
        {"role": "user", "content": t1_req},
        {"role": "assistant", "content": _fenced(b_over)},
        {"role": "user", "content": t2_req},
    ]
    return {
        "kind": "overshoot",
        "instrument": inst,
        "di_key": "fbass" if inst == "bass" else rng.choice(["rock", "funk", "jazz", "chug"]),
        "msgs": msgs,
        "b_start": b_start,
        "b_over": b_over,
        "target_plugin": plg,
        "target_sym": sym,
        "v0": v0,
        "v_over": v_over,
        "axis": axis,
        "push_dir": push_dir,  # Turn 2 wants opposite of push_dir, landing between b_start and b_over!
    }


def sample_native_mt_manual_task(
    by_name: Dict[str, Dict[str, Any]],
    by_slot: Dict[str, List[str]],
    rng: random.Random,
) -> Dict[str, Any]:
    """Track 2B: Native 2-3 turn chat history with mid-conversation manual user knob edits / contradictions
    + subtle/qualified adds ("加一点点房间混响") + 2-way compound edits!"""
    b1, inst = sample_ood_starting_board(by_name, by_slot, rng)
    # Build Turn 1 -> optional Turn 2 -> manual user edit into `b_live`
    b_live = copy.deepcopy(b1)
    manual_locks: List[Tuple[str, str, float]] = []
    stale_vals: List[Tuple[str, str, float]] = []

    # Pick 1-2 blocks in b_live to simulate user manually dragging knobs
    cand_bi = list(range(len(b_live["blocks"])))
    rng.shuffle(cand_bi)
    for bi in cand_bi[:2]:
        blk = b_live["blocks"][bi]
        prof = by_name.get(blk["plugin"])
        if not prof:
            continue
        aud_k = [k for k in (prof.get("knobs") or []) if k.get("audible") and k.get("type") != "toggle" and not k.get("only_level")]
        if not aud_k:
            continue
        k = rng.choice(aud_k)
        sym = k["symbol"]
        mn, mx = float(k["min"]), float(k["max"])
        old_v = float((blk.get("params") or {}).get(sym, k["default"]))
        new_v = round(mn + rng.uniform(0.18, 0.85) * (mx - mn), 2)
        if abs(new_v - old_v) > 0.08 * max(1e-4, mx - mn):
            blk.setdefault("params", {})[sym] = new_v
            manual_locks.append((blk["plugin"], sym, new_v))
            stale_vals.append((blk["plugin"], sym, old_v))

    # Build Turn 1 prompt (35% chance to deliberately CONTRADICT b_live, e.g. "不要混响" when b_live has reverb!)
    inst_zh = "电贝斯" if inst == "bass" else "电吉他"
    plgs_live = [b["plugin"] for b in b_live["blocks"]]
    slots_live = {by_name[p]["slot"] for p in plgs_live if p in by_name}
    if rng.random() < 0.35 and "reverb" in slots_live:
        t0_prompt = f"做一个干爽贴脸的{inst_zh}音色，不要混响"
    elif rng.random() < 0.35:
        t0_prompt = f"做一个非常干净清澈的{inst_zh}清音，别太失真"
    else:
        t0_prompt = f"帮我搭一个好听的{inst_zh}音色"

    # Build Turn 2/3 intent(s) — specifically up-weighting subtle adds & 2-way compound edits!
    has_reverb = "reverb" in slots_live
    has_delay = "delay" in slots_live
    has_comp = any(p in COMP_SET for p in plgs_live)
    has_chorus = any(p in CHORUS_SET for p in plgs_live)

    cand_intents: List[Dict[str, Any]] = []
    if not has_reverb:
        # Specifically target the C6/E4/F2 failure mode ("加一点点/极克制的房间混响")!
        cand_intents.append({
            "kind": "add_slot", "slot": "reverb",
            "phrases": [
                "末尾加一点点房间混响",
                "后面加个极克制的短房间混响，别动箱头和前级",
                "末尾补一点点自然的板式混响增加空间感",
            ],
        })
        cand_intents.append({
            "kind": "add_slot", "slot": "reverb",
            "phrases": ["加一点点克制的房间混响，其余单块保持原样"],
        })
    else:
        cand_intents.append({
            "kind": "remove_slot", "slot": "reverb",
            "phrases": ["把混响彻底去掉，干爽贴脸", "不要混响了，删掉混响块"],
        })
    if not has_comp:
        cand_intents.append({
            "kind": "add_plugins", "plugins": list(COMP_SET), "check_comp_active": True,
            "phrases": ["最前面加个压缩器稳住拨弦动态", "链首加一个压缩单块"],
        })
    if not has_chorus and inst == "guitar":
        cand_intents.append({
            "kind": "add_plugins", "plugins": list(CHORUS_SET),
            "phrases": ["后面加个轻微的立体声合唱块", "加个合唱效果器让音色开阔些"],
        })
    if has_chorus:
        cand_intents.append({
            "kind": "remove_plugins", "plugins": list(CHORUS_SET),
            "phrases": ["把合唱单块去掉", "不要合唱了"],
        })
    if has_delay:
        cand_intents.append({
            "kind": "remove_slot", "slot": "delay",
            "phrases": ["把延迟单块去掉", "删掉延迟"],
        })

    # Always include directional physical tweaks (including "稍微再暗圆润一点" curing F4!)
    cand_intents.extend([
        {"kind": "phys", "axis": "bright", "dir": +1, "phrases": ["高频再亮一些，穿透力更强", "把高频提亮一点"]},
        {"kind": "phys", "axis": "bright", "dir": -1, "phrases": ["高频稍微再暗圆润一点", "收掉一点高频毛刺，温暖些"]},
        {"kind": "phys", "axis": "low", "dir": -1, "phrases": ["低频收紧削低一些", "低频再紧实利落点"]},
        {"kind": "phys", "axis": "low", "dir": +1, "phrases": ["低频再厚实饱满一点", "补一点低频厚度"]},
        {"kind": "phys", "axis": "drive", "dir": +1, "phrases": ["失真度再狠一点，多点过载颗粒"]},
        {"kind": "phys", "axis": "drive", "dir": -1, "phrases": ["增益稍微拉低一点更干净"]},
    ])
    if has_reverb:
        cand_intents.append({"kind": "phys", "axis": "tail", "dir": +1, "phrases": ["混响再湿一点、尾音拉长些"]})
        cand_intents.append({"kind": "phys", "axis": "tail", "dir": -1, "phrases": ["混响收干一点、尾音短一些"]})

    # Choose 1 (50%) or 2 non-conflicting (50%) intents
    n_int = 2 if rng.random() < 0.50 else 1
    rng.shuffle(cand_intents)
    chosen: List[Dict[str, Any]] = []
    used_k: Set[str] = set()
    for it in cand_intents:
        k = it.get("axis") or it.get("slot") or it["kind"]
        if k in used_k:
            continue
        if (k == "tail" and "reverb" in used_k) or (k == "reverb" and "tail" in used_k):
            continue
        used_k.add(k)
        chosen.append(it)
        if len(chosen) >= n_int:
            break

    text = rng.choice(chosen[0]["phrases"])
    if len(chosen) == 2:
        text = text + rng.choice(["，同时", "，另外", "，并且"]) + rng.choice(chosen[1]["phrases"])

    # Determine which slots are targeted so manual_locks only protect NON-target slots!
    target_slots: Set[str] = set()
    for it in chosen:
        if it["kind"] in ("add_slot", "remove_slot"):
            target_slots.add(it["slot"])
        elif it["kind"] in ("add_plugins", "remove_plugins"):
            for p in it["plugins"]:
                if p in by_name:
                    target_slots.add(by_name[p]["slot"])
        elif it["kind"] == "phys":
            ax = it["axis"]
            if ax in ("bright", "low"):
                target_slots.update({"amp", "cab", "eq_filter", "drive"})
            elif ax == "drive":
                target_slots.update({"amp", "drive"})
            elif ax == "tail":
                target_slots.update({"reverb", "delay"})
            elif ax == "comp":
                target_slots.add("comp")

    protected_locks = [(p, s, v) for (p, s, v) in manual_locks if by_name.get(p, {}).get("slot") not in target_slots]
    protected_stale = [(p, s, v) for (p, s, v) in stale_vals if by_name.get(p, {}).get("slot") not in target_slots]

    # Optionally build a 3-turn history (50% 2-turn, 50% 3-turn matching deep Turn 3 F1-F6!)
    if rng.random() < 0.50:
        msgs = [
            {"role": "user", "content": t0_prompt},
            {"role": "assistant", "content": _fenced(b1)},
            {"role": "user", "content": rng.choice(["声音微调一下更贴合需求", "整体动态再稳一点"])},
            {"role": "assistant", "content": _fenced(b_live)},
            {"role": "user", "content": text},
        ]
    else:
        # Silent overwrite of Turn 1 assistant (exact Studio `_build_v8_edit_messages`!)
        msgs = [
            {"role": "user", "content": t0_prompt},
            {"role": "assistant", "content": _fenced(b_live)},
            {"role": "user", "content": text},
        ]

    return {
        "kind": "native_mt_manual",
        "instrument": inst,
        "di_key": "fbass" if inst == "bass" else rng.choice(["rock", "funk", "jazz", "chug"]),
        "msgs": msgs,
        "prev_board": b_live,
        "intents": chosen,
        "protected_locks": protected_locks,
        "protected_stale": protected_stale,
    }


def _axis_scalar(m: Dict[str, Any], axis: str) -> float:
    if axis == "bright":
        return math.log(max(100.0, float(m.get("centroid_hz", 1000.0))))
    if axis == "low":
        b = m.get("bands_6") or [0.0] * 6
        return float(b[0] + b[1])
    if axis == "drive":
        return -float(m.get("crest_db", 12.0)) / 3.0
    if axis == "tail":
        return float(m.get("tail_vs_body_db", -35.0))
    if axis == "comp":
        return -float(m.get("crest_db", 12.0))
    return 0.0


def _eval_worker(task: Tuple[str, Dict[str, Any], Dict[str, str]]) -> Dict[str, Any]:
    text, spec, slot_map = task
    dk = spec["di_key"]
    y_di, sr, act_sec = _W_DIS[dk]
    raw_b, perr = sp_dsl.extract_board_from_text(text, allow_json_fallback=False)
    if not raw_b or not raw_b.get("blocks"):
        return {"ok": False, "reward": -2.0, "err": f"parse:{perr}"}

    blocks = raw_b["blocks"]
    plgs = [str(b.get("plugin", "")).strip() for b in blocks if b.get("plugin")]
    dead_fx = list(detect_dead_dry_blocks(blocks))
    think_loop = _detect_think_loop(text)

    r_blks, r_dag, valid_score, rsn = calib._resolve_board_on_host(_W_HOST, raw_b)
    if r_blks is None:
        return {"ok": False, "reward": -2.0, "err": f"resolve:{rsn}"}

    bad_param = valid_score < 0.99
    try:
        y_out = _W_HOST.run_dag(r_dag, y_di) if r_dag is not None else _W_HOST.run_serial_chain(r_blks, y_di)
        y_out = np.asarray(y_out, dtype=np.float32)
        if y_out.size == 0 or not np.all(np.isfinite(y_out)):
            return {"ok": False, "reward": -2.0, "err": "nan"}
        if float(np.sqrt(np.mean(y_out.astype(np.float64) ** 2)) + 1e-12) < 1e-6:
            return {"ok": False, "reward": -2.0, "err": "silent"}
    except Exception as e:
        return {"ok": False, "reward": -2.0, "err": f"lv2:{e}"}

    m_cur = eng.compute_guitar_psychoacoustics(y_out, sr=sr, active_sec=act_sec)
    amps = [p for p in plgs if slot_map.get(p) == "amp"]
    multi_amp = len(amps) >= 2
    g_bass = (spec["instrument"] == "guitar") and any(p in BASS_ONLY_AMPS for p in plgs)

    cot_ok = True
    try:
        faith = check_cot_faithfulness(text, blocks)
        cot_ok = bool(faith.get("faithful", True)) if isinstance(faith, dict) else bool(faith)
    except Exception:
        cot_ok = True

    hyg_pen = (
        (1.0 if bad_param else 0.0)
        + (0.9 if dead_fx else 0.0)
        + (0.8 if multi_amp else 0.0)
        + (1.0 if g_bass else 0.0)
        + (0.6 if think_loop else 0.0)
        + (0.35 if not cot_ok else 0.0)
    )

    kind = spec["kind"]
    if kind == "overshoot":
        rb0, rd0, _, _ = calib._resolve_board_on_host(_W_HOST, spec["b_start"])
        rb1, rd1, _, _ = calib._resolve_board_on_host(_W_HOST, spec["b_over"])
        if rb0 is None or rb1 is None:
            return {"ok": False, "reward": 0.0, "err": "ref_fail"}
        y0 = np.asarray(_W_HOST.run_dag(rd0, y_di) if rd0 is not None else _W_HOST.run_serial_chain(rb0, y_di), dtype=np.float32)
        y1 = np.asarray(_W_HOST.run_dag(rd1, y_di) if rd1 is not None else _W_HOST.run_serial_chain(rb1, y_di), dtype=np.float32)
        m0 = eng.compute_guitar_psychoacoustics(y0, sr=sr, active_sec=act_sec)
        m1 = eng.compute_guitar_psychoacoustics(y1, sr=sr, active_sec=act_sec)

        ax = spec["axis"]
        s0, s1, sc = _axis_scalar(m0, ax), _axis_scalar(m1, ax), _axis_scalar(m_cur, ax)
        # Check physical bracket + knob bracket!
        # Want pull-back from s1 toward s0, ideally landing near midpoint (0.2..0.85 of the way back)
        lo, hi = min(s0, s1), max(s0, s1)
        span_s = hi - lo
        phys_r = 0.0
        if span_s > 1e-4:
            # fraction pulled back from s1 toward s0: 0 = stuck at s1, 0.5 = ideal midpoint, 1.0 = back to s0, <0 = pushed even further!
            frac = (s1 - sc) / (s1 - s0)
            if 0.15 <= frac <= 0.90:
                phys_r = 1.25 - 0.8 * abs(frac - 0.5)
            elif 0.03 <= frac < 0.15 or 0.90 < frac <= 1.25:
                phys_r = 0.35
            elif frac < -0.02:
                phys_r = -1.2  # pushed EVEN FURTHER in wrong direction!
            else:
                phys_r = -0.4  # overshot back past original s0

        # Also check exact knob pull-back on target plugin & untouched preservation on all other blocks!
        t_plg, t_sym, v0, v_over = spec["target_plugin"], spec["target_sym"], spec["v0"], spec["v_over"]
        knob_r = 0.0
        cur_map = {b["plugin"]: b.get("params") or {} for b in blocks}
        prev_map = {b["plugin"]: b.get("params") or {} for b in spec["b_over"]["blocks"]}
        if t_plg in cur_map:
            got_v = None
            for kk, vv in cur_map[t_plg].items():
                if kk.lower() == t_sym.lower():
                    got_v = float(vv)
                    break
            if got_v is not None and abs(v_over - v0) > 1e-4:
                kfrac = (v_over - got_v) / (v_over - v0)
                if 0.15 <= kfrac <= 0.90:
                    knob_r = 0.75
                elif kfrac < -0.02:
                    knob_r = -0.9
                else:
                    knob_r = -0.15

        # Untouched preservation on ALL blocks except t_plg
        other_plgs = [p for p in prev_map if p != t_plg]
        unt = 1.0
        if other_plgs:
            kept = 0
            for p in other_plgs:
                if p in cur_map:
                    p0, p1 = prev_map[p], cur_map[p]
                    if set(p0.keys()) == set(p1.keys()) and all(abs(float(p0[k]) - float(p1[k])) < 1e-2 for k in p0):
                        kept += 1
            unt = kept / len(other_plgs)
        same_b = (blocks == spec["b_over"]["blocks"])
        rew = phys_r + knob_r + 0.9 * (unt - 0.5) - (1.0 if same_b else 0.0) - hyg_pen
        return {"ok": True, "reward": float(rew), "unt": unt, "phys_r": phys_r}

    elif kind == "native_mt_manual":
        prev_b = spec["prev_board"]
        rb0, rd0, _, _ = calib._resolve_board_on_host(_W_HOST, prev_b)
        if rb0 is None:
            return {"ok": False, "reward": 0.0, "err": "prev_fail"}
        y_prev = np.asarray(_W_HOST.run_dag(rd0, y_di) if rd0 is not None else _W_HOST.run_serial_chain(rb0, y_di), dtype=np.float32)
        m_prev = eng.compute_guitar_psychoacoustics(y_prev, sr=sr, active_sec=act_sec)
        mt_eval = score_ood_compound_edit(prev_b, blocks, m_prev, m_cur, spec["intents"], slot_map)

        # Extra strict manual-lock preservation check
        cur_map = {b["plugin"]: b.get("params") or {} for b in blocks}
        lock_pen = 0.0
        for plg, sym, want_v in (spec.get("protected_locks") or []):
            got = None
            if plg in cur_map:
                for kk, vv in cur_map[plg].items():
                    if kk.lower() == sym.lower():
                        got = float(vv)
                        break
            if got is None or abs(got - want_v) > max(0.05, 0.03 * abs(want_v)):
                lock_pen += 0.9
        for plg, sym, stale_v in (spec.get("protected_stale") or []):
            if plg in cur_map:
                for kk, vv in cur_map[plg].items():
                    if kk.lower() == sym.lower() and abs(float(vv) - stale_v) <= max(0.03, 0.02 * abs(stale_v)):
                        lock_pen += 0.8

        rew = float(mt_eval["reward"]) - lock_pen - hyg_pen
        return {"ok": True, "reward": rew, "mt_eval": mt_eval, "lock_pen": lock_pen}

    else:  # st_anchor ($0 hygiene + negative/required constraint anchor)
        forbid_slots = set(spec.get("forbid_slots") or [])
        req_slots = list(spec.get("req_slots") or [])
        plg_slots = {slot_map.get(p, "") for p in plgs}
        neg_viol = (
            ("reverb" in forbid_slots and ("reverb" in plg_slots or float(m_cur.get("tail_vs_body_db", -40.0)) > -25.0))
            or ("delay" in forbid_slots and "delay" in plg_slots)
            or ("chorus" in forbid_slots and any(p in CHORUS_SET for p in plgs))
        )
        req_miss = 0
        for rsl in req_slots:
            if rsl in SLOT_SUB_POOLS:
                if not any(p in SLOT_SUB_POOLS[rsl] for p in plgs):
                    req_miss += 1
            elif rsl not in plg_slots:
                req_miss += 1
        rew = 0.8 - (1.0 if neg_viol else 0.0) - 0.45 * min(2, req_miss) - hyg_pen
        return {"ok": True, "reward": float(rew)}


def _safe_eval_batch(pool: ProcessPoolExecutor, tasks: List[Tuple[str, Dict[str, Any], Dict[str, str]]], workers: int = 8):
    try:
        return pool, list(pool.map(_eval_worker, tasks))
    except BrokenProcessPool:
        print("  [LV2-WARN] BrokenProcessPool; salvaging individually...", flush=True)
        try:
            pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        outs = []
        for t in tasks:
            sub = ProcessPoolExecutor(max_workers=1, initializer=_init_worker)
            try:
                outs.append(sub.submit(_eval_worker, t).result(timeout=45))
            except Exception as e:
                outs.append({"ok": False, "reward": -2.0, "err": f"segfault:{type(e).__name__}"})
            finally:
                try:
                    sub.shutdown(wait=False, cancel_futures=True)
                except Exception:
                    pass
        return ProcessPoolExecutor(max_workers=workers, initializer=_init_worker), outs


@torch.no_grad()
def _compute_logprobs_chunked(wrapper, prefix_ids, samples, pad_id, device, mb_size=4, max_suf_len=1800):
    out_lps = []
    wrapper.eval()
    for s in range(0, len(samples), mb_size):
        chunk = samples[s : s + mb_size]
        s_ids, s_lbl = _collate_suffixes([(x["suf_ids"], x["suf_lbl"]) for x in chunk], pad_id, max_suf_len)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tok_lp, valid = wrapper(prefix_ids, s_ids.to(device), s_lbl.to(device), return_token_logprobs=True)
            lp = tok_lp * valid.float()
        for i in range(len(chunk)):
            L = min(len(chunk[i]["suf_ids"]), s_ids.shape[1]) - 1
            out_lps.append(lp[i, :L].detach().cpu())
    return out_lps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-model", default=str(ROOT / "checkpoints/qwen3_0.6b_grpo_v13_ood_acoustic"))
    ap.add_argument("--out-dir", default=str(ROOT / "checkpoints/qwen3_0.6b_grpo_v13_1_track2_mt"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-steps", type=int, default=80)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--ppo-mb-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.2e-6)
    ap.add_argument("--beta", type=float, default=0.045)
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

    st_pool = [json.loads(ln) for ln in OOD_ST_PATH.open(encoding="utf-8") if ln.strip()]
    rng.shuffle(st_pool)
    st_ptr = 0

    policy_base = AutoModelForCausalLM.from_pretrained(args.init_model, dtype=torch.bfloat16, trust_remote_code=True).to(device)
    policy_wrap = SharedPrefixQwen3ForCausalLM(policy_base)
    ref_state_cpu = {k: v.detach().cpu().clone() for k, v in policy_base.state_dict().items()}
    opt = torch.optim.AdamW(policy_base.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))

    prefix_txt = render_qwen3_system_prefix(tok, canon_sys)
    prefix_ids = torch.tensor([tok(prefix_txt, add_special_tokens=False)["input_ids"]], dtype=torch.long, device=device)

    lv2_pool = ProcessPoolExecutor(max_workers=8, initializer=_init_worker)
    log_rows: List[Dict[str, Any]] = []
    print(f"[V13.1 Track 2 GRPO ($0)] init={args.init_model} | steps={args.max_steps} | beta={args.beta}", flush=True)

    try:
        for step in range(1, args.max_steps + 1):
            t_step = time.time()
            # Per step: 2 Overshoot Pull-Back (2A) + 2 Native MT Manual-Edit/Subtle-Add/Compound (2B) + 1 ST Anchor (2C)
            batch_specs: List[Dict[str, Any]] = [
                sample_overshoot_pullback_task(cat.by_name, cat.by_slot, rng),
                sample_overshoot_pullback_task(cat.by_name, cat.by_slot, rng),
                sample_native_mt_manual_task(cat.by_name, cat.by_slot, rng),
                sample_native_mt_manual_task(cat.by_name, cat.by_slot, rng),
            ]
            if step % 2 == 1:
                r_st = st_pool[st_ptr % len(st_pool)]
                st_ptr += 1
                batch_specs.append({
                    "kind": "st_anchor",
                    "instrument": r_st.get("instrument", "guitar"),
                    "di_key": r_st.get("di_key") if r_st.get("di_key") in DI_SPEC else pick_di_key(r_st),
                    "msgs": [{"role": "user", "content": r_st["prompt"]}],
                    "forbid_slots": r_st.get("forbid_slots") or [],
                    "req_slots": r_st.get("req_slots") or [],
                })

            # 1. Sample G=4 rollouts per task via StaticPrefixGenerator
            policy_base.gradient_checkpointing_disable()
            policy_base.eval()
            policy_base.config.use_cache = True
            sp_gen = StaticPrefixGenerator(policy_base, tok, canon_sys, offload_base_cache=True)

            groups = []
            for sp in batch_specs:
                p_suf_ids = sp_gen._suffix_ids(sp["msgs"])[0].tolist()
                temp = 0.78 if sp["kind"] == "st_anchor" else 0.74
                texts, _lps, resp_id_lists = sp_gen.generate_group_sampled(
                    sp["msgs"], num_samples=args.group_size, max_new_tokens=560, temperature=temp, top_p=0.92
                )
                groups.append({"spec": sp, "suf_prompt_ids": p_suf_ids, "texts": texts, "resp_ids": resp_id_lists})
            del sp_gen
            torch.cuda.empty_cache()

            # 2. Parallel LV2 Physics Evaluation ($0)
            lv2_tasks = [(txt, g["spec"], slot_map) for g in groups for txt in g["texts"]]
            lv2_pool, lv2_outs = _safe_eval_batch(lv2_pool, lv2_tasks, workers=8)

            # 3. Group-relative advantages
            samples: List[Dict[str, Any]] = []
            r_by_kind: Dict[str, List[float]] = {"overshoot": [], "native_mt_manual": [], "st_anchor": []}
            ok_cnt = 0
            for gi, g in enumerate(groups):
                g_outs = lv2_outs[gi * args.group_size : (gi + 1) * args.group_size]
                rews = [float(o["reward"]) for o in g_outs]
                ok_cnt += sum(1 for o in g_outs if o["ok"])
                r_by_kind[g["spec"]["kind"]].extend(rews)
                mu, sd = float(np.mean(rews)), float(np.std(rews))
                for i in range(args.group_size):
                    adv = max(-2.5, min(2.5, (rews[i] - mu) / (sd + 0.25)))
                    if abs(adv) > 1e-3 and g["resp_ids"][i]:
                        s_ids = g["suf_prompt_ids"] + g["resp_ids"][i]
                        s_lbl = [-100] * len(g["suf_prompt_ids"]) + g["resp_ids"][i]
                        samples.append({"suf_ids": s_ids, "suf_lbl": s_lbl, "adv": float(adv)})

            if not samples:
                print(f"  [Step {step:3d}] Zero-variance group, skipping.", flush=True)
                continue

            # 4. old_lp & ref_lp (CPU ref-weight swap -> fits single 5090!)
            policy_base.config.use_cache = False
            policy_base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            old_lps = _compute_logprobs_chunked(policy_wrap, prefix_ids, samples, pad_id, device, mb_size=args.ppo_mb_size)

            pol_state_cpu = {k: v.detach().cpu() for k, v in policy_base.state_dict().items()}
            policy_base.load_state_dict(ref_state_cpu, strict=True)
            ref_lps = _compute_logprobs_chunked(policy_wrap, prefix_ids, samples, pad_id, device, mb_size=args.ppo_mb_size)
            policy_base.load_state_dict(pol_state_cpu, strict=True)
            del pol_state_cpu
            torch.cuda.empty_cache()

            for i in range(len(samples)):
                samples[i]["old_lp"] = old_lps[i]
                samples[i]["ref_lp"] = ref_lps[i]

            # 5. Shared-Prefix GRPO PPO-Clip + KL Update
            policy_wrap.train()
            opt.zero_grad(set_to_none=True)
            n_mbs = math.ceil(len(samples) / args.ppo_mb_size)
            tot_loss = tot_kl = 0.0
            for s in range(0, len(samples), args.ppo_mb_size):
                chunk = samples[s : s + args.ppo_mb_size]
                s_ids, s_lbl = _collate_suffixes([(x["suf_ids"], x["suf_lbl"]) for x in chunk], pad_id, 1800)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    tok_lp, valid = policy_wrap(prefix_ids, s_ids.to(device), s_lbl.to(device), return_token_logprobs=True)
                    cur_lp = tok_lp * valid.float()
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

            rec = {
                "step": step,
                "ov_r": round(float(np.mean(r_by_kind["overshoot"])), 3) if r_by_kind["overshoot"] else 0.0,
                "mt_r": round(float(np.mean(r_by_kind["native_mt_manual"])), 3) if r_by_kind["native_mt_manual"] else 0.0,
                "st_r": round(float(np.mean(r_by_kind["st_anchor"])), 3) if r_by_kind["st_anchor"] else None,
                "ok": f"{ok_cnt}/{len(lv2_outs)}",
                "loss": round(tot_loss, 4),
                "kl": round(tot_kl, 4),
                "step_s": round(time.time() - t_step, 1),
            }
            log_rows.append(rec)
            st_str = f"{rec['st_r']:+.3f}" if rec["st_r"] is not None else "  --  "
            print(
                f"  [V13.1 {step:2d}/{args.max_steps}] ov_r={rec['ov_r']:+.3f} mt_r={rec['mt_r']:+.3f} "
                f"st_r={st_str} ok={rec['ok']} "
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
    (out_dir / "v13_1_track2_train_log.json").write_text(json.dumps(log_rows, indent=2), encoding="utf-8")
    print(f"[V13.1 TRACK 2 DONE] Saved -> {out_dir} in {(time.time()-t0)/60:.1f}m ($0 cost)!", flush=True)


if __name__ == "__main__":
    main()
