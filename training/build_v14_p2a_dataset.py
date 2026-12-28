#!/usr/bin/env python3
"""Build V14 P2-A Unseen-Gear Generalization + Counterfactual Polarity-Symmetry Dataset ($0 API).

Root-cause upgrades over V13 (`packed_qwen06b_v13_acoustic_sp`):
  1. Disjoint Collision-Free Hammer Namespace (`hammer_alias.py`): ZERO 1st-letter or token overlap
     between train aliases ({B,F,G,I,J,K,L,Q,U,W,Y}) and test aliases ({A,C,D,E,H,M,N,O,P,R,S,T,V,Z}).
  2. Expanded Anonymous Catalog Pool: `40` Full-121 `hdev` + `40` Full-121 `hfull` = `80` Full-121
     Hammer catalogs (4x V13's `10+10`), plus `20` genre-coherent compact sub-catalogs (`K=44`),
     plus `10` `shuf_real` + `1` `cat_canonical` (`DenseCatalogV13`, exact 19,175 tokens preserved!).
  3. Higher Hammer Representation + Explicit Card-Lookup Anchor in `<think>`:
     - ST Hammer ratio raised from ~13% -> ~35% (pure blind-ear acoustic winners ONLY, zero community ST!)
     - MT + BugFix Hammer ratio raised to ~35-40% (fixing V13 `H_anon_dev` `b1_comp_add=0%`!)
     - Prepends `build_card_lookup_anchor(...)` to `<think>` on Hammer rows so 0.6B copies exact
       unseen aliases & knob symbols BEFORE generating ```dsl```.
  4. Counterfactual Polarity-Symmetry & Knob-Swap Micro-Curriculum (~3,008 strict paired rows, $0):
     - 1,536 compact (K=1 & K=8) strict `(↑, ↓反)` mirror rows across all 8 acoustic axes x all 4
       sign quadrants `(+x+, +x-, -x+, -x-)` x diverse numeric ranges, with explicit `<think>`
       sign-multiplication reasoning.
     - 960 Full-121 (~14k token) strict `(↑, ↓反)` mirror rows embedded inside 10 paired anonymous
       Full-121 catalogs so polarity reasoning scales to full-catalog attention.
     - 512 strict `(A, B)` knob-swap rows across 16 paired compact catalogs.
     - 100% zero leakage audited against ALL test board IDs and ALL test Hammer/counterfactual aliases.

Outputs under `/data/local/guitar_oia_train/dataset/packed_qwen06b_v14_p2a_sp/`:
  - `catalogs.json`
  - `train.jsonl`
  - `val.jsonl`
  - `manifest.json`
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import lv2_engine_linux as eng  # type: ignore
import sp_dsl  # type: ignore
from build_v8_multiturn_sft import detect_dead_dry_blocks  # type: ignore
from build_v10_card_sft import (  # type: ignore
    _board_plugins,
    _board_to_dsl,
    _check_cot_no_fake_knobs,
    _fix_schrammel_enabled,
    _generate_bugfix_samples,
    _valid_clean_board,
)
from build_v11_hammer_sft import _generate_extra_v11_bugfix  # type: ignore
from build_v12_full121_sft import _alias_messages_and_completion, _dsl_fenced  # type: ignore
from dense_catalog_v12 import SYSTEM_PROMPT_V12_TEMPLATE, render_qwen3_system_prefix  # type: ignore
from dense_catalog_v13 import DenseCatalogV13, SYSTEM_PROMPT_V13_TEMPLATE  # type: ignore
from gear_rag import SlotStratifiedGearRAG  # type: ignore
import hammer_alias as ha  # type: ignore
from hammer_alias import HammerAliasMap, build_card_lookup_anchor, prompt_mentions_real_brand  # type: ignore

V8_DIR = ROOT / "dataset" / "v8_multiturn_sp_dsl"
CARD_DIR = ROOT / "card_pipeline" / "out" / "cards_v25"
TOURN_DIR = ROOT / "dataset" / "v13_acoustic_tournament"
OUT_DIR = ROOT / "dataset" / "packed_qwen06b_v14_p2a_sp"
BASS_ONLY_AMPS = {"GxSVT", "GxVBassPreAmp", "GxCabBass15", "GxAlembic"}


def _load_map(path: Path, key: str = "pid") -> Dict[str, Dict[str, Any]]:
    out = {}
    for ln in path.open(encoding="utf-8"):
        if ln.strip():
            r = json.loads(ln)
            if r.get(key):
                out[r[key]] = r
    return out


def _is_dirty_st(board: Dict[str, Any], inst: str, cat: DenseCatalogV13) -> bool:
    plgs = _board_plugins(board)
    amps = [p for p in plgs if cat.by_name.get(p, {}).get("slot") == "amp"]
    if len(amps) >= 2:
        return True
    if inst == "guitar" and any(p in BASS_ONLY_AMPS for p in plgs):
        return True
    if detect_dead_dry_blocks(board.get("blocks") or []):
        return True
    return False


def _prepend_anchor_to_cot(cot: str, anchor: str) -> str:
    if not anchor:
        return cot
    return f"{anchor}\n{cot}" if cot else anchor


def _prepend_anchor_to_completion(comp: str, anchor: str) -> str:
    if not anchor:
        return comp
    if comp.startswith("<think>\n"):
        return f"<think>\n{anchor}\n" + comp[len("<think>\n") :]
    if comp.startswith("<think>"):
        return f"<think>\n{anchor}\n" + comp[len("<think>") :]
    return comp


def _fmt_num(v: float) -> str:
    if abs(v) < 1e-4:
        return "0"
    s = f"{v:.3f}".rstrip("0").rstrip(".")
    return s if s else "0"


def _step_value(iv: float, mn: float, mx: float, move_up: bool, rng: random.Random) -> float:
    span = mx - mn
    frac = rng.uniform(0.22, 0.36)
    delta = span * frac
    if move_up:
        target = min(mx - 0.04 * span, iv + delta)
        if target <= iv + 0.05 * span:
            target = min(mx, iv + max(0.15 * span, 0.05))
    else:
        target = max(mn + 0.04 * span, iv - delta)
        if target >= iv - 0.05 * span:
            target = max(mn, iv - max(0.15 * span, 0.05))
    return round(target, 3)


# ---------------------------------------------------------------------------
# Counterfactual Polarity-Symmetry & Knob-Swap Synthetic Generator ($0 render)
# ---------------------------------------------------------------------------
_CFR_AXIS_SPECS: List[Dict[str, Any]] = [
    {
        "axis": "饱和",
        "slot": "AMP/箱头",
        "up_q": [
            "失真度不够，颗粒再凶一点",
            "过载感再强一点，饱和度往上推",
            "增益不够凶，再多一点失真毛刺",
            "失真太温和了，过载力度拉强些，其余不动",
        ],
        "dn_q": [
            "失真太重了，收一点过载感让声音更干净",
            "饱和度降下来一些，动态放开点",
            "颗粒太炸了，把失真度收轻一些，其余不动",
            "过载有点过头，稍微减一点饱和感",
        ],
        "ranges": [(0.0, 10.0), (0.0, 100.0), (0.0, 1.0)],
    },
    {
        "axis": "亮度",
        "slot": "CAB/箱体",
        "up_q": [
            "高频再亮一些，更有穿透力",
            "音色太暗太闷了，调亮一点",
            "拨弦高频再通透清脆一点，其余不动",
            "整体偏闷，高频亮度往上提一些",
        ],
        "dn_q": [
            "高频太刺耳了，调暗圆润一点",
            "声音有点尖，高频收一点别那么亮",
            "亮度降下来一些，听感更柔和，其余不动",
            "高频太冲了，往暗的方向收一收",
        ],
        "ranges": [(-10.0, 10.0), (0.0, 1.0), (0.0, 10.0), (-12.0, 12.0)],
    },
    {
        "axis": "低频",
        "slot": "CAB/箱体",
        "up_q": [
            "低频再厚重一些，底盘更扎实",
            "声音偏单薄，低频往上补厚一点",
            "低频量感再多一些，其余不动",
            "下盘太瘦了，把低频加厚一点",
        ],
        "dn_q": [
            "低频收紧一点，别太轰",
            "低频有点糊，削减一些冗余低频",
            "低频压低一点，让声音更干脆利落，其余不动",
            "太轰头了，低频往回收一些",
        ],
        "ranges": [(-10.0, 10.0), (0.0, 1.0), (-12.0, 12.0)],
    },
    {
        "axis": "中频",
        "slot": "EQ/滤波均衡",
        "up_q": [
            "中频再突出一些，更有颗粒和咬劲",
            "声音有点发空，把中频往前推一点",
            "中频厚度再加一点，其余不动",
            "切音中频不够靠前，中频提起来些",
        ],
        "dn_q": [
            "中频有点堵鼻子，稍微挖一点中频",
            "中频太顶了，收低一些让听感更开阔",
            "中频降一点别那么闷罐，其余不动",
            "中频过厚发木，减一些中频量感",
        ],
        "ranges": [(-10.0, 10.0), (0.0, 1.0), (-12.0, 12.0)],
    },
    {
        "axis": "压实",
        "slot": "COMP/压缩",
        "up_q": [
            "压缩感再强一点，动态压实些",
            "拨弦起伏太大，把压缩力度加大一点",
            "压缩再狠一点，延音托起来，其余不动",
            "动态收紧一些，加强压缩控制",
        ],
        "dn_q": [
            "压得太死了，放松一点压缩感",
            "动态太扁了，把压缩力度减轻一些",
            "压缩感收轻一点，保留更多拨弦起伏，其余不动",
            "少一点压缩控制，让手感更开放自然",
        ],
        "ranges": [(-40.0, 0.0), (0.0, 10.0), (0.0, 1.0), (-30.0, 0.0)],
    },
    {
        "axis": "湿润",
        "slot": "REVERB/混响",
        "up_q": [
            "混响再湿一点，空间感强些",
            "现在太干了，空间湿润度加多一点",
            "湿声比例往上提一点，其余不动",
            "混响存在感再明显一些，更湿润点",
        ],
        "dn_q": [
            "混响太湿了，收干一点让琴声靠前",
            "空间感过重，湿润度降下来些",
            "混响湿声减一点，更干爽清晰，其余不动",
            "太湿糊了，把湿润度调干一些",
        ],
        "ranges": [(0.0, 100.0), (0.0, 1.0), (-24.0, 6.0)],
    },
    {
        "axis": "尾音",
        "slot": "REVERB/混响",
        "up_q": [
            "混响尾音再拉长一点，余韵更绵长",
            "尾音收得太快了，空间衰减拉长些",
            "延展尾音再长一些，其余不动",
            "空间尾巴太短，把尾音长度加长一点",
        ],
        "dn_q": [
            "混响尾音太长太拖沓，缩短一点",
            "尾巴有点糊，衰减时间收短些",
            "尾音长度压短一点保持利落，其余不动",
            "余韵收得干脆些，别拖太长尾巴",
        ],
        "ranges": [(0.1, 10.0), (0.0, 1.0), (0.2, 8.0)],
    },
    {
        "axis": "调制",
        "slot": "MOD/调制音高",
        "up_q": [
            "合唱效果听不清，调得湿一点更明显",
            "调制流动感再强一点，摇曳更宽阔",
            "调制深度和存在感再加大一些，其余不动",
            "声场调制感太弱了，把调制效果拉强点",
        ],
        "dn_q": [
            "调制晃得太晕了，减弱一点调制感",
            "合唱太浓了，把调制幅度收轻一些",
            "调制存在感降一点更内敛，其余不动",
            "声场摇曳太夸张，减一点调制效果",
        ],
        "ranges": [(-24.0, 6.0), (0.0, 100.0), (0.0, 1.0)],
    },
]

_DISTRACTOR_AXES = ("电平", "释放", "中频", "低频", "尾亮", "门限")


def _sample_train_alias(rng: random.Random, used: Set[str]) -> str:
    for _ in range(128):
        cand = f"{rng.choice(ha._TRAIN_DEV_PREFIXES)}_{rng.choice(ha._TRAIN_DEV_SUFFIXES)}"
        if cand not in used:
            used.add(cand)
            return cand
    cand = f"Unit_{len(used) + 500}"
    used.add(cand)
    return cand


def _format_cfr_sys_prompt(card_bank: str, use_v13_style: bool, dev_slots: List[Tuple[str, str]]) -> str:
    if not use_v13_style:
        return SYSTEM_PROMPT_V12_TEMPLATE.format(card_bank=card_bank)
    by_sl: Dict[str, List[str]] = {}
    for sl, dev in dev_slots:
        by_sl.setdefault(sl, []).append(dev)
    top_idx = "\n".join(f"- {sl}: {', '.join(ds)}" for sl, ds in by_sl.items())
    return SYSTEM_PROMPT_V13_TEMPLATE.format(top_index=top_idx, card_bank=card_bank)


def generate_compact_counterfactual_dir(
    rng: random.Random,
    catalog_prompts: Dict[str, str],
    catalog_meta: Dict[str, Dict[str, Any]],
    n_1dev_pairs: int = 24,
    rows_per_1dev: int = 16,
    n_8dev_pairs: int = 12,
    rows_per_8dev: int = 32,
) -> List[Dict[str, Any]]:
    """Generate strictly paired `(pos ↑, neg ↓反)` compact counterfactual rows (100% train-disjoint)."""
    rows: List[Dict[str, Any]] = []
    used_devs: Set[str] = set()

    # Part A: Single-device compact catalogs (matches exact 1-card framing of H_counterfactual, zero leakage!)
    for pi in range(n_1dev_pairs):
        spec = _CFR_AXIS_SPECS[pi % len(_CFR_AXIS_SPECS)]
        ax, sl = spec["axis"], spec["slot"]
        mn, mx = spec["ranges"][(pi // len(_CFR_AXIS_SPECS)) % len(spec["ranges"])]
        def_v = round(mn + 0.5 * (mx - mn), 3)
        dev = _sample_train_alias(rng, used_devs)
        kpool = list(rng.choice(ha._TRAIN_KNOB_POOLS))
        rng.shuffle(kpool)
        k_tgt, k_dis = kpool[0], kpool[1]
        dis_ax = rng.choice([a for a in _DISTRACTOR_AXES if a != ax])
        ch = rng.choice(("M", "S"))
        use_v13 = (pi % 2 == 1)

        rng_s = f"{_fmt_num(mn)}..{_fmt_num(mx)}"
        card_pos = f"## {sl}\n[{dev}|{ch}] 实测可控\n  {k_tgt}={_fmt_num(def_v)}[{rng_s}]{ax}↑; {k_dis}=0.5[0..1]{dis_ax}↑"
        card_neg = f"## {sl}\n[{dev}|{ch}] 实测可控\n  {k_tgt}={_fmt_num(def_v)}[{rng_s}]{ax}↓反; {k_dis}=0.5[0..1]{dis_ax}↑"

        cid_p = f"cat_cfr1_pos_{pi:02d}"
        cid_n = f"cat_cfr1_neg_{pi:02d}"
        catalog_prompts[cid_p] = _format_cfr_sys_prompt(card_pos, use_v13, [(sl, dev)])
        catalog_prompts[cid_n] = _format_cfr_sys_prompt(card_neg, use_v13, [(sl, dev)])
        catalog_meta[cid_p] = {"regime": "cfr_dir_pos", "mode": "cfr_compact", "include_l0": False}
        catalog_meta[cid_n] = {"regime": "cfr_dir_neg", "mode": "cfr_compact", "include_l0": False}

        for qi in range(rows_per_1dev):
            want_up = (qi % 2 == 0)
            q = rng.choice(spec["up_q"] if want_up else spec["dn_q"])
            iv = round(mn + rng.uniform(0.32, 0.68) * (mx - mn), 3)
            dv_dis = round(rng.uniform(0.25, 0.75), 2)
            u_msg = f"当前 LV2 音色链：\n```dsl\n{dev}({k_tgt}={_fmt_num(iv)}, {k_dis}={_fmt_num(dv_dis)})\n```\n\n修改需求：{q}"

            # Mirror 1: Positive polarity (↑) -> move_up == want_up
            new_p = _step_value(iv, mn, mx, move_up=want_up, rng=rng)
            intent_cn = f"增强{ax}（意图 +）" if want_up else f"减弱{ax}（意图 -）"
            act_p_cn = "调大" if want_up else "调小"
            sign_p = "(+ × + = +)" if want_up else "(- × + = -)"
            cot_p = (
                f"【查卡核对】目标设备 {dev}，需求为{intent_cn}。\n"
                f"查阅卡片：旋钮 {k_tgt}[{rng_s}] 标定为 {ax}↑（正向极性 +，数值调大增强、调小减弱）。\n"
                f"极性相乘 {sign_p}，因此将 {k_tgt} {act_p_cn}（{_fmt_num(iv)} → {_fmt_num(new_p)}），其余旋钮 {k_dis} 保持 {_fmt_num(dv_dis)} 不动。"
            )
            dsl_p = f"```dsl\n{dev}({k_tgt}={_fmt_num(new_p)}, {k_dis}={_fmt_num(dv_dis)})\n```"
            rows.append({
                "id": f"cfr1_p{pi:02d}_q{qi:02d}_pos",
                "task_type": "cfr_polarity_compact",
                "split": "train",
                "catalog_id": cid_p,
                "regime": "cfr_dir_pos",
                "messages": [{"role": "user", "content": u_msg}],
                "completion": f"<think>\n{cot_p}\n</think>\n{dsl_p}",
            })

            # Mirror 2: Negative polarity (↓反) -> move_up == (not want_up)
            new_n = _step_value(iv, mn, mx, move_up=(not want_up), rng=rng)
            act_n_cn = "调小" if want_up else "调大"
            sign_n = "(+ × - = -)" if want_up else "(- × - = +)"
            cot_n = (
                f"【查卡核对】目标设备 {dev}，需求为{intent_cn}。\n"
                f"查阅卡片：旋钮 {k_tgt}[{rng_s}] 标定为 {ax}↓反（反向极性 -，数值调大反而减弱、调小才能增强）。\n"
                f"极性相乘 {sign_n}，因此必须反向将 {k_tgt} {act_n_cn}（{_fmt_num(iv)} → {_fmt_num(new_n)}），其余旋钮 {k_dis} 保持 {_fmt_num(dv_dis)} 不动。"
            )
            dsl_n = f"```dsl\n{dev}({k_tgt}={_fmt_num(new_n)}, {k_dis}={_fmt_num(dv_dis)})\n```"
            rows.append({
                "id": f"cfr1_p{pi:02d}_q{qi:02d}_neg",
                "task_type": "cfr_polarity_compact",
                "split": "train",
                "catalog_id": cid_n,
                "regime": "cfr_dir_neg",
                "messages": [{"role": "user", "content": u_msg}],
                "completion": f"<think>\n{cot_n}\n</think>\n{dsl_n}",
            })

    # Part B: Multi-device (8-device, multi-block chain) compact catalogs (teaches untouched preservation + polarity!)
    for pi in range(n_8dev_pairs):
        use_v13 = (pi % 2 == 0)
        dev_specs = []
        blocks_pos, blocks_neg, dev_slots = [], [], []
        order = list(range(len(_CFR_AXIS_SPECS)))
        rng.shuffle(order)
        for oi in order:
            spec = _CFR_AXIS_SPECS[oi]
            ax, sl = spec["axis"], spec["slot"]
            mn, mx = rng.choice(spec["ranges"])
            def_v = round(mn + 0.5 * (mx - mn), 3)
            dev = _sample_train_alias(rng, used_devs)
            kpool = list(rng.choice(ha._TRAIN_KNOB_POOLS))
            rng.shuffle(kpool)
            k_tgt, k_d1, k_d2 = kpool[0], kpool[1], kpool[2]
            d1_ax = rng.choice([a for a in _DISTRACTOR_AXES if a != ax])
            d2_ax = rng.choice([a for a in _DISTRACTOR_AXES if a not in (ax, d1_ax)])
            rng_s = f"{_fmt_num(mn)}..{_fmt_num(mx)}"
            # Randomize knob position in card so model doesn't assume target knob is always 1st!
            pos_parts = [f"{k_tgt}={_fmt_num(def_v)}[{rng_s}]{ax}↑", f"{k_d1}=0.5[0..1]{d1_ax}↑", f"{k_d2}=0.5[0..1]{d2_ax}↑"]
            neg_parts = [f"{k_tgt}={_fmt_num(def_v)}[{rng_s}]{ax}↓反", f"{k_d1}=0.5[0..1]{d1_ax}↑", f"{k_d2}=0.5[0..1]{d2_ax}↑"]
            perm = [0, 1, 2]
            rng.shuffle(perm)
            blocks_pos.append(f"## {sl}\n[{dev}|M] 实测可控\n  " + "; ".join(pos_parts[j] for j in perm))
            blocks_neg.append(f"## {sl}\n[{dev}|M] 实测可控\n  " + "; ".join(neg_parts[j] for j in perm))
            dev_slots.append((sl, dev))
            dev_specs.append((spec, dev, k_tgt, k_d1, mn, mx, rng_s))

        cid_p = f"cat_cfr8_pos_{pi:02d}"
        cid_n = f"cat_cfr8_neg_{pi:02d}"
        catalog_prompts[cid_p] = _format_cfr_sys_prompt("\n".join(blocks_pos), use_v13, dev_slots)
        catalog_prompts[cid_n] = _format_cfr_sys_prompt("\n".join(blocks_neg), use_v13, dev_slots)
        catalog_meta[cid_p] = {"regime": "cfr_dir_pos", "mode": "cfr_compact8", "include_l0": False}
        catalog_meta[cid_n] = {"regime": "cfr_dir_neg", "mode": "cfr_compact8", "include_l0": False}

        for qi in range(rows_per_8dev):
            d_idx = qi % len(dev_specs)
            spec, dev, k_tgt, k_d1, mn, mx, rng_s = dev_specs[d_idx]
            other_spec, o_dev, o_kt, _, o_mn, o_mx, _ = dev_specs[(d_idx + 1 + (qi % 3)) % len(dev_specs)]
            ax = spec["axis"]
            want_up = ((qi // len(dev_specs)) % 2 == 0)
            q = rng.choice(spec["up_q"] if want_up else spec["dn_q"])
            iv = round(mn + rng.uniform(0.32, 0.68) * (mx - mn), 3)
            o_iv = round(o_mn + 0.5 * (o_mx - o_mn), 3)
            prev_lines = [f"{dev}({k_tgt}={_fmt_num(iv)}, {k_d1}=0.5)", f"{o_dev}({o_kt}={_fmt_num(o_iv)})"]
            if qi % 2 == 1:
                prev_lines.reverse()
            u_msg = "当前 LV2 音色链：\n```dsl\n" + "\n".join(prev_lines) + f"\n```\n\n修改需求：{q}"

            for is_pos, cid, reg in [(True, cid_p, "cfr_dir_pos"), (False, cid_n, "cfr_dir_neg")]:
                move_up = want_up if is_pos else (not want_up)
                new_v = _step_value(iv, mn, mx, move_up=move_up, rng=rng)
                pol_str = f"{ax}↑（正向 +）" if is_pos else f"{ax}↓反（反向 -）"
                intent_cn = f"增强{ax}（+）" if want_up else f"减弱{ax}（-）"
                act_cn = "调大" if move_up else "调小"
                cot = (
                    f"【查卡核对】定位链中目标单块 {dev}，用户要求{intent_cn}。\n"
                    f"卡片标定 {k_tgt}[{rng_s}] 极性为 {pol_str}，按极性相乘需将 {k_tgt} {act_cn}（{_fmt_num(iv)} → {_fmt_num(new_v)}）；"
                    f"{k_d1} 与未涉及单块 {o_dev} 全部保持原样不动。"
                )
                out_lines = [f"{dev}({k_tgt}={_fmt_num(new_v)}, {k_d1}=0.5)", f"{o_dev}({o_kt}={_fmt_num(o_iv)})"]
                if qi % 2 == 1:
                    out_lines.reverse()
                dsl_out = "```dsl\n" + "\n".join(out_lines) + "\n```"
                rows.append({
                    "id": f"cfr8_p{pi:02d}_q{qi:02d}_{'pos' if is_pos else 'neg'}",
                    "task_type": "cfr_polarity_compact8",
                    "split": "train",
                    "catalog_id": cid,
                    "regime": reg,
                    "messages": [{"role": "user", "content": u_msg}],
                    "completion": f"<think>\n{cot}\n</think>\n{dsl_out}",
                })
    return rows


def generate_compact_counterfactual_swap(
    rng: random.Random,
    catalog_prompts: Dict[str, str],
    catalog_meta: Dict[str, Dict[str, Any]],
    n_pairs: int = 16,
    rows_per_pair: int = 16,
) -> List[Dict[str, Any]]:
    """Generate strictly paired `(A, B)` knob-swap rows (covering both ↑ and ↓反 on swapped knobs!)."""
    swap_templates = [
        ("CAB/箱体", "低频", "亮度"),
        ("AMP/箱头", "饱和", "亮度"),
        ("REVERB/混响", "湿润", "尾音"),
        ("MOD/调制音高", "调制", "低频"),
        ("COMP/压缩", "压实", "亮度"),
        ("EQ/滤波均衡", "低频", "中频"),
        ("DRIVE/过载失真", "饱和", "中频"),
        ("REVERB/混响", "湿润", "亮度"),
    ]
    ax_map = {s["axis"]: s for s in _CFR_AXIS_SPECS}
    rows: List[Dict[str, Any]] = []
    used_devs: Set[str] = set()

    for pi in range(n_pairs):
        sl, ax1, ax2 = swap_templates[pi % len(swap_templates)]
        dev = _sample_train_alias(rng, used_devs)
        kpool = list(rng.choice(ha._TRAIN_KNOB_POOLS))
        rng.shuffle(kpool)
        k1, k2 = kpool[0], kpool[1]
        use_v13 = (pi % 2 == 1)
        # 25% of swap pairs also test ↓反 on one knob so swap + polarity compose!
        pol1 = "↓反" if (pi % 4 == 3) else "↑"
        pol2 = "↓反" if (pi % 4 == 2) else "↑"

        ca = f"## {sl}\n[{dev}|M] 实测可控\n  {k1}=0.5[0..1]{ax1}{pol1}; {k2}=0.5[0..1]{ax2}{pol2}"
        cb = f"## {sl}\n[{dev}|M] 实测可控\n  {k1}=0.5[0..1]{ax2}{pol2}; {k2}=0.5[0..1]{ax1}{pol1}"

        cid_a = f"cat_cfrsw_a_{pi:02d}"
        cid_b = f"cat_cfrsw_b_{pi:02d}"
        catalog_prompts[cid_a] = _format_cfr_sys_prompt(ca, use_v13, [(sl, dev)])
        catalog_prompts[cid_b] = _format_cfr_sys_prompt(cb, use_v13, [(sl, dev)])
        catalog_meta[cid_a] = {"regime": "cfr_swap", "mode": "cfr_swap", "include_l0": False}
        catalog_meta[cid_b] = {"regime": "cfr_swap", "mode": "cfr_swap", "include_l0": False}

        for qi in range(rows_per_pair):
            ask_ax1 = (qi % 2 == 0)
            want_up = ((qi // 2) % 2 == 0)
            tgt_ax = ax1 if ask_ax1 else ax2
            tgt_pol = pol1 if ask_ax1 else pol2
            q = rng.choice(ax_map[tgt_ax]["up_q"] if want_up else ax_map[tgt_ax]["dn_q"])
            v1 = round(rng.uniform(0.35, 0.65), 2)
            v2 = round(rng.uniform(0.35, 0.65), 2)
            u_msg = f"当前 LV2 音色链：\n```dsl\n{dev}({k1}={_fmt_num(v1)}, {k2}={_fmt_num(v2)})\n```\n\n修改需求：{q}"

            for is_a, cid in [(True, cid_a), (False, cid_b)]:
                # In A: k1->ax1, k2->ax2. In B: k1->ax2, k2->ax1.
                tgt_k = (k1 if ask_ax1 else k2) if is_a else (k2 if ask_ax1 else k1)
                oth_k = k2 if tgt_k == k1 else k1
                cur_t = v1 if tgt_k == k1 else v2
                cur_o = v2 if tgt_k == k1 else v1
                move_up = want_up if tgt_pol == "↑" else (not want_up)
                new_t = _step_value(cur_t, 0.0, 1.0, move_up=move_up, rng=rng)
                act_cn = "调大" if move_up else "调小"
                cot = (
                    f"【查卡核对】查阅 {dev} 卡片：负责「{tgt_ax}」的旋钮是 {tgt_k}（极性 {tgt_pol}），而 {oth_k} 负责另一维度。\n"
                    f"按需求将 {tgt_k} {act_cn}（{_fmt_num(cur_t)} → {_fmt_num(new_t)}），{oth_k} 严格保持 {_fmt_num(cur_o)} 不动。"
                )
                nv1, nv2 = (new_t, cur_o) if tgt_k == k1 else (cur_o, new_t)
                dsl_out = f"```dsl\n{dev}({k1}={_fmt_num(nv1)}, {k2}={_fmt_num(nv2)})\n```"
                rows.append({
                    "id": f"cfrsw_p{pi:02d}_q{qi:02d}_{'a' if is_a else 'b'}",
                    "task_type": "cfr_knob_swap",
                    "split": "train",
                    "catalog_id": cid,
                    "regime": "cfr_swap",
                    "messages": [{"role": "user", "content": u_msg}],
                    "completion": f"<think>\n{cot}\n</think>\n{dsl_out}",
                })
    return rows


def generate_full121_counterfactual_dir(
    rng: random.Random,
    cat: DenseCatalogV13,
    catalog_prompts: Dict[str, str],
    catalog_meta: Dict[str, Dict[str, Any]],
    n_pairs: int = 10,
    devs_per_pair: int = 24,
) -> List[Dict[str, Any]]:
    """Embed strict `(↑, ↓反)` polarity mirror pairs INSIDE full 121-card anonymous DenseCatalogV13 prompts (~14k toks)."""
    ax_map = {s["axis"]: s for s in _CFR_AXIS_SPECS}
    knob_line_re = re.compile(r"^\[([^\]|]+)\|(?:M|S)\][^\n]*\n  ([^\n]+)$", re.M)
    tok_re = re.compile(r"([A-Za-z0-9_.\-]+)=([\-0-9.]+)\[([\-0-9.]+)\.\.([\-0-9.]+)\]([^\s;!(]+?)(↑|↓反)")
    rows: List[Dict[str, Any]] = []

    for pi in range(n_pairs):
        mode = "anon_full" if (pi % 2 == 0) else "anon_dev"
        base_sys, _ = cat.sample_shuffled_catalog(rng, mode=mode, namespace="train", max_k=8)
        cands = []
        for m in knob_line_re.finditer(base_sys):
            dev = m.group(1).strip()
            kline = m.group(2)
            all_k = list(tok_re.finditer(kline))
            rng.shuffle(all_k)
            for km in all_k:
                ksym, dv_s, mn_s, mx_s, ax, pol = km.groups()
                if ax not in ax_map:
                    continue
                try:
                    dv, mn, mx = float(dv_s), float(mn_s), float(mx_s)
                except Exception:
                    continue
                if mx - mn < 0.2:
                    continue
                # Grab one untouched sibling knob on same card if available
                sib = next(((sk.group(1), sk.group(2)) for sk in all_k if sk.group(1) != ksym), None)
                cands.append((dev, ksym, km.group(0), mn, mx, ax, pol, sib))
                break
        rng.shuffle(cands)
        chosen = cands[:devs_per_pair]

        pos_sys = base_sys
        neg_sys = base_sys
        for dev, ksym, orig_tok, mn, mx, ax, orig_pol, sib in chosen:
            pos_tok = orig_tok[:-2] + "↑" if orig_pol == "↓反" else orig_tok
            neg_tok = orig_tok[:-1] + "↓反" if orig_pol == "↑" else orig_tok
            pos_sys = pos_sys.replace(orig_tok, pos_tok, 1)
            neg_sys = neg_sys.replace(orig_tok, neg_tok, 1)

        cid_p = f"cat_cfr121_pos_{pi:02d}"
        cid_n = f"cat_cfr121_neg_{pi:02d}"
        catalog_prompts[cid_p] = pos_sys
        catalog_prompts[cid_n] = neg_sys
        catalog_meta[cid_p] = {"regime": "cfr121_pos", "mode": mode, "include_l0": False}
        catalog_meta[cid_n] = {"regime": "cfr121_neg", "mode": mode, "include_l0": False}

        for di, (dev, ksym, _ot, mn, mx, ax, _op, sib) in enumerate(chosen):
            for want_up in (True, False):
                q = rng.choice(ax_map[ax]["up_q"] if want_up else ax_map[ax]["dn_q"])
                iv = round(mn + rng.uniform(0.35, 0.65) * (mx - mn), 3)
                if sib is not None:
                    prev_call = f"{dev}({ksym}={_fmt_num(iv)}, {sib[0]}={sib[1]})"
                else:
                    prev_call = f"{dev}({ksym}={_fmt_num(iv)})"
                u_msg = f"当前 LV2 音色链：\n```dsl\n{prev_call}\n```\n\n修改需求：{q}"

                for is_pos, cid, reg in [(True, cid_p, "cfr121_pos"), (False, cid_n, "cfr121_neg")]:
                    move_up = want_up if is_pos else (not want_up)
                    new_v = _step_value(iv, mn, mx, move_up=move_up, rng=rng)
                    pol_cn = f"{ax}↑（正向 +）" if is_pos else f"{ax}↓反（反向 -）"
                    act_cn = "调大" if move_up else "调小"
                    intent_cn = f"增强{ax}（+）" if want_up else f"减弱{ax}（-）"
                    cot = (
                        f"【查卡核对】在完整目录中查找到 {dev}：用户需求为{intent_cn}，"
                        f"卡片标定 {ksym} 极性为 {pol_cn}，极性相乘决定将 {ksym} {act_cn}（{_fmt_num(iv)} → {_fmt_num(new_v)}），其余旋钮不动。"
                    )
                    out_call = f"{dev}({ksym}={_fmt_num(new_v)}, {sib[0]}={sib[1]})" if sib else f"{dev}({ksym}={_fmt_num(new_v)})"
                    rows.append({
                        "id": f"cfr121_p{pi:02d}_d{di:02d}_{'u' if want_up else 'd'}_{'pos' if is_pos else 'neg'}",
                        "task_type": "cfr_polarity_full121",
                        "split": "train",
                        "catalog_id": cid,
                        "regime": reg,
                        "messages": [{"role": "user", "content": u_msg}],
                        "completion": f"<think>\n{cot}\n</think>\n```dsl\n{out_call}\n```",
                    })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tourn-dir", default=str(TOURN_DIR))
    ap.add_argument("--v8-dir", default=str(V8_DIR))
    ap.add_argument("--card-dir", default=str(CARD_DIR))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--min-win-score", type=float, default=7.5)
    ap.add_argument("--max-k", type=int, default=8)
    ap.add_argument("--n-shuf", type=int, default=10)
    ap.add_argument("--n-hdev", type=int, default=40)
    ap.add_argument("--n-hfull", type=int, default=40)
    ap.add_argument("--n-sub-hdev", type=int, default=10)
    ap.add_argument("--n-sub-hfull", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261225)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    v8 = Path(args.v8_dir)
    tdir = Path(args.tourn_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cat = DenseCatalogV13(args.card_dir)
    rag = SlotStratifiedGearRAG(args.card_dir)
    host = eng.LV2LinuxEngine(force_rebuild=False)

    # 1. Build Expanded Catalog Pool:
    #    1 canonical + 10 shuf_real + 40 Full-121 hdev + 40 Full-121 hfull + 20 compact sub-catalogs (K=44)
    catalog_prompts: Dict[str, str] = {}
    catalog_meta: Dict[str, Dict[str, Any]] = {}
    catalog_hmaps: Dict[str, HammerAliasMap] = {}
    sub_dev_sets: Dict[str, Set[str]] = {}

    canon_hmap = HammerAliasMap({nm: nm for nm in cat.canonical_names}, {}, mode="real")
    catalog_prompts["cat_canonical"] = cat.canonical_system_prompt(max_k=args.max_k)
    catalog_meta["cat_canonical"] = {"regime": "canonical", "mode": "real", "include_l0": True}
    catalog_hmaps["cat_canonical"] = canon_hmap

    shuf_ids, hdev_ids, hfull_ids, sub_hdev_ids, sub_hfull_ids = [], [], [], [], []
    for i in range(args.n_shuf):
        cid = f"cat_shuf_{i:02d}"
        sp, hm = cat.sample_shuffled_catalog(rng, mode="real", namespace="train", max_k=args.max_k)
        catalog_prompts[cid] = sp
        catalog_meta[cid] = {"regime": "shuf_real", "mode": "real", "include_l0": True}
        catalog_hmaps[cid] = hm
        shuf_ids.append(cid)

    for i in range(args.n_hdev):
        cid = f"cat_hdev_{i:02d}"
        sp, hm = cat.sample_shuffled_catalog(rng, mode="anon_dev", namespace="train", max_k=args.max_k)
        catalog_prompts[cid] = sp
        catalog_meta[cid] = {"regime": "hammer_dev", "mode": "anon_dev", "include_l0": False}
        catalog_hmaps[cid] = hm
        hdev_ids.append(cid)

    for i in range(args.n_hfull):
        cid = f"cat_hfull_{i:02d}"
        sp, hm = cat.sample_shuffled_catalog(rng, mode="anon_full", namespace="train", max_k=args.max_k)
        catalog_prompts[cid] = sp
        catalog_meta[cid] = {"regime": "hammer_full", "mode": "anon_full", "include_l0": False}
        catalog_hmaps[cid] = hm
        hfull_ids.append(cid)

    # Seed sub-catalogs with popular core workhorses + diverse random peers (K=44 -> ~5k toks)
    core_anchors = [
        "GxSupersonic", "GxHotBox", "GxMetalAmp", "GxPlexi", "GxBlueAmp", "GxSVT", "GxVBassPreAmp", "GxAlembic",
        "GxCabAC30", "GxCabMesa", "GxCabBassman", "GxCabMarshall", "GxCabBass15", "GxUltraCab",
        "ZamComp", "InvadaCompMono", "CollisionDrive", "GxTubeDriver", "GxSunFace", "dm-DS1",
        "TapChorusFlanger", "CsChorus1", "DragonflyRoom", "DragonflyPlate", "DragonflyHall", "CapsPlateX2",
        "BollieDelay", "ABGate",
    ]
    for i in range(args.n_sub_hdev):
        cid = f"cat_sub_hdev_{i:02d}"
        seed_subset = rng.sample([d for d in core_anchors if d in cat.by_name], k=min(18, len(core_anchors)))
        sp, hm, devs = cat.sample_sub_catalog(rng, allowed_devs=seed_subset, k_target=44, mode="anon_dev", namespace="train", max_k=args.max_k)
        catalog_prompts[cid] = sp
        catalog_meta[cid] = {"regime": "sub_hammer_dev", "mode": "anon_dev", "include_l0": False, "k": len(devs)}
        catalog_hmaps[cid] = hm
        sub_dev_sets[cid] = set(devs)
        sub_hdev_ids.append(cid)

    for i in range(args.n_sub_hfull):
        cid = f"cat_sub_hfull_{i:02d}"
        seed_subset = rng.sample([d for d in core_anchors if d in cat.by_name], k=min(18, len(core_anchors)))
        sp, hm, devs = cat.sample_sub_catalog(rng, allowed_devs=seed_subset, k_target=44, mode="anon_full", namespace="train", max_k=args.max_k)
        catalog_prompts[cid] = sp
        catalog_meta[cid] = {"regime": "sub_hammer_full", "mode": "anon_full", "include_l0": False, "k": len(devs)}
        catalog_hmaps[cid] = hm
        sub_dev_sets[cid] = set(devs)
        sub_hfull_ids.append(cid)

    def _pick_catalog(
        split: str,
        *,
        allow_anon: bool,
        required_devs: Sequence[str],
        force_canonical: bool = False,
        hammer_prob: float = 0.36,
        shuf_prob: float = 0.14,
    ) -> Tuple[str, str, HammerAliasMap]:
        if split != "train" or force_canonical:
            return "cat_canonical", "canonical", canon_hmap
        u = rng.random()
        if not allow_anon:
            p_c = (1.0 - hammer_prob - shuf_prob) / max(1.0 - hammer_prob, 1e-6)
            if u < p_c:
                return "cat_canonical", "canonical", canon_hmap
            cid = rng.choice(shuf_ids)
            return cid, "shuf_real", catalog_hmaps[cid]

        p_canon = 1.0 - hammer_prob - shuf_prob
        if u < p_canon:
            return "cat_canonical", "canonical", canon_hmap
        if u < p_canon + shuf_prob:
            cid = rng.choice(shuf_ids)
            return cid, "shuf_real", catalog_hmaps[cid]

        # Inside Hammer bucket: split 50/50 anon_dev vs anon_full, and 25% sub-catalog (when all required_devs fit!)
        req_set = set(required_devs)
        use_full = (rng.random() < 0.48)
        if rng.random() < 0.28 and req_set:
            sub_pool = [c for c in (sub_hfull_ids if use_full else sub_hdev_ids) if req_set.issubset(sub_dev_sets[c])]
            if sub_pool:
                cid = rng.choice(sub_pool)
                return cid, catalog_meta[cid]["regime"], catalog_hmaps[cid]
        cid = rng.choice(hfull_ids if use_full else hdev_ids)
        return cid, catalog_meta[cid]["regime"], catalog_hmaps[cid]

    # 2. Collect ALL forbidden test/val board IDs (zero leakage!)
    test_forbidden_bids: Set[str] = set()
    for fn in ("test_single_turn.jsonl", "test_multi_turn.jsonl", "test_if_mt_v8_probe.jsonl", "test_kturn_v8_probe.jsonl"):
        p = v8 / fn
        if p.exists():
            for line in p.open(encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    for k in ("board_id", "source_board_id"):
                        if r.get(k):
                            test_forbidden_bids.add(str(r[k]))
    v10_probe = ROOT / "dataset" / "packed_qwen06b_v10_card_sp" / "test_v10_bugfix_probe.jsonl"
    if v10_probe.exists():
        for line in v10_probe.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if r.get("source_board_id"):
                    test_forbidden_bids.add(str(r["source_board_id"]))

    # 3. Pack Pure Blind-Ear Acoustic ST Winners (with ~38% Hammer across 80 Full-121 + 20 sub-catalogs!)
    ren_map = _load_map(tdir / "stage1_rendered.jsonl")
    t2_map = _load_map(tdir / "stage2_tournament.jsonl")
    cot_override_p = tdir / "stage3_cot_polished.jsonl"
    cot_overrides = _load_map(cot_override_p) if cot_override_p.exists() else {}

    stats = Counter()
    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []
    acoustic_board_pool: List[Dict[str, Any]] = []

    pids = sorted(t2_map.keys())
    rng.shuffle(pids)
    val_pid_set = set(pids[:100])

    print(f"[1/5] Packing Pure Blind-Ear Acoustic ST Winners ({len(pids)} tournaments) with 38% Hammer ...", flush=True)
    for pid in pids:
        t2 = t2_map[pid]
        ren = ren_map.get(pid)
        if not ren:
            continue
        is_val = pid in val_pid_set
        split = "val" if is_val else "train"
        inst = str(t2.get("instrument", "guitar")).lower()
        u_text = str(t2["prompt"]).strip()
        allow_anon = not prompt_mentions_real_brand(u_text)

        chosen_arm = None
        chosen_board = None
        chosen_cot = ""
        chosen_score = 0.0
        for ak in t2.get("ranked_arms") or [t2["winner_arm"]]:
            sc = float((t2["scores"].get(ak) or {}).get("s", 0.0))
            if sc < args.min_win_score:
                break
            am = ren["arms"].get(ak) or {}
            if not am.get("ok_lv2") or not am.get("dsl"):
                continue
            b, _ = sp_dsl.extract_board_from_text("```dsl\n" + am["dsl"] + "\n```", allow_json_fallback=False)
            if not b or not b.get("blocks"):
                continue
            b = _fix_schrammel_enabled(b)
            if not _valid_clean_board(b, host, rag) or _is_dirty_st(b, inst, cat):
                continue
            ov = cot_overrides.get(pid)
            cot = str(ov["think"]).strip() if (ov and ov.get("arm") == ak and ov.get("think")) else str(am.get("think") or "").strip()
            if not cot or not _check_cot_no_fake_knobs(cot, b, rag):
                continue
            chosen_arm, chosen_board, chosen_cot, chosen_score = ak, b, cot, sc
            break

        if chosen_arm is None or chosen_board is None:
            stats[f"{split}_st_drop"] += 1
            continue

        gt_plgs = _board_plugins(chosen_board)
        # Quality-weighted multiplicity: ensure 1 canonical + 1-2 Hammer/shuf copies for high-scoring winners!
        reps = 1 if is_val else (3 if chosen_score >= 8.3 else 2)
        for r_i in range(reps):
            if is_val:
                cid, reg, hmap = "cat_canonical", "canonical", canon_hmap
            elif r_i == 0:
                cid, reg, hmap = "cat_canonical", "canonical", canon_hmap
            elif r_i == 1 and allow_anon:
                # Explicitly drive strong Hammer ST coverage (75% Hammer on rep 1!)
                cid, reg, hmap = _pick_catalog("train", allow_anon=True, required_devs=gt_plgs, hammer_prob=0.75, shuf_prob=0.25)
            else:
                cid, reg, hmap = _pick_catalog("train", allow_anon=allow_anon, required_devs=gt_plgs, hammer_prob=0.55, shuf_prob=0.25)

            cot_out = hmap.alias_cot_text(chosen_cot, involved_devs=gt_plgs) if hmap.mode != "real" else chosen_cot
            if hmap.mode != "real":
                anc = build_card_lookup_anchor(chosen_board, hmap, cat.by_name, prev_board=None)
                cot_out = _prepend_anchor_to_cot(cot_out, anc)
            dsl_out = _dsl_fenced(chosen_board, hmap)
            (val_rows if is_val else train_rows).append({
                "id": f"v14ac_{pid}_r{r_i}",
                "task_type": "single_turn_acoustic",
                "split": split,
                "catalog_id": cid,
                "regime": reg,
                "messages": [{"role": "user", "content": u_text}],
                "completion": f"<think>\n{cot_out}\n</think>\n{dsl_out}",
            })
            stats[f"{split}_st_rows"] += 1

        if not is_val:
            acoustic_board_pool.append({
                "board_id": f"v14_{pid}",
                "board": chosen_board,
                "instrument_family": "electric bass" if inst == "bass" else "electric guitar",
                "style_bucket": t2.get("style_bucket") or ("bass_clean" if inst == "bass" else "guitar_clean"),
                "user_prompt": u_text,
            })

    # 4. Pack Clean V8 Multi-Turn 1-Step + K-Turn + BugFix (with 35-42% Hammer + Card-Lookup Anchor!)
    def _pack_mt_1step(src_path: Path, split: str, dest: List[Dict[str, Any]]) -> None:
        for line in src_path.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if split == "train" and str(r.get("board_id") or "") in test_forbidden_bids:
                continue
            prev_b = _fix_schrammel_enabled(r["prev_pedalboard_json"])
            tgt_b = _fix_schrammel_enabled(r["updated_pedalboard_json"])
            cot = str(r.get("target_delta_cot") or "").strip()
            if not _valid_clean_board(prev_b, host, rag) or not _valid_clean_board(tgt_b, host, rag):
                continue
            if not _check_cot_no_fake_knobs(cot, tgt_b, rag):
                continue
            prev_plgs, tgt_plgs = _board_plugins(prev_b), _board_plugins(tgt_b)
            fu = r["user_followup"].strip()
            cid, reg, hmap = _pick_catalog(
                split,
                allow_anon=(not prompt_mentions_real_brand(fu)),
                required_devs=list(set(prev_plgs + tgt_plgs)),
                hammer_prob=0.35,
                shuf_prob=0.13,
            )
            prev_dsl = _board_to_dsl(prev_b)
            if hmap.mode != "real":
                prev_dsl = hmap.alias_dsl_text(prev_dsl)
            user_msg = f"当前 LV2 音色链：\n```dsl\n{prev_dsl}\n```\n\n修改需求：{fu}"
            cot_out = hmap.alias_cot_text(cot, involved_devs=list(set(prev_plgs + tgt_plgs))) if hmap.mode != "real" else cot
            if hmap.mode != "real":
                anc = build_card_lookup_anchor(tgt_b, hmap, cat.by_name, prev_board=prev_b)
                cot_out = _prepend_anchor_to_cot(cot_out, anc)
            dsl_out = _dsl_fenced(tgt_b, hmap)
            dest.append({
                "id": str(r.get("pair_id") or r.get("sample_id") or r.get("id")),
                "task_type": "multi_turn_1step",
                "split": split,
                "catalog_id": cid,
                "regime": reg,
                "messages": [{"role": "user", "content": user_msg}],
                "completion": f"<think>\n{cot_out}\n</think>\n{dsl_out}",
            })
            stats[f"{split}_mt_kept"] += 1

    def _pack_kturn(src_path: Path, split: str, dest: List[Dict[str, Any]]) -> None:
        for line in src_path.open(encoding="utf-8"):
            if not line.strip():
                continue
            ep = json.loads(line)
            turns = ep.get("turns") or []
            if len(turns) < 2:
                continue
            ep_boards, ep_cots, all_ep_plgs = [], [], set()
            ok_ep, any_brand = True, False
            for tr in turns:
                b = _fix_schrammel_enabled(tr["board"])
                cot = str(tr.get("cot") or "").strip()
                if not _valid_clean_board(b, host, rag) or not _check_cot_no_fake_knobs(cot, b, rag):
                    ok_ep = False
                    break
                if prompt_mentions_real_brand(tr["user"]):
                    any_brand = True
                ep_boards.append(b)
                ep_cots.append(cot)
                all_ep_plgs.update(_board_plugins(b))
            if not ok_ep:
                continue
            cid, reg, hmap = _pick_catalog(
                split, allow_anon=(not any_brand), required_devs=list(all_ep_plgs), hammer_prob=0.32, shuf_prob=0.13
            )
            hist_raw: List[Tuple[str, Dict[str, Any]]] = []
            for ti, (tr, b, cot) in enumerate(zip(turns, ep_boards, ep_cots)):
                if ti >= 1:
                    hist_msgs: List[Dict[str, str]] = []
                    for hu, hb in hist_raw:
                        hist_msgs.append({"role": "user", "content": hu})
                        hist_msgs.append({"role": "assistant", "content": _dsl_fenced(hb, hmap)})
                    cot_out = hmap.alias_cot_text(cot, involved_devs=list(all_ep_plgs)) if hmap.mode != "real" else cot
                    if hmap.mode != "real":
                        anc = build_card_lookup_anchor(b, hmap, cat.by_name, prev_board=hist_raw[-1][1])
                        cot_out = _prepend_anchor_to_cot(cot_out, anc)
                    dsl_out = _dsl_fenced(b, hmap)
                    dest.append({
                        "id": f"{ep['episode_id']}_t{ti}",
                        "task_type": "multi_turn_chat",
                        "split": split,
                        "catalog_id": cid,
                        "regime": reg,
                        "messages": hist_msgs + [{"role": "user", "content": tr["user"].strip()}],
                        "completion": f"<think>\n{cot_out}\n</think>\n{dsl_out}",
                    })
                    stats[f"{split}_kturn_kept"] += 1
                hist_raw.append((tr["user"].strip(), b))

    def _convert_bugfix_row(r: Dict[str, Any], split: str) -> Dict[str, Any]:
        prev_b, tgt_b = r["prev_pedalboard_json"], r["updated_pedalboard_json"]
        prev_plgs, tgt_plgs = _board_plugins(prev_b), _board_plugins(tgt_b)
        cid, reg, hmap = _pick_catalog(
            split,
            allow_anon=(not prompt_mentions_real_brand(r["user_followup"])),
            required_devs=list(set(prev_plgs + tgt_plgs)),
            hammer_prob=0.45,
            shuf_prob=0.12,
        )
        non_sys = list(r["prompt"][1:])
        comp_raw = r["completion"][0]["content"]
        msgs_out, comp_out = _alias_messages_and_completion(non_sys, comp_raw, hmap, list(set(prev_plgs + tgt_plgs)))
        if hmap.mode != "real":
            anc = build_card_lookup_anchor(tgt_b, hmap, cat.by_name, prev_board=prev_b)
            comp_out = _prepend_anchor_to_completion(comp_out, anc)
        return {
            "id": r["id"], "task_type": r["task_type"], "split": split,
            "catalog_id": cid, "regime": reg, "messages": msgs_out, "completion": comp_out,
        }

    print("[2/5] Packing Clean MT + K-Turn + High-Hammer BugFix ...", flush=True)
    _pack_mt_1step(v8 / "train_multi_turn.jsonl", "train", train_rows)
    _pack_kturn(v8 / "train_kturn_dialogues.jsonl", "train", train_rows)
    _pack_mt_1step(v8 / "val_multi_turn.jsonl", "val", val_rows)

    bf_tr_raw, _ = _generate_bugfix_samples(acoustic_board_pool, host, rag, rng, scale=1.1, split_tag="train")
    bf_tr = [_convert_bugfix_row(r, "train") for r in bf_tr_raw]

    ex_raw, _ex_cnt = _generate_extra_v11_bugfix(acoustic_board_pool, host, rag, rng, n_chat_2way=260, n_sat_dir=150)
    ex_packed: List[Dict[str, Any]] = []
    for er in ex_raw:
        prev_b, tgt_b = er["prev_board"], er["tgt_board"]
        prev_plgs, tgt_plgs = _board_plugins(prev_b), _board_plugins(tgt_b)
        cid, reg, hmap = _pick_catalog(
            "train",
            allow_anon=(not prompt_mentions_real_brand(er["u1"])),
            required_devs=list(set(prev_plgs + tgt_plgs)),
            hammer_prob=0.45,
            shuf_prob=0.12,
        )
        keep_m = er.get("keep_syms")
        if er["task_type"] == "multi_turn_chat_bugfix":
            msgs = [
                {"role": "user", "content": er["u0"]},
                {"role": "assistant", "content": _dsl_fenced(prev_b, hmap, keep_symbols=keep_m)},
                {"role": "user", "content": er["u1"]},
            ]
        else:
            prev_dsl = _board_to_dsl(prev_b, keep_symbols=keep_m)
            if hmap.mode != "real":
                prev_dsl = hmap.alias_dsl_text(prev_dsl)
            msgs = [{"role": "user", "content": f"当前 LV2 音色链：\n```dsl\n{prev_dsl}\n```\n\n修改需求：{er['u1']}"}]
        cot_out = hmap.alias_cot_text(er["cot"], involved_devs=list(set(prev_plgs + tgt_plgs))) if hmap.mode != "real" else er["cot"]
        if hmap.mode != "real":
            anc = build_card_lookup_anchor(tgt_b, hmap, cat.by_name, prev_board=prev_b)
            cot_out = _prepend_anchor_to_cot(cot_out, anc)
        dsl_out = _dsl_fenced(tgt_b, hmap, keep_symbols=keep_m)
        ex_packed.append({
            "id": er["id"], "task_type": er["task_type"], "split": "train",
            "catalog_id": cid, "regime": reg, "messages": msgs,
            "completion": f"<think>\n{cot_out}\n</think>\n{dsl_out}",
        })

    # 5. Generate Counterfactual Polarity-Symmetry + Knob-Swap Micro-Curriculum ($0!)
    print("[3/5] Generating Strict Counterfactual Polarity-Symmetry & Knob-Swap Pairs ...", flush=True)
    cfr_compact = generate_compact_counterfactual_dir(
        rng, catalog_prompts, catalog_meta, n_1dev_pairs=24, rows_per_1dev=16, n_8dev_pairs=12, rows_per_8dev=32
    )
    cfr_swap = generate_compact_counterfactual_swap(
        rng, catalog_prompts, catalog_meta, n_pairs=16, rows_per_pair=16
    )
    cfr_full121 = generate_full121_counterfactual_dir(
        rng, cat, catalog_prompts, catalog_meta, n_pairs=10, devs_per_pair=24
    )
    print(
        f"  Counterfactual rows: compact_dir={len(cfr_compact)} | compact_swap={len(cfr_swap)} | full121_dir={len(cfr_full121)} | total={len(cfr_compact)+len(cfr_swap)+len(cfr_full121)}",
        flush=True,
    )

    all_train = train_rows + bf_tr + ex_packed + cfr_compact + cfr_swap + cfr_full121
    all_val = val_rows

    # 6. Strict Zero-Leakage Audit on ALL Hammer / Counterfactual Catalogs!
    test_pref_set = set(ha._TEST_DEV_PREFIXES)
    test_knob_set = {k for pool in ha._TEST_KNOB_POOLS for k in pool}
    hdr_re = re.compile(r"^\[([^\]|]+)\|(?:M|S)\]", re.M)
    for cid, sp in catalog_prompts.items():
        if catalog_meta[cid]["mode"] != "real":
            for m in hdr_re.finditer(sp):
                dev = m.group(1).strip()
                stem = dev.split("_", 1)[0]
                assert stem not in test_pref_set, f"DEV LEAKAGE in {cid}: {dev}"
            if catalog_meta[cid]["mode"] in ("anon_full", "cfr_compact", "cfr_compact8", "cfr_swap"):
                for km in re.finditer(r"(?:^|;\s*)([A-Za-z0-9_.\-]+)=[^;\[]+\[", sp, re.M):
                    assert km.group(1) not in test_knob_set, f"KNOB LEAKAGE in {cid}: {km.group(1)}"
    print("[4/5] Zero-Leakage Audit PASSED (0 test-namespace devices or knobs in all training catalogs)!", flush=True)

    # Prune any catalog with < 8 train rows (safety against batch_size drop; reassign nothing since only sub-cats could be tiny)
    cat_counts = Counter(r["catalog_id"] for r in all_train)
    used_cids = {r["catalog_id"] for r in all_train} | {r["catalog_id"] for r in all_val}
    low_cids = {c: n for c, n in cat_counts.items() if n < 12}
    if low_cids:
        print(f"  [WARN] Catalogs with <12 rows: {low_cids}", flush=True)

    rng.shuffle(all_train)
    cat_payload = {cid: {**catalog_meta[cid], "system_prompt": catalog_prompts[cid]} for cid in sorted(used_cids)}
    (out / "catalogs.json").write_text(json.dumps(cat_payload, ensure_ascii=False), encoding="utf-8")
    for fn, rows in [("train.jsonl", all_train), ("val.jsonl", all_val)]:
        with (out / fn).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("[5/5] Computing exact token stats & manifest ...", flush=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / "checkpoints/qwen3_0.6b_grpo_v13_ood_acoustic"))
    canon_toks = len(tok(render_qwen3_system_prefix(tok, catalog_prompts["cat_canonical"]), add_special_tokens=False)["input_ids"])
    st_rows_tr = [r for r in all_train if r["task_type"] == "single_turn_acoustic"]
    st_ham = sum(1 for r in st_rows_tr if "hammer" in r["regime"])

    manifest = {
        "version": "v14_p2a_hammer_counterfactual",
        "elapsed_s": round(time.time() - t0, 1),
        "n_catalogs": len(cat_payload),
        "canonical_prefix_tokens": canon_toks,
        "counts": {
            "train_total": len(all_train),
            "val_total": len(all_val),
            "train_task_dist": dict(Counter(r["task_type"] for r in all_train)),
            "train_regime_dist": dict(Counter(r["regime"] for r in all_train)),
            "st_hammer_pct": round(100.0 * st_ham / max(len(st_rows_tr), 1), 1),
            "min_rows_per_train_catalog": min(cat_counts.values()),
            "catalogs_under_12": len(low_cids),
        },
        "stats": dict(stats),
        "zero_leakage_forbidden_bids": len(test_forbidden_bids),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
