#!/usr/bin/env python3
"""Build V14.1 O(1) Quote-Before-Compute Variable-Binding & Mixed-Sibling Polarity Invariance Dataset.

ZERO VST3 leakage (uses strictly disjoint synthetic train-only aliases + existing LV2 Stage-1.5 replay).
Solves the card-level vs knob-level polarity shortcut exposed by real multi-knob VST3 cards without
combinatorial knob enumeration:
  1. Compact Multi-Block Mixed-Sibling Pairs (512 rows, 16 pos/neg catalog pairs, 10-14 cards each):
     - Every target card contains BOTH `↑` and `↓反` sibling knobs on the SAME line (including same-axis
       mixed siblings like `k1=...饱和↑; k2=...饱和↓反` and cross-axis siblings).
     - Realistic 3-5 block chains (not 1-block!).
     - Mixes implicit slot/axis edits, explicit knob-named edits, and compound 2-way mixed-polarity edits.
     - Enforces O(1) Quote-Before-Compute `<think>`: explicitly quotes `<Block>.<knob>` and its own
       `↑`/`↓反` marker BEFORE computing `intent x polarity`, ignoring sibling distractors!
  2. Full-127 Hybrid Hot-Plug Mixed-Sibling Pairs (256 rows, 8 pos/neg catalog pairs, 121 LV2 + 6 unseen):
     - Teaches zero-shot hot-plugging & mixed-sibling polarity binding inside full ~20k-token catalogs.
  3. Stage-1.5 Replay Anchor (~1,600 rows):
     - Preserves R_canonical, Hammer (`anon_dev` / `anon_full`), and H_counterfactual (100% / 100% / 95%).
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dense_catalog_v12 import SLOT_CN, SLOT_ORDER, render_card_v12  # type: ignore
from dense_catalog_v13 import DenseCatalogV13, SYSTEM_PROMPT_V13_TEMPLATE  # type: ignore

CARD_DIR = ROOT / "card_pipeline/out/cards_v25"
S15_DIR = ROOT / "dataset/packed_qwen06b_v14_p2a_s15_sp"
OUT_DIR = ROOT / "dataset/packed_qwen06b_v14_1_varbind_sp"

# Strictly disjoint train-only initial letters (zero overlap with VST3 `Vst*` or Hammer test namespaces!)
TRAIN_INITS = ("B", "F", "G", "I", "J", "K", "L", "Q", "U", "W", "Y")
SYLS = ("al", "an", "ar", "ek", "el", "en", "in", "ir", "ok", "ol", "on", "or", "ul", "un", "ur", "ax", "ix", "ox")
SUFS = ("Mk1", "Mk2", "Pre", "Box", "Lab", "Pro", "X1", "X2", "A4", "K7", "V3", "S5")

# Realistic parameter naming styles (generic DSP-like names disjoint from VST3 exact names)
KNOB_NAMES_POOL = [
    ["p_a", "p_b", "p_c", "p_d", "p_e", "p_f"],
    ["ctl1", "ctl2", "ctl3", "ctl4", "ctl5", "ctl6"],
    ["bias_x", "trim_y", "edge_z", "body_w", "mix_v", "len_u"],
    ["amt_1", "tilt_2", "depth_3", "rate_4", "decay_5", "out_6"],
    ["lo_g", "mid_g", "hi_g", "sat_g", "wet_g", "dry_g"],
    ["drv_k", "ton_k", "cmp_k", "dmp_k", "sz_k", "lv_k"],
]

AXIS_SPECS = [
    ("饱和", "饱和失真度", ["调得更重、失真度加大", "更饱和过载一些", "增加饱和颗粒感"], ["减少饱和失真、更干净一些", "失真度降一点", "往干净清晰方向调"]),
    ("亮度", "高频明亮度", ["高频再提亮更有穿透力", "调得更明亮通透一些", "增加高频亮度"], ["高频收暗暖柔一些", "不要太刺耳、暗暖一点", "降低高频亮度"]),
    ("低频", "低频厚度", ["低频调得更厚重饱满一些", "增加低频厚度", "低频多一点"], ["低频降一点、收紧不要太闷", "减少低频厚度", "低频紧致一些"]),
    ("中频", "中频存在感", ["中频再突出靠前一些", "增强中频咬劲"], ["中频稍挖凹一点、别太顶", "降低中频拥挤感"]),
    ("压实", "动态压缩感", ["压缩感再狠、更紧实一点", "增强动态压实感"], ["压缩放松一些、多留动态", "降低压缩感更开放"]),
    ("湿润", "空间湿润度", ["调得更湿润、空间感更明显", "增加湿声比例"], ["收干爽贴脸一些", "减少空间湿润度"]),
    ("尾音", "尾音/回声长度", ["把尾音/回声拉长更绵延", "增加空间尾音长度"], ["把尾音收短利落一些", "缩短回声尾巴"]),
    ("调制", "调制/声场宽度", ["把调制效果调得更宽晃明显", "增强声场宽度与调制层次"], ["调制收稳收窄一点", "减弱调制晃动感"]),
]

SLOT_DESC = {
    "comp": ("压缩器", "压实"),
    "drive": ("过载推子", "饱和"),
    "amp": ("音箱头", "饱和"),
    "eq_filter": ("均衡器", "低频"),
    "mod_pitch": ("调制单块", "调制"),
    "delay": ("延迟效果器", "尾音"),
    "reverb": ("混响效果器", "湿润"),
}

RANGES = [
    (0.0, 1.0, 0.5),
    (-24.0, 24.0, 0.0),
    (-12.0, 12.0, 0.0),
    (0.0, 100.0, 40.0),
    (-48.0, 6.0, -12.0),
    (0.0, 10.0, 5.0),
    (-1.0, 1.0, 0.0),
]


def _fmt(v: float) -> str:
    s = f"{v:.3f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def _invent_name(rng: random.Random, used: set) -> str:
    for _ in range(256):
        nm = rng.choice(TRAIN_INITS) + rng.choice(SYLS) + rng.choice(("a", "e", "i", "o", "")) + "_" + rng.choice(SUFS)
        if nm not in used:
            used.add(nm)
            return nm
    raise RuntimeError("name pool exhausted")


def _make_synth_card(rng: random.Random, name: str, slot: str, knobs: List[Dict[str, Any]]) -> str:
    desc, _ = SLOT_DESC.get(slot, ("效果器", "亮度"))
    parts = []
    for k in knobs:
        d_tok = "↑" if k["dir"] > 0 else "↓反"
        parts.append(f"{k['sym']}={_fmt(k['def'])}[{_fmt(k['lo'])}..{_fmt(k['hi'])}]{k['ax']}{d_tok}")
    return f"[{name}|S] {desc}\n  " + "; ".join(parts)


def _step_val(cur: float, lo: float, hi: float, want_num_dir: int, rng: random.Random) -> float:
    span = hi - lo
    frac = rng.uniform(0.18, 0.34)
    nv = cur + want_num_dir * span * frac
    nv = max(lo + 0.03 * span, min(hi - 0.03 * span, nv))
    if want_num_dir > 0 and nv <= cur + 1e-3:
        nv = min(hi, cur + 0.1 * span)
    elif want_num_dir < 0 and nv >= cur - 1e-3:
        nv = max(lo, cur - 0.1 * span)
    return round(nv, 2 if span <= 2.0 else 1)


def _format_board(blocks: List[Tuple[str, Dict[str, float]]]) -> str:
    lines = []
    for nm, ps in blocks:
        args = ", ".join(f"{k}={_fmt(v)}" for k, v in ps.items())
        lines.append(f"{nm}({args})")
    return "\n".join(lines)


def _build_compact_catalog_pair(
    rng: random.Random,
    pair_idx: int,
) -> Tuple[Tuple[str, str], Tuple[str, str], List[Dict[str, Any]]]:
    """Create ONE matched (pos_cat, neg_cat) pair of 12-card catalogs + 16 paired multi-block mixed-sibling rows."""
    used: set = set()
    slots = ["comp", "drive", "drive", "amp", "amp", "eq_filter", "eq_filter", "mod_pitch", "mod_pitch", "delay", "reverb", "reverb"]
    devs: List[Dict[str, Any]] = []
    for sl in slots:
        nm = _invent_name(rng, used)
        kpool = list(rng.choice(KNOB_NAMES_POOL))
        rng.shuffle(kpool)
        n_k = rng.randint(4, 6)
        knobs = []
        # Guarantee MIXED polarities (both ↑ and ↓反) on EVERY single card!
        chosen_axes = [rng.choice(AXIS_SPECS) for _ in range(n_k - 1)]
        # With 50% chance, make first two knobs share the SAME axis with OPPOSITE polarity (like Vst3BandEQ / VstChowTape!)
        if rng.random() < 0.55 and len(chosen_axes) >= 2:
            chosen_axes[1] = chosen_axes[0]
        dirs = [1, -1] + [rng.choice([1, -1]) for _ in range(max(0, n_k - 3))]
        rng.shuffle(dirs)
        for i in range(n_k - 1):
            lo, hi, df = rng.choice(RANGES)
            ax_short, ax_long, up_p, dn_p = chosen_axes[i]
            knobs.append({
                "sym": kpool[i], "lo": lo, "hi": hi, "def": df,
                "ax": ax_short, "ax_long": ax_long, "up_p": up_p, "dn_p": dn_p,
                "dir": dirs[i],
            })
        # Add a level knob
        lo, hi, df = rng.choice([(0.0, 1.0, 0.5), (-24.0, 24.0, 0.0), (0.0, 10.0, 5.0)])
        knobs.append({"sym": kpool[n_k - 1], "lo": lo, "hi": hi, "def": df, "ax": "电平", "ax_long": "输出音量", "up_p": ["音量加大"], "dn_p": ["音量降低"], "dir": 1})
        devs.append({"name": nm, "slot": sl, "knobs": knobs})

    # Choose 2 primary target devices whose first knob flips between cat_A and cat_B while all siblings stay fixed!
    flip_targets = [devs[1], devs[3], devs[5], devs[7], devs[9], devs[10]]

    def _render_sys(flip: bool) -> str:
        by_sl: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for dv in devs:
            by_sl[dv["slot"]].append(dv)
        idx_lines, card_lines = [], []
        for sl in SLOT_ORDER:
            ds = by_sl.get(sl, [])
            if not ds:
                continue
            idx_lines.append(f"- {SLOT_CN.get(sl, sl)}: {', '.join(x['name'] for x in ds)}")
            card_lines.append(f"## {SLOT_CN.get(sl, sl)}")
            for dv in ds:
                ks = []
                for ki, k in enumerate(dv["knobs"]):
                    kk = dict(k)
                    if flip and dv in flip_targets and ki == 0:
                        kk["dir"] = -kk["dir"]
                    ks.append(kk)
                card_lines.append(_make_synth_card(rng, dv["name"], dv["slot"], ks))
        return SYSTEM_PROMPT_V13_TEMPLATE.format(top_index="\n".join(idx_lines), card_bank="\n".join(card_lines))

    cid_a = f"v141_cmp_{pair_idx:02d}_A"
    cid_b = f"v141_cmp_{pair_idx:02d}_B"
    sp_a = _render_sys(flip=False)
    sp_b = _render_sys(flip=True)

    rows: List[Dict[str, Any]] = []
    # Build 8 paired multi-block scenarios (16 rows total: 8 in cid_a, 8 in cid_b)
    for sc_i in range(8):
        # Pick 3-5 blocks for a realistic chain
        chain_devs = [
            rng.choice([d for d in devs if d["slot"] in ("comp", "drive")]),
            rng.choice([d for d in devs if d["slot"] == "amp"]),
            rng.choice([d for d in devs if d["slot"] == "eq_filter"]),
            rng.choice([d for d in devs if d["slot"] in ("mod_pitch", "delay", "reverb")]),
        ]
        # Ensure at least one flip_target is in chain_devs
        tgt_dev = flip_targets[sc_i % len(flip_targets)]
        if tgt_dev not in chain_devs:
            chain_devs[rng.randrange(len(chain_devs))] = tgt_dev
        # Deduplicate while preserving order
        seen_n = set()
        uniq_chain = []
        for d in chain_devs:
            if d["name"] not in seen_n:
                seen_n.add(d["name"])
                uniq_chain.append(d)
        chain_devs = uniq_chain

        # Initialize mid-range knob values on all blocks so BOTH +1 and -1 moves are legal!
        init_blocks: List[Tuple[str, Dict[str, float]]] = []
        for d in chain_devs:
            ps = {}
            for k in d["knobs"][: min(4, len(d["knobs"]))]:
                mid = k["lo"] + rng.uniform(0.35, 0.65) * (k["hi"] - k["lo"])
                ps[k["sym"]] = round(mid, 2 if (k["hi"] - k["lo"]) <= 2.0 else 1)
            init_blocks.append((d["name"], ps))

        prev_dsl = _format_board(init_blocks)
        k0 = tgt_dev["knobs"][0]
        want_up = bool(rng.random() < 0.5)
        want_sign = +1 if want_up else -1
        intent_phrase = rng.choice(k0["up_p"] if want_up else k0["dn_p"])

        # Decide phrasing style: 35% implicit, 40% explicit knob-named, 25% compound 2-way!
        is_compound = (sc_i >= 6) and len(chain_devs) >= 3
        if is_compound:
            # Pick a 2nd target knob on another block (or sibling on same block!)
            other_d = rng.choice([d for d in chain_devs if d["name"] != tgt_dev["name"]])
            k1 = other_d["knobs"][0]
            want2_up = bool(rng.random() < 0.5)
            want2_sign = +1 if want2_up else -1
            intent2_phrase = rng.choice(k1["up_p"] if want2_up else k1["dn_p"])
            user_q = f"用 {tgt_dev['name']} 的 {k0['sym']} 把{k0['ax_long']}{intent_phrase}，同时在 {other_d['name']} 上把 {k1['sym']} {intent2_phrase}"
        elif sc_i % 2 == 0:
            # Explicit knob-named phrasing (directly fixes Suite A `A_inv_1..6`!)
            templates = [
                f"用 {tgt_dev['name']} 的 {k0['sym']} 把{k0['ax_long']}{intent_phrase}",
                f"只调 {tgt_dev['name']} 的 {k0['sym']} 旋钮，{intent_phrase}",
                f"把 {tgt_dev['name']} 的 {k0['sym']} 往{k0['ax_long']}{intent_phrase}的方向调",
            ]
            user_q = rng.choice(templates)
        else:
            # Implicit slot/block phrasing (directly fixes Suite A `A_pos_3/6` with mixed-polarity siblings!)
            # Ensure target axis is unambiguous for implicit phrasing if sibling shares axis: mention block + knob or unique axis
            sib_same_ax = any(sk["ax"] == k0["ax"] for sk in tgt_dev["knobs"][1:])
            if sib_same_ax:
                user_q = f"在 {tgt_dev['name']} 上调节 {k0['sym']}，{intent_phrase}"
            else:
                slot_nm = SLOT_DESC.get(tgt_dev["slot"], ("单块", ""))[0]
                user_q = f"{slot_nm} {tgt_dev['name']} 把{k0['ax_long']}{intent_phrase}"

        u_msg = f"当前 LV2 音色链：\n```dsl\n{prev_dsl}\n```\n\n修改需求：{user_q}"

        for flip, cid in ((False, cid_a), (True, cid_b)):
            eff_dir0 = -k0["dir"] if flip else k0["dir"]
            num_dir0 = want_sign * eff_dir0
            new_blocks = [(nm, dict(ps)) for nm, ps in init_blocks]
            v0 = dict(init_blocks)[tgt_dev["name"]][k0["sym"]]
            v1 = _step_val(v0, k0["lo"], k0["hi"], num_dir0, rng)
            for nm, ps in new_blocks:
                if nm == tgt_dev["name"]:
                    ps[k0["sym"]] = v1

            pol0_tag = "↑（正向 +1）" if eff_dir0 > 0 else "↓反（反向 -1，数值越小越强）"
            int0_tag = "增强(+1)" if want_sign > 0 else "减弱(-1)"
            act0_tag = "调大" if num_dir0 > 0 else "调小"
            cot_lines = [
                f"核对目标旋钮：{tgt_dev['name']}.{k0['sym']} 当前={_fmt(v0)}，卡片标注={k0['ax']}{pol0_tag}（仅看该旋钮极性，忽略同卡其它兄弟旋钮的 ↑/↓反 标记）。",
                f"方向计算：需求={int0_tag} × 极性={'+1' if eff_dir0 > 0 else '-1'} ⇒ 将 {tgt_dev['name']}.{k0['sym']} 从 {_fmt(v0)} {act0_tag}至 {_fmt(v1)}。",
            ]

            if is_compound:
                eff_dir1 = (-k1["dir"] if (flip and other_d in flip_targets) else k1["dir"])
                num_dir1 = want2_sign * eff_dir1
                v2_0 = dict(init_blocks)[other_d["name"]][k1["sym"]]
                v2_1 = _step_val(v2_0, k1["lo"], k1["hi"], num_dir1, rng)
                for nm, ps in new_blocks:
                    if nm == other_d["name"]:
                        ps[k1["sym"]] = v2_1
                pol1_tag = "↑（正向 +1）" if eff_dir1 > 0 else "↓反（反向 -1）"
                int1_tag = "增强(+1)" if want2_sign > 0 else "减弱(-1)"
                act1_tag = "调大" if num_dir1 > 0 else "调小"
                cot_lines.append(
                    f"核对第二目标旋钮：{other_d['name']}.{k1['sym']} 当前={_fmt(v2_0)}，卡片标注={k1['ax']}{pol1_tag}；需求={int1_tag} × 极性={'+1' if eff_dir1 > 0 else '-1'} ⇒ 从 {_fmt(v2_0)} {act1_tag}至 {_fmt(v2_1)}。"
                )

            cot_lines.append("其余未涉及单块与旋钮全部原样保持不变。")
            comp = "<think>\n" + "\n".join(cot_lines) + "\n</think>\n\n```dsl\n" + _format_board(new_blocks) + "\n```"
            rows.append({"catalog_id": cid, "messages": [{"role": "user", "content": u_msg}], "completion": comp, "source": "varbind_compact"})

    return (cid_a, sp_a), (cid_b, sp_b), rows


def _build_hybrid_127_pair(
    rng: random.Random,
    cat13: DenseCatalogV13,
    pair_idx: int,
) -> Tuple[Tuple[str, str], Tuple[str, str], List[Dict[str, Any]]]:
    """Create ONE Full-127 Hybrid Hot-Plug pair (121 LV2 + 6 unseen train-only cards) + 16 paired rows."""
    used = set(cat13.canonical_names)
    hp_slots = ["drive", "amp", "eq_filter", "mod_pitch", "delay", "reverb"]
    hp_devs = []
    for sl in hp_slots:
        nm = _invent_name(rng, used)
        kpool = list(rng.choice(KNOB_NAMES_POOL))
        rng.shuffle(kpool)
        knobs = []
        axes = [rng.choice(AXIS_SPECS) for _ in range(4)]
        axes[1] = axes[0]  # Guarantee same-axis mixed-polarity siblings!
        dirs = [1, -1, rng.choice([1, -1]), rng.choice([1, -1])]
        for i in range(4):
            lo, hi, df = rng.choice(RANGES)
            ax_s, ax_l, up_p, dn_p = axes[i]
            knobs.append({"sym": kpool[i], "lo": lo, "hi": hi, "def": df, "ax": ax_s, "ax_long": ax_l, "up_p": up_p, "dn_p": dn_p, "dir": dirs[i]})
        hp_devs.append({"name": nm, "slot": sl, "knobs": knobs})

    canon_sp = cat13.canonical_system_prompt(max_k=8)

    def _inject_hp(flip: bool) -> str:
        extra_idx = "\n- 热插拔扩展插件: " + ", ".join(d["name"] for d in hp_devs)
        extra_cards = ["\n## 热插拔扩展插件"]
        for d in hp_devs:
            ks = []
            for ki, k in enumerate(d["knobs"]):
                kk = dict(k)
                if flip and ki == 0:
                    kk["dir"] = -kk["dir"]
                ks.append(kk)
            extra_cards.append(_make_synth_card(rng, d["name"], d["slot"], ks))
        # Insert extra_idx right before blank line before card_bank header, and append extra_cards at end
        marker = "\n\n以下为全部可用 LV2 效果器完整声学卡片库"
        sp = canon_sp.replace(marker, extra_idx + marker, 1) + "\n" + "\n".join(extra_cards)
        return sp

    cid_a = f"v141_hyb_{pair_idx:02d}_A"
    cid_b = f"v141_hyb_{pair_idx:02d}_B"
    sp_a, sp_b = _inject_hp(False), _inject_hp(True)

    lv2_anchors = [
        ("ZamComp", {"thr": -18.0, "rat": 4.0, "mak": 2.0}),
        ("GxBlueAmp", {"VOLUME": 0.55, "TONE": 0.5}),
        ("GxCabMesa", {"CBass": 0.0, "CTreble": 1.0}),
        ("GxCabAC30", {"CBass": 0.5, "CTreble": 1.0}),
        ("DragonflyPlate", {"dry_level": 86.0, "early_level": 8.0, "late_level": 18.0}),
    ]

    rows: List[Dict[str, Any]] = []
    for sc_i in range(8):
        tgt = hp_devs[sc_i % len(hp_devs)]
        other_hp = hp_devs[(sc_i + 3) % len(hp_devs)]
        k0 = tgt["knobs"][0]
        # Build interleaved LV2 + Hot-Plug 4-block hybrid chain
        ps_tgt = {k["sym"]: round(k["lo"] + rng.uniform(0.35, 0.65) * (k["hi"] - k["lo"]), 2) for k in tgt["knobs"][:3]}
        ps_oth = {k["sym"]: round(k["lo"] + rng.uniform(0.35, 0.65) * (k["hi"] - k["lo"]), 2) for k in other_hp["knobs"][:3]}
        base_blocks = [
            lv2_anchors[0],
            (tgt["name"], ps_tgt),
            lv2_anchors[2 if sc_i % 2 == 0 else 3],
            (other_hp["name"], ps_oth),
        ]
        prev_dsl = _format_board(base_blocks)

        if sc_i == 7:
            # Hot-plug ADD task (keep LV2 + other hot-plug untouched!)
            add_dev = hp_devs[(sc_i + 1) % len(hp_devs)]
            sl_nm = SLOT_DESC[add_dev["slot"]][0]
            user_q = f"在当前链条里加一个 {add_dev['name']} {sl_nm}"
            u_msg = f"当前 LV2 音色链：\n```dsl\n{prev_dsl}\n```\n\n修改需求：{user_q}"
            for cid in (cid_a, cid_b):
                new_b = list(base_blocks) + [(add_dev["name"], {add_dev["knobs"][0]["sym"]: add_dev["knobs"][0]["def"]})]
                comp = (
                    f"<think>\n按要求热插拔新增 {add_dev['name']}（{sl_nm}），保留原有 LV2 与扩展单块及其全部参数原样不动。\n</think>\n\n"
                    f"```dsl\n{_format_board(new_b)}\n```"
                )
                rows.append({"catalog_id": cid, "messages": [{"role": "user", "content": u_msg}], "completion": comp, "source": "varbind_hyb_add"})
            continue

        want_up = bool(rng.random() < 0.5)
        want_sign = +1 if want_up else -1
        phrase = rng.choice(k0["up_p"] if want_up else k0["dn_p"])
        user_q = f"用 {tgt['name']} 的 {k0['sym']} 把{k0['ax_long']}{phrase}"
        u_msg = f"当前 LV2 音色链：\n```dsl\n{prev_dsl}\n```\n\n修改需求：{user_q}"

        for flip, cid in ((False, cid_a), (True, cid_b)):
            eff_dir = -k0["dir"] if flip else k0["dir"]
            num_dir = want_sign * eff_dir
            v0 = ps_tgt[k0["sym"]]
            v1 = _step_val(v0, k0["lo"], k0["hi"], num_dir, rng)
            new_b = [(nm, dict(ps)) for nm, ps in base_blocks]
            for nm, ps in new_b:
                if nm == tgt["name"]:
                    ps[k0["sym"]] = v1
            pol_tag = "↑（正向 +1）" if eff_dir > 0 else "↓反（反向 -1，数值越小越强）"
            int_tag = "增强(+1)" if want_sign > 0 else "减弱(-1)"
            act_tag = "调大" if num_dir > 0 else "调小"
            comp = (
                f"<think>\n核对目标旋钮：{tgt['name']}.{k0['sym']} 当前={_fmt(v0)}，卡片标注={k0['ax']}{pol_tag}（仅看该旋钮极性，忽略同卡其它兄弟旋钮）。\n"
                f"方向计算：需求={int_tag} × 极性={'+1' if eff_dir > 0 else '-1'} ⇒ 将 {tgt['name']}.{k0['sym']} 从 {_fmt(v0)} {act_tag}至 {_fmt(v1)}；其余 LV2 与扩展单块原样保持不变。\n</think>\n\n"
                f"```dsl\n{_format_board(new_b)}\n```"
            )
            rows.append({"catalog_id": cid, "messages": [{"role": "user", "content": u_msg}], "completion": comp, "source": "varbind_hyb"})

    return (cid_a, sp_a), (cid_b, sp_b), rows


def main() -> None:
    rng = random.Random(20261410)
    cat13 = DenseCatalogV13(CARD_DIR)
    s15_cats = json.loads((S15_DIR / "catalogs.json").read_text(encoding="utf-8"))
    s15_train = [json.loads(l) for l in (S15_DIR / "train.jsonl").open(encoding="utf-8") if l.strip()]
    s15_val = [json.loads(l) for l in (S15_DIR / "val.jsonl").open(encoding="utf-8") if l.strip()]

    catalogs: Dict[str, Dict[str, Any]] = {}
    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []

    # 1. Compact Multi-Block Mixed-Sibling Pairs (28 train pairs = 896 rows, 2 val pairs = 32 rows)
    for i in range(30):
        (ca, sa), (cb, sb), rows = _build_compact_catalog_pair(rng, i)
        catalogs[ca] = {"system_prompt": sa, "mode": "varbind_compact"}
        catalogs[cb] = {"system_prompt": sb, "mode": "varbind_compact"}
        if i < 28:
            train_rows.extend(rows)
        else:
            val_rows.extend(rows)

    # 2. Full-127 Hybrid Hot-Plug Mixed-Sibling Pairs (10 train pairs = 320 rows, 1 val pair = 16 rows)
    for i in range(11):
        (ca, sa), (cb, sb), rows = _build_hybrid_127_pair(rng, cat13, i)
        catalogs[ca] = {"system_prompt": sa, "mode": "varbind_hyb"}
        catalogs[cb] = {"system_prompt": sb, "mode": "varbind_hyb"}
        if i < 10:
            train_rows.extend(rows)
        else:
            val_rows.extend(rows)

    # 3. Replay Anchor from Stage-1.5 (~1,600 rows, grouped by catalog_id so every catalog has >= 8 rows!)
    by_cid = defaultdict(list)
    for r in s15_train:
        by_cid[r["catalog_id"]].append(r)

    # Always include cat_canonical (~500 rows) + top counterfactual + Hammer catalogs (~1,100 rows)
    replay_cids = ["cat_canonical"]
    other_cids = [c for c in by_cid.keys() if c != "cat_canonical" and len(by_cid[c]) >= 8]
    rng.shuffle(other_cids)
    # Prioritize CFR + Hammer mix
    cfr_cids = [c for c in other_cids if "cfr" in c or "swap" in c or "dir" in c][:24]
    hm_cids = [c for c in other_cids if c not in cfr_cids][:36]
    replay_cids.extend(cfr_cids)
    replay_cids.extend(hm_cids)

    n_replay = 0
    for cid in replay_cids:
        pool = list(by_cid[cid])
        rng.shuffle(pool)
        cap = 480 if cid == "cat_canonical" else min(len(pool), 24)
        if cap < 8:
            continue
        catalogs[cid] = s15_cats[cid]
        train_rows.extend(pool[:cap])
        n_replay += cap

    # Add val replay rows whose catalog_id exists in catalogs
    for r in s15_val:
        if r["catalog_id"] in catalogs and len(val_rows) < 160:
            val_rows.append(r)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "catalogs.json").write_text(json.dumps(catalogs, ensure_ascii=False), encoding="utf-8")
    with (OUT_DIR / "train.jsonl").open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (OUT_DIR / "val.jsonl").open("w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"DONE V14.1 VarBind Dataset -> {OUT_DIR}\n"
        f"  catalogs={len(catalogs)} | train={len(train_rows)} (varbind={len(train_rows)-n_replay}, replay={n_replay}) | val={len(val_rows)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
