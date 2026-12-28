#!/usr/bin/env python3
"""Build Surgical V14.2 Clean SFT Pack (for initializing from V14.1_VarBind!).

Root-cause fix from V14.2 iter-1 / rev2 forensic audit:
  1. ZERO noisy synthetic Jacobian CoTs in SFT (Perceptual-Jacobian Manifold GT + LLM-as-User
     belongs purely in Online Multi-Turn GRPO RL where real LV2 Auraloss evaluates the model's
     own natural rollouts without teaching a `volume`-shortcut template!).
  2. ZERO knob scrambling on ST (`mode="anon_dev"` ONLY, `style="realistic_v142"` CamelCase
     names — zero `Orbit_*`, zero `_A1`/`_Mk1` underscores, zero cross-amp `BadP` pollution!).
  3. Preserves 100% of V14.1_VarBind's surgical editing & 59.4% Blind-Ear acoustic quality while:
       - Block 1 (420 rows): Pure-Acoustic ST (`v13` winners) w/ `realistic_v142` `anon_dev`
         (variable catalog 72..121) -> kills `Orbit_*` & loops, teaches strict verbatim copy.
       - Block 2 (200 rows): Canonical Clean-121 ST anchors (`v13` winners).
       - Block 3 (360 rows): Gold real `v8` Multi-Turn (220 compound-prioritized + 140 surgical,
         50% `anon_dev` / 50% canonical, 100% authentic `v8` CoT!).
       - Block 4 (640 rows): Upgraded Quote-Before-Compute Paired-Flip (`cid_a` vs `cid_b`)
         Mixed-Sibling & Full-127 Hot-Plug Polarity Binding using `realistic_v142` CamelCase names
         (ZERO `_Mk1` underscores!) + generic DSP knob vocabulary + BOTH implicit natural
         guitarist queries (no knob name mentioned!) AND explicit/compound 2-way mixed-polarity!
  4. Also writes the exact paired `w/o CoT` pack (`packed_qwen06b_v14_2_surgical_nocot_sp`)
     for same-base Ablation A!
"""
from __future__ import annotations

import json
import random
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import sp_dsl  # type: ignore
from build_v12_full121_sft import _alias_messages_and_completion, _dsl_fenced  # type: ignore
from build_v14_1_varbind_sft import AXIS_SPECS, RANGES, SLOT_DESC, _fmt, _format_board, _make_synth_card, _step_val  # type: ignore
from dense_catalog_v12 import SLOT_CN, SLOT_ORDER  # type: ignore
from dense_catalog_v13 import DenseCatalogV13, SYSTEM_PROMPT_V13_TEMPLATE  # type: ignore
from hammer_alias import _sample_realistic_dev_alias, prompt_mentions_real_brand  # type: ignore

CARD_DIR = ROOT / "card_pipeline/out/cards_v25"
TOURN_DIR = ROOT / "dataset/v13_acoustic_tournament"
V8_DIR = ROOT / "dataset/v8_multiturn_sp_dsl"
OUT_SFT_DIR = ROOT / "dataset/packed_qwen06b_v14_2_surgical_sp"
OUT_NOCOT_DIR = ROOT / "dataset/packed_qwen06b_v14_2_surgical_nocot_sp"

# Generic audio-engineering knob vocab (strictly disjoint from any commercial NDSP bundle,
# while covering realistic DSP terms whose English surface form can carry opposite semantic priors!)
DSP_KNOB_POOLS = [
    ["gain", "tone", "cut_f", "bass", "mid", "lvl"],
    ["drive", "bright", "damp", "low_g", "hi_g", "out"],
    ["comp", "dry_lv", "blend", "atk", "rel", "makeup"],
    ["thr_db", "ratio", "knee", "hp_hz", "lp_hz", "trim"],
    ["mix", "decay", "predly", "hi_cut", "lo_cut", "size"],
    ["time", "fbk", "mod", "width", "mic_pos", "dist"],
    ["bias_x", "trim_y", "edge_z", "body_w", "wet_v", "len_u"],
    ["ctl1", "ctl2", "ctl3", "ctl4", "ctl5", "ctl6"],
]


def _is_valid_board(b: Optional[Dict[str, Any]], valid_names: Set[str]) -> bool:
    if not isinstance(b, dict):
        return False
    blks = b.get("blocks")
    if not blks or not isinstance(blks, list):
        return False
    return all(isinstance(x, dict) and str(x.get("plugin", "")).strip() in valid_names for x in blks)


def _build_qbc_compact_pair(
    rng: random.Random,
    pair_idx: int,
) -> Tuple[Tuple[str, str], Tuple[str, str], List[Dict[str, Any]]]:
    """Paired (pos_cat, neg_cat) 12-card catalogs with realistic CamelCase names (ZERO underscores!),
    mixed ↑/↓反 sibling knobs, and implicit + explicit + compound 2-way Quote-Before-Compute rows."""
    used: Set[str] = set()
    slots = ["comp", "drive", "drive", "amp", "amp", "eq_filter", "eq_filter", "mod_pitch", "mod_pitch", "delay", "reverb", "reverb"]
    devs: List[Dict[str, Any]] = []
    for sl in slots:
        nm = _sample_realistic_dev_alias(rng, used)
        kpool = list(rng.choice(DSP_KNOB_POOLS))
        rng.shuffle(kpool)
        n_k = rng.randint(4, 6)
        chosen_axes = [rng.choice(AXIS_SPECS) for _ in range(n_k - 1)]
        if rng.random() < 0.45 and len(chosen_axes) >= 2:
            chosen_axes[1] = chosen_axes[0]
        dirs = [1, -1] + [rng.choice([1, -1]) for _ in range(max(0, n_k - 3))]
        rng.shuffle(dirs)
        knobs = []
        for i in range(n_k - 1):
            lo, hi, df = rng.choice(RANGES)
            ax_short, ax_long, up_p, dn_p = chosen_axes[i]
            knobs.append({
                "sym": kpool[i], "lo": lo, "hi": hi, "def": df,
                "ax": ax_short, "ax_long": ax_long, "up_p": up_p, "dn_p": dn_p,
                "dir": dirs[i],
            })
        lo, hi, df = rng.choice([(0.0, 1.0, 0.5), (-24.0, 24.0, 0.0), (0.0, 100.0, 50.0)])
        knobs.append({"sym": kpool[n_k - 1], "lo": lo, "hi": hi, "def": df, "ax": "电平", "ax_long": "输出音量", "up_p": ["音量加大"], "dn_p": ["音量降低"], "dir": 1})
        devs.append({"name": nm, "slot": sl, "knobs": knobs})

    flip_targets = [devs[0], devs[1], devs[3], devs[5], devs[7], devs[9], devs[10]]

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

    cid_a = f"v142_qbc_{pair_idx:02d}_A"
    cid_b = f"v142_qbc_{pair_idx:02d}_B"
    sp_a, sp_b = _render_sys(False), _render_sys(True)

    rows: List[Dict[str, Any]] = []
    for sc_i in range(10):
        chain_devs = [
            rng.choice([d for d in devs if d["slot"] == "comp"]),
            rng.choice([d for d in devs if d["slot"] == "drive"]),
            rng.choice([d for d in devs if d["slot"] == "amp"]),
            rng.choice([d for d in devs if d["slot"] == "eq_filter"]),
            rng.choice([d for d in devs if d["slot"] in ("mod_pitch", "delay", "reverb")]),
        ]
        tgt_dev = flip_targets[sc_i % len(flip_targets)]
        if tgt_dev not in chain_devs:
            chain_devs[rng.randrange(len(chain_devs))] = tgt_dev
        seen_n, uniq_chain = set(), []
        for d in chain_devs:
            if d["name"] not in seen_n:
                seen_n.add(d["name"])
                uniq_chain.append(d)
        chain_devs = uniq_chain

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

        is_compound = (sc_i >= 7) and len(chain_devs) >= 3
        if is_compound:
            other_d = rng.choice([d for d in chain_devs if d["name"] != tgt_dev["name"]])
            k1 = other_d["knobs"][0]
            want2_up = bool(rng.random() < 0.5)
            want2_sign = +1 if want2_up else -1
            intent2_phrase = rng.choice(k1["up_p"] if want2_up else k1["dn_p"])
            if sc_i == 9:
                # Implicit compound query naming blocks/slots without explicit knob names (mirrors E_cmp_3!)
                user_q = f"把 {tgt_dev['name']} 调得{intent_phrase}，同时把 {other_d['name']} 调得{intent2_phrase}，其他单块别动"
            else:
                user_q = f"用 {tgt_dev['name']} 的 {k0['sym']} 把{k0['ax_long']}{intent_phrase}，同时在 {other_d['name']} 上把 {k1['sym']} {intent2_phrase}"
        elif sc_i % 3 == 0:
            # Explicit knob-named query
            user_q = rng.choice([
                f"只调 {tgt_dev['name']} 的 {k0['sym']} 旋钮，{intent_phrase}",
                f"用 {tgt_dev['name']} 的 {k0['sym']} 把{k0['ax_long']}{intent_phrase}，其余单块保持不动",
            ])
        else:
            # Natural guitarist implicit query (names device or slot, NOT the knob, so model MUST look up card polarity!)
            sib_same_ax = any(sk["ax"] == k0["ax"] for sk in tgt_dev["knobs"][1:])
            if sib_same_ax:
                user_q = f"只调 {tgt_dev['name']} 的 {k0['sym']}，{intent_phrase}，其它不动"
            else:
                slot_nm = SLOT_DESC.get(tgt_dev["slot"], ("单块", ""))[0]
                user_q = rng.choice([
                    f"只动{slot_nm} {tgt_dev['name']}，让声音{intent_phrase}，其他单块保持不动",
                    f"把 {tgt_dev['name']} 的{k0['ax_long']}{intent_phrase}，其余全部保持原样",
                ])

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
                f"核对目标旋钮：{tgt_dev['name']}.{k0['sym']} 当前={_fmt(v0)}，卡片标注={k0['ax']}{pol0_tag}（严格以该旋钮极性为准，忽略同卡兄弟旋钮和旋钮英文直觉）。",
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
            rows.append({"catalog_id": cid, "messages": [{"role": "user", "content": u_msg}], "completion": comp, "source": "v142_qbc_compact"})

    return (cid_a, sp_a), (cid_b, sp_b), rows


def _build_qbc_hybrid127_pair(
    rng: random.Random,
    cat13: DenseCatalogV13,
    pair_idx: int,
) -> Tuple[Tuple[str, str], Tuple[str, str], List[Dict[str, Any]]]:
    """Full-127 (~19k-token) Hot-Plug Mixed-Sibling Polarity pairs with realistic CamelCase names."""
    used = set(cat13.canonical_names)
    hp_slots = ["comp", "drive", "amp", "eq_filter", "delay", "reverb"]
    hp_devs = []
    for sl in hp_slots:
        nm = _sample_realistic_dev_alias(rng, used)
        kpool = list(rng.choice(DSP_KNOB_POOLS))
        rng.shuffle(kpool)
        axes = [rng.choice(AXIS_SPECS) for _ in range(4)]
        if rng.random() < 0.5:
            axes[1] = axes[0]
        dirs = [1, -1, rng.choice([1, -1]), rng.choice([1, -1])]
        knobs = []
        for i in range(4):
            lo, hi, df = rng.choice(RANGES)
            ax_s, ax_l, up_p, dn_p = axes[i]
            knobs.append({"sym": kpool[i], "lo": lo, "hi": hi, "def": df, "ax": ax_s, "ax_long": ax_l, "up_p": up_p, "dn_p": dn_p, "dir": dirs[i]})
        hp_devs.append({"name": nm, "slot": sl, "knobs": knobs})

    canon_sp = cat13.canonical_system_prompt(max_k=8)

    def _inject(flip: bool) -> str:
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
        marker = "\n\n以下为全部可用 LV2 效果器完整声学卡片库"
        return canon_sp.replace(marker, extra_idx + marker, 1) + "\n" + "\n".join(extra_cards)

    cid_a = f"v142_hyb127_{pair_idx:02d}_A"
    cid_b = f"v142_hyb127_{pair_idx:02d}_B"
    sp_a, sp_b = _inject(False), _inject(True)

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
        other_hp = hp_devs[(sc_i + 2) % len(hp_devs)]
        k0 = tgt["knobs"][0]
        ps_tgt = {k["sym"]: round(k["lo"] + rng.uniform(0.35, 0.65) * (k["hi"] - k["lo"]), 2) for k in tgt["knobs"][:3]}
        ps_oth = {k["sym"]: round(k["lo"] + rng.uniform(0.35, 0.65) * (k["hi"] - k["lo"]), 2) for k in other_hp["knobs"][:3]}
        a1, a2 = rng.sample(lv2_anchors, 2)
        init_blocks = [a1, (tgt["name"], ps_tgt), a2, (other_hp["name"], ps_oth)]
        prev_dsl = _format_board(init_blocks)

        want_up = bool(rng.random() < 0.5)
        want_sign = +1 if want_up else -1
        intent_phrase = rng.choice(k0["up_p"] if want_up else k0["dn_p"])
        is_compound = (sc_i >= 6)
        if is_compound:
            k1 = other_hp["knobs"][0]
            want2_up = bool(rng.random() < 0.5)
            want2_sign = +1 if want2_up else -1
            intent2_phrase = rng.choice(k1["up_p"] if want2_up else k1["dn_p"])
            user_q = f"在 {tgt['name']} 上把 {k0['sym']} 调得{intent_phrase}，同时把 {other_hp['name']} 的 {k1['sym']} 调得{intent2_phrase}，其余单块保持原样"
        elif sc_i % 2 == 0:
            user_q = f"只调 {tgt['name']} 的 {k0['sym']}，{intent_phrase}，其余保持不动"
        else:
            user_q = f"把 {tgt['name']} 的{k0['ax_long']}{intent_phrase}，其余单块不要动"

        u_msg = f"当前 LV2 音色链：\n```dsl\n{prev_dsl}\n```\n\n修改需求：{user_q}"
        for flip, cid in ((False, cid_a), (True, cid_b)):
            eff_dir0 = -k0["dir"] if flip else k0["dir"]
            num_dir0 = want_sign * eff_dir0
            new_blocks = [(nm, dict(ps)) for nm, ps in init_blocks]
            v0 = ps_tgt[k0["sym"]]
            v1 = _step_val(v0, k0["lo"], k0["hi"], num_dir0, rng)
            for nm, ps in new_blocks:
                if nm == tgt["name"]:
                    ps[k0["sym"]] = v1
            pol0 = "↑（正向 +1）" if eff_dir0 > 0 else "↓反（反向 -1，数值越小越强）"
            act0 = "调大" if num_dir0 > 0 else "调小"
            cot_lines = [
                f"核对全量目录卡片：{tgt['name']}.{k0['sym']} 当前={_fmt(v0)}，卡片标注={k0['ax']}{pol0}。",
                f"方向计算：需求={'增强(+1)' if want_sign > 0 else '减弱(-1)'} × 极性={'+1' if eff_dir0 > 0 else '-1'} ⇒ 从 {_fmt(v0)} {act0}至 {_fmt(v1)}。",
            ]
            if is_compound:
                eff_dir1 = -k1["dir"] if flip else k1["dir"]
                num_dir1 = want2_sign * eff_dir1
                v2_0 = ps_oth[k1["sym"]]
                v2_1 = _step_val(v2_0, k1["lo"], k1["hi"], num_dir1, rng)
                for nm, ps in new_blocks:
                    if nm == other_hp["name"]:
                        ps[k1["sym"]] = v2_1
                pol1 = "↑（正向 +1）" if eff_dir1 > 0 else "↓反（反向 -1）"
                act1 = "调大" if num_dir1 > 0 else "调小"
                cot_lines.append(
                    f"核对第二目标：{other_hp['name']}.{k1['sym']} 当前={_fmt(v2_0)}，卡片标注={k1['ax']}{pol1}；需求={'增强(+1)' if want2_sign > 0 else '减弱(-1)'} × 极性={'+1' if eff_dir1 > 0 else '-1'} ⇒ 从 {_fmt(v2_0)} {act1}至 {_fmt(v2_1)}。"
                )
            cot_lines.append("其余未涉及单块与旋钮全部原样保持不变。")
            comp = "<think>\n" + "\n".join(cot_lines) + "\n</think>\n\n```dsl\n" + _format_board(new_blocks) + "\n```"
            rows.append({"catalog_id": cid, "messages": [{"role": "user", "content": u_msg}], "completion": comp, "source": "v142_qbc_hyb127"})

    return (cid_a, sp_a), (cid_b, sp_b), rows


def main() -> None:
    t0 = time.time()
    rng = random.Random(20261226)
    cat = DenseCatalogV13(CARD_DIR)
    valid_names = set(cat.canonical_names)
    canon_sp = cat.canonical_system_prompt(max_k=8)

    catalogs: Dict[str, str] = {"cat_canonical": canon_sp}
    all_rows: List[Dict[str, Any]] = []

    # 1. Pure-Acoustic ST winners (`v13_acoustic_tournament`) — 420 `anon_dev` (NO knob scrambling!) + 200 canonical
    s1_map = {r["pid"]: r for r in (json.loads(l) for l in (TOURN_DIR / "stage1_rendered.jsonl").open(encoding="utf-8") if l.strip())}
    st_winners = []
    for ln in (TOURN_DIR / "stage2_tournament.jsonl").open(encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        s1 = s1_map.get(r["pid"])
        if not s1:
            continue
        arm_d = (s1.get("arms") or {}).get(r.get("winner_arm"))
        if not arm_d or not arm_d.get("dsl"):
            continue
        b, _ = sp_dsl.extract_board_from_text("```dsl\n" + arm_d["dsl"] + "\n```", allow_json_fallback=False)
        if not _is_valid_board(b, valid_names):
            continue
        think = str(arm_d.get("think") or "").strip()
        if not think or "Orbit_" in think or "【查卡锚定】" in think:
            continue
        st_winners.append({
            "prompt": s1["prompt"],
            "think": think,
            "board": b,
            "dsl": sp_dsl.board_json_to_sp_dsl(b, omit_defaults=True),
            "has_ultracab": any(blk["plugin"] == "GxUltraCab" for blk in b["blocks"]),
        })
    rng.shuffle(st_winners)
    non_uc = [w for w in st_winners if not w["has_ultracab"]]
    uc = [w for w in st_winners if w["has_ultracab"]][: max(1, int(len(non_uc) * 0.20))]
    st_pool = non_uc + uc
    rng.shuffle(st_pool)
    print(f"[Surgical SFT] Loaded {len(st_pool)} Pure-Acoustic ST winners (GxUltraCab={len(uc)}/{len(st_pool)})", flush=True)

    # Canonical ST anchors (200 rows)
    for w in st_pool[:200]:
        comp = f"<think>\n{w['think']}\n</think>\n\n```dsl\n{w['dsl']}\n```"
        all_rows.append({"catalog_id": "cat_canonical", "messages": [{"role": "user", "content": w["prompt"]}], "completion": comp, "source": "v142_surg_canon_st"})

    # Realistic-v142 Device-Only (`anon_dev`, ZERO knob scrambling!) variable-length ST (420 rows across 36 catalogs)
    nb_st = [w for w in st_pool[200:] if not prompt_mentions_real_brand(w["prompt"])]
    ham_cats = []
    for hi in range(36):
        k_sz = [76, 96, 121][hi % 3]
        cid = f"v142_surg_st_dev_{hi:02d}_k{k_sz}"
        if k_sz == 121:
            sp_h, hmap = cat.sample_shuffled_catalog(rng, mode="anon_dev", namespace="train", max_k=8, style="realistic_v142")
            allowed = set(cat.canonical_names)
        else:
            sp_h, hmap, chosen = cat.sample_sub_catalog(rng, k_target=k_sz, mode="anon_dev", namespace="train", max_k=8, style="realistic_v142")
            allowed = set(chosen)
        catalogs[cid] = sp_h
        ham_cats.append((cid, hmap, allowed))

    n_b1 = 0
    for idx, w in enumerate(nb_st):
        if n_b1 >= 420:
            break
        plgs = [str(blk["plugin"]).strip() for blk in w["board"]["blocks"]]
        plg_set = set(plgs)
        picked = next((hc for hc in (ham_cats[(idx + j) % len(ham_cats)] for j in range(len(ham_cats))) if plg_set.issubset(hc[2])), None)
        if picked is None:
            continue
        cid, hmap, _ = picked
        aliased_cot = hmap.alias_cot_text(w["think"], involved_devs=list(plg_set))
        aliased_dsl = hmap.alias_dsl_text(w["dsl"])
        a_names = [hmap.dev_to_alias[p] for p in plgs if p in hmap.dev_to_alias]
        if not all(an in aliased_cot for an in a_names):
            aliased_cot = f"结合声学卡片选定设备链（{'、'.join(a_names)}）。" + aliased_cot
        comp = f"<think>\n{aliased_cot}\n</think>\n\n```dsl\n{aliased_dsl}\n```"
        all_rows.append({"catalog_id": cid, "messages": [{"role": "user", "content": w["prompt"]}], "completion": comp, "source": "v142_surg_ham_st_dev"})
        n_b1 += 1

    # 2. Authentic Gold `v8` Multi-Turn (400 rows: 240 compound-prioritized + 160 surgical, 50% canon / 50% `anon_dev`)
    mt_v8 = [json.loads(l) for l in (V8_DIR / "train_multi_turn.jsonl").open(encoding="utf-8") if l.strip()]
    mt_v8_cmp = [r for r in mt_v8 if "compound" in str(r.get("edit_tier", "")).lower() or len(r.get("ops") or []) >= 2]
    mt_v8_oth = [r for r in mt_v8 if r not in mt_v8_cmp]
    rng.shuffle(mt_v8_cmp); rng.shuffle(mt_v8_oth)
    v8_valid = []
    for r in mt_v8_cmp[:320] + mt_v8_oth:
        if len(v8_valid) >= 400:
            break
        pb, ub = r.get("prev_pedalboard_json"), r.get("updated_pedalboard_json")
        if not (_is_valid_board(pb, valid_names) and _is_valid_board(ub, valid_names)):
            continue
        fq = str(r.get("user_followup") or "").strip()
        cot = str(r.get("target_delta_cot") or "").strip()
        if not fq or not cot or "Orbit_" in cot or prompt_mentions_real_brand(fq):
            continue
        v8_valid.append((pb, ub, fq, cot))
    print(f"[Surgical SFT] Selected {len(v8_valid)} authentic gold v8 MT rows (compound pool={len(mt_v8_cmp)})", flush=True)

    full_hcs = [hc for hc in ham_cats if len(hc[2]) == 121]
    for idx, (pb, ub, fq, cot) in enumerate(v8_valid):
        p_raw = sp_dsl.board_json_to_sp_dsl(pb, omit_defaults=True)
        u_raw = sp_dsl.board_json_to_sp_dsl(ub, omit_defaults=True)
        if idx % 2 == 0:
            u_msg = f"当前 LV2 音色链：\n```dsl\n{p_raw}\n```\n\n修改需求：{fq}"
            comp = f"<think>\n{cot}\n</think>\n\n```dsl\n{u_raw}\n```"
            all_rows.append({"catalog_id": "cat_canonical", "messages": [{"role": "user", "content": u_msg}], "completion": comp, "source": "v142_surg_v8_mt_canon"})
        else:
            cid, hmap, _ = full_hcs[(idx // 2) % len(full_hcs)]
            devs = list({str(x["plugin"]).strip() for x in pb["blocks"]} | {str(x["plugin"]).strip() for x in ub["blocks"]})
            p_a = hmap.alias_dsl_text(p_raw)
            u_a = hmap.alias_dsl_text(u_raw)
            cot_a = hmap.alias_cot_text(cot, involved_devs=devs)
            u_msg = f"当前 LV2 音色链：\n```dsl\n{p_a}\n```\n\n修改需求：{fq}"
            comp = f"<think>\n{cot_a}\n</think>\n\n```dsl\n{u_a}\n```"
            all_rows.append({"catalog_id": cid, "messages": [{"role": "user", "content": u_msg}], "completion": comp, "source": "v142_surg_v8_mt_dev"})

    # 3. Upgraded Quote-Before-Compute Paired-Flip Polarity Binding (640 rows = 400 compact + 240 full-127 hybrid)
    for pi in range(20):
        (ca, spa), (cb, spb), prows = _build_qbc_compact_pair(rng, pi)
        catalogs[ca] = spa
        catalogs[cb] = spb
        all_rows.extend(prows)
    for pi in range(15):
        (ca, spa), (cb, spb), prows = _build_qbc_hybrid127_pair(rng, cat, pi)
        catalogs[ca] = spa
        catalogs[cb] = spb
        all_rows.extend(prows)

    # Verify ZERO `Orbit_` leakage!
    n_orb = sum(1 for r in all_rows if "Orbit_" in json.dumps(r, ensure_ascii=False))
    n_orb_c = sum(1 for v in catalogs.values() if "Orbit_" in v)
    assert n_orb == 0 and n_orb_c == 0, f"Orbit_ leaked! rows={n_orb} cats={n_orb_c}"

    rng.shuffle(all_rows)
    n_val = max(60, int(0.03 * len(all_rows)))
    val_rows = all_rows[:n_val]
    train_rows = all_rows[n_val:]

    OUT_SFT_DIR.mkdir(parents=True, exist_ok=True)
    cats_wrapped = {cid: {"system_prompt": sp} for cid, sp in catalogs.items()}
    (OUT_SFT_DIR / "catalogs.json").write_text(json.dumps(cats_wrapped, ensure_ascii=False), encoding="utf-8")
    (OUT_SFT_DIR / "train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    (OUT_SFT_DIR / "val.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n", encoding="utf-8")

    # Also build exact paired `w/o CoT` pack for same-base Ablation A!
    OUT_NOCOT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUT_SFT_DIR / "catalogs.json", OUT_NOCOT_DIR / "catalogs.json")
    THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
    for sp_nm, rlist in (("train.jsonl", train_rows), ("val.jsonl", val_rows)):
        stripped = []
        for r in rlist:
            rc = dict(r)
            rc["completion"] = THINK_RE.sub("", str(rc["completion"])).strip()
            stripped.append(json.dumps(rc, ensure_ascii=False))
        (OUT_NOCOT_DIR / sp_nm).write_text("\n".join(stripped) + "\n", encoding="utf-8")

    src_cnt: Dict[str, int] = defaultdict(int)
    for r in all_rows:
        src_cnt[r["source"]] += 1
    print(f"[DONE Surgical V14.2 SFT Pack] {len(train_rows)} train + {len(val_rows)} val across {len(catalogs)} catalogs in {time.time()-t0:.1f}s -> {OUT_SFT_DIR}", flush=True)
    print(f"  Breakdown: {dict(src_cnt)}", flush=True)
    print(f"  Zero Orbit_ leakage verified! Paired w/o CoT pack -> {OUT_NOCOT_DIR}", flush=True)


if __name__ == "__main__":
    main()
