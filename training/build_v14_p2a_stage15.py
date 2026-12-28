#!/usr/bin/env python3
"""Build Surgical Stage-1.5 V14 P2-A Dataset (~6,250 rows, $0 API, ~22 min SFT on 1x 5090).

Directly eliminates all 3 Stage-1 SFT bottlenecks diagnosed from raw outputs:
  1. Swap Shortcut Fix (2,048 strict paired rows):
     - Every compact Swap & Polarity card explicitly lists ALL knobs in `<think>` BEFORE picking
       the target knob, and places the target knob in 2nd position >= 50% of the time!
     - Composes Swap x Polarity (`↑` and `↓反`) + maintains Full-121 long-context polarity (`512` rows).
  2. Hammer ST Loop & `Orbit_Neo` Extinction (2,200 Pure-Acoustic ST rows, 50% Hammer):
     - Removes the rigid `【查卡锚定】A → B → C` arrow chain that caused greedy `→ Orbit_Neo` loops!
     - Half of the 80 Hammer catalogs use freshly invented 2-syllable train-only words (strictly
       starting with disjoint letters {B,F,G,I,J,K,L,Q,U,W,Y}) so 0.6B learns pure arbitrary-token
       copying from the catalog!
  3. Canonical Acoustic Hygiene Lock-In:
     - Caps `GxUltraCab` in ST replay to <= 18% (matching V13 GRPO's emergent 19% cab diversity)
       + replays 2,000 clean MT/K-turn/BugFix rows (50% canonical/shuf + 50% Hammer).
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
from build_v10_card_sft import (  # type: ignore
    _board_plugins,
    _board_to_dsl,
    _check_cot_no_fake_knobs,
    _fix_schrammel_enabled,
    _generate_bugfix_samples,
    _valid_clean_board,
)
from build_v12_full121_sft import _alias_messages_and_completion, _dsl_fenced  # type: ignore
from build_v14_p2a_dataset import (  # type: ignore
    _CFR_AXIS_SPECS,
    _DISTRACTOR_AXES,
    _fmt_num,
    _format_cfr_sys_prompt,
    _is_dirty_st,
    _load_map,
    _sample_train_alias,
    _step_value,
    generate_full121_counterfactual_dir,
)
from dense_catalog_v12 import render_qwen3_system_prefix  # type: ignore
from dense_catalog_v13 import DenseCatalogV13  # type: ignore
from gear_rag import SlotStratifiedGearRAG  # type: ignore
import hammer_alias as ha  # type: ignore
from hammer_alias import HammerAliasMap, prompt_mentions_real_brand  # type: ignore

V8_DIR = ROOT / "dataset" / "v8_multiturn_sp_dsl"
CARD_DIR = ROOT / "card_pipeline" / "out" / "cards_v25"
TOURN_DIR = ROOT / "dataset" / "v13_acoustic_tournament"
OUT_DIR = ROOT / "dataset" / "packed_qwen06b_v14_p2a_s15_sp"


def _sample_invented_hammer_catalog(
    cat: DenseCatalogV13, rng: random.Random, mode: str, max_k: int = 8
) -> Tuple[str, HammerAliasMap]:
    """Sample a Full-121 catalog using freshly invented 2-syllable words strictly starting with disjoint train letters."""
    tr_init = ("B", "F", "G", "I", "J", "K", "L", "Q", "U", "W", "Y")
    syls = ("al", "an", "ar", "ek", "el", "en", "in", "ir", "ok", "ol", "on", "or", "ul", "un", "ur", "ax", "ix", "ox", "em", "im")
    sufs = ("01", "02", "03", "04", "07", "09", "A1", "B2", "K3", "M4", "P5", "V6", "X7", "Lab", "Box", "Pre", "Sim", "Mk1", "Mk2")
    used: Set[str] = set()
    dmap: Dict[str, str] = {}
    kmaps: Dict[str, Dict[str, str]] = {}
    for nm in sorted(cat.canonical_names):
        for _ in range(128):
            w = rng.choice(tr_init) + rng.choice(syls) + rng.choice(("a", "e", "i", "o", "u", "")) + "_" + rng.choice(sufs)
            if w not in used:
                used.add(w)
                dmap[nm] = w
                break
        if mode == "anon_full" and nm in cat.by_name:
            kp = list(rng.choice(ha._TRAIN_KNOB_POOLS))
            rng.shuffle(kp)
            kmaps[nm] = {k["symbol"]: (kp[i] if i < len(kp) else f"k_{i+1}") for i, k in enumerate(cat.by_name[nm].get("knobs", []))}
    hm = HammerAliasMap(dmap, kmaps, mode=mode)
    sl_o = list(cat.by_slot.keys())
    rng.shuffle(sl_o)
    obs = {}
    for sl in sl_o:
        nms = list(cat.by_slot[sl])
        rng.shuffle(nms)
        obs[sl] = nms
    sp = cat.build_system_prompt(slot_order=sl_o, card_orders_by_slot=obs, include_l0=False, max_k=max_k, hmap=hm)
    return sp, hm


def generate_balanced_swap_and_polarity(
    rng: random.Random,
    catalog_prompts: Dict[str, str],
    catalog_meta: Dict[str, Dict[str, Any]],
    n_swap_pairs: int = 32,
    rows_per_swap: int = 16,
    n_dir_pairs: int = 16,
    rows_per_dir: int = 16,
) -> List[Dict[str, Any]]:
    """Generate position-balanced Swap x Polarity pairs where `<think>` enumerates ALL knobs before selecting!"""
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

    # 1. Strict (A, B) Swap pairs (1,024 rows) with BOTH ↑ and ↓反 + explicit 2-knob enumeration in <think>!
    for pi in range(n_swap_pairs):
        sl, ax1, ax2 = swap_templates[pi % len(swap_templates)]
        dev = _sample_train_alias(rng, used_devs)
        kpool = list(rng.choice(ha._TRAIN_KNOB_POOLS))
        rng.shuffle(kpool)
        k1, k2 = kpool[0], kpool[1]
        use_v13 = (pi % 3 == 0)  # 67% V12 format (matching H_counterfactual), 33% V13 format!
        pol1 = "↓反" if (pi % 4 in (2, 3)) else "↑"
        pol2 = "↓反" if (pi % 4 in (1, 3)) else "↑"
        mn, mx = rng.choice([(0.0, 1.0), (0.0, 1.0), (-10.0, 10.0), (0.0, 10.0)])
        dv = round(mn + 0.5 * (mx - mn), 3)
        rng_s = f"{_fmt_num(mn)}..{_fmt_num(mx)}"

        ca = f"## {sl}\n[{dev}|M] 实测可控\n  {k1}={_fmt_num(dv)}[{rng_s}]{ax1}{pol1}; {k2}={_fmt_num(dv)}[{rng_s}]{ax2}{pol2}"
        cb = f"## {sl}\n[{dev}|M] 实测可控\n  {k1}={_fmt_num(dv)}[{rng_s}]{ax2}{pol2}; {k2}={_fmt_num(dv)}[{rng_s}]{ax1}{pol1}"

        cid_a = f"cat_s15_sw_a_{pi:02d}"
        cid_b = f"cat_s15_sw_b_{pi:02d}"
        catalog_prompts[cid_a] = _format_cfr_sys_prompt(ca, use_v13, [(sl, dev)])
        catalog_prompts[cid_b] = _format_cfr_sys_prompt(cb, use_v13, [(sl, dev)])
        catalog_meta[cid_a] = {"regime": "cfr_swap", "mode": "cfr_swap", "include_l0": False}
        catalog_meta[cid_b] = {"regime": "cfr_swap", "mode": "cfr_swap", "include_l0": False}

        for qi in range(rows_per_swap):
            ask_ax1 = (qi % 2 == 0)
            want_up = ((qi // 2) % 2 == 0)
            tgt_ax = ax1 if ask_ax1 else ax2
            tgt_pol = pol1 if ask_ax1 else pol2
            q = rng.choice(ax_map[tgt_ax]["up_q"] if want_up else ax_map[tgt_ax]["dn_q"])
            v1 = round(mn + rng.uniform(0.35, 0.65) * (mx - mn), 3)
            v2 = round(mn + rng.uniform(0.35, 0.65) * (mx - mn), 3)
            u_msg = f"当前 LV2 音色链：\n```dsl\n{dev}({k1}={_fmt_num(v1)}, {k2}={_fmt_num(v2)})\n```\n\n修改需求：{q}"

            for is_a, cid in [(True, cid_a), (False, cid_b)]:
                # In A: k1->(ax1,pol1), k2->(ax2,pol2). In B: k1->(ax2,pol2), k2->(ax1,pol1).
                k1_desc = f"{ax1}{pol1}" if is_a else f"{ax2}{pol2}"
                k2_desc = f"{ax2}{pol2}" if is_a else f"{ax1}{pol1}"
                tgt_k = (k1 if ask_ax1 else k2) if is_a else (k2 if ask_ax1 else k1)
                oth_k = k2 if tgt_k == k1 else k1
                cur_t = v1 if tgt_k == k1 else v2
                cur_o = v2 if tgt_k == k1 else v1
                pos_cn = "第一个旋钮" if tgt_k == k1 else "第二个旋钮"
                move_up = want_up if tgt_pol == "↑" else (not want_up)
                new_t = _step_value(cur_t, mn, mx, move_up=move_up, rng=rng)
                intent_cn = f"增强{tgt_ax}（+）" if want_up else f"减弱{tgt_ax}（-）"
                pol_cn = "正向 +" if tgt_pol == "↑" else "反向 -"
                act_cn = "调大" if move_up else "调小"
                cot = (
                    f"【查卡核对】读取 {dev} 卡片全部旋钮：{k1} 负责「{k1_desc}」，{k2} 负责「{k2_desc}」。\n"
                    f"需求为{intent_cn}，因此锁定{pos_cn} {tgt_k}（极性 {tgt_pol}，{pol_cn}），"
                    f"将 {tgt_k} {act_cn}（{_fmt_num(cur_t)} → {_fmt_num(new_t)}）；另一旋钮 {oth_k} 严格保持 {_fmt_num(cur_o)} 不动。"
                )
                nv1, nv2 = (new_t, cur_o) if tgt_k == k1 else (cur_o, new_t)
                dsl_out = f"```dsl\n{dev}({k1}={_fmt_num(nv1)}, {k2}={_fmt_num(nv2)})\n```"
                rows.append({
                    "id": f"s15sw_p{pi:02d}_q{qi:02d}_{'a' if is_a else 'b'}",
                    "task_type": "cfr_knob_swap_bal",
                    "split": "train",
                    "catalog_id": cid,
                    "regime": "cfr_swap",
                    "messages": [{"role": "user", "content": u_msg}],
                    "completion": f"<think>\n{cot}\n</think>\n{dsl_out}",
                })

    # 2. Strict (pos ↑, neg ↓反) Dir-Flip mirror pairs (512 rows) with 50% 1st-knob / 50% 2nd-knob position!
    for pi in range(n_dir_pairs):
        spec = _CFR_AXIS_SPECS[pi % len(_CFR_AXIS_SPECS)]
        ax, sl = spec["axis"], spec["slot"]
        mn, mx = spec["ranges"][(pi // len(_CFR_AXIS_SPECS)) % len(spec["ranges"])]
        dv = round(mn + 0.5 * (mx - mn), 3)
        dev = _sample_train_alias(rng, used_devs)
        kpool = list(rng.choice(ha._TRAIN_KNOB_POOLS))
        rng.shuffle(kpool)
        k_tgt, k_dis = kpool[0], kpool[1]
        dis_ax = rng.choice([a for a in _DISTRACTOR_AXES if a != ax])
        use_v13 = (pi % 3 == 0)
        put_second = (pi % 2 == 1)  # 50% target in 2nd position!
        rng_s = f"{_fmt_num(mn)}..{_fmt_num(mx)}"

        if put_second:
            c_pos = f"## {sl}\n[{dev}|M] 实测可控\n  {k_dis}=0.5[0..1]{dis_ax}↑; {k_tgt}={_fmt_num(dv)}[{rng_s}]{ax}↑"
            c_neg = f"## {sl}\n[{dev}|M] 实测可控\n  {k_dis}=0.5[0..1]{dis_ax}↑; {k_tgt}={_fmt_num(dv)}[{rng_s}]{ax}↓反"
            k_first, k_second = k_dis, k_tgt
        else:
            c_pos = f"## {sl}\n[{dev}|M] 实测可控\n  {k_tgt}={_fmt_num(dv)}[{rng_s}]{ax}↑; {k_dis}=0.5[0..1]{dis_ax}↑"
            c_neg = f"## {sl}\n[{dev}|M] 实测可控\n  {k_tgt}={_fmt_num(dv)}[{rng_s}]{ax}↓反; {k_dis}=0.5[0..1]{dis_ax}↑"
            k_first, k_second = k_tgt, k_dis

        cid_p = f"cat_s15_dir_pos_{pi:02d}"
        cid_n = f"cat_s15_dir_neg_{pi:02d}"
        catalog_prompts[cid_p] = _format_cfr_sys_prompt(c_pos, use_v13, [(sl, dev)])
        catalog_prompts[cid_n] = _format_cfr_sys_prompt(c_neg, use_v13, [(sl, dev)])
        catalog_meta[cid_p] = {"regime": "cfr_dir_pos", "mode": "cfr_compact", "include_l0": False}
        catalog_meta[cid_n] = {"regime": "cfr_dir_neg", "mode": "cfr_compact", "include_l0": False}

        for qi in range(rows_per_dir):
            want_up = (qi % 2 == 0)
            q = rng.choice(spec["up_q"] if want_up else spec["dn_q"])
            iv = round(mn + rng.uniform(0.32, 0.68) * (mx - mn), 3)
            dv_dis = round(rng.uniform(0.3, 0.7), 2)
            if put_second:
                u_msg = f"当前 LV2 音色链：\n```dsl\n{dev}({k_dis}={_fmt_num(dv_dis)}, {k_tgt}={_fmt_num(iv)})\n```\n\n修改需求：{q}"
            else:
                u_msg = f"当前 LV2 音色链：\n```dsl\n{dev}({k_tgt}={_fmt_num(iv)}, {k_dis}={_fmt_num(dv_dis)})\n```\n\n修改需求：{q}"

            for is_pos, cid, reg in [(True, cid_p, "cfr_dir_pos"), (False, cid_n, "cfr_dir_neg")]:
                move_up = want_up if is_pos else (not want_up)
                new_v = _step_value(iv, mn, mx, move_up=move_up, rng=rng)
                pol_sym = "↑" if is_pos else "↓反"
                pol_cn = "正向 +" if is_pos else "反向 -"
                intent_cn = f"增强{ax}（+）" if want_up else f"减弱{ax}（-）"
                act_cn = "调大" if move_up else "调小"
                k1_d = f"{dis_ax}↑" if put_second else f"{ax}{pol_sym}"
                k2_d = f"{ax}{pol_sym}" if put_second else f"{dis_ax}↑"
                cot = (
                    f"【查卡核对】读取 {dev} 卡片全部旋钮：{k_first} 负责「{k1_d}」，{k_second} 负责「{k2_d}」。\n"
                    f"需求为{intent_cn}，锁定 {k_tgt}（极性 {pol_sym}，{pol_cn}），极性相乘决定将 {k_tgt} {act_cn}（{_fmt_num(iv)} → {_fmt_num(new_v)}），"
                    f"{k_dis} 保持 {_fmt_num(dv_dis)} 不动。"
                )
                if put_second:
                    dsl_out = f"```dsl\n{dev}({k_dis}={_fmt_num(dv_dis)}, {k_tgt}={_fmt_num(new_v)})\n```"
                else:
                    dsl_out = f"```dsl\n{dev}({k_tgt}={_fmt_num(new_v)}, {k_dis}={_fmt_num(dv_dis)})\n```"
                rows.append({
                    "id": f"s15dir_p{pi:02d}_q{qi:02d}_{'pos' if is_pos else 'neg'}",
                    "task_type": "cfr_polarity_bal",
                    "split": "train",
                    "catalog_id": cid,
                    "regime": reg,
                    "messages": [{"role": "user", "content": u_msg}],
                    "completion": f"<think>\n{cot}\n</think>\n{dsl_out}",
                })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--seed", type=int, default=20261226)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cat = DenseCatalogV13(CARD_DIR)
    rag = SlotStratifiedGearRAG(CARD_DIR)
    host = eng.LV2LinuxEngine(force_rebuild=False)

    catalog_prompts: Dict[str, str] = {}
    catalog_meta: Dict[str, Dict[str, Any]] = {}
    catalog_hmaps: Dict[str, HammerAliasMap] = {}

    canon_hmap = HammerAliasMap({nm: nm for nm in cat.canonical_names}, {}, mode="real")
    catalog_prompts["cat_canonical"] = cat.canonical_system_prompt(max_k=8)
    catalog_meta["cat_canonical"] = {"regime": "canonical", "mode": "real", "include_l0": True}
    catalog_hmaps["cat_canonical"] = canon_hmap

    shuf_ids, hdev_ids, hfull_ids = [], [], []
    for i in range(6):
        cid = f"cat_shuf_{i:02d}"
        sp, hm = cat.sample_shuffled_catalog(rng, mode="real", namespace="train", max_k=8)
        catalog_prompts[cid], catalog_hmaps[cid] = sp, hm
        catalog_meta[cid] = {"regime": "shuf_real", "mode": "real", "include_l0": True}
        shuf_ids.append(cid)

    # 30 hdev + 30 hfull (50% standard disjoint prefixes + 50% freshly invented 2-syllable train-only words!)
    for i in range(30):
        cid = f"cat_hdev_{i:02d}"
        sp, hm = _sample_invented_hammer_catalog(cat, rng, "anon_dev") if (i % 2 == 1) else cat.sample_shuffled_catalog(rng, mode="anon_dev", namespace="train", max_k=8)
        catalog_prompts[cid], catalog_hmaps[cid] = sp, hm
        catalog_meta[cid] = {"regime": "hammer_dev", "mode": "anon_dev", "include_l0": False}
        hdev_ids.append(cid)
    for i in range(30):
        cid = f"cat_hfull_{i:02d}"
        sp, hm = _sample_invented_hammer_catalog(cat, rng, "anon_full") if (i % 2 == 1) else cat.sample_shuffled_catalog(rng, mode="anon_full", namespace="train", max_k=8)
        catalog_prompts[cid], catalog_hmaps[cid] = sp, hm
        catalog_meta[cid] = {"regime": "hammer_full", "mode": "anon_full", "include_l0": False}
        hfull_ids.append(cid)

    # 1. Pure-Acoustic ST Winners (GxUltraCab capped <= 18%!, NO arrow-chain anchor, 50% Hammer!)
    print("[1/4] Packing Anti-Loop Pure-Acoustic ST (GxUltraCab<=18%, 50% Hammer, ZERO arrow anchors) ...", flush=True)
    ren_map = _load_map(TOURN_DIR / "stage1_rendered.jsonl")
    t2_map = _load_map(TOURN_DIR / "stage2_tournament.jsonl")
    cot_ov = _load_map(TOURN_DIR / "stage3_cot_polished.jsonl") if (TOURN_DIR / "stage3_cot_polished.jsonl").exists() else {}

    pids = sorted(t2_map.keys())
    rng.shuffle(pids)
    val_pids = set(pids[:80])
    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []
    board_pool: List[Dict[str, Any]] = []
    st_ultra_cnt = 0
    st_tot_cnt = 0

    for pid in pids:
        t2, ren = t2_map[pid], ren_map.get(pid)
        if not ren:
            continue
        is_val = pid in val_pids
        inst = str(t2.get("instrument", "guitar")).lower()
        u_text = str(t2["prompt"]).strip()
        allow_anon = not prompt_mentions_real_brand(u_text)

        chosen = None
        for ak in t2.get("ranked_arms") or [t2["winner_arm"]]:
            sc = float((t2["scores"].get(ak) or {}).get("s", 0.0))
            if sc < 7.5:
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
            ov = cot_ov.get(pid)
            cot = str(ov["think"]).strip() if (ov and ov.get("arm") == ak and ov.get("think")) else str(am.get("think") or "").strip()
            if not cot or not _check_cot_no_fake_knobs(cot, b, rag):
                continue
            chosen = (b, cot, sc)
            break
        if chosen is None:
            continue
        b, cot, sc = chosen
        plgs = _board_plugins(b)
        has_ultra = "GxUltraCab" in plgs
        if not is_val:
            # Cap GxUltraCab to <= 18% of ST training rows!
            if has_ultra and st_tot_cnt > 40 and (st_ultra_cnt / max(st_tot_cnt, 1)) > 0.18:
                continue
            board_pool.append({
                "board_id": f"s15_{pid}", "board": b,
                "instrument_family": "electric bass" if inst == "bass" else "electric guitar",
                "style_bucket": t2.get("style_bucket") or ("bass_clean" if inst == "bass" else "guitar_clean"),
                "user_prompt": u_text,
            })

        # Emit 1 canonical + 1 Hammer (if non-brand) -> clean natural <think>, NO arrow anchors!
        specs_out = [("cat_canonical", "canonical", canon_hmap)]
        if not is_val and allow_anon:
            cid_h = rng.choice(hdev_ids if (len(train_rows) % 2 == 0) else hfull_ids)
            specs_out.append((cid_h, catalog_meta[cid_h]["regime"], catalog_hmaps[cid_h]))
        elif not is_val and rng.random() < 0.3:
            cid_s = rng.choice(shuf_ids)
            specs_out.append((cid_s, "shuf_real", catalog_hmaps[cid_s]))

        for ri, (cid, reg, hm) in enumerate(specs_out):
            cot_o = hm.alias_cot_text(cot, involved_devs=plgs) if hm.mode != "real" else cot
            dsl_o = _dsl_fenced(b, hm)
            rec = {
                "id": f"s15st_{pid}_r{ri}", "task_type": "single_turn_acoustic",
                "split": "val" if is_val else "train", "catalog_id": cid, "regime": reg,
                "messages": [{"role": "user", "content": u_text}],
                "completion": f"<think>\n{cot_o}\n</think>\n{dsl_o}",
            }
            if is_val:
                val_rows.append(rec)
            else:
                train_rows.append(rec)
                st_tot_cnt += 1
                if has_ultra:
                    st_ultra_cnt += 1

    # 2. Clean MT + BugFix Replay (~2,000 rows, 50% canonical/shuf + 50% Hammer, NO arrow anchors!)
    print("[2/4] Packing Clean MT + BugFix Replay (~2,000 rows, zero test leakage) ...", flush=True)
    test_bids: Set[str] = set()
    for fn in ("test_single_turn.jsonl", "test_multi_turn.jsonl", "test_if_mt_v8_probe.jsonl", "test_kturn_v8_probe.jsonl"):
        p = V8_DIR / fn
        if p.exists():
            for ln in p.open(encoding="utf-8"):
                if ln.strip():
                    r = json.loads(ln)
                    for k in ("board_id", "source_board_id"):
                        if r.get(k):
                            test_bids.add(str(r[k]))
    mt_raw = [json.loads(ln) for ln in (V8_DIR / "train_multi_turn.jsonl").open(encoding="utf-8") if ln.strip()]
    rng.shuffle(mt_raw)
    mt_kept = 0
    for r in mt_raw:
        if mt_kept >= 1000:
            break
        if str(r.get("board_id") or "") in test_bids:
            continue
        pb = _fix_schrammel_enabled(r["prev_pedalboard_json"])
        tb = _fix_schrammel_enabled(r["updated_pedalboard_json"])
        cot = str(r.get("target_delta_cot") or "").strip()
        if not _valid_clean_board(pb, host, rag) or not _valid_clean_board(tb, host, rag) or not _check_cot_no_fake_knobs(cot, tb, rag):
            continue
        fu = r["user_followup"].strip()
        u = rng.random()
        if prompt_mentions_real_brand(fu) or u < 0.45:
            cid, reg, hm = "cat_canonical", "canonical", canon_hmap
        elif u < 0.55:
            cid = rng.choice(shuf_ids); reg, hm = "shuf_real", catalog_hmaps[cid]
        elif u < 0.78:
            cid = rng.choice(hdev_ids); reg, hm = "hammer_dev", catalog_hmaps[cid]
        else:
            cid = rng.choice(hfull_ids); reg, hm = "hammer_full", catalog_hmaps[cid]
        prev_dsl = _board_to_dsl(pb)
        if hm.mode != "real":
            prev_dsl = hm.alias_dsl_text(prev_dsl)
        inv = list(set(_board_plugins(pb) + _board_plugins(tb)))
        cot_o = hm.alias_cot_text(cot, involved_devs=inv) if hm.mode != "real" else cot
        train_rows.append({
            "id": f"s15mt_{mt_kept}", "task_type": "multi_turn_1step", "split": "train",
            "catalog_id": cid, "regime": reg,
            "messages": [{"role": "user", "content": f"当前 LV2 音色链：\n```dsl\n{prev_dsl}\n```\n\n修改需求：{fu}"}],
            "completion": f"<think>\n{cot_o}\n</think>\n{_dsl_fenced(tb, hm)}",
        })
        mt_kept += 1

    # BugFix replay (scale=0.5 -> ~1,100 rows, 50% Hammer!)
    bf_raw, _ = _generate_bugfix_samples(board_pool, host, rag, rng, scale=0.5, split_tag="train")
    for r in bf_raw:
        pb, tb = r["prev_pedalboard_json"], r["updated_pedalboard_json"]
        inv = list(set(_board_plugins(pb) + _board_plugins(tb)))
        u = rng.random()
        if prompt_mentions_real_brand(r["user_followup"]) or u < 0.40:
            cid, reg, hm = "cat_canonical", "canonical", canon_hmap
        elif u < 0.50:
            cid = rng.choice(shuf_ids); reg, hm = "shuf_real", catalog_hmaps[cid]
        elif u < 0.75:
            cid = rng.choice(hdev_ids); reg, hm = "hammer_dev", catalog_hmaps[cid]
        else:
            cid = rng.choice(hfull_ids); reg, hm = "hammer_full", catalog_hmaps[cid]
        msgs_o, comp_o = _alias_messages_and_completion(list(r["prompt"][1:]), r["completion"][0]["content"], hm, inv)
        train_rows.append({
            "id": f"s15_{r['id']}", "task_type": r["task_type"], "split": "train",
            "catalog_id": cid, "regime": reg, "messages": msgs_o, "completion": comp_o,
        })

    # 3. Position-Balanced Swap x Polarity + Full-121 Polarity (2,048 strict paired rows!)
    print("[3/4] Generating Position-Balanced Swap x Polarity & Full-121 Polarity Pairs ...", flush=True)
    cfr_bal = generate_balanced_swap_and_polarity(
        rng, catalog_prompts, catalog_meta, n_swap_pairs=32, rows_per_swap=16, n_dir_pairs=16, rows_per_dir=16
    )
    cfr_121 = generate_full121_counterfactual_dir(
        rng, cat, catalog_prompts, catalog_meta, n_pairs=6, devs_per_pair=20
    )
    train_rows.extend(cfr_bal)
    train_rows.extend(cfr_121)

    # Zero-Leakage Audit!
    test_pref_set = set(ha._TEST_DEV_PREFIXES)
    test_knob_set = {k for pool in ha._TEST_KNOB_POOLS for k in pool}
    hdr_re = re.compile(r"^\[([^\]|]+)\|(?:M|S)\]", re.M)
    for cid, sp in catalog_prompts.items():
        if catalog_meta[cid]["mode"] != "real":
            for m in hdr_re.finditer(sp):
                assert m.group(1).strip().split("_", 1)[0] not in test_pref_set, f"DEV LEAK in {cid}"
            if catalog_meta[cid]["mode"] in ("anon_full", "cfr_compact", "cfr_swap"):
                for km in re.finditer(r"(?:^|;\s*)([A-Za-z0-9_.\-]+)=[^;\[]+\[", sp, re.M):
                    assert km.group(1) not in test_knob_set, f"KNOB LEAK in {cid}"
    print("[4/4] Zero-Leakage Audit PASSED!", flush=True)

    rng.shuffle(train_rows)
    used_cids = {r["catalog_id"] for r in train_rows} | {r["catalog_id"] for r in val_rows}
    cat_payload = {cid: {**catalog_meta[cid], "system_prompt": catalog_prompts[cid]} for cid in sorted(used_cids)}
    (out / "catalogs.json").write_text(json.dumps(cat_payload, ensure_ascii=False), encoding="utf-8")
    for fn, rows in [("train.jsonl", train_rows), ("val.jsonl", val_rows)]:
        with (out / fn).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "version": "v14_p2a_stage15_surgical",
        "elapsed_s": round(time.time() - t0, 1),
        "n_catalogs": len(cat_payload),
        "train_total": len(train_rows),
        "val_total": len(val_rows),
        "st_ultracab_pct": round(100.0 * st_ultra_cnt / max(st_tot_cnt, 1), 1),
        "task_dist": dict(Counter(r["task_type"] for r in train_rows)),
        "regime_dist": dict(Counter(r["regime"] for r in train_rows)),
        "min_rows_per_cat": min(Counter(r["catalog_id"] for r in train_rows).values()),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
