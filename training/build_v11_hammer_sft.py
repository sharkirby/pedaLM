#!/usr/bin/env python3
"""
Build V11 Hammer + Hard-Negative Card-Grounded SFT Dataset (Stage 3).

Upgrades over V10 Card SFT (`build_v10_card_sft.py`):
  1. Hard-Negative Contrastive Distractor Sampling (ROOT FIX for Stage 2 Scratch exposure bias!):
       - Uses upgraded `GearRAG v2.3` (within-slot Z + MMR) + empirical frequency-matched hard
         negative distractors so popular workhorse plugins (`GxSupersonic`, `GxPlexi`, `GxBlueAmp`,
         `GxCreamMachine`, `GxHotBox`, `CsChorus1`, `DragonflyRoom`, `ZamComp`, etc.) appear as
         NEGATIVE distractors just as frequently as positive targets.
       - Audits & logs `P(used | in_cards)` for top-20 workhorse plugins directly in `manifest.json`.
  2. Hammer 3-Regime Node & Knob Name Randomization (`50% Real / 35% AnonDev+L0Drop / 15% AnonFull+L0Drop`):
       - Teaches genuine Card-Psycho v2 reading independent of memorized plugin/knob names,
         using a strictly disjoint `train` alias namespace (zero overlap with `test` aliases!).
       - Skips anonymization on Single-Turn prompts that explicitly name a real hardware brand.
  3. Native `multi_turn_chat` 2-Way Compound EQ (`b4_chat_2way`: ~240 rows) + dedicated `GxSaturator`
     directional sub-bucket (~140 rows) to lock in 100% pass on ALL 5 real user bad cases
     (including `Funk7Turn` Turn 2 and `SS3_saturator_more_dist`).

Outputs:
  /data/local/guitar_oia_train/dataset/packed_qwen06b_v11_hammer_sp/{train.jsonl,val.jsonl,manifest.json}
  (Evaluates on the EXACT same zero-leakage `test_v10_bugfix_probe.jsonl` + V8 held-out test sets!)
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_level_calib as calib  # type: ignore
import lv2_engine_linux as eng  # type: ignore
import sp_dsl  # type: ignore
from build_v10_card_sft import (  # type: ignore
    SYSTEM_PROMPT_CARD_TEMPLATE,
    _band_delta_db,
    _board_plugins,
    _board_to_dsl,
    _check_cot_no_fake_knobs,
    _fix_schrammel_enabled,
    _fmt,
    _generate_bugfix_samples,
    _make_block,
    _reindex_slots,
    _render_metrics,
    _valid_clean_board,
)
from gear_rag import SlotStratifiedGearRAG  # type: ignore
from hammer_alias import HammerAliasMap, prompt_mentions_real_brand  # type: ignore
from pack_sft_dataset import format_multi_turn_user_msg  # type: ignore

V8_DIR = ROOT / "dataset" / "v8_multiturn_sp_dsl"
CARD_DIR = ROOT / "card_pipeline" / "out" / "cards_v2"
OUT_DIR = ROOT / "dataset" / "packed_qwen06b_v11_hammer_sp"


def format_hammer_system_prompt(
    rag: SlotStratifiedGearRAG,
    card_names: Sequence[str],
    hmap: HammerAliasMap,
    include_l0: bool = True,
    max_knobs: int = 6,
) -> str:
    bank = hmap.format_card_bank(rag, card_names, include_l0=include_l0, max_knobs=max_knobs)
    return SYSTEM_PROMPT_CARD_TEMPLATE.format(card_bank=bank)


def _board_to_aliased_dsl_fenced(
    board: Dict[str, Any],
    hmap: HammerAliasMap,
    keep_symbols: Optional[Set[str]] = None,
) -> str:
    raw_dsl = _board_to_dsl(board, keep_symbols=keep_symbols)
    al_dsl = hmap.alias_dsl_text(raw_dsl)
    return sp_dsl.format_sp_dsl_fenced(al_dsl)


def _sample_regime(rng: random.Random, allow_anon: bool = True, p_real: float = 0.50, p_dev: float = 0.35) -> str:
    if not allow_anon:
        return "real"
    u = rng.random()
    if u < p_real:
        return "real"
    if u < p_real + p_dev:
        return "anon_dev"
    return "anon_full"


def _build_hard_negative_st_cards(
    rag: SlotStratifiedGearRAG,
    query: str,
    inst: str,
    gt_plgs: List[str],
    slot_freq_pools: Dict[str, Tuple[List[str], List[float]]],
    rng: random.Random,
    k: int = 9,
) -> List[str]:
    """Retrieve K=9 cards with Hard-Negative Contrastive Distractor sampling.

    1. Starts from GearRAG v2.3 (`must_include=gt_plgs`).
    2. Replaces 55% of non-GT distractor slots with frequency-weighted workhorse plugins
       (same-slot or cross-slot popular amps/FX NOT in GT) so P(used | in_cards) is
       balanced across all popular plugins, eliminating the V10 `must_include` copy-all bias!
    """
    base_cards = rag.retrieve_scratch(query, instrument=inst, k=k, include_l0=True, must_include=gt_plgs, rng=None)
    gt_set = {rag.resolve_name(p) for p in gt_plgs if rag.resolve_name(p)}
    cards = list(base_cards)
    cur_set = set(cards)

    # Identify non-GT distractor indices
    dist_idxs = [i for i, nm in enumerate(cards) if nm not in gt_set]
    rng.shuffle(dist_idxs)

    # First ensure at least 1 strong same-slot amp distractor (not in GT) so model learns to pick 1 amp out of 2!
    gt_amps = [p for p in gt_set if p in rag.by_name and rag.by_name[p]["slot"] == "amp"]
    if gt_amps and dist_idxs:
        amp_pool, amp_w = slot_freq_pools.get("amp", ([], []))
        # Filter guitar vs bass appropriately
        cand_amps = [
            (nm, w) for nm, w in zip(amp_pool, amp_w)
            if nm not in cur_set and nm not in gt_set and (rag.is_bass_dev[nm] == (inst == "bass"))
        ]
        if cand_amps:
            # Find an existing amp distractor index if any, else first distractor index
            amp_di = next((i for i in dist_idxs if rag.by_name[cards[i]]["slot"] == "amp"), dist_idxs[0])
            names_a, ws_a = zip(*cand_amps)
            hn_amp = rng.choices(names_a, weights=ws_a, k=1)[0]
            cur_set.discard(cards[amp_di])
            cards[amp_di] = hn_amp
            cur_set.add(hn_amp)
            dist_idxs.remove(amp_di)

    # Replace ~55% of remaining distractors with frequency-weighted workhorse distractors in the same slot
    n_swap = max(1, int(round(0.55 * len(dist_idxs))))
    for di in dist_idxs[:n_swap]:
        old_nm = cards[di]
        sl = rag.by_name[old_nm]["slot"]
        sl_pool, sl_w = slot_freq_pools.get(sl, ([], []))
        cands = [
            (nm, w) for nm, w in zip(sl_pool, sl_w)
            if nm not in cur_set and nm not in gt_set and (sl not in ("amp", "cab") or rag.is_bass_dev[nm] == (inst == "bass"))
        ]
        if cands:
            names_c, ws_c = zip(*cands)
            hn = rng.choices(names_c, weights=ws_c, k=1)[0]
            cur_set.discard(old_nm)
            cards[di] = hn
            cur_set.add(hn)

    rng.shuffle(cards)
    return cards


def _generate_extra_v11_bugfix(
    pool_boards: List[Dict[str, Any]],
    host: eng.LV2LinuxEngine,
    rag: SlotStratifiedGearRAG,
    rng: random.Random,
    n_chat_2way: int = 240,
    n_sat_dir: int = 140,
) -> Tuple[List[Dict[str, Any]], Counter]:
    """Generate native `multi_turn_chat` 2-way EQ rows + dedicated `GxSaturator` directional rows."""
    out: List[Dict[str, Any]] = []
    counts: Counter = Counter()
    pool = list(pool_boards)
    rng.shuffle(pool)

    # 1) Native multi_turn_chat 2-Way Compound EQ (fixes Funk7Turn Turn 2!)
    gxcab_names = ("GxCabAC30", "GxCabTwin", "GxCabMarshall", "GxCabBassman", "GxCabMesa", "GxCabHighGain")
    eq_prompts_dn_up = [
        "低频低一点，高频要很亮很突出",
        "低频收紧一些，高频再亮更突出",
        "低频降一点，高频提亮更有穿透力",
        "低频少点别太轰，高频要清脆明亮突出",
    ]
    eq_prompts_up_dn = [
        "低频厚重一点，高频收暗别太刺耳",
        "低频多给点厚度，高频柔和一些",
    ]
    for idx in range(n_chat_2way * 3):
        if counts["b4_chat_2way"] >= n_chat_2way:
            break
        entry = pool[idx % len(pool)]
        b0 = _reindex_slots(entry["board"])
        inst_f = str(entry.get("instrument_family", "electric guitar"))
        st = str(entry.get("style_bucket", "guitar_clean"))
        inst = "bass" if "bass" in inst_f.lower() else "guitar"
        di_key = calib.select_di_key(inst_f, st)

        # Ensure ~60% feature GxCab* (like GxCabAC30 in Funk7Turn) and ~40% feature Amp EQ (GxSupersonic/GxPlexi/GxBlueAmp)
        cab_i = next((i for i, b in enumerate(b0["blocks"]) if b["plugin"] in gxcab_names), None)
        amp_i = next((i for i, b in enumerate(b0["blocks"]) if b["plugin"] in ("GxSupersonic", "GxPlexi", "GxSVT", "GxBlueAmp")), None)

        if cab_i is None and idx % 2 == 0 and inst == "guitar":
            # Swap GxUltraCab -> random GxCab* (e.g. GxCabAC30/Twin/Marshall) for rich cab EQ chat diversity
            uc_i = next((i for i, b in enumerate(b0["blocks"]) if b["plugin"] == "GxUltraCab"), None)
            if uc_i is not None:
                c_nm = rng.choice(gxcab_names)
                b0["blocks"][uc_i] = _make_block(
                    host, c_nm, {"CBass": round(rng.uniform(-1.0, 2.5), 1), "CTreble": round(rng.uniform(-1.0, 2.0), 1)},
                    slot=uc_i + 1, role="cabinet",
                )
                cab_i = uc_i

        m0 = _render_metrics(b0, di_key)
        if m0 is None:
            continue
        b1 = copy.deepcopy(b0)
        keep: Set[str] = set()
        if cab_i is not None:
            cb = b1["blocks"][cab_i]
            cb0 = float(cb["params"].get("CBass", 0.0))
            ct0 = float(cb["params"].get("CTreble", 0.0))
            dn_up = rng.random() < 0.78
            if dn_up:
                cb1 = round(max(-9.0, cb0 - rng.uniform(4.0, 7.0)), 2)
                ct1 = round(min(9.0, ct0 + rng.uniform(3.8, 6.5)), 2)
                u1 = rng.choice(eq_prompts_dn_up)
                cot = (
                    f"乐手同时要求收紧低频并大幅提亮高频，两个旋钮必须一起调到位。对照声学卡只调 {cb['plugin']}："
                    f"将 CBass 从 {_fmt(cb0)} 降至 {cb1} 收紧低频，同时将 CTreble 从 {_fmt(ct0)} 提至 {ct1} 突出高频穿透力；"
                    f"其余单块（{'、'.join(b['plugin'] for i, b in enumerate(b0['blocks']) if i != cab_i)}）全部原样不动。"
                )
            else:
                cb1 = round(min(9.0, cb0 + rng.uniform(3.8, 6.5)), 2)
                ct1 = round(max(-9.0, ct0 - rng.uniform(3.8, 6.5)), 2)
                u1 = rng.choice(eq_prompts_up_dn)
                cot = (
                    f"需要同时增厚低频并柔化高频。对照声学卡修改 {cb['plugin']}：将 CBass 从 {_fmt(cb0)} 升至 {cb1} 增加低频厚度，"
                    f"同时把 CTreble 从 {_fmt(ct0)} 降至 {ct1} 削弱刺耳高频；其余单块原样保留。"
                )
            cb["params"]["CBass"] = cb1
            cb["params"]["CTreble"] = ct1
            keep = {"CBass", "CTreble"}
        elif amp_i is not None:
            ab = b1["blocks"][amp_i]
            plg = ab["plugin"]
            if plg == "GxBlueAmp":
                v0, t0 = float(ab["params"].get("VOLUME", 0.55)), float(ab["params"].get("TONE", 0.45))
                v1 = round(max(0.18, v0 - rng.uniform(0.18, 0.30)), 2)
                t1 = round(min(0.92, t0 + rng.uniform(0.24, 0.38)), 2)
                ab["params"]["VOLUME"] = v1
                ab["params"]["TONE"] = t1
                u1 = "失真感收轻一点，同时高频再亮一些"
                cot = (
                    f"对照声学卡，{plg} 用 VOLUME 控饱和过载、TONE 控明亮度。我将 VOLUME 从 {_fmt(v0)} 降至 {v1} 收轻失真，"
                    f"同时把 TONE 从 {_fmt(t0)} 提至 {t1} 提亮高频；其余单块全部原样不动。"
                )
                keep = {"VOLUME", "TONE"}
            else:
                bs0, tr0 = float(ab["params"].get("BASS", 0.5)), float(ab["params"].get("TREBLE", 0.5))
                bs1 = round(max(0.08, bs0 - rng.uniform(0.26, 0.42)), 2)
                tr1 = round(min(0.95, tr0 + rng.uniform(0.26, 0.42)), 2)
                ab["params"]["BASS"] = bs1
                ab["params"]["TREBLE"] = tr1
                u1 = rng.choice(eq_prompts_dn_up)
                cot = (
                    f"需要同时降低频和提亮高频，两项调整一起完成。对照声学卡修改 {plg}：将 BASS 从 {_fmt(bs0)} 降至 {bs1}，"
                    f"同时把 TREBLE 从 {_fmt(tr0)} 提至 {tr1}；其余单块原样保留。"
                )
                keep = {"BASS", "TREBLE"}
        else:
            continue

        m1 = _render_metrics(b1, di_key)
        if m1 is None:
            continue
        u0 = str(entry.get("user_prompt") or "做一个清脆紧致的电吉他音色").strip()
        out.append({
            "id": f"v11_train_b4chat_{counts['b4_chat_2way']:04d}",
            "task_type": "multi_turn_chat_bugfix",
            "bug_bucket": "b4_chat_2way",
            "instrument": inst,
            "prev_board": b0,
            "tgt_board": b1,
            "u0": u0,
            "u1": u1,
            "cot": cot,
            "keep_syms": keep,
        })
        counts["b4_chat_2way"] += 1

    # 2) Dedicated GxSaturator directional rows (standalone + in-chain, 1-step & chat!)
    sat_up_qs = ["失真度不够", "失真度不够，颗粒再凶一点", "过载太轻了，饱和度拉高些", "再脏一点，失真度提上去"]
    sat_dn_qs = ["失真太重了，收干净一点", "过载少一点，别那么炸"]
    for idx in range(n_sat_dir * 2):
        if counts["b5_saturator_dir"] >= n_sat_dir:
            break
        more = (idx % 4 != 3)  # 75% saturation-up, 25% saturation-down
        s0 = round(rng.uniform(22.0, 56.0), 1) if more else round(rng.uniform(62.0, 92.0), 1)
        i0 = round(rng.uniform(3.5, 8.2), 1) if more else round(rng.uniform(6.5, 9.5), 1)
        s1 = round(min(98.0, s0 + rng.uniform(18.0, 36.0)), 1) if more else round(max(12.0, s0 - rng.uniform(20.0, 36.0)), 1)
        i1 = round(min(10.0, i0 + rng.uniform(1.0, 2.2)), 1) if more else round(max(1.5, i0 - rng.uniform(1.5, 3.0)), 1)
        if idx % 2 == 0:
            b0 = {"topology": "serial", "blocks": [_make_block(host, "GxSaturator", {"INTENSITY": i0, "SATURATE": s0}, slot=1, role="preamp_overdrive")]}
            b1 = {"topology": "serial", "blocks": [_make_block(host, "GxSaturator", {"INTENSITY": i1, "SATURATE": s1}, slot=1, role="preamp_overdrive")]}
        else:
            entry = pool[idx % len(pool)]
            cab_blk = _make_block(host, "GxUltraCab", {"MIDS": 0.55, "TOP": 0.52}, slot=2, role="cabinet")
            b0 = {"topology": "serial", "blocks": [_make_block(host, "GxSaturator", {"INTENSITY": i0, "SATURATE": s0}, slot=1, role="preamp_overdrive"), cab_blk]}
            b1 = {"topology": "serial", "blocks": [_make_block(host, "GxSaturator", {"INTENSITY": i1, "SATURATE": s1}, slot=1, role="preamp_overdrive"), copy.deepcopy(cab_blk)]}
        di_key = calib.select_di_key("electric guitar", "rock")
        if _render_metrics(b0, di_key) is None or _render_metrics(b1, di_key) is None:
            continue
        q = rng.choice(sat_up_qs if more else sat_dn_qs)
        cot = (
            f"对照声学卡，GxSaturator 的 SATURATE 和 INTENSITY 都是正向饱和过载旋钮（数值越大失真越重）。"
            f"因此我将 SATURATE 从 {_fmt(s0)} {'提' if more else '降'}至 {s1}，并将 INTENSITY 从 {_fmt(i0)} {'提' if more else '降'}至 {i1}，"
            f"{'直接增强失真颗粒与饱和度' if more else '收轻过载感让音色更干净'}；其余部分保持原样不动。"
        )
        out.append({
            "id": f"v11_train_sat_{counts['b5_saturator_dir']:04d}",
            "task_type": "multi_turn_chat_bugfix" if (idx % 3 == 0) else "multi_turn_bugfix",
            "bug_bucket": "b5_saturator_dir",
            "instrument": "guitar",
            "prev_board": b0,
            "tgt_board": b1,
            "u0": "做个日系常用的crunchy过载音色",
            "u1": q,
            "cot": cot,
            "keep_syms": {"SATURATE", "INTENSITY"},
        })
        counts["b5_saturator_dir"] += 1

    return out, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v8-dir", default=str(V8_DIR))
    ap.add_argument("--card-dir", default=str(CARD_DIR))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--p-real", type=float, default=0.50)
    ap.add_argument("--p-anon-dev", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    v8 = Path(args.v8_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rag = SlotStratifiedGearRAG(args.card_dir)
    host = eng.LV2LinuxEngine(force_rebuild=False)

    # Zero-leakage forbidden board IDs from val + test
    forbidden_bids: Set[str] = set()
    for fn in ("val_single_turn.jsonl", "test_single_turn.jsonl", "val_multi_turn.jsonl", "test_multi_turn.jsonl",
               "test_if_mt_v8_probe.jsonl", "test_kturn_v8_probe.jsonl"):
        fp = v8 / fn
        if not fp.exists():
            continue
        for line in fp.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            for k in ("board_id", "source_board_id"):
                if r.get(k):
                    forbidden_bids.add(str(r[k]))

    # Pass 0: Compute empirical train plugin frequencies per slot for Hard-Negative distractor sampling!
    raw_st_train = [json.loads(l) for l in (v8 / "train_single_turn.jsonl").open(encoding="utf-8") if l.strip()]
    plg_freq: Counter = Counter()
    for r in raw_st_train:
        for b in (r["target_pedalboard_json"].get("blocks") or []):
            rn = rag.resolve_name(b.get("plugin", ""))
            if rn:
                plg_freq[rn] += 1
    slot_freq_pools: Dict[str, Tuple[List[str], List[float]]] = {}
    for sl, nms in rag.by_slot.items():
        # Smooth frequency with +5 so rare plugins also get sampled, while workhorses get strong hard-negative weight!
        ws = [float(plg_freq.get(nm, 0) + 5) ** 0.75 for nm in nms]
        slot_freq_pools[sl] = (list(nms), ws)

    stats: Counter = Counter()
    regime_counts: Counter = Counter()
    st_in_cards_cnt: Counter = Counter()
    st_used_cnt: Counter = Counter()
    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []

    def _pack_st(src_path: Path, split: str, dest: List[Dict[str, Any]], is_train: bool):
        pool_out = []
        for line in src_path.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            b = _fix_schrammel_enabled(r["target_pedalboard_json"])
            if not _valid_clean_board(b, host, rag):
                stats[f"{split}_st_drop_invalid"] += 1
                continue
            cot = str(r.get("target_cot") or "").strip()
            if not _check_cot_no_fake_knobs(cot, b, rag):
                stats[f"{split}_st_drop_fake_knob"] += 1
                continue
            inst = "bass" if "bass" in str(r.get("instrument_family", "")).lower() else "guitar"
            plgs = _board_plugins(b)
            q_str = r["user_prompt"].strip()

            if is_train:
                cards = _build_hard_negative_st_cards(rag, q_str, inst, plgs, slot_freq_pools, rng, k=9)
                for cnm in cards:
                    st_in_cards_cnt[cnm] += 1
                for pnm in set(plgs):
                    st_used_cnt[pnm] += 1
                allow_anon = not prompt_mentions_real_brand(q_str)
                mode = _sample_regime(rng, allow_anon=allow_anon, p_real=args.p_real, p_dev=args.p_anon_dev)
            else:
                cards = _build_hard_negative_st_cards(rag, q_str, inst, plgs, slot_freq_pools, random.Random(hash(r["sample_id"]) & 0xFFFF), k=9)
                mode = "real"

            hmap = HammerAliasMap.sample(cards, rag.by_name, rng if is_train else random.Random(hash(r["sample_id"]) & 0xFFFF), mode=mode, namespace="train")
            if is_train:
                regime_counts[f"st_{mode}"] += 1

            sys_p = format_hammer_system_prompt(rag, cards, hmap, include_l0=(mode == "real"), max_knobs=6)
            cot_out = hmap.alias_cot_text(cot, involved_devs=plgs)
            dsl_out = _board_to_aliased_dsl_fenced(b, hmap)
            dest.append({
                "id": r["sample_id"],
                "task_type": "single_turn",
                "split": split,
                "hammer_mode": mode,
                "prompt": [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": q_str},
                ],
                "completion": [{"role": "assistant", "content": f"<think>\n{cot_out}\n</think>\n{dsl_out}"}],
            })
            stats[f"{split}_st_kept"] += 1
            bid = str(r.get("board_id") or "")
            if (not is_train) or (bid not in forbidden_bids):
                pool_out.append({
                    "board": b,
                    "user_prompt": q_str,
                    "instrument_family": r.get("instrument_family", "electric guitar"),
                    "style_bucket": r.get("style_bucket", "guitar_clean"),
                    "board_id": bid,
                })
        return pool_out

    def _pack_mt_1step(src_path: Path, split: str, dest: List[Dict[str, Any]], is_train: bool):
        for line in src_path.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            pb = _fix_schrammel_enabled(r["prev_pedalboard_json"])
            ub = _fix_schrammel_enabled(r["updated_pedalboard_json"])
            if not _valid_clean_board(pb, host, rag) or not _valid_clean_board(ub, host, rag):
                stats[f"{split}_mt_drop_invalid"] += 1
                continue
            cot = str(r.get("target_delta_cot") or "").strip()
            if not _check_cot_no_fake_knobs(cot, ub, rag):
                stats[f"{split}_mt_drop_fake_knob"] += 1
                continue
            inst = "bass" if "bass" in str(r.get("instrument_family", "")).lower() else "guitar"
            prev_plgs, tgt_plgs = _board_plugins(pb), _board_plugins(ub)
            dist_k = 2 if (is_train and set(tgt_plgs).issubset(set(prev_plgs)) and rng.random() < 0.45) else 0
            local_rng = rng if is_train else random.Random(hash(r["pair_id"]) & 0xFFFF)
            cards = rag.retrieve_multiturn(
                r["user_followup"], prev_plgs, instrument=inst, k_add=3, max_total=9,
                include_distractors=dist_k, must_include=tgt_plgs, rng=local_rng,
            )
            allow_anon = is_train and (not prompt_mentions_real_brand(r["user_followup"]))
            mode = _sample_regime(rng, allow_anon=allow_anon, p_real=args.p_real, p_dev=args.p_anon_dev) if is_train else "real"
            hmap = HammerAliasMap.sample(cards, rag.by_name, local_rng, mode=mode, namespace="train")
            if is_train:
                regime_counts[f"mt_{mode}"] += 1

            sys_p = format_hammer_system_prompt(rag, cards, hmap, include_l0=(mode == "real"), max_knobs=6)
            prev_al_dsl = hmap.alias_dsl_text(_board_to_dsl(pb))
            user_msg = f"当前 LV2 音色链：\n```dsl\n{prev_al_dsl}\n```\n\n修改需求：{r['user_followup'].strip()}"
            cot_out = hmap.alias_cot_text(cot, involved_devs=list(set(prev_plgs + tgt_plgs)))
            dsl_out = _board_to_aliased_dsl_fenced(ub, hmap)
            dest.append({
                "id": r["pair_id"],
                "task_type": "multi_turn_1step",
                "split": split,
                "hammer_mode": mode,
                "prompt": [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": user_msg},
                ],
                "completion": [{"role": "assistant", "content": f"<think>\n{cot_out}\n</think>\n{dsl_out}"}],
            })
            stats[f"{split}_mt_kept"] += 1

    def _pack_kturn(src_path: Path, split: str, dest: List[Dict[str, Any]]):
        for line in src_path.open(encoding="utf-8"):
            if not line.strip():
                continue
            ep = json.loads(line)
            turns = ep.get("turns") or []
            if len(turns) < 2:
                continue
            inst = "bass" if "bass" in str(ep.get("instrument_family", "")).lower() else "guitar"
            # Pre-validate all turns in episode
            ep_boards, ep_cots, all_ep_plgs = [], [], set()
            ok_ep = True
            any_brand = False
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
                stats[f"{split}_kturn_ep_dropped"] += 1
                continue

            mode = _sample_regime(rng, allow_anon=(not any_brand), p_real=args.p_real, p_dev=args.p_anon_dev)
            hist_raw: List[Tuple[str, Dict[str, Any]]] = []
            prev_plgs: List[str] = []
            for ti, (tr, b, cot) in enumerate(zip(turns, ep_boards, ep_cots)):
                cur_plgs = _board_plugins(b)
                if ti >= 1:
                    dist_k = 2 if (set(cur_plgs).issubset(set(prev_plgs)) and rng.random() < 0.45) else 0
                    cards = rag.retrieve_multiturn(
                        tr["user"], prev_plgs, instrument=inst, k_add=3, max_total=9,
                        include_distractors=dist_k, must_include=cur_plgs, rng=rng,
                    )
                    # Ensure every plugin mentioned across history is in alias map consistently!
                    all_needed = list(dict.fromkeys(list(cards) + list(all_ep_plgs)))
                    hmap = HammerAliasMap.sample(all_needed, rag.by_name, rng, mode=mode, namespace="train")
                    regime_counts[f"kt_{mode}"] += 1
                    sys_p = format_hammer_system_prompt(rag, cards, hmap, include_l0=(mode == "real"), max_knobs=6)
                    hist_msgs: List[Dict[str, str]] = []
                    for hu, hb in hist_raw:
                        hist_msgs.append({"role": "user", "content": hu})
                        hist_msgs.append({"role": "assistant", "content": _board_to_aliased_dsl_fenced(hb, hmap)})
                    cot_out = hmap.alias_cot_text(cot, involved_devs=list(all_ep_plgs))
                    dsl_out = _board_to_aliased_dsl_fenced(b, hmap)
                    dest.append({
                        "id": f"{ep['episode_id']}_t{ti}",
                        "task_type": "multi_turn_chat",
                        "split": split,
                        "hammer_mode": mode,
                        "prompt": [{"role": "system", "content": sys_p}] + hist_msgs + [{"role": "user", "content": tr["user"].strip()}],
                        "completion": [{"role": "assistant", "content": f"<think>\n{cot_out}\n</think>\n{dsl_out}"}],
                    })
                    stats[f"{split}_kturn_kept"] += 1
                hist_raw.append((tr["user"].strip(), b))
                prev_plgs = cur_plgs

    def _hammerize_bugfix_row(r: Dict[str, Any]) -> Dict[str, Any]:
        """Apply Hammer 3-regime aliasing cleanly onto any V10 bug-fix training row."""
        prev_b = r["prev_pedalboard_json"]
        tgt_b = r["updated_pedalboard_json"]
        cards = list(r["card_names"])
        prev_plgs, tgt_plgs = _board_plugins(prev_b), _board_plugins(tgt_b)
        allow_anon = not prompt_mentions_real_brand(r["user_followup"])
        mode = _sample_regime(rng, allow_anon=allow_anon, p_real=args.p_real, p_dev=args.p_anon_dev)
        regime_counts[f"bf_{mode}"] += 1
        if mode == "real":
            return r

        hmap = HammerAliasMap.sample(cards, rag.by_name, rng, mode=mode, namespace="train")
        sys_p = format_hammer_system_prompt(rag, cards, hmap, include_l0=False, max_knobs=6)
        new_prompt = [{"role": "system", "content": sys_p}]
        for m in r["prompt"][1:]:
            c = m["content"]
            if "```dsl" in c:
                # Alias any fenced DSL blocks inside user/assistant messages
                def _repl(match):
                    return "```dsl\n" + hmap.alias_dsl_text(match.group(1)) + "\n```"
                c = re.sub(r"```dsl\n(.*?)\n```", _repl, c, flags=re.S)
            new_prompt.append({"role": m["role"], "content": c})

        comp_raw = r["completion"][0]["content"]
        m_th = re.search(r"<think>\n?(.*?)\n?</think>", comp_raw, flags=re.S)
        cot_raw = m_th.group(1).strip() if m_th else ""
        cot_al = hmap.alias_cot_text(cot_raw, involved_devs=list(set(prev_plgs + tgt_plgs)))
        m_dsl = re.search(r"```dsl\n(.*?)\n```", comp_raw, flags=re.S)
        dsl_al = hmap.alias_dsl_text(m_dsl.group(1)) if m_dsl else ""
        return {
            "id": r["id"],
            "task_type": r["task_type"],
            "split": r["split"],
            "hammer_mode": mode,
            "prompt": new_prompt,
            "completion": [{"role": "assistant", "content": f"<think>\n{cot_al}\n</think>\n```dsl\n{dsl_al}\n```"}],
        }

    print("[1/4] Re-grounding V8 ST + MT + K-Turn with Hard-Negative GearRAG v2.3 + Hammer 3-Regime ...", flush=True)
    train_board_pool = _pack_st(v8 / "train_single_turn.jsonl", "train", train_rows, is_train=True)
    _pack_mt_1step(v8 / "train_multi_turn.jsonl", "train", train_rows, is_train=True)
    _pack_kturn(v8 / "train_kturn_dialogues.jsonl", "train", train_rows)

    val_board_pool = _pack_st(v8 / "val_single_turn.jsonl", "val", val_rows, is_train=False)
    _pack_mt_1step(v8 / "val_multi_turn.jsonl", "val", val_rows, is_train=False)
    print(f"  Re-grounded V8 base: train={len(train_rows)} val={len(val_rows)} (elapsed {time.time()-t0:.1f}s)", flush=True)

    print("[2/4] Generating LV2-verified V10 bug-fix buckets + V11 chat 2-way EQ & GxSaturator rows ...", flush=True)
    bf_train_raw, bf_tr_counts = _generate_bugfix_samples(train_board_pool, host, rag, rng, scale=1.0, split_tag="train")
    bf_train = [_hammerize_bugfix_row(r) for r in bf_train_raw]

    extra_raw, extra_counts = _generate_extra_v11_bugfix(train_board_pool, host, rag, rng, n_chat_2way=240, n_sat_dir=140)
    extra_packed: List[Dict[str, Any]] = []
    for er in extra_raw:
        prev_plgs, tgt_plgs = _board_plugins(er["prev_board"]), _board_plugins(er["tgt_board"])
        cards = rag.retrieve_multiturn(
            er["u1"], prev_plgs, instrument=er["instrument"], k_add=2, max_total=9,
            include_distractors=(2 if rng.random() < 0.4 else 0), must_include=tgt_plgs, rng=rng,
        )
        mode = _sample_regime(rng, allow_anon=True, p_real=args.p_real, p_dev=args.p_anon_dev)
        regime_counts[f"ex_{mode}"] += 1
        hmap = HammerAliasMap.sample(cards, rag.by_name, rng, mode=mode, namespace="train")
        sys_p = format_hammer_system_prompt(rag, cards, hmap, include_l0=(mode == "real"), max_knobs=6)
        keep_m = er["keep_syms"]
        if er["task_type"] == "multi_turn_chat_bugfix":
            p_msgs = [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": er["u0"]},
                {"role": "assistant", "content": _board_to_aliased_dsl_fenced(er["prev_board"], hmap, keep_symbols=keep_m)},
                {"role": "user", "content": er["u1"]},
            ]
        else:
            prev_al_dsl = hmap.alias_dsl_text(_board_to_dsl(er["prev_board"], keep_symbols=keep_m))
            p_msgs = [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": f"当前 LV2 音色链：\n```dsl\n{prev_al_dsl}\n```\n\n修改需求：{er['u1']}"},
            ]
        cot_al = hmap.alias_cot_text(er["cot"], involved_devs=list(set(prev_plgs + tgt_plgs)))
        dsl_al = _board_to_aliased_dsl_fenced(er["tgt_board"], hmap, keep_symbols=keep_m)
        extra_packed.append({
            "id": er["id"],
            "task_type": er["task_type"],
            "split": "train",
            "hammer_mode": mode,
            "prompt": p_msgs,
            "completion": [{"role": "assistant", "content": f"<think>\n{cot_al}\n</think>\n{dsl_al}"}],
        })

    print(f"  BugFix base={len(bf_train)} {dict(bf_tr_counts)} + V11 extra={len(extra_packed)} {dict(extra_counts)} (elapsed {time.time()-t0:.1f}s)", flush=True)

    print("[3/4] Generating val bug-fix rows & computing Hard-Negative P(used | in_cards) audit ...", flush=True)
    bf_val, bf_val_counts = _generate_bugfix_samples(val_board_pool, host, rag, random.Random(args.seed + 101), scale=0.05, split_tag="val")

    def _clean_trl(r: Dict[str, Any]) -> Dict[str, Any]:
        return {"id": r["id"], "task_type": r["task_type"], "split": r["split"], "prompt": r["prompt"], "completion": r["completion"]}

    all_train = [_clean_trl(r) for r in train_rows] + [_clean_trl(r) for r in bf_train] + [_clean_trl(r) for r in extra_packed]
    rng.shuffle(all_train)
    all_val = [_clean_trl(r) for r in val_rows] + [_clean_trl(r) for r in bf_val]

    # Hard-Negative exposure-bias audit on top-15 workhorse plugins!
    top15 = [nm for nm, _ in plg_freq.most_common(15)]
    hn_audit = {}
    for nm in top15:
        inc = st_in_cards_cnt.get(nm, 0)
        usd = st_used_cnt.get(nm, 0)
        hn_audit[nm] = {"in_cards": inc, "used": usd, "p_used_given_card": round(usd / max(inc, 1), 3)}

    print(f"[4/4] Writing V11 Hammer dataset to {out} (train={len(all_train)}, val={len(all_val)}) ...", flush=True)
    with open(out / "train.jsonl", "w", encoding="utf-8") as f:
        for r in all_train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "val.jsonl", "w", encoding="utf-8") as f:
        for r in all_val:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Exact token length stats (fixes transformers v5 BatchEncoding return!)
    tok_stats = {}
    for mp in (ROOT / "checkpoints" / "qwen3_0.6b_grpo_v10_card_auraloss", Path("/data/local/models/Qwen3-0.6B")):
        if mp.exists():
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(str(mp))
            sample = rng.sample(all_train, min(500, len(all_train)))
            lens = []
            for r in sample:
                enc = tok.apply_chat_template(r["prompt"] + r["completion"], tokenize=True, add_generation_prompt=False)
                ids = enc["input_ids"] if isinstance(enc, dict) or hasattr(enc, "keys") else enc
                lens.append(len(ids))
            lens.sort()
            tok_stats = {
                "n": len(lens),
                "min": lens[0],
                "median": lens[len(lens) // 2],
                "mean": round(sum(lens) / len(lens), 1),
                "p95": lens[int(0.95 * len(lens))],
                "p99": lens[int(0.99 * len(lens))],
                "max": lens[-1],
                "pct_over_4096": round(100.0 * sum(1 for x in lens if x > 4096) / len(lens), 2),
            }
            break

    manifest = {
        "version": "v11_hammer_hardneg_stage3",
        "elapsed_s": round(time.time() - t0, 1),
        "hammer_mix": {"p_real": args.p_real, "p_anon_dev": args.p_anon_dev, "p_anon_full": round(1.0 - args.p_real - args.p_anon_dev, 2)},
        "regime_counts": dict(sorted(regime_counts.items())),
        "counts": {
            "train_total": len(all_train),
            "val_total": len(all_val),
            "train_bugfix_base": len(bf_train),
            "train_v11_extra": len(extra_packed),
            "train_bugfix_breakdown": {**dict(bf_tr_counts), **dict(extra_counts)},
            "val_bugfix_breakdown": dict(bf_val_counts),
        },
        "v8_reground_stats": dict(stats),
        "hard_negative_st_audit_top15": hn_audit,
        "token_len_sample500": tok_stats,
        "zero_leakage_forbidden_board_ids": len(forbidden_bids),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
