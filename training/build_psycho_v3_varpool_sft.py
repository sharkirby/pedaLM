#!/usr/bin/env python3
"""Build Stage-1 Clean De-Biased Psycho-Card v3 + Variable-Size Random Pool + Astra-Winners SFT Dataset.

Key Scientific Upgrades over v2:
  1. Uses Psycho-Card v3 (`cards_v3/profiles_psycho.jsonl`):
       - Probed on Multi-Style Real-Performance Guitar/Bass DI Bank (CC0 `Julian-br/GuitarJam` + User DIs)
         calibrated to nominal -26.0 dBFS Active-RMS + neutral reference cab IR (`neutral_ref_cab_ir.wav`).
       - Universal slot-agnostic AudioCommons 7-Attribute + Zacharakis + Sound Wheel descriptors &
         variance-driven continuous TopIndex (ZERO brittle 3-tier amp gain schema!).
  2. High-Quality, Zero-Bias, Zero-Leakage Data Sources:
       - Recalls ALL clean (0 unseen-12 plugins) `v13_acoustic_tournament` Astra Blind-Ear Single-Turn winners
         (balanced across Clean/Funk/Jazz/Blues/Rock/Metal/Ambient/Bass, mean 8.55/10), mixed ~55/45 with
         deduplicated clean community ST chains (`train_single_turn.jsonl`).
       - Strips default-valued knobs (`<= 1.5%` of span from default) on Single-Turn boards so the model
         outputs ONLY deviated core knobs instead of dumping 8 default values verbatim.
       - Strictly ZERO `BugFix / Funk7Turn / SS1-4` user-badcase patches and ZERO Unseen-12 LV2 plugins.
  3. Variable-Size Random Device Pools (`K in [20, 109]`, GT devices ALWAYS preserved, distractors randomly
     added/dropped + shuffled) across BOTH real-name AND Hammer-v2 catalogs:
       - ~53% Real-Name (`canon_109` + `varpool_real` K=24..102) preserving full L0 (styles/artists) +
         AudioCommons v3 psycho tags + natural musical `<think>` for genuine style/psychoacoustic recall.
       - ~47% Affine + Hammer-v2 ICLR'25 (`varpool_affine_real`, `hammer_iclr25_dev`, `hammer_iclr25_full`,
         `paired_cfr_affine`, K=20..92) for zero-shot unseen gear & inverted-knob polarity mastery.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import sp_dsl  # type: ignore
from dense_catalog_v12 import SLOT_ORDER  # type: ignore
from dense_catalog_v13 import DenseCatalogV13  # type: ignore
from hammer_alias import (  # type: ignore
    HammerAliasMap,
    _AFFINE_TARGET_RANGES,
    build_hammer_v2_grounded_cot,
    prompt_mentions_real_brand,
)

CARD_DIR_V3 = ROOT / "card_pipeline/out/cards_v3"
HOLDOUT_META = ROOT / "dataset/unseen_benchmarks/unseen_lv2_holdout_meta.json"
V13_PACK_TRAIN = ROOT / "dataset/packed_qwen06b_v13_acoustic_sp/train.jsonl"
ST_PATH = ROOT / "dataset/v8_multiturn_sp_dsl/train_single_turn.jsonl"
MT_PATH = ROOT / "dataset/v8_multiturn_sp_dsl/train_multi_turn.jsonl"
JAC_PATH = ROOT / "dataset/v14_2_jacobian_bank_v2/manifold_llm_user_bank.jsonl"
DEFAULT_OUT = ROOT / "dataset/packed_qwen06b_v14_2_psycho_v3_varpool_sp"


def _load_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _fmt_num(v: Any) -> str:
    if isinstance(v, (int, float)):
        fv = float(v)
        if abs(fv) < 1e-5:
            return "0"
        s = f"{fv:.3f}".rstrip("0").rstrip(".")
        return "0" if s in ("", "-0") else s
    return str(v)


def _board_to_dsl(board: Dict[str, Any]) -> str:
    lines: List[str] = []
    for blk in board.get("blocks") or []:
        nm = str(blk.get("plugin", "")).strip()
        ps = blk.get("params") or {}
        if ps:
            args = ", ".join(f"{k}={_fmt_num(v)}" for k, v in ps.items())
            lines.append(f"{nm}({args})")
        else:
            lines.append(f"{nm}()")
    return "\n".join(lines)


def _board_plugins(board: Optional[Dict[str, Any]]) -> Set[str]:
    if not board:
        return set()
    return {str(b.get("plugin", "")).strip() for b in (board.get("blocks") or []) if b.get("plugin")}


def _sanitize_board(
    board: Dict[str, Any],
    cat_by_name: Dict[str, Dict[str, Any]],
    strip_defaults: bool = False,
) -> Optional[Dict[str, Any]]:
    """Keep serial boards whose plugins & params exist verbatim; optionally strip near-default knobs."""
    if not board or not board.get("blocks"):
        return None
    if board.get("topology") == "sp_tree":
        return None
    clean_blocks = []
    for blk in board["blocks"]:
        nm = str(blk.get("plugin", "")).strip()
        if nm not in cat_by_name:
            return None
        prof = cat_by_name[nm]
        kmap = {k["symbol"]: k for k in (prof.get("knobs") or [])}
        req_en = (prof.get("requires_enable") or {}).get("symbol")
        ps = blk.get("params") or {}
        clean_ps: Dict[str, float] = {}
        for k, v in ps.items():
            if k not in kmap or not isinstance(v, (int, float)):
                continue
            fv = float(v)
            if strip_defaults and k != req_en:
                ko = kmap[k]
                lo, hi, df = float(ko.get("min", 0.0)), float(ko.get("max", 1.0)), float(ko.get("default", 0.0))
                span = max(abs(hi - lo), 1e-6)
                if abs(fv - df) <= 0.015 * span:
                    continue
            clean_ps[k] = fv
        clean_blocks.append({"plugin": nm, "params": clean_ps})
    return {"topology": "serial", "blocks": clean_blocks}


def _strip_think_tags(txt: str) -> str:
    t = (txt or "").strip()
    t = re.sub(r"^<think>\s*", "", t)
    t = re.sub(r"\s*</think>$", "", t)
    return t.strip()


def _extract_think(completion: str) -> str:
    m = re.search(r"<think>(.*?)</think>", completion or "", flags=re.S)
    return m.group(1).strip() if m else ""


def _make_st_row(
    row_id: str,
    cid: str,
    regime: str,
    st: Dict[str, Any],
    hmap: HammerAliasMap,
    cat_by_name: Dict[str, Dict[str, Any]],
    use_grounded_cot: bool,
) -> Dict[str, Any]:
    b_real = st["board"]
    b_al = hmap.alias_board(b_real)
    dsl_al = _board_to_dsl(b_al)
    if use_grounded_cot or hmap.mode != "real" or bool(hmap.knob_affine):
        think = build_hammer_v2_grounded_cot(b_real, hmap, cat_by_name, prev_board_real=None)
    else:
        raw_cot = _strip_think_tags(st.get("cot") or "")
        think = f"<think>\n{raw_cot}\n</think>" if raw_cot else build_hammer_v2_grounded_cot(b_real, hmap, cat_by_name)
    completion = f"{think}\n```dsl\n{dsl_al}\n```"
    return {
        "id": row_id,
        "task_type": "single_turn",
        "split": "train",
        "catalog_id": cid,
        "regime": regime,
        "source": st.get("source", "community"),
        "messages": [{"role": "user", "content": st["prompt"]}],
        "completion": completion,
    }


def _make_mt_row(
    row_id: str,
    cid: str,
    regime: str,
    mt: Dict[str, Any],
    hmap: HammerAliasMap,
    cat_by_name: Dict[str, Dict[str, Any]],
    use_grounded_cot: bool,
) -> Dict[str, Any]:
    prev_real = mt["prev_board"]
    tgt_real = mt["tgt_board"]
    prev_al = hmap.alias_board(prev_real)
    tgt_al = hmap.alias_board(tgt_real)
    prev_dsl = _board_to_dsl(prev_al)
    tgt_dsl = _board_to_dsl(tgt_al)
    if use_grounded_cot or hmap.mode != "real" or bool(hmap.knob_affine):
        think = build_hammer_v2_grounded_cot(tgt_real, hmap, cat_by_name, prev_board_real=prev_real)
    else:
        raw_cot = _strip_think_tags(mt.get("cot") or "")
        think = f"<think>\n{raw_cot}\n</think>" if raw_cot else build_hammer_v2_grounded_cot(tgt_real, hmap, cat_by_name, prev_board_real=prev_real)
    u_msg = f"当前 LV2 音色链：\n```dsl\n{prev_dsl}\n```\n\n修改需求：{mt['prompt']}"
    completion = f"{think}\n```dsl\n{tgt_dsl}\n```"
    return {
        "id": row_id,
        "task_type": "multi_turn",
        "split": "train",
        "catalog_id": cid,
        "regime": regime,
        "messages": [{"role": "user", "content": u_msg}],
        "completion": completion,
    }


def _build_catalog_from_hmap(
    cat: DenseCatalogV13,
    chosen_devs: Sequence[str],
    hmap: HammerAliasMap,
    rng: random.Random,
    shuffle_cards: bool,
    include_l0: bool,
    max_k: int = 8,
) -> str:
    sl_order = list(SLOT_ORDER)
    if shuffle_cards:
        rng.shuffle(sl_order)
    orders_by_slot: Dict[str, List[str]] = {sl: [] for sl in SLOT_ORDER}
    for nm in chosen_devs:
        if nm in cat.by_name:
            orders_by_slot.setdefault(cat.by_name[nm]["slot"], []).append(nm)
    for sl in orders_by_slot:
        if shuffle_cards:
            rng.shuffle(orders_by_slot[sl])
        else:
            orders_by_slot[sl].sort()
    return cat.build_system_prompt(
        slot_order=sl_order,
        card_orders_by_slot=orders_by_slot,
        include_l0=include_l0,
        max_k=max_k,
        hmap=hmap,
    )


def _edited_knobs(prev_b: Dict[str, Any], tgt_b: Dict[str, Any]) -> List[Tuple[str, str]]:
    pm = {b["plugin"]: b.get("params") or {} for b in prev_b["blocks"]}
    tm = {b["plugin"]: b.get("params") or {} for b in tgt_b["blocks"]}
    out = []
    for p, tps in tm.items():
        if p in pm:
            pps = pm[p]
            for k in set(tps.keys()) | set(pps.keys()):
                if tps.get(k) != pps.get(k):
                    out.append((p, k))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--card-dir", type=Path, default=CARD_DIR_V3)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=20261227)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    holdout_meta = json.loads(HOLDOUT_META.read_text(encoding="utf-8"))
    unseen_set: Set[str] = set(holdout_meta["unseen_lv2_plugins"])
    print(f"Strictly holding out {len(unseen_set)} UNSEEN LV2 plugins: {sorted(unseen_set)}")

    cat = DenseCatalogV13(args.card_dir)
    train_devs = sorted(nm for nm in cat.canonical_names if nm not in unseen_set)
    train_by_name = {nm: cat.by_name[nm] for nm in train_devs}
    print(f"Loaded Psycho-Card v3 from {args.card_dir}: {len(train_devs)} train plugins (0 unseen leakage)")

    # 1a. Recall clean (0 unseen-12) Astra Blind-Ear Acoustic-Tournament ST winners!
    st_astra: List[Dict[str, Any]] = []
    seen_astra_q: Set[str] = set()
    if V13_PACK_TRAIN.exists():
        for r in _load_jsonl(V13_PACK_TRAIN):
            if r.get("task_type") != "single_turn_acoustic" or r.get("regime") != "canonical":
                continue
            q = str((r.get("messages") or [{}])[0].get("content") or "").strip()
            comp = str(r.get("completion") or "")
            if not q or q in seen_astra_q or "Orbit_" in comp:
                continue
            raw_b, _ = sp_dsl.extract_board_from_text(comp, allow_json_fallback=False)
            b = _sanitize_board(raw_b or {}, train_by_name, strip_defaults=True)
            if not b:
                continue
            seen_astra_q.add(q)
            st_astra.append({
                "orig_id": str(r.get("id") or ""),
                "prompt": q,
                "board": b,
                "cot": _extract_think(comp),
                "has_brand": prompt_mentions_real_brand(q),
                "devs": _board_plugins(b),
                "source": "astra_tournament",
            })

    # 1b. Deduplicated clean community ST chains (defaults stripped!)
    st_comm: List[Dict[str, Any]] = []
    seen_st: Set[Tuple[str, str]] = set()
    for r in _load_jsonl(ST_PATH):
        b = _sanitize_board(r.get("target_pedalboard_json") or {}, train_by_name, strip_defaults=True)
        q = str(r.get("user_prompt") or "").strip()
        if not b or not q:
            continue
        key = (str(r.get("board_id") or ""), q)
        if key in seen_st:
            continue
        seen_st.add(key)
        st_comm.append({
            "orig_id": str(r.get("sample_id") or ""),
            "prompt": q,
            "board": b,
            "cot": str(r.get("target_cot") or ""),
            "has_brand": prompt_mentions_real_brand(q),
            "devs": _board_plugins(b),
            "source": "community",
        })

    # 1c. Deduplicated clean MT + Perceptual-Jacobian manifold MT (0 BugFix!)
    mt_pool: List[Dict[str, Any]] = []
    seen_mt: Set[Tuple[str, str]] = set()
    for r in _load_jsonl(MT_PATH):
        pb = _sanitize_board(r.get("prev_pedalboard_json") or {}, train_by_name, strip_defaults=False)
        tb = _sanitize_board(r.get("updated_pedalboard_json") or {}, train_by_name, strip_defaults=False)
        q = str(r.get("user_followup") or "").strip()
        if not pb or not tb or not q or pb == tb:
            continue
        key = (str(r.get("pair_id") or "").split("__cbal")[0], q)
        if key in seen_mt:
            continue
        seen_mt.add(key)
        mt_pool.append({
            "orig_id": str(r.get("pair_id") or ""),
            "prompt": q,
            "prev_board": pb,
            "tgt_board": tb,
            "cot": str(r.get("target_delta_cot") or ""),
            "devs": _board_plugins(pb) | _board_plugins(tb),
            "edited_knobs": _edited_knobs(pb, tb),
        })

    jac_added = 0
    if JAC_PATH.exists():
        for r in _load_jsonl(JAC_PATH):
            pb = _sanitize_board(r.get("prev_board") or {}, train_by_name, strip_defaults=False)
            tb = _sanitize_board(r.get("target_board") or {}, train_by_name, strip_defaults=False)
            q = str(r.get("user_query") or "").strip()
            if not pb or not tb or not q or pb == tb:
                continue
            mt_pool.append({
                "orig_id": str(r.get("ep_id") or ""),
                "prompt": q,
                "prev_board": pb,
                "tgt_board": tb,
                "cot": "",
                "devs": _board_plugins(pb) | _board_plugins(tb),
                "edited_knobs": _edited_knobs(pb, tb),
            })
            jac_added += 1

    rng.shuffle(st_astra)
    rng.shuffle(st_comm)
    rng.shuffle(mt_pool)

    # Hold out 80 Astra ST + 40 Comm ST + 80 MT strictly for validation (zero prompt overlap with train!)
    val_st_astra, tr_st_astra = st_astra[:80], st_astra[80:]
    val_st_comm, tr_st_comm = st_comm[:40], st_comm[40:]
    val_mt, tr_mt = mt_pool[:80], mt_pool[80:]

    # Build ~55% Astra Blind-Ear Winners / ~45% Clean Community ST unified pool
    # (Upsample tr_st_astra so high-quality style-balanced acoustic chains lead single-turn learning!)
    st_mixed: List[Dict[str, Any]] = []
    n_astra_target = int(len(tr_st_comm) * 1.2)
    for i in range(n_astra_target):
        st_mixed.append(tr_st_astra[i % len(tr_st_astra)])
    st_mixed.extend(tr_st_comm)
    rng.shuffle(st_mixed)

    st_nobrand = [x for x in st_mixed if not x["has_brand"]]
    mt_dir_edit = []
    for x in tr_mt:
        good_ek = []
        for p, k in x["edited_knobs"]:
            prof = train_by_name.get(p) or {}
            kobj = next((ko for ko in (prof.get("knobs") or []) if ko.get("symbol") == k), None)
            if kobj and int(kobj.get("direction") or 0) != 0 and str(kobj.get("type") or "") not in ("toggle", "enum", "int_enum"):
                good_ek.append((p, k))
        if good_ek:
            x["dir_edited_knobs"] = good_ek
            mt_dir_edit.append(x)
    rng.shuffle(mt_dir_edit)

    print(
        f"Clean pools (0 unseen-12, 0 BugFix): Astra_ST={len(tr_st_astra)} (val={len(val_st_astra)}), "
        f"Comm_ST={len(tr_st_comm)}, Mixed_ST={len(st_mixed)} (no_brand={len(st_nobrand)}), "
        f"MT={len(tr_mt)} (jac={jac_added}, dir_edit={len(mt_dir_edit)})"
    )

    catalogs: Dict[str, str] = {}
    all_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []

    def _pick(pool: List[Dict[str, Any]], idx: int) -> Dict[str, Any]:
        return pool[idx % len(pool)]

    def _build_varpool_batch(
        st_src: List[Dict[str, Any]],
        mt_src: List[Dict[str, Any]],
        n_st: int,
        n_mt: int,
        k_lo: int,
        k_hi: int,
        st_cur: int,
        mt_cur: int,
    ) -> Tuple[List[str], List[Dict[str, Any]], List[Dict[str, Any]], int, int]:
        """Randomly sample a variable-size device pool K in [k_lo, k_hi] guaranteeing ALL GT blocks are present!"""
        k_tgt = rng.randint(k_lo, k_hi)
        # First pick a random core subset of k_tgt devices with balanced slot representation
        chosen = rng.sample(train_devs, min(k_tgt, len(train_devs)))
        cset = set(chosen)
        st_sub = [x for x in st_src if x["devs"].issubset(cset)]
        mt_sub = [x for x in mt_src if x["devs"].issubset(cset)]
        if len(st_sub) < max(12, n_st // 3) or len(mt_sub) < max(10, n_mt // 3):
            # Seed pool from a fresh batch of GT boards (NEVER drop any GT device!), then fill random distractors up to k_tgt
            seed_st = [_pick(st_src, st_cur + j) for j in range(min(18, max(6, n_st // 3)))]
            seed_mt = [_pick(mt_src, mt_cur + j) for j in range(min(14, max(6, n_mt // 3)))]
            st_cur += len(seed_st)
            mt_cur += len(seed_mt)
            req = set().union(*(x["devs"] for x in seed_st), *(x["devs"] for x in seed_mt))
            rest = [d for d in train_devs if d not in req]
            rng.shuffle(rest)
            chosen = list(req) + rest[: max(0, k_tgt - len(req))]
            cset = set(chosen)
            st_sub = [x for x in st_src if x["devs"].issubset(cset)]
            mt_sub = [x for x in mt_src if x["devs"].issubset(cset)]
        rng.shuffle(st_sub)
        rng.shuffle(mt_sub)
        st_out = [st_sub[j % len(st_sub)] for j in range(n_st)]
        mt_out = [mt_sub[j % len(mt_sub)] for j in range(n_mt)]
        return chosen, st_out, mt_out, st_cur, mt_cur

    # -----------------------------------------------------------------
    # Regime 1: canon_109 (3,600 rows: 2,200 ST + 1,400 MT) — Full-109 Anchor
    # -----------------------------------------------------------------
    h_canon = HammerAliasMap({nm: nm for nm in train_devs}, {}, mode="real")
    catalogs["cat_canonical"] = _build_catalog_from_hmap(cat, train_devs, h_canon, rng, shuffle_cards=False, include_l0=True)
    for i in range(2200):
        all_rows.append(_make_st_row(f"c109_st_{i:04d}", "cat_canonical", "canon_109", _pick(st_mixed, i), h_canon, train_by_name, use_grounded_cot=False))
    for i in range(1400):
        all_rows.append(_make_mt_row(f"c109_mt_{i:04d}", "cat_canonical", "canon_109", _pick(tr_mt, i), h_canon, train_by_name, use_grounded_cot=False))

    # Validation slice 1: cat_canonical (160 rows: 80 Astra ST + 20 Comm ST + 60 MT)
    for i, x in enumerate(val_st_astra):
        r = _make_st_row(f"val_c109_ast_{i:03d}", "cat_canonical", "canon_109", x, h_canon, train_by_name, use_grounded_cot=False)
        r["split"] = "val"
        val_rows.append(r)
    for i, x in enumerate(val_st_comm[:20]):
        r = _make_st_row(f"val_c109_cst_{i:03d}", "cat_canonical", "canon_109", x, h_canon, train_by_name, use_grounded_cot=False)
        r["split"] = "val"
        val_rows.append(r)
    for i, x in enumerate(val_mt[:60]):
        r = _make_mt_row(f"val_c109_mt_{i:03d}", "cat_canonical", "canon_109", x, h_canon, train_by_name, use_grounded_cot=False)
        r["split"] = "val"
        val_rows.append(r)

    st_cur, nb_cur, mt_cur = 2200, 0, 1400

    # -----------------------------------------------------------------
    # Regime 2: varpool_real (64 catalogs x 150 = 9,600 rows: 90 ST + 60 MT)
    # Variable-Size Random Real-Name Pools K in [24, 102] + full L0/L1/L2 + natural CoT!
    # -----------------------------------------------------------------
    for ci in range(64):
        cid = f"vpool_real_{ci:02d}"
        chosen, st_cands, mt_cands, st_cur, mt_cur = _build_varpool_batch(
            st_mixed, tr_mt, 90, 60, 24, 102, st_cur, mt_cur
        )
        hmap = HammerAliasMap.sample(chosen, train_by_name, rng, mode="real", shuffle_knobs=True)
        catalogs[cid] = _build_catalog_from_hmap(cat, chosen, hmap, rng, shuffle_cards=True, include_l0=True)
        for j, x in enumerate(st_cands):
            all_rows.append(_make_st_row(f"{cid}_st_{j:03d}", cid, "varpool_real", x, hmap, train_by_name, use_grounded_cot=False))
        for j, x in enumerate(mt_cands):
            all_rows.append(_make_mt_row(f"{cid}_mt_{j:03d}", cid, "varpool_real", x, hmap, train_by_name, use_grounded_cot=False))

    # -----------------------------------------------------------------
    # Regime 3: varpool_affine_real (30 catalogs x 120 = 3,600 rows: 54 ST + 66 MT)
    # Real-name Variable-Size Pools K in [26, 92] + 80% affine scale + 50% polarity flip!
    # -----------------------------------------------------------------
    for ci in range(30):
        cid = f"vpool_aff_{ci:02d}"
        chosen, st_cands, mt_cands, st_cur, mt_cur = _build_varpool_batch(
            st_mixed, tr_mt, 54, 66, 26, 92, st_cur, mt_cur
        )
        hmap = HammerAliasMap.sample(
            chosen, train_by_name, rng,
            mode="affine_real", shuffle_knobs=True, affine_prob=0.80, flip_prob=0.50,
        )
        catalogs[cid] = _build_catalog_from_hmap(cat, chosen, hmap, rng, shuffle_cards=True, include_l0=True)
        for j, x in enumerate(st_cands):
            all_rows.append(_make_st_row(f"{cid}_st_{j:03d}", cid, "varpool_affine_real", x, hmap, train_by_name, use_grounded_cot=True))
        for j, x in enumerate(mt_cands):
            all_rows.append(_make_mt_row(f"{cid}_mt_{j:03d}", cid, "varpool_affine_real", x, hmap, train_by_name, use_grounded_cot=True))

    # -----------------------------------------------------------------
    # Regime 4: hammer_iclr25_dev (30 catalogs x 120 = 3,600 rows: 60 ST + 60 MT)
    # Pure ICLR'25 random alphanumeric device names + Variable-Size Pools K in [22, 92] + L0=False
    # -----------------------------------------------------------------
    for ci in range(30):
        cid = f"ham2_dev_{ci:02d}"
        chosen, st_cands, mt_cands, nb_cur, mt_cur = _build_varpool_batch(
            st_nobrand, tr_mt, 60, 60, 22, 92, nb_cur, mt_cur
        )
        hmap = HammerAliasMap.sample(
            chosen, train_by_name, rng,
            mode="anon_dev", style="hammer_iclr25",
            shuffle_knobs=True, affine_prob=0.60, flip_prob=0.35,
        )
        catalogs[cid] = _build_catalog_from_hmap(cat, chosen, hmap, rng, shuffle_cards=True, include_l0=False)
        for j, x in enumerate(st_cands):
            all_rows.append(_make_st_row(f"{cid}_st_{j:03d}", cid, "hammer_iclr25_dev", x, hmap, train_by_name, use_grounded_cot=True))
        for j, x in enumerate(mt_cands):
            all_rows.append(_make_mt_row(f"{cid}_mt_{j:03d}", cid, "hammer_iclr25_dev", x, hmap, train_by_name, use_grounded_cot=True))

    # -----------------------------------------------------------------
    # Regime 5: hammer_iclr25_full (32 catalogs x 80 = 2,560 rows: 28 ST + 52 MT)
    # Full ICLR'25 random device & knob names + Variable-Size Pools K in [20, 78] + 80% affine + 50% flip
    # -----------------------------------------------------------------
    for ci in range(32):
        cid = f"ham2_full_{ci:02d}"
        chosen, st_cands, mt_cands, nb_cur, mt_cur = _build_varpool_batch(
            st_nobrand, tr_mt, 28, 52, 20, 78, nb_cur, mt_cur
        )
        hmap = HammerAliasMap.sample(
            chosen, train_by_name, rng,
            mode="anon_full", style="hammer_iclr25",
            shuffle_knobs=True, affine_prob=0.80, flip_prob=0.50,
        )
        catalogs[cid] = _build_catalog_from_hmap(cat, chosen, hmap, rng, shuffle_cards=True, include_l0=False)
        for j, x in enumerate(st_cands):
            all_rows.append(_make_st_row(f"{cid}_st_{j:03d}", cid, "hammer_iclr25_full", x, hmap, train_by_name, use_grounded_cot=True))
        for j, x in enumerate(mt_cands):
            all_rows.append(_make_mt_row(f"{cid}_mt_{j:03d}", cid, "hammer_iclr25_full", x, hmap, train_by_name, use_grounded_cot=True))

    # Validation slice 2: unseen Hammer-v2 Full catalog (160 rows)
    h_val = HammerAliasMap.sample(
        train_devs, train_by_name, rng,
        mode="anon_full", style="hammer_iclr25",
        shuffle_knobs=True, affine_prob=0.80, flip_prob=0.50,
    )
    catalogs["val_ham2_full"] = _build_catalog_from_hmap(cat, train_devs, h_val, rng, shuffle_cards=True, include_l0=False)
    val_st_nb = [x for x in (val_st_astra + val_st_comm) if not x["has_brand"]]
    for j in range(80):
        r = _make_st_row(f"val_h2_st_{j:03d}", "val_ham2_full", "hammer_iclr25_full", val_st_nb[j % len(val_st_nb)], h_val, train_by_name, use_grounded_cot=True)
        r["split"] = "val"
        val_rows.append(r)
    for j in range(80):
        r = _make_mt_row(f"val_h2_mt_{j:03d}", "val_ham2_full", "hammer_iclr25_full", val_mt[j % len(val_mt)], h_val, train_by_name, use_grounded_cot=True)
        r["split"] = "val"
        val_rows.append(r)

    # -----------------------------------------------------------------
    # Regime 6: paired_cfr_affine (20 pairs x 48 x 2 = 1,920 rows, Variable-Size Pools K in [26, 84])
    # Exact opposite-polarity pairs over REAL LV2 multi-turn chains!
    # -----------------------------------------------------------------
    dir_cur = 0
    for pi in range(20):
        use_rand = (pi % 2 == 1)
        batch_mt = [_pick(mt_dir_edit, dir_cur + j) for j in range(48)]
        dir_cur += 48
        req_devs = set().union(*(x["devs"] for x in batch_mt))
        k_tgt = max(len(req_devs), rng.randint(26, 84))
        rest = [d for d in train_devs if d not in req_devs]
        rng.shuffle(rest)
        chosen = list(req_devs) + rest[: max(0, k_tgt - len(req_devs))]

        h_a = HammerAliasMap.sample(
            chosen, train_by_name, rng,
            mode=("anon_full" if use_rand else "affine_real"),
            style="hammer_iclr25",
            shuffle_knobs=True, affine_prob=0.85, flip_prob=0.0,
        )
        for x in batch_mt:
            for p, k in x["dir_edited_knobs"]:
                if k not in h_a.knob_affine.get(p, {}):
                    kobj = next(ko for ko in train_by_name[p]["knobs"] if ko["symbol"] == k)
                    new_lo, new_hi = rng.choice(_AFFINE_TARGET_RANGES)
                    h_a.knob_affine.setdefault(p, {})[k] = {
                        "lo": float(kobj["min"]),
                        "hi": float(kobj["max"]),
                        "new_lo": float(new_lo),
                        "new_hi": float(new_hi),
                        "flip": False,
                    }
        h_b = copy.deepcopy(h_a)
        for x in batch_mt:
            for p, k in x["dir_edited_knobs"]:
                h_b.knob_affine[p][k]["flip"] = True

        sl_ord = list(SLOT_ORDER)
        rng.shuffle(sl_ord)
        ord_by_sl: Dict[str, List[str]] = {sl: [] for sl in SLOT_ORDER}
        for nm in chosen:
            ord_by_sl.setdefault(train_by_name[nm]["slot"], []).append(nm)
        for sl in ord_by_sl:
            rng.shuffle(ord_by_sl[sl])

        cid_a = f"cfr_aff_{pi:02d}_pos"
        cid_b = f"cfr_aff_{pi:02d}_neg"
        catalogs[cid_a] = cat.build_system_prompt(slot_order=sl_ord, card_orders_by_slot=ord_by_sl, include_l0=(not use_rand), max_k=8, hmap=h_a)
        catalogs[cid_b] = cat.build_system_prompt(slot_order=sl_ord, card_orders_by_slot=ord_by_sl, include_l0=(not use_rand), max_k=8, hmap=h_b)
        for j, x in enumerate(batch_mt):
            all_rows.append(_make_mt_row(f"{cid_a}_{j:02d}", cid_a, "paired_cfr_affine_pos", x, h_a, train_by_name, use_grounded_cot=True))
            all_rows.append(_make_mt_row(f"{cid_b}_{j:02d}", cid_b, "paired_cfr_affine_neg", x, h_b, train_by_name, use_grounded_cot=True))

    # -----------------------------------------------------------------
    # Hard Audits (0 unseen-12 leakage, 0 Orbit_, 100% parseable DSL!)
    # -----------------------------------------------------------------
    print(f"\nAuditing {len(catalogs)} variable-size catalogs & {len(all_rows)} train + {len(val_rows)} val rows...")
    for cid, sp in catalogs.items():
        assert "Orbit_" not in sp, f"Orbit_ leaked into catalog {cid}"
        for u in unseen_set:
            assert f"[{u}|" not in sp, f"UNSEEN LV2 plugin {u} leaked into catalog {cid}!"

    bad_parse = 0
    for row in all_rows + val_rows:
        comp = row["completion"]
        assert "Orbit_" not in comp, f"Orbit_ leaked in {row['id']}"
        if row["regime"] in ("canon_109", "varpool_real", "varpool_affine_real"):
            for u in unseen_set:
                assert f"{u}(" not in comp, f"UNSEEN LV2 plugin {u} leaked in {row['id']}"
        b, err = sp_dsl.extract_board_from_text(comp, allow_json_fallback=False)
        if not b or not b.get("blocks"):
            bad_parse += 1
    assert bad_parse == 0, f"Found {bad_parse} unparseable completions!"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cat_wrapped = {cid: {"system_prompt": sp} for cid, sp in catalogs.items()}
    (args.out_dir / "catalogs.json").write_text(json.dumps(cat_wrapped, ensure_ascii=False), encoding="utf-8")
    (args.out_dir / "train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_rows) + "\n", encoding="utf-8")
    (args.out_dir / "val.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n", encoding="utf-8")

    reg_cnt = Counter(r["regime"] for r in all_rows)
    tt_cnt = Counter(r["task_type"] for r in all_rows)
    st_src_cnt = Counter(r.get("source") for r in all_rows if r["task_type"] == "single_turn")
    meta = {
        "card_dir": str(args.card_dir),
        "n_catalogs": len(catalogs),
        "n_train": len(all_rows),
        "n_val": len(val_rows),
        "by_regime": dict(reg_cnt),
        "by_task": dict(tt_cnt),
        "st_by_source": dict(st_src_cnt),
        "excluded_unseen_lv2_plugins": sorted(unseen_set),
    }
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("DONE! Built Clean Psycho-Card v3 + Variable-Pool + Astra-Winners SFT Dataset:")
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
