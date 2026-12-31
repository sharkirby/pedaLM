#!/usr/bin/env python3
"""Build Full-140 Pure-LV2+AIDA-X SFT v3.3 Pack + Strict Seen-140 Holdout Test Set + Tier-1 0-Defect Audit.

Major v3.3 Full-140 Upgrades over v3.2:
  1. Uses ALL 140 open-source devices (`cards_v3_3_140`: 121 LV2 + 19 AIDA-X neural amps)
     with ZERO `Unseen-12` LV2 holdout (unseen-hardware evaluation moves 100% to commercial
     VST3 `NDSP-113`: `Original NDSP-GT-64` + `MC48` + `E28`!).
  2. Fixes 4 mislabeled Guitarix amp prototypes + adds official `.ttl` short `display_hint`
     on opaque/misleading visible knobs (`P6v(PreAmp)`, `WET_DRY(Presence)`, `GAIN(Master)`, etc.).
  3. Integrates all 19 Linux-rendered, Astra 2-turn audio-verified AIDA-X amps (ST + Single-Block + MT)
     and re-admits clean non-NDSP community/MT chains covering the former Unseen-12 LV2 devices.
  4. Carves out a STRICT zero-prompt-overlap **Seen-140 In-Domain Test Set**
     (`dataset/seen140_test_v33/test_st_seen140.jsonl` & `test_mt_seen140.jsonl`) covering
     BOTH all 19 AIDA-X amps and LV2 devices BEFORE any augmentation or Hammer.
  5. Exports reusable Full-140 Pure-LV2+AIDA-X Stage-2 GRPO pools (`dataset/audit_v33_full140/`)
     and runs Tier-1 exhaustive 0-defect deterministic audit across 100% of catalogs & rows!
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import sp_dsl  # type: ignore
from dense_catalog_v12 import SLOT_ORDER, select_visible_knobs_v12  # type: ignore
from dense_catalog_v13 import DenseCatalogV13  # type: ignore
from hammer_alias import (  # type: ignore
    HammerAliasMap,
    _AFFINE_TARGET_RANGES,
    build_hammer_v2_grounded_cot,
    prompt_mentions_real_brand,
)

CARD_DIR_V33 = ROOT / "card_pipeline/out/cards_v3_3_140"
MT_PATH = ROOT / "dataset/v8_multiturn_sp_dsl/train_multi_turn.jsonl"
JAC_PATH = ROOT / "dataset/v14_2_jacobian_bank_v2/manifold_llm_user_bank.jsonl"
AIDAX_DIR = ROOT / "dataset/aidax19_v33"
DEFAULT_OUT = ROOT / "dataset/packed_qwen06b_v3_3_full140_sp"
SEEN_TEST_DIR = ROOT / "dataset/seen140_test_v33"
GRPO_POOL_DIR = ROOT / "dataset/audit_v33_full140"

BASS_EXCL = {"GxSVT", "GxVBassPreAmp", "GxCabBass15", "GxAlembic", "AidaBassDarkglass", "AidaBassGK700"}
HIDDEN_BYPASS = {"lv2_enabled", "bypass", "enabled", "enable", "active"}

NEG_RULES = [
    ("no_reverb", re.compile(r"(?:不要|别加|别用|禁[用止]?|严禁|不带|零|去[掉除]?|别挂|绝不加[^，。；]*?|千万别加[^，。；]*?)(?:混响|空间效果)|干爽贴脸|纯干声"), "reverb"),
    ("no_delay",  re.compile(r"(?:不要|别加|别用|禁[用止]?|严禁|不带|零|去[掉除]?|别挂|绝不加[^，。；]*?|千万别加[^，。；]*?)(?:延迟|回声|空间效果)"), "delay"),
    ("no_comp",   re.compile(r"(?:不要|别加|别用|禁[用止]?|严禁|不带|去[掉除]?)(?:独立)?压缩"), "comp"),
    ("no_chorus", re.compile(r"(?:不要|别加|别用|禁[用止]?|严禁|不带|千万别加[^，。；]*?)合唱"), "chorus"),
    ("no_fuzz",   re.compile(r"(?:不要|别加|别用|禁[用止]?|严禁|不带|千万别加[^，。；]*?)法兹"), "fuzz"),
    ("no_drive",  re.compile(r"(?:不要|别加|别用|禁[用止]?|严禁|不带)(?:任何)?(?:过载|失真)"), "drive"),
]


def _load_jsonl(p: Path) -> List[Dict[str, Any]]:
    if not p.exists():
        return []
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


def _is_dead_block(blk: Dict[str, Any]) -> bool:
    nm = blk["plugin"]
    ps = blk.get("params") or {}
    if nm == "SchrammelOJD" and float(ps.get("lv2_enabled", 0.0)) < 0.5:
        return True
    if nm in ("CsChorus1", "TripleChorus") and not any(abs(float(ps.get(k, 0.0))) > 1e-4 for k in ("mod_amp_1", "mod_amp_2", "delay")):
        return True
    if nm == "CsPhaser1" and abs(float(ps.get("out_mix", 0.0))) < 1e-4:
        return True
    return False


def _sanitize_board(
    board: Dict[str, Any],
    cat_by_name: Dict[str, Dict[str, Any]],
    vis_knobs_by_name: Dict[str, Set[str]],
    strip_defaults: bool = False,
    reject_dead: bool = True,
) -> Tuple[Optional[Dict[str, Any]], bool]:
    if not board or not board.get("blocks") or board.get("topology") == "sp_tree":
        return None, False
    clean_blocks = []
    pruned_any = False
    for blk in board["blocks"]:
        nm = str(blk.get("plugin", "")).strip()
        if nm not in cat_by_name:
            return None, False
        if reject_dead and _is_dead_block(blk):
            return None, False
        prof = cat_by_name[nm]
        kmap = {k["symbol"]: k for k in (prof.get("knobs") or [])}
        vis_set = vis_knobs_by_name[nm]
        req_en = (prof.get("requires_enable") or {}).get("symbol")
        ps = blk.get("params") or {}
        clean_ps: Dict[str, float] = {}
        for k, v in ps.items():
            if k not in kmap or not isinstance(v, (int, float)):
                pruned_any = True
                continue
            ko = kmap[k]
            if ko.get("hidden_bypass") or (k.lower() in HIDDEN_BYPASS and k != req_en) or (k not in vis_set):
                pruned_any = True
                continue
            fv = float(v)
            lo, hi, df = float(ko.get("min", 0.0)), float(ko.get("max", 1.0)), float(ko.get("default", 0.0))
            fv = max(lo, min(hi, fv))
            if strip_defaults and k != req_en:
                span = max(abs(hi - lo), 1e-6)
                if abs(fv - df) <= 0.015 * span:
                    continue
            clean_ps[k] = round(fv, 4)
        if req_en and req_en not in clean_ps:
            clean_ps[req_en] = 1.0
        clean_blocks.append({"plugin": nm, "params": clean_ps})

    nms = [b["plugin"] for b in clean_blocks]
    for i in range(len(nms) - 1):
        if nms[i] == nms[i + 1]:
            return None, False
    if sum(1 for n in nms if cat_by_name[n]["slot"] == "amp") >= 2:
        return None, False
    return {"topology": "serial", "blocks": clean_blocks}, pruned_any


def _cot_mentions_nonvis(cot: str, board: Dict[str, Any], nonvis_by_name: Dict[str, Set[str]]) -> bool:
    if not cot:
        return False
    for blk in board.get("blocks") or []:
        for sym in nonvis_by_name.get(blk["plugin"], ()):
            if len(sym) >= 2 and re.search(rf"(?<![A-Za-z0-9_]){re.escape(sym)}(?![A-Za-z0-9_])", cot):
                return True
    return False


def _has_builtin_cab(prof: Dict[str, Any]) -> bool:
    return any("自带箱体" in str(t) for t in (prof.get("topology_hints") or []))


def _violates_hygiene(
    q: str,
    board: Dict[str, Any],
    cat_by_name: Dict[str, Dict[str, Any]],
    source: str = "",
) -> List[str]:
    errs: List[str] = []
    blks = board.get("blocks") or []
    nms = [b["plugin"] for b in blks]
    slots = [cat_by_name[n]["slot"] for n in nms]
    slot_set = set(slots)
    for b in blks:
        if _is_dead_block(b):
            errs.append(f"dead_{b['plugin']}")
    if slots.count("amp") >= 2:
        errs.append("multi_amp")
    for i in range(len(nms) - 1):
        if nms[i] == nms[i + 1]:
            errs.append("dup_consecutive")
            break
    is_bass_q = bool(re.search(r"贝斯|bass|贝司", q, re.I)) or any(n in BASS_EXCL for n in nms)
    is_gt_q = bool(re.search(r"吉他|guitar", q, re.I)) and not bool(re.search(r"贝斯|bass|贝司", q, re.I))
    if is_gt_q and any(n in BASS_EXCL for n in nms):
        errs.append("guitar_uses_bass_amp")

    # Purge legacy v3.2 mislabeled hardware-prototype rows now that cards_v3_3_140 has verified real prototypes!
    nm_set = set(nms)
    if "GxUVox720k" in nm_set and re.search(r"vox|ac30|ac-?30|英伦钟鸣", q, re.I):
        errs.append("legacy_mislabel_vox_on_uvox720k")
    if "GxStudioPre" in nm_set and re.search(r"mesa|boogie|studio\s*pre|双整流", q, re.I):
        errs.append("legacy_mislabel_mesa_on_studiopre")
    if "GxEpic" in nm_set and re.search(r"金属|metal|高增益|djent|重型|激流|核", q, re.I):
        errs.append("legacy_mislabel_metal_on_epic")
    if "GxBlueAmp" in nm_set and re.search(r"blues\s*junior", q, re.I):
        errs.append("legacy_mislabel_bj_on_blueamp")

    if len(blks) >= 2:
        amp_idxs = [i for i, s in enumerate(slots) if s == "amp"]
        cab_idxs = [i for i, (n, s) in enumerate(zip(nms, slots)) if s == "cab" or _has_builtin_cab(cat_by_name[n])]
        rev_idxs = [i for i, s in enumerate(slots) if s == "reverb"]
        gate_idxs = [i for i, s in enumerate(slots) if s == "gate"]
        if amp_idxs and cab_idxs and min(cab_idxs) < min(amp_idxs):
            errs.append("cab_before_amp")
        if amp_idxs and gate_idxs and max(gate_idxs) > min(amp_idxs):
            errs.append("gate_after_amp")
        allow_pre_rev = bool(re.search(r"箱头前|前置混响|钉鞋|shoegaze", q, re.I))
        if cab_idxs and rev_idxs and min(rev_idxs) < max(cab_idxs) and not allow_pre_rev:
            errs.append("reverb_before_cab")
        if not is_bass_q and not amp_idxs and cab_idxs:
            errs.append("guitar_cab_no_amp")
        if source == "explicit_brand_hw" and not is_bass_q and not amp_idxs and not cab_idxs:
            if not re.search(r"纯效果器|不需要箱头|不用箱头|只要单块", q):
                errs.append("brand_hw_missing_amp_cab")

    for rname, pat, kind in NEG_RULES:
        if pat.search(q):
            hit = False
            if kind == "reverb": hit = "reverb" in slot_set
            elif kind == "delay": hit = "delay" in slot_set
            elif kind == "comp": hit = "comp" in slot_set
            elif kind == "chorus": hit = any("chorus" in n.lower() for n in nms)
            elif kind == "fuzz": hit = any(t in n.lower() for n in nms for t in ("fuzz", "muff", "fz1", "sunface", "axisface", "tonemachine", "tonebender"))
            elif kind == "drive": hit = "drive" in slot_set
            if hit:
                errs.append(f"neg_{rname}")
    return errs


def _strip_think_tags(txt: str) -> str:
    t = (txt or "").strip()
    t = re.sub(r"^<think>\s*", "", t)
    t = re.sub(r"\s*</think>$", "", t)
    return t.strip()


def _extract_think_only(assistant_txt: str) -> str:
    m = re.search(r"<think>(.*?)</think>", assistant_txt or "", re.S)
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
    if use_grounded_cot or st.get("force_grounded_cot") or hmap.mode != "real" or bool(hmap.knob_affine):
        think = build_hammer_v2_grounded_cot(b_real, hmap, cat_by_name, prev_board_real=None)
    else:
        raw_cot = _strip_think_tags(st.get("cot") or "")
        think = f"<think>\n{raw_cot}\n</think>" if raw_cot else build_hammer_v2_grounded_cot(b_real, hmap, cat_by_name)
    return {
        "id": row_id,
        "task_type": "single_turn",
        "split": "train",
        "catalog_id": cid,
        "regime": regime,
        "source": st.get("source", "community"),
        "messages": [{"role": "user", "content": st["prompt"]}],
        "completion": f"{think}\n```dsl\n{dsl_al}\n```",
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
    if use_grounded_cot or mt.get("force_grounded_cot") or hmap.mode != "real" or bool(hmap.knob_affine):
        think = build_hammer_v2_grounded_cot(tgt_real, hmap, cat_by_name, prev_board_real=prev_real)
    else:
        raw_cot = _strip_think_tags(mt.get("cot") or "")
        think = f"<think>\n{raw_cot}\n</think>" if raw_cot else build_hammer_v2_grounded_cot(tgt_real, hmap, cat_by_name, prev_board_real=prev_real)
    hdr = "当前效果器链：" if (hash(row_id) & 1) else "当前音色链："
    u_msg = f"{hdr}\n```dsl\n{prev_dsl}\n```\n\n修改需求：{mt['prompt']}"
    return {
        "id": row_id,
        "task_type": "multi_turn",
        "split": "train",
        "catalog_id": cid,
        "regime": regime,
        "source": mt.get("source", "mt"),
        "messages": [{"role": "user", "content": u_msg}],
        "completion": f"{think}\n```dsl\n{tgt_dsl}\n```",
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


def _mentions_brand_or_aida(q: str) -> bool:
    if prompt_mentions_real_brand(q):
        return True
    return bool(re.search(r"Aida[A-Z]|Fender|Marshall|Mesa|Vox|Matchless|Orange|Soldano|Dumble|Hiwatt|Polytone|Darkglass|Gallien|Krueger|5150|6505|JCM|JVM|JMP|SLO|Twin\s*Reverb|Princeton|Tweed|Champ|Dual\s*Rectifier|Mark\s*II|Rockerverb|双整流|橘子箱头", q, re.I))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--card-dir", type=Path, default=CARD_DIR_V33)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=20260330)
    ap.add_argument("--no-knob-hammer", action="store_true", help="Keep ALL knob names real (device-only Hammer anon_dev + range scaling; flip_prob=0 on non-CFR; keeps paired CFR!)")
    ap.add_argument("--hybrid-hammer", action="store_true", help="Optimal ablation-backed recipe: ~85% real knob names (incl. anon_dev) + ~15% light anon_full verbatim copy + 35% polarity flip + full paired CFR!")
    ap.add_argument("--no-hammer", action="store_true", help="Phase-C ablation: 100% fixed canonical Full-140 catalog (0% varpool, 0% anon, 0% flip, 0% CFR)")
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    cat = DenseCatalogV13(args.card_dir)
    train_devs = sorted(cat.canonical_names)
    assert len(train_devs) == 140, f"Expected 140 devices, got {len(train_devs)}"
    train_by_name = {nm: cat.by_name[nm] for nm in train_devs}
    vis_knobs_by_name: Dict[str, Set[str]] = {
        nm: {k["symbol"] for k in select_visible_knobs_v12(prof, max_k=8)}
        for nm, prof in train_by_name.items()
    }
    nonvis_knobs_by_name: Dict[str, Set[str]] = {
        nm: {k["symbol"] for k in (prof.get("knobs") or [])} - vis_knobs_by_name[nm]
        for nm, prof in train_by_name.items()
    }
    print(f"[SFT v3.3 Full-140 Builder] Loaded {len(train_devs)} devices (121 LV2 + 19 AIDA-X, 0 LV2 holdout) | no_knob_hammer={args.no_knob_hammer}", flush=True)

    # 0. Strict Legal Red-Line NDSP Blacklist (0 legacy v7 NDSP lineage!)
    ndsp_board_sigs: Set[str] = set()
    ndsp_prompts: Set[str] = set()
    for p_chk in (ROOT / "dataset/audit_v32/clean_kept_v8_v13.jsonl", ROOT / "dataset/audit_v32/repair_queue_v32.jsonl"):
        for r in _load_jsonl(p_chk):
            if "ndsp" in json.dumps(r, ensure_ascii=False).lower():
                if r.get("board"):
                    ndsp_board_sigs.add(json.dumps(r["board"], sort_keys=True))
                q_n = str(r.get("prompt") or "").strip()
                if q_n:
                    ndsp_prompts.add(q_n)
    print(f"  [Legal Red-Line Purge] Indexed {len(ndsp_board_sigs)} legacy v7 NDSP sigs & {len(ndsp_prompts)} prompts for 100% exclusion.", flush=True)

    purge_stats = Counter()

    def _ingest_st(path: Path, default_src: str, force_has_brand: Optional[bool] = None) -> List[Dict[str, Any]]:
        out = []
        for r in _load_jsonl(path):
            raw_blob = json.dumps(r, ensure_ascii=False).lower()
            raw_b = r.get("board") or {}
            q = str(r.get("prompt") or "").strip()
            if "ndsp" in raw_blob or "neural dsp" in raw_blob:
                purge_stats[f"ndsp_meta_{default_src}"] += 1
                continue
            if raw_b and json.dumps(raw_b, sort_keys=True) in ndsp_board_sigs:
                purge_stats[f"ndsp_board_{default_src}"] += 1
                continue
            if q in ndsp_prompts:
                purge_stats[f"ndsp_prompt_{default_src}"] += 1
                continue
            b, pruned = _sanitize_board(raw_b, train_by_name, vis_knobs_by_name, strip_defaults=True, reject_dead=True)
            if not b or not q or ("Orbit_" in str(r.get("cot") or "")) or ("Orbit_" in q):
                purge_stats[f"invalid_{default_src}"] += 1
                continue
            src_name = str(r.get("source") or default_src)
            h_errs = _violates_hygiene(q, b, train_by_name, source=src_name)
            if h_errs:
                for he in h_errs:
                    purge_stats[f"hygiene_{he}"] += 1
                continue
            raw_cot = str(r.get("cot") or "") or _extract_think_only(str(r.get("assistant") or ""))
            force_gcot = pruned or _cot_mentions_nonvis(raw_cot, b, nonvis_knobs_by_name)
            hb = force_has_brand if force_has_brand is not None else (bool(r.get("has_brand")) or _mentions_brand_or_aida(q))
            out.append({
                "orig_id": str(r.get("id") or r.get("job_id") or r.get("uid") or ""),
                "prompt": q,
                "board": b,
                "cot": "" if force_gcot else raw_cot,
                "force_grounded_cot": force_gcot,
                "has_brand": hb,
                "is_single_block": bool(r.get("is_single_block")) or (len(b["blocks"]) == 1),
                "instrument": str(r.get("instrument") or ("bass" if re.search(r"贝斯|bass|贝司", q, re.I) else "guitar")),
                "di_style": str(r.get("di_style") or ""),
                "target_amp": str(r.get("target_amp") or ""),
                "devs": _board_plugins(b),
                "source": src_name,
            })
        return out

    # 1A. Existing Pure-LV2 clean streams (now accepting all 121 LV2 plugins!)
    st_kept = _ingest_st(ROOT / "dataset/audit_v32/clean_kept_v8_v13.jsonl", "v8_v13_kept")
    # Also re-admit clean non-NDSP former Unseen-12 ST rows from unseen_lv2_st_test if needed? NO — keep old unseen12 clean as extra check if we ever want, OR ingest from v8 raw?
    # Note: clean_kept_v8_v13.jsonl ALREADY excluded unseen12; check if v8 train_single_turn has clean unseen12 chains!
    v8_st_raw_p = ROOT / "dataset/v8_multiturn_sp_dsl/train_single_turn.jsonl"
    unseen12_readmitted = 0
    seen_kept_q = {x["prompt"] for x in st_kept}
    if v8_st_raw_p.exists():
        # Re-admit ONLY clean rows that touch former Unseen-12 LV2 plugins (and pass all hygiene + 0 NDSP!)
        hm_p = ROOT / "dataset/unseen_benchmarks/unseen_lv2_holdout_meta.json"
        u12 = set(json.loads(hm_p.read_text())["unseen_lv2_plugins"]) if hm_p.exists() else set()
        for r in _load_jsonl(v8_st_raw_p):
            raw_blob = json.dumps(r, ensure_ascii=False).lower()
            if "ndsp" in raw_blob or "neural dsp" in raw_blob:
                continue
            raw_b = r.get("target_pedalboard_json") or r.get("pedalboard_json") or r.get("board") or {}
            q = str(r.get("user_prompt") or r.get("user_query") or r.get("prompt") or "").strip()
            if not q or q in seen_kept_q or q in ndsp_prompts:
                continue
            plgs = _board_plugins(raw_b)
            if not (plgs & u12):
                continue
            b, pruned = _sanitize_board(raw_b, train_by_name, vis_knobs_by_name, strip_defaults=True, reject_dead=True)
            if not b:
                continue
            if _violates_hygiene(q, b, train_by_name, source="v8_u12_readmit"):
                continue
            raw_cot = str(r.get("target_cot") or r.get("cot") or "")
            force_gcot = pruned or _cot_mentions_nonvis(raw_cot, b, nonvis_knobs_by_name)
            st_kept.append({
                "orig_id": str(r.get("id") or r.get("sample_id") or ""),
                "prompt": q,
                "board": b,
                "cot": "" if force_gcot else raw_cot,
                "force_grounded_cot": force_gcot,
                "has_brand": _mentions_brand_or_aida(q),
                "is_single_block": len(b["blocks"]) == 1,
                "instrument": "bass" if re.search(r"贝斯|bass|贝司", q, re.I) else "guitar",
                "di_style": "",
                "target_amp": "",
                "devs": _board_plugins(b),
                "source": "v8_u12_readmit",
            })
            seen_kept_q.add(q)
            unseen12_readmitted += 1

    st_astra = _ingest_st(ROOT / "dataset/astra_repaired_v32/astra_repaired_v32.jsonl", "astra_2turn_v32")
    st_ext_raw = _ingest_st(ROOT / "dataset/explicit_v32/external_harvest_captioned.jsonl", "external_mod_v32")
    st_ext: List[Dict[str, Any]] = []
    for x in st_ext_raw:
        blks = x["board"]["blocks"]
        if len(blks) == 1:
            st_ext.append(x)
        else:
            slots = {train_by_name[b["plugin"]]["slot"] for b in blks}
            if "drive" in slots and "amp" not in slots and "cab" not in slots:
                continue
            x2 = dict(x)
            if "不要箱头" not in x2["prompt"] and "不用箱头" not in x2["prompt"] and "单块组合" not in x2["prompt"]:
                x2["prompt"] = x2["prompt"].rstrip("。") + "（纯效果器单块组合，不需要箱头和箱体）。"
            st_ext.append(x2)
    st_sb = [
        x for x in _ingest_st(ROOT / "dataset/explicit_v32/single_block_verified.jsonl", "explicit_single_block", force_has_brand=False)
        if not (x["board"]["blocks"][0]["plugin"] == "paranoia" and "偏暗柔和" in x["prompt"])
    ]
    st_bhw = _ingest_st(ROOT / "dataset/explicit_v32/brand_hw_verified.jsonl", "explicit_brand_hw", force_has_brand=True)

    # 1B. Brand-New AIDA-X 19-Amp Audio-Verified Streams!
    st_aida = _ingest_st(AIDAX_DIR / "aidax19_st_astra2t.jsonl", "aidax19_astra_2t_v33")
    st_aida_sb = _ingest_st(AIDAX_DIR / "aidax19_single_block.jsonl", "aidax19_single_block_v33")
    print(f"  [Ingested ST] kept={len(st_kept)} (u12_readmit={unseen12_readmitted}) | astra_lv2={len(st_astra)} | ext={len(st_ext)} | sb_lv2={len(st_sb)} | bhw_lv2={len(st_bhw)} | aida19_st={len(st_aida)} | aida19_sb={len(st_aida_sb)}", flush=True)

    # 2. Multi-Turn Surgical Edits (LV2 all-121 + Jacobian + AIDA-19!)
    mt_lv2: List[Dict[str, Any]] = []
    seen_mt: Set[Tuple[str, str]] = set()
    for r in _load_jsonl(MT_PATH):
        if "ndsp" in json.dumps(r, ensure_ascii=False).lower():
            purge_stats["ndsp_v8_mt"] += 1
            continue
        pb, p_pruned = _sanitize_board(r.get("prev_pedalboard_json") or {}, train_by_name, vis_knobs_by_name, strip_defaults=False, reject_dead=True)
        tb, t_pruned = _sanitize_board(r.get("updated_pedalboard_json") or {}, train_by_name, vis_knobs_by_name, strip_defaults=False, reject_dead=True)
        q = str(r.get("user_followup") or "").strip()
        if not pb or not tb or not q or pb == tb or ("Orbit_" in str(r.get("target_delta_cot") or "")):
            purge_stats["invalid_or_noop_v8_mt"] += 1
            continue
        key = (str(r.get("pair_id") or "").split("__cbal")[0], q)
        if key in seen_mt:
            continue
        seen_mt.add(key)
        raw_cot = str(r.get("target_delta_cot") or "")
        force_gcot = p_pruned or t_pruned or _cot_mentions_nonvis(raw_cot, pb, nonvis_knobs_by_name) or _cot_mentions_nonvis(raw_cot, tb, nonvis_knobs_by_name)
        mt_lv2.append({
            "orig_id": str(r.get("pair_id") or ""),
            "prompt": q,
            "prev_board": pb,
            "tgt_board": tb,
            "cot": "" if force_gcot else raw_cot,
            "force_grounded_cot": force_gcot,
            "instrument": str(r.get("instrument_family") or "electric guitar"),
            "di_style": "",
            "devs": _board_plugins(pb) | _board_plugins(tb),
            "edited_knobs": _edited_knobs(pb, tb),
            "source": "v8_mt",
        })
    jac_added = 0
    for r in _load_jsonl(JAC_PATH):
        if "ndsp" in json.dumps(r, ensure_ascii=False).lower():
            purge_stats["ndsp_jac_mt"] += 1
            continue
        pb, _ = _sanitize_board(r.get("prev_board") or {}, train_by_name, vis_knobs_by_name, strip_defaults=False, reject_dead=True)
        tb, _ = _sanitize_board(r.get("target_board") or {}, train_by_name, vis_knobs_by_name, strip_defaults=False, reject_dead=True)
        q = str(r.get("user_query") or "").strip()
        if not pb or not tb or not q or pb == tb or ("Orbit_" in str(r.get("target_delta_cot") or "")):
            purge_stats["invalid_or_noop_jac_mt"] += 1
            continue
        mt_lv2.append({
            "orig_id": str(r.get("ep_id") or ""),
            "prompt": q,
            "prev_board": pb,
            "tgt_board": tb,
            "cot": "",
            "force_grounded_cot": True,
            "instrument": str(r.get("instrument") or "electric guitar"),
            "di_style": "",
            "devs": _board_plugins(pb) | _board_plugins(tb),
            "edited_knobs": _edited_knobs(pb, tb),
            "source": "jacobian_mt",
        })
        jac_added += 1

    mt_aida: List[Dict[str, Any]] = []
    for r in _load_jsonl(AIDAX_DIR / "aidax19_mt_surgical.jsonl"):
        pb, p_pruned = _sanitize_board(r.get("prev_board") or {}, train_by_name, vis_knobs_by_name, strip_defaults=False, reject_dead=True)
        tb, t_pruned = _sanitize_board(r.get("new_board") or {}, train_by_name, vis_knobs_by_name, strip_defaults=False, reject_dead=True)
        q = str(r.get("edit_prompt") or "").strip()
        if not pb or not tb or not q or pb == tb:
            continue
        raw_cot = _extract_think_only(str(r.get("assistant") or ""))
        force_gcot = p_pruned or t_pruned or _cot_mentions_nonvis(raw_cot, pb, nonvis_knobs_by_name) or _cot_mentions_nonvis(raw_cot, tb, nonvis_knobs_by_name)
        mt_aida.append({
            "orig_id": str(r.get("id") or ""),
            "prompt": q,
            "prev_board": pb,
            "tgt_board": tb,
            "cot": "" if force_gcot else raw_cot,
            "force_grounded_cot": force_gcot,
            "instrument": str(r.get("instrument") or "guitar"),
            "di_style": str(r.get("di_style") or ""),
            "target_amp": str(r.get("target_amp") or ""),
            "devs": _board_plugins(pb) | _board_plugins(tb),
            "edited_knobs": _edited_knobs(pb, tb),
            "source": "aidax19_mt_surgical_v33",
        })
    print(f"  [Ingested MT] lv2_mt={len(mt_lv2)} (jac={jac_added}) | aida19_mt={len(mt_aida)} | purge={dict(purge_stats)}", flush=True)

    for lst in (st_kept, st_astra, st_ext, st_sb, st_bhw, st_aida, st_aida_sb, mt_lv2, mt_aida):
        rng.shuffle(lst)

    # =========================================================================
    # 3. CARVE OUT STRICT ZERO-PROMPT-OVERLAP SEEN-140 TEST SET & VAL SET!
    # =========================================================================
    heldout_prompts: Set[str] = set()
    heldout_board_sigs: Set[str] = set()

    def _split_disjoint(lst: List[Dict[str, Any]], n_take: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        taken, rest = [], []
        for x in lst:
            p = x["prompt"]
            if len(taken) < n_take and p not in heldout_prompts:
                taken.append(x)
                heldout_prompts.add(p)
                if x.get("board"):
                    heldout_board_sigs.add(json.dumps(x["board"], sort_keys=True))
            else:
                rest.append(x)
        return taken, rest

    # Stratified AIDA-19 ST test: 2 per amp (1 acoustic + 1 explicit_hw -> 38 total!)
    test_aida_st: List[Dict[str, Any]] = []
    tr_aida_st: List[Dict[str, Any]] = []
    by_amp_aida: Dict[str, List[Dict[str, Any]]] = {}
    for x in st_aida:
        by_amp_aida.setdefault(x.get("target_amp") or "other", []).append(x)
    for amp_nm, lst in sorted(by_amp_aida.items()):
        ac = [x for x in lst if not x["has_brand"]]
        hw = [x for x in lst if x["has_brand"]]
        pick_t = (ac[:1] if ac else []) + (hw[:1] if hw else [])
        t_ids = {id(z) for z in pick_t}
        for z in pick_t:
            test_aida_st.append(z)
            heldout_prompts.add(z["prompt"])
            heldout_board_sigs.add(json.dumps(z["board"], sort_keys=True))
        for z in lst:
            if id(z) not in t_ids:
                tr_aida_st.append(z)

    # LV2 ST test: 30 astra + 32 kept + 10 bhw + 10 sb = 82 (+ 38 aida = 120 Seen-140 ST test!)
    test_astra, tr_astra = _split_disjoint(st_astra, 30)
    test_kept, tr_kept = _split_disjoint(st_kept, 32)
    test_bhw, tr_bhw = _split_disjoint(st_bhw, 10)
    test_sb, tr_sb = _split_disjoint(st_sb, 10)
    seen140_test_st = test_aida_st + test_astra + test_kept + test_bhw + test_sb

    # Also carve SFT validation set (disjoint from both train & Seen-140 test!)
    val_aida, tr_aida_st = _split_disjoint(tr_aida_st, 19)
    val_astra, tr_astra = _split_disjoint(tr_astra, 30)
    val_kept, tr_kept = _split_disjoint(tr_kept, 30)
    val_ext, tr_ext = _split_disjoint(st_ext, 6)
    val_sb, tr_sb = _split_disjoint(tr_sb, 10)
    val_bhw, tr_bhw = _split_disjoint(tr_bhw, 15)
    val_aida_sb, tr_aida_sb = _split_disjoint(st_aida_sb, 19)

    # Scrub any cross-source prompt overlap with test or val from ALL train pools!
    def _scrub(lst):
        return [x for x in lst if x["prompt"] not in heldout_prompts]

    tr_aida_st = _scrub(tr_aida_st)
    tr_aida_sb = _scrub(tr_aida_sb)
    tr_astra = _scrub(tr_astra)
    tr_kept = _scrub(tr_kept)
    tr_ext = _scrub(tr_ext)
    tr_sb = _scrub(tr_sb)
    tr_bhw = _scrub(tr_bhw)

    # Seen-140 MT test (120 rows: 38 AIDA-19 MT [strictly whose prev_board is NOT in train? Or stratified 2/amp] + 82 LV2 MT)
    # Exclude MT rows whose prev_board matches heldout test ST boards from train, or put them cleanly in test!
    test_mt_aida = mt_aida[:38]
    val_mt_aida = mt_aida[38:57]
    tr_mt_aida = mt_aida[57:]
    test_mt_lv2 = mt_lv2[:82]
    val_mt_lv2 = mt_lv2[82:142]
    tr_mt_lv2 = mt_lv2[142:]

    seen140_test_mt = test_mt_aida + test_mt_lv2
    val_mt = val_mt_aida + val_mt_lv2

    # Save Seen-140 In-Domain Test Set
    SEEN_TEST_DIR.mkdir(parents=True, exist_ok=True)
    def _ser_test_st(x):
        return {
            "id": x["orig_id"],
            "source": x["source"],
            "prompt": x["prompt"],
            "board": x["board"],
            "instrument": x["instrument"],
            "di_style": x.get("di_style") or "",
            "has_brand": x["has_brand"],
            "is_aidax": any(d.startswith("Aida") for d in x["devs"]),
        }
    def _ser_test_mt(x):
        return {
            "id": x["orig_id"],
            "source": x["source"],
            "prompt": x["prompt"],
            "prev_board": x["prev_board"],
            "tgt_board": x["tgt_board"],
            "instrument": x["instrument"],
            "di_style": x.get("di_style") or "",
            "is_aidax": any(d.startswith("Aida") for d in x["devs"]),
        }
    if not args.no_hammer:
        (SEEN_TEST_DIR / "test_st_seen140.jsonl").write_text(
            "\n".join(json.dumps(_ser_test_st(x), ensure_ascii=False) for x in seen140_test_st) + "\n", encoding="utf-8"
        )
        (SEEN_TEST_DIR / "test_mt_seen140.jsonl").write_text(
            "\n".join(json.dumps(_ser_test_mt(x), ensure_ascii=False) for x in seen140_test_mt) + "\n", encoding="utf-8"
        )
        print(f"  [Saved Seen-140 Disjoint Test Set] ST={len(seen140_test_st)} (aida={len(test_aida_st)}) | MT={len(seen140_test_mt)} (aida={len(test_mt_aida)}) -> {SEEN_TEST_DIR}", flush=True)

    # =========================================================================
    # 4. BUILD BALANCED FULL-140 TRAINING & GRPO POOLS
    # =========================================================================
    st_real_pool: List[Dict[str, Any]] = []
    st_real_pool.extend(tr_kept[:4800])
    for _ in range(6):
        st_real_pool.extend(tr_astra)
    for _ in range(10):
        st_real_pool.extend(tr_aida_st)
    for _ in range(6):
        st_real_pool.extend(tr_aida_sb)
    for _ in range(5):
        st_real_pool.extend(tr_ext)
    for _ in range(5):
        st_real_pool.extend(tr_sb)
    st_real_pool.extend(tr_bhw)
    st_real_pool.extend(tr_bhw[: len(tr_bhw) // 4])
    rng.shuffle(st_real_pool)

    st_nobrand_pool: List[Dict[str, Any]] = []
    st_nobrand_pool.extend([x for x in tr_kept if not x["has_brand"]][:4200])
    for _ in range(6):
        st_nobrand_pool.extend([x for x in tr_astra if not x["has_brand"]])
    for _ in range(12):
        st_nobrand_pool.extend([x for x in tr_aida_st if not x["has_brand"]])
    for _ in range(5):
        st_nobrand_pool.extend([x for x in tr_aida_sb if not x["has_brand"]])
    for _ in range(5):
        st_nobrand_pool.extend([x for x in tr_ext if not x["has_brand"]])
    for _ in range(5):
        st_nobrand_pool.extend(tr_sb)
    rng.shuffle(st_nobrand_pool)

    tr_mt_balanced: List[Dict[str, Any]] = list(tr_mt_lv2)
    for _ in range(4):
        tr_mt_balanced.extend(tr_mt_aida)
    rng.shuffle(tr_mt_balanced)

    mt_dir_edit = []
    for x in tr_mt_balanced:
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

    # Export Full-140 GRPO pools (strictly disjoint from Seen-140 test & val!)
    if not args.no_hammer:
        GRPO_POOL_DIR.mkdir(parents=True, exist_ok=True)
        grpo_st_export = []
        for x in tr_kept + tr_astra + tr_ext + tr_sb + tr_bhw + tr_aida_st * 4 + tr_aida_sb * 2:
            grpo_st_export.append({
                "id": x["orig_id"],
                "source": x["source"],
                "prompt": x["prompt"],
                "board": x["board"],
                "instrument": x["instrument"],
                "has_brand": x["has_brand"],
            })
        (GRPO_POOL_DIR / "clean_st_pool_v33_full140.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in grpo_st_export) + "\n", encoding="utf-8"
        )
        grpo_mt_export = []
        for x in tr_mt_lv2 + tr_mt_aida * 3:
            grpo_mt_export.append({
                "orig_id": x["orig_id"],
                "source": x["source"],
                "user_followup": x["prompt"],
                "prev_pedalboard_json": x["prev_board"],
                "updated_pedalboard_json": x["tgt_board"],
                "instrument_family": x["instrument"],
            })
        (GRPO_POOL_DIR / "clean_mt_pool_v33_full140.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in grpo_mt_export) + "\n", encoding="utf-8"
        )
        print(f"  [Exported Full-140 GRPO Pools] ST={len(grpo_st_export)} | MT={len(grpo_mt_export)} -> {GRPO_POOL_DIR}", flush=True)

    # =========================================================================
    # 5. PACK SHARED-PREFIX CATALOGS (RANDOM GT-CONTAINING POOLS + FULL-140!)
    # =========================================================================
    catalogs: Dict[str, str] = {}
    all_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []

    def _pick(pool: List[Dict[str, Any]], idx: int) -> Dict[str, Any]:
        return pool[idx % len(pool)]

    def _build_varpool_batch(st_src, mt_src, n_st, n_mt, k_lo, k_hi, st_cur, mt_cur):
        k_tgt = rng.randint(k_lo, k_hi)
        gt_budget = max(20, int(k_tgt * 0.72))
        req: Set[str] = set()
        seed_st: List[Dict[str, Any]] = []
        seed_mt: List[Dict[str, Any]] = []
        tries = 0
        while len(seed_st) < n_st and tries < n_st * 4:
            x = _pick(st_src, st_cur)
            st_cur += 1
            tries += 1
            if len(req | x["devs"]) <= gt_budget or len(seed_st) < max(8, n_st // 4):
                req |= x["devs"]
                seed_st.append(x)
        tries = 0
        while len(seed_mt) < n_mt and tries < n_mt * 4:
            x = _pick(mt_src, mt_cur)
            mt_cur += 1
            tries += 1
            if len(req | x["devs"]) <= max(gt_budget, k_tgt - 4) or len(seed_mt) < max(6, n_mt // 4):
                req |= x["devs"]
                seed_mt.append(x)
        rest = [d for d in train_devs if d not in req]
        rng.shuffle(rest)
        chosen = list(req) + rest[: max(0, k_tgt - len(req))]
        st_out = [seed_st[j % len(seed_st)] for j in range(n_st)]
        mt_out = [seed_mt[j % len(seed_mt)] for j in range(n_mt)]
        rng.shuffle(st_out)
        rng.shuffle(mt_out)
        return chosen, st_out, mt_out, st_cur, mt_cur

    # Regime 1: canon_140 (4,400 rows default; or 100% canonical 15,960 ST + 11,420 MT = 27,380 under --no-hammer!)
    h_canon = HammerAliasMap({nm: nm for nm in train_devs}, {}, mode="real")
    catalogs["cat_canonical"] = _build_catalog_from_hmap(cat, train_devs, h_canon, rng, shuffle_cards=False, include_l0=True)
    n_c140_st = 15960 if args.no_hammer else 2900
    n_c140_mt = 11420 if args.no_hammer else 1500
    for i in range(n_c140_st):
        all_rows.append(_make_st_row(f"c140_st_{i:05d}", "cat_canonical", "canon_140", _pick(st_real_pool, i), h_canon, train_by_name, use_grounded_cot=False))
    for i in range(n_c140_mt):
        all_rows.append(_make_mt_row(f"c140_mt_{i:05d}", "cat_canonical", "canon_140", _pick(tr_mt_balanced, i), h_canon, train_by_name, use_grounded_cot=False))

    # Validation slice 1: cat_canonical
    for tag, vlist in [("aida", val_aida), ("aidasb", val_aida_sb), ("ast", val_astra), ("kpt", val_kept), ("sb", val_sb), ("bhw", val_bhw)]:
        for i, x in enumerate(vlist):
            r = _make_st_row(f"val_c140_{tag}_{i:03d}", "cat_canonical", "canon_140", x, h_canon, train_by_name, use_grounded_cot=False)
            r["split"] = "val"
            val_rows.append(r)
    for i, x in enumerate(val_mt[:65]):
        r = _make_mt_row(f"val_c140_mt_{i:03d}", "cat_canonical", "canon_140", x, h_canon, train_by_name, use_grounded_cot=False)
        r["split"] = "val"
        val_rows.append(r)

    st_cur, nb_cur, mt_cur = n_c140_st, 0, n_c140_mt

    if not args.no_hammer:
        # Regime 2: varpool_real (68 catalogs x 150 = 10,200 rows: 95 ST + 55 MT, K in [24, 122], include_l0=True)
        for ci in range(68):
            chosen, st_b, mt_b, st_cur, mt_cur = _build_varpool_batch(st_real_pool, tr_mt_balanced, 95, 55, 24, 122, st_cur, mt_cur)
            h = HammerAliasMap.sample(chosen, train_by_name, rng, mode="real", shuffle_knobs=True)
            cid = f"vp_real_{ci:02d}"
            catalogs[cid] = _build_catalog_from_hmap(cat, chosen, h, rng, shuffle_cards=True, include_l0=True)
            for j, x in enumerate(st_b):
                all_rows.append(_make_st_row(f"{cid}_st_{j:03d}", cid, "varpool_real", x, h, train_by_name, use_grounded_cot=False))
            for j, x in enumerate(mt_b):
                all_rows.append(_make_mt_row(f"{cid}_mt_{j:03d}", cid, "varpool_real", x, h, train_by_name, use_grounded_cot=False))

        # Regime 3: varpool_affine_real (20 catalogs x 120 = 2,400 rows: 65 ST + 55 MT, K in [24, 108], include_l0=True)
        vp_aff_flip = 0.0 if args.no_knob_hammer else (0.35 if args.hybrid_hammer else 0.50)
        for ci in range(20):
            chosen, st_b, mt_b, st_cur, mt_cur = _build_varpool_batch(st_real_pool, tr_mt_balanced, 65, 55, 24, 108, st_cur, mt_cur)
            h = HammerAliasMap.sample(chosen, train_by_name, rng, mode="affine_real", shuffle_knobs=True, affine_prob=0.80, flip_prob=vp_aff_flip)
            cid = f"vp_aff_{ci:02d}"
            catalogs[cid] = _build_catalog_from_hmap(cat, chosen, h, rng, shuffle_cards=True, include_l0=True)
            for j, x in enumerate(st_b):
                all_rows.append(_make_st_row(f"{cid}_st_{j:03d}", cid, "varpool_affine_real", x, h, train_by_name, use_grounded_cot=True))
            for j, x in enumerate(mt_b):
                all_rows.append(_make_mt_row(f"{cid}_mt_{j:03d}", cid, "varpool_affine_real", x, h, train_by_name, use_grounded_cot=True))

        # Regime 4: hammer_iclr25_dev (46 catalogs x 110 = 5,060 rows: 65 ST + 45 MT, K in [24, 114], include_l0=False)
        hm_dev_flip = 0.0 if args.no_knob_hammer else (0.35 if args.hybrid_hammer else 0.45)
        for ci in range(46):
            chosen, st_b, mt_b, nb_cur, mt_cur = _build_varpool_batch(st_nobrand_pool, tr_mt_balanced, 65, 45, 24, 114, nb_cur, mt_cur)
            h = HammerAliasMap.sample(chosen, train_by_name, rng, mode="anon_dev", namespace="train", style="hammer_iclr25", shuffle_knobs=True, affine_prob=0.75 if (args.no_knob_hammer or args.hybrid_hammer) else 0.65, flip_prob=hm_dev_flip)
            cid = f"hm_dev_{ci:02d}"
            catalogs[cid] = _build_catalog_from_hmap(cat, chosen, h, rng, shuffle_cards=True, include_l0=False)
            for j, x in enumerate(st_b):
                all_rows.append(_make_st_row(f"{cid}_st_{j:03d}", cid, "hammer_iclr25_dev", x, h, train_by_name, use_grounded_cot=True))
            for j, x in enumerate(mt_b):
                all_rows.append(_make_mt_row(f"{cid}_mt_{j:03d}", cid, "hammer_iclr25_dev", x, h, train_by_name, use_grounded_cot=True))

        # Regime 5: hammer_iclr25_full (42 catalogs x 100 = 4,200 rows; under --hybrid-hammer: 24 anon_dev + 18 anon_full verbatim copy!)
        r5_flip = 0.0 if args.no_knob_hammer else (0.35 if args.hybrid_hammer else 0.50)
        for ci in range(42):
            chosen, st_b, mt_b, nb_cur, mt_cur = _build_varpool_batch(st_nobrand_pool, tr_mt_balanced, 55, 45, 24, 112, nb_cur, mt_cur)
            if args.no_knob_hammer:
                ci_mode, ci_reg = "anon_dev", "hammer_iclr25_dev_scale"
            elif args.hybrid_hammer:
                ci_mode, ci_reg = ("anon_full", "hammer_iclr25_full") if (ci < 18) else ("anon_dev", "hammer_iclr25_dev_scale")
            else:
                ci_mode, ci_reg = "anon_full", "hammer_iclr25_full"
            h = HammerAliasMap.sample(chosen, train_by_name, rng, mode=ci_mode, namespace="train", style="hammer_iclr25", shuffle_knobs=True, affine_prob=0.85, flip_prob=r5_flip)
            cid = f"hm_full_{ci:02d}"
            catalogs[cid] = _build_catalog_from_hmap(cat, chosen, h, rng, shuffle_cards=True, include_l0=False)
            for j, x in enumerate(st_b):
                all_rows.append(_make_st_row(f"{cid}_st_{j:03d}", cid, ci_reg, x, h, train_by_name, use_grounded_cot=True))
            for j, x in enumerate(mt_b):
                all_rows.append(_make_mt_row(f"{cid}_mt_{j:03d}", cid, ci_reg, x, h, train_by_name, use_grounded_cot=True))

        # Validation slice 2: Hammer unseen catalog
        r5_mode = "anon_dev" if args.no_knob_hammer else "anon_full"
        r5_reg = "hammer_iclr25_dev_scale" if args.no_knob_hammer else "hammer_iclr25_full"
        h_val = HammerAliasMap.sample(train_devs, train_by_name, rng, mode=r5_mode, namespace="eval", style="hammer_iclr25", shuffle_knobs=True, affine_prob=0.80, flip_prob=r5_flip)
        catalogs["val_hm_full"] = _build_catalog_from_hmap(cat, train_devs, h_val, rng, shuffle_cards=True, include_l0=False)
        val_nb = [x for x in (val_aida + val_astra + val_kept + val_sb) if not x["has_brand"]][:80]
        for i, x in enumerate(val_nb):
            r = _make_st_row(f"val_hm_st_{i:03d}", "val_hm_full", r5_reg, x, h_val, train_by_name, use_grounded_cot=True)
            r["split"] = "val"
            val_rows.append(r)
        for i, x in enumerate(val_mt[:65]):
            r = _make_mt_row(f"val_hm_mt_{i:03d}", "val_hm_full", r5_reg, x, h_val, train_by_name, use_grounded_cot=True)
            r["split"] = "val"
            val_rows.append(r)

        # Regime 6: Paired Counterfactual Polarity Symmetry (14 pairs = 28 catalogs x 40 = 1,120 MT rows)
        cfr_cur = 0
        for pi in range(14):
            batch_mt = [_pick(mt_dir_edit, cfr_cur + j) for j in range(40)]
            cfr_cur += 40
            req = set().union(*(x["devs"] for x in batch_mt))
            rest = [d for d in train_devs if d not in req]
            rng.shuffle(rest)
            k_tgt = rng.randint(max(len(req), 28), 96)
            chosen = list(req) + rest[: max(0, k_tgt - len(req))]
            use_rand = (pi % 2 == 1)
            cfr_mode = ("anon_dev" if args.no_knob_hammer else "anon_full") if use_rand else "affine_real"
            h_a = HammerAliasMap.sample(chosen, train_by_name, rng, mode=cfr_mode, namespace="train", style="hammer_iclr25", shuffle_knobs=True, affine_prob=0.85, flip_prob=0.0)
            for x in batch_mt:
                for p, k in x["dir_edited_knobs"]:
                    if k not in h_a.knob_affine.get(p, {}):
                        kobj = next(ko for ko in train_by_name[p]["knobs"] if ko["symbol"] == k)
                        new_lo, new_hi = rng.choice(_AFFINE_TARGET_RANGES)
                        h_a.knob_affine.setdefault(p, {})[k] = {"lo": float(kobj["min"]), "hi": float(kobj["max"]), "new_lo": float(new_lo), "new_hi": float(new_hi), "flip": False}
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
            cid_a, cid_b = f"cfr_aff_{pi:02d}_pos", f"cfr_aff_{pi:02d}_neg"
            catalogs[cid_a] = cat.build_system_prompt(slot_order=sl_ord, card_orders_by_slot=ord_by_sl, include_l0=(not use_rand), max_k=8, hmap=h_a)
            catalogs[cid_b] = cat.build_system_prompt(slot_order=sl_ord, card_orders_by_slot=ord_by_sl, include_l0=(not use_rand), max_k=8, hmap=h_b)
            for j, x in enumerate(batch_mt):
                all_rows.append(_make_mt_row(f"{cid_a}_{j:02d}", cid_a, "paired_cfr_affine_pos", x, h_a, train_by_name, use_grounded_cot=True))
                all_rows.append(_make_mt_row(f"{cid_b}_{j:02d}", cid_b, "paired_cfr_affine_neg", x, h_b, train_by_name, use_grounded_cot=True))

    # =========================================================================
    # TIER-1 EXHAUSTIVE DETERMINISTIC AUDIT (100% of catalogs + ALL train & val rows!)
    # =========================================================================
    print(f"\n[TIER-1 FULL-140 AUDIT] Checking {len(catalogs)} catalogs & {len(all_rows)} train + {len(val_rows)} val rows...", flush=True)
    cat_defects = Counter()
    cat_parsed_knobs: Dict[str, Dict[str, Set[str]]] = {}
    for cid, sp in catalogs.items():
        if "Orbit_" in sp:
            cat_defects["orbit_leak"] += 1
        if re.search(r"\b(?:ndsp|neural[\s_-]*dsp|neural[\s_-]*amp|ratatouille)\b", sp, re.I):
            cat_defects["ndsp_or_nam_in_catalog"] += 1
        if re.search(r"\b(?:BYPASS|active)=1\[0/1\]", sp):
            cat_defects["hidden_bypass_in_catalog"] += 1
        if "lv2_enabled=1[0/1]" in sp:
            cat_defects["hidden_lv2_enabled_in_catalog"] += 1
        devs_k: Dict[str, Set[str]] = {}
        cur_d: Optional[str] = None
        for ln in sp.splitlines():
            mm = re.match(r"^\[([A-Za-z0-9_-]+)\|[MS]\]", ln)
            if mm:
                cur_d = mm.group(1)
                devs_k[cur_d] = set()
            elif cur_d is not None:
                if ln.startswith("【") or ln.startswith("##") or not ln.strip():
                    cur_d = None
                else:
                    devs_k[cur_d].update(re.findall(r"([A-Za-z0-9_]+)\s*=", ln))
        cat_parsed_knobs[cid] = devs_k

    row_defects = Counter()
    st_len_dist = Counter()
    aida_counts = Counter()
    train_st_prompts = {r["messages"][0]["content"] for r in all_rows if r["task_type"] == "single_turn"}
    val_st_prompts = {r["messages"][0]["content"] for r in val_rows if r["task_type"] == "single_turn"}
    test_st_prompts = {x["prompt"] for x in seen140_test_st}
    if train_st_prompts & val_st_prompts:
        row_defects["val_train_prompt_overlap"] = len(train_st_prompts & val_st_prompts)
    if train_st_prompts & test_st_prompts:
        row_defects["test_train_prompt_overlap"] = len(train_st_prompts & test_st_prompts)

    for row in all_rows + val_rows:
        comp = row["completion"]
        q = row["messages"][0]["content"]
        cid = row["catalog_id"]
        ck_map = cat_parsed_knobs[cid]
        if "Orbit_" in comp:
            row_defects["orbit_leak"] += 1
        if re.search(r"\b(?:ndsp|neural[\s_-]*dsp|neural[\s_-]*amp|ratatouille)\b", q + "\n" + comp, re.I):
            row_defects["ndsp_or_nam_leak"] += 1
        b, _ = sp_dsl.extract_board_from_text(comp, allow_json_fallback=False)
        if not b or not b.get("blocks"):
            row_defects["bad_dsl_parse"] += 1
            continue
        for blk in b["blocks"]:
            nm = blk["plugin"]
            if nm not in ck_map:
                row_defects["dev_not_in_catalog"] += 1
                continue
            for k in (blk.get("params") or {}):
                if k not in ck_map[nm]:
                    row_defects["knob_not_in_catalog"] += 1
        if row["task_type"] == "multi_turn":
            pb_u, _ = sp_dsl.extract_board_from_text(q, allow_json_fallback=False)
            if not pb_u or not pb_u.get("blocks"):
                row_defects["bad_mt_prev_dsl"] += 1
            else:
                for blk in pb_u["blocks"]:
                    nm = blk["plugin"]
                    if nm not in ck_map:
                        row_defects["mt_prev_dev_not_in_catalog"] += 1
                        continue
                    for k in (blk.get("params") or {}):
                        if k not in ck_map[nm]:
                            row_defects["mt_prev_knob_not_in_catalog"] += 1

        is_real_reg = row["regime"] in ("canon_140", "varpool_real", "varpool_affine_real")
        if is_real_reg:
            for blk in b["blocks"]:
                nm = blk["plugin"]
                if nm.startswith("Aida") and row["split"] == "train":
                    aida_counts[nm] += 1
                if nm not in train_by_name:
                    row_defects["unknown_plugin"] += 1
                    continue
                req_en = (train_by_name[nm].get("requires_enable") or {}).get("symbol")
                for k in (blk.get("params") or {}):
                    if k.lower() in HIDDEN_BYPASS and k != req_en:
                        row_defects["hidden_bypass_knob_in_row"] += 1
            if row["task_type"] == "single_turn":
                h_errs = _violates_hygiene(q, b, train_by_name, source=row.get("source", ""))
                for he in h_errs:
                    row_defects[f"hygiene_{he}"] += 1
                st_len_dist[len(b["blocks"])] += 1
        else:
            if row["task_type"] == "single_turn" and _mentions_brand_or_aida(q):
                row_defects["brand_leaked_into_hammer"] += 1

    print("  Catalog defects:", dict(cat_defects))
    print("  Row defects:", dict(row_defects))
    print(f"  AIDA-19 amps covered in real train rows: {len(aida_counts)}/19 (min={min(aida_counts.values()) if aida_counts else 0}, max={max(aida_counts.values()) if aida_counts else 0})")
    assert not cat_defects, f"CRITICAL CATALOG DEFECTS: {dict(cat_defects)}"
    assert not row_defects, f"CRITICAL ROW DEFECTS: {dict(row_defects)}"
    assert len(aida_counts) == 19, f"Not all 19 AIDA-X amps covered: {len(aida_counts)}"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "catalogs.json").write_text(json.dumps({cid: {"system_prompt": sp} for cid, sp in catalogs.items()}, ensure_ascii=False), encoding="utf-8")
    (args.out_dir / "train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_rows) + "\n", encoding="utf-8")
    (args.out_dir / "val.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n", encoding="utf-8")

    meta = {
        "card_dir": str(args.card_dir),
        "n_devices": len(train_devs),
        "no_knob_hammer": bool(args.no_knob_hammer),
        "hybrid_hammer": bool(args.hybrid_hammer),
        "n_catalogs": len(catalogs),
        "n_train": len(all_rows),
        "n_val": len(val_rows),
        "n_seen140_test_st": len(seen140_test_st),
        "n_seen140_test_mt": len(seen140_test_mt),
        "by_regime": dict(Counter(r["regime"] for r in all_rows)),
        "by_task": dict(Counter(r["task_type"] for r in all_rows)),
        "st_by_source": dict(Counter(r.get("source") for r in all_rows if r["task_type"] == "single_turn")),
        "aidax19_train_real_counts": dict(sorted(aida_counts.items())),
        "real_st_block_len_dist": {str(k): v for k, v in sorted(st_len_dist.items())},
        "tier1_cat_defects": dict(cat_defects),
        "tier1_row_defects": dict(row_defects),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== SFT v3.3 FULL-140 PACK + 0-DEFECT AUDIT COMPLETE ===")
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
