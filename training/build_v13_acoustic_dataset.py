#!/usr/bin/env python3
"""Build V13 Full-121 Pure-Acoustic SFT + Same-Prompt DPO Dataset (Zero Community ST Pollution!).

Replaces ALL polluted old community single-turn training chains (`71% GxUltraCab`, `80%` missing chorus)
with pure blind-ear winners from the 2,200-prompt Same-Prompt Tournament-4pack arena, while preserving
100% of V12's clean surgical multi-turn, K-turn, BugFix, and Hammer zero-shot unseen-gear capabilities
under `DenseCatalogV13` (Full-121 static cards + ~900-token measured-LV2 acoustic top index).

Outputs under `/data/local/guitar_oia_train/dataset/packed_qwen06b_v13_acoustic_sp/`:
  - `catalogs.json`   (31 shared DenseCatalogV13 prefixes: canonical + 10 shuf + 10 hdev + 10 hfull)
  - `train.jsonl`     (Pure-Acoustic ST winners + Clean MT + K-Turn + BugFix)
  - `val.jsonl`       (Held-out Acoustic ST val + Clean MT val + BugFix val)
  - `dpo_pairs.jsonl` (Exact Same-Prompt Acoustic Preference Pairs with margin >= 1.5)
  - `manifest.json`   (Full distribution, emergent cab stats, token lengths, zero-leakage audit)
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
from typing import Any, Dict, List, Optional, Set, Tuple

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
from dense_catalog_v12 import render_qwen3_system_prefix  # type: ignore
from dense_catalog_v13 import DenseCatalogV13  # type: ignore
from gear_rag import SlotStratifiedGearRAG  # type: ignore
from hammer_alias import HammerAliasMap, prompt_mentions_real_brand  # type: ignore

V8_DIR = ROOT / "dataset" / "v8_multiturn_sp_dsl"
CARD_DIR = ROOT / "card_pipeline" / "out" / "cards_v25"
TOURN_DIR = ROOT / "dataset" / "v13_acoustic_tournament"
OUT_DIR = ROOT / "dataset" / "packed_qwen06b_v13_acoustic_sp"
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tourn-dir", default=str(TOURN_DIR))
    ap.add_argument("--v8-dir", default=str(V8_DIR))
    ap.add_argument("--card-dir", default=str(CARD_DIR))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--min-win-score", type=float, default=7.5)
    ap.add_argument("--dpo-min-margin", type=float, default=1.5)
    ap.add_argument("--max-k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261223)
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

    # 1. Build 31 deterministic Full-121 V13 catalogs (with Measured-LV2 Acoustic Top Routing Index!)
    catalog_prompts: Dict[str, str] = {}
    catalog_meta: Dict[str, Dict[str, Any]] = {}
    catalog_hmaps: Dict[str, HammerAliasMap] = {}

    canon_hmap = HammerAliasMap({nm: nm for nm in cat.canonical_names}, {}, mode="real")
    catalog_prompts["cat_canonical"] = cat.canonical_system_prompt(max_k=args.max_k)
    catalog_meta["cat_canonical"] = {"regime": "canonical", "mode": "real", "include_l0": True}
    catalog_hmaps["cat_canonical"] = canon_hmap

    shuf_ids, hdev_ids, hfull_ids = [], [], []
    for i in range(10):
        cid = f"cat_shuf_{i:02d}"
        sp, hm = cat.sample_shuffled_catalog(rng, mode="real", namespace="train", max_k=args.max_k)
        catalog_prompts[cid] = sp
        catalog_meta[cid] = {"regime": "shuf_real", "mode": "real", "include_l0": True}
        catalog_hmaps[cid] = hm
        shuf_ids.append(cid)
    for i in range(10):
        cid = f"cat_hdev_{i:02d}"
        sp, hm = cat.sample_shuffled_catalog(rng, mode="anon_dev", namespace="train", max_k=args.max_k)
        catalog_prompts[cid] = sp
        catalog_meta[cid] = {"regime": "hammer_dev", "mode": "anon_dev", "include_l0": False}
        catalog_hmaps[cid] = hm
        hdev_ids.append(cid)
    for i in range(10):
        cid = f"cat_hfull_{i:02d}"
        sp, hm = cat.sample_shuffled_catalog(rng, mode="anon_full", namespace="train", max_k=args.max_k)
        catalog_prompts[cid] = sp
        catalog_meta[cid] = {"regime": "hammer_full", "mode": "anon_full", "include_l0": False}
        catalog_hmaps[cid] = hm
        hfull_ids.append(cid)

    def _pick_catalog(split: str, allow_anon: bool, force_canonical: bool = False) -> Tuple[str, str, HammerAliasMap]:
        if split != "train" or force_canonical:
            return "cat_canonical", "canonical", canon_hmap
        u = rng.random()
        if not allow_anon:
            if u < 0.82:
                return "cat_canonical", "canonical", canon_hmap
            cid = rng.choice(shuf_ids)
            return cid, "shuf_real", catalog_hmaps[cid]
        if u < 0.70:
            return "cat_canonical", "canonical", canon_hmap
        if u < 0.85:
            cid = rng.choice(shuf_ids)
            return cid, "shuf_real", catalog_hmaps[cid]
        if u < 0.95:
            cid = rng.choice(hdev_ids)
            return cid, "hammer_dev", catalog_hmaps[cid]
        cid = rng.choice(hfull_ids)
        return cid, "hammer_full", catalog_hmaps[cid]

    # 2. Collect ALL forbidden test board IDs (zero leakage!)
    test_forbidden_bids: Set[str] = set()
    val_and_test_bids: Set[str] = set()
    for fn in ("test_single_turn.jsonl", "test_multi_turn.jsonl", "test_if_mt_v8_probe.jsonl", "test_kturn_v8_probe.jsonl"):
        p = v8 / fn
        if p.exists():
            for line in p.open(encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    for k in ("board_id", "source_board_id"):
                        if r.get(k):
                            test_forbidden_bids.add(str(r[k]))
                            val_and_test_bids.add(str(r[k]))
    for fn in ("val_single_turn.jsonl", "val_multi_turn.jsonl"):
        p = v8 / fn
        if p.exists():
            for line in p.open(encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    for k in ("board_id", "source_board_id"):
                        if r.get(k):
                            val_and_test_bids.add(str(r[k]))
    v10_probe = ROOT / "dataset" / "packed_qwen06b_v10_card_sp" / "test_v10_bugfix_probe.jsonl"
    if v10_probe.exists():
        for line in v10_probe.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if r.get("source_board_id"):
                    test_forbidden_bids.add(str(r["source_board_id"]))
                    val_and_test_bids.add(str(r["source_board_id"]))

    # 3. Pack Pure Blind-Ear Acoustic Single-Turn Winners + Same-Prompt DPO Pairs!
    ren_map = _load_map(tdir / "stage1_rendered.jsonl")
    t2_map = _load_map(tdir / "stage2_tournament.jsonl")
    # Also load optional Stage-3 CoT-polished overrides if present
    cot_override_p = tdir / "stage3_cot_polished.jsonl"
    cot_overrides = _load_map(cot_override_p) if cot_override_p.exists() else {}

    stats = Counter()
    cab_train_dist = Counter()
    arm_win_kept = Counter()
    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []
    dpo_pairs: List[Dict[str, Any]] = []
    acoustic_board_pool: List[Dict[str, Any]] = []

    pids = sorted(t2_map.keys())
    rng.shuffle(pids)
    val_pid_set = set(pids[:100])

    print(f"[1/4] Packing Pure Blind-Ear Acoustic ST Winners + DPO Pairs from {len(pids)} tournaments ...", flush=True)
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

        # Try ranked arms in descending blind-ear order to pick the highest-scoring clean winner >= min_win_score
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
                stats["tourn_arm_dirty_skip"] += 1
                continue
            ov = cot_overrides.get(pid)
            cot = str(ov["think"]).strip() if (ov and ov.get("arm") == ak and ov.get("think")) else str(am.get("think") or "").strip()
            if not cot or not _check_cot_no_fake_knobs(cot, b, rag):
                stats["tourn_arm_cot_skip"] += 1
                continue
            chosen_arm = ak
            chosen_board = b
            chosen_cot = cot
            chosen_score = sc
            break

        if chosen_arm is None or chosen_board is None:
            stats[f"{split}_acoustic_st_dropped"] += 1
            continue

        arm_win_kept[chosen_arm] += 1
        gt_plgs = _board_plugins(chosen_board)
        for pnm in gt_plgs:
            if cat.by_name.get(pnm, {}).get("slot") == "cab":
                cab_train_dist[pnm] += 1

        # Quality-weighted multiplicity for train (3x for >=8.5, 2x for >=8.0, 1x for >=7.5)
        reps = 1 if is_val else (3 if chosen_score >= 8.5 else (2 if chosen_score >= 8.0 else 1))
        for r_i in range(reps):
            cid, reg, hmap = _pick_catalog(split, allow_anon=allow_anon, force_canonical=(r_i == 0 and not is_val))
            cot_out = hmap.alias_cot_text(chosen_cot, involved_devs=gt_plgs) if hmap.mode != "real" else chosen_cot
            dsl_out = _dsl_fenced(chosen_board, hmap)
            row_obj = {
                "id": f"v13ac_{pid}_r{r_i}",
                "task_type": "single_turn_acoustic",
                "split": split,
                "catalog_id": cid,
                "regime": reg,
                "winner_arm": chosen_arm,
                "blind_ear_score": chosen_score,
                "messages": [{"role": "user", "content": u_text}],
                "completion": f"<think>\n{cot_out}\n</think>\n{dsl_out}",
            }
            (val_rows if is_val else train_rows).append(row_obj)
            stats[f"{split}_acoustic_st_rows"] += 1

        if not is_val:
            acoustic_board_pool.append({
                "board_id": f"v13_{pid}",
                "board": chosen_board,
                "instrument_family": "electric bass" if inst == "bass" else "electric guitar",
                "style_bucket": t2.get("style_bucket") or ("bass_clean" if inst == "bass" else "guitar_clean"),
                "user_prompt": u_text,
            })

            # Build Exact Same-Prompt Acoustic DPO Pairs (up to 2 losers per prompt, prioritizing V12 losses!)
            losers: List[Tuple[int, float, str, Dict[str, Any], str]] = []
            for lak, lam in ren["arms"].items():
                if lak == chosen_arm or not lam.get("ok_lv2") or not lam.get("dsl") or not lam.get("think"):
                    continue
                lsc = float((t2["scores"].get(lak) or {}).get("s", 10.0))
                margin = round(chosen_score - lsc, 2)
                if margin < args.dpo_min_margin:
                    continue
                lb, _ = sp_dsl.extract_board_from_text("```dsl\n" + lam["dsl"] + "\n```", allow_json_fallback=False)
                if not lb or not lb.get("blocks"):
                    continue
                prio = 0 if lak == "v12_full121" else 1
                losers.append((prio, -margin, lak, lb, str(lam["think"]).strip()))

            losers.sort(key=lambda x: (x[0], x[1]))
            for lp_i, (_prio, neg_m, lak, lb, lcot) in enumerate(losers[:2]):
                # 75% canonical, 25% shuf/hdev for robustness
                cid, reg, hmap = _pick_catalog("train", allow_anon=allow_anon, force_canonical=(lp_i == 0 and rng.random() < 0.80))
                l_plgs = _board_plugins(lb)
                c_cot_o = hmap.alias_cot_text(chosen_cot, involved_devs=gt_plgs) if hmap.mode != "real" else chosen_cot
                c_dsl_o = _dsl_fenced(chosen_board, hmap)
                r_cot_o = hmap.alias_cot_text(lcot, involved_devs=l_plgs) if hmap.mode != "real" else lcot
                r_dsl_o = _dsl_fenced(lb, hmap)
                dpo_pairs.append({
                    "id": f"dpo_{pid}_{chosen_arm}_vs_{lak}",
                    "pid": pid,
                    "catalog_id": cid,
                    "regime": reg,
                    "winner_arm": chosen_arm,
                    "loser_arm": lak,
                    "win_score": chosen_score,
                    "lose_score": round(chosen_score + neg_m, 2),
                    "margin": round(-neg_m, 2),
                    "messages": [{"role": "user", "content": u_text}],
                    "chosen": f"<think>\n{c_cot_o}\n</think>\n{c_dsl_o}",
                    "rejected": f"<think>\n{r_cot_o}\n</think>\n{r_dsl_o}",
                })

    print(
        f"  Pure Acoustic ST: train_rows={stats['train_acoustic_st_rows']} val_rows={stats['val_acoustic_st_rows']} "
        f"| DPO pairs={len(dpo_pairs)} (vs_v12={sum(1 for x in dpo_pairs if x['loser_arm']=='v12_full121')})",
        flush=True,
    )
    print(f"  Emergent Train Cab Dist: {cab_train_dist.most_common(10)}", flush=True)
    print(f"  Winning Arm Kept Dist: {dict(arm_win_kept)}", flush=True)

    # 4. Pack Clean V8 Multi-Turn 1-Step + K-Turn + BugFix (ZERO community single-turn!)
    def _pack_mt_1step(src_path: Path, split: str, dest: List[Dict[str, Any]]) -> None:
        for line in src_path.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if split == "train" and str(r.get("board_id") or "") in test_forbidden_bids:
                stats[f"{split}_mt_leak_drop"] += 1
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
            cid, reg, hmap = _pick_catalog(split, allow_anon=(not prompt_mentions_real_brand(fu)))
            prev_dsl = _board_to_dsl(prev_b)
            if hmap.mode != "real":
                prev_dsl = hmap.alias_dsl_text(prev_dsl)
            user_msg = f"当前 LV2 音色链：\n```dsl\n{prev_dsl}\n```\n\n修改需求：{fu}"
            cot_out = hmap.alias_cot_text(cot, involved_devs=list(set(prev_plgs + tgt_plgs))) if hmap.mode != "real" else cot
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
            cid, reg, hmap = _pick_catalog(split, allow_anon=(not any_brand))
            hist_raw: List[Tuple[str, Dict[str, Any]]] = []
            for ti, (tr, b, cot) in enumerate(zip(turns, ep_boards, ep_cots)):
                if ti >= 1:
                    hist_msgs: List[Dict[str, str]] = []
                    for hu, hb in hist_raw:
                        hist_msgs.append({"role": "user", "content": hu})
                        hist_msgs.append({"role": "assistant", "content": _dsl_fenced(hb, hmap)})
                    cot_out = hmap.alias_cot_text(cot, involved_devs=list(all_ep_plgs)) if hmap.mode != "real" else cot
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
        prev_plgs = _board_plugins(r["prev_pedalboard_json"])
        tgt_plgs = _board_plugins(r["updated_pedalboard_json"])
        cid, reg, hmap = _pick_catalog(split, allow_anon=(not prompt_mentions_real_brand(r["user_followup"])))
        non_sys = list(r["prompt"][1:])
        comp_raw = r["completion"][0]["content"]
        msgs_out, comp_out = _alias_messages_and_completion(non_sys, comp_raw, hmap, list(set(prev_plgs + tgt_plgs)))
        return {
            "id": r["id"], "task_type": r["task_type"], "split": split,
            "catalog_id": cid, "regime": reg, "messages": msgs_out, "completion": comp_out,
        }

    print("[2/4] Packing Clean MT + K-Turn + BugFix (NO polluted V8 single-turn!) ...", flush=True)
    _pack_mt_1step(v8 / "train_multi_turn.jsonl", "train", train_rows)
    _pack_kturn(v8 / "train_kturn_dialogues.jsonl", "train", train_rows)
    _pack_mt_1step(v8 / "val_multi_turn.jsonl", "val", val_rows)

    # Seed BugFix generator with our rich diverse acoustic_board_pool (and a small slice of clean val boards for val)
    bf_tr_raw, bf_tr_cnt = _generate_bugfix_samples(acoustic_board_pool, host, rag, rng, scale=1.0, split_tag="train")
    bf_tr = [_convert_bugfix_row(r, "train") for r in bf_tr_raw]

    ex_raw, ex_cnt = _generate_extra_v11_bugfix(acoustic_board_pool, host, rag, rng, n_chat_2way=240, n_sat_dir=140)
    ex_packed: List[Dict[str, Any]] = []
    for er in ex_raw:
        prev_plgs, tgt_plgs = _board_plugins(er["prev_board"]), _board_plugins(er["tgt_board"])
        cid, reg, hmap = _pick_catalog("train", allow_anon=True)
        keep_m = er["keep_syms"]
        if er["task_type"] == "multi_turn_chat_bugfix":
            msgs = [
                {"role": "user", "content": er["u0"]},
                {"role": "assistant", "content": _dsl_fenced(er["prev_board"], hmap, keep_symbols=keep_m)},
                {"role": "user", "content": er["u1"]},
            ]
        else:
            prev_dsl = _board_to_dsl(er["prev_board"], keep_symbols=keep_m)
            if hmap.mode != "real":
                prev_dsl = hmap.alias_dsl_text(prev_dsl)
            msgs = [{"role": "user", "content": f"当前 LV2 音色链：\n```dsl\n{prev_dsl}\n```\n\n修改需求：{er['u1']}"}]
        cot_out = hmap.alias_cot_text(er["cot"], involved_devs=list(set(prev_plgs + tgt_plgs))) if hmap.mode != "real" else er["cot"]
        dsl_out = _dsl_fenced(er["tgt_board"], hmap, keep_symbols=keep_m)
        ex_packed.append({
            "id": er["id"], "task_type": er["task_type"], "split": "train",
            "catalog_id": cid, "regime": reg, "messages": msgs,
            "completion": f"<think>\n{cot_out}\n</think>\n{dsl_out}",
        })

    all_train = train_rows + bf_tr + ex_packed
    all_val = val_rows
    rng.shuffle(all_train)
    rng.shuffle(dpo_pairs)

    print(f"[3/4] Writing catalogs.json + train.jsonl ({len(all_train)}) + val.jsonl ({len(all_val)}) + dpo_pairs.jsonl ({len(dpo_pairs)}) ...", flush=True)
    cat_payload = {cid: {**catalog_meta[cid], "system_prompt": catalog_prompts[cid]} for cid in catalog_prompts}
    (out / "catalogs.json").write_text(json.dumps(cat_payload, ensure_ascii=False), encoding="utf-8")
    (out / "v13_canonical_system_prompt.txt").write_text(catalog_prompts["cat_canonical"], encoding="utf-8")
    for fn, rows in [("train.jsonl", all_train), ("val.jsonl", all_val), ("dpo_pairs.jsonl", dpo_pairs)]:
        with (out / fn).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("[4/4] Auditing exact V13 prefix tokens & manifest ...", flush=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / "checkpoints/qwen3_0.6b_grpo_v12_full121_auraloss"))
    pref_lens = {
        cid: len(tok(render_qwen3_system_prefix(tok, sp), add_special_tokens=False)["input_ids"])
        for cid, sp in catalog_prompts.items()
    }
    manifest = {
        "version": "v13_pure_acoustic_natural_selection",
        "elapsed_s": round(time.time() - t0, 1),
        "canonical_prefix_tokens": pref_lens["cat_canonical"],
        "prefix_tokens_min_max": [min(pref_lens.values()), max(pref_lens.values())],
        "counts": {
            "train_total": len(all_train),
            "val_total": len(all_val),
            "dpo_pairs_total": len(dpo_pairs),
            "dpo_pairs_vs_v12": sum(1 for x in dpo_pairs if x["loser_arm"] == "v12_full121"),
            "train_task_dist": dict(Counter(r["task_type"] for r in all_train)),
            "train_regime_dist": dict(Counter(r["regime"] for r in all_train)),
            "winning_arm_kept": dict(arm_win_kept),
            "emergent_cab_train_dist": dict(cab_train_dist.most_common(12)),
        },
        "stats": dict(stats),
        "zero_leakage_forbidden_bids": len(test_forbidden_bids),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
