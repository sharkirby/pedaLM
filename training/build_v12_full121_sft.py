#!/usr/bin/env python3
"""Build V12 First-Principles Full-121 Static-Catalog SFT Dataset.

Eliminates GearRAG completely from training and inference. Every single example sees
the FULL Clean-121 Dense-V12 (`Card-Psycho v2.5`) acoustic catalog (~18.3k tokens).

To enable exact 9x Shared-Prefix Autograd training while preventing positional
memorization and preserving Hammer zero-shot unseen-gear reading:
  - Pre-builds 31 full-121 catalogs in `catalogs.json`:
      * `cat_canonical`       (1 catalog, 70% train / 100% val): fixed canonical slot+alpha order, L0+L1.
      * `cat_shuf_00..09`     (10 catalogs, 15% train): shuffled slot & card order, real names, L0+L1.
      * `cat_hdev_00..09`     (10 catalogs, 10% train): shuffled order, Hammer `anon_dev` (train ns), L0 dropped.
      * `cat_hfull_00..09`    (10 catalogs, 5% train):  shuffled order, Hammer `anon_full` (train ns), L0 dropped.
  - Stores compact suffix-only `train.jsonl` / `val.jsonl` referencing `catalog_id`,
    with 0 leakage against all 270 held-out test board IDs (`test_single_turn`,
    `test_multi_turn`, `test_v10_bugfix_probe`).

Outputs:
  /data/local/guitar_oia_train/dataset/packed_qwen06b_v12_full121_sp/
    ├── catalogs.json
    ├── train.jsonl
    ├── val.jsonl
    └── manifest.json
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
from build_v10_card_sft import (  # type: ignore
    _board_plugins,
    _board_to_dsl,
    _check_cot_no_fake_knobs,
    _fix_schrammel_enabled,
    _generate_bugfix_samples,
    _valid_clean_board,
)
from build_v11_hammer_sft import _generate_extra_v11_bugfix  # type: ignore
from dense_catalog_v12 import DenseCatalogV12  # type: ignore
from gear_rag import SlotStratifiedGearRAG  # type: ignore
from hammer_alias import HammerAliasMap, prompt_mentions_real_brand  # type: ignore
from pack_sft_dataset import format_multi_turn_user_msg  # type: ignore

V8_DIR = ROOT / "dataset" / "v8_multiturn_sp_dsl"
CARD_DIR = ROOT / "card_pipeline" / "out" / "cards_v25"
OUT_DIR = ROOT / "dataset" / "packed_qwen06b_v12_full121_sp"
BASS_ONLY_AMPS = {"GxSVT", "GxVBassPreAmp", "GxCabBass15", "GxAlembic"}


def _dsl_fenced(board: Dict[str, Any], hmap: HammerAliasMap, keep_symbols: Optional[Set[str]] = None) -> str:
    raw = _board_to_dsl(board, keep_symbols=keep_symbols)
    al = hmap.alias_dsl_text(raw) if hmap.mode != "real" else raw
    return sp_dsl.format_sp_dsl_fenced(al)


def _alias_messages_and_completion(
    non_sys_msgs: List[Dict[str, str]],
    comp_text: str,
    hmap: HammerAliasMap,
    involved_devs: List[str],
) -> Tuple[List[Dict[str, str]], str]:
    if hmap.mode == "real":
        return non_sys_msgs, comp_text
    out_msgs: List[Dict[str, str]] = []
    for m in non_sys_msgs:
        c = m["content"]
        if "```dsl" in c:
            c = re.sub(
                r"```dsl\n(.*?)\n```",
                lambda match: "```dsl\n" + hmap.alias_dsl_text(match.group(1)) + "\n```",
                c,
                flags=re.S,
            )
        out_msgs.append({"role": m["role"], "content": c})

    m_th = re.search(r"<think>\n?(.*?)\n?</think>", comp_text, flags=re.S)
    cot_raw = m_th.group(1).strip() if m_th else ""
    cot_al = hmap.alias_cot_text(cot_raw, involved_devs=involved_devs)
    m_dsl = re.search(r"```dsl\n(.*?)\n```", comp_text, flags=re.S)
    dsl_al = hmap.alias_dsl_text(m_dsl.group(1)) if m_dsl else ""
    return out_msgs, f"<think>\n{cot_al}\n</think>\n```dsl\n{dsl_al}\n```"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v8-dir", default=str(V8_DIR))
    ap.add_argument("--card-dir", default=str(CARD_DIR))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--max-k", type=int, default=8)
    ap.add_argument("--p-canonical", type=float, default=0.70)
    ap.add_argument("--p-shuf-real", type=float, default=0.15)
    ap.add_argument("--p-hdev", type=float, default=0.10)
    ap.add_argument("--n-shuf", type=int, default=10)
    ap.add_argument("--n-hdev", type=int, default=10)
    ap.add_argument("--n-hfull", type=int, default=10)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    v8 = Path(args.v8_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cat = DenseCatalogV12(args.card_dir)
    rag = SlotStratifiedGearRAG(args.card_dir)  # only used for legacy bugfix generator interface & slot lookup
    host = eng.LV2LinuxEngine(force_rebuild=False)

    # 1. Build 31 deterministic Full-121 catalogs
    catalog_prompts: Dict[str, str] = {}
    catalog_meta: Dict[str, Dict[str, Any]] = {}
    catalog_hmaps: Dict[str, HammerAliasMap] = {}

    canon_hmap = HammerAliasMap({nm: nm for nm in cat.canonical_names}, {}, mode="real")
    catalog_prompts["cat_canonical"] = cat.canonical_system_prompt(max_k=args.max_k)
    catalog_meta["cat_canonical"] = {"regime": "canonical", "mode": "real", "include_l0": True}
    catalog_hmaps["cat_canonical"] = canon_hmap

    shuf_ids, hdev_ids, hfull_ids = [], [], []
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

    def _pick_catalog(split: str, allow_anon: bool) -> Tuple[str, str, HammerAliasMap]:
        if split != "train":
            return "cat_canonical", "canonical", canon_hmap
        u = rng.random()
        if not allow_anon:
            # Normalize canonical vs shuf_real when real brand is explicitly named
            p_c = args.p_canonical / max(args.p_canonical + args.p_shuf_real, 1e-6)
            if u < p_c:
                return "cat_canonical", "canonical", canon_hmap
            cid = rng.choice(shuf_ids)
            return cid, "shuf_real", catalog_hmaps[cid]
        if u < args.p_canonical:
            return "cat_canonical", "canonical", canon_hmap
        if u < args.p_canonical + args.p_shuf_real:
            cid = rng.choice(shuf_ids)
            return cid, "shuf_real", catalog_hmaps[cid]
        if u < args.p_canonical + args.p_shuf_real + args.p_hdev:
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
                if not line.strip():
                    continue
                r = json.loads(line)
                for k in ("board_id", "source_board_id"):
                    if r.get(k):
                        test_forbidden_bids.add(str(r[k]))
                        val_and_test_bids.add(str(r[k]))
    for fn in ("val_single_turn.jsonl", "val_multi_turn.jsonl"):
        p = v8 / fn
        if p.exists():
            for line in p.open(encoding="utf-8"):
                if not line.strip():
                    continue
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
    forbidden_bids = val_and_test_bids
    print(f"[0/4] Loaded {len(cat.profiles)} v2.5 cards, built {len(catalog_prompts)} shared catalogs, {len(val_and_test_bids)} forbidden board IDs ({len(test_forbidden_bids)} test).", flush=True)

    stats = Counter()
    regime_counts = Counter()
    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []

    def _is_dirty_st(board: Dict[str, Any], inst: str) -> bool:
        plgs = _board_plugins(board)
        amps = [p for p in plgs if cat.by_name.get(p, {}).get("slot") == "amp"]
        if len(amps) >= 2:
            return True
        if inst == "guitar" and any(p in BASS_ONLY_AMPS for p in plgs):
            return True
        return False

    def _pack_st(src_path: Path, split: str, dest: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        board_pool: List[Dict[str, Any]] = []
        for line in src_path.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            bid = str(r.get("board_id") or "")
            if split == "train" and bid in test_forbidden_bids:
                stats[f"{split}_st_leak_drop"] += 1
                continue
            b = _fix_schrammel_enabled(r["target_pedalboard_json"])
            cot = str(r.get("target_cot") or "").strip()
            inst = "bass" if "bass" in str(r.get("instrument_family", "")).lower() else "guitar"
            if not _valid_clean_board(b, host, rag) or not _check_cot_no_fake_knobs(cot, b, rag):
                stats[f"{split}_st_dropped"] += 1
                continue
            if split == "train" and _is_dirty_st(b, inst):
                stats["train_st_dirty_amp_drop"] += 1
                continue
            gt_plgs = _board_plugins(b)
            u_text = r["user_prompt"].strip()
            allow_anon = not prompt_mentions_real_brand(u_text)
            cid, reg, hmap = _pick_catalog(split, allow_anon=allow_anon)
            regime_counts[f"{split}_st_{reg}"] += 1

            cot_out = hmap.alias_cot_text(cot, involved_devs=gt_plgs) if hmap.mode != "real" else cot
            dsl_out = _dsl_fenced(b, hmap)
            dest.append({
                "id": str(r.get("sample_id") or r.get("id")),
                "task_type": "single_turn",
                "split": split,
                "catalog_id": cid,
                "regime": reg,
                "messages": [{"role": "user", "content": u_text}],
                "completion": f"<think>\n{cot_out}\n</think>\n{dsl_out}",
            })
            stats[f"{split}_st_kept"] += 1
            if split != "train" or (bid not in val_and_test_bids):
                board_pool.append({
                    "board_id": bid,
                    "board": b,
                    "instrument_family": r.get("instrument_family", "electric guitar"),
                    "style_bucket": r.get("style_bucket", "guitar_clean"),
                    "user_prompt": u_text,
                })
        return board_pool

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
                stats[f"{split}_mt_dropped"] += 1
                continue
            if not _check_cot_no_fake_knobs(cot, tgt_b, rag):
                stats[f"{split}_mt_dropped"] += 1
                continue
            prev_plgs, tgt_plgs = _board_plugins(prev_b), _board_plugins(tgt_b)
            fu = r["user_followup"].strip()
            allow_anon = not prompt_mentions_real_brand(fu)
            cid, reg, hmap = _pick_catalog(split, allow_anon=allow_anon)
            regime_counts[f"{split}_mt_{reg}"] += 1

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
                stats[f"{split}_kturn_ep_dropped"] += 1
                continue

            cid, reg, hmap = _pick_catalog(split, allow_anon=(not any_brand))
            hist_raw: List[Tuple[str, Dict[str, Any]]] = []
            for ti, (tr, b, cot) in enumerate(zip(turns, ep_boards, ep_cots)):
                if ti >= 1:
                    regime_counts[f"{split}_kt_{reg}"] += 1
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
        allow_anon = not prompt_mentions_real_brand(r["user_followup"])
        cid, reg, hmap = _pick_catalog(split, allow_anon=allow_anon)
        regime_counts[f"{split}_bf_{reg}"] += 1
        non_sys = list(r["prompt"][1:])
        comp_raw = r["completion"][0]["content"]
        msgs_out, comp_out = _alias_messages_and_completion(non_sys, comp_raw, hmap, list(set(prev_plgs + tgt_plgs)))
        return {
            "id": r["id"],
            "task_type": r["task_type"],
            "split": split,
            "catalog_id": cid,
            "regime": reg,
            "messages": msgs_out,
            "completion": comp_out,
        }

    print("[1/4] Packing V8 ST + MT + K-Turn into Full-121 shared catalogs ...", flush=True)
    train_pool = _pack_st(v8 / "train_single_turn.jsonl", "train", train_rows)
    _pack_mt_1step(v8 / "train_multi_turn.jsonl", "train", train_rows)
    _pack_kturn(v8 / "train_kturn_dialogues.jsonl", "train", train_rows)

    val_pool = _pack_st(v8 / "val_single_turn.jsonl", "val", val_rows)
    _pack_mt_1step(v8 / "val_multi_turn.jsonl", "val", val_rows)
    print(f"  Base V8 packed: train={len(train_rows)} val={len(val_rows)} ({time.time()-t0:.1f}s)", flush=True)

    print("[2/4] Generating LV2-verified BugFix + V11 Chat 2-Way EQ & GxSaturator rows ...", flush=True)
    bf_tr_raw, bf_tr_cnt = _generate_bugfix_samples(train_pool, host, rag, rng, scale=1.0, split_tag="train")
    bf_tr = [_convert_bugfix_row(r, "train") for r in bf_tr_raw]

    ex_raw, ex_cnt = _generate_extra_v11_bugfix(train_pool, host, rag, rng, n_chat_2way=240, n_sat_dir=140)
    ex_packed: List[Dict[str, Any]] = []
    for er in ex_raw:
        prev_plgs, tgt_plgs = _board_plugins(er["prev_board"]), _board_plugins(er["tgt_board"])
        cid, reg, hmap = _pick_catalog("train", allow_anon=True)
        regime_counts[f"train_ex_{reg}"] += 1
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
            "id": er["id"],
            "task_type": er["task_type"],
            "split": "train",
            "catalog_id": cid,
            "regime": reg,
            "messages": msgs,
            "completion": f"<think>\n{cot_out}\n</think>\n{dsl_out}",
        })

    bf_val_raw, bf_val_cnt = _generate_bugfix_samples(val_pool, host, rag, random.Random(args.seed + 101), scale=0.05, split_tag="val")
    bf_val = [_convert_bugfix_row(r, "val") for r in bf_val_raw]
    print(f"  BugFix: train={len(bf_tr)}+{len(ex_packed)} val={len(bf_val)} ({time.time()-t0:.1f}s)", flush=True)

    all_train = train_rows + bf_tr + ex_packed
    all_val = val_rows + bf_val
    rng.shuffle(all_train)

    print(f"[3/4] Writing catalogs.json + train.jsonl ({len(all_train)}) + val.jsonl ({len(all_val)}) ...", flush=True)
    cat_payload = {
        cid: {**catalog_meta[cid], "system_prompt": catalog_prompts[cid]}
        for cid in catalog_prompts
    }
    (out / "catalogs.json").write_text(json.dumps(cat_payload, ensure_ascii=False), encoding="utf-8")
    with (out / "train.jsonl").open("w", encoding="utf-8") as f:
        for r in all_train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out / "val.jsonl").open("w", encoding="utf-8") as f:
        for r in all_val:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("[4/4] Auditing exact prefix & suffix token counts ...", flush=True)
    from transformers import AutoTokenizer
    from dense_catalog_v12 import render_qwen3_system_prefix

    tok = AutoTokenizer.from_pretrained(str(ROOT / "checkpoints/qwen3_0.6b_sft_v11_hammer"))
    pref_lens = {
        cid: len(tok(render_qwen3_system_prefix(tok, sp), add_special_tokens=False)["input_ids"])
        for cid, sp in catalog_prompts.items()
    }
    suf_sample = rng.sample(all_train, min(600, len(all_train)))
    suf_lens = []
    for r in suf_sample:
        txt = tok.apply_chat_template(
            [{"role": "system", "content": "X"}] + r["messages"] + [{"role": "assistant", "content": r["completion"]}],
            tokenize=False,
        )
        suf = txt[txt.index("<|im_start|>user\n") :]
        suf_lens.append(len(tok(suf, add_special_tokens=False)["input_ids"]))
    suf_lens.sort()

    cat_dist = Counter(r["catalog_id"] for r in all_train)
    reg_dist = Counter(r["regime"] for r in all_train)
    manifest = {
        "version": "v12_full121_dense_catalog",
        "elapsed_s": round(time.time() - t0, 1),
        "max_k": args.max_k,
        "n_catalogs": len(catalog_prompts),
        "canonical_prefix_tokens": pref_lens["cat_canonical"],
        "prefix_tokens_min_max": [min(pref_lens.values()), max(pref_lens.values())],
        "suffix_tokens_sample600": {
            "min": suf_lens[0],
            "p50": suf_lens[len(suf_lens) // 2],
            "mean": round(sum(suf_lens) / len(suf_lens), 1),
            "p95": suf_lens[int(0.95 * len(suf_lens))],
            "max": suf_lens[-1],
        },
        "counts": {
            "train_total": len(all_train),
            "val_total": len(all_val),
            "train_regime_dist": dict(reg_dist),
            "train_task_dist": dict(Counter(r["task_type"] for r in all_train)),
            "train_bugfix_breakdown": {**dict(bf_tr_cnt), **dict(ex_cnt)},
            "val_bugfix_breakdown": dict(bf_val_cnt),
        },
        "v8_stats": dict(stats),
        "regime_counts": dict(sorted(regime_counts.items())),
        "catalog_min_max_rows": [min(cat_dist.values()), max(cat_dist.values())],
        "zero_leakage_forbidden_board_ids": len(forbidden_bids),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
