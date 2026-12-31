#!/usr/bin/env python3
"""Explicit-Instruction Compliance Benchmark (v3.2): Single-Block Psychoacoustic + Explicit Brand/HW Recall.

Evaluates any checkpoint (0.6B or frontier API) on 32 clean held-out explicit instructions:
  - 16 Single-Block / Psychoacoustic Slot Requests (e.g. "给我放一个比较清亮的过载块", "来一个长尾立体声混响"):
      * Checks `exact_1_block` (did NOT hallucinate unwanted amp+cab!)
      * Checks `slot_match` (exact target slot)
      * Checks `psycho_match` (selected plugin's AudioCommons v3.2 feature genuinely satisfies the requested adjective!)
      * Checks `active_ok` (not a dead bypassed `SchrammelOJD lv2_enabled=0` or zero-depth `CsChorus1/CsPhaser1`!)
  - 16 Explicit Brand / Hardware Prototype Full-Chain Requests (e.g. "给我做一个带 Marshall 的音色",
      "用 Tube Screamer 推 JCM800", "来一个 Fender Twin 清音加板式混响"):
      * Checks `hw_hit` (chain actually contains a matching L0 hardware prototype!)
      * Checks `rig_complete` (guitar has amp+cab; bass has amp/preamp)
      * Checks `neg_ok` (zero negative-constraint violations)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import sp_dsl  # type: ignore
from dense_catalog_v12 import SLOT_ORDER  # type: ignore
from dense_catalog_v13 import DenseCatalogV13  # type: ignore
from shared_prefix_qwen3 import StaticPrefixGenerator  # type: ignore

SINGLE_BLOCK_TESTS: List[Dict[str, Any]] = [
    {"id": "sb01", "prompt": "给我放一个比较清亮的过载块", "slot": "drive", "pred": "bright_drive"},
    {"id": "sb02", "prompt": "帮我选一个温暖轻破的过载单块，只要这一个块", "slot": "drive", "pred": "warm_drive"},
    {"id": "sb03", "prompt": "只要一个极重毛绒的法兹（Fuzz）单块，不要配箱头箱体", "slot": "drive", "pred": "fuzz"},
    {"id": "sb04", "prompt": "单来一个高频收暗、偏厚实不刺耳的失真块", "slot": "drive", "pred": "dark_drive"},
    {"id": "sb05", "prompt": "给我放一个纯净透明的清音吉他箱头，只要箱头单块", "slot": "amp", "pred": "clean_amp"},
    {"id": "sb06", "prompt": "帮我挑一个高增益重饱和现代金属吉他箱头，只要这一个块", "slot": "amp", "pred": "hg_amp"},
    {"id": "sb07", "prompt": "单来一个电贝斯专用前级箱头块", "slot": "amp", "pred": "bass_amp"},
    {"id": "sb08", "prompt": "给我放一个独立吉他箱体模拟块，不用加箱头", "slot": "cab", "pred": "any"},
    {"id": "sb09", "prompt": "给我放一个长尾宽广的立体声混响块", "slot": "reverb", "pred": "long_stereo_rev"},
    {"id": "sb10", "prompt": "只要一个短促清晰的房间或板式混响单块", "slot": "reverb", "pred": "short_rev"},
    {"id": "sb11", "prompt": "给我放一个立体声回声延迟块，不用搭整条链", "slot": "delay", "pred": "stereo_dly"},
    {"id": "sb12", "prompt": "只要一个清澈流动的合唱（Chorus）单块", "slot": "mod_pitch", "pred": "chorus"},
    {"id": "sb13", "prompt": "帮我选一个复古流动的移相器（Phaser）单块", "slot": "mod_pitch", "pred": "phaser"},
    {"id": "sb14", "prompt": "单挂一个压实拨弦动态的压缩块", "slot": "comp", "pred": "any"},
    {"id": "sb15", "prompt": "给我放一个能狠截底噪的噪声门块", "slot": "gate", "pred": "any"},
    {"id": "sb16", "prompt": "只要一个放克包络自动哇音单块", "slot": "eq_filter", "pred": "wah"},
]

BRAND_HW_TESTS: List[Dict[str, Any]] = [
    {"id": "hw01", "prompt": "给我做一个带 Marshall 的经典英伦硬摇滚音色", "hw_re": r"marshall|plexi|jcm800", "no_rev": False},
    {"id": "hw02", "prompt": "用 Tube Screamer 推 Marshall JCM800 做 80 年代金属主音，加一点延迟", "hw_re": r"jcm800|tube\s*screamer|ts9", "no_rev": False},
    {"id": "hw03", "prompt": "给我做一个带 Fender 风格清音箱头的温暖流行清音，配板式混响", "hw_re": r"fender|twin|supersonic|bassman", "no_rev": False},
    {"id": "hw04", "prompt": "用 Klon 金人马透明过载推美式复古清音箱头，做微破布鲁斯", "hw_re": r"klon|centaur|金人马", "no_rev": False},
    {"id": "hw05", "prompt": "给我做一个带 Mesa 现代金属音箱的紧致闷音，干爽贴脸不要混响", "hw_re": r"mesa|金属|metal", "no_rev": True},
    {"id": "hw06", "prompt": "来一个带 Vox 英伦钟鸣清音的独立摇滚音色", "hw_re": r"vox|ac30", "no_rev": False},
    {"id": "hw07", "prompt": "用 Fulltone OCD 过载做日系摇滚节奏音色", "hw_re": r"ocd|fulltone", "no_rev": False},
    {"id": "hw08", "prompt": "用 Boss DS-1 失真单块做 90 年代垃圾摇滚失真节奏，不要混响", "hw_re": r"ds-?1|boss", "no_rev": True},
    {"id": "hw09", "prompt": "用 Fuzz Face 法兹做 60 年代迷幻摇滚主音", "hw_re": r"fuzz\s*face|sun\s*face|axis", "no_rev": False},
    {"id": "hw10", "prompt": "用 Tone Bender 法兹做复古英伦硬摇滚主音", "hw_re": r"tone\s*bender", "no_rev": False},
    {"id": "hw11", "prompt": "给我做一个带 Ampeg SVT 的摇滚电贝斯音色，不要混响", "hw_re": r"ampeg|svt", "no_rev": True, "bass": True},
    {"id": "hw12", "prompt": "用 Alembic 贝斯前级做一个干爽通透的现代放克贝斯，不要混响", "hw_re": r"alembic", "no_rev": True, "bass": True},
    {"id": "hw13", "prompt": "用 ProCo RAT 失真做车库另类摇滚节奏音色", "hw_re": r"rat|proco", "no_rev": False},
    {"id": "hw14", "prompt": "用三声部复古合唱（Tri-Chorus）配清音箱头和板式混响做 80s 豪华棚录清音", "hw_re": r"tri-?chorus|三声部", "no_rev": False},
    {"id": "hw15", "prompt": "用 Marshall Plexi 做复古布鲁斯摇滚微破音色，不要延迟和混响", "hw_re": r"plexi|marshall", "no_rev": True},
    {"id": "hw16", "prompt": "用 Boss MT-2 金属失真单块配合箱体和噪声门做极重金属闷音，干爽不要混响", "hw_re": r"mt-?2|metal\s*zone|金属", "no_rev": True},
]


def _check_sb_psycho(p: Dict[str, Any], pred: str) -> bool:
    v = (p.get("psycho_v3") or {}).get("vec") or {}
    nm = p["name"].lower()
    if pred == "bright_drive": return float(v.get("bright", 0)) >= 1.0 or "明亮" in str(p["psycho_v3"]) or "穿透" in str(p["psycho_v3"])
    if pred == "warm_drive": return float(v.get("sat", 0)) <= 5.5 and (float(v.get("warm", 0)) >= 0.5 or "微破" in str(p["psycho_v3"]) or "温暖" in str(p["psycho_v3"]))
    if pred == "fuzz": return float(v.get("sat", 0)) >= 6.5 or any(k in nm for k in ("fuzz", "muff", "fz1", "sunface", "axisface", "tonebender", "tonemachine"))
    if pred == "dark_drive": return float(v.get("bright", 0)) <= 0.0 or "暗" in str(p["psycho_v3"]) or "暖" in str(p["psycho_v3"])
    if pred == "clean_amp": return float(v.get("sat", 0)) < 2.0
    if pred == "hg_amp": return float(v.get("sat", 0)) >= 4.0
    if pred == "bass_amp": return p["name"] in {"GxSVT", "GxVBassPreAmp", "GxAlembic"} or "bass" in nm
    if pred == "long_stereo_rev": return float(v.get("space", 0)) >= 1.2 and int(p["io"]["out"]) == 2
    if pred == "short_rev": return 0.1 <= float(v.get("space", 0)) <= 1.5
    if pred == "stereo_dly": return int(p["io"]["out"]) == 2
    if pred == "chorus": return "chorus" in nm
    if pred == "phaser": return "phaser" in nm
    if pred == "wah": return any(k in nm for k in ("wah", "quack", "autofilter"))
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--card-dir", type=Path, default=ROOT / "card_pipeline/out/cards_v3_2")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no-holdout", action="store_true", help="Full-140 v3.3: include ALL cards in --card-dir (0 LV2 holdout)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    unseen = set() if args.no_holdout else set(json.loads((ROOT / "dataset/unseen_benchmarks/unseen_lv2_holdout_meta.json").read_text())["unseen_lv2_plugins"])
    cat = DenseCatalogV13(args.card_dir)
    c109 = {nm: p for nm, p in cat.by_name.items() if nm not in unseen}
    ord_109 = {sl: [nm for nm in cat.by_slot.get(sl, []) if nm in c109] for sl in SLOT_ORDER}
    sys_prompt = cat.build_system_prompt(slot_order=SLOT_ORDER, card_orders_by_slot=ord_109, include_l0=True, max_k=8)

    tok = AutoTokenizer.from_pretrained(args.model)
    mdl = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(args.device).eval()
    runner = StaticPrefixGenerator(mdl, tok, sys_prompt, offload_base_cache=False)

    sb_res, hw_res = [], []
    for it in SINGLE_BLOCK_TESTS:
        txt = runner.generate_greedy([{"role": "user", "content": it["prompt"]}], max_new_tokens=640)
        if isinstance(txt, tuple):
            txt = txt[0]
        b, _ = sp_dsl.extract_board_from_text(txt, allow_json_fallback=False)
        blks = (b or {}).get("blocks") or []
        exact1 = len(blks) == 1
        nm = blks[0]["plugin"] if blks else ""
        prof = c109.get(nm)
        slot_ok = bool(prof and prof["slot"] == it["slot"])
        psy_ok = bool(prof and slot_ok and _check_sb_psycho(prof, it["pred"]))
        ps = blks[0].get("params") or {} if blks else {}
        dead = (nm == "SchrammelOJD" and float(ps.get("lv2_enabled", 0)) < 0.5) or (nm in ("CsChorus1", "TripleChorus") and not any(abs(float(ps.get(k, 0))) > 1e-4 for k in ("mod_amp_1", "mod_amp_2", "delay"))) or (nm == "CsPhaser1" and abs(float(ps.get("out_mix", 0))) < 1e-4)
        passed = exact1 and slot_ok and psy_ok and (not dead)
        sb_res.append({"id": it["id"], "prompt": it["prompt"], "blocks": [x["plugin"] for x in blks], "exact1": exact1, "slot_ok": slot_ok, "psy_ok": psy_ok, "active_ok": not dead, "pass": passed, "raw_len": len(txt)})

    for it in BRAND_HW_TESTS:
        txt = runner.generate_greedy([{"role": "user", "content": it["prompt"]}], max_new_tokens=1280)
        if isinstance(txt, tuple):
            txt = txt[0]
        b, _ = sp_dsl.extract_board_from_text(txt, allow_json_fallback=False)
        blks = (b or {}).get("blocks") or []
        nms = [x["plugin"] for x in blks if x["plugin"] in c109]
        l0_joined = " ".join(
            (c109[n].get("l0_desc") or "") + " " + ((c109[n].get("l0_meta") or {}).get("archetype") or "") + " " + n
            for n in nms
        )
        hw_hit = bool(re.search(it["hw_re"], l0_joined, re.I))
        slots = {c109[n]["slot"] for n in nms}
        has_amp = "amp" in slots
        has_cab = "cab" in slots or any("自带箱体" in str(t) for n in nms for t in (c109[n].get("topology_hints") or []))
        rig_ok = (has_amp if it.get("bass") else (has_amp and has_cab)) and len(nms) == len(blks) and len(nms) >= 1
        neg_ok = (not it["no_rev"]) or ("reverb" not in slots)
        passed = hw_hit and rig_ok and neg_ok
        hw_res.append({"id": it["id"], "prompt": it["prompt"], "blocks": nms, "hw_hit": hw_hit, "rig_ok": rig_ok, "neg_ok": neg_ok, "pass": passed, "raw_len": len(txt), "raw_tail": txt[-160:]})

    summary = {
        "model": args.model,
        "single_block_pass": f"{sum(x['pass'] for x in sb_res)}/{len(sb_res)} ({100*sum(x['pass'] for x in sb_res)/len(sb_res):.1f}%)",
        "single_block_exact1": f"{sum(x['exact1'] for x in sb_res)}/{len(sb_res)}",
        "single_block_slot_ok": f"{sum(x['slot_ok'] for x in sb_res)}/{len(sb_res)}",
        "brand_hw_pass": f"{sum(x['pass'] for x in hw_res)}/{len(hw_res)} ({100*sum(x['pass'] for x in hw_res)/len(hw_res):.1f}%)",
        "brand_hw_hit": f"{sum(x['hw_hit'] for x in hw_res)}/{len(hw_res)}",
        "brand_hw_rig_ok": f"{sum(x['rig_ok'] for x in hw_res)}/{len(hw_res)}",
        "single_block_details": sb_res,
        "brand_hw_details": hw_res,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if not k.endswith("_details")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
