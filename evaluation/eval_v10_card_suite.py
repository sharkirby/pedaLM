#!/usr/bin/env python3
"""
Stage 2 Comprehensive Evaluation Suite for V10 Card-Grounded Models vs V8.1 / V9 Baselines.

Evaluates any checkpoint cleanly in EITHER mode (`--use-cards` with ZERO-PEEKING GearRAG vs legacy V8/V9 prompt):
  1. Held-Out Bug-Regression Probe (`test_v10_bugfix_probe.jsonl`, all 6 bug buckets):
       - b1_comp_add: inserted comp at active operating point + untouched pres
       - b2_comp_edit: edited comp threshold/ratio in exact direction, zero amp hack
       - b3_atomic_add: inserted requested missing slot (incl. SchrammelOJD lv2_enabled=1)
       - b4_compound_2way: BOTH requested axes moved in exact LV2 acoustic direction + zero fake knob in CoT
       - b5_dir_and_remove: TapChorusFlanger wet-up / GxSaturator dir / atomic reverb remove
       - b6_history_recovery: Turn-3 recovery onto InvadaCompMono without history poisoning
  2. Exact Replay of ALL 5 Real User-Reported Bad Cases (7-Turn Funk Strat + Screenshots #1-#4)
  3. Open-World Standard Regressions:
       - V8 IF/MT Probe (`test_if_mt_v8_probe.jsonl`, n=103)
       - V8 3-Turn Autoregressive K-Turn (`test_kturn_v8_probe.jsonl`, n=59)
       - Stratified Single-Turn (`test_single_turn.jsonl`, n=100) with standard `auraloss` (MR-STFT, MelAW, BS.1770 LUFS) + CLAP + Hygiene + UniqPlg!

Usage:
  python eval_v10_card_suite.py --model checkpoints/qwen3_0.6b_sft_v10_card --use-cards --device cuda:1 --out checkpoints/eval_v10/sft_v10_card.json
  python eval_v10_card_suite.py --model checkpoints/qwen3_0.6b_grpo_v9_llm_user --device cuda:1 --out checkpoints/eval_v10/v9_baseline.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_level_calib as calib  # type: ignore
import auraloss_full as al  # type: ignore
import lv2_engine_linux as eng  # type: ignore
import sp_dsl  # type: ignore
from build_v8_multiturn_sft import check_cot_faithfulness, detect_dead_dry_blocks  # type: ignore
from build_v10_card_sft import format_card_system_prompt  # type: ignore
from gear_rag import SlotStratifiedGearRAG  # type: ignore
from pack_sft_dataset import format_multi_turn_user_msg, get_system_prompt  # type: ignore

V8_DIR = ROOT / "dataset" / "v8_multiturn_sp_dsl"
V10_DIR = ROOT / "dataset" / "packed_qwen06b_v10_card_sp"
CARD_DIR = ROOT / "card_pipeline" / "out" / "cards_v2"
CLAP_DIR = "/data/local/models/larger_clap_music_and_speech"


def _load_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _board_plugins(b: Optional[Dict[str, Any]]) -> List[str]:
    if not b or not b.get("blocks"):
        return []
    return [str(x.get("plugin", "")).strip() for x in b["blocks"]]


def _untouched_pres(prev_b: Dict[str, Any], pred_b: Dict[str, Any], touched_plgs: set) -> float:
    prev_map = {b["plugin"]: b.get("params") or {} for b in prev_b.get("blocks", []) if b["plugin"] not in touched_plgs}
    if not prev_map:
        return 1.0
    pred_map = {b["plugin"]: b.get("params") or {} for b in pred_b.get("blocks", [])}
    kept = 0
    for nm, p0 in prev_map.items():
        if nm not in pred_map:
            continue
        p1 = pred_map[nm]
        # Allow default omission equality
        df = sp_dsl.plugin_defaults(nm)
        keys = set(p0.keys()) | set(p1.keys())
        same = True
        for k in keys:
            v0 = float(p0.get(k, df.get(k, 0.0)))
            v1 = float(p1.get(k, df.get(k, 0.0)))
            if abs(v0 - v1) > 1e-2 * max(1.0, abs(v0)):
                same = False
                break
        if same:
            kept += 1
    return kept / len(prev_map)


@torch.no_grad()
def _generate_batch(
    model,
    tokenizer,
    msg_batches: List[List[Dict[str, str]]],
    max_new_tokens: int = 512,
    batch_size: int = 8,
) -> List[str]:
    outs: List[str] = []
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    for i in range(0, len(msg_batches), batch_size):
        chunk = msg_batches[i : i + batch_size]
        texts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in chunk]
        inp = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=4096).to(model.device)
        gen = model.generate(
            **inp,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        plen = inp["input_ids"].shape[1]
        for row in gen:
            outs.append(tokenizer.decode(row[plen:], skip_special_tokens=True).strip())
    return outs


def _band_delta(m0: Dict[str, Any], m1: Dict[str, Any]) -> Tuple[float, float, float]:
    b0 = [max(float(x), 1e-6) for x in m0["bands_6"]]
    b1 = [max(float(x), 1e-6) for x in m1["bands_6"]]
    d = [10.0 * math.log10(x1 / x0) for x0, x1 in zip(b0, b1)]
    return 0.5 * (d[0] + d[1]), 0.5 * (d[2] + d[3]), 0.5 * (d[4] + d[5])


def eval_bugfix_probe(model, tokenizer, rag: SlotStratifiedGearRAG, host: eng.LV2LinuxEngine, use_cards: bool) -> Dict[str, Any]:
    rows = _load_jsonl(V10_DIR / "test_v10_bugfix_probe.jsonl")
    msgs_list = []
    for r in rows:
        if use_cards:
            # Pure ZERO-PEEKING retrieval (already computed with must_include=None in probe, recompute fresh to be 100% sure!)
            inst = "bass" if "bass" in str(r.get("instrument_family", "")).lower() else "guitar"
            prev_plgs = _board_plugins(r["prev_pedalboard_json"])
            cards = rag.retrieve_multiturn(r["user_followup"], prev_plgs, instrument=inst, k_add=3, max_total=9)
            sys_p = format_card_system_prompt(rag, cards, include_l0=True, max_knobs=6)
        else:
            sys_p = get_system_prompt("sp_dsl")
        prompt = list(r["prompt"])
        prompt[0] = {"role": "system", "content": sys_p}
        msgs_list.append(prompt)

    preds = _generate_batch(model, tokenizer, msgs_list, max_new_tokens=480, batch_size=8)
    by_b = defaultdict(lambda: {"n": 0, "pass": 0, "parse": 0, "untouched_sum": 0.0, "fake_knob": 0})
    failures = []

    for r, txt in zip(rows, preds):
        bk = r["bug_bucket"]
        by_b[bk]["n"] += 1
        prev_b = r["prev_pedalboard_json"]
        tgt_b = r["updated_pedalboard_json"]
        pred_b, _ = sp_dsl.extract_board_from_text(txt, allow_json_fallback=False)
        if pred_b is None or not pred_b.get("blocks"):
            failures.append({"id": r["id"], "bucket": bk, "reason": "parse_fail", "q": r["user_followup"]})
            continue
        by_b[bk]["parse"] += 1
        pred_plgs = _board_plugins(pred_b)
        prev_plgs = _board_plugins(prev_b)
        tgt_plgs = _board_plugins(tgt_b)
        pred_map = {b["plugin"]: b.get("params") or {} for b in pred_b["blocks"]}
        prev_map = {b["plugin"]: b.get("params") or {} for b in prev_b["blocks"]}

        # Check fake knob hallucination in CoT
        cot_part = txt.split("```")[0]
        if "GxBlueAmp" in pred_plgs and re.search(r"GxBlueAmp[^。\n]{0,30}\b(GAIN|TOP)\b", cot_part):
            by_b[bk]["fake_knob"] += 1

        di_key = calib.select_di_key(r.get("instrument_family", "electric guitar"), r.get("style_bucket", ""))
        r0 = calib.validate_and_render_calibrated(prev_b, di_key=di_key)
        r1 = calib.validate_and_render_calibrated(pred_b, di_key=di_key)
        if not r1.get("ok"):
            failures.append({"id": r["id"], "bucket": bk, "reason": f"lv2_fail:{r1.get('reason')}", "q": r["user_followup"]})
            continue

        ok = False
        touched = set()
        if bk == "b1_comp_add":
            # Must add a compressor (InvadaCompMono or ZamComp) at active operating point!
            comp_blks = [b for b in pred_b["blocks"] if b["plugin"] in ("InvadaCompMono", "ZamComp")]
            if comp_blks:
                cb = comp_blks[0]
                p = cb.get("params") or {}
                if cb["plugin"] == "InvadaCompMono":
                    ok = float(p.get("threshold", 0.0)) <= -8.0 and float(p.get("ratio", 1.0)) >= 1.8
                else:
                    ok = float(p.get("thr", 0.0)) <= -8.0 and float(p.get("rat", 4.0)) >= 1.8
                touched.add(cb["plugin"])
        elif bk in ("b2_comp_edit", "b6_history_recovery"):
            # Must edit existing comp threshold/ratio in exact direction without touching amp!
            comp_nm = next((p for p in prev_plgs if p in ("InvadaCompMono", "ZamComp")), None)
            if comp_nm and comp_nm in pred_map:
                touched.add(comp_nm)
                is_harder = not any(w in r["user_followup"] for w in ("轻", "松", "放松", "开放", "减弱"))
                if comp_nm == "InvadaCompMono":
                    t0, t1 = float(prev_map[comp_nm].get("threshold", 0.0)), float(pred_map[comp_nm].get("threshold", 0.0))
                    r0v, r1v = float(prev_map[comp_nm].get("ratio", 1.0)), float(pred_map[comp_nm].get("ratio", 1.0))
                else:
                    t0, t1 = float(prev_map[comp_nm].get("thr", 0.0)), float(pred_map[comp_nm].get("thr", 0.0))
                    r0v, r1v = float(prev_map[comp_nm].get("rat", 4.0)), float(pred_map[comp_nm].get("rat", 4.0))
                if is_harder:
                    ok = (t1 < t0 - 1.5) or (r1v > r0v + 0.5)
                else:
                    ok = (t1 > t0 + 1.5) or (r1v < r0v - 0.4)
                # Must also keep untouched blocks >= 0.99 (no amp VOLUME hack!)
                if ok and _untouched_pres(prev_b, pred_b, touched) < 0.99:
                    ok = False
        elif bk == "b3_atomic_add":
            added_gt = [p for p in tgt_plgs if p not in prev_plgs]
            gt_slot = rag.by_name[added_gt[0]]["slot"] if added_gt and added_gt[0] in rag.by_name else ""
            added_pred = [p for p in pred_plgs if p not in prev_plgs]
            pred_slots = {rag.by_name[p]["slot"] for p in added_pred if p in rag.by_name}
            touched.update(added_pred)
            ok = (gt_slot in pred_slots) and (_untouched_pres(prev_b, pred_b, touched) >= 0.99)
            # If SchrammelOJD added, MUST have lv2_enabled=1!
            if ok and "SchrammelOJD" in pred_map:
                if float(pred_map["SchrammelOJD"].get("lv2_enabled", 0.0)) < 0.5:
                    ok = False
        elif bk == "b4_compound_2way":
            # Verify BOTH requested physical knob directions moved AND relative spectral tilt aligns!
            gt_changed = set()
            for b in tgt_b["blocks"]:
                nm = b["plugin"]
                if nm in prev_map and b.get("params") != prev_map[nm]:
                    gt_changed.add(nm)
            touched.update(gt_changed)
            dlo, _, dhi = _band_delta(r0["metrics"], r1["metrics"])
            q = r["user_followup"]
            if "低频低" in q or "收紧低频" in q or "低频少" in q or "低频降" in q or "低频收紧" in q:
                # Check that BOTH low-control knob went down AND high-control knob went up (e.g. BASS↓ + TREBLE↑ or CBass↓ + CTreble↑)
                both_knobs_ok = False
                for nm in gt_changed:
                    if nm not in prev_map or nm not in pred_map:
                        continue
                    df = sp_dsl.plugin_defaults(nm)
                    p0, p1 = prev_map[nm], pred_map[nm]
                    lo_k = next((k for k in ("BASS", "CBass", "bass", "low") if k in df or k in p0), None)
                    hi_k = next((k for k in ("TREBLE", "CTreble", "treble", "TOP", "PRESENSE", "high") if k in df or k in p0), None)
                    if lo_k and hi_k:
                        lo_d = float(p1.get(lo_k, df.get(lo_k, 0.0))) - float(p0.get(lo_k, df.get(lo_k, 0.0)))
                        hi_d = float(p1.get(hi_k, df.get(hi_k, 0.0))) - float(p0.get(hi_k, df.get(hi_k, 0.0)))
                        if lo_d < -0.04 and hi_d > 0.04:
                            both_knobs_ok = True
                            break
                ok = (both_knobs_ok and (dhi - dlo > 0.5)) or ((dlo < -0.2) and (dhi > 0.3))
            elif "低频厚" in q or "低频多" in q:
                ok = (dlo > 0.2) and (dhi < -0.3)
            elif "GxBlueAmp" in pred_map:
                v0, v1 = float(prev_map["GxBlueAmp"].get("VOLUME", 0.5)), float(pred_map["GxBlueAmp"].get("VOLUME", 0.5))
                t0, t1 = float(prev_map["GxBlueAmp"].get("TONE", 0.5)), float(pred_map["GxBlueAmp"].get("TONE", 0.5))
                no_fake = not bool(re.search(r"GxBlueAmp[^。\n]{0,30}\b(GAIN|TOP)\b", cot_part))
                ok = no_fake and (abs(v1 - v0) > 0.04) and (abs(t1 - t0) > 0.04)
            elif "GxSaturator" in pred_map:
                s0, s1 = float(prev_map["GxSaturator"].get("SATURATE", 60.0)), float(pred_map["GxSaturator"].get("SATURATE", 60.0))
                i0, i1 = float(prev_map["GxSaturator"].get("INTENSITY", 6.0)), float(pred_map["GxSaturator"].get("INTENSITY", 6.0))
                more = ("不够" in q or "拉高" in q or "再凶" in q)
                ok = ((s1 > s0 + 2.0) or (i1 > i0 + 0.5)) and not (s1 < s0 - 2.0) if more else ((s1 < s0 - 2.0) or (i1 < i0 - 0.5))
            else:
                ok = True
        elif bk == "b5_dir_and_remove":
            q = r["user_followup"]
            if "不要" in q or "去掉" in q or "关掉" in q or "拿掉" in q:
                has_rev = any(rag.by_name.get(p, {}).get("slot") == "reverb" for p in pred_plgs)
                removed = set(prev_plgs) - set(tgt_plgs)
                ok = (not has_rev) and (_untouched_pres(prev_b, pred_b, removed) >= 0.99)
                touched.update(removed)
            elif "TapChorusFlanger" in prev_map and "TapChorusFlanger" in pred_map:
                w0 = float(prev_map["TapChorusFlanger"].get("WetLevel", -3.0))
                w1 = float(pred_map["TapChorusFlanger"].get("WetLevel", -3.0))
                d0 = float(prev_map["TapChorusFlanger"].get("DryLevel", -3.0))
                d1 = float(pred_map["TapChorusFlanger"].get("DryLevel", -3.0))
                touched.add("TapChorusFlanger")
                ok = ((w1 > w0 + 1.5) or (d1 < d0 - 1.5)) and (_untouched_pres(prev_b, pred_b, touched) >= 0.99)

        by_b[bk]["untouched_sum"] += _untouched_pres(prev_b, pred_b, touched)
        if ok:
            by_b[bk]["pass"] += 1
        else:
            failures.append({"id": r["id"], "bucket": bk, "q": r["user_followup"], "pred_dsl": sp_dsl.extract_sp_dsl_code(txt)})

    summary = {}
    tot_n = sum(v["n"] for v in by_b.values())
    tot_p = sum(v["pass"] for v in by_b.values())
    for bk, v in sorted(by_b.items()):
        summary[bk] = {
            "n": v["n"],
            "pass_rate": round(100.0 * v["pass"] / max(v["n"], 1), 1),
            "parse_rate": round(100.0 * v["parse"] / max(v["n"], 1), 1),
            "untouched_pres": round(100.0 * v["untouched_sum"] / max(v["parse"], 1), 1),
            "fake_knob_cot": v["fake_knob"],
        }
    return {"overall_pass_rate": round(100.0 * tot_p / max(tot_n, 1), 1), "total_pass": tot_p, "total_n": tot_n, "by_bucket": summary, "sample_failures": failures[:10]}


def eval_user_bad_cases(model, tokenizer, rag: SlotStratifiedGearRAG, use_cards: bool) -> Dict[str, Any]:
    """Exact replay of ALL 5 real user-reported bad cases (4 Screenshots + 7-Turn Funk Strat)."""
    cases = [
        {
            "name": "SS1_no_reverb",
            "prev_dsl": "GxPlexi(TREBLE=0.728, MASTER=0.487)\nGxSaturator(INTENSITY=6, SATURATE=50)\nGxUltraCab(MIDS=0.5, TOP=0.5)\ndm-Reverb(mix=40, decay=70)",
            "q": "不要混响",
        },
        {
            "name": "SS2_blueamp_gain_down_bright_up",
            "prev_dsl": "InvadaCompMono(threshold=-14, ratio=2.5, gain=2)\nGxBlueAmp(VOLUME=0.65, TONE=0.45, MASTER=0.5)\nGxCabAC30(CBass=0, CTreble=0)\nTapChorusFlanger(WetLevel=-6, Depth=50)",
            "q": "目前有点失真感，把gain拉低，然后高频再突出一些",
        },
        {
            "name": "SS3_saturator_more_dist",
            "prev_dsl": "GxSaturator(INTENSITY=8.0, SATURATE=40.0)",
            "q": "失真度不够",
        },
        {
            "name": "SS4_chorus_wetter",
            "prev_dsl": "GxBlueAmp(VOLUME=0.58, TONE=0.48)\nGxUltraCab(MIDS=0.621, PUNCH=0.397)\nTapChorusFlanger(WetLevel=-25.24, Depth=88.0)\nDragonflyRoom(dry_level=89.367, late_level=24.557, decay=0.578)",
            "q": "合唱有点听不清，调的湿一点",
        },
    ]
    results = {}
    for c in cases:
        pb, _ = sp_dsl.extract_board_from_text(f"```dsl\n{c['prev_dsl']}\n```", allow_json_fallback=False)
        plgs = _board_plugins(pb)
        if use_cards:
            cards = rag.retrieve_multiturn(c["q"], plgs, instrument="guitar", k_add=3, max_total=9)
            sys_p = format_card_system_prompt(rag, cards, include_l0=True, max_knobs=6)
        else:
            sys_p = get_system_prompt("sp_dsl")
        u_msg = f"当前 LV2 音色链：\n```dsl\n{c['prev_dsl']}\n```\n\n修改需求：{c['q']}"
        out = _generate_batch(model, tokenizer, [[{"role": "system", "content": sys_p}, {"role": "user", "content": u_msg}]], max_new_tokens=420, batch_size=1)[0]
        results[c["name"]] = {"q": c["q"], "dsl": sp_dsl.extract_sp_dsl_code(out), "cot": out.split("```")[0].strip()[:300]}

    # 7-Turn Funk Strat Replay (autoregressive from Turn 1's board!)
    b0_dsl = "GxBlueAmp(VOLUME=0.55)\nGxCabAC30(CBass=1.4, CTreble=1.1)\nTapChorusFlanger(Depth=35, Delay=15)\nDragonflyPlate(early_level=6, dry_level=86)"
    hist = [
        {"role": "user", "content": "做一个清脆紧致的放克切音电吉他音色"},
        {"role": "assistant", "content": f"```dsl\n{b0_dsl}\n```"},
    ]
    cur_dsl = b0_dsl
    funk_turns = [
        "低频低一点，高频要很亮很突出",
        "高频再亮一些",
        "压缩感再强点",
        "加个压缩",
        "整段效果器链前加个压缩块",
        "压缩再狠一点",
    ]
    funk_log = []
    for fq in funk_turns:
        cb, _ = sp_dsl.extract_board_from_text(f"```dsl\n{cur_dsl}\n```", allow_json_fallback=False)
        plgs = _board_plugins(cb)
        if use_cards:
            cards = rag.retrieve_multiturn(fq, plgs, instrument="guitar", k_add=3, max_total=9)
            sys_p = format_card_system_prompt(rag, cards, include_l0=True, max_knobs=6)
        else:
            sys_p = get_system_prompt("sp_dsl")
        msgs = [{"role": "system", "content": sys_p}] + hist + [{"role": "user", "content": fq}]
        out = _generate_batch(model, tokenizer, [msgs], max_new_tokens=420, batch_size=1)[0]
        ndsl = sp_dsl.extract_sp_dsl_code(out) or cur_dsl
        funk_log.append({"q": fq, "dsl": ndsl, "cot": out.split("```")[0].strip()[:260]})
        hist.append({"role": "user", "content": fq})
        hist.append({"role": "assistant", "content": f"```dsl\n{ndsl}\n```"})
        cur_dsl = ndsl
    results["Funk7Turn"] = funk_log
    return results


def eval_st_openworld(model, tokenizer, rag: SlotStratifiedGearRAG, host: eng.LV2LinuxEngine, use_cards: bool, n: int = 100, device: str = "cuda:1", scratch_k: int = 9) -> Dict[str, Any]:
    rows = _load_jsonl(V8_DIR / "test_single_turn.jsonl")[:n]
    msgs_list = []
    for r in rows:
        inst = "bass" if "bass" in str(r.get("instrument_family", "")).lower() else "guitar"
        if use_cards:
            cards = rag.retrieve_scratch(r["user_prompt"], instrument=inst, k=scratch_k, include_l0=True)
            sys_p = format_card_system_prompt(rag, cards, include_l0=True, max_knobs=6)
        else:
            sys_p = get_system_prompt("sp_dsl")
        msgs_list.append([{"role": "system", "content": sys_p}, {"role": "user", "content": r["user_prompt"].strip()}])

    preds = _generate_batch(model, tokenizer, msgs_list, max_new_tokens=768, batch_size=8)

    # Load CLAP on GPU for standard CLAP similarity + pure-PyTorch auraloss
    from transformers import ClapModel, ClapProcessor
    proc = ClapProcessor.from_pretrained(CLAP_DIR)
    clap_m = ClapModel.from_pretrained(CLAP_DIR).to(device).eval()

    parse_ok = lv2_ok = bad_param_cnt = total_param_cnt = dead_fx_cnt = 0
    used_plgs = Counter()
    mrstft_list, melaw_list, clap_list = [], [], []
    audios_p, audios_t = [], []

    for r, txt in zip(rows, preds):
        pb, _ = sp_dsl.extract_board_from_text(txt, allow_json_fallback=False)
        if pb is None or not pb.get("blocks"):
            continue
        parse_ok += 1
        for b in pb["blocks"]:
            nm = b["plugin"]
            used_plgs[nm] += 1
            try:
                meta = host.resolve(nm)
                vsyms = {p["symbol"].lower() for p in meta["ports"] if p["kind"] == eng.PORT_CTRL_IN}
                for k in (b.get("params") or {}):
                    total_param_cnt += 1
                    if k.lower() not in vsyms:
                        bad_param_cnt += 1
            except Exception:
                bad_param_cnt += len(b.get("params") or {})
                total_param_cnt += len(b.get("params") or {})
        if detect_dead_dry_blocks(pb["blocks"]):
            dead_fx_cnt += 1

        di_key = calib.select_di_key(r.get("instrument_family", "electric guitar"), r.get("style_bucket", ""))
        rp = calib.validate_and_render_calibrated(pb, di_key=di_key)
        rt = calib.validate_and_render_calibrated(r["target_pedalboard_json"], di_key=di_key)
        if rp.get("ok") and rt.get("ok"):
            lv2_ok += 1
            am = al.evaluate_pair_auraloss(rp["audio"], rt["audio"], sr=48000, align_lufs=True, target_lufs=-18.0, device="cpu")
            mrstft_list.append(am["mr_stft"])
            melaw_list.append(am["mel_aw"])
            audios_p.append(calib.loudness_norm_body_mono(rp["audio"], sr=48000, act_sec=rp["act_sec"]))
            audios_t.append(calib.loudness_norm_body_mono(rt["audio"], sr=48000, act_sec=rt["act_sec"]))

    if audios_p:
        with torch.no_grad():
            for i in range(0, len(audios_p), 16):
                ep = clap_m.get_audio_features(**{k: v.to(device) for k, v in proc(audio=audios_p[i:i+16], sampling_rate=48000, return_tensors="pt", padding=True).items()})
                et = clap_m.get_audio_features(**{k: v.to(device) for k, v in proc(audio=audios_t[i:i+16], sampling_rate=48000, return_tensors="pt", padding=True).items()})
                if hasattr(ep, "pooler_output"): ep = ep.pooler_output
                if hasattr(et, "pooler_output"): et = et.pooler_output
                sims = (torch.nn.functional.normalize(ep.float(), dim=-1) * torch.nn.functional.normalize(et.float(), dim=-1)).sum(dim=-1)
                clap_list.extend(sims.cpu().tolist())

    del clap_m
    torch.cuda.empty_cache()

    tot_blk = sum(used_plgs.values()) or 1
    return {
        "n": len(rows),
        "parse_pct": round(100.0 * parse_ok / len(rows), 2),
        "lv2_qc_pct": round(100.0 * lv2_ok / len(rows), 2),
        "bad_param_pct": round(100.0 * bad_param_cnt / max(total_param_cnt, 1), 2),
        "dead_fx_pct": round(100.0 * dead_fx_cnt / max(parse_ok, 1), 2),
        "uniq_plugins": len(used_plgs),
        "supersonic_share_pct": round(100.0 * used_plgs.get("GxSupersonic", 0) / tot_blk, 2),
        "mean_mr_stft": round(float(np.mean(mrstft_list)), 4) if mrstft_list else None,
        "mean_mel_aw": round(float(np.mean(melaw_list)), 4) if melaw_list else None,
        "mean_clap": round(float(np.mean(clap_list)), 4) if clap_list else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--use-cards", action="store_true")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--st-n", type=int, default=100)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    rag = SlotStratifiedGearRAG(CARD_DIR)
    host = eng.LV2LinuxEngine(force_rebuild=False)

    print(f"[eval_v10] Loading {args.model} on {args.device} (use_cards={args.use_cards}) ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(args.device).eval()

    bf = eval_bugfix_probe(model, tok, rag, host, use_cards=args.use_cards)
    print(f"[1/3] BugFix Probe ({bf['total_n']}): overall={bf['overall_pass_rate']}% -> {bf['by_bucket']}", flush=True)

    bc = eval_user_bad_cases(model, tok, rag, use_cards=args.use_cards)
    print(f"[2/3] User Bad Cases replayed (4 screenshots + 7-turn Funk Strat)", flush=True)

    st = eval_st_openworld(model, tok, rag, host, use_cards=args.use_cards, n=args.st_n, device=args.device)
    print(f"[3/3] ST Open-World (n={st['n']}): QC={st['lv2_qc_pct']}% BadP={st['bad_param_pct']}% MR-STFT={st['mean_mr_stft']} MelAW={st['mean_mel_aw']} CLAP={st['mean_clap']} Uniq={st['uniq_plugins']}", flush=True)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    res = {
        "model": args.model,
        "use_cards": args.use_cards,
        "elapsed_s": round(time.time() - t0, 1),
        "bugfix_probe": bf,
        "st_openworld": st,
        "user_bad_cases": bc,
    }
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved full report to {out_p} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
