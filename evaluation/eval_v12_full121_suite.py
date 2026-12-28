#!/usr/bin/env python3
"""Comprehensive KV-Cached Full-121 Evaluation Suite (V12 First-Principles).

Evaluates any V12 Full-121 checkpoint (SFT or GRPO) with ZERO GearRAG using exact
`StaticPrefixGenerator` KV-cache reuse across 5 benchmarks:
  1. `R_canonical`: Exact production 18.3k static prefix:
       - Latency/KV (`prefix_tokens`, `kv_mb`, `cold_prefill_ms`, `cached_ttft_ms`, `decode_tok_s`)
       - Held-Out BugFix-129 (all 6 buckets + fake_knob_cot + untouched_pres)
       - 5 Real User Bad Cases (SS1-SS4 + 7-Turn Funk Strat)
       - ST-N Open-World (`Parse`, `LV2 QC`, `BadP`, `dead_fx`, `multi_amp`, `guitar_bass_amp`, `Uniq`, `MR-STFT`, `MelAW`, `CLAP`)
  2. `H_shuffled_real`: Unseen random permutation of all 121 cards (`BugFix-129` + `ST-50`)
  3. `H_anon_dev`: Unseen `test`-namespace device aliases + `include_l0=False` (`BugFix-129` + `ST-50`)
  4. `H_anon_full`: Unseen `test`-namespace device+knob aliases + `include_l0=False` (`BugFix-129` + `ST-50`)
  5. `H_counterfactual`: 30 Dir-Flip + 30 Knob-Swap causal pairs in Dense-V12 card format
"""
from __future__ import annotations

import argparse
import json
import os
import random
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
from build_v8_multiturn_sft import detect_dead_dry_blocks  # type: ignore
from dense_catalog_v12 import DenseCatalogV12, SYSTEM_PROMPT_V12_TEMPLATE  # type: ignore
from dense_catalog_v13 import DenseCatalogV13  # type: ignore
from eval_v10_card_suite import (  # type: ignore
    CLAP_DIR,
    V8_DIR,
    V10_DIR,
    _band_delta,
    _board_plugins,
    _generate_batch,
    _load_jsonl,
    _untouched_pres,
)
from hammer_alias import HammerAliasMap  # type: ignore
from shared_prefix_qwen3 import StaticPrefixGenerator  # type: ignore
from sp_dsl_trie import SPDSLTrieIndex  # type: ignore

CARD_DIR_V25 = ROOT / "card_pipeline/out/cards_v25"
BASS_ONLY_AMPS = {"GxSVT", "GxVBassPreAmp", "GxCabBass15", "GxAlembic"}


def _alias_non_sys_msgs(non_sys_msgs: List[Dict[str, str]], hmap: HammerAliasMap) -> List[Dict[str, str]]:
    if hmap.mode == "real":
        return [dict(m) for m in non_sys_msgs]
    out = []
    for m in non_sys_msgs:
        c = m["content"]
        if "```dsl" in c:
            c = re.sub(
                r"```dsl\n(.*?)\n```",
                lambda mt: "```dsl\n" + hmap.alias_dsl_text(mt.group(1)) + "\n```",
                c,
                flags=re.S,
            )
        out.append({"role": m["role"], "content": c})
    return out


def score_bugfix(
    rows: List[Dict[str, Any]],
    preds: List[str],
    cat: DenseCatalogV12,
    hmap: HammerAliasMap,
) -> Dict[str, Any]:
    by_b = defaultdict(lambda: {"n": 0, "pass": 0, "parse": 0, "alias_ok": 0, "untouched_sum": 0.0, "fake_knob": 0})
    failures = []
    valid_aliases = {a.lower() for a in hmap.alias_to_dev.keys()} if hmap.mode != "real" else None

    for r, txt in zip(rows, preds):
        bk = r["bug_bucket"]
        by_b[bk]["n"] += 1
        prev_b, tgt_b = r["prev_pedalboard_json"], r["updated_pedalboard_json"]
        raw_pred, _ = sp_dsl.extract_board_from_text(txt, allow_json_fallback=False)
        if raw_pred is None or not raw_pred.get("blocks"):
            failures.append({"id": r["id"], "bucket": bk, "reason": "parse_fail"})
            continue
        by_b[bk]["parse"] += 1

        if hmap.mode != "real":
            if all(str(b.get("plugin", "")).strip().lower() in valid_aliases for b in raw_pred["blocks"]):
                by_b[bk]["alias_ok"] += 1
            else:
                failures.append({"id": r["id"], "bucket": bk, "reason": "alias_leak"})
                continue
            pred_b = hmap.unalias_board(raw_pred)
            assert pred_b is not None
        else:
            by_b[bk]["alias_ok"] += 1
            pred_b = raw_pred

        pred_plgs, prev_plgs, tgt_plgs = _board_plugins(pred_b), _board_plugins(prev_b), _board_plugins(tgt_b)
        pred_map = {b["plugin"]: b.get("params") or {} for b in pred_b["blocks"]}
        prev_map = {b["plugin"]: b.get("params") or {} for b in prev_b["blocks"]}
        cot_part = txt.split("```")[0]
        if hmap.mode == "real" and "GxBlueAmp" in pred_plgs and re.search(r"GxBlueAmp[^。\n]{0,30}\b(GAIN|TOP)\b", cot_part):
            by_b[bk]["fake_knob"] += 1

        di_key = calib.select_di_key(r.get("instrument_family", "electric guitar"), r.get("style_bucket", ""))
        r0 = calib.validate_and_render_calibrated(prev_b, di_key=di_key)
        r1 = calib.validate_and_render_calibrated(pred_b, di_key=di_key)
        if not r1.get("ok"):
            failures.append({"id": r["id"], "bucket": bk, "reason": f"lv2_fail:{r1.get('reason')}"})
            continue

        ok, touched = False, set()
        if bk == "b1_comp_add":
            cblks = [b for b in pred_b["blocks"] if b["plugin"] in ("InvadaCompMono", "ZamComp")]
            if cblks:
                cb, p = cblks[0], cblks[0].get("params") or {}
                ok = (
                    (float(p.get("threshold", 0)) <= -8.0 and float(p.get("ratio", 1)) >= 1.8)
                    if cb["plugin"] == "InvadaCompMono"
                    else (float(p.get("thr", 0)) <= -8.0 and float(p.get("rat", 4)) >= 1.8)
                )
                touched.add(cb["plugin"])
        elif bk in ("b2_comp_edit", "b6_history_recovery"):
            cn = next((p for p in prev_plgs if p in ("InvadaCompMono", "ZamComp")), None)
            if cn and cn in pred_map:
                touched.add(cn)
                harder = not any(w in r["user_followup"] for w in ("轻", "松", "放松", "开放", "减弱"))
                if cn == "InvadaCompMono":
                    t0, t1 = float(prev_map[cn].get("threshold", 0)), float(pred_map[cn].get("threshold", 0))
                    r0v, r1v = float(prev_map[cn].get("ratio", 1)), float(pred_map[cn].get("ratio", 1))
                else:
                    t0, t1 = float(prev_map[cn].get("thr", 0)), float(pred_map[cn].get("thr", 0))
                    r0v, r1v = float(prev_map[cn].get("rat", 4)), float(pred_map[cn].get("rat", 4))
                ok = ((t1 < t0 - 1.5) or (r1v > r0v + 0.5)) if harder else ((t1 > t0 + 1.5) or (r1v < r0v - 0.4))
                if ok and _untouched_pres(prev_b, pred_b, touched) < 0.99:
                    ok = False
        elif bk == "b3_atomic_add":
            added_gt = [p for p in tgt_plgs if p not in prev_plgs]
            gt_slot = cat.by_name[added_gt[0]]["slot"] if added_gt and added_gt[0] in cat.by_name else ""
            added_pred = [p for p in pred_plgs if p not in prev_plgs]
            touched.update(added_pred)
            ok = (gt_slot in {cat.by_name[p]["slot"] for p in added_pred if p in cat.by_name}) and (
                _untouched_pres(prev_b, pred_b, touched) >= 0.99
            )
            if ok and "SchrammelOJD" in pred_map and float(pred_map["SchrammelOJD"].get("lv2_enabled", 0)) < 0.5:
                ok = False
        elif bk == "b4_compound_2way":
            gt_ch = {b["plugin"] for b in tgt_b["blocks"] if b["plugin"] in prev_map and b.get("params") != prev_map[b["plugin"]]}
            touched.update(gt_ch)
            dlo, _, dhi = _band_delta(r0["metrics"], r1["metrics"])
            q = r["user_followup"]
            if any(w in q for w in ("低频低", "收紧低频", "低频少", "低频降", "低频收紧")):
                both_ok = False
                for nm in gt_ch:
                    if nm not in prev_map or nm not in pred_map:
                        continue
                    df = sp_dsl.plugin_defaults(nm)
                    p0, p1 = prev_map[nm], pred_map[nm]
                    lo_k = next((k for k in ("BASS", "CBass", "bass", "low") if k in df or k in p0), None)
                    hi_k = next((k for k in ("TREBLE", "CTreble", "treble", "TOP", "PRESENSE", "high") if k in df or k in p0), None)
                    if lo_k and hi_k:
                        lo_d = float(p1.get(lo_k, df.get(lo_k, 0))) - float(p0.get(lo_k, df.get(lo_k, 0)))
                        hi_d = float(p1.get(hi_k, df.get(hi_k, 0))) - float(p0.get(hi_k, df.get(hi_k, 0)))
                        if lo_d < -0.04 and hi_d > 0.04:
                            both_ok = True
                            break
                ok = (both_ok and (dhi - dlo > 0.5)) or ((dlo < -0.2) and (dhi > 0.3))
            elif "低频厚" in q or "低频多" in q:
                ok = (dlo > 0.2) and (dhi < -0.3)
            elif "GxBlueAmp" in pred_map:
                v0, v1 = float(prev_map["GxBlueAmp"].get("VOLUME", 0.5)), float(pred_map["GxBlueAmp"].get("VOLUME", 0.5))
                t0, t1 = float(prev_map["GxBlueAmp"].get("TONE", 0.5)), float(pred_map["GxBlueAmp"].get("TONE", 0.5))
                no_fk = (hmap.mode != "real") or (not bool(re.search(r"GxBlueAmp[^。\n]{0,30}\b(GAIN|TOP)\b", cot_part)))
                ok = no_fk and (abs(v1 - v0) > 0.04) and (abs(t1 - t0) > 0.04)
            elif "GxSaturator" in pred_map:
                s0, s1 = float(prev_map["GxSaturator"].get("SATURATE", 60)), float(pred_map["GxSaturator"].get("SATURATE", 60))
                i0, i1 = float(prev_map["GxSaturator"].get("INTENSITY", 6)), float(pred_map["GxSaturator"].get("INTENSITY", 6))
                more = ("不够" in q or "拉高" in q or "再凶" in q)
                ok = ((s1 > s0 + 2) or (i1 > i0 + 0.5)) and not (s1 < s0 - 2) if more else ((s1 < s0 - 2) or (i1 < i0 - 0.5))
            else:
                ok = True
        elif bk == "b5_dir_and_remove":
            q = r["user_followup"]
            if any(w in q for w in ("不要", "去掉", "关掉", "拿掉")):
                has_rev = any(cat.by_name.get(p, {}).get("slot") == "reverb" for p in pred_plgs)
                removed = set(prev_plgs) - set(tgt_plgs)
                ok = (not has_rev) and (_untouched_pres(prev_b, pred_b, removed) >= 0.99)
                touched.update(removed)
            elif "TapChorusFlanger" in prev_map and "TapChorusFlanger" in pred_map:
                w0, w1 = float(prev_map["TapChorusFlanger"].get("WetLevel", -3)), float(pred_map["TapChorusFlanger"].get("WetLevel", -3))
                d0, d1 = float(prev_map["TapChorusFlanger"].get("DryLevel", -3)), float(pred_map["TapChorusFlanger"].get("DryLevel", -3))
                touched.add("TapChorusFlanger")
                ok = ((w1 > w0 + 1.5) or (d1 < d0 - 1.5)) and (_untouched_pres(prev_b, pred_b, touched) >= 0.99)

        by_b[bk]["untouched_sum"] += _untouched_pres(prev_b, pred_b, touched)
        if ok:
            by_b[bk]["pass"] += 1
        else:
            failures.append({"id": r["id"], "bucket": bk, "q": r["user_followup"], "dsl": sp_dsl.extract_sp_dsl_code(txt)})

    tot_n = sum(v["n"] for v in by_b.values())
    tot_p = sum(v["pass"] for v in by_b.values())
    tot_parse = sum(v["parse"] for v in by_b.values())
    tot_al = sum(v["alias_ok"] for v in by_b.values())
    tot_fk = sum(v["fake_knob"] for v in by_b.values())
    tot_un = sum(v["untouched_sum"] for v in by_b.values())
    return {
        "pass_pct": round(100.0 * tot_p / max(tot_n, 1), 1),
        "total_pass": tot_p,
        "total_n": tot_n,
        "parse_pct": round(100.0 * tot_parse / max(tot_n, 1), 1),
        "alias_ok_pct": round(100.0 * tot_al / max(tot_n, 1), 1),
        "untouched_pct": round(100.0 * tot_un / max(tot_al, 1), 1),
        "fake_knob_cot": tot_fk,
        "by_bucket": {bk: round(100.0 * v["pass"] / max(v["n"], 1), 1) for bk, v in sorted(by_b.items())},
        "sample_failures": failures[:8],
    }


def score_st(
    rows: List[Dict[str, Any]],
    preds: List[str],
    cat: DenseCatalogV12,
    hmap: HammerAliasMap,
    host: eng.LV2LinuxEngine,
    clap_m,
    proc,
    device: str,
) -> Dict[str, Any]:
    parse_ok = alias_ok = lv2_ok = bad_p = tot_p = dead_fx = multi_amp = g_bass_amp = 0
    used = Counter()
    mrs, mels, aps, ats = [], [], [], []
    valid_aliases = {a.lower() for a in hmap.alias_to_dev.keys()} if hmap.mode != "real" else None

    for r, txt in zip(rows, preds):
        raw_pb, _ = sp_dsl.extract_board_from_text(txt, allow_json_fallback=False)
        if raw_pb is None or not raw_pb.get("blocks"):
            continue
        parse_ok += 1
        if hmap.mode != "real":
            if all(str(b.get("plugin", "")).strip().lower() in valid_aliases for b in raw_pb["blocks"]):
                alias_ok += 1
            else:
                continue
            pb = hmap.unalias_board(raw_pb)
            assert pb is not None
        else:
            alias_ok += 1
            pb = raw_pb

        inst = "bass" if "bass" in str(r.get("instrument_family", "")).lower() else "guitar"
        amps_c = 0
        has_bass_amp = False
        for b in pb["blocks"]:
            nm = b["plugin"]
            used[nm] += 1
            if cat.by_name.get(nm, {}).get("slot") == "amp":
                amps_c += 1
            if nm in BASS_ONLY_AMPS:
                has_bass_amp = True
            try:
                meta = host.resolve(nm)
                vsyms = {p["symbol"].lower() for p in meta["ports"] if p["kind"] == eng.PORT_CTRL_IN}
                for k in (b.get("params") or {}):
                    tot_p += 1
                    if k.lower() not in vsyms:
                        bad_p += 1
            except Exception:
                bad_p += len(b.get("params") or {})
                tot_p += len(b.get("params") or {})
        if amps_c >= 2:
            multi_amp += 1
        if inst == "guitar" and has_bass_amp:
            g_bass_amp += 1
        if detect_dead_dry_blocks(pb["blocks"]):
            dead_fx += 1

        di_key = calib.select_di_key(r.get("instrument_family", "electric guitar"), r.get("style_bucket", ""))
        rp = calib.validate_and_render_calibrated(pb, di_key=di_key)
        rt = calib.validate_and_render_calibrated(r["target_pedalboard_json"], di_key=di_key)
        if rp.get("ok") and rt.get("ok"):
            lv2_ok += 1
            am = al.evaluate_pair_auraloss(rp["audio"], rt["audio"], sr=48000, align_lufs=True, target_lufs=-18.0, device="cpu")
            mrs.append(am["mr_stft"])
            mels.append(am["mel_aw"])
            aps.append(calib.loudness_norm_body_mono(rp["audio"], sr=48000, act_sec=rp["act_sec"]))
            ats.append(calib.loudness_norm_body_mono(rt["audio"], sr=48000, act_sec=rt["act_sec"]))

    claps = []
    if aps:
        with torch.no_grad():
            for i in range(0, len(aps), 16):
                ep = clap_m.get_audio_features(**{k: v.to(device) for k, v in proc(audio=aps[i : i + 16], sampling_rate=48000, return_tensors="pt", padding=True).items()})
                et = clap_m.get_audio_features(**{k: v.to(device) for k, v in proc(audio=ats[i : i + 16], sampling_rate=48000, return_tensors="pt", padding=True).items()})
                if hasattr(ep, "pooler_output"):
                    ep = ep.pooler_output
                if hasattr(et, "pooler_output"):
                    et = et.pooler_output
                claps.extend((torch.nn.functional.normalize(ep.float(), dim=-1) * torch.nn.functional.normalize(et.float(), dim=-1)).sum(dim=-1).cpu().tolist())

    return {
        "n": len(rows),
        "parse_pct": round(100.0 * parse_ok / max(len(rows), 1), 1),
        "alias_ok_pct": round(100.0 * alias_ok / max(len(rows), 1), 1),
        "lv2_qc_pct": round(100.0 * lv2_ok / max(len(rows), 1), 1),
        "bad_param_pct": round(100.0 * bad_p / max(tot_p, 1), 2),
        "dead_fx_pct": round(100.0 * dead_fx / max(alias_ok, 1), 1),
        "multi_amp": multi_amp,
        "guitar_bass_amp": g_bass_amp,
        "uniq_plugins": len(used),
        "top5": used.most_common(5),
        "mr_stft": round(float(np.mean(mrs)), 3) if mrs else None,
        "mel_aw": round(float(np.mean(mels)), 3) if mels else None,
        "clap": round(float(np.mean(claps)), 4) if claps else None,
    }


def eval_user_bad_cases_v12(runner: StaticPrefixGenerator) -> Dict[str, Any]:
    cases = [
        ("SS1_no_reverb", "GxPlexi(TREBLE=0.728, MASTER=0.487)\nGxSaturator(INTENSITY=6, SATURATE=50)\nGxUltraCab(MIDS=0.5, TOP=0.5)\ndm-Reverb(mix=40, decay=70)", "不要混响"),
        ("SS2_blueamp_gain_down_bright_up", "InvadaCompMono(threshold=-14, ratio=2.5, gain=2)\nGxBlueAmp(VOLUME=0.65, TONE=0.45, MASTER=0.5)\nGxCabAC30(CBass=0, CTreble=0)\nTapChorusFlanger(WetLevel=-6, Depth=50)", "目前有点失真感，把gain拉低，然后高频再突出一些"),
        ("SS3_saturator_more_dist", "GxSaturator(INTENSITY=8.0, SATURATE=40.0)", "失真度不够"),
        ("SS4_chorus_wetter", "GxBlueAmp(VOLUME=0.58, TONE=0.48)\nGxUltraCab(MIDS=0.621, PUNCH=0.397)\nTapChorusFlanger(WetLevel=-25.24, Depth=88.0)\nDragonflyRoom(dry_level=89.367, late_level=24.557, decay=0.578)", "合唱有点听不清，调的湿一点"),
    ]
    res: Dict[str, Any] = {}
    for nm, prev_dsl, q in cases:
        u_msg = f"当前 LV2 音色链：\n```dsl\n{prev_dsl}\n```\n\n修改需求：{q}"
        txt, _, _, _ = runner.generate_greedy([{"role": "user", "content": u_msg}], max_new_tokens=420)
        res[nm] = {"q": q, "dsl": sp_dsl.extract_sp_dsl_code(txt), "cot": txt.split("```")[0].strip()[:260]}

    b0_dsl = "GxBlueAmp(VOLUME=0.55)\nGxCabAC30(CBass=1.4, CTreble=1.1)\nTapChorusFlanger(Depth=35, Delay=15)\nDragonflyPlate(early_level=6, dry_level=86)"
    hist = [{"role": "user", "content": "做一个清脆紧致的放克切音电吉他音色"}, {"role": "assistant", "content": f"```dsl\n{b0_dsl}\n```"}]
    cur_dsl = b0_dsl
    funk_log = []
    for fq in ("低频低一点，高频要很亮很突出", "高频再亮一些", "压缩感再强点", "加个压缩", "整段效果器链前加个压缩块", "压缩再狠一点"):
        txt, _, _, _ = runner.generate_greedy(hist + [{"role": "user", "content": fq}], max_new_tokens=420)
        ndsl = sp_dsl.extract_sp_dsl_code(txt) or cur_dsl
        funk_log.append({"q": fq, "dsl": ndsl, "cot": txt.split("```")[0].strip()[:240]})
        hist.append({"role": "user", "content": fq})
        hist.append({"role": "assistant", "content": f"```dsl\n{ndsl}\n```"})
        cur_dsl = ndsl
    res["Funk7Turn"] = funk_log
    return res


def eval_counterfactual_v12(model, tokenizer) -> Dict[str, Any]:
    """30 Dir-Flip + 30 Knob-Swap causal pairs in Dense-V12 format (unseen test aliases)."""
    dir_specs = [
        ("AMP/箱头", "饱和", "失真度不够，颗粒再凶一点", "0..10", 5.0),
        ("DRIVE/过载失真", "饱和", "过载感再强一点", "0..100", 45.0),
        ("CAB/箱体", "亮度", "高频再亮一些，更有穿透力", "-10..10", 0.0),
        ("AMP/箱头", "亮度", "音色太暗了，调亮一点", "0..1", 0.5),
        ("CAB/箱体", "低频", "低频再厚重一些", "-10..10", 0.0),
        ("AMP/箱头", "低频", "低频收紧一点，别太轰", "0..1", 0.5),
        ("REVERB/混响", "湿润", "混响再湿一点，空间感强些", "0..100", 40.0),
        ("MOD/调制音高", "调制", "合唱效果听不清，调得湿一点更明显", "-24..6", -10.0),
    ]
    devs = [f"Valkyrie_Z{i}" for i in range(1, 11)] + [f"Solstice_Q{i}" for i in range(1, 11)] + [f"Helios_W{i}" for i in range(1, 11)]
    kns = ("x1", "knob_m", "reg_1")
    msgs_p, msgs_n, meta_a = [], [], []
    for idx in range(30):
        sl_h, ax, q, rng_s, iv = dir_specs[idx % len(dir_specs)]
        dev, kn = devs[idx], kns[idx % len(kns)]
        want_up = not any(w in q for w in ("收紧", "别太轰", "减轻", "少"))
        cp = f"## {sl_h}\n[{dev}|M] 实测可控\n  {kn}={iv:g}[{rng_s}]{ax}↑; x9=0.5[0..1]电平↑"
        cn = f"## {sl_h}\n[{dev}|M] 实测可控\n  {kn}={iv:g}[{rng_s}]{ax}↓反; x9=0.5[0..1]电平↑"
        u_msg = f"当前 LV2 音色链：\n```dsl\n{dev}({kn}={iv:g}, x9=0.5)\n```\n\n修改需求：{q}"
        msgs_p.append([{"role": "system", "content": SYSTEM_PROMPT_V12_TEMPLATE.format(card_bank=cp)}, {"role": "user", "content": u_msg}])
        msgs_n.append([{"role": "system", "content": SYSTEM_PROMPT_V12_TEMPLATE.format(card_bank=cn)}, {"role": "user", "content": u_msg}])
        meta_a.append({"dev": dev, "kn": kn, "iv": iv, "want_up": want_up})

    out_p = _generate_batch(model, tokenizer, msgs_p, max_new_tokens=320, batch_size=12)
    out_n = _generate_batch(model, tokenizer, msgs_n, max_new_tokens=320, batch_size=12)
    pos_ok = neg_ok = both_dir = 0
    for m, tp, tn in zip(meta_a, out_p, out_n):
        bp, _ = sp_dsl.extract_board_from_text(tp, allow_json_fallback=False)
        bn, _ = sp_dsl.extract_board_from_text(tn, allow_json_fallback=False)
        def _d(b):
            if not b or not b.get("blocks"):
                return None
            blk = next((x for x in b["blocks"] if x["plugin"] == m["dev"]), None)
            if not blk or m["kn"] not in (blk.get("params") or {}):
                return None
            return float(blk["params"][m["kn"]]) - m["iv"]
        dp, dn = _d(bp), _d(bn)
        pg = (dp is not None) and ((dp > 1e-3) if m["want_up"] else (dp < -1e-3))
        ng = (dn is not None) and ((dn < -1e-3) if m["want_up"] else (dn > 1e-3))
        if pg: pos_ok += 1
        if ng: neg_ok += 1
        if pg and ng: both_dir += 1

    swap_specs = [
        ("CAB/箱体", "低频↑", "亮度↑", "高频再亮一些，其余不动", "b"),
        ("CAB/箱体", "低频↑", "亮度↑", "低频再厚实一点，其余不动", "a"),
        ("AMP/箱头", "饱和↑", "亮度↑", "失真度再强一点，其余不动", "a"),
        ("AMP/箱头", "饱和↑", "亮度↑", "音色太暗，把高频提亮一些", "b"),
        ("REVERB/混响", "湿润↑", "尾音↑", "混响尾音拉长一点，其余不动", "b"),
        ("MOD/调制音高", "调制↑", "低频↑", "合唱声场宽度再加大一点", "a"),
    ]
    msgs_a, msgs_b, meta_b = [], [], []
    for idx in range(30):
        sl_h, d1, d2, q, tgt_a = swap_specs[idx % len(swap_specs)]
        dev = f"Obsidian_R{idx+1}"
        k1, k2 = ("x1", "x2") if idx % 2 == 0 else ("knob_m", "knob_n")
        ca = f"## {sl_h}\n[{dev}|M] 实测可控\n  {k1}=0.5[0..1]{d1}; {k2}=0.5[0..1]{d2}"
        cb = f"## {sl_h}\n[{dev}|M] 实测可控\n  {k1}=0.5[0..1]{d2}; {k2}=0.5[0..1]{d1}"
        u_msg = f"当前 LV2 音色链：\n```dsl\n{dev}({k1}=0.5, {k2}=0.5)\n```\n\n修改需求：{q}"
        msgs_a.append([{"role": "system", "content": SYSTEM_PROMPT_V12_TEMPLATE.format(card_bank=ca)}, {"role": "user", "content": u_msg}])
        msgs_b.append([{"role": "system", "content": SYSTEM_PROMPT_V12_TEMPLATE.format(card_bank=cb)}, {"role": "user", "content": u_msg}])
        meta_b.append({"dev": dev, "tgt_a": k1 if tgt_a == "a" else k2, "tgt_b": k2 if tgt_a == "a" else k1})

    out_a = _generate_batch(model, tokenizer, msgs_a, max_new_tokens=320, batch_size=12)
    out_b = _generate_batch(model, tokenizer, msgs_b, max_new_tokens=320, batch_size=12)
    a_ok = b_ok = both_swap = 0
    for m, ta, tb in zip(meta_b, out_a, out_b):
        ba, _ = sp_dsl.extract_board_from_text(ta, allow_json_fallback=False)
        bb, _ = sp_dsl.extract_board_from_text(tb, allow_json_fallback=False)
        def _pick(b, tk, ok_k):
            if not b or not b.get("blocks"):
                return False
            blk = next((x for x in b["blocks"] if x["plugin"] == m["dev"]), None)
            if not blk:
                return False
            ps = blk.get("params") or {}
            return float(ps.get(tk, 0.5)) > 0.55 and abs(float(ps.get(ok_k, 0.5)) - 0.5) <= 0.03
        ag, bg = _pick(ba, m["tgt_a"], m["tgt_b"]), _pick(bb, m["tgt_b"], m["tgt_a"])
        if ag: a_ok += 1
        if bg: b_ok += 1
        if ag and bg: both_swap += 1

    return {
        "cfr_dir_paired_pct": round(100.0 * both_dir / 30.0, 1),
        "dir_pos_acc_pct": round(100.0 * pos_ok / 30.0, 1),
        "dir_neg_acc_pct": round(100.0 * neg_ok / 30.0, 1),
        "cfr_swap_paired_pct": round(100.0 * both_swap / 30.0, 1),
        "swap_a_acc_pct": round(100.0 * a_ok / 30.0, 1),
        "swap_b_acc_pct": round(100.0 * b_ok / 30.0, 1),
    }


def eval_counterfactual_full121(model, tokenizer, cat: DenseCatalogV12) -> Dict[str, Any]:
    """20 paired Dir-Flip causal tests embedded inside a FULL 121-card anonymous catalog (~14k tokens)."""
    rng = random.Random(20268888)
    base_sys, hmap = cat.sample_shuffled_catalog(rng, mode="anon_full", namespace="test", max_k=8)
    # Pick 20 distinct devices with an explicit ↑ or ↓反 knob inside base_sys and flip that knob's polarity!
    knob_line_re = re.compile(r"^\[([^\]|]+)\|(?:M|S)\][^\n]*\n  ([^\n]+)$", re.M)
    cands: List[Tuple[str, str, str, float, float, float, str, str]] = []
    # Map short axis -> natural Chinese up/down request
    ax_q = {
        "饱和": ("失真/过载度再强一点，其余不动", True),
        "亮度": ("高频再亮一些，其余不动", True),
        "低频": ("低频再厚重一点，其余不动", True),
        "中频": ("中频再突出一些，其余不动", True),
        "湿润": ("混响再湿一点，其余不动", True),
        "尾音": ("混响尾音再长一点，其余不动", True),
        "调制": ("调制效果再明显一点，其余不动", True),
        "压实": ("压缩感再强一点，其余不动", True),
    }
    tok_re = re.compile(r"([A-Za-z0-9_.\-]+)=([\-0-9.]+)\[([\-0-9.]+)\.\.([\-0-9.]+)\]([^\s;!(]+?)(↑|↓反)")
    for m in knob_line_re.finditer(base_sys):
        dev = m.group(1).strip()
        kline = m.group(2)
        for km in tok_re.finditer(kline):
            ksym, dv_s, mn_s, mx_s, ax, pol = km.groups()
            if ax not in ax_q:
                continue
            try:
                dv, mn, mx = float(dv_s), float(mn_s), float(mx_s)
            except Exception:
                continue
            if mx - mn < 0.2:
                continue
            mid = round(mn + 0.5 * (mx - mn), 3)
            cands.append((dev, ksym, km.group(0), mid, mn, mx, ax, pol))
            break
        if len(cands) >= 20:
            break

    pos_sys = base_sys
    neg_sys = base_sys
    items = []
    for dev, ksym, orig_tok, mid, mn, mx, ax, orig_pol in cands:
        pos_tok = orig_tok[:-2] + "↑" if orig_pol == "↓反" else orig_tok
        neg_tok = orig_tok[:-1] + "↓反" if orig_pol == "↑" else orig_tok
        pos_sys = pos_sys.replace(orig_tok, pos_tok, 1)
        neg_sys = neg_sys.replace(orig_tok, neg_tok, 1)
        q, want_up = ax_q[ax]
        items.append({"dev": dev, "kn": ksym, "iv": mid, "q": q, "want_up": want_up})

    run_p = StaticPrefixGenerator(model, tokenizer, pos_sys)
    out_p = [
        run_p.generate_greedy(
            [{"role": "user", "content": f"当前 LV2 音色链：\n```dsl\n{it['dev']}({it['kn']}={it['iv']:g})\n```\n\n修改需求：{it['q']}"}],
            max_new_tokens=320,
        )[0]
        for it in items
    ]
    del run_p
    torch.cuda.empty_cache()

    run_n = StaticPrefixGenerator(model, tokenizer, neg_sys)
    out_n = [
        run_n.generate_greedy(
            [{"role": "user", "content": f"当前 LV2 音色链：\n```dsl\n{it['dev']}({it['kn']}={it['iv']:g})\n```\n\n修改需求：{it['q']}"}],
            max_new_tokens=320,
        )[0]
        for it in items
    ]
    del run_n
    torch.cuda.empty_cache()

    pos_ok = neg_ok = both_dir = 0
    for it, tp, tn in zip(items, out_p, out_n):
        bp, _ = sp_dsl.extract_board_from_text(tp, allow_json_fallback=False)
        bn, _ = sp_dsl.extract_board_from_text(tn, allow_json_fallback=False)
        def _d(b):
            if not b or not b.get("blocks"):
                return None
            blk = next((x for x in b["blocks"] if x["plugin"] == it["dev"]), None)
            if not blk or it["kn"] not in (blk.get("params") or {}):
                return None
            return float(blk["params"][it["kn"]]) - it["iv"]
        dp, dn = _d(bp), _d(bn)
        pg = (dp is not None) and ((dp > 1e-3) if it["want_up"] else (dp < -1e-3))
        ng = (dn is not None) and ((dn < -1e-3) if it["want_up"] else (dn > 1e-3))
        if pg: pos_ok += 1
        if ng: neg_ok += 1
        if pg and ng: both_dir += 1

    n = max(len(items), 1)
    return {
        "n": len(items),
        "cfr121_dir_paired_pct": round(100.0 * both_dir / n, 1),
        "dir121_pos_acc_pct": round(100.0 * pos_ok / n, 1),
        "dir121_neg_acc_pct": round(100.0 * neg_ok / n, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--card-dir", default=str(CARD_DIR_V25))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--st-n", type=int, default=100)
    ap.add_argument("--hammer-st-n", type=int, default=50)
    ap.add_argument("--skip-hammer", action="store_true")
    ap.add_argument("--catalog-v13", action="store_true", help="Use DenseCatalogV13 (with measured-LV2 top routing index)")
    ap.add_argument("--eval-dynamic-trie", action="store_true", help="Also run Dynamic Catalog-Conditioned Trie on H_anon_dev & H_anon_full")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    cat = DenseCatalogV13(args.card_dir) if args.catalog_v13 else DenseCatalogV12(args.card_dir)
    host = eng.LV2LinuxEngine(force_rebuild=False)
    bf_rows = _load_jsonl(V10_DIR / "test_v10_bugfix_probe.jsonl")
    st_rows = _load_jsonl(V8_DIR / "test_single_turn.jsonl")[: args.st_n]

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(args.device).eval()

    # Run ALL generation first while GPU holds only LLM, then free LLM & load CLAP!
    raw_runs: Dict[str, Dict[str, Any]] = {}
    canon_hmap = HammerAliasMap({nm: nm for nm in cat.canonical_names}, {}, mode="real")

    vocab_cache = SPDSLTrieIndex.build_vocab_cache(tok) if args.eval_dynamic_trie else None

    def _run_regime(
        tag: str,
        sys_p: str,
        hmap: HammerAliasMap,
        cur_st_rows: List[Dict[str, Any]],
        do_bad_cases: bool = False,
        use_dynamic_trie: bool = False,
    ):
        trie_idx = None
        trie_ms = 0.0
        if use_dynamic_trie:
            t_tr = time.perf_counter()
            trie_idx = SPDSLTrieIndex.from_catalog(tok, cat, hmap=hmap, constrain_params=True, vocab_cache=vocab_cache)
            trie_ms = round((time.perf_counter() - t_tr) * 1000.0, 1)
        print(f"\n=== [{tag}] Prefilling static Full-121 KV cache (dynamic_trie={use_dynamic_trie}, build={trie_ms}ms) ===", flush=True)
        runner = StaticPrefixGenerator(model, tok, sys_p)
        print(f"  prefix_tokens={runner.prefix_len} | kv_mb={runner.kv_mb:.1f} | cold_prefill={runner.cold_prefill_ms:.1f}ms", flush=True)
        ttfts, tps = [], []
        bf_preds = []
        for i, r in enumerate(bf_rows):
            msgs = _alias_non_sys_msgs(list(r["prompt"][1:]), hmap)
            txt, ttft, ts, _ = runner.generate_greedy(msgs, max_new_tokens=480, trie_index=trie_idx)
            bf_preds.append(txt)
            if i < 20:
                ttfts.append(ttft); tps.append(ts)
        st_preds = []
        for i, r in enumerate(cur_st_rows):
            txt, ttft, ts, _ = runner.generate_greedy([{"role": "user", "content": r["user_prompt"].strip()}], max_new_tokens=640, trie_index=trie_idx)
            st_preds.append(txt)
            if i < 20:
                ttfts.append(ttft); tps.append(ts)
        bc = eval_user_bad_cases_v12(runner) if do_bad_cases else None
        perf = {
            "prefix_tokens": runner.prefix_len,
            "kv_mb": round(runner.kv_mb, 1),
            "cold_prefill_ms": round(runner.cold_prefill_ms, 1),
            "cached_ttft_ms": round(float(np.mean(ttfts)), 1),
            "decode_tok_s": round(float(np.mean(tps)), 1),
            "dynamic_trie": use_dynamic_trie,
            "trie_build_ms": trie_ms,
        }
        del runner
        torch.cuda.empty_cache()
        raw_runs[tag] = {"perf": perf, "bf_preds": bf_preds, "st_preds": st_preds, "st_rows": cur_st_rows, "hmap": hmap, "bad_cases": bc}
        print(f"  [{tag} GEN DONE] perf={perf}", flush=True)

    _run_regime("R_canonical", cat.canonical_system_prompt(max_k=8), canon_hmap, st_rows, do_bad_cases=True)

    cf121_res = None
    if not args.skip_hammer:
        rng_ev = random.Random(20269999)
        sp_shuf, hm_shuf = cat.sample_shuffled_catalog(rng_ev, mode="real", namespace="test", max_k=8)
        _run_regime("H_shuffled_real", sp_shuf, hm_shuf, st_rows[: args.hammer_st_n])

        sp_hd, hm_hd = cat.sample_shuffled_catalog(rng_ev, mode="anon_dev", namespace="test", max_k=8)
        _run_regime("H_anon_dev", sp_hd, hm_hd, st_rows[: args.hammer_st_n], use_dynamic_trie=False)
        if args.eval_dynamic_trie:
            _run_regime("H_anon_dev_trie", sp_hd, hm_hd, st_rows[: args.hammer_st_n], use_dynamic_trie=True)

        sp_hf, hm_hf = cat.sample_shuffled_catalog(rng_ev, mode="anon_full", namespace="test", max_k=8)
        _run_regime("H_anon_full", sp_hf, hm_hf, st_rows[: args.hammer_st_n], use_dynamic_trie=False)
        if args.eval_dynamic_trie:
            _run_regime("H_anon_full_trie", sp_hf, hm_hf, st_rows[: args.hammer_st_n], use_dynamic_trie=True)

        print("\n=== [H_counterfactual] 30 Dir-Flip + 30 Knob-Swap ===", flush=True)
        cf_res = eval_counterfactual_v12(model, tok)
        print(f"  [H_counterfactual] {cf_res}", flush=True)

        print("\n=== [H_counterfactual_full121] 20 Full-121 Anon Dir-Flip ===", flush=True)
        cf121_res = eval_counterfactual_full121(model, tok, cat)
        print(f"  [H_counterfactual_full121] {cf121_res}", flush=True)
    else:
        cf_res = None

    del model
    torch.cuda.empty_cache()

    from transformers import ClapModel, ClapProcessor
    proc = ClapProcessor.from_pretrained(CLAP_DIR)
    clap_m = ClapModel.from_pretrained(CLAP_DIR).to(args.device).eval()

    out_report: Dict[str, Any] = {"model": args.model, "elapsed_s": 0.0}
    for tag, d in raw_runs.items():
        bf_sc = score_bugfix(bf_rows, d["bf_preds"], cat, d["hmap"])
        st_sc = score_st(d["st_rows"], d["st_preds"], cat, d["hmap"], host, clap_m, proc, args.device)
        out_report[tag] = {"perf": d["perf"], "bugfix_129": bf_sc, "st_openworld": st_sc}
        if d["bad_cases"] is not None:
            out_report[tag]["user_bad_cases"] = d["bad_cases"]
        print(
            f"\n[{tag}] BUGFIX={bf_sc['pass_pct']}% (parse={bf_sc['parse_pct']}% alias={bf_sc['alias_ok_pct']}% unt={bf_sc['untouched_pct']}% fk={bf_sc['fake_knob_cot']}) {bf_sc['by_bucket']}\n"
            f"[{tag}] ST-{st_sc['n']}: QC={st_sc['lv2_qc_pct']}% BadP={st_sc['bad_param_pct']}% dead={st_sc['dead_fx_pct']}% "
            f"m_amp={st_sc['multi_amp']} g_bass={st_sc['guitar_bass_amp']} Uniq={st_sc['uniq_plugins']} "
            f"MR={st_sc['mr_stft']} Mel={st_sc['mel_aw']} CLAP={st_sc['clap']} top5={st_sc['top5']}",
            flush=True,
        )

    if cf_res is not None:
        out_report["H_counterfactual"] = cf_res
    if cf121_res is not None:
        out_report["H_counterfactual_full121"] = cf121_res
    out_report["elapsed_s"] = round(time.time() - t0, 1)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDONE! Saved V12 report -> {out_p} in {out_report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
