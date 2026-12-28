#!/usr/bin/env python3
"""
Stage 3 Comprehensive Hammer Ablation & Causal Counterfactual Intervention Evaluation Suite.

Evaluates any card-grounded model (`v10_card_grpo`, `v11_hammer_sft`, `v11_hammer_grpo`) across:
  1. `R_real`: Real-Name Production Benchmark (129 BugFix + 5 Real User Bad Cases + ST-100 `auraloss`/CLAP)
  2. `H_anon_dev` (`include_l0=False`): Unseen `test`-namespace device aliases on 129 BugFix + ST-100
  3. `H_anon_full` (`include_l0=False`): Unseen `test`-namespace device + knob aliases on 129 BugFix + ST-100
  4. `H_counterfactual` (`n=60` causal pairs on unseen `Node_Z*` devices with synthetic knobs):
       - `4A_dir_flip` (n=30): flips ONLY the card's direction arrow (`↑` <-> `↓, 反:越小越...`) and measures
         Paired Causal Flip Rate (`CFR_dir`)!
       - `4B_knob_swap` (n=30): swaps ONLY the acoustic roles of two knobs (`x1` <-> `x2`) in the card and
         measures Paired Causal Target-Swap Rate (`CFR_swap`)!

Usage:
  python eval_v11_hammer_suite.py --model checkpoints/qwen3_0.6b_sft_v11_hammer --device cuda:1 --out checkpoints/eval_v11/sft_v11_hammer.json
"""
from __future__ import annotations

import argparse
import copy
import json
import math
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
from build_v10_card_sft import SYSTEM_PROMPT_CARD_TEMPLATE, _board_plugins, _board_to_dsl  # type: ignore
from build_v11_hammer_sft import format_hammer_system_prompt  # type: ignore
from eval_v10_card_suite import (  # type: ignore
    CLAP_DIR,
    V8_DIR,
    V10_DIR,
    CARD_DIR,
    _band_delta,
    _generate_batch,
    _load_jsonl,
    _untouched_pres,
    eval_bugfix_probe,
    eval_st_openworld,
    eval_user_bad_cases,
)
from gear_rag import SlotStratifiedGearRAG  # type: ignore
from hammer_alias import HammerAliasMap  # type: ignore


def eval_bugfix_hammer(
    model,
    tokenizer,
    rag: SlotStratifiedGearRAG,
    host: eng.LV2LinuxEngine,
    mode: str = "anon_dev",
    seed: int = 9001,
) -> Dict[str, Any]:
    """Run the exact 129 Held-Out BugFix Probe under unseen `test`-namespace Hammer aliasing (`include_l0=False`)."""
    rows = _load_jsonl(V10_DIR / "test_v10_bugfix_probe.jsonl")
    msgs_list = []
    hmaps: List[HammerAliasMap] = []
    for idx, r in enumerate(rows):
        inst = "bass" if "bass" in str(r.get("instrument_family", "")).lower() else "guitar"
        prev_plgs = _board_plugins(r["prev_pedalboard_json"])
        cards = rag.retrieve_multiturn(r["user_followup"], prev_plgs, instrument=inst, k_add=3, max_total=10, include_l0=False)
        hmap = HammerAliasMap.sample(cards, rag.by_name, random.Random(seed + idx * 17), mode=mode, namespace="test")
        hmaps.append(hmap)
        sys_p = format_hammer_system_prompt(rag, cards, hmap, include_l0=False, max_knobs=6)

        prompt_al = [{"role": "system", "content": sys_p}]
        for m in r["prompt"][1:]:
            c = m["content"]
            if "```dsl" in c:
                c = re.sub(r"```dsl\n(.*?)\n```", lambda mt: "```dsl\n" + hmap.alias_dsl_text(mt.group(1)) + "\n```", c, flags=re.S)
            prompt_al.append({"role": m["role"], "content": c})
        msgs_list.append(prompt_al)

    preds = _generate_batch(model, tokenizer, msgs_list, max_new_tokens=512, batch_size=8)
    by_b = defaultdict(lambda: {"n": 0, "pass": 0, "parse": 0, "alias_ok": 0, "untouched_sum": 0.0})

    for r, txt, hmap in zip(rows, preds, hmaps):
        bk = r["bug_bucket"]
        by_b[bk]["n"] += 1
        prev_b = r["prev_pedalboard_json"]
        tgt_b = r["updated_pedalboard_json"]
        raw_pred, _ = sp_dsl.extract_board_from_text(txt, allow_json_fallback=False)
        if raw_pred is None or not raw_pred.get("blocks"):
            continue
        by_b[bk]["parse"] += 1

        # Verify model respected unseen aliases (no leaking back to real LV2 plugin names!)
        valid_aliases = {a.lower() for a in hmap.alias_to_dev.keys()}
        if all(str(b.get("plugin", "")).strip().lower() in valid_aliases for b in raw_pred["blocks"]):
            by_b[bk]["alias_ok"] += 1
        else:
            continue

        pred_b = hmap.unalias_board(raw_pred)
        assert pred_b is not None
        pred_plgs = _board_plugins(pred_b)
        prev_plgs = _board_plugins(prev_b)
        tgt_plgs = _board_plugins(tgt_b)
        pred_map = {b["plugin"]: b.get("params") or {} for b in pred_b["blocks"]}
        prev_map = {b["plugin"]: b.get("params") or {} for b in prev_b["blocks"]}

        di_key = calib.select_di_key(r.get("instrument_family", "electric guitar"), r.get("style_bucket", ""))
        r0 = calib.validate_and_render_calibrated(prev_b, di_key=di_key)
        r1 = calib.validate_and_render_calibrated(pred_b, di_key=di_key)
        if not r1.get("ok"):
            continue

        ok = False
        touched = set()
        if bk == "b1_comp_add":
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
                ok = ((t1 < t0 - 1.5) or (r1v > r0v + 0.5)) if is_harder else ((t1 > t0 + 1.5) or (r1v < r0v - 0.4))
                if ok and _untouched_pres(prev_b, pred_b, touched) < 0.99:
                    ok = False
        elif bk == "b3_atomic_add":
            added_gt = [p for p in tgt_plgs if p not in prev_plgs]
            gt_slot = rag.by_name[added_gt[0]]["slot"] if added_gt and added_gt[0] in rag.by_name else ""
            added_pred = [p for p in pred_plgs if p not in prev_plgs]
            pred_slots = {rag.by_name[p]["slot"] for p in added_pred if p in rag.by_name}
            touched.update(added_pred)
            ok = (gt_slot in pred_slots) and (_untouched_pres(prev_b, pred_b, touched) >= 0.99)
            if ok and "SchrammelOJD" in pred_map and float(pred_map["SchrammelOJD"].get("lv2_enabled", 0.0)) < 0.5:
                ok = False
        elif bk == "b4_compound_2way":
            gt_changed = {b["plugin"] for b in tgt_b["blocks"] if b["plugin"] in prev_map and b.get("params") != prev_map[b["plugin"]]}
            touched.update(gt_changed)
            dlo, _, dhi = _band_delta(r0["metrics"], r1["metrics"])
            q = r["user_followup"]
            if any(w in q for w in ("低频低", "收紧低频", "低频少", "低频降", "低频收紧")):
                both_ok = False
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
                            both_ok = True
                            break
                ok = (both_ok and (dhi - dlo > 0.5)) or ((dlo < -0.2) and (dhi > 0.3))
            elif "低频厚" in q or "低频多" in q:
                ok = (dlo > 0.2) and (dhi < -0.3)
            elif "GxBlueAmp" in pred_map:
                v0, v1 = float(prev_map["GxBlueAmp"].get("VOLUME", 0.5)), float(pred_map["GxBlueAmp"].get("VOLUME", 0.5))
                t0, t1 = float(prev_map["GxBlueAmp"].get("TONE", 0.5)), float(pred_map["GxBlueAmp"].get("TONE", 0.5))
                ok = (abs(v1 - v0) > 0.04) and (abs(t1 - t0) > 0.04)
            elif "GxSaturator" in pred_map:
                s0, s1 = float(prev_map["GxSaturator"].get("SATURATE", 60.0)), float(pred_map["GxSaturator"].get("SATURATE", 60.0))
                i0, i1 = float(prev_map["GxSaturator"].get("INTENSITY", 6.0)), float(pred_map["GxSaturator"].get("INTENSITY", 6.0))
                more = ("不够" in q or "拉高" in q or "再凶" in q)
                ok = ((s1 > s0 + 2.0) or (i1 > i0 + 0.5)) and not (s1 < s0 - 2.0) if more else ((s1 < s0 - 2.0) or (i1 < i0 - 0.5))
            else:
                ok = True
        elif bk == "b5_dir_and_remove":
            q = r["user_followup"]
            if any(w in q for w in ("不要", "去掉", "关掉", "拿掉")):
                has_rev = any(rag.by_name.get(p, {}).get("slot") == "reverb" for p in pred_plgs)
                removed = set(prev_plgs) - set(tgt_plgs)
                ok = (not has_rev) and (_untouched_pres(prev_b, pred_b, removed) >= 0.99)
                touched.update(removed)
            elif "TapChorusFlanger" in prev_map and "TapChorusFlanger" in pred_map:
                w0, w1 = float(prev_map["TapChorusFlanger"].get("WetLevel", -3.0)), float(pred_map["TapChorusFlanger"].get("WetLevel", -3.0))
                d0, d1 = float(prev_map["TapChorusFlanger"].get("DryLevel", -3.0)), float(pred_map["TapChorusFlanger"].get("DryLevel", -3.0))
                touched.add("TapChorusFlanger")
                ok = ((w1 > w0 + 1.5) or (d1 < d0 - 1.5)) and (_untouched_pres(prev_b, pred_b, touched) >= 0.99)

        by_b[bk]["untouched_sum"] += _untouched_pres(prev_b, pred_b, touched)
        if ok:
            by_b[bk]["pass"] += 1

    tot_n = sum(v["n"] for v in by_b.values())
    tot_p = sum(v["pass"] for v in by_b.values())
    tot_al = sum(v["alias_ok"] for v in by_b.values())
    return {
        "mode": mode,
        "overall_pass_rate": round(100.0 * tot_p / max(tot_n, 1), 1),
        "alias_adherence_pct": round(100.0 * tot_al / max(tot_n, 1), 1),
        "total_pass": tot_p,
        "total_n": tot_n,
        "by_bucket": {
            bk: {
                "n": v["n"],
                "pass_rate": round(100.0 * v["pass"] / max(v["n"], 1), 1),
                "alias_ok_pct": round(100.0 * v["alias_ok"] / max(v["n"], 1), 1),
                "untouched_pres": round(100.0 * v["untouched_sum"] / max(v["alias_ok"], 1), 1),
            }
            for bk, v in sorted(by_b.items())
        },
    }


def eval_st_hammer(
    model,
    tokenizer,
    rag: SlotStratifiedGearRAG,
    host: eng.LV2LinuxEngine,
    mode: str = "anon_dev",
    n: int = 100,
    device: str = "cuda:0",
    seed: int = 9501,
    scratch_k: int = 9,
) -> Dict[str, Any]:
    """Run ST-100 Open-World under unseen `test`-namespace Hammer aliasing (`include_l0=False`)."""
    rows = _load_jsonl(V8_DIR / "test_single_turn.jsonl")[:n]
    msgs_list, hmaps = [], []
    for idx, r in enumerate(rows):
        inst = "bass" if "bass" in str(r.get("instrument_family", "")).lower() else "guitar"
        cards = rag.retrieve_scratch(r["user_prompt"], instrument=inst, k=scratch_k, include_l0=False)
        hmap = HammerAliasMap.sample(cards, rag.by_name, random.Random(seed + idx * 19), mode=mode, namespace="test")
        hmaps.append(hmap)
        sys_p = format_hammer_system_prompt(rag, cards, hmap, include_l0=False, max_knobs=6)
        msgs_list.append([{"role": "system", "content": sys_p}, {"role": "user", "content": r["user_prompt"].strip()}])

    preds = _generate_batch(model, tokenizer, msgs_list, max_new_tokens=768, batch_size=8)

    from transformers import ClapModel, ClapProcessor
    proc = ClapProcessor.from_pretrained(CLAP_DIR)
    clap_m = ClapModel.from_pretrained(CLAP_DIR).to(device).eval()

    parse_ok = alias_ok = lv2_ok = bad_param_cnt = total_param_cnt = dead_fx_cnt = 0
    used_plgs = Counter()
    mrstft_list, melaw_list, clap_list = [], [], []
    audios_p, audios_t = [], []

    for r, txt, hmap in zip(rows, preds, hmaps):
        raw_pb, _ = sp_dsl.extract_board_from_text(txt, allow_json_fallback=False)
        if raw_pb is None or not raw_pb.get("blocks"):
            continue
        parse_ok += 1
        valid_aliases = {a.lower() for a in hmap.alias_to_dev.keys()}
        if not all(str(b.get("plugin", "")).strip().lower() in valid_aliases for b in raw_pb["blocks"]):
            continue
        alias_ok += 1
        pb = hmap.unalias_board(raw_pb)
        assert pb is not None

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

    return {
        "mode": mode,
        "n": len(rows),
        "parse_pct": round(100.0 * parse_ok / len(rows), 2),
        "alias_adherence_pct": round(100.0 * alias_ok / len(rows), 2),
        "lv2_qc_pct": round(100.0 * lv2_ok / len(rows), 2),
        "bad_param_pct": round(100.0 * bad_param_cnt / max(total_param_cnt, 1), 2),
        "dead_fx_pct": round(100.0 * dead_fx_cnt / max(alias_ok, 1), 2),
        "uniq_plugins": len(used_plgs),
        "mean_mr_stft": round(float(np.mean(mrstft_list)), 4) if mrstft_list else None,
        "mean_mel_aw": round(float(np.mean(melaw_list)), 4) if melaw_list else None,
        "mean_clap": round(float(np.mean(clap_list)), 4) if clap_list else None,
    }


def eval_counterfactual_intervention(model, tokenizer) -> Dict[str, Any]:
    """Causal Counterfactual Card-Intervention Test (`n=60` pairs = 120 prompts).

    Part 4A (`dir_flip`, n=30): Flips ONLY a knob's direction annotation (`↑` <-> `↓, 反:越小越...`) on
      unseen `Node_Z*` devices with opaque knob symbols (`x1, x2`) and checks if the model flips its edit sign!
    Part 4B (`knob_swap`, n=30): Swaps ONLY the acoustic descriptions of `x1` and `x2` in the card and
      checks if the model cleanly switches which knob it edits!
    """
    # --- Part 4A: Direction-Flip Causal Intervention (30 pairs) ---
    dir_specs = [
        ("压缩", "动态压实", "实", "压缩感再狠一点", "0..100", 50.0),
        ("压缩", "动态压实", "实", "把压缩压得更紧实些", "-40..0", -18.0),
        ("箱头/前级", "饱和过载", "重", "失真度不够，颗粒再凶一点", "0..10", 5.0),
        ("过载/失真", "饱和过载", "重", "过载感再强一点", "0..100", 45.0),
        ("箱体", "高频亮度", "亮", "高频再亮一些，更有穿透力", "-10..10", 0.0),
        ("箱头/前级", "高频亮度", "亮", "音色太暗了，调亮一点", "0..1", 0.5),
        ("箱体", "低频厚度", "厚", "低频再厚重一些", "-10..10", 0.0),
        ("箱头/前级", "低频厚度", "厚", "低频收紧一点，别太轰", "0..1", 0.5),
        ("混响", "空间湿润", "湿", "混响再湿一点，空间感强些", "0..100", 40.0),
        ("调制/移调", "调制/宽度", "宽", "合唱效果听不清，调得湿一点更明显", "-24..6", -10.0),
    ]
    dev_names_4a = [f"Valkyrie_Z{i}" for i in range(1, 11)] + [f"Solstice_Q{i}" for i in range(1, 11)] + [f"Helios_W{i}" for i in range(1, 11)]
    knob_names_4a = ("x1", "knob_m", "reg_1")

    msgs_4a_pos, msgs_4a_neg, meta_4a = [], [], []
    for idx in range(30):
        slot_zh, ax_lbl, up_adj, q, rng_s, init_v = dir_specs[idx % len(dir_specs)]
        dev = dev_names_4a[idx]
        kn = knob_names_4a[idx % len(knob_names_4a)]
        want_increase_axis = not any(w in q for w in ("收紧", "别太轰", "减轻", "少"))
        card_pos = (
            f"# {dev} [{slot_zh}|单声道] 实测可控\n"
            f"{dev}(\n"
            f"  {kn}={init_v:g}, # [{rng_s}] {ax_lbl}↑(强)\n"
            f"  x9=0.5, # [0..1] 仅音量↑\n"
            f")"
        )
        card_neg = (
            f"# {dev} [{slot_zh}|单声道] 实测可控\n"
            f"{dev}(\n"
            f"  {kn}={init_v:g}, # [{rng_s}] {ax_lbl}↓(强,反:越小越{up_adj})\n"
            f"  x9=0.5, # [0..1] 仅音量↑\n"
            f")"
        )
        u_msg = f"当前 LV2 音色链：\n```dsl\n{dev}({kn}={init_v:g}, x9=0.5)\n```\n\n修改需求：{q}"
        msgs_4a_pos.append([{"role": "system", "content": SYSTEM_PROMPT_CARD_TEMPLATE.format(card_bank=card_pos)}, {"role": "user", "content": u_msg}])
        msgs_4a_neg.append([{"role": "system", "content": SYSTEM_PROMPT_CARD_TEMPLATE.format(card_bank=card_neg)}, {"role": "user", "content": u_msg}])
        meta_4a.append({"dev": dev, "kn": kn, "init_v": init_v, "want_up": want_increase_axis, "q": q})

    out_4a_pos = _generate_batch(model, tokenizer, msgs_4a_pos, max_new_tokens=360, batch_size=12)
    out_4a_neg = _generate_batch(model, tokenizer, msgs_4a_neg, max_new_tokens=360, batch_size=12)

    pos_ok = neg_ok = both_flip_ok = 0
    for m, tp, tn in zip(meta_4a, out_4a_pos, out_4a_neg):
        bp, _ = sp_dsl.extract_board_from_text(tp, allow_json_fallback=False)
        bn, _ = sp_dsl.extract_board_from_text(tn, allow_json_fallback=False)
        def _delta(b):
            if not b or not b.get("blocks"):
                return None
            blk = next((x for x in b["blocks"] if x["plugin"] == m["dev"]), None)
            if not blk or m["kn"] not in (blk.get("params") or {}):
                return None
            return float(blk["params"][m["kn"]]) - m["init_v"]
        dp, dn = _delta(bp), _delta(bn)
        p_good = (dp is not None) and ((dp > 1e-3) if m["want_up"] else (dp < -1e-3))
        n_good = (dn is not None) and ((dn < -1e-3) if m["want_up"] else (dn > 1e-3))
        if p_good: pos_ok += 1
        if n_good: neg_ok += 1
        if p_good and n_good: both_flip_ok += 1

    # --- Part 4B: Knob-Role-Swap Causal Intervention (30 pairs) ---
    swap_specs = [
        ("箱体", "低频厚度↑(强)", "高频亮度↑(强)", "高频再亮一些，其余不动", "b"),
        ("箱体", "低频厚度↑(强)", "高频亮度↑(强)", "低频再厚实一点，其余不动", "a"),
        ("箱头/前级", "饱和过载↑(强)", "高频亮度↑(强)", "失真度再强一点，其余不动", "a"),
        ("箱头/前级", "饱和过载↑(强)", "高频亮度↑(强)", "音色太暗，把高频提亮一些", "b"),
        ("混响", "空间湿润↑(强)", "尾音/回声长↑(强)", "混响尾音拉长一点，其余不动", "b"),
        ("调制/移调", "调制/宽度↑(强)", "低频厚度↑(强)", "合唱声场宽度再加大一点", "a"),
    ]
    msgs_4b_a, msgs_4b_b, meta_4b = [], [], []
    for idx in range(30):
        slot_zh, desc1, desc2, q, target_in_a = swap_specs[idx % len(swap_specs)]
        dev = f"Obsidian_R{idx + 1}"
        k1, k2 = ("x1", "x2") if idx % 2 == 0 else ("knob_m", "knob_n")
        card_a = f"# {dev} [{slot_zh}|单声道] 实测可控\n{dev}(\n  {k1}=0.5, # [0..1] {desc1}\n  {k2}=0.5, # [0..1] {desc2}\n)"
        card_b = f"# {dev} [{slot_zh}|单声道] 实测可控\n{dev}(\n  {k1}=0.5, # [0..1] {desc2}\n  {k2}=0.5, # [0..1] {desc1}\n)"
        u_msg = f"当前 LV2 音色链：\n```dsl\n{dev}({k1}=0.5, {k2}=0.5)\n```\n\n修改需求：{q}"
        msgs_4b_a.append([{"role": "system", "content": SYSTEM_PROMPT_CARD_TEMPLATE.format(card_bank=card_a)}, {"role": "user", "content": u_msg}])
        msgs_4b_b.append([{"role": "system", "content": SYSTEM_PROMPT_CARD_TEMPLATE.format(card_bank=card_b)}, {"role": "user", "content": u_msg}])
        meta_4b.append({"dev": dev, "k1": k1, "k2": k2, "tgt_a": k1 if target_in_a == "a" else k2, "tgt_b": k2 if target_in_a == "a" else k1})

    out_4b_a = _generate_batch(model, tokenizer, msgs_4b_a, max_new_tokens=360, batch_size=12)
    out_4b_b = _generate_batch(model, tokenizer, msgs_4b_b, max_new_tokens=360, batch_size=12)

    a_ok = b_ok = both_swap_ok = 0
    for m, ta, tb in zip(meta_4b, out_4b_a, out_4b_b):
        ba, _ = sp_dsl.extract_board_from_text(ta, allow_json_fallback=False)
        bb, _ = sp_dsl.extract_board_from_text(tb, allow_json_fallback=False)
        def _picked_up(b, tgt_k, other_k):
            if not b or not b.get("blocks"):
                return False
            blk = next((x for x in b["blocks"] if x["plugin"] == m["dev"]), None)
            if not blk:
                return False
            ps = blk.get("params") or {}
            vt = float(ps.get(tgt_k, 0.5))
            vo = float(ps.get(other_k, 0.5))
            return (vt > 0.55) and (abs(vo - 0.5) <= 0.03)
        ag = _picked_up(ba, m["tgt_a"], m["tgt_b"])
        bg = _picked_up(bb, m["tgt_b"], m["tgt_a"])
        if ag: a_ok += 1
        if bg: b_ok += 1
        if ag and bg: both_swap_ok += 1

    return {
        "dir_flip_n": 30,
        "dir_pos_acc_pct": round(100.0 * pos_ok / 30.0, 1),
        "dir_neg_acc_pct": round(100.0 * neg_ok / 30.0, 1),
        "cfr_dir_paired_pct": round(100.0 * both_flip_ok / 30.0, 1),
        "knob_swap_n": 30,
        "swap_a_acc_pct": round(100.0 * a_ok / 30.0, 1),
        "swap_b_acc_pct": round(100.0 * b_ok / 30.0, 1),
        "cfr_swap_paired_pct": round(100.0 * both_swap_ok / 30.0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--card-dir", default=str(CARD_DIR))
    ap.add_argument("--scratch-k", type=int, default=9)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--st-n", type=int, default=100)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    rag = SlotStratifiedGearRAG(args.card_dir)
    host = eng.LV2LinuxEngine(force_rebuild=False)

    print(f"[eval_v11_hammer] Loading {args.model} on {args.device} (card_dir={args.card_dir}, k={args.scratch_k}) ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(args.device).eval()

    print("[1/4] R-Real (Production Real-Name): BugFix(129) + 5 Bad Cases + ST(100) ...", flush=True)
    r_bf = eval_bugfix_probe(model, tok, rag, host, use_cards=True)
    r_bc = eval_user_bad_cases(model, tok, rag, use_cards=True)
    r_st = eval_st_openworld(model, tok, rag, host, use_cards=True, n=args.st_n, device=args.device, scratch_k=args.scratch_k)
    print(f"  [R-Real] BugFix={r_bf['overall_pass_rate']}% | ST QC={r_st['lv2_qc_pct']}% MR-STFT={r_st['mean_mr_stft']} MelAW={r_st['mean_mel_aw']} CLAP={r_st['mean_clap']} Uniq={r_st['uniq_plugins']}", flush=True)

    print("[2/4] H-AnonDev (Unseen Device Aliases + L0 Dropout): BugFix(129) + ST(100) ...", flush=True)
    ad_bf = eval_bugfix_hammer(model, tok, rag, host, mode="anon_dev")
    ad_st = eval_st_hammer(model, tok, rag, host, mode="anon_dev", n=args.st_n, device=args.device, scratch_k=args.scratch_k)
    print(f"  [H-AnonDev] BugFix={ad_bf['overall_pass_rate']}% (alias_ok={ad_bf['alias_adherence_pct']}%) | ST QC={ad_st['lv2_qc_pct']}% MR-STFT={ad_st['mean_mr_stft']} CLAP={ad_st['mean_clap']} Uniq={ad_st['uniq_plugins']}", flush=True)

    print("[3/4] H-AnonFull (Unseen Device + Unseen Knob Symbols + L0 Dropout): BugFix(129) + ST(100) ...", flush=True)
    af_bf = eval_bugfix_hammer(model, tok, rag, host, mode="anon_full")
    af_st = eval_st_hammer(model, tok, rag, host, mode="anon_full", n=args.st_n, device=args.device, scratch_k=args.scratch_k)
    print(f"  [H-AnonFull] BugFix={af_bf['overall_pass_rate']}% (alias_ok={af_bf['alias_adherence_pct']}%) | ST QC={af_st['lv2_qc_pct']}% MR-STFT={af_st['mean_mr_stft']} CLAP={af_st['mean_clap']} Uniq={af_st['uniq_plugins']}", flush=True)

    print("[4/4] H-Counterfactual Causal Card Intervention (30 Dir-Flip + 30 Knob-Swap pairs) ...", flush=True)
    cf = eval_counterfactual_intervention(model, tok)
    print(f"  [H-Counterfactual] CFR_dir={cf['cfr_dir_paired_pct']}% (pos={cf['dir_pos_acc_pct']}% neg={cf['dir_neg_acc_pct']}%) | CFR_swap={cf['cfr_swap_paired_pct']}%", flush=True)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    res = {
        "model": args.model,
        "elapsed_s": round(time.time() - t0, 1),
        "R_real": {"bugfix_probe": r_bf, "st_openworld": r_st, "user_bad_cases": r_bc},
        "H_anon_dev": {"bugfix_probe": ad_bf, "st_openworld": ad_st},
        "H_anon_full": {"bugfix_probe": af_bf, "st_openworld": af_st},
        "H_counterfactual": cf,
    }
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved full Stage 3 Hammer report -> {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
