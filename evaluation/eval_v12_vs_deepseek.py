#!/usr/bin/env python3
"""Head-to-Head Evaluation: PedaLM V12 GRPO (0.6B) vs DeepSeek V4.1 Flash (Pure-Text Frontier LLM).

Uses the EXACT SAME Full-121 `Dense-V12` (`Card-Psycho v2.5`) acoustic card catalog for both models
(with a tiny 3-line SP-DSL syntax reminder appended for zero-shot DeepSeek so formatting is 100% fair).

Evaluates across 4 benchmarks:
  1. `ST-16`: Exact 16 held-out single-turn prompts (paired with V12, V11, Astra 6.3) + bidirectional Astra blind-ear judge!
  2. `MT-20`: Exact 20 held-out multi-turn edit prompts (paired with V12, V11, Astra 6.3) + bidirectional Astra blind-ear judge!
  3. `BugFix-30`: Stratified 30-item Held-Out BugFix Probe (5 per bucket across all 6 buckets).
  4. `5 Real User Bad Cases`: SS1-SS4 + autoregressive 7-Turn Funk Strat replay.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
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
from dense_catalog_v12 import DenseCatalogV12  # type: ignore
from eval_astra_mt20_fair_and_judge import (  # type: ignore
    ASTRA_MODEL,
    CONN_PATH as ASTRA_CONN_PATH,
    call_astra_pairwise_judge,
    make_blind_3seg_strip_mp3,
)
from eval_v10_card_suite import CLAP_DIR, V8_DIR, V10_DIR, _load_jsonl  # type: ignore
from eval_v12_blind_ear_judge import (  # type: ignore
    ASTRA_MT20_CKPT,
    ASTRA_ST16_CKPT,
    CARD_DIR_V25,
    V12_MODEL,
    _aggregate_matchup,
    _bad_param_ratio,
    call_astra_st_pairwise_judge,
)
from eval_v12_full121_suite import BASS_ONLY_AMPS, score_bugfix  # type: ignore
from hammer_alias import HammerAliasMap  # type: ignore
from shared_prefix_qwen3 import StaticPrefixGenerator  # type: ignore

DS_CONN_PATH = ROOT / ".deepseek_channel_conn.json"
DS_MODEL = "deepseek-v4.1-flash"

DS_SYNTAX_ADDON = (
    "\n\nSP-DSL 语法格式要求：请将最终效果器链放在 ```dsl ... ``` 代码块内，每行一个按信号流从前到后串联的效果器块，"
    "格式为 `插件名(旋钮1=数值, 旋钮2=数值)`（无改动参数可写 `插件名()`），严禁使用 JSON、注释或箭头连接符。示例：\n"
    "```dsl\nPluginA(knob1=-16, knob2=3.0)\nPluginB(GAIN=0.5, TREBLE=0.65)\nPluginC()\n```"
)


def call_deepseek(
    conn: Dict[str, str],
    sys_prompt: str,
    non_sys_msgs: List[Dict[str, str]],
    max_tokens: int = 4096,
) -> Dict[str, Any]:
    url = conn["url"].rstrip("/") + "/v1/chat/completions"
    key = conn["key"]
    payload = {
        "model": DS_MODEL,
        "messages": [{"role": "system", "content": sys_prompt}] + non_sys_msgs,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    t0 = time.time()
    last_err = ""
    for attempt in range(8):
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "User-Agent": "curl/8.0",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=240) as r:
                data = json.loads(r.read().decode("utf-8"))
            msg = data["choices"][0]["message"]
            content = (msg.get("content") or "").strip()
            reasoning = (msg.get("reasoning_content") or "").strip()
            return {
                "ok": True,
                "content": content,
                "reasoning": reasoning,
                "full_text": f"<think>\n{reasoning}\n</think>\n{content}" if reasoning else content,
                "usage": data.get("usage") or {},
                "elapsed_s": round(time.time() - t0, 2),
            }
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:260]
            last_err = f"HTTP {e.code}: {body}"
            if e.code in (429, 500, 502, 503, 504) and attempt < 7:
                time.sleep(min(25.0, 2.5 * (1.5 ** min(attempt, 5))))
                continue
            break
        except Exception as e:
            last_err = repr(e)
            if attempt < 7:
                time.sleep(min(15.0, 2.0 * (attempt + 1)))
                continue
            break
    return {"ok": False, "error": last_err, "content": "", "reasoning": "", "full_text": "", "elapsed_s": round(time.time() - t0, 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--ds-workers", type=int, default=8)
    ap.add_argument("--judge-workers", type=int, default=6)
    ap.add_argument("--out-dir", default=str(ROOT / "checkpoints/eval_v12/vs_deepseek"))
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    strips_dir = out_dir / "strips"
    strips_dir.mkdir(parents=True, exist_ok=True)

    ds_conn = json.loads(DS_CONN_PATH.read_text(encoding="utf-8"))
    astra_conn = json.loads(ASTRA_CONN_PATH.read_text(encoding="utf-8"))

    cat = DenseCatalogV12(CARD_DIR_V25)
    canon_sys = cat.canonical_system_prompt(max_k=8)
    ds_sys = canon_sys + DS_SYNTAX_ADDON
    canon_hmap = HammerAliasMap({nm: nm for nm in cat.canonical_names}, {}, mode="real")

    v8_st = {r["sample_id"]: r for r in _load_jsonl(V8_DIR / "test_single_turn.jsonl")}
    v8_mt = {r["pair_id"]: r for r in _load_jsonl(V8_DIR / "test_multi_turn.jsonl")}
    astra_st16 = [r for r in _load_jsonl(ASTRA_ST16_CKPT) if r.get("task") == "single_turn"]
    astra_mt20 = _load_jsonl(ASTRA_MT20_CKPT)

    # Stratified BugFix-30 (first 5 rows per bucket -> deterministic & balanced across all 6 buckets!)
    bf_all = _load_jsonl(V10_DIR / "test_v10_bugfix_probe.jsonl")
    bf_by_b: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in bf_all:
        bf_by_b[r["bug_bucket"]].append(r)
    bf30 = [r for bk in sorted(bf_by_b.keys()) for r in bf_by_b[bk][:5]]

    st_items = []
    for r in astra_st16:
        src = v8_st[r["id"]]
        dk = calib.select_di_key(src.get("instrument_family", "electric guitar"), src.get("style_bucket", ""))
        st_items.append({
            "id": r["id"],
            "instrument_family": src.get("instrument_family", "electric guitar"),
            "style_bucket": src.get("style_bucket", ""),
            "di_key": dk,
            "user_prompt": src["user_prompt"].strip(),
            "gt_board": src["target_pedalboard_json"],
        })

    mt_items = []
    for r in astra_mt20:
        src = v8_mt[r["pair_id"]]
        dk = r.get("di_key") or calib.select_di_key(src.get("instrument_family", "electric guitar"), src.get("style_bucket", ""))
        prev_dsl = sp_dsl.board_json_to_sp_dsl(src["prev_pedalboard_json"], omit_defaults=True)
        mt_items.append({
            "id": r["pair_id"],
            "edit_tier": src.get("edit_tier", ""),
            "instrument_family": src.get("instrument_family", "electric guitar"),
            "style_bucket": src.get("style_bucket", ""),
            "di_key": dk,
            "user_followup": src["user_followup"].strip(),
            "prev_board": src["prev_pedalboard_json"],
            "prev_dsl": prev_dsl,
            "gt_board": src["updated_pedalboard_json"],
        })

    print(f"[1/4] Loaded ST-16 ({len(st_items)}), MT-20 ({len(mt_items)}), BugFix-30 ({len(bf30)}), 5 Bad Cases", flush=True)

    # === [2/4] Run DeepSeek V4.1 Flash (parallel) & V12 GRPO (GPU 0) ===
    print(f"[2/4] Calling {DS_MODEL} (workers={args.ds_workers}) on ST-16 + MT-20 + BugFix-30 + 5 Bad Cases ...", flush=True)
    t_ds = time.time()

    ds_jobs: List[Tuple[str, int, List[Dict[str, str]]]] = []
    for i, it in enumerate(st_items):
        ds_jobs.append(("st", i, [{"role": "user", "content": it["user_prompt"]}]))
    for i, it in enumerate(mt_items):
        u_msg = f"当前 LV2 音色链：\n```dsl\n{it['prev_dsl']}\n```\n\n修改需求：{it['user_followup']}"
        ds_jobs.append(("mt", i, [{"role": "user", "content": u_msg}]))
    for i, r in enumerate(bf30):
        ds_jobs.append(("bf", i, list(r["prompt"][1:])))

    bc_cases = [
        ("SS1_no_reverb", "GxPlexi(TREBLE=0.728, MASTER=0.487)\nGxSaturator(INTENSITY=6, SATURATE=50)\nGxUltraCab(MIDS=0.5, TOP=0.5)\ndm-Reverb(mix=40, decay=70)", "不要混响"),
        ("SS2_blueamp_gain_down_bright_up", "InvadaCompMono(threshold=-14, ratio=2.5, gain=2)\nGxBlueAmp(VOLUME=0.65, TONE=0.45, MASTER=0.5)\nGxCabAC30(CBass=0, CTreble=0)\nTapChorusFlanger(WetLevel=-6, Depth=50)", "目前有点失真感，把gain拉低，然后高频再突出一些"),
        ("SS3_saturator_more_dist", "GxSaturator(INTENSITY=8.0, SATURATE=40.0)", "失真度不够"),
        ("SS4_chorus_wetter", "GxBlueAmp(VOLUME=0.58, TONE=0.48)\nGxUltraCab(MIDS=0.621, PUNCH=0.397)\nTapChorusFlanger(WetLevel=-25.24, Depth=88.0)\nDragonflyRoom(dry_level=89.367, late_level=24.557, decay=0.578)", "合唱有点听不清，调的湿一点"),
    ]
    for i, (nm, pdsl, q) in enumerate(bc_cases):
        ds_jobs.append(("bc", i, [{"role": "user", "content": f"当前 LV2 音色链：\n```dsl\n{pdsl}\n```\n\n修改需求：{q}"}]))

    def _run_ds(job):
        kind, idx, msgs = job
        return kind, idx, call_deepseek(ds_conn, ds_sys, msgs, max_tokens=4096)

    with ThreadPoolExecutor(max_workers=args.ds_workers) as pool:
        ds_outs = list(pool.map(_run_ds, ds_jobs))

    ds_bf_preds = [""] * len(bf30)
    ds_bc_res: Dict[str, Any] = {}
    ds_latencies: List[float] = []
    for kind, idx, res in ds_outs:
        if res.get("ok"):
            ds_latencies.append(float(res["elapsed_s"]))
        if kind == "st":
            b, _ = sp_dsl.extract_board_from_text(res["content"], allow_json_fallback=False)
            st_items[idx]["ds_board"] = b
            st_items[idx]["ds_dsl"] = sp_dsl.extract_sp_dsl_code(res["content"]) or ""
            st_items[idx]["ds_elapsed_s"] = res["elapsed_s"]
        elif kind == "mt":
            b, _ = sp_dsl.extract_board_from_text(res["content"], allow_json_fallback=False)
            mt_items[idx]["ds_board"] = b
            mt_items[idx]["ds_dsl"] = sp_dsl.extract_sp_dsl_code(res["content"]) or ""
            mt_items[idx]["ds_elapsed_s"] = res["elapsed_s"]
        elif kind == "bf":
            ds_bf_preds[idx] = res["full_text"]
        elif kind == "bc":
            nm, _, q = bc_cases[idx]
            ds_bc_res[nm] = {"q": q, "dsl": sp_dsl.extract_sp_dsl_code(res["content"]) or "", "elapsed_s": res["elapsed_s"]}

    # Autoregressive 7-Turn Funk Strat for DeepSeek
    b0_dsl = "GxBlueAmp(VOLUME=0.55)\nGxCabAC30(CBass=1.4, CTreble=1.1)\nTapChorusFlanger(Depth=35, Delay=15)\nDragonflyPlate(early_level=6, dry_level=86)"
    hist = [{"role": "user", "content": "做一个清脆紧致的放克切音电吉他音色"}, {"role": "assistant", "content": f"```dsl\n{b0_dsl}\n```"}]
    cur_dsl = b0_dsl
    funk_log = []
    for fq in ("低频低一点，高频要很亮很突出", "高频再亮一些", "压缩感再强点", "加个压缩", "整段效果器链前加个压缩块", "压缩再狠一点"):
        res = call_deepseek(ds_conn, ds_sys, hist + [{"role": "user", "content": fq}], max_tokens=4096)
        ndsl = sp_dsl.extract_sp_dsl_code(res["content"]) or cur_dsl
        funk_log.append({"q": fq, "dsl": ndsl, "elapsed_s": res["elapsed_s"]})
        hist.append({"role": "user", "content": fq})
        hist.append({"role": "assistant", "content": f"```dsl\n{ndsl}\n```"})
        cur_dsl = ndsl
    ds_bc_res["Funk7Turn"] = funk_log
    print(f"  DeepSeek finished {len(ds_jobs)+6} calls in {time.time()-t_ds:.1f}s (mean latency={np.mean(ds_latencies):.1f}s/call)", flush=True)

    # Generate V12 GRPO on ST-16 + MT-20 + BugFix-30 on GPU 0 (fast ~45s!)
    print("  Generating V12 GRPO (0.6B Full-121 Static Prefix) on GPU 0 ...", flush=True)
    tok12 = AutoTokenizer.from_pretrained(str(V12_MODEL))
    m12 = AutoModelForCausalLM.from_pretrained(str(V12_MODEL), dtype=torch.bfloat16, attn_implementation="sdpa").to(args.device).eval()
    runner12 = StaticPrefixGenerator(m12, tok12, canon_sys)
    v12_latencies = []
    for it in st_items:
        t1 = time.perf_counter()
        txt, _, _, _ = runner12.generate_greedy([{"role": "user", "content": it["user_prompt"]}], max_new_tokens=640)
        v12_latencies.append(time.perf_counter() - t1)
        b, _ = sp_dsl.extract_board_from_text(txt, allow_json_fallback=False)
        it["v12_board"] = b
        it["v12_dsl"] = sp_dsl.extract_sp_dsl_code(txt) or ""
    for it in mt_items:
        t1 = time.perf_counter()
        u_msg = f"当前 LV2 音色链：\n```dsl\n{it['prev_dsl']}\n```\n\n修改需求：{it['user_followup']}"
        txt, _, _, _ = runner12.generate_greedy([{"role": "user", "content": u_msg}], max_new_tokens=560)
        v12_latencies.append(time.perf_counter() - t1)
        b, _ = sp_dsl.extract_board_from_text(txt, allow_json_fallback=False)
        it["v12_board"] = b
        it["v12_dsl"] = sp_dsl.extract_sp_dsl_code(txt) or ""
    v12_bf_preds = []
    for r in bf30:
        txt, _, _, _ = runner12.generate_greedy(list(r["prompt"][1:]), max_new_tokens=480)
        v12_bf_preds.append(txt)
    del runner12, m12
    torch.cuda.empty_cache()

    # === [3/4] LV2 Render + Objective Metrics + BugFix-30 Scoring ===
    print("[3/4] Scoring BugFix-30 + Calibrated LV2 Render + CLAP/auraloss ...", flush=True)
    bf_ds = score_bugfix(bf30, ds_bf_preds, cat, canon_hmap)
    bf_v12 = score_bugfix(bf30, v12_bf_preds, cat, canon_hmap)
    print(f"  BugFix-30: V12={bf_v12['pass_pct']}% {bf_v12['by_bucket']} | DS={bf_ds['pass_pct']}% (parse={bf_ds['parse_pct']}% unt={bf_ds['untouched_pct']}% fk={bf_ds['fake_knob_cot']}) {bf_ds['by_bucket']}", flush=True)

    host = eng.LV2LinuxEngine(force_rebuild=False)
    from transformers import ClapModel, ClapProcessor
    proc = ClapProcessor.from_pretrained(CLAP_DIR)
    clap_m = ClapModel.from_pretrained(CLAP_DIR).to(args.device).eval()

    @torch.no_grad()
    def _clap_pair(a1: np.ndarray, a2: np.ndarray, sr: int, act_sec: float) -> float:
        w1 = calib.loudness_norm_body_mono(a1, sr=sr, act_sec=act_sec)
        w2 = calib.loudness_norm_body_mono(a2, sr=sr, act_sec=act_sec)
        e1 = clap_m.get_audio_features(**{k: v.to(args.device) for k, v in proc(audio=[w1], sampling_rate=48000, return_tensors="pt", padding=True).items()})
        e2 = clap_m.get_audio_features(**{k: v.to(args.device) for k, v in proc(audio=[w2], sampling_rate=48000, return_tensors="pt", padding=True).items()})
        if hasattr(e1, "pooler_output"): e1 = e1.pooler_output
        if hasattr(e2, "pooler_output"): e2 = e2.pooler_output
        return float((torch.nn.functional.normalize(e1.float(), dim=-1) * torch.nn.functional.normalize(e2.float(), dim=-1)).sum().item())

    def _render_and_score(items: List[Dict[str, Any]], kind: str) -> Dict[str, Any]:
        obj = {
            m: {"parse": 0, "ok": 0, "n": len(items), "bad_p": 0, "tot_p": 0, "dead": 0, "m_amp": 0, "g_bass": 0, "mr": [], "mel": [], "clap": [], "used": Counter()}
            for m in ("v12", "ds")
        }
        for it in items:
            dk = it["di_key"]
            inst = "bass" if "bass" in it["instrument_family"].lower() else "guitar"
            rt = calib.validate_and_render_calibrated(it["gt_board"], di_key=dk, input_trim_db=0.0)
            if kind == "st":
                _, dry_lr, sr_d, act_d = calib.get_calibrated_engine_and_di(dk)
                it["ref_audio"], it["ref_sr"], it["ref_act"] = dry_lr.astype(np.float32), sr_d, act_d
            else:
                rp0 = calib.validate_and_render_calibrated(it["prev_board"], di_key=dk, input_trim_db=0.0)
                it["ref_audio"], it["ref_sr"], it["ref_act"] = rp0["audio"].astype(np.float32), rp0["sr"], rp0["act_sec"]

            for m in ("v12", "ds"):
                b = it[f"{m}_board"]
                if b and b.get("blocks"):
                    obj[m]["parse"] += 1
                    bp, tp = _bad_param_ratio(b, host)
                    obj[m]["bad_p"] += bp
                    obj[m]["tot_p"] += tp
                    plgs = [x["plugin"] for x in b["blocks"]]
                    obj[m]["used"].update(plgs)
                    if detect_dead_dry_blocks(b["blocks"]):
                        obj[m]["dead"] += 1
                    if sum(1 for p in plgs if cat.by_name.get(p, {}).get("slot") == "amp") >= 2:
                        obj[m]["m_amp"] += 1
                    if inst == "guitar" and any(p in BASS_ONLY_AMPS for p in plgs):
                        obj[m]["g_bass"] += 1
                rr = calib.validate_and_render_calibrated(b, di_key=dk, input_trim_db=0.0) if (b and b.get("blocks")) else {"ok": False}
                it[f"{m}_render"] = rr
                if rr.get("ok") and rt.get("ok"):
                    obj[m]["ok"] += 1
                    am = al.evaluate_pair_auraloss(rr["audio"], rt["audio"], sr=48000, align_lufs=True, target_lufs=-18.0, device="cpu")
                    obj[m]["mr"].append(am["mr_stft"])
                    obj[m]["mel"].append(am["mel_aw"])
                    obj[m]["clap"].append(_clap_pair(rr["audio"], rt["audio"], 48000, rt["act_sec"]))

        out = {}
        for m, v in obj.items():
            out[m] = {
                "parse_pct": round(100.0 * v["parse"] / max(v["n"], 1), 1),
                "lv2_qc_pct": round(100.0 * v["ok"] / max(v["n"], 1), 1),
                "bad_param_pct": round(100.0 * v["bad_p"] / max(v["tot_p"], 1), 2),
                "dead_fx_pct": round(100.0 * v["dead"] / max(v["parse"], 1), 1),
                "multi_amp": v["m_amp"],
                "guitar_bass_amp": v["g_bass"],
                "uniq_plugins": len(v["used"]),
                "top5": v["used"].most_common(5),
                "mr_stft": round(float(np.mean(v["mr"])), 3) if v["mr"] else None,
                "mel_aw": round(float(np.mean(v["mel"])), 3) if v["mel"] else None,
                "clap": round(float(np.mean(v["clap"])), 4) if v["clap"] else None,
            }
        return out

    obj_st = _render_and_score(st_items, "st")
    obj_mt = _render_and_score(mt_items, "mt")
    del clap_m
    torch.cuda.empty_cache()
    print(f"  Obj ST-16: V12={obj_st['v12']} | DS={obj_st['ds']}", flush=True)
    print(f"  Obj MT-20: V12={obj_mt['v12']} | DS={obj_mt['ds']}", flush=True)

    # === [4/4] Bidirectional Debiased Blind-Ear Astra 6.3 Judge: V12 GRPO vs DeepSeek ===
    print("[4/4] Running bidirectional blind-ear Astra 6.3 judge: V12 GRPO vs DeepSeek (72 calls) ...", flush=True)

    def _run_matchup(name: str, kind: str, items: List[Dict[str, Any]]) -> Dict[str, Any]:
        jobs = []
        auto_forfeits = []
        for it in items:
            rl, rr = it["v12_render"], it["ds_render"]
            if not (rl.get("ok") and rr.get("ok")):
                auto_forfeits.append({"id": it["id"], "v12_ok": rl.get("ok"), "ds_ok": rr.get("ok")})
                continue
            inst_lbl = "电贝斯 (Electric Bass)" if "bass" in it["instrument_family"].lower() else "电吉他 (Electric Guitar)"
            for order, (a_aud, b_aud) in (("LR", (rl["audio"], rr["audio"])), ("RL", (rr["audio"], rl["audio"]))):
                mp3_p = strips_dir / f"{name}__{it['id']}__{order}.mp3"
                make_blind_3seg_strip_mp3(it["ref_audio"], a_aud, b_aud, it["ref_sr"], it["ref_act"], mp3_p)
                jobs.append({
                    "sample_id": it["id"],
                    "order": order,
                    "inst_lbl": inst_lbl,
                    "text": it["user_prompt"] if kind == "st" else it["user_followup"],
                    "mp3_p": mp3_p,
                    "cache_key": f"v12ds_{name}_{it['id']}_{order}",
                })

        def _exec(j):
            res = (
                call_astra_st_pairwise_judge(astra_conn, j["inst_lbl"], j["text"], j["mp3_p"], j["cache_key"])
                if kind == "st"
                else call_astra_pairwise_judge(astra_conn, j["inst_lbl"], j["text"], j["mp3_p"], j["cache_key"])
            )
            return {"sample_id": j["sample_id"], "order": j["order"], "parsed": res["parsed"], "elapsed_s": res["elapsed_s"]}

        t_m = time.time()
        with ThreadPoolExecutor(max_workers=args.judge_workers) as pool:
            recs = list(pool.map(_exec, jobs))

        skeys = ("prompt_match", "musical_tone_quality", "overall_score") if kind == "st" else (
            "instruction_adherence", "untouched_preservation", "musical_tone_quality", "overall_score"
        )
        agg = _aggregate_matchup(name, "v12", "ds", recs, skeys)
        agg["auto_forfeits"] = auto_forfeits
        agg["elapsed_s"] = round(time.time() - t_m, 1)
        (out_dir / f"{name}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")
        dp, sc = agg["debiased_pairs"], agg["absolute_scores_1_10"]
        print(
            f"  [{name}] {dp['v12_win']}W / {dp['ds_win']}L / {dp['tie']}T "
            f"(eff WR: v12={dp['v12_effective_wr_pct']}% vs ds={dp['ds_effective_wr_pct']}%) | "
            f"consistency={agg['order_exact_consistency_pct']}% | overall: v12={sc['v12'].get('overall_score')} vs ds={sc['ds'].get('overall_score')} ({agg['elapsed_s']}s)",
            flush=True,
        )
        return agg

    m_mt_ds = _run_matchup("MT20__v12_vs_ds", "mt", mt_items)
    m_st_ds = _run_matchup("ST16__v12_vs_ds", "st", st_items)

    report = {
        "elapsed_s": round(time.time() - t0, 1),
        "deepseek_model": DS_MODEL,
        "judge_model": ASTRA_MODEL,
        "latency_s": {
            "v12_mean_s": round(float(np.mean(v12_latencies)), 2),
            "ds_mean_s": round(float(np.mean(ds_latencies)), 2) if ds_latencies else None,
        },
        "bugfix_30": {"v12": bf_v12, "ds": bf_ds},
        "objective_paired": {"ST16": obj_st, "MT20": obj_mt},
        "blind_ear_matchups": {"MT20__v12_vs_ds": m_mt_ds, "ST16__v12_vs_ds": m_st_ds},
        "ds_user_bad_cases": ds_bc_res,
        "st16_dsls": [{"id": it["id"], "prompt": it["user_prompt"], "v12": it["v12_dsl"], "ds": it["ds_dsl"]} for it in st_items],
        "mt20_dsls": [{"id": it["id"], "followup": it["user_followup"], "v12": it["v12_dsl"], "ds": it["ds_dsl"]} for it in mt_items],
    }
    out_json = out_dir / "v12_vs_deepseek_summary.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nALL DONE! Saved report -> {out_json} in {report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
