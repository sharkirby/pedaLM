#!/usr/bin/env python3
"""Rigorous Bidirectional Debiased Blind-Ear Audio Judge Showdown for V13 Pure-Acoustic + OOD GRPO.

Compares `V13` (`DenseCatalogV13` Full-121 Static Prefix) head-to-head against ALL baselines:
  - `V12 GRPO` (Full-121 trained on old community ST data, exact cached DSLs)
  - `V10 GRPO` (GearRAG v2 K=9 — current live ModelScope Studio production baseline!)
  - `DeepSeek-V4.1-Flash` (frontier pure-text LLM with identical Full-121 cards, exact cached DSLs)
  - `Astra 6.3` (frontier multimodal 4-round listening-loop teacher, exact cached ST-16 & Fair MT-20!)

Across 6 strictly audio-only, loudness-matched (-18.0 dBFS Active-Body RMS),
bidirectional order-swapped (LR + RL) blind-ear matchups (208 calls total, resumable):
  1. `ST16__v13_vs_v12`:    16 held-out single-turn prompts (`V13` vs `V12`)
  2. `ST16__v13_vs_v10`:    16 held-out single-turn prompts (`V13` vs `V10 GearRAG`)
  3. `ST16__v13_vs_ds`:     16 held-out single-turn prompts (`V13` vs `DeepSeek-V4.1-Flash`)
  4. `ST16__v13_vs_astra`:  16 held-out single-turn prompts (`V13` vs `Astra 6.3 4-Round`)
  5. `MT20__v13_vs_v12`:    20 held-out multi-turn edits (`V13` vs `V12`)
  6. `MT20__v13_vs_astra`:  20 held-out multi-turn edits (`V13` vs `Astra 6.3 Fair`)

Also records exact paired objective metrics (`CLAP`, `MR-STFT`, `MelAW`, `LV2 QC`, `BadP`)
plus live qualitative generations on 4 benchmark user tone prompts.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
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
from build_v10_card_sft import format_card_system_prompt  # type: ignore
from dense_catalog_v13 import DenseCatalogV13  # type: ignore
from eval_astra_mt20_fair_and_judge import (  # type: ignore
    ASTRA_MODEL,
    CONN_PATH,
    call_astra_pairwise_judge,
    make_blind_3seg_strip_mp3,
)
from eval_v10_card_suite import CLAP_DIR, V8_DIR, _board_plugins, _generate_batch  # type: ignore
from eval_v12_blind_ear_judge import (  # type: ignore
    ASTRA_MT20_CKPT,
    ASTRA_ST16_CKPT,
    CARD_DIR_V25,
    _aggregate_matchup,
    _bad_param_ratio,
    call_astra_st_pairwise_judge,
)
from gear_rag import SlotStratifiedGearRAG  # type: ignore
from shared_prefix_qwen3 import StaticPrefixGenerator  # type: ignore
from synth_v13_acoustic_tournament import get_usage_usd  # type: ignore

V10_MODEL = ROOT / "checkpoints/qwen3_0.6b_grpo_v10_card_auraloss"
CARD_DIR_V2 = ROOT / "card_pipeline/out/cards_v2"
V12_DS_CACHE = ROOT / "checkpoints/eval_v12/vs_deepseek/v12_vs_deepseek_summary.json"

QUAL_PROMPTS = [
    ("metal_chug_dry", "guitar", "紧实凶猛的现代金属闷音，干爽贴脸不要混响"),
    ("chorus_80s_clean", "guitar", "80年代复古合唱清音，带一点点延迟和板式混响"),
    ("chorus_open_clean", "guitar", "做个清澈开阔的合唱清音电吉他"),
    ("modern_finger_bass", "bass", "扎实厚重的现代指弹电贝斯"),
]


def _parse_dsl(dsl: str) -> Optional[Dict[str, Any]]:
    if not dsl or not dsl.strip():
        return None
    b, _ = sp_dsl.extract_board_from_text("```dsl\n" + dsl.strip() + "\n```", allow_json_fallback=True)
    return b


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v13-model", required=True, help="V13 checkpoint path (DPO or OOD GRPO)")
    ap.add_argument("--tag", default="v13", help="Short label for this V13 model")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--skip-v10", action="store_true")
    ap.add_argument("--out-dir", default=str(ROOT / "checkpoints/eval_v13/blind_ear_showdown"))
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    strips_dir = out_dir / "strips"
    strips_dir.mkdir(parents=True, exist_ok=True)

    conn = json.loads(CONN_PATH.read_text(encoding="utf-8"))
    u_start = get_usage_usd(conn)

    v8_st = {r["sample_id"]: r for r in (json.loads(l) for l in (V8_DIR / "test_single_turn.jsonl").open(encoding="utf-8") if l.strip())}
    v8_mt = {r["pair_id"]: r for r in (json.loads(l) for l in (V8_DIR / "test_multi_turn.jsonl").open(encoding="utf-8") if l.strip())}

    astra_st16 = [r for r in (json.loads(l) for l in ASTRA_ST16_CKPT.open(encoding="utf-8") if l.strip()) if r.get("task") == "single_turn"]
    astra_mt20 = [json.loads(l) for l in ASTRA_MT20_CKPT.open(encoding="utf-8") if l.strip()]

    v12_ds = json.loads(V12_DS_CACHE.read_text(encoding="utf-8"))
    st_cache = {r["id"]: r for r in v12_ds["st16_dsls"]}
    mt_cache = {r["id"]: r for r in v12_ds["mt20_dsls"]}
    print(f"[1/4] Loaded ST-16 ({len(astra_st16)}) + MT-20 ({len(astra_mt20)}) + cached V12/DS/Astra DSLs | usage=${u_start or 0:.3f}", flush=True)

    st_items: List[Dict[str, Any]] = []
    for r in astra_st16:
        sid = r["id"]
        src = v8_st[sid]
        dk = calib.select_di_key(src.get("instrument_family", "electric guitar"), src.get("style_bucket", ""))
        c_row = st_cache[sid]
        st_items.append({
            "id": sid,
            "instrument_family": src.get("instrument_family", "electric guitar"),
            "style_bucket": src.get("style_bucket", ""),
            "di_key": dk,
            "user_prompt": src["user_prompt"].strip(),
            "gt_board": src["target_pedalboard_json"],
            "astra_dsl": r["final"].get("dsl") or "",
            "astra_board": _parse_dsl(r["final"].get("dsl") or ""),
            "v12_dsl": c_row.get("v12") or "",
            "v12_board": _parse_dsl(c_row.get("v12") or ""),
            "ds_dsl": c_row.get("ds") or "",
            "ds_board": _parse_dsl(c_row.get("ds") or ""),
        })

    mt_items: List[Dict[str, Any]] = []
    for r in astra_mt20:
        pid = r["pair_id"]
        src = v8_mt[pid]
        dk = r.get("di_key") or calib.select_di_key(src.get("instrument_family", "electric guitar"), src.get("style_bucket", ""))
        prev_dsl = sp_dsl.board_json_to_sp_dsl(src["prev_pedalboard_json"], omit_defaults=True)
        c_row = mt_cache[pid]
        mt_items.append({
            "id": pid,
            "edit_tier": src.get("edit_tier", r.get("edit_tier", "")),
            "instrument_family": src.get("instrument_family", "electric guitar"),
            "style_bucket": src.get("style_bucket", ""),
            "di_key": dk,
            "user_followup": src["user_followup"].strip(),
            "prev_board": src["prev_pedalboard_json"],
            "prev_dsl": prev_dsl,
            "gt_board": src["updated_pedalboard_json"],
            "astra_dsl": r["final"].get("dsl") or "",
            "astra_board": _parse_dsl(r["final"].get("dsl") or ""),
            "v12_dsl": c_row.get("v12") or "",
            "v12_board": _parse_dsl(c_row.get("v12") or ""),
            "ds_dsl": c_row.get("ds") or "",
            "ds_board": _parse_dsl(c_row.get("ds") or ""),
        })

    # === [2/4] Generate V13 (DenseCatalogV13 Full-121) & V10 (GearRAG v2 K=9) ===
    print(f"[2/4] Generating {args.tag} ({args.v13_model}) on ST-16 + MT-20 + 4 qualitative prompts ...", flush=True)
    cat13 = DenseCatalogV13(CARD_DIR_V25)
    tok13 = AutoTokenizer.from_pretrained(args.v13_model)
    m13 = AutoModelForCausalLM.from_pretrained(args.v13_model, dtype=torch.bfloat16, attn_implementation="sdpa").to(args.device).eval()
    runner13 = StaticPrefixGenerator(m13, tok13, cat13.canonical_system_prompt(max_k=8))
    for it in st_items:
        txt, _, _, _ = runner13.generate_greedy([{"role": "user", "content": it["user_prompt"]}], max_new_tokens=640)
        b, _ = sp_dsl.extract_board_from_text(txt, allow_json_fallback=False)
        it["v13_board"] = b
        it["v13_dsl"] = sp_dsl.extract_sp_dsl_code(txt) or ""
        it["v13_text"] = txt
    for it in mt_items:
        u_msg = f"当前 LV2 音色链：\n```dsl\n{it['prev_dsl']}\n```\n\n修改需求：{it['user_followup']}"
        txt, _, _, _ = runner13.generate_greedy([{"role": "user", "content": u_msg}], max_new_tokens=560)
        b, _ = sp_dsl.extract_board_from_text(txt, allow_json_fallback=False)
        it["v13_board"] = b
        it["v13_dsl"] = sp_dsl.extract_sp_dsl_code(txt) or ""

    qual_outputs: Dict[str, Any] = {}
    for qid, qinst, qtxt in QUAL_PROMPTS:
        txt, _, _, _ = runner13.generate_greedy([{"role": "user", "content": qtxt}], max_new_tokens=640)
        qual_outputs[qid] = {
            "prompt": qtxt,
            "instrument": qinst,
            "dsl": sp_dsl.extract_sp_dsl_code(txt) or "",
            "text": txt,
        }
        print(f"  [QUAL {qid}] -> {(qual_outputs[qid]['dsl']).replace(chr(10), ' -> ')}", flush=True)
    del runner13, m13
    torch.cuda.empty_cache()

    models_to_score = ["v13", "v12", "ds", "astra"]
    if not args.skip_v10:
        print("[2b/4] Generating V10 GRPO (GearRAG v2 K=9, live ModelScope Studio) on ST-16 ...", flush=True)
        rag2 = SlotStratifiedGearRAG(CARD_DIR_V2)
        tok10 = AutoTokenizer.from_pretrained(str(V10_MODEL))
        m10 = AutoModelForCausalLM.from_pretrained(str(V10_MODEL), dtype=torch.bfloat16, attn_implementation="sdpa").to(args.device).eval()
        st10_msgs = []
        for it in st_items:
            inst = "bass" if "bass" in it["instrument_family"].lower() else "guitar"
            cards = rag2.retrieve_scratch(it["user_prompt"], instrument=inst, k=9, include_l0=True)
            sys_p = format_card_system_prompt(rag2, cards, include_l0=True, max_knobs=6)
            st10_msgs.append([{"role": "system", "content": sys_p}, {"role": "user", "content": it["user_prompt"]}])
        st10_outs = _generate_batch(m10, tok10, st10_msgs, max_new_tokens=640, batch_size=8)
        for it, txt in zip(st_items, st10_outs):
            b, _ = sp_dsl.extract_board_from_text(txt, allow_json_fallback=False)
            it["v10_board"] = b
            it["v10_dsl"] = sp_dsl.extract_sp_dsl_code(txt) or ""
        del m10
        torch.cuda.empty_cache()
        models_to_score.append("v10")

    # === [3/4] Calibrated LV2 Render + Objective Metrics ===
    print("[3/4] Rendering all models through identical calibrated LV2 engine & scoring CLAP/auraloss ...", flush=True)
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
        if hasattr(e1, "pooler_output"):
            e1 = e1.pooler_output
        if hasattr(e2, "pooler_output"):
            e2 = e2.pooler_output
        return float((torch.nn.functional.normalize(e1.float(), dim=-1) * torch.nn.functional.normalize(e2.float(), dim=-1)).sum().item())

    def _render_and_score_set(items: List[Dict[str, Any]], kind: str, mlist: List[str]) -> Dict[str, Any]:
        obj = {m: {"ok": 0, "n": len(items), "bad_p": 0, "tot_p": 0, "mr": [], "mel": [], "clap": []} for m in mlist}
        for it in items:
            dk = it["di_key"]
            rt = calib.validate_and_render_calibrated(it["gt_board"], di_key=dk, input_trim_db=0.0)
            it["gt_render"] = rt
            if kind == "st":
                _, dry_lr, sr_d, act_d = calib.get_calibrated_engine_and_di(dk)
                it["ref_audio"] = dry_lr.astype(np.float32)
                it["ref_sr"], it["ref_act"] = sr_d, act_d
            else:
                rp0 = calib.validate_and_render_calibrated(it["prev_board"], di_key=dk, input_trim_db=0.0)
                it["ref_audio"] = rp0["audio"].astype(np.float32)
                it["ref_sr"], it["ref_act"] = rp0["sr"], rp0["act_sec"]

            for m in mlist:
                b = it.get(f"{m}_board")
                bp, tp = _bad_param_ratio(b, host)
                obj[m]["bad_p"] += bp
                obj[m]["tot_p"] += tp
                rr = calib.validate_and_render_calibrated(b, di_key=dk, input_trim_db=0.0) if (b and b.get("blocks")) else {"ok": False}
                it[f"{m}_render"] = rr
                if rr.get("ok") and rt.get("ok"):
                    obj[m]["ok"] += 1
                    am = al.evaluate_pair_auraloss(rr["audio"], rt["audio"], sr=48000, align_lufs=True, target_lufs=-18.0, device="cpu")
                    obj[m]["mr"].append(am["mr_stft"])
                    obj[m]["mel"].append(am["mel_aw"])
                    obj[m]["clap"].append(_clap_pair(rr["audio"], rt["audio"], 48000, rt["act_sec"]))

        summary = {}
        for m, v in obj.items():
            summary[m] = {
                "lv2_qc_pct": round(100.0 * v["ok"] / max(v["n"], 1), 1),
                "bad_param_pct": round(100.0 * v["bad_p"] / max(v["tot_p"], 1), 2),
                "mr_stft": round(float(np.mean(v["mr"])), 3) if v["mr"] else None,
                "mel_aw": round(float(np.mean(v["mel"])), 3) if v["mel"] else None,
                "clap": round(float(np.mean(v["clap"])), 4) if v["clap"] else None,
            }
        return summary

    obj_st16 = _render_and_score_set(st_items, "st", models_to_score)
    obj_mt20 = _render_and_score_set(mt_items, "mt", ["v13", "v12", "ds", "astra"])
    del clap_m
    torch.cuda.empty_cache()
    print(f"  Objective ST-16: {obj_st16}", flush=True)
    print(f"  Objective MT-20: {obj_mt20}", flush=True)

    # === [4/4] Bidirectional Debiased Blind-Ear Showdowns (resumable per matchup) ===
    print(f"[4/4] Running Bidirectional Debiased Blind-Ear Showdowns (workers={args.workers}) ...", flush=True)

    def _run_matchup(name: str, kind: str, items: List[Dict[str, Any]], left_tag: str, right_tag: str) -> Dict[str, Any]:
        ckpt_p = out_dir / f"{name}.jsonl"
        done_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
        if ckpt_p.exists():
            for ln in ckpt_p.open(encoding="utf-8"):
                if ln.strip():
                    rec = json.loads(ln)
                    done_map[(rec["sample_id"], rec["order"])] = rec

        jobs = []
        for it in items:
            rl = it[f"{left_tag}_render"]
            rr = it[f"{right_tag}_render"]
            if not (rl.get("ok") and rr.get("ok")):
                print(f"  [WARN {name}] Skipping {it['id']} (render failed: {left_tag}={rl.get('ok')} {right_tag}={rr.get('ok')})", flush=True)
                continue
            inst_lbl = "电贝斯 (Electric Bass)" if "bass" in it["instrument_family"].lower() else "电吉他 (Electric Guitar)"
            for order, (a_aud, b_aud) in (("LR", (rl["audio"], rr["audio"])), ("RL", (rr["audio"], rl["audio"]))):
                if (it["id"], order) in done_map:
                    continue
                mp3_p = strips_dir / f"{name}__{it['id']}__{order}.mp3"
                make_blind_3seg_strip_mp3(it["ref_audio"], a_aud, b_aud, it["ref_sr"], it["ref_act"], mp3_p)
                jobs.append({
                    "sample_id": it["id"],
                    "order": order,
                    "inst_lbl": inst_lbl,
                    "text": it["user_prompt"] if kind == "st" else it["user_followup"],
                    "mp3_p": mp3_p,
                    "cache_key": f"v13show_{args.tag}_{name}_{it['id']}_{order}",
                })

        def _exec(j: Dict[str, Any]) -> Dict[str, Any]:
            if kind == "st":
                res = call_astra_st_pairwise_judge(conn, j["inst_lbl"], j["text"], j["mp3_p"], j["cache_key"])
            else:
                res = call_astra_pairwise_judge(conn, j["inst_lbl"], j["text"], j["mp3_p"], j["cache_key"])
            return {"sample_id": j["sample_id"], "order": j["order"], "parsed": res["parsed"], "elapsed_s": res["elapsed_s"]}

        t_m = time.time()
        if jobs:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                new_recs = list(pool.map(_exec, jobs))
            for r in new_recs:
                done_map[(r["sample_id"], r["order"])] = r
            ckpt_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in done_map.values()) + "\n", encoding="utf-8")

        recs = list(done_map.values())
        skeys = ("prompt_match", "musical_tone_quality", "overall_score") if kind == "st" else (
            "instruction_adherence", "untouched_preservation", "musical_tone_quality", "overall_score"
        )
        agg = _aggregate_matchup(name, left_tag, right_tag, recs, skeys)
        agg["elapsed_s"] = round(time.time() - t_m, 1)
        dp = agg["debiased_pairs"]
        sc = agg["absolute_scores_1_10"]
        print(
            f"  [{name}] {dp[f'{left_tag}_win']}W / {dp[f'{right_tag}_win']}L / {dp['tie']}T "
            f"(eff WR: {left_tag}={dp[f'{left_tag}_effective_wr_pct']}% vs {right_tag}={dp[f'{right_tag}_effective_wr_pct']}%) | "
            f"consistency={agg['order_exact_consistency_pct']}% | overall: {left_tag}={sc[left_tag].get('overall_score')} vs {right_tag}={sc[right_tag].get('overall_score')} ({agg['elapsed_s']}s)",
            flush=True,
        )
        return agg

    matchups: Dict[str, Any] = {}
    matchups["ST16__v13_vs_v12"] = _run_matchup("ST16__v13_vs_v12", "st", st_items, "v13", "v12")
    if not args.skip_v10:
        matchups["ST16__v13_vs_v10"] = _run_matchup("ST16__v13_vs_v10", "st", st_items, "v13", "v10")
    matchups["ST16__v13_vs_ds"] = _run_matchup("ST16__v13_vs_ds", "st", st_items, "v13", "ds")
    matchups["ST16__v13_vs_astra"] = _run_matchup("ST16__v13_vs_astra", "st", st_items, "v13", "astra")
    matchups["MT20__v13_vs_v12"] = _run_matchup("MT20__v13_vs_v12", "mt", mt_items, "v13", "v12")
    matchups["MT20__v13_vs_astra"] = _run_matchup("MT20__v13_vs_astra", "mt", mt_items, "v13", "astra")

    u_end = get_usage_usd(conn)
    spent = round((u_end - u_start), 4) if (u_end is not None and u_start is not None) else None

    report = {
        "elapsed_s": round(time.time() - t0, 1),
        "tag": args.tag,
        "v13_model": args.v13_model,
        "judge_model": ASTRA_MODEL,
        "astra_spent_usd": spent,
        "objective_paired": {"ST16": obj_st16, "MT20": obj_mt20},
        "blind_ear_matchups": matchups,
        "qualitative_4": qual_outputs,
        "st16_dsls": [
            {
                "id": it["id"],
                "prompt": it["user_prompt"],
                "v13": it["v13_dsl"],
                "v12": it["v12_dsl"],
                "v10": it.get("v10_dsl", ""),
                "ds": it["ds_dsl"],
                "astra": it["astra_dsl"],
            }
            for it in st_items
        ],
        "mt20_dsls": [
            {
                "id": it["id"],
                "followup": it["user_followup"],
                "v13": it["v13_dsl"],
                "v12": it["v12_dsl"],
                "ds": it["ds_dsl"],
                "astra": it["astra_dsl"],
            }
            for it in mt_items
        ],
    }
    out_json = out_dir / f"{args.tag}_blind_ear_showdown_summary.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nALL DONE! Saved summary -> {out_json} in {report['elapsed_s']}s | Astra spent=${spent}", flush=True)


if __name__ == "__main__":
    main()
