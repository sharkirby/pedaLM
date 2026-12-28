#!/usr/bin/env python3
"""Bidirectional Debiased Blind-Ear Audio Judge (`gpt-6.3-astra`) on the Real Unseen Linux VST3 Hardware Pool.

Runs 3 strictly audio-only, loudness-matched (-18.0 dBFS Active-Body RMS), order-swapped (LR + RL)
blind-ear showdowns (72 parallel calls total, ~60s, ~$0.35):
  1. `VST3_ST12__v141_vst3_vs_lv2_ref`:  12 Suite-C prompts — 100% Zero-Shot Pure-VST3 vs Trained 121-LV2 Ref!
  2. `VST3_ST12__v141_vst3_vs_v13_vst3`: 12 Suite-C prompts — V14.1 Pure-VST3 Zero-Shot vs V13 Pure-VST3 Zero-Shot!
  3. `VST3_MT12__v141_vs_v13`:           12 Suite-A Pure-VST3 edits (all 6 real inverted-polarity VST3 knobs
                                         + 4 positive/compound + 2 add/remove) — BEFORE -> V14.1 vs V13!
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import soundfile as sf

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import sp_dsl  # type: ignore
from eval_astra_mt20_fair_and_judge import (  # type: ignore
    ASTRA_MODEL,
    CONN_PATH,
    call_astra_pairwise_judge,
    make_blind_3seg_strip_mp3,
)
from eval_v12_blind_ear_judge import _aggregate_matchup, call_astra_st_pairwise_judge  # type: ignore
from eval_vst3_zeroshot import (  # type: ignore
    HybridLV2VST3Engine,
    _blocks_to_board,
    build_suite_a_pure_vst3_edits,
    build_suite_c_pure_vst3_scratch,
)
from synth_v13_acoustic_tournament import get_usage_usd  # type: ignore

OUT_DIR = ROOT / "checkpoints/eval_vst3_zeroshot"
STRIPS_DIR = OUT_DIR / "blind_ear_strips"
WAV_DIR = OUT_DIR / "rendered_wavs"
STRIPS_DIR.mkdir(parents=True, exist_ok=True)


def _load_wav_lr(p: Path) -> np.ndarray:
    arr, _ = sf.read(str(p), dtype="float32")
    if arr.ndim == 1:
        return np.stack([arr, arr], axis=0)
    return arr.T


def main() -> None:
    t0 = time.time()
    conn = json.loads(CONN_PATH.read_text(encoding="utf-8"))
    u_start = get_usage_usd(conn)
    hybrid_eng = HybridLV2VST3Engine()

    v13_v14 = json.loads((OUT_DIR / "vst3_zeroshot_v14_vs_v13.json").read_text(encoding="utf-8"))
    v141_rep = json.loads((OUT_DIR / "v14_1_vst3_zeroshot_and_clap.json").read_text(encoding="utf-8"))

    cases_c = build_suite_c_pure_vst3_scratch()
    cases_a = build_suite_a_pure_vst3_edits()

    # Select 12 representative Suite-A Pure-VST3 edits: ALL 6 real inverted knobs + 3 pos/cmp + 3 cmp/add/rem
    mt_ids = [
        "A_inv_1", "A_inv_2", "A_inv_3", "A_inv_4", "A_inv_5", "A_inv_6",
        "A_pos_1", "A_pos_3", "A_cmp_1", "A_cmp_2", "A_add_1", "A_rem_1",
    ]
    # Re-render Suite-A MT12 BEFORE / V14.1_AFTER / V13_AFTER from saved DSLs (need per-case DSLs — let's regenerate if not stored)
    # Check if we have DSLs in v141_rep; if not, run greedy on the 12 MT cases directly!
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from shared_prefix_qwen3 import StaticPrefixGenerator  # type: ignore
    from sp_dsl_trie import SPDSLTrieIndex  # type: ignore
    from eval_vst3_zeroshot import build_catalog_prompt, load_vst3_profiles, _board_to_dsl_text  # type: ignore

    vst3_profs = load_vst3_profiles()
    sp_vst_l0, pp_vst, _ = build_catalog_prompt(vst3_profs, include_l0=True, max_k=8, hybrid_with_lv2=None)
    mt_cases = [c for c in cases_a if c["id"] in mt_ids]

    mt_dsls: Dict[str, Dict[str, str]] = {"v141": {}, "v13": {}}
    for mkey, mpath in [
        ("v141", str(ROOT / "checkpoints/qwen3_0.6b_v14_1_varbind")),
        ("v13", str(ROOT / "checkpoints/qwen3_0.6b_grpo_v13_ood_acoustic")),
    ]:
        tok = AutoTokenizer.from_pretrained(mpath)
        mdl = AutoModelForCausalLM.from_pretrained(mpath, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda:0").eval()
        trie = SPDSLTrieIndex(tok, plugin_params_override=pp_vst, constrain_params=True)
        runner = StaticPrefixGenerator(mdl, tok, sp_vst_l0)
        for c in mt_cases:
            u_msg = f"当前 LV2 音色链：\n```dsl\n{_board_to_dsl_text(c['prev'])}\n```\n\n修改需求：{c['q']}"
            txt, _, _, _ = runner.generate_greedy([{"role": "user", "content": u_msg}], max_new_tokens=480, trie_index=trie)
            mt_dsls[mkey][c["id"]] = sp_dsl.extract_sp_dsl_code(txt) or ""
        del runner, mdl
        torch.cuda.empty_cache()

    def _run_matchup(
        name: str,
        kind: str,
        items: List[Dict[str, Any]],
        left_tag: str,
        right_tag: str,
        workers: int = 10,
    ) -> Dict[str, Any]:
        ckpt_p = OUT_DIR / f"{name}.jsonl"
        done_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
        if ckpt_p.exists():
            for ln in ckpt_p.open(encoding="utf-8"):
                if ln.strip():
                    rec = json.loads(ln)
                    done_map[(rec["sample_id"], rec["order"])] = rec

        jobs = []
        for it in items:
            for order, (a_lr, b_lr) in (("LR", (it["left_lr"], it["right_lr"])), ("RL", (it["right_lr"], it["left_lr"]))):
                if (it["id"], order) in done_map:
                    continue
                mp3_p = STRIPS_DIR / f"{name}__{it['id']}__{order}.mp3"
                make_blind_3seg_strip_mp3(it["ref_lr"], a_lr, b_lr, 48000, it["act_sec"], mp3_p)
                jobs.append({
                    "sample_id": it["id"],
                    "order": order,
                    "inst_lbl": "电吉他 (Electric Guitar)",
                    "text": it["prompt"],
                    "mp3_p": mp3_p,
                    "cache_key": f"vst3zs_{name}_{it['id']}_{order}",
                })

        def _exec(j: Dict[str, Any]) -> Dict[str, Any]:
            if kind == "st":
                res = call_astra_st_pairwise_judge(conn, j["inst_lbl"], j["text"], j["mp3_p"], j["cache_key"])
            else:
                res = call_astra_pairwise_judge(conn, j["inst_lbl"], j["text"], j["mp3_p"], j["cache_key"])
            return {"sample_id": j["sample_id"], "order": j["order"], "parsed": res["parsed"], "elapsed_s": res["elapsed_s"]}

        t_m = time.time()
        if jobs:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for r in pool.map(_exec, jobs):
                    done_map[(r["sample_id"], r["order"])] = r
            ckpt_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in done_map.values()) + "\n", encoding="utf-8")

        skeys = ("prompt_match", "musical_tone_quality", "overall_score") if kind == "st" else (
            "instruction_adherence", "untouched_preservation", "musical_tone_quality", "overall_score"
        )
        agg = _aggregate_matchup(name, left_tag, right_tag, list(done_map.values()), skeys)
        agg["elapsed_s"] = round(time.time() - t_m, 1)
        dp = agg["debiased_pairs"]
        sc = agg["absolute_scores_1_10"]
        print(
            f"  [{name}] {dp[f'{left_tag}_win']}W / {dp[f'{right_tag}_win']}L / {dp['tie']}T "
            f"(eff WR: {left_tag}={dp[f'{left_tag}_effective_wr_pct']}% vs {right_tag}={dp[f'{right_tag}_effective_wr_pct']}%) | "
            f"consistency={agg['order_exact_consistency_pct']}% | scores: {left_tag}={sc[left_tag]} vs {right_tag}={sc[right_tag]} ({agg['elapsed_s']}s)",
            flush=True,
        )
        return agg

    # Build ST-12 matchup items from saved 48 kHz WAVs
    st_vs_lv2, st_vs_v13 = [], []
    for c in cases_c:
        cid = c["id"]
        dry_lr, _, act_s = hybrid_eng.get_di(c["di"])
        p141 = WAV_DIR / f"V14.1_VST3_ZeroShot__{cid}.wav"
        plv2 = WAV_DIR / f"Canonical_121_LV2_Ref__{cid}.wav"
        p13 = WAV_DIR / f"V13_VST3_ZeroShot__{cid}.wav"
        if p141.exists() and plv2.exists():
            st_vs_lv2.append({"id": cid, "prompt": c["q"], "ref_lr": dry_lr, "act_sec": act_s, "left_lr": _load_wav_lr(p141), "right_lr": _load_wav_lr(plv2)})
        if p141.exists() and p13.exists():
            st_vs_v13.append({"id": cid, "prompt": c["q"], "ref_lr": dry_lr, "act_sec": act_s, "left_lr": _load_wav_lr(p141), "right_lr": _load_wav_lr(p13)})

    # Build MT-12 matchup items
    mt_items = []
    for c in mt_cases:
        cid = c["id"]
        r0 = hybrid_eng.render_board(_blocks_to_board(c["prev"]), di_key=c["di"])
        b141, _ = sp_dsl.extract_board_from_text("```dsl\n" + mt_dsls["v141"][cid] + "\n```", allow_json_fallback=False)
        b13, _ = sp_dsl.extract_board_from_text("```dsl\n" + mt_dsls["v13"][cid] + "\n```", allow_json_fallback=False)
        r141 = hybrid_eng.render_board(b141, di_key=c["di"]) if b141 else {"ok": False}
        r13 = hybrid_eng.render_board(b13, di_key=c["di"]) if b13 else {"ok": False}
        if r0.get("ok") and r141.get("ok") and r13.get("ok"):
            mt_items.append({
                "id": cid,
                "prompt": c["q"],
                "ref_lr": r0["metrics"]["audio"],
                "act_sec": r0["metrics"]["act_sec"],
                "left_lr": r141["metrics"]["audio"],
                "right_lr": r13["metrics"]["audio"],
            })

    matchups = {
        "VST3_ST12__v141_vst3_vs_lv2_ref": _run_matchup("VST3_ST12__v141_vst3_vs_lv2_ref", "st", st_vs_lv2, "v141_vst3", "lv2_ref"),
        "VST3_ST12__v141_vst3_vs_v13_vst3": _run_matchup("VST3_ST12__v141_vst3_vs_v13_vst3", "st", st_vs_v13, "v141_vst3", "v13_vst3"),
        "VST3_MT12__v141_vs_v13": _run_matchup("VST3_MT12__v141_vs_v13", "mt", mt_items, "v141_vst3", "v13_vst3"),
    }

    u_end = get_usage_usd(conn)
    spent = round(u_end - u_start, 4) if (u_end is not None and u_start is not None) else None
    rep = {
        "elapsed_s": round(time.time() - t0, 1),
        "judge_model": ASTRA_MODEL,
        "astra_spent_usd": spent,
        "matchups": matchups,
    }
    out_p = OUT_DIR / "vst3_zeroshot_blind_ear_judge_summary.json"
    out_p.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDONE Blind-Ear VST3 Judge (spent=${spent}) -> {out_p} ({rep['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
