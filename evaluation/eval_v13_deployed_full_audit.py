#!/usr/bin/env python3
"""Comprehensive Production & OOD Audit for Deployed PedaLM V13 (`pedalm-v13-q5_k_m.gguf` + `.kvstate` + SP-DSL Trie).

Runs 3 tightly scoped, high-signal evaluations that complement `eval_v12_full121_suite.py` & `eval_v13_blind_ear_showdown.py`:
  1. **Part A — Deployed Q5_K_M GGUF + .kvstate + SP-DSL Trie Parity & Latency Audit**:
     - Loads the EXACT deployed ModelScope Studio artifacts (`/data/local/guitar_oia_train/ms_stage/model_repo_v13` + `studio_repo`).
     - Evaluates `BugFix-30` (5 per bucket × 6 buckets), `5 Real User Bad Cases`, `ST-16`, and `MT-20`
       for quantization parity vs BF16, verifying `BadP = 0.00%` under Trie + exact 2-thread Studio CPU latency.
  2. **Part B — `MT-20` Bidirectional Debiased Blind-Ear Showdown (`V13` vs `DeepSeek-V4.1-Flash`)**:
     - Completes the missing cell alongside `ST16__v13_vs_ds` (40 blind-ear calls, ~$0.20 USD, resumable).
  3. **Part C — `OOD-24` Zero-Leakage Unseen Out-of-Distribution 4-Way Blind-Ear Tournament**:
     - Strictly held-out unseen queries (`ood_st_queries_3500.jsonl` shuffled w/ GRPO seed `20261224`, slice `[2000:2024]`,
       100% disjoint from GRPO training `[0:200]` and V8!).
     - Compares **Deployed V13 (`Q5_K_M + Trie`)** vs **V13 (`BF16`)** vs **V12 GRPO** vs **V10 GearRAG**
       on deterministic negative-constraint / required-slot / LV2 hygiene AND 24 Blind-Ear `Tournament-4pack` calls (~$0.10 USD).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import random
import sys
import time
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
for _p in (Path("/tmp/gguf_pkgs"), ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline", ROOT / "ms_stage/studio_repo/web_demo"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_level_calib as calib  # type: ignore
import auraloss_full as al  # type: ignore
import llama_cpp  # type: ignore
import lv2_engine_linux as eng  # type: ignore
import sp_dsl  # type: ignore
from build_v8_multiturn_sft import detect_dead_dry_blocks  # type: ignore
from build_v10_card_sft import format_card_system_prompt  # type: ignore
from dense_catalog_v12 import DenseCatalogV12  # type: ignore
from dense_catalog_v13 import DenseCatalogV13  # type: ignore
from eval_astra_mt20_fair_and_judge import (  # type: ignore
    ASTRA_MODEL,
    CONN_PATH,
    call_astra_pairwise_judge,
    make_blind_3seg_strip_mp3,
    write_mp3_stereo,
)
from eval_micro_astra_calib import _clip_28s_norm, call_micro_astra  # type: ignore
from eval_v10_card_suite import CLAP_DIR, V8_DIR, V10_DIR, _load_jsonl, _generate_batch  # type: ignore
from eval_v12_blind_ear_judge import (  # type: ignore
    CARD_DIR_V25,
    V12_MODEL,
    _aggregate_matchup,
    _bad_param_ratio,
)
from eval_v12_full121_suite import BASS_ONLY_AMPS, score_bugfix  # type: ignore
from gear_rag import SlotStratifiedGearRAG  # type: ignore
from hammer_alias import HammerAliasMap  # type: ignore
from ood_procedural_mt import CHORUS_SET  # type: ignore
from shared_prefix_qwen3 import StaticPrefixGenerator  # type: ignore
from sp_dsl_trie import SPDSLTrieIndex, load_default_allowed_uris  # type: ignore
from synth_v13_acoustic_tournament import DI_DIR, DI_SPEC, SLOT_SUB_POOLS, get_usage_usd, pick_di_key  # type: ignore

V13_MODEL = ROOT / "checkpoints/qwen3_0.6b_grpo_v13_ood_acoustic"
V10_MODEL = ROOT / "checkpoints/qwen3_0.6b_grpo_v10_card_auraloss"
CARD_DIR_V2 = ROOT / "card_pipeline/out/cards_v2"
M13_DIR = ROOT / "ms_stage/model_repo_v13"
V13_SHOWDOWN_JSON = ROOT / "checkpoints/eval_v13/blind_ear_showdown/v13_grpo_blind_ear_showdown_summary.json"
OOD_ST_PATH = ROOT / "dataset/v13_ood_rl/ood_st_queries_3500.jsonl"


class DeployedV13GGUFRunner:
    """Runs the EXACT deployed `pedalm-v13-q5_k_m.gguf` + `pedalm-v13-prefix-fa0.kvstate` + `SP-DSL Trie`."""

    def __init__(self, n_threads: int = 8, use_trie: bool = True) -> None:
        self.gguf_path = M13_DIR / "pedalm-v13-q5_k_m.gguf"
        self.kv_path = M13_DIR / "pedalm-v13-prefix-fa0.kvstate"
        self.sys_prompt = (ROOT / "card_pipeline/out/cards_v25/v13_canonical_system_prompt.txt").read_text(encoding="utf-8")
        self.tok = AutoTokenizer.from_pretrained(str(M13_DIR))
        probe = self.tok.apply_chat_template(
            [{"role": "system", "content": self.sys_prompt}, {"role": "user", "content": "__SPLIT__"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        self.sys_prefix_txt = probe[: probe.index("<|im_start|>user\n")]

        self.llm = llama_cpp.Llama(
            model_path=str(self.gguf_path),
            n_ctx=22528,
            n_batch=512,
            n_threads=n_threads,
            n_threads_batch=n_threads,
            flash_attn=False,
            verbose=False,
        )
        self.sys_ids = self.llm.tokenize(self.sys_prefix_txt.encode("utf-8"), add_bos=False, special=True)

        # Load precomputed .kvstate
        t0 = time.time()
        out_toks = (llama_cpp.llama_token * 22528)()
        n_out = ctypes.c_size_t(0)
        n_rd = llama_cpp.llama_state_seq_load_file(
            self.llm._ctx.ctx, str(self.kv_path).encode("utf-8"), 0, out_toks, 22528, ctypes.byref(n_out)
        )
        assert n_rd > 0 and int(n_out.value) == len(self.sys_ids), f"KV load failed: {n_rd}, {n_out.value} vs {len(self.sys_ids)}"
        self.llm.input_ids[: int(n_out.value)] = out_toks[: int(n_out.value)]
        self.llm.n_tokens = int(n_out.value)
        self.kv_load_ms = round((time.time() - t0) * 1000.0, 1)

        # Build exact Studio SP-DSL Trie
        self.trie = None
        if use_trie:
            host = eng.LV2LinuxEngine(force_rebuild=False)
            allowed_uris = load_default_allowed_uris(ROOT / "lv2_env", custom_path=str(M13_DIR / "allowed_uris.json"))
            allowed_names = json.loads((M13_DIR / "allowed_names.json").read_text(encoding="utf-8"))
            self.trie = SPDSLTrieIndex(
                self.tok,
                host.index,
                allowed_uris=allowed_uris,
                constrain_params=True,
                allowed_canonical_names=allowed_names,
                canonical_aliases_path=ROOT / "lv2_env" / "canonical_aliases.json",
            )

    def _prefill(self, full_ids: List[int]) -> Tuple[int, int]:
        n_cur = int(self.llm.n_tokens)
        longest = 0
        lim = min(n_cur, len(full_ids))
        while longest < lim and int(self.llm.input_ids[longest]) == int(full_ids[longest]):
            longest += 1
        if longest == len(full_ids) and longest > 0:
            longest -= 1
        if n_cur > longest:
            self.llm._ctx.kv_cache_seq_rm(-1, longest, -1)
            self.llm.n_tokens = longest
        delta = full_ids[longest:]
        if delta:
            self.llm.eval(delta)
        return longest, len(delta)

    def generate_greedy(self, non_sys_msgs: List[Dict[str, str]], max_new_tokens: int = 560) -> Tuple[str, Dict[str, float]]:
        full_msgs = [{"role": "system", "content": self.sys_prompt}] + non_sys_msgs
        prompt_txt = self.tok.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=True)
        assert prompt_txt.startswith(self.sys_prefix_txt)
        suf_txt = prompt_txt[len(self.sys_prefix_txt):]
        suf_ids = self.llm.tokenize(suf_txt.encode("utf-8"), add_bos=False, special=True)
        full_ids = self.sys_ids + suf_ids
        prompt_len = len(full_ids)

        t0 = time.time()
        reused = len(self.sys_ids)
        eval_n = len(suf_ids)
        logits_proc = None
        if self.trie is not None:
            trie_idx = self.trie
            tok = self.tok

            def _gguf_trie_proc(input_ids, scores):
                gen_ids = input_ids[prompt_len:]
                if len(gen_ids) == 0:
                    return scores
                gen_text = tok.decode(gen_ids.tolist(), skip_special_tokens=False)
                allowed = trie_idx.get_allowed_token_ids(gen_text)
                if allowed is None:
                    return scores
                valid_idx = [t for t in allowed if t < scores.shape[0]]
                if not valid_idx:
                    return scores
                masked = np.full_like(scores, -np.inf)
                masked[valid_idx] = scores[valid_idx]
                return masked

            logits_proc = llama_cpp.LogitsProcessorList([_gguf_trie_proc])

        parts: List[str] = []
        ttft_ms = 0.0
        n_chunks = 0
        for chunk in self.llm.create_completion(
            prompt=full_ids,
            max_tokens=max_new_tokens,
            temperature=0.0,
            top_p=1.0,
            repeat_penalty=1.0,
            logits_processor=logits_proc,
            stop=["<|im_end|>", "<|endoftext|>"],
            stream=True,
        ):
            delta = chunk["choices"][0]["text"]
            if delta:
                if n_chunks == 0:
                    ttft_ms = (time.time() - t0) * 1000.0
                n_chunks += 1
                parts.append(delta)
        dt = max(1e-4, time.time() - t0)
        dec_s = max(1e-4, dt - ttft_ms / 1000.0)
        txt = "".join(parts).strip()
        gen_toks = len(self.tok.encode(txt, add_special_tokens=False))
        perf = {
            "reused": reused,
            "eval_n": eval_n,
            "gen_toks": gen_toks,
            "ttft_ms": round(ttft_ms, 1),
            "decode_tok_s": round(max(0, gen_toks - 1) / dec_s, 1),
            "total_s": round(dt, 2),
        }
        return txt, perf

    def close(self) -> None:
        del self.llm


def _parse_dsl(dsl: str) -> Optional[Dict[str, Any]]:
    if not dsl or not dsl.strip():
        return None
    b, _ = sp_dsl.extract_board_from_text("```dsl\n" + dsl.strip() + "\n```", allow_json_fallback=True)
    return b


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--gguf-threads", type=int, default=8)
    ap.add_argument("--out-dir", default=str(ROOT / "checkpoints/eval_v13/deployed_audit"))
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    strips_dir = out_dir / "strips"
    strips_dir.mkdir(parents=True, exist_ok=True)

    conn = json.loads(CONN_PATH.read_text(encoding="utf-8"))
    u_start = get_usage_usd(conn)
    print(f"[V13 Deployed Audit] Start usage=${u_start or 0:.3f}", flush=True)

    cat13 = DenseCatalogV13(CARD_DIR_V25)
    slot_map = {p["name"]: p["slot"] for p in cat13.profiles}
    canon_hmap = HammerAliasMap({nm: nm for nm in cat13.canonical_names}, {}, mode="real")
    host = eng.LV2LinuxEngine(force_rebuild=False)

    # Load datasets
    v8_st = {r["sample_id"]: r for r in _load_jsonl(V8_DIR / "test_single_turn.jsonl")}
    v8_mt = {r["pair_id"]: r for r in _load_jsonl(V8_DIR / "test_multi_turn.jsonl")}
    showdown = json.loads(V13_SHOWDOWN_JSON.read_text(encoding="utf-8"))
    st16_rows = showdown["st16_dsls"]
    mt20_rows = showdown["mt20_dsls"]

    # Stratified BugFix-30 (exact 5 per bucket × 6 buckets)
    bf_all = _load_jsonl(V10_DIR / "test_v10_bugfix_probe.jsonl")
    bf_by_b: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in bf_all:
        bf_by_b[r["bug_bucket"]].append(r)
    bf30 = [r for bk in sorted(bf_by_b.keys()) for r in bf_by_b[bk][:5]]

    # Strictly Zero-Leakage Held-Out OOD-24 (reproduce exact GRPO shuffle seed 20261224, take [2000:2024])
    ood_all = _load_jsonl(OOD_ST_PATH)
    random.Random(20261224).shuffle(ood_all)
    ood24 = ood_all[2000:2024]
    print(f"[Datasets] BugFix-30={len(bf30)} | ST-16={len(st16_rows)} | MT-20={len(mt20_rows)} | OOD-24={len(ood24)} (unseen slice [2000:2024])", flush=True)

    # === [1/4] Measure exact Studio 2-thread CPU latency on 3 prompts ===
    print("\n[1/4] Measuring exact ModelScope Studio 2-thread CPU latency (Q5_K_M + .kvstate + SP-DSL Trie) ...", flush=True)
    r2t = DeployedV13GGUFRunner(n_threads=2, use_trie=True)
    studio_2t_perf = []
    for q in [
        "紧实凶猛的现代金属闷音，干爽贴脸不要混响",
        "做个清澈开阔的合唱清音电吉他",
        "扎实厚重的现代指弹电贝斯",
    ]:
        txt, pf = r2t.generate_greedy([{"role": "user", "content": q}], max_new_tokens=360)
        pf["dsl"] = (sp_dsl.extract_sp_dsl_code(txt) or "").replace("\n", " -> ")
        pf["prompt"] = q
        studio_2t_perf.append(pf)
        print(f"  [2t] ttft={pf['ttft_ms']}ms dec={pf['decode_tok_s']}tok/s total={pf['total_s']}s | {pf['dsl']}", flush=True)
    kv_load_ms_2t = r2t.kv_load_ms
    r2t.close()

    # === [2/4] Run Deployed Q5_K_M + Trie on BugFix-30, 5 Bad Cases, ST-16, MT-20, OOD-24 (8 threads) ===
    print(f"\n[2/4] Running Deployed Q5_K_M + Trie ({args.gguf_threads}t) on BugFix-30 + 5 Bad Cases + ST-16 + MT-20 + OOD-24 ...", flush=True)
    rg = DeployedV13GGUFRunner(n_threads=args.gguf_threads, use_trie=True)

    bf30_preds = []
    for r in bf30:
        txt, _ = rg.generate_greedy(list(r["prompt"][1:]), max_new_tokens=480)
        bf30_preds.append(txt)
    bf30_sc = score_bugfix(bf30, bf30_preds, cat13, canon_hmap)
    print(f"  [Q5_K_M+Trie BugFix-30] pass={bf30_sc['pass_pct']}% (unt={bf30_sc['untouched_pct']}% fk={bf30_sc['fake_knob_cot']}) {bf30_sc['by_bucket']}", flush=True)

    bc_cases = [
        ("SS1_no_reverb", "GxPlexi(TREBLE=0.728, MASTER=0.487)\nGxSaturator(INTENSITY=6, SATURATE=50)\nGxUltraCab(MIDS=0.5, TOP=0.5)\ndm-Reverb(mix=40, decay=70)", "不要混响"),
        ("SS2_blueamp_gain_down_bright_up", "InvadaCompMono(threshold=-14, ratio=2.5, gain=2)\nGxBlueAmp(VOLUME=0.65, TONE=0.45, MASTER=0.5)\nGxCabAC30(CBass=0, CTreble=0)\nTapChorusFlanger(WetLevel=-6, Depth=50)", "目前有点失真感，把gain拉低，然后高频再突出一些"),
        ("SS3_saturator_more_dist", "GxSaturator(INTENSITY=8.0, SATURATE=40.0)", "失真度不够"),
        ("SS4_chorus_wetter", "GxBlueAmp(VOLUME=0.58, TONE=0.48)\nGxUltraCab(MIDS=0.621, PUNCH=0.397)\nTapChorusFlanger(WetLevel=-25.24, Depth=88.0)\nDragonflyRoom(dry_level=89.367, late_level=24.557, decay=0.578)", "合唱有点听不清，调的湿一点"),
    ]
    bc_res: Dict[str, Any] = {}
    for nm, pdsl, q in bc_cases:
        txt, _ = rg.generate_greedy([{"role": "user", "content": f"当前 LV2 音色链：\n```dsl\n{pdsl}\n```\n\n修改需求：{q}"}], max_new_tokens=420)
        bc_res[nm] = (sp_dsl.extract_sp_dsl_code(txt) or "").replace("\n", " -> ")
        print(f"  [Q5_K_M+Trie {nm}] {bc_res[nm]}", flush=True)

    q5_st16_dsls: Dict[str, str] = {}
    for r in st16_rows:
        txt, _ = rg.generate_greedy([{"role": "user", "content": r["prompt"]}], max_new_tokens=560)
        q5_st16_dsls[r["id"]] = sp_dsl.extract_sp_dsl_code(txt) or ""

    q5_mt20_dsls: Dict[str, str] = {}
    for r in mt20_rows:
        src = v8_mt[r["id"]]
        prev_dsl = sp_dsl.board_json_to_sp_dsl(src["prev_pedalboard_json"], omit_defaults=True)
        u_msg = f"当前 LV2 音色链：\n```dsl\n{prev_dsl}\n```\n\n修改需求：{r['followup']}"
        txt, _ = rg.generate_greedy([{"role": "user", "content": u_msg}], max_new_tokens=480)
        q5_mt20_dsls[r["id"]] = sp_dsl.extract_sp_dsl_code(txt) or ""

    ood_arm_dsls: Dict[str, List[str]] = {"v13_q5_trie": [], "v13_bf16": [], "v12_bf16": [], "v10_gearrag": []}
    for r in ood24:
        txt, _ = rg.generate_greedy([{"role": "user", "content": r["prompt"]}], max_new_tokens=560)
        ood_arm_dsls["v13_q5_trie"].append(sp_dsl.extract_sp_dsl_code(txt) or "")
    rg.close()

    # === [3/4] Generate V13 BF16, V12 BF16, V10 GearRAG on OOD-24 (GPU) ===
    print("\n[3/4] Generating V13 BF16, V12 BF16, V10 GearRAG on OOD-24 (GPU) ...", flush=True)
    # V13 BF16
    tok13 = AutoTokenizer.from_pretrained(str(V13_MODEL))
    m13 = AutoModelForCausalLM.from_pretrained(str(V13_MODEL), dtype=torch.bfloat16, attn_implementation="sdpa").to(args.device).eval()
    sp13 = StaticPrefixGenerator(m13, tok13, cat13.canonical_system_prompt(max_k=8))
    for r in ood24:
        txt, _, _, _ = sp13.generate_greedy([{"role": "user", "content": r["prompt"]}], max_new_tokens=640)
        ood_arm_dsls["v13_bf16"].append(sp_dsl.extract_sp_dsl_code(txt) or "")
    del sp13, m13
    torch.cuda.empty_cache()

    # V12 BF16
    cat12 = DenseCatalogV12(CARD_DIR_V25)
    tok12 = AutoTokenizer.from_pretrained(str(V12_MODEL))
    m12 = AutoModelForCausalLM.from_pretrained(str(V12_MODEL), dtype=torch.bfloat16, attn_implementation="sdpa").to(args.device).eval()
    sp12 = StaticPrefixGenerator(m12, tok12, cat12.canonical_system_prompt(max_k=8))
    for r in ood24:
        txt, _, _, _ = sp12.generate_greedy([{"role": "user", "content": r["prompt"]}], max_new_tokens=640)
        ood_arm_dsls["v12_bf16"].append(sp_dsl.extract_sp_dsl_code(txt) or "")
    del sp12, m12
    torch.cuda.empty_cache()

    # V10 GearRAG
    rag2 = SlotStratifiedGearRAG(CARD_DIR_V2)
    tok10 = AutoTokenizer.from_pretrained(str(V10_MODEL))
    m10 = AutoModelForCausalLM.from_pretrained(str(V10_MODEL), dtype=torch.bfloat16, attn_implementation="sdpa").to(args.device).eval()
    msgs10 = []
    for r in ood24:
        inst = r.get("instrument", "guitar")
        cards = rag2.retrieve_scratch(r["prompt"], instrument=inst, k=9, include_l0=True)
        sys_p = format_card_system_prompt(rag2, cards, include_l0=True, max_knobs=6)
        msgs10.append([{"role": "system", "content": sys_p}, {"role": "user", "content": r["prompt"]}])
    outs10 = _generate_batch(m10, tok10, msgs10, max_new_tokens=640, batch_size=8)
    for txt in outs10:
        ood_arm_dsls["v10_gearrag"].append(sp_dsl.extract_sp_dsl_code(txt) or "")
    del m10
    torch.cuda.empty_cache()

    # === [4/4] Render, Score Parity (ST-16 & MT-20), MT-20 vs DeepSeek Blind-Ear, & OOD-24 4-Way Blind-Ear ===
    print("\n[4/4] Rendering LV2, scoring CLAP/auraloss parity, MT-20 vs DeepSeek, and OOD-24 4-Way Tournament ...", flush=True)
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

    # 4A. ST-16 & MT-20 Quantization Parity (Q5_K_M+Trie vs BF16)
    def _score_parity(rows, q5_map, kind):
        res = {m: {"ok": 0, "n": len(rows), "bad_p": 0, "tot_p": 0, "dead": 0, "mr": [], "mel": [], "clap": []} for m in ("q5_trie", "bf16")}
        q5_vs_bf16_clap = []
        mt20_renders = []
        for r in rows:
            rid = r["id"]
            src = v8_st[rid] if kind == "st" else v8_mt[rid]
            dk = calib.select_di_key(src.get("instrument_family", "electric guitar"), src.get("style_bucket", ""))
            gt_b = src["target_pedalboard_json"] if kind == "st" else src["updated_pedalboard_json"]
            rt = calib.validate_and_render_calibrated(gt_b, di_key=dk, input_trim_db=0.0)
            rr_map = {}
            for m, dsl in (("q5_trie", q5_map[rid]), ("bf16", r["v13"])):
                b = _parse_dsl(dsl)
                bp, tp = _bad_param_ratio(b, host)
                res[m]["bad_p"] += bp
                res[m]["tot_p"] += tp
                if b and detect_dead_dry_blocks(b["blocks"]):
                    res[m]["dead"] += 1
                rr = calib.validate_and_render_calibrated(b, di_key=dk, input_trim_db=0.0) if (b and b.get("blocks")) else {"ok": False}
                rr_map[m] = rr
                if rr.get("ok") and rt.get("ok"):
                    res[m]["ok"] += 1
                    am = al.evaluate_pair_auraloss(rr["audio"], rt["audio"], sr=48000, align_lufs=True, target_lufs=-18.0, device="cpu")
                    res[m]["mr"].append(am["mr_stft"])
                    res[m]["mel"].append(am["mel_aw"])
                    res[m]["clap"].append(_clap_pair(rr["audio"], rt["audio"], 48000, rt["act_sec"]))
            if rr_map["q5_trie"].get("ok") and rr_map["bf16"].get("ok"):
                q5_vs_bf16_clap.append(_clap_pair(rr_map["q5_trie"]["audio"], rr_map["bf16"]["audio"], 48000, rt["act_sec"]))
            if kind == "mt":
                rp0 = calib.validate_and_render_calibrated(src["prev_pedalboard_json"], di_key=dk, input_trim_db=0.0)
                rds = calib.validate_and_render_calibrated(_parse_dsl(r["ds"]), di_key=dk, input_trim_db=0.0)
                mt20_renders.append({
                    "id": rid,
                    "instrument_family": src.get("instrument_family", "electric guitar"),
                    "followup": r["followup"],
                    "ref_audio": rp0["audio"].astype(np.float32),
                    "ref_sr": rp0["sr"],
                    "ref_act": rp0["act_sec"],
                    "v13_q5_render": rr_map["q5_trie"],
                    "v13_bf16_render": rr_map["bf16"],
                    "ds_render": rds,
                })
        out = {}
        for m, v in res.items():
            out[m] = {
                "lv2_qc_pct": round(100.0 * v["ok"] / max(v["n"], 1), 1),
                "bad_param_pct": round(100.0 * v["bad_p"] / max(v["tot_p"], 1), 2),
                "dead_fx_pct": round(100.0 * v["dead"] / max(v["n"], 1), 1),
                "mr_stft": round(float(np.mean(v["mr"])), 3) if v["mr"] else None,
                "mel_aw": round(float(np.mean(v["mel"])), 3) if v["mel"] else None,
                "clap": round(float(np.mean(v["clap"])), 4) if v["clap"] else None,
            }
        out["q5_vs_bf16_audio_clap"] = round(float(np.mean(q5_vs_bf16_clap)), 4) if q5_vs_bf16_clap else None
        return out, mt20_renders

    st16_parity, _ = _score_parity(st16_rows, q5_st16_dsls, "st")
    mt20_parity, mt20_renders = _score_parity(mt20_rows, q5_mt20_dsls, "mt")
    del clap_m
    torch.cuda.empty_cache()
    print(f"  [Parity ST-16] {st16_parity}", flush=True)
    print(f"  [Parity MT-20] {mt20_parity}", flush=True)

    # 4B. MT-20 Bidirectional Blind-Ear Showdown: V13 Q5_K_M+Trie (Deployed) vs DeepSeek-V4.1-Flash!
    mt_jobs = []
    for it in mt20_renders:
        rl, rr = it["v13_q5_render"], it["ds_render"]
        if not (rl.get("ok") and rr.get("ok")):
            continue
        inst_lbl = "电贝斯 (Electric Bass)" if "bass" in it["instrument_family"].lower() else "电吉他 (Electric Guitar)"
        for order, (a_aud, b_aud) in (("LR", (rl["audio"], rr["audio"])), ("RL", (rr["audio"], rl["audio"]))):
            mp3_p = strips_dir / f"MT20__v13q5_vs_ds__{it['id']}__{order}.mp3"
            make_blind_3seg_strip_mp3(it["ref_audio"], a_aud, b_aud, it["ref_sr"], it["ref_act"], mp3_p)
            mt_jobs.append({
                "sample_id": it["id"], "order": order, "inst_lbl": inst_lbl,
                "text": it["followup"], "mp3_p": mp3_p,
                "cache_key": f"v13q5_mt20_ds_{it['id']}_{order}",
            })

    def _exec_mt(j):
        res = call_astra_pairwise_judge(conn, j["inst_lbl"], j["text"], j["mp3_p"], j["cache_key"])
        return {"sample_id": j["sample_id"], "order": j["order"], "parsed": res["parsed"], "elapsed_s": res["elapsed_s"]}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        mt_recs = list(pool.map(_exec_mt, mt_jobs))
    mt20_vs_ds = _aggregate_matchup(
        "MT20__v13q5_vs_ds", "v13_q5", "ds", mt_recs,
        ("instruction_adherence", "untouched_preservation", "musical_tone_quality", "overall_score"),
    )
    print(f"  [MT20__v13q5_vs_ds] {mt20_vs_ds['debiased_pairs']} | scores={mt20_vs_ds['absolute_scores_1_10']} | cons={mt20_vs_ds['order_exact_consistency_pct']}%", flush=True)

    # 4C. OOD-24 Hygiene + Negative/Positive Constraint + 4-Way Blind-Ear Tournament!
    arms = ["v13_q5_trie", "v13_bf16", "v12_bf16", "v10_gearrag"]
    ood_stats = {a: {"ok": 0, "bad_p": 0, "tot_p": 0, "dead": 0, "m_amp": 0, "g_bass": 0, "neg_n": 0, "neg_ok": 0, "req_n": 0, "req_ok": 0, "plgs": Counter(), "scores": [], "wins": 0} for a in arms}
    tourn_jobs = []

    # Pre-load calibrated OOD DIs
    di_cache = {}
    for k, (fn, max_sec, target_rms) in DI_SPEC.items():
        y_lr, sr, act_sec = eng.load_di_wav(str(DI_DIR / fn), max_sec=max_sec, tail_sec=1.5)
        di_cache[k] = (calib.calibrate_di_active_rms(y_lr, sr=sr, act_sec=act_sec, target_act_rms_db=target_rms), sr, act_sec)

    for idx, r in enumerate(ood24):
        dk = r.get("di_key") if r.get("di_key") in DI_SPEC else pick_di_key(r)
        y_di, sr, act_sec = di_cache[dk]
        inst = r.get("instrument", "guitar")
        forbid_slots = set(r.get("forbid_slots") or [])
        req_slots = list(r.get("req_slots") or [])
        clips = {}

        for a in arms:
            b = _parse_dsl(ood_arm_dsls[a][idx])
            bp, tp = _bad_param_ratio(b, host)
            ood_stats[a]["bad_p"] += bp
            ood_stats[a]["tot_p"] += tp
            if not b or not b.get("blocks"):
                clips[a] = None
                continue
            plgs = [blk["plugin"] for blk in b["blocks"]]
            for p in plgs:
                ood_stats[a]["plgs"][p] += 1
            if detect_dead_dry_blocks(b["blocks"]):
                ood_stats[a]["dead"] += 1
            if sum(1 for p in plgs if slot_map.get(p) == "amp") >= 2:
                ood_stats[a]["m_amp"] += 1
            if inst == "guitar" and any(p in BASS_ONLY_AMPS for p in plgs):
                ood_stats[a]["g_bass"] += 1

            r_blks, r_dag, _, _ = calib._resolve_board_on_host(host, b)
            if r_blks is None:
                clips[a] = None
                continue
            try:
                y_out = host.run_dag(r_dag, y_di) if r_dag is not None else host.run_serial_chain(r_blks, y_di)
                y_out = np.asarray(y_out, dtype=np.float32)
                if y_out.size == 0 or not np.all(np.isfinite(y_out)) or float(np.sqrt(np.mean(y_out.astype(np.float64)**2))) < 1e-6:
                    clips[a] = None
                    continue
                ood_stats[a]["ok"] += 1
                clips[a] = _clip_28s_norm(y_out, sr=sr, act_sec=act_sec)
                m = eng.compute_guitar_psychoacoustics(y_out, sr=sr, active_sec=act_sec)
                plg_slots = {slot_map.get(p, "") for p in plgs}
                if forbid_slots:
                    ood_stats[a]["neg_n"] += 1
                    viol = False
                    if "reverb" in forbid_slots and ("reverb" in plg_slots or float(m.get("tail_vs_body_db", -40.0)) > -25.0):
                        viol = True
                    if "delay" in forbid_slots and "delay" in plg_slots:
                        viol = True
                    if "chorus" in forbid_slots and any(p in CHORUS_SET for p in plgs):
                        viol = True
                    if not viol:
                        ood_stats[a]["neg_ok"] += 1
                for rsl in req_slots:
                    ood_stats[a]["req_n"] += 1
                    ok_r = any(p in SLOT_SUB_POOLS[rsl] for p in plgs) if rsl in SLOT_SUB_POOLS else (rsl in plg_slots)
                    if ok_r:
                        ood_stats[a]["req_ok"] += 1
            except Exception:
                clips[a] = None

        perm = list(range(len(arms)))
        random.Random(20269000 + idx).shuffle(perm)
        gap = np.zeros((2, int(0.4 * 48000)), dtype=np.float32)
        sil = np.zeros((2, int(2.8 * 48000)), dtype=np.float32)
        segs = []
        for pos, ai in enumerate(perm):
            if pos > 0:
                segs.append(gap)
            c = clips[arms[ai]]
            segs.append(c if c is not None else sil)
        mp3_p = strips_dir / f"OOD24_{idx:02d}.mp3"
        write_mp3_stereo(np.concatenate(segs, axis=1), 48000, mp3_p)
        tourn_jobs.append((idx, r, perm, mp3_p))

    def _exec_ood(job):
        idx, r, perm, mp3_p = job
        inst_zh = "电贝斯" if r.get("instrument") == "bass" else "电吉他"
        jp = (
            f"你是严苛的电吉他/贝斯棚录母带裁判。音频含同一目标下的 4 个匿名候选音色（每段2.8秒，间隔0.4秒静音，已-18dBFS对齐）。\n"
            f"乐器:{inst_zh}｜目标:{r['prompt']}\n"
            f"请逐一仔细聆听 Seg1-Seg4 并严格拉开差距打分（1.0-10.0，精准到0.5；无声/尖刺/闷糊/过载错位/漏需求效果器/违背负向约束打<=6.5；棚录级好听打>=8.5），给出rank。\n"
            f'仅输出紧凑JSON:{{"c1":{{"s":8.0,"tag":"<=10字","bug":"无"}},"c2":{{...}},"c3":{{...}},"c4":{{...}},"rank":[1,2,3,4]}}'
        )
        res = call_micro_astra(conn, jp, mp3_p, f"v13_ood24_eval_{idx}", max_out=560)
        return idx, perm, res

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        tourn_outs = list(pool.map(_exec_ood, tourn_jobs))

    ood_per_sample = []
    for idx, perm, res in tourn_outs:
        sc_map = {}
        if res.get("ok") and res.get("parsed"):
            p_obj = res["parsed"]
            for pos, ai in enumerate(perm, 1):
                val = p_obj.get(f"c{pos}")
                s = float(val.get("s", 6.5)) if isinstance(val, dict) else (float(val) if isinstance(val, (int, float)) else 6.5)
                sc_map[arms[ai]] = s
                ood_stats[arms[ai]]["scores"].append(s)
            if sc_map:
                best_s = max(sc_map.values())
                winners = [a for a, v in sc_map.items() if v == best_s]
                for w in winners:
                    ood_stats[w]["wins"] += 1.0 / len(winners)
        ood_per_sample.append({"idx": idx, "prompt": ood24[idx]["prompt"], "scores": sc_map, "dsls": {a: ood_arm_dsls[a][idx] for a in arms}})

    ood_summary = {}
    for a, st in ood_stats.items():
        ood_summary[a] = {
            "lv2_qc_pct": round(100.0 * st["ok"] / len(ood24), 1),
            "bad_param_pct": round(100.0 * st["bad_p"] / max(st["tot_p"], 1), 2),
            "dead_fx_pct": round(100.0 * st["dead"] / len(ood24), 1),
            "multi_amp": st["m_amp"],
            "guitar_bass_amp": st["g_bass"],
            "neg_constraint_acc_pct": round(100.0 * st["neg_ok"] / max(st["neg_n"], 1), 1) if st["neg_n"] else None,
            "req_slot_recall_pct": round(100.0 * st["req_ok"] / max(st["req_n"], 1), 1) if st["req_n"] else None,
            "uniq_plugins": len(st["plgs"]),
            "ultracab_pct": round(100.0 * st["plgs"].get("GxUltraCab", 0) / len(ood24), 1),
            "blind_ear_mean": round(float(np.mean(st["scores"])), 2) if st["scores"] else None,
            "blind_ear_ge8_pct": round(100.0 * sum(1 for x in st["scores"] if x >= 8.0) / max(len(st["scores"]), 1), 1) if st["scores"] else None,
            "top1_win_share_pct": round(100.0 * st["wins"] / len(ood24), 1),
        }
        print(f"  [OOD-24 {a:12s}] {ood_summary[a]}", flush=True)

    u_end = get_usage_usd(conn)
    spent = round(u_end - u_start, 4) if (u_end is not None and u_start is not None) else None

    report = {
        "elapsed_s": round(time.time() - t0, 1),
        "astra_spent_usd": spent,
        "studio_2t_latency": {"kv_load_ms": kv_load_ms_2t, "samples": studio_2t_perf},
        "deployed_q5_trie_bugfix30": bf30_sc,
        "deployed_q5_trie_bad_cases": bc_res,
        "quant_parity": {"ST16": st16_parity, "MT20": mt20_parity},
        "MT20__v13q5_vs_ds": mt20_vs_ds,
        "OOD24_4way_tournament": {"summary": ood_summary, "per_sample": ood_per_sample},
    }
    out_p = out_dir / "v13_deployed_full_audit.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nALL DONE! Saved -> {out_p} in {report['elapsed_s']}s | Astra spent=${spent}", flush=True)


if __name__ == "__main__":
    main()
