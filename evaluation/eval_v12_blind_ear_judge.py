#!/usr/bin/env python3
"""Rigorous Bidirectional Debiased Blind-Ear Audio Judge Showdown for V12 Full-121.

Compares `V12 GRPO (Full-121 Static Prefix)` head-to-head against BOTH:
  - `V11 GRPO (GearRAG v2.5 K=10)` (isolates Route A Full-121 vs GearRAG by ear!)
  - `Astra 6.3` (frontier multimodal 4-round listening-loop teacher, exact cached ST-16 & Fair MT-20!)

Across 4 strictly audio-only, loudness-matched (-18.0 dBFS Active-Body RMS),
bidirectional order-swapped (A/B + B/A) blind-ear matchups (144 calls total):
  1. `MT20__v12_vs_astra`:  20 held-out multi-turn edits (`V12 GRPO` vs `Astra 6.3 Fair`)
  2. `MT20__v12_vs_v11`:    20 held-out multi-turn edits (`V12 GRPO` vs `V11 GRPO GearRAG`)
  3. `ST16__v12_vs_astra`:  16 held-out single-turn prompts (`V12 GRPO` vs `Astra 6.3 4-Round`)
  4. `ST16__v12_vs_v11`:    16 held-out single-turn prompts (`V12 GRPO` vs `V11 GRPO GearRAG`)

Also reports exact paired objective acoustic metrics (`CLAP`, `MR-STFT`, `MelAW`, `LV2 QC`, `BadP`)
rendered through the identical calibrated LV2 engine (`input_trim_db=0.0`) for all three models.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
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
from dense_catalog_v12 import DenseCatalogV12  # type: ignore
from eval_astra_mt20_fair_and_judge import (  # type: ignore
    ASTRA_MODEL,
    CONN_PATH,
    _try_parse_json,
    call_astra_pairwise_judge,
    make_blind_3seg_strip_mp3,
)
from eval_v10_card_suite import CLAP_DIR, V8_DIR, _board_plugins, _generate_batch  # type: ignore
from gear_rag import SlotStratifiedGearRAG  # type: ignore
from shared_prefix_qwen3 import StaticPrefixGenerator  # type: ignore

V12_MODEL = ROOT / "checkpoints/qwen3_0.6b_grpo_v12_full121_auraloss"
V11_MODEL = ROOT / "checkpoints/qwen3_0.6b_grpo_v11_hammer_auraloss"
CARD_DIR_V25 = ROOT / "card_pipeline/out/cards_v25"
ASTRA_ST16_CKPT = ROOT / "checkpoints/astra_zeroshot_20/astra_zeroshot_20_ckpt.jsonl"
ASTRA_MT20_CKPT = ROOT / "checkpoints/eval_astra_mt20_fair_and_judge/astra_fair_mt20_ckpt.jsonl"


def call_astra_st_pairwise_judge(
    conn: Dict[str, str],
    inst_label: str,
    user_prompt: str,
    mp3_path: Path,
    cache_key: str,
) -> Dict[str, Any]:
    """Strictly BLIND audio-only pairwise preference judge for One-Shot Single-Turn tone creation."""
    prompt = f"""你是一位经验丰富的电吉他/电贝斯母带与音色制作评审专家。请**仅凭耳朵听附带的音频**，对两位匿名音色工程师（Candidate A 与 Candidate B）根据乐手需求从干声调制出的音色做客观盲听评判与胜负选择。

## 试听音频结构（三段均已严格等响度对齐至 -18 dBFS Active-RMS，中间各间隔 0.5 秒静音）
- **Segment 1（0.0s–4.0s）**：DRY DI 原始未处理干琴声（参考底子）
- **Segment 2（4.5s–8.5s）**：Candidate A 调制的音色
- **Segment 3（9.0s–13.0s）**：Candidate B 调制的音色

## 乐手信息与音色需求
- 乐器：{inst_label}
- 乐手目标描述：{user_prompt}

## 评审维度（1-10 分，精确到 0.5 分）
1. `prompt_match`：音色风格、失真度/清音质感、频段明暗、空间干湿及负向约束（如“不要混响/不要延迟/保持干爽”等）是否准确契合乐手描述。
2. `musical_tone_quality`：音色本身的真实感、箱体自然度、拨弦动态、清晰度与可演奏性（无刺耳毛刺、无假塑料感、无发闷浑浊或过度失控啸叫）。
3. `overall_score`：综合总分（1-10）。

## 胜负选择规则
- `winner` 必须为 `"A"`、`"B"` 或 `"tie"`。
- 只有当两者在听感与需求契合度上确实难分高下（综合差距 < 0.5 分）时才选 `"tie"`；只要能明确听出哪一方更贴合需求且更好听，请果断选出胜者。

请**仅输出一个合法 JSON 对象**（不要输出多余文字）：
{{
  "score_A": {{"prompt_match": 8.0, "musical_tone_quality": 8.0, "overall_score": 8.0}},
  "score_B": {{"prompt_match": 8.0, "musical_tone_quality": 8.0, "overall_score": 8.0}},
  "winner": "A",
  "reason_zh": "用 2-3 句中文具体对比 Segment 2 (A) 与 Segment 3 (B) 的听感差异、需求契合度及胜出理由。"
}}"""

    url = conn["url"].rstrip("/") + "/v1/responses"
    key = conn["key"]
    b64 = base64.b64encode(mp3_path.read_bytes()).decode("ascii")
    payload = {
        "model": ASTRA_MODEL,
        "prompt_cache_key": cache_key,
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {"type": "input_audio", "audio_url": f"data:audio/mpeg;base64,{b64}"},
                ],
            }
        ],
        "max_output_tokens": 900,
    }
    t0 = time.time()
    for attempt in range(14):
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
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.loads(r.read().decode("utf-8"))
            text = "\n".join(
                c["text"]
                for item in data.get("output", [])
                if item.get("type") == "message"
                for c in item.get("content", [])
                if "text" in c
            ).strip()
            parsed = _try_parse_json(text)
            if parsed and str(parsed.get("winner", "")).strip().lower() in ("a", "b", "tie"):
                w = str(parsed["winner"]).strip().lower()
                parsed["winner"] = w.upper() if w != "tie" else "tie"
                return {"parsed": parsed, "elapsed_s": round(time.time() - t0, 2)}
            if attempt < 13:
                payload["prompt_cache_key"] = f"{cache_key}_p{attempt}"
                time.sleep(1.0)
                continue
            raise RuntimeError(f"Unparseable ST judge JSON: {text[:240]}")
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:260]
            payload["prompt_cache_key"] = f"{cache_key}_h{attempt}"
            if e.code == 400 and "Audio input is not supported" in body and attempt < 13:
                time.sleep(0.4)
                continue
            if e.code in (429, 500, 502, 503, 504) and attempt < 13:
                time.sleep(min(20.0, 2.0 * (1.5 ** min(attempt, 5))))
                continue
            raise RuntimeError(f"ST Judge HTTP {e.code}: {body}")
        except Exception:
            payload["prompt_cache_key"] = f"{cache_key}_e{attempt}"
            if attempt < 13:
                time.sleep(min(12.0, 1.5 * (attempt + 1)))
                continue
            raise
    raise RuntimeError("Astra ST pairwise judge failed after 14 attempts")


def _bad_param_ratio(board: Optional[Dict[str, Any]], host: eng.LV2LinuxEngine) -> Tuple[int, int]:
    if not board or not board.get("blocks"):
        return 0, 0
    bad = tot = 0
    for b in board["blocks"]:
        ps = b.get("params") or {}
        try:
            meta = host.resolve(b["plugin"])
            vsyms = {p["symbol"].lower() for p in meta["ports"] if p["kind"] == eng.PORT_CTRL_IN}
            for k in ps:
                tot += 1
                if k.lower() not in vsyms:
                    bad += 1
        except Exception:
            bad += len(ps)
            tot += len(ps)
    return bad, tot


def _aggregate_matchup(
    matchup_name: str,
    left_tag: str,
    right_tag: str,
    records: List[Dict[str, Any]],
    score_keys: Tuple[str, ...],
) -> Dict[str, Any]:
    """Debias bidirectional (LR + RL) calls into exact pair win/loss/tie + absolute scores."""
    by_id: Dict[str, Dict[str, Dict[str, Any]]] = {}
    slot_picks = Counter()
    raw_counts = Counter()
    scores_l = {k: [] for k in score_keys}
    scores_r = {k: [] for k in score_keys}

    for rec in records:
        sid = rec["sample_id"]
        order = rec["order"]  # "LR" (A=left, B=right) or "RL" (A=right, B=left)
        p = rec["parsed"]
        w = p["winner"]  # "A" | "B" | "tie"
        if w == "A":
            slot_picks["slot_A"] += 1
            mapped = left_tag if order == "LR" else right_tag
        elif w == "B":
            slot_picks["slot_B"] += 1
            mapped = right_tag if order == "LR" else left_tag
        else:
            slot_picks["tie"] += 1
            mapped = "tie"
        raw_counts[mapped] += 1
        by_id.setdefault(sid, {})[order] = {"mapped": mapped, "parsed": p, "reason_zh": p.get("reason_zh", "")}

        sa, sb = p.get("score_A") or {}, p.get("score_B") or {}
        sl, sr = (sa, sb) if order == "LR" else (sb, sa)
        for k in score_keys:
            if sl.get(k) is not None:
                scores_l[k].append(float(sl[k]))
            if sr.get(k) is not None:
                scores_r[k].append(float(sr[k]))

    l_win = r_win = ties = flips = exact_same = 0
    per_sample = []
    for sid, pair in sorted(by_id.items()):
        m1 = pair["LR"]["mapped"]
        m2 = pair["RL"]["mapped"]
        if m1 == m2:
            exact_same += 1
        if (m1 == left_tag and m2 in (left_tag, "tie")) or (m2 == left_tag and m1 == "tie"):
            verdict = left_tag
            l_win += 1
        elif (m1 == right_tag and m2 in (right_tag, "tie")) or (m2 == right_tag and m1 == "tie"):
            verdict = right_tag
            r_win += 1
        else:
            verdict = "tie"
            ties += 1
            if {m1, m2} == {left_tag, right_tag}:
                flips += 1
        per_sample.append({
            "sample_id": sid,
            "LR": m1,
            "RL": m2,
            "debiased": verdict,
            "reason_LR": pair["LR"]["reason_zh"],
            "reason_RL": pair["RL"]["reason_zh"],
        })

    n_pairs = max(len(by_id), 1)
    n_calls = max(len(records), 1)
    return {
        "matchup": f"{left_tag} vs {right_tag}",
        "name": matchup_name,
        "n_samples": len(by_id),
        "n_blind_calls": len(records),
        "order_exact_consistency_pct": round(100.0 * exact_same / n_pairs, 1),
        "position_bias_check": dict(slot_picks),
        "raw_calls": {
            f"{left_tag}_pct": round(100.0 * raw_counts[left_tag] / n_calls, 1),
            f"{right_tag}_pct": round(100.0 * raw_counts[right_tag] / n_calls, 1),
            "tie_pct": round(100.0 * raw_counts["tie"] / n_calls, 1),
            "counts": dict(raw_counts),
        },
        "debiased_pairs": {
            f"{left_tag}_win": l_win,
            f"{right_tag}_win": r_win,
            "tie": ties,
            "inconsistent_flip": flips,
            f"{left_tag}_win_pct": round(100.0 * l_win / n_pairs, 1),
            f"{right_tag}_win_pct": round(100.0 * r_win / n_pairs, 1),
            "tie_pct": round(100.0 * ties / n_pairs, 1),
            f"{left_tag}_effective_wr_pct": round(100.0 * (l_win + 0.5 * ties) / n_pairs, 1),
            f"{right_tag}_effective_wr_pct": round(100.0 * (r_win + 0.5 * ties) / n_pairs, 1),
        },
        "absolute_scores_1_10": {
            left_tag: {k: round(float(np.mean(v)), 2) for k, v in scores_l.items() if v},
            right_tag: {k: round(float(np.mean(v)), 2) for k, v in scores_r.items() if v},
        },
        "per_sample": per_sample,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out-dir", default=str(ROOT / "checkpoints/eval_v12/blind_ear_judge"))
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    strips_dir = out_dir / "strips"
    strips_dir.mkdir(parents=True, exist_ok=True)

    conn = json.loads(CONN_PATH.read_text(encoding="utf-8"))
    v8_st = {r["sample_id"]: r for r in (json.loads(l) for l in (V8_DIR / "test_single_turn.jsonl").open(encoding="utf-8") if l.strip())}
    v8_mt = {r["pair_id"]: r for r in (json.loads(l) for l in (V8_DIR / "test_multi_turn.jsonl").open(encoding="utf-8") if l.strip())}

    astra_st_rows = [json.loads(l) for l in ASTRA_ST16_CKPT.open(encoding="utf-8") if l.strip()]
    astra_st16 = [r for r in astra_st_rows if r.get("task") == "single_turn"]
    astra_mt20 = [json.loads(l) for l in ASTRA_MT20_CKPT.open(encoding="utf-8") if l.strip()]
    print(f"[1/4] Loaded benchmarks: ST-16 ({len(astra_st16)}) + MT-20 ({len(astra_mt20)})", flush=True)

    # Prepare unified items
    st_items = []
    for r in astra_st16:
        src = v8_st[r["id"]]
        dk = calib.select_di_key(src.get("instrument_family", "electric guitar"), src.get("style_bucket", ""))
        ab, _ = sp_dsl.extract_board_from_text("```dsl\n" + (r["final"].get("dsl") or "") + "\n```", allow_json_fallback=True)
        st_items.append({
            "id": r["id"],
            "instrument_family": src.get("instrument_family", "electric guitar"),
            "style_bucket": src.get("style_bucket", ""),
            "di_key": dk,
            "user_prompt": src["user_prompt"].strip(),
            "gt_board": src["target_pedalboard_json"],
            "astra_board": ab,
            "astra_dsl": r["final"].get("dsl") or "",
        })

    mt_items = []
    for r in astra_mt20:
        src = v8_mt[r["pair_id"]]
        dk = r.get("di_key") or calib.select_di_key(src.get("instrument_family", "electric guitar"), src.get("style_bucket", ""))
        ab, _ = sp_dsl.extract_board_from_text("```dsl\n" + (r["final"].get("dsl") or "") + "\n```", allow_json_fallback=True)
        prev_dsl = sp_dsl.board_json_to_sp_dsl(src["prev_pedalboard_json"], omit_defaults=True)
        mt_items.append({
            "id": r["pair_id"],
            "edit_tier": src.get("edit_tier", r.get("edit_tier", "")),
            "instrument_family": src.get("instrument_family", "electric guitar"),
            "style_bucket": src.get("style_bucket", ""),
            "di_key": dk,
            "user_followup": src["user_followup"].strip(),
            "prev_board": src["prev_pedalboard_json"],
            "prev_dsl": prev_dsl,
            "gt_board": src["updated_pedalboard_json"],
            "astra_board": ab,
            "astra_dsl": r["final"].get("dsl") or "",
        })

    # === [2/4] Generate V12 GRPO (Full-121 Static Prefix) & V11 GRPO (GearRAG v2.5 K=10) ===
    print("[2/4] Generating V12 GRPO (Full-121) & V11 GRPO (GearRAG v2.5 K=10) on ST-16 + MT-20 ...", flush=True)
    cat = DenseCatalogV12(CARD_DIR_V25)
    tok12 = AutoTokenizer.from_pretrained(str(V12_MODEL))
    m12 = AutoModelForCausalLM.from_pretrained(str(V12_MODEL), dtype=torch.bfloat16, attn_implementation="sdpa").to(args.device).eval()
    runner12 = StaticPrefixGenerator(m12, tok12, cat.canonical_system_prompt(max_k=8))
    for it in st_items:
        txt, _, _, _ = runner12.generate_greedy([{"role": "user", "content": it["user_prompt"]}], max_new_tokens=640)
        b, _ = sp_dsl.extract_board_from_text(txt, allow_json_fallback=False)
        it["v12_board"] = b
        it["v12_dsl"] = sp_dsl.extract_sp_dsl_code(txt) or ""
    for it in mt_items:
        u_msg = f"当前 LV2 音色链：\n```dsl\n{it['prev_dsl']}\n```\n\n修改需求：{it['user_followup']}"
        txt, _, _, _ = runner12.generate_greedy([{"role": "user", "content": u_msg}], max_new_tokens=560)
        b, _ = sp_dsl.extract_board_from_text(txt, allow_json_fallback=False)
        it["v12_board"] = b
        it["v12_dsl"] = sp_dsl.extract_sp_dsl_code(txt) or ""
    del runner12, m12
    torch.cuda.empty_cache()

    rag25 = SlotStratifiedGearRAG(CARD_DIR_V25)
    tok11 = AutoTokenizer.from_pretrained(str(V11_MODEL))
    m11 = AutoModelForCausalLM.from_pretrained(str(V11_MODEL), dtype=torch.bfloat16, attn_implementation="sdpa").to(args.device).eval()
    st11_msgs = []
    for it in st_items:
        inst = "bass" if "bass" in it["instrument_family"].lower() else "guitar"
        cards = rag25.retrieve_scratch(it["user_prompt"], instrument=inst, k=10, include_l0=True)
        sys_p = format_card_system_prompt(rag25, cards, include_l0=True, max_knobs=6)
        st11_msgs.append([{"role": "system", "content": sys_p}, {"role": "user", "content": it["user_prompt"]}])
    st11_outs = _generate_batch(m11, tok11, st11_msgs, max_new_tokens=640, batch_size=8)
    for it, txt in zip(st_items, st11_outs):
        b, _ = sp_dsl.extract_board_from_text(txt, allow_json_fallback=False)
        it["v11_board"] = b
        it["v11_dsl"] = sp_dsl.extract_sp_dsl_code(txt) or ""

    mt11_msgs = []
    for it in mt_items:
        inst = "bass" if "bass" in it["instrument_family"].lower() else "guitar"
        cards = rag25.retrieve_multiturn(it["user_followup"], _board_plugins(it["prev_board"]), instrument=inst, k_add=3, max_total=10)
        sys_p = format_card_system_prompt(rag25, cards, include_l0=True, max_knobs=6)
        u_msg = f"当前 LV2 音色链：\n```dsl\n{it['prev_dsl']}\n```\n\n修改需求：{it['user_followup']}"
        mt11_msgs.append([{"role": "system", "content": sys_p}, {"role": "user", "content": u_msg}])
    mt11_outs = _generate_batch(m11, tok11, mt11_msgs, max_new_tokens=560, batch_size=8)
    for it, txt in zip(mt_items, mt11_outs):
        b, _ = sp_dsl.extract_board_from_text(txt, allow_json_fallback=False)
        it["v11_board"] = b
        it["v11_dsl"] = sp_dsl.extract_sp_dsl_code(txt) or ""
    del m11
    torch.cuda.empty_cache()

    # === [3/4] Calibrated LV2 Render + Objective Metrics (CLAP / MR-STFT / MelAW) + Strip Building ===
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
        if hasattr(e1, "pooler_output"): e1 = e1.pooler_output
        if hasattr(e2, "pooler_output"): e2 = e2.pooler_output
        return float((torch.nn.functional.normalize(e1.float(), dim=-1) * torch.nn.functional.normalize(e2.float(), dim=-1)).sum().item())

    def _render_and_score_set(items: List[Dict[str, Any]], kind: str) -> Dict[str, Any]:
        obj = {m: {"ok": 0, "n": len(items), "bad_p": 0, "tot_p": 0, "mr": [], "mel": [], "clap": []} for m in ("v12", "v11", "astra")}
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

            for m in ("v12", "v11", "astra"):
                b = it[f"{m}_board"]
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

    obj_st16 = _render_and_score_set(st_items, "st")
    obj_mt20 = _render_and_score_set(mt_items, "mt")
    del clap_m
    torch.cuda.empty_cache()
    print(f"  Objective ST-16: {obj_st16}", flush=True)
    print(f"  Objective MT-20: {obj_mt20}", flush=True)

    # === [4/4] Run all 4 Bidirectional Debiased Blind-Ear Astra 6.3 Judge Matchups ===
    print("[4/4] Running 4 bidirectional debiased blind-ear Astra 6.3 judge matchups (144 calls) ...", flush=True)

    def _run_matchup(
        name: str,
        kind: str,
        items: List[Dict[str, Any]],
        left_tag: str,
        right_tag: str,
    ) -> Dict[str, Any]:
        jobs = []
        for it in items:
            rl = it[f"{left_tag}_render"]
            rr = it[f"{right_tag}_render"]
            if not (rl.get("ok") and rr.get("ok")):
                print(f"  [WARN {name}] Skipping {it['id']} (render failed: {left_tag}={rl.get('ok')} {right_tag}={rr.get('ok')})", flush=True)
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
                    "cache_key": f"v12blind_{name}_{it['id']}_{order}",
                })

        def _exec(j: Dict[str, Any]) -> Dict[str, Any]:
            if kind == "st":
                res = call_astra_st_pairwise_judge(conn, j["inst_lbl"], j["text"], j["mp3_p"], j["cache_key"])
            else:
                res = call_astra_pairwise_judge(conn, j["inst_lbl"], j["text"], j["mp3_p"], j["cache_key"])
            return {"sample_id": j["sample_id"], "order": j["order"], "parsed": res["parsed"], "elapsed_s": res["elapsed_s"]}

        t_m = time.time()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            recs = list(pool.map(_exec, jobs))

        skeys = ("prompt_match", "musical_tone_quality", "overall_score") if kind == "st" else (
            "instruction_adherence", "untouched_preservation", "musical_tone_quality", "overall_score"
        )
        agg = _aggregate_matchup(name, left_tag, right_tag, recs, skeys)
        agg["elapsed_s"] = round(time.time() - t_m, 1)
        (out_dir / f"{name}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")
        dp = agg["debiased_pairs"]
        sc = agg["absolute_scores_1_10"]
        print(
            f"  [{name}] {dp[f'{left_tag}_win']}W / {dp[f'{right_tag}_win']}L / {dp['tie']}T "
            f"(eff WR: {left_tag}={dp[f'{left_tag}_effective_wr_pct']}% vs {right_tag}={dp[f'{right_tag}_effective_wr_pct']}%) | "
            f"consistency={agg['order_exact_consistency_pct']}% | overall: {left_tag}={sc[left_tag].get('overall_score')} vs {right_tag}={sc[right_tag].get('overall_score')} ({agg['elapsed_s']}s)",
            flush=True,
        )
        return agg

    m_mt_astra = _run_matchup("MT20__v12_vs_astra", "mt", mt_items, "v12", "astra")
    m_mt_v11 = _run_matchup("MT20__v12_vs_v11", "mt", mt_items, "v12", "v11")
    m_st_astra = _run_matchup("ST16__v12_vs_astra", "st", st_items, "v12", "astra")
    m_st_v11 = _run_matchup("ST16__v12_vs_v11", "st", st_items, "v12", "v11")

    report = {
        "elapsed_s": round(time.time() - t0, 1),
        "judge_model": ASTRA_MODEL,
        "models": {
            "v12": str(V12_MODEL),
            "v11": str(V11_MODEL),
            "astra_st16": str(ASTRA_ST16_CKPT),
            "astra_mt20": str(ASTRA_MT20_CKPT),
        },
        "objective_paired": {"ST16": obj_st16, "MT20": obj_mt20},
        "blind_ear_matchups": {
            "MT20__v12_vs_astra": m_mt_astra,
            "MT20__v12_vs_v11": m_mt_v11,
            "ST16__v12_vs_astra": m_st_astra,
            "ST16__v12_vs_v11": m_st_v11,
        },
    }
    out_json = out_dir / "v12_blind_ear_judge_summary.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nALL DONE! Saved summary -> {out_json} in {report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
