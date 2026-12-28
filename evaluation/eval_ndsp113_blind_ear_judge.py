#!/usr/bin/env python3
"""Rigorous Bidirectional Debiased Blind-Ear Audio-LALM-as-a-Judge for Neural DSP 113-Device Evaluation.

Uses `gpt-6.3-astra` listening BLIND to 48 kHz loudness-matched (-18.0 dBFS Active-Body RMS)
3-segment MP3 strips `[DRY DI] -- 0.5s -- [Candidate A] -- 0.5s -- [Candidate B]` with full
bidirectional order swap (LR + RL) to eliminate position bias.

Evaluates 5 headline pairwise matchups across all 16 Suite-S real guitarist prompts:
  1. `V13_NDSP_R2_vs_Astra63`:   PedaLM V13_GRPO (0.6B, NDSP zero-shot R2) vs Astra 6.3 (Frontier, NDSP)
  2. `V13_NDSP_R2_vs_DeepSeek`:  PedaLM V13_GRPO (0.6B, NDSP zero-shot R2) vs DeepSeek V4.1 (Frontier, NDSP)
  3. `V13_NDSP_R2_vs_LV2Ref`:    PedaLM V13_GRPO (0.6B, Unseen NDSP R2)    vs Trained_121_LV2_Ref (0.6B, In-Domain LV2)
  4. `V141_NDSP_R3_vs_Astra63`:  PedaLM V14.1_VarBind (0.6B, Full v2.5 R3) vs Astra 6.3 (Frontier, NDSP)
  5. `V141_NDSP_R3_vs_V141_R2`:  PedaLM V14.1_VarBind (Full v2.5 R3)       vs V14.1_VarBind (Stripped R2)

Reports BOTH:
  - Head-to-Head on mutually valid rendered pairs (`h2h_valid`)
  - Overall on all 16 prompts (`overall_16`, where an unrendered/truncated failure loses to a valid render)
  - Order consistency %, position bias check (slot A vs slot B), and absolute 1-10 scores!
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import random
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
import soundfile as sf

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_level_calib as calib  # type: ignore
from eval_astra_mt20_fair_and_judge import (  # type: ignore
    ASTRA_MODEL,
    CONN_PATH,
    _try_parse_json,
    write_mp3_stereo,
)
from eval_ndsp113_zeroshot_gpu import build_suite_s_ndsp113_scratch  # type: ignore
from synth_v13_acoustic_tournament import get_usage_usd  # type: ignore

PROXY_URL = "http://127.0.0.1:7890"
DRY_DIR = ROOT / "checkpoints/eval_ndsp113/dry_di_wavs"
LV2_DIR = ROOT / "checkpoints/eval_ndsp113/lv2_ref_wavs"
R2_DIR = ROOT / "checkpoints/eval_ndsp113_realhw/ndsp_wavs"
R3_DIR = ROOT / "checkpoints/eval_ndsp113_v25full/ndsp_wavs"
R4_DIR = ROOT / "checkpoints/eval_ndsp113_v25compact/ndsp_wavs"


def _load_lr(p: Path) -> Tuple[np.ndarray, int]:
    arr, sr = sf.read(str(p), dtype="float32")
    if arr.ndim == 1:
        return np.stack([arr, arr], axis=0), int(sr)
    return arr.T, int(sr)


def make_blind_strip(dry_lr: np.ndarray, a_lr: np.ndarray, b_lr: np.ndarray, sr: int, out_mp3: Path) -> None:
    """Create loudness-matched (-18.0 dBFS Active-Body RMS) 3-segment blind strip preserving full tails."""
    def _prep(x: np.ndarray) -> np.ndarray:
        # Cap at 5.5s max so tails are preserved while audio remains concise
        x = x[:, : int(5.5 * sr)]
        dur = x.shape[1] / float(sr)
        act_sec = max(1.5, min(3.8, dur - 1.2))
        return calib.loudness_norm_body_stereo(x, sr=sr, act_sec=act_sec, target_rms_db=-18.0)

    sd = _prep(dry_lr)
    sa = _prep(a_lr)
    sb = _prep(b_lr)
    gap = np.zeros((2, int(0.50 * sr)), dtype=np.float32)
    write_mp3_stereo(np.concatenate([sd, gap, sa, gap, sb], axis=1), sr, out_mp3)


def call_astra_blind_judge_proxy(
    conn: Dict[str, str],
    user_prompt: str,
    mp3_path: Path,
    cache_key: str,
) -> Dict[str, Any]:
    """Strictly BLIND audio-only pairwise preference judge via Clash proxy."""
    prompt = f"""你是一位经验丰富的电吉他母带与商业音色制作评审专家。请**仅凭耳朵听附带的真实录音音频**，对两位匿名音色工程师（Candidate A 与 Candidate B）根据乐手需求从同一条干琴声调制出的音色做客观盲听评判与胜负选择。

## 试听音频结构（三段均已严格等响度对齐至 -18.0 dBFS Active-Body RMS，中间各间隔 0.5 秒静音）
- **Segment 1（第 1 段）**：DRY DI 原始未处理电吉他干声（参考底子）
- **Segment 2（第 2 段）**：Candidate A 调制的音色（含完整尾音）
- **Segment 3（第 3 段）**：Candidate B 调制的音色（含完整尾音）

## 乐手音色需求
- 乐器：电吉他 (Electric Guitar)
- 目标描述：{user_prompt}

## 评审维度（1-10 分，精确到 0.5 分）
1. `prompt_match`：音色风格、失真度/清音净空、频段明暗、空间干湿及负向约束（如“绝对不要混响/不要延迟/干爽贴脸”等）是否准确契合乐手描述。
2. `musical_tone_quality`：音色本身的真实感、箱体自然度、拨弦动态、清晰度与可演奏性（无刺耳数码毛刺、无假塑料感、无发闷浑浊或过度失控）。
3. `overall_score`：综合总分（1-10）。

## 胜负选择规则
- `winner` 必须为 `"A"`、`"B"` 或 `"tie"`。
- 只有当两者在听感与需求契合度上确实难分高下（综合差距 < 0.5 分）时才选 `"tie"`；只要能明确听出哪一方更贴合需求且更好听，请果断选出胜者。

请**仅输出一个合法 JSON 对象**（不要输出多余文字）：
{{
  "score_A": {{"prompt_match": 8.0, "musical_tone_quality": 8.0, "overall_score": 8.0}},
  "score_B": {{"prompt_match": 7.5, "musical_tone_quality": 7.5, "overall_score": 7.5}},
  "winner": "A",
  "reason_zh": "一句话说明胜出方的核心听感优势（如失真紧实度、干爽约束遵从度、箱体真实感或空间层次）"
}}"""

    b64 = base64.b64encode(mp3_path.read_bytes()).decode("ascii")
    url = conn["url"].rstrip("/") + "/v1/responses"
    key = conn["key"]
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": PROXY_URL, "https": PROXY_URL})
    )
    t0 = time.time()
    last_err = ""
    for attempt in range(22):
        payload = {
            "model": ASTRA_MODEL,
            "prompt_cache_key": f"{cache_key}_a{attempt}_{random.randint(100, 999)}",
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": prompt},
                        {"type": "input_audio", "audio_url": f"data:audio/mpeg;base64,{b64}"},
                    ],
                }
            ],
            "max_output_tokens": 550,
        }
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
            with opener.open(req, timeout=120) as r:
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
            last_err = f"Unparseable JSON: {text[:180]}"
            time.sleep(0.8)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:220]
            last_err = f"HTTP {e.code}: {body}"
            if e.code == 400 and "Audio input is not supported" in body:
                time.sleep(0.35)
                continue
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(min(15.0, 1.5 * (1.4 ** min(attempt, 6))))
                continue
            time.sleep(1.2)
        except Exception as e:
            last_err = repr(e)
            time.sleep(min(10.0, 1.2 * (attempt + 1)))
    raise RuntimeError(f"Astra blind judge failed after 22 attempts: {last_err}")


def aggregate_matchup(
    name: str,
    left_tag: str,
    right_tag: str,
    all_case_ids: List[str],
    records: List[Dict[str, Any]],
    missing_sides: Dict[str, Tuple[bool, bool]],
) -> Dict[str, Any]:
    skeys = ("prompt_match", "musical_tone_quality", "overall_score")
    by_id: Dict[str, Dict[str, Dict[str, Any]]] = {}
    slot_picks = Counter()
    scores_l = {k: [] for k in skeys}
    scores_r = {k: [] for k in skeys}

    for rec in records:
        sid = rec["sample_id"]
        order = rec["order"]
        p = rec["parsed"]
        w = p["winner"]
        if w == "A":
            slot_picks["slot_A"] += 1
            mapped = left_tag if order == "LR" else right_tag
        elif w == "B":
            slot_picks["slot_B"] += 1
            mapped = right_tag if order == "LR" else left_tag
        else:
            slot_picks["tie"] += 1
            mapped = "tie"
        by_id.setdefault(sid, {})[order] = {
            "mapped": mapped,
            "parsed": p,
            "reason_zh": p.get("reason_zh", ""),
        }
        sa, sb = p.get("score_A") or {}, p.get("score_B") or {}
        sl, sr = (sa, sb) if order == "LR" else (sb, sa)
        for k in skeys:
            if sl.get(k) is not None:
                scores_l[k].append(float(sl[k]))
            if sr.get(k) is not None:
                scores_r[k].append(float(sr[k]))

    l_win = r_win = ties = flips = exact_same = 0
    l_tech = r_tech = both_miss = 0
    per_case = []

    for sid in all_case_ids:
        has_l, has_r = missing_sides[sid]
        if not (has_l and has_r):
            if has_l and not has_r:
                l_tech += 1
                per_case.append({"id": sid, "verdict": left_tag, "note": f"{right_tag}_render_failed"})
            elif has_r and not has_l:
                r_tech += 1
                per_case.append({"id": sid, "verdict": right_tag, "note": f"{left_tag}_render_failed"})
            else:
                both_miss += 1
                per_case.append({"id": sid, "verdict": "tie", "note": "both_failed"})
            continue

        pair = by_id[sid]
        m1, m2 = pair["LR"]["mapped"], pair["RL"]["mapped"]
        if m1 == m2:
            exact_same += 1
        if (m1 == left_tag and m2 in (left_tag, "tie")) or (m2 == left_tag and m1 == "tie"):
            verdict = left_tag
            l_win += 1
        elif (m1 == right_tag and m2 in (right_tag, "tie")) or (m2 == right_tag and m1 == "tie"):
            verdict = right_tag
            r_win += 1
        elif m1 == "tie" and m2 == "tie":
            verdict = "tie"
            ties += 1
        else:
            verdict = "tie_flip"
            ties += 1
            flips += 1

        # Mean overall score across LR and RL for this case
        l_ov = np.mean([
            float(pair["LR"]["parsed"]["score_A"]["overall_score"]),
            float(pair["RL"]["parsed"]["score_B"]["overall_score"]),
        ])
        r_ov = np.mean([
            float(pair["LR"]["parsed"]["score_B"]["overall_score"]),
            float(pair["RL"]["parsed"]["score_A"]["overall_score"]),
        ])
        per_case.append({
            "id": sid,
            "verdict": verdict,
            "lr": m1,
            "rl": m2,
            f"{left_tag}_overall": round(float(l_ov), 2),
            f"{right_tag}_overall": round(float(r_ov), 2),
            "reason_lr": pair["LR"]["reason_zh"],
            "reason_rl": pair["RL"]["reason_zh"],
        })

    n_h2h = l_win + r_win + ties
    l_eff_h2h = round(100.0 * (l_win + 0.5 * ties) / max(1, n_h2h), 1)
    r_eff_h2h = round(100.0 * (r_win + 0.5 * ties) / max(1, n_h2h), 1)
    l_dec_h2h = round(100.0 * l_win / max(1, l_win + r_win), 1) if (l_win + r_win) else 50.0

    n_all = len(all_case_ids)
    l_all = l_win + l_tech
    r_all = r_win + r_tech
    t_all = ties + both_miss
    l_eff_all = round(100.0 * (l_all + 0.5 * t_all) / max(1, n_all), 1)
    r_eff_all = round(100.0 * (r_all + 0.5 * t_all) / max(1, n_all), 1)

    return {
        "matchup": name,
        "left": left_tag,
        "right": right_tag,
        "h2h_valid": {
            "n": n_h2h,
            f"{left_tag}_win": l_win,
            f"{right_tag}_win": r_win,
            "tie": ties,
            "flip_ties": flips,
            f"{left_tag}_eff_wr_pct": l_eff_h2h,
            f"{right_tag}_eff_wr_pct": r_eff_h2h,
            f"{left_tag}_decisive_wr_pct": l_dec_h2h,
        },
        "overall_16": {
            "n": n_all,
            f"{left_tag}_win": l_all,
            f"{right_tag}_win": r_all,
            "tie": t_all,
            f"{left_tag}_tech_win": l_tech,
            f"{right_tag}_tech_win": r_tech,
            f"{left_tag}_eff_wr_pct": l_eff_all,
            f"{right_tag}_eff_wr_pct": r_eff_all,
        },
        "order_exact_consistency_pct": round(100.0 * exact_same / max(1, n_h2h), 1),
        "position_slot_picks": dict(slot_picks),
        "absolute_scores_1_10": {
            left_tag: {k: round(float(np.mean(scores_l[k])), 2) if scores_l[k] else None for k in skeys},
            right_tag: {k: round(float(np.mean(scores_r[k])), 2) if scores_r[k] else None for k in skeys},
        },
        "per_case": per_case,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ROOT / "checkpoints/eval_ndsp113_blind_judge")
    ap.add_argument("--out-name", default="ndsp113_blind_ear_winrates.json")
    ap.add_argument("--suite", choices=("base", "r4"), default="base")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    strips_dir = args.out_dir / "strips"
    strips_dir.mkdir(parents=True, exist_ok=True)

    conn = json.loads(CONN_PATH.read_text(encoding="utf-8"))
    u_start = get_usage_usd(conn)
    cases_s = build_suite_s_ndsp113_scratch()
    case_ids = [c["id"] for c in cases_s]

    # Map model aliases to (wav_dir, filename_prefix)
    MODELS: Dict[str, Tuple[Path, str]] = {
        "V13_NDSP_R2": (R2_DIR, "V13_GRPO__S_scratch_trie"),
        "V141_NDSP_R2": (R2_DIR, "V14.1_VarBind__S_scratch_trie"),
        "V141_NDSP_R3": (R3_DIR, "V14.1_VarBind__S_scratch_trie"),
        "V13_NDSP_R4": (R4_DIR, "V13_GRPO__S_scratch_trie"),
        "V14_NDSP_R4": (R4_DIR, "V14_GRPO_v2__S_scratch_trie"),
        "V141_NDSP_R4": (R4_DIR, "V14.1_VarBind__S_scratch_trie"),
        "Astra63_NDSP": (R2_DIR, "Astra_6.3__S_scratch_free"),
        "DeepSeek_NDSP": (R2_DIR, "DeepSeek_V4.1__S_scratch_free"),
        "LV2_Ref": (LV2_DIR, "LV2_Ref"),
    }

    if args.suite == "r4":
        MATCHUPS = [
            ("R4M1__V141_R4_vs_Astra63", "V141_NDSP_R4", "Astra63_NDSP"),
            ("R4M2__V14_R4_vs_Astra63", "V14_NDSP_R4", "Astra63_NDSP"),
            ("R4M3__V141_R4_vs_LV2Ref", "V141_NDSP_R4", "LV2_Ref"),
            ("R4M4__V141_R4_vs_V141_R3", "V141_NDSP_R4", "V141_NDSP_R3"),
        ]
    else:
        MATCHUPS = [
            ("M1__V13_R2_vs_Astra63", "V13_NDSP_R2", "Astra63_NDSP"),
            ("M2__V13_R2_vs_DeepSeek", "V13_NDSP_R2", "DeepSeek_NDSP"),
            ("M3__V13_R2_vs_LV2Ref", "V13_NDSP_R2", "LV2_Ref"),
            ("M4__V141_R3_vs_Astra63", "V141_NDSP_R3", "Astra63_NDSP"),
            ("M5__V141_R3_vs_V141_R2", "V141_NDSP_R3", "V141_NDSP_R2"),
        ]

    # Preload dry DIs
    dry_cache: Dict[str, Tuple[np.ndarray, int]] = {}
    for c in cases_s:
        dk = c["di"]
        if dk not in dry_cache:
            dry_cache[dk] = _load_lr(DRY_DIR / f"{dk}.wav")

    results: Dict[str, Any] = {}
    for mname, ltag, rtag in MATCHUPS:
        tm = time.time()
        ckpt_p = args.out_dir / f"ckpt_{mname}.jsonl"
        done_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
        if ckpt_p.exists():
            for line in ckpt_p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    done_map[(r["sample_id"], r["order"])] = r

        ldir, lpref = MODELS[ltag]
        rdir, rpref = MODELS[rtag]
        missing_sides: Dict[str, Tuple[bool, bool]] = {}
        jobs: List[Dict[str, Any]] = []

        for c in cases_s:
            cid = c["id"]
            lp = ldir / f"{lpref}__{cid}.wav"
            rp = rdir / f"{rpref}__{cid}.wav"
            has_l, has_r = lp.exists(), rp.exists()
            missing_sides[cid] = (has_l, has_r)
            if not (has_l and has_r):
                continue
            l_arr, l_sr = _load_lr(lp)
            r_arr, r_sr = _load_lr(rp)
            d_arr, d_sr = dry_cache[c["di"]]
            assert l_sr == r_sr == d_sr == 48000
            for order, (a_arr, b_arr) in (("LR", (l_arr, r_arr)), ("RL", (r_arr, l_arr))):
                if (cid, order) in done_map:
                    continue
                mp3_p = strips_dir / f"{mname}__{cid}__{order}.mp3"
                if not mp3_p.exists():
                    make_blind_strip(d_arr, a_arr, b_arr, 48000, mp3_p)
                jobs.append({
                    "sample_id": cid,
                    "order": order,
                    "prompt": c["q"],
                    "mp3_p": mp3_p,
                    "cache_key": f"ndsp113j_{mname}_{cid}_{order}",
                })

        def _exec(j: Dict[str, Any]) -> Dict[str, Any]:
            res = call_astra_blind_judge_proxy(conn, j["prompt"], j["mp3_p"], j["cache_key"])
            return {
                "sample_id": j["sample_id"],
                "order": j["order"],
                "parsed": res["parsed"],
                "elapsed_s": res["elapsed_s"],
            }

        if jobs:
            print(f"\n[{mname}] Running {len(jobs)} blind audio judge calls (workers={args.workers})...", flush=True)
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                new_recs = list(ex.map(_exec, jobs))
            for r in new_recs:
                done_map[(r["sample_id"], r["order"])] = r
            ckpt_p.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in done_map.values()) + "\n",
                encoding="utf-8",
            )

        agg = aggregate_matchup(mname, ltag, rtag, case_ids, list(done_map.values()), missing_sides)
        agg["elapsed_s"] = round(time.time() - tm, 1)
        results[mname] = agg

        h = agg["h2h_valid"]
        o = agg["overall_16"]
        sc = agg["absolute_scores_1_10"]
        print(
            f"  ==> [{mname}] H2H(n={h['n']}): {h[f'{ltag}_win']}W/{h[f'{rtag}_win']}L/{h['tie']}T "
            f"(eff WR {ltag}={h[f'{ltag}_eff_wr_pct']}% vs {rtag}={h[f'{rtag}_eff_wr_pct']}%) | "
            f"ALL16: {o[f'{ltag}_win']}W/{o[f'{rtag}_win']}L/{o['tie']}T (eff WR {o[f'{ltag}_eff_wr_pct']}%) | "
            f"cons={agg['order_exact_consistency_pct']}% | overall: {ltag}={sc[ltag]['overall_score']} vs {rtag}={sc[rtag]['overall_score']} ({agg['elapsed_s']}s)",
            flush=True,
        )

    u_end = get_usage_usd(conn)
    spent = round(u_end - u_start, 4) if (u_end is not None and u_start is not None) else None
    out_json = args.out_dir / args.out_name
    out_json.write_text(
        json.dumps(
            {
                "elapsed_s": round(time.time() - t0, 1),
                "judge_model": ASTRA_MODEL,
                "astra_spent_usd": spent,
                "matchups": results,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nALL 5 MATCHUPS DONE in {time.time()-t0:.1f}s | Astra spent=${spent} -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
