#!/usr/bin/env python3
"""45-Second Quantitative Calibration of Ultra-Lean Micro-Astra Ear Verifier (1x vs 2-Pack).

Benchmarks exact API token cost AND ear discrimination accuracy on the 32 ST-16 chains
(16 V12 + 16 DeepSeek) that already have full 13s bidirectional pairwise Astra blind-ear scores!
Compares:
  - `Micro-Astra-1x`:    1 call/chain, 2.8s final MP3 (-18 dBFS), ~85 text in toks, ~40 out toks.
  - `Micro-Astra-2pack`: 0.5 call/chain, 2 independent chains packed in one 6.0s MP3!
"""
from __future__ import annotations

import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_level_calib as calib  # type: ignore
import sp_dsl  # type: ignore
from eval_astra_mt20_fair_and_judge import (  # type: ignore
    ASTRA_MODEL,
    CONN_PATH as ASTRA_CONN_PATH,
    _try_parse_json,
    write_mp3_stereo,
)
from eval_surrogate_vs_astra_cot import _pearson, _spearman  # type: ignore
from eval_v10_card_suite import V8_DIR, _load_jsonl  # type: ignore

VS_DS_SUMMARY = ROOT / "checkpoints/eval_v12/vs_deepseek/v12_vs_deepseek_summary.json"
ST_JSONL = ROOT / "checkpoints/eval_v12/vs_deepseek/ST16__v12_vs_ds.jsonl"


def call_micro_astra(conn: Dict[str, str], prompt: str, mp3_path: Path, cache_key: str, max_out: int = 160) -> Dict[str, Any]:
    url = conn["url"].rstrip("/") + "/v1/responses"
    key = conn["key"]
    b64 = base64.b64encode(mp3_path.read_bytes()).decode("ascii")
    payload = {
        "model": ASTRA_MODEL,
        "reasoning": {"effort": "low"},
        "prompt_cache_key": cache_key,
        "input": [{
            "role": "user",
            "content": [
                {"type": "input_text", "text": prompt},
                {"type": "input_audio", "audio_url": f"data:audio/mpeg;base64,{b64}"},
            ],
        }],
        "max_output_tokens": max_out,
    }
    t0 = time.time()
    for attempt in range(10):
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "curl/8.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                data = json.loads(r.read().decode("utf-8"))
            text = "\n".join(
                c["text"]
                for item in data.get("output", [])
                if item.get("type") == "message"
                for c in item.get("content", [])
                if "text" in c
            ).strip()
            parsed = _try_parse_json(text)
            if parsed is not None:
                return {
                    "ok": True,
                    "parsed": parsed,
                    "usage": data.get("usage") or {},
                    "elapsed_s": round(time.time() - t0, 2),
                }
            payload["prompt_cache_key"] = f"{cache_key}_p{attempt}"
            time.sleep(0.5)
        except urllib.error.HTTPError as e:
            payload["prompt_cache_key"] = f"{cache_key}_h{attempt}"
            if e.code in (400, 429, 500, 502, 503, 504) and attempt < 9:
                time.sleep(min(12.0, 1.2 * (1.4 ** min(attempt, 5))))
                continue
            return {"ok": False, "error": f"HTTP {e.code}", "parsed": None, "usage": {}}
        except Exception as e:
            payload["prompt_cache_key"] = f"{cache_key}_e{attempt}"
            if attempt < 9:
                time.sleep(1.5)
                continue
            return {"ok": False, "error": repr(e), "parsed": None, "usage": {}}
    return {"ok": False, "error": "max_retries", "parsed": None, "usage": {}}


def _clip_28s_norm(audio_lr: np.ndarray, sr: int, act_sec: float) -> np.ndarray:
    """Loudness-normalized (-18 dBFS) compact 2.8s clip: 2.1s active body + 0.7s tail (if available)."""
    norm = calib.loudness_norm_body_stereo(audio_lr, sr=sr, act_sec=act_sec, target_rms_db=-18.0)
    n_body = min(int(2.1 * sr), int(act_sec * sr))
    n_tail = int(0.7 * sr)
    tail_start = int(act_sec * sr)
    if norm.shape[1] >= tail_start + n_tail:
        # Smooth 15ms crossfade between body slice and tail so reverb/delay decay is audible in 2.8s!
        cf = int(0.015 * sr)
        b_seg = norm[:, :n_body].copy()
        t_seg = norm[:, tail_start : tail_start + n_tail].copy()
        fade = np.linspace(0.0, 1.0, cf, dtype=np.float32)[None, :]
        b_seg[:, -cf:] = b_seg[:, -cf:] * (1.0 - fade) + t_seg[:, :cf] * fade
        return np.concatenate([b_seg, t_seg[:, cf:]], axis=1)
    return norm[:, : int(2.8 * sr)]


def _eval_preds(rows: List[Dict[str, Any]], scores: List[float], oks: List[int]) -> Dict[str, Any]:
    y_gt = [r["astra_gt"] for r in rows]
    by_sid: Dict[str, Dict[str, Tuple[float, float]]] = {}
    for r, pv in zip(rows, scores):
        by_sid.setdefault(r["id"], {})[r["tag"]] = (r["astra_gt"], pv)
    pw_ok = pw_tot = pw_tie = 0
    for sid, dp in by_sid.items():
        gd = dp["ds"][0] - dp["v12"][0]
        pd = dp["ds"][1] - dp["v12"][1]
        if abs(gd) >= 0.25:
            pw_tot += 1
            if abs(pd) < 1e-6:
                pw_tie += 1
            elif (gd > 0 and pd > 0) or (gd < 0 and pd < 0):
                pw_ok += 1

    gt_bot8 = set(np.argsort(y_gt)[:8].tolist())
    pr_bot8 = set(np.argsort(scores)[:8].tolist())

    kept_gt = [y_gt[i] for i in range(len(rows)) if scores[i] >= 8.0 and oks[i] == 1]
    rej_gt = [y_gt[i] for i in range(len(rows)) if not (scores[i] >= 8.0 and oks[i] == 1)]
    return {
        "spearman_rho": _spearman(scores, y_gt),
        "pearson_r": _pearson(scores, y_gt),
        "pairwise_agree_pct": round(100.0 * (pw_ok + 0.5 * pw_tie) / max(pw_tot, 1), 1),
        "pairwise_strict_ok": f"{pw_ok}/{pw_tot} (ties={pw_tie})",
        "bottom25_bad_recall_pct": round(100.0 * len(gt_bot8 & pr_bot8) / 8.0, 1),
        "filter_s8_keep_n": len(kept_gt),
        "filter_s8_kept_mean_gt": round(float(np.mean(kept_gt)), 2) if kept_gt else None,
        "filter_s8_rej_mean_gt": round(float(np.mean(rej_gt)), 2) if rej_gt else None,
        "mean_pred_v12": round(float(np.mean([scores[i] for i, r in enumerate(rows) if r["tag"] == "v12"])), 2),
        "mean_pred_ds": round(float(np.mean([scores[i] for i, r in enumerate(rows) if r["tag"] == "ds"])), 2),
    }


def main() -> None:
    t0 = time.time()
    out_dir = ROOT / "checkpoints/eval_v12/micro_astra_calib"
    mp3_dir = out_dir / "mp3"
    mp3_dir.mkdir(parents=True, exist_ok=True)

    conn = json.loads(ASTRA_CONN_PATH.read_text(encoding="utf-8"))
    vs_ds = json.loads(VS_DS_SUMMARY.read_text(encoding="utf-8"))
    v8_st = {r["sample_id"]: r for r in _load_jsonl(V8_DIR / "test_single_turn.jsonl")}

    gt_map: Dict[Tuple[str, str], List[float]] = {}
    for line in ST_JSONL.open(encoding="utf-8"):
        if not line.strip():
            continue
        rec = json.loads(line)
        sid, order, p = rec["sample_id"], rec["order"], rec["parsed"]
        sa = float((p.get("score_A") or {}).get("overall_score", 7.5))
        sb = float((p.get("score_B") or {}).get("overall_score", 7.5))
        sv, sd = (sa, sb) if order == "LR" else (sb, sa)
        gt_map.setdefault((sid, "v12"), []).append(sv)
        gt_map.setdefault((sid, "ds"), []).append(sd)

    rows = []
    for row in vs_ds["st16_dsls"]:
        sid = row["id"]
        src = v8_st[sid]
        inst = "电贝斯" if "bass" in src.get("instrument_family", "").lower() else "电吉他"
        dk = calib.select_di_key(src.get("instrument_family", "electric guitar"), src.get("style_bucket", ""))
        for tag in ("v12", "ds"):
            b, _ = sp_dsl.extract_board_from_text("```dsl\n" + row[tag] + "\n```", allow_json_fallback=False)
            rr = calib.validate_and_render_calibrated(b, di_key=dk, input_trim_db=0.0)
            clip = _clip_28s_norm(rr["audio"], sr=48000, act_sec=rr["act_sec"])
            mp3_p = mp3_dir / f"{sid}__{tag}.mp3"
            write_mp3_stereo(clip, 48000, mp3_p)
            rows.append({
                "id": sid, "tag": tag, "inst": inst, "prompt": row["prompt"],
                "clip": clip, "mp3": mp3_p, "astra_gt": float(np.mean(gt_map[(sid, tag)])),
            })
    print(f"[1/3] Rendered 32 compact 2.8s clips in {time.time()-t0:.1f}s", flush=True)

    # === Mode A: Micro-Astra-1x (1 call per chain) ===
    t1 = time.time()
    def _call_1x(r):
        p = (
            f"你是严苛的电吉他/贝斯母带裁判。请听2.8秒成品音色（已-18dBFS对齐），按目标打分1.0-10.0（精准到0.5，拉开差距：尖刺/单薄/闷糊/违背负向约束打<=7.0，棚录级贴题打>=8.5）。\n"
            f"乐器:{r['inst']}｜目标:{r['prompt']}\n"
            f'仅输出紧凑JSON:{{"s":8.0,"ok":1,"tag":"<=18字真实听感质地","bug":"无或<=10字主要缺陷"}}'
        )
        return call_micro_astra(conn, p, r["mp3"], f"micro1x_low_{r['id']}_{r['tag']}", max_out=320)

    with ThreadPoolExecutor(max_workers=8) as pool:
        res_1x = list(pool.map(_call_1x, rows))

    sc_1x = [float((x["parsed"] or {}).get("s", 7.5)) for x in res_1x]
    ok_1x = [int((x["parsed"] or {}).get("ok", 1)) for x in res_1x]
    in_1x = [int(x["usage"].get("input_tokens", 0)) for x in res_1x if x["ok"]]
    out_1x = [int(x["usage"].get("output_tokens", 0)) for x in res_1x if x["ok"]]
    met_1x = _eval_preds(rows, sc_1x, ok_1x)
    met_1x["avg_input_tokens_per_board"] = round(float(np.mean(in_1x)), 1) if in_1x else 0
    met_1x["avg_output_tokens_per_board"] = round(float(np.mean(out_1x)), 1) if out_1x else 0
    met_1x["elapsed_s"] = round(time.time() - t1, 1)
    print(f"[2/3] Micro-Astra-1x DONE ({met_1x['elapsed_s']}s): {json.dumps(met_1x, ensure_ascii=False)}", flush=True)

    # === Mode B: Micro-Astra-2pack (2 DIFFERENT prompts packed in ONE 6.0s strip -> 0.5 call/board!) ===
    # Pair row[i] with row[i+16] (different prompts, different models) so zero pairwise leakage!
    t2 = time.time()
    gap = np.zeros((2, int(0.4 * 48000)), dtype=np.float32)
    pack_jobs = []
    # Pair indices (0, 17), (1, 18), ... so index i and partner NEVER share same sample_id!
    order_a = list(range(0, 32, 2))  # 16 v12 rows
    order_b = list(range(1, 32, 2))  # 16 ds rows
    order_b_rot = order_b[1:] + order_b[:1]  # rotate by 1 so pair ALWAYS has 2 completely different prompts!
    for k, (ia, ib) in enumerate(zip(order_a, order_b_rot)):
        ra, rb = rows[ia], rows[ib]
        mp3_2 = mp3_dir / f"pack2_{k:02d}.mp3"
        write_mp3_stereo(np.concatenate([ra["clip"], gap, rb["clip"]], axis=1), 48000, mp3_2)
        pack_jobs.append((k, ia, ib, ra, rb, mp3_2))

    def _call_2pack(j):
        k, ia, ib, ra, rb, mp3_2 = j
        p = (
            f"你是严苛的电吉他/贝斯母带裁判。音频含两段独立成品（各2.8秒，中间0.4秒静音，已-18dBFS对齐），请各自独立打分1.0-10.0（精准到0.5，尖刺/单薄/闷糊/违背负向约束打<=7.0，棚录级打>=8.5）。\n"
            f"Seg1(0-2.8s) 乐器:{ra['inst']}｜目标:{ra['prompt']}\n"
            f"Seg2(3.2-6.0s) 乐器:{rb['inst']}｜目标:{rb['prompt']}\n"
            f'仅输出紧凑JSON:{{"c1":{{"s":8.0,"ok":1,"tag":"<=16字听感","bug":"无或<=8字"}},"c2":{{"s":8.0,"ok":1,"tag":"<=16字听感","bug":"无或<=8字"}}}}'
        )
        return ia, ib, call_micro_astra(conn, p, mp3_2, f"micro2p_low_{k:02d}", max_out=420)

    with ThreadPoolExecutor(max_workers=8) as pool:
        res_2p = list(pool.map(_call_2pack, pack_jobs))

    sc_2p = [7.5] * len(rows)
    ok_2p = [1] * len(rows)
    tags_2p = [""] * len(rows)
    in_2p, out_2p = [], []
    for ia, ib, x in res_2p:
        if x["ok"]:
            in_2p.append(int(x["usage"].get("input_tokens", 0)) / 2.0)
            out_2p.append(int(x["usage"].get("output_tokens", 0)) / 2.0)
            c1 = (x["parsed"] or {}).get("c1") or {}
            c2 = (x["parsed"] or {}).get("c2") or {}
            sc_2p[ia] = float(c1.get("s", 7.5)); ok_2p[ia] = int(c1.get("ok", 1)); tags_2p[ia] = f"{c1.get('tag','')} | bug:{c1.get('bug','')}"
            sc_2p[ib] = float(c2.get("s", 7.5)); ok_2p[ib] = int(c2.get("ok", 1)); tags_2p[ib] = f"{c2.get('tag','')} | bug:{c2.get('bug','')}"
    met_2p = _eval_preds(rows, sc_2p, ok_2p)
    met_2p["avg_input_tokens_per_board"] = round(float(np.mean(in_2p)), 1) if in_2p else 0
    met_2p["avg_output_tokens_per_board"] = round(float(np.mean(out_2p)), 1) if out_2p else 0
    met_2p["elapsed_s"] = round(time.time() - t2, 1)
    print(f"[3/4] Micro-Astra-2pack DONE ({met_2p['elapsed_s']}s): {json.dumps(met_2p, ensure_ascii=False)}", flush=True)

    # === Mode C: Micro-Astra-4pack (4 DIFFERENT prompts packed into ONE 12.4s strip -> 0.25 call/board!) ===
    t3 = time.time()
    p4_jobs = []
    # Group 4 distinct sample_ids per pack: e.g. [v12_0, ds_1, v12_2, ds_3] etc.
    idx_ring = [x for pair in zip(order_a, order_b_rot) for x in pair]
    for k in range(0, 32, 4):
        idxs = idx_ring[k : k + 4]
        segs = []
        for ii, idx_r in enumerate(idxs):
            if ii > 0:
                segs.append(gap)
            segs.append(rows[idx_r]["clip"])
        mp3_4 = mp3_dir / f"pack4_{k//4:02d}.mp3"
        write_mp3_stereo(np.concatenate(segs, axis=1), 48000, mp3_4)
        p4_jobs.append((k // 4, idxs, mp3_4))

    def _call_4pack(j):
        k, idxs, mp3_4 = j
        lines = []
        for pos, idx_r in enumerate(idxs):
            st_s = pos * 3.2
            ed_s = st_s + 2.8
            r = rows[idx_r]
            lines.append(f"Seg{pos+1}({st_s:.1f}-{ed_s:.1f}s) 乐器:{r['inst']}｜目标:{r['prompt']}")
        p = (
            f"你是严苛的电吉他/贝斯母带裁判。音频含4段独立成品（每段2.8秒，间隔0.4秒静音，已-18dBFS对齐），请各自独立打分1.0-10.0（精准到0.5，尖刺/单薄/闷糊/违背负向约束打<=7.0，棚录级打>=8.5）。\n"
            + "\n".join(lines) + "\n"
            + '仅输出紧凑JSON:{"c1":{"s":8.0,"ok":1,"tag":"<=15字听感","bug":"无或<=8字"},"c2":{...},"c3":{...},"c4":{...}}'
        )
        return idxs, call_micro_astra(conn, p, mp3_4, f"micro4p_low_{k:02d}", max_out=640)

    with ThreadPoolExecutor(max_workers=8) as pool:
        res_4p = list(pool.map(_call_4pack, p4_jobs))

    sc_4p = [7.5] * len(rows)
    ok_4p = [1] * len(rows)
    in_4p, out_4p = [], []
    for idxs, x in res_4p:
        if x["ok"]:
            in_4p.append(int(x["usage"].get("input_tokens", 0)) / 4.0)
            out_4p.append(int(x["usage"].get("output_tokens", 0)) / 4.0)
            p_obj = x["parsed"] or {}
            for pos, idx_r in enumerate(idxs, 1):
                c = p_obj.get(f"c{pos}") or {}
                sc_4p[idx_r] = float(c.get("s", 7.5))
                ok_4p[idx_r] = int(c.get("ok", 1))
    met_4p = _eval_preds(rows, sc_4p, ok_4p)
    met_4p["avg_input_tokens_per_board"] = round(float(np.mean(in_4p)), 1) if in_4p else 0
    met_4p["avg_output_tokens_per_board"] = round(float(np.mean(out_4p)), 1) if out_4p else 0
    met_4p["elapsed_s"] = round(time.time() - t3, 1)
    print(f"[4/4] Micro-Astra-4pack DONE ({met_4p['elapsed_s']}s): {json.dumps(met_4p, ensure_ascii=False)}", flush=True)

    samples = []
    for i, r in enumerate(rows[:10]):
        p1 = res_1x[i].get("parsed") or {}
        samples.append({
            "id": r["id"], "tag": r["tag"], "astra_gt": r["astra_gt"],
            "m1x": p1, "m2p_s": sc_2p[i], "m4p_s": sc_4p[i], "m2p_tag": tags_2p[i],
        })

    rep = {"micro_1x": met_1x, "micro_2pack": met_2p, "micro_4pack": met_4p, "samples_first10": samples}
    out_p = out_dir / "micro_astra_calib_report.json"
    out_p.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== SAMPLE OUTPUTS ===")
    for s in samples[:8]:
        print(f"  {s['id'][:34]:34s} [{s['tag']:3s}] GT={s['astra_gt']:.2f} | 1x={s['m1x']} | 2p={s['m2p_s']} ({s['m2p_tag']})")


if __name__ == "__main__":
    main()
