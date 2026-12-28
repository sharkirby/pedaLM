#!/usr/bin/env python3
"""
Fair-Harness Astra 6.3 Multi-Turn Closed-Loop Benchmark + Blind Audio-Only Pairwise Judge
(Latest PedaLM `v8_1_grpo` vs Fair-Harness `gpt-6.3-astra` on the exact same 20 stratified MT samples).

Fixes all 3 audited harness issues from the initial MT-20 run:
  1. Replaces misleading raw linear 6-band power % with relative-dB Before->After DELTA meters
     (`ΔCrest`, `ΔCentroid`, `ΔTail`, `ΔWidth`, `Δ6-Band dB`) + guitar/bass linear-power baseline note.
  2. Uses Active-Body RMS (-18.0 dBFS) loudness matching for the A/B audio strips fed to Astra
     (exact match with CLAP & Web Studio calibration) and explicitly discourages over-editing when
     Round >= 1 already nails the requested direction & proportion by ear.
  3. Includes exact specs for any legacy alias plugin present in `prev_pedalboard_json` (e.g. `CapsPlate`)
     so Astra is never forced to swap untouched blocks to match the Clean-121 catalog.

Then runs:
  A. Calibrated CLAP + Phi comparison (`larger_clap_music_and_speech`, Active-RMS -26/-18 dBFS)
     comparing Old-Harness Astra vs Fair-Harness Astra vs PedaLM (`v7_5_grpo_b`, `v8_grpo`, `v8_1_grpo`).
  B. Strict Blind Audio-Only Pairwise Preference Judge (`gpt-6.3-astra` as Judge):
     - Sends ONLY 3-segment loudness-matched (-18 dBFS) audio: [BEFORE] -- 0.5s -- [Cand A] -- 0.5s -- [Cand B]
     - ZERO DSL / model identity leaked (eliminates self-style recognition & single-GT bias).
     - Full Position-Swap debiasing: evaluates BOTH (A=PedaLM, B=Astra) and (A=Astra, B=PedaLM)
       on all 20 samples (40 blind judge calls total), reporting raw win rate, position-consistent
       win/tie/loss rate, order consistency, and 4-axis 1-10 absolute audio scores.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import re
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_level_calib as calib  # type: ignore
import lv2_engine_linux as eng  # type: ignore
import lv2_rl_env as env  # type: ignore
import sp_dsl  # type: ignore
from eval_astra_mt20_clap import (  # type: ignore
    CLAP_MODEL_DIR,
    _eval_vs_gt_cal,
    _render_cal,
    build_clean121_catalog_text,
    select_stratified_mt20,
)
from eval_astra_zeroshot_baseline import (  # type: ignore
    ASTRA_MODEL,
    CONN_PATH,
    _fmt_num,
    _try_parse_json,
    call_astra_multimodal,
)

LV2_LOCK = threading.Lock()
BAND_NAMES = ["Sub(<120Hz)", "Low(120-300Hz)", "LowMid(300-800Hz)", "HiMid(0.8-2.5kHz)", "Presence(2.5-6kHz)", "Air(>6kHz)"]


def write_mp3_stereo(audio_lr: np.ndarray, sr: int, out_path: Path) -> None:
    arr = np.asarray(audio_lr, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=0)
    if arr.shape[0] == 2:
        arr = arr.T
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = out_path.with_suffix(".tmp.wav")
    sf.write(str(tmp_wav), np.clip(arr, -1.0, 1.0), sr, subtype="PCM_16")
    subprocess.run(
        ["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(tmp_wav), "-codec:a", "libmp3lame", "-b:a", "192k", str(out_path)],
        stdin=subprocess.DEVNULL,
        check=True,
    )
    tmp_wav.unlink(missing_ok=True)


def make_fair_ab_strip_mp3(
    seg1_lr: np.ndarray,
    seg2_lr: Optional[np.ndarray],
    sr: int,
    act_sec: float,
    out_path: Path,
) -> None:
    """Active-Body RMS (-18.0 dBFS) matched strip, identical to CLAP & Web Studio calibration."""
    s1 = calib.loudness_norm_body_stereo(seg1_lr, sr=sr, act_sec=act_sec, target_rms_db=-18.0)
    if seg2_lr is None:
        write_mp3_stereo(s1, sr, out_path)
        return
    s2 = calib.loudness_norm_body_stereo(seg2_lr, sr=sr, act_sec=act_sec, target_rms_db=-18.0)
    gap = np.zeros((2, int(0.45 * sr)), dtype=np.float32)
    write_mp3_stereo(np.concatenate([s1, gap, s2], axis=1), sr, out_path)


def make_blind_3seg_strip_mp3(
    before_lr: np.ndarray,
    cand_a_lr: np.ndarray,
    cand_b_lr: np.ndarray,
    sr: int,
    act_sec: float,
    out_path: Path,
) -> None:
    """Loudness-matched (-18.0 dBFS Active-Body RMS) 3-segment strip: [BEFORE] - 0.5s - [A] - 0.5s - [B]."""
    sb = calib.loudness_norm_body_stereo(before_lr, sr=sr, act_sec=act_sec, target_rms_db=-18.0)
    sa = calib.loudness_norm_body_stereo(cand_a_lr, sr=sr, act_sec=act_sec, target_rms_db=-18.0)
    sc = calib.loudness_norm_body_stereo(cand_b_lr, sr=sr, act_sec=act_sec, target_rms_db=-18.0)
    gap = np.zeros((2, int(0.50 * sr)), dtype=np.float32)
    write_mp3_stereo(np.concatenate([sb, gap, sa, gap, sc], axis=1), sr, out_path)


def format_fair_delta_meters(
    cur_metrics: Dict[str, Any],
    prev_metrics: Optional[Dict[str, Any]] = None,
    valid_score: float = 1.0,
) -> str:
    """
    Fair GT-free studio telemetry:
      - Never prints misleading raw linear power percentages (which sit at 65-80% below 300 Hz on normal guitars).
      - In Round 0: reports Crest, Centroid, Tail ratio, Stereo Width + relative band dB vs LowMid.
      - In Rounds >= 1: reports exact AFTER - BEFORE deltas (`ΔCrest`, `ΔCentroid`, `ΔTail`, `Δ6-Band dB`).
    """
    warn = ""
    if valid_score < 0.999:
        warn = f" | WARNING: param_valid_score={valid_score:.3f} (check exact symbol names/bounds)"

    cb = [max(float(x), 1e-6) for x in cur_metrics["bands_6"]]
    if prev_metrics is None:
        # Relative dB profile normalized to LowMid (index 2) so it reads like a tilt/EQ curve, not misleading %
        ref = cb[2]
        rel_db = [10.0 * math.log10(v / ref) for v in cb]
        prof = ", ".join(f"{nm}={d:+.1f}dB" for nm, d in zip(BAND_NAMES, rel_db))
        return (
            f"Crest={cur_metrics['crest_db']:.1f}dB | Centroid={cur_metrics['centroid_hz']:.0f}Hz | "
            f"Tail-vs-Body={cur_metrics['tail_vs_body_db']:.1f}dB | StereoWidth={cur_metrics['stereo_width']:.2f} | "
            f"Relative Spectral Tilt (vs LowMid=0dB): {prof} "
            f"(NOTE: real guitar/bass fundamentals naturally sit high in Low/Sub; rely primarily on YOUR EARS in the audio clip!){warn}"
        )

    pb = [max(float(x), 1e-6) for x in prev_metrics["bands_6"]]
    d_bands = [10.0 * math.log10(c / p) for c, p in zip(cb, pb)]
    db_str = ", ".join(f"{nm}:{d:+.1f}dB" for nm, d in zip(BAND_NAMES, d_bands))
    d_crest = float(cur_metrics["crest_db"]) - float(prev_metrics["crest_db"])
    d_cent = float(cur_metrics["centroid_hz"]) - float(prev_metrics["centroid_hz"])
    d_tail = float(cur_metrics["tail_vs_body_db"]) - float(prev_metrics["tail_vs_body_db"])
    d_wid = float(cur_metrics["stereo_width"]) - float(prev_metrics["stereo_width"])
    return (
        f"AFTER vs BEFORE Deltas -> "
        f"Crest={cur_metrics['crest_db']:.1f}dB ({d_crest:+.1f}dB) | "
        f"Centroid={cur_metrics['centroid_hz']:.0f}Hz ({d_cent:+.0f}Hz) | "
        f"Tail-vs-Body={cur_metrics['tail_vs_body_db']:.1f}dB ({d_tail:+.1f}dB) | "
        f"StereoWidth={cur_metrics['stereo_width']:.2f} ({d_wid:+.2f}) | "
        f"Δ6-Band (dB change vs BEFORE): {db_str}{warn}"
    )


def get_legacy_prev_specs(prev_board: Dict[str, Any], clean121_names: set, host: eng.LV2LinuxEngine) -> str:
    """If prev_board uses a valid LV2 alias outside Clean-121 (e.g. CapsPlate), expose its exact spec so Astra doesn't swap untouched blocks."""
    extras = []
    seen = set()
    for blk in prev_board.get("blocks", []):
        nm = blk.get("plugin", "")
        if not nm or nm in clean121_names or nm in seen:
            continue
        seen.add(nm)
        try:
            meta = host.resolve(blk.get("uri") or nm)
        except Exception:
            continue
        fixed = set((meta.get("fixed_params") or {}).keys())
        p_chunks = []
        for p in meta.get("ports", []):
            if p.get("kind") != eng.PORT_CTRL_IN:
                continue
            sym = p["symbol"]
            if sym in fixed or sym == "BYPASS":
                continue
            p_chunks.append(f"{sym}({_fmt_num(p.get('min'))}..{_fmt_num(p.get('max'))},def={_fmt_num(p.get('default'))})")
        extras.append(f"- {nm} (ALLOWED because already in BEFORE board): {', '.join(p_chunks) if p_chunks else '(no tunable params)'}")
    if not extras:
        return ""
    return "\n- Legacy Plugins Already Present in BEFORE Board (KEEP exact plugin name if untouched or tweaking its knobs):\n" + "\n".join(extras)


def make_fair_system_prompt(catalog_text: str) -> str:
    return f"""You are a world-class electric guitar and bass tone engineer operating a real MOD Desktop LV2 DSP pedalboard engine.
Your job is to perform precise multi-turn pedalboard editing purely from the musician's edit request and real audio listening feedback (closed-loop studio tuning).

## Output Format (STRICT JSON ONLY)
Return ONLY a single valid JSON object with these exact 4 keys:
{{
  "audio_diagnosis": "Concise acoustic diagnosis in Chinese of what you hear in the audio clip(s) (gain/saturation, EQ balance, pick attack/dynamics, modulation/reverb tail, and exact gap vs. the user's request).",
  "satisfied": false,
  "tuning_plan": "Concrete knob/plugin/order adjustments for this round (empty string if satisfied=true).",
  "dsl": "Complete SP-Tree Line DSL pedalboard chain (newline-separated, max 8 blocks)."
}}

## SP-Tree Line DSL Syntax
- Serial chain: one device per line in exact signal order:
  <Exact Plugin Name>(param1=val1, param2=val2)
- Omitted parameters automatically take their plugin defaults. For all-default plugin write `<Exact Plugin Name>()`.
- Optional parallel split/merge:
  split:
    A(w=0.7):
      <PluginA>(...)
    B(w=0.3):
      <PluginB>(...)

## CRITICAL MULTI-TURN ENGINEERING RULES
1. Plugin names MUST match the catalog below (or an exact plugin name already present in the BEFORE board) character-for-character.
2. Parameter symbols MUST match the exact symbols listed for that plugin and stay within `[min..max]`.
3. **Minimal, Proportional Editing**:
   - Preserve untouched blocks and their exact parameter values from the BEFORE board unless the musician's edit genuinely requires changing them.
   - Prefer adjusting existing amp/cab/drive/reverb knobs over bolting on extra EQ/compressor pedals unless existing knobs truly cannot achieve the target or the user explicitly asks to add/swap a block.
   - Match the requested **magnitude** ("稍微/一点点" = subtle nudge, NOT extreme EQ boosts; "大幅/明显" = clear change).
4. **Trust Your Ears + Delta Meters (Do NOT Over-Edit)**:
   - In Round 0, set `"satisfied": false` so you can verify your edit by ear in Round 1.
   - In Round >= 1, compare Segment 2 (AFTER) vs Segment 1 (BEFORE) by ear and check the `Δ` delta meters.
   - If Segment 2 ALREADY nails the musician's requested direction and proportion cleanly, set `"satisfied": true` immediately and repeat the current DSL — **do NOT keep stacking extra EQ pedals or over-shooting**!
5. For negative exclusion constraints (e.g., "别加混响/失真", "不要混响", "其他别动"), ensure the ACTUAL RENDERED AUDIO and chain strictly obey them.
6. The input Dry DI is ALREADY recorded on the specified instrument in its natural pitch register (an Electric Bass DI is already a real bass — NEVER add octave-down pitch shifters like `Drop` unless requested).

{catalog_text}
"""


def run_one_mt_astra_fair(
    raw: Dict[str, Any],
    conn: Dict[str, Any],
    system_prompt: str,
    clean121_names: set,
    host: eng.LV2LinuxEngine,
    strip_dir: Path,
    max_rounds: int = 4,
) -> Dict[str, Any]:
    sid = raw["pair_id"]
    di_key = calib.select_di_key(raw.get("instrument_family", "electric guitar"), raw.get("style_bucket", ""))
    prev_board = raw["prev_pedalboard_json"]
    gt_board = raw["updated_pedalboard_json"]
    prev_res = _render_cal(prev_board, di_key)
    gt_res = _render_cal(gt_board, di_key)
    sr, act_sec = prev_res["sr"], prev_res["act_sec"]
    prev_dsl = raw.get("prev_sp_dsl") or sp_dsl.board_json_to_sp_dsl(prev_board)
    inst_label = "Electric Bass" if "bass" in (raw.get("instrument_family") or "").lower() else "Electric Guitar"
    prompt_txt = raw["user_followup"].strip()
    legacy_specs = get_legacy_prev_specs(prev_board, clean121_names, host)

    anchor_lr = prev_res["audio"]
    t0 = time.time()

    rounds_log: List[Dict[str, Any]] = []
    history_summaries: List[str] = []
    total_api_calls = 0
    cur_dsl = prev_dsl
    cur_res = prev_res
    cur_board = prev_board

    for r_idx in range(max_rounds):
        strip_mp3 = strip_dir / f"{sid}_fair_in_r{r_idx}.mp3"
        if r_idx == 0:
            make_fair_ab_strip_mp3(anchor_lr, None, sr, act_sec, strip_mp3)
            prev_meters = format_fair_delta_meters(prev_res["metrics"], None, prev_res["valid_score"])
            user_msg = (
                f"## Task: Multi-Turn Tone Editing (Round 0 — Initial Edit)\n"
                f"- Instrument: {inst_label}\n"
                f"- Attached Audio: Current BEFORE tone (loudness-matched at -18 dBFS active RMS).\n"
                f"- Current BEFORE Pedalboard (SP-DSL):\n```dsl\n{prev_dsl}\n```{legacy_specs}\n"
                f"- BEFORE Studio Telemetry: {prev_meters}\n"
                f"- Musician's Edit Request: {prompt_txt}\n\n"
                f"Listen closely to the BEFORE audio, preserve untouched blocks & their exact params, "
                f"and make a clean, well-proportioned Round 0 edit. Set `\"satisfied\": false` so you can verify by ear in Round 1."
            )
        else:
            if cur_res and cur_res.get("ok"):
                make_fair_ab_strip_mp3(anchor_lr, cur_res["audio"], sr, act_sec, strip_mp3)
                meters_str = format_fair_delta_meters(cur_res["metrics"], prev_res["metrics"], cur_res["valid_score"])
                audio_desc = (
                    f"Two loudness-matched (-18 dBFS active RMS) clips separated by 0.45s silence:\n"
                    f"  - Segment 1 (0.0s–4.0s): BEFORE tone (initial pedalboard)\n"
                    f"  - Segment 2 (4.45s–8.45s): YOUR Round {r_idx-1} rendered tone"
                )
            else:
                make_fair_ab_strip_mp3(anchor_lr, None, sr, act_sec, strip_mp3)
                meters_str = f"RENDER FAILED: {cur_res.get('reason') if cur_res else 'unknown'}"
                audio_desc = "Only the BEFORE clip (your previous chain failed LV2 rendering)."

            user_msg = (
                f"## Closed-Loop Ear-Verification (Round {r_idx} of {max_rounds - 1})\n"
                f"- Task: Multi-Turn Editing ({inst_label})\n"
                f"- Musician's Request: {prompt_txt}\n"
                f"- Initial BEFORE Pedalboard:\n```dsl\n{prev_dsl}\n```{legacy_specs}\n"
                f"- Attached Audio: {audio_desc}\n"
                f"- Current Round {r_idx-1} Pedalboard (SP-DSL):\n```dsl\n{cur_dsl}\n```\n"
                f"- Objective Change Telemetry (AFTER vs BEFORE): {meters_str}\n\n"
                f"## Previous Rounds History\n" + "\n".join(history_summaries) + "\n\n"
                f"Listen carefully to Segment 2 vs Segment 1. "
                f"If Segment 2 ALREADY satisfies the requested direction & proportion cleanly (without over-shooting or altering untouched blocks), "
                f"set `\"satisfied\": true` and repeat the exact current DSL. "
                f"Only continue editing (`\"satisfied\": false`) if there is a clear audible gap or overshoot that still needs correction."
            )

        cand_dsl = ""
        board = None
        res: Dict[str, Any] = {"ok": False, "reason": "init"}
        parsed: Dict[str, Any] = {}
        satisfied = False
        api_elapsed = 0.0

        for sub_try in range(2):
            p_use = user_msg
            if sub_try == 1:
                p_use += (
                    f"\n\n## COMPILER / DSP ERROR\nPrevious DSL failed with `{res.get('reason')}`:\n"
                    f"```dsl\n{cand_dsl}\n```\nFix immediately using exact catalog/BEFORE names and valid bounds."
                )
            resp = call_astra_multimodal(
                conn, system_prompt=system_prompt, user_text=p_use, mp3_path=strip_mp3,
                cache_key=f"astra_fair_mt20_{sid}_r{r_idx}_t{sub_try}",
            )
            total_api_calls += 1
            api_elapsed += resp["elapsed_s"]
            parsed = resp.get("parsed") or {}
            cand_dsl = str(parsed.get("dsl") or "").strip()
            satisfied = bool(parsed.get("satisfied", False)) and (r_idx >= 1)
            if satisfied and (not cand_dsl or cand_dsl == cur_dsl) and cur_res and cur_res.get("ok"):
                board, res, cand_dsl = cur_board, cur_res, cur_dsl
                break
            b_tmp, err = sp_dsl.parse_sp_dsl(sp_dsl.extract_sp_dsl_code(cand_dsl) or cand_dsl)
            if b_tmp is None:
                res = {"ok": False, "reason": f"parse:{err}"}
                continue
            board = b_tmp
            res = _render_cal(board, di_key)
            if res.get("ok"):
                break

        ev = _eval_vs_gt_cal(res, board, raw, gt_res, prev_res)
        rounds_log.append({
            "round": r_idx,
            "satisfied": satisfied,
            "api_elapsed_s": round(api_elapsed, 2),
            "dsl": cand_dsl,
            "diagnosis": str(parsed.get("audio_diagnosis") or "")[:240],
            "eval": ev,
        })
        history_summaries.append(f"- Round {r_idx}: ok={ev.get('lv2_ok')}, diag={str(parsed.get('audio_diagnosis') or '')[:120]}")
        if res.get("ok") and board is not None:
            cur_dsl, cur_res, cur_board = cand_dsl, res, board
        if satisfied:
            break

    return {
        "pair_id": sid,
        "edit_tier": raw.get("edit_tier", ""),
        "style_bucket": raw.get("style_bucket", ""),
        "instrument_family": raw.get("instrument_family", ""),
        "di_key": di_key,
        "n_rounds": len(rounds_log),
        "total_api_calls": total_api_calls,
        "total_elapsed_s": round(time.time() - t0, 2),
        "round0": rounds_log[0],
        "final": rounds_log[-1],
        "rounds": rounds_log,
    }


def call_astra_pairwise_judge(
    conn: Dict[str, str],
    inst_label: str,
    user_followup: str,
    mp3_path: Path,
    cache_key: str,
) -> Dict[str, Any]:
    """Strictly BLIND audio-only pairwise preference judge (ZERO DSL or model names shown)."""
    prompt = f"""你是一位经验丰富的电吉他/电贝斯母带与音色制作评审专家。请**仅凭耳朵听附带的音频**，对两位匿名音色工程师（Candidate A 与 Candidate B）的多轮音色微调结果做客观盲听评判与胜负选择。

## 试听音频结构（三段均已严格等响度对齐至 -18 dBFS Active-RMS，中间各间隔 0.5 秒静音）
- **Segment 1（0.0s–4.0s）**：BEFORE 原音色（修改前）
- **Segment 2（4.5s–8.5s）**：Candidate A 的修改后音色
- **Segment 3（9.0s–13.0s）**：Candidate B 的修改后音色

## 乐手信息与微调需求
- 乐器：{inst_label}
- 乐手微调指令：{user_followup}

## 评审维度（1-10 分，精确到 0.5 分）
1. `instruction_adherence`：相对 BEFORE，是否准确听出并实现了乐手要求的全部修改方向、幅度与负向约束（不漏项、不反向、不过度用力/不调过头）。
2. `untouched_preservation`：未要求改动的部分（底色质感、原有空间/干湿、乐感轮廓）是否保持得自然稳定，没有引入不需要的副作用或过度堆叠 EQ/失真。
3. `musical_tone_quality`：最终音色本身的乐感、清晰度、动态与可演奏性，无刺耳毛刺或发闷浑浊。
4. `overall_score`：综合总分（1-10）。

## 胜负选择规则
- `winner` 必须为 `"A"`、`"B"` 或 `"tie"`。
- 只有当两者在听感上确实难分高下（综合差距 < 0.5 分）时才选 `"tie"`；只要能明确听出哪一方更贴合乐手指令且音色更自然，请果断选出胜者。

请**仅输出一个合法 JSON 对象**（不要输出多余文字）：
{{
  "score_A": {{"instruction_adherence": 8.0, "untouched_preservation": 8.5, "musical_tone_quality": 8.0, "overall_score": 8.0}},
  "score_B": {{"instruction_adherence": 8.0, "untouched_preservation": 8.5, "musical_tone_quality": 8.0, "overall_score": 8.0}},
  "winner": "A",
  "reason_zh": "用 2-3 句中文具体对比 Segment 2 (A) 与 Segment 3 (B) 相对 Segment 1 (BEFORE) 的听感差异及胜出理由。"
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
                parsed["winner"] = str(parsed["winner"]).strip().upper() if str(parsed["winner"]).strip().lower() != "tie" else "tie"
                return {"parsed": parsed, "elapsed_s": round(time.time() - t0, 2)}
            if attempt < 13:
                payload["prompt_cache_key"] = f"{cache_key}_p{attempt}"
                time.sleep(1.0)
                continue
            raise RuntimeError(f"Unparseable judge JSON: {text[:240]}")
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:260]
            payload["prompt_cache_key"] = f"{cache_key}_h{attempt}"
            if e.code == 400 and "Audio input is not supported" in body and attempt < 13:
                time.sleep(0.4)
                continue
            if e.code in (429, 500, 502, 503, 504) and attempt < 13:
                time.sleep(min(20.0, 2.0 * (1.5 ** min(attempt, 5))))
                continue
            raise RuntimeError(f"Judge HTTP {e.code}: {body}")
        except Exception:
            payload["prompt_cache_key"] = f"{cache_key}_e{attempt}"
            if attempt < 13:
                time.sleep(min(12.0, 1.5 * (attempt + 1)))
                continue
            raise
    raise RuntimeError("Astra pairwise judge failed after 14 attempts")


def score_clap_all(
    selected: List[Dict[str, Any]],
    old_astra: Dict[str, Dict[str, Any]],
    fair_astra: Dict[str, Dict[str, Any]],
    pedalm_preds: Dict[str, Path],
    device: str = "cuda:0",
) -> Dict[str, Any]:
    from transformers import ClapModel, ClapProcessor

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    proc = ClapProcessor.from_pretrained(CLAP_MODEL_DIR)
    clap = ClapModel.from_pretrained(CLAP_MODEL_DIR).to(dev).eval()

    def _mono(audio_lr: np.ndarray, sr: int, act_sec: float) -> np.ndarray:
        return calib.loudness_norm_body_mono(audio_lr, sr=sr, act_sec=act_sec, target_rms_db=-18.0)

    @torch.no_grad()
    def _embed(wavs: List[np.ndarray]) -> np.ndarray:
        if not wavs:
            return np.zeros((0, 512), dtype=np.float32)
        out_list = []
        for i in range(0, len(wavs), 16):
            inp = proc(audio=wavs[i : i + 16], sampling_rate=48000, return_tensors="pt", padding=True).to(dev)
            feat = clap.get_audio_features(**inp)
            if not isinstance(feat, torch.Tensor):
                feat = feat.pooler_output
            feat = torch.nn.functional.normalize(feat.float(), dim=-1)
            out_list.append(feat.cpu().numpy())
        return np.concatenate(out_list, axis=0)

    ref_map = {}
    prev_wavs, gt_wavs, sids = [], [], []
    for raw in selected:
        sid = raw["pair_id"]
        dk = calib.select_di_key(raw.get("instrument_family", "electric guitar"), raw.get("style_bucket", ""))
        rp = calib.validate_and_render_calibrated(raw["prev_pedalboard_json"], di_key=dk, input_trim_db=0.0)
        rg = calib.validate_and_render_calibrated(raw["updated_pedalboard_json"], di_key=dk, input_trim_db=0.0)
        pw = _mono(rp["audio"], rp["sr"], rp["act_sec"])
        gw = _mono(rg["audio"], rg["sr"], rg["act_sec"])
        ref_map[sid] = (dk, rp, rg)
        prev_wavs.append(pw)
        gt_wavs.append(gw)
        sids.append(sid)

    e_prev = _embed(prev_wavs)
    e_gt = _embed(gt_wavs)
    prev_sim = {sid: float(np.dot(e_prev[i], e_gt[i])) for i, sid in enumerate(sids)}
    gt_emb = {sid: e_gt[i] for i, sid in enumerate(sids)}

    def _eval_map(label: str, dsl_map: Dict[str, str], lat_s: Optional[float] = None) -> Dict[str, Any]:
        ok_sids, wavs, phis, cl_phi, dirs, press = [], [], [], [], [], []
        for raw in selected:
            sid = raw["pair_id"]
            txt = dsl_map.get(sid, "")
            b, _ = sp_dsl.extract_board_from_text(txt, allow_json_fallback=True)
            if b is None:
                b, _ = sp_dsl.parse_sp_dsl(txt)
            if b is None or not b.get("blocks"):
                continue
            dk, rp, rg = ref_map[sid]
            rc = calib.validate_and_render_calibrated(b, di_key=dk, input_trim_db=0.0)
            if not rc["ok"]:
                continue
            ev = _eval_vs_gt_cal(rc, b, raw, rg, rp)
            phis.append(ev["phi"])
            cl_phi.append(1.0 if ev["closer_to_gt"] else 0.0)
            dirs.append(ev["direction_score"])
            press.append(ev["preservation_pct"])
            ok_sids.append(sid)
            wavs.append(_mono(rc["audio"], rc["sr"], rc["act_sec"]))

        ec = _embed(wavs)
        csims, ccl = [], []
        for i, sid in enumerate(ok_sids):
            sim = float(np.dot(ec[i], gt_emb[sid]))
            csims.append(sim)
            ccl.append(1.0 if sim > prev_sim[sid] else 0.0)
        return {
            "label": label,
            "n": len(selected),
            "lv2_ok_pct": round(len(ok_sids) / len(selected) * 100.0, 2),
            "mean_phi": round(float(np.mean(phis)), 4) if phis else None,
            "closer_to_gt_pct": round(float(np.mean(cl_phi)) * 100.0, 2) if cl_phi else 0.0,
            "mean_clap": round(float(np.mean(csims)), 4) if csims else None,
            "clap_closer_pct": round(float(np.mean(ccl)) * 100.0, 2) if ccl else 0.0,
            "phys_dir": round(float(np.mean(dirs)), 4) if dirs else None,
            "untouched_pres_pct": round(float(np.mean(press)), 2) if press else None,
            "avg_latency_s": lat_s,
        }

    table: Dict[str, Any] = {}
    if old_astra:
        table["astra_old_r0"] = _eval_map(
            "Astra 6.3 Old Harness (R0)",
            {k: v["round0"]["dsl"] for k, v in old_astra.items()},
            round(float(np.mean([v["round0"]["api_elapsed_s"] for v in old_astra.values()])), 1),
        )
        table["astra_old_final"] = _eval_map(
            "Astra 6.3 Old Harness (Final)",
            {k: v["final"]["dsl"] for k, v in old_astra.items()},
            round(float(np.mean([v["total_elapsed_s"] for v in old_astra.values()])), 1),
        )
    table["astra_fair_r0"] = _eval_map(
        "Astra 6.3 Fair Harness (R0)",
        {k: v["round0"]["dsl"] for k, v in fair_astra.items()},
        round(float(np.mean([v["round0"]["api_elapsed_s"] for v in fair_astra.values()])), 1),
    )
    table["astra_fair_final"] = _eval_map(
        "Astra 6.3 Fair Harness (Final)",
        {k: v["final"]["dsl"] for k, v in fair_astra.items()},
        round(float(np.mean([v["total_elapsed_s"] for v in fair_astra.values()])), 1),
    )

    sid_set = set(sids)
    for tag, ppath in pedalm_preds.items():
        if not ppath.exists():
            continue
        m_dsl = {}
        for l in ppath.open(encoding="utf-8"):
            if not l.strip():
                continue
            r = json.loads(l)
            rid = r.get("id") or r.get("pair_id")
            if rid in sid_set:
                m_dsl[rid] = r.get("raw_output") or r.get("dsl") or ""
        if m_dsl:
            table[tag] = _eval_map(tag, m_dsl, 0.6)

    del clap
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return table


def run_blind_pairwise_judge(
    selected: List[Dict[str, Any]],
    pedalm_dsl_map: Dict[str, str],
    astra_dsl_map: Dict[str, str],
    pedalm_name: str,
    astra_name: str,
    conn: Dict[str, str],
    out_dir: Path,
    workers: int = 6,
) -> Dict[str, Any]:
    """Runs full position-swapped (AB + BA) blind audio-only pairwise preference via gpt-6.3-astra."""
    j_strip_dir = out_dir / "judge_strips"
    j_strip_dir.mkdir(parents=True, exist_ok=True)
    ckpt_p = out_dir / f"judge_{pedalm_name}_vs_{astra_name}.jsonl"

    done: Dict[str, Dict[str, Any]] = {}
    if ckpt_p.exists():
        for l in ckpt_p.read_text(encoding="utf-8").splitlines():
            if l.strip():
                try:
                    o = json.loads(l)
                    done[o["key"]] = o
                except Exception:
                    pass

    # Pre-render 3-segment blind strips for both orders (AB and BA)
    jobs = []
    for raw in selected:
        sid = raw["pair_id"]
        dk = calib.select_di_key(raw.get("instrument_family", "electric guitar"), raw.get("style_bucket", ""))
        inst_label = "电贝斯 (Electric Bass)" if "bass" in (raw.get("instrument_family") or "").lower() else "电吉他 (Electric Guitar)"
        rp = calib.validate_and_render_calibrated(raw["prev_pedalboard_json"], di_key=dk, input_trim_db=0.0)

        bp, _ = sp_dsl.extract_board_from_text(pedalm_dsl_map.get(sid, ""), allow_json_fallback=True)
        if bp is None:
            bp, _ = sp_dsl.parse_sp_dsl(pedalm_dsl_map.get(sid, ""))
        ba, _ = sp_dsl.extract_board_from_text(astra_dsl_map.get(sid, ""), allow_json_fallback=True)
        if ba is None:
            ba, _ = sp_dsl.parse_sp_dsl(astra_dsl_map.get(sid, ""))

        rc_p = calib.validate_and_render_calibrated(bp, di_key=dk, input_trim_db=0.0) if bp else {"ok": False}
        rc_a = calib.validate_and_render_calibrated(ba, di_key=dk, input_trim_db=0.0) if ba else {"ok": False}
        assert rc_p["ok"] and rc_a["ok"], f"Render failed on {sid}: pedalm={rc_p.get('reason')}, astra={rc_a.get('reason')}"

        sr, act_sec = rp["sr"], rp["act_sec"]
        for order in ("PA", "AP"):
            key = f"{sid}__{order}"
            mp3 = j_strip_dir / f"{key}.mp3"
            if not mp3.exists():
                if order == "PA":
                    make_blind_3seg_strip_mp3(rp["audio"], rc_p["audio"], rc_a["audio"], sr, act_sec, mp3)
                else:
                    make_blind_3seg_strip_mp3(rp["audio"], rc_a["audio"], rc_p["audio"], sr, act_sec, mp3)
            if key not in done:
                jobs.append((key, sid, order, raw.get("edit_tier", ""), inst_label, raw["user_followup"].strip(), mp3))

    print(f"[Blind Judge {pedalm_name} vs {astra_name}] Done={len(done)}, Pending={len(jobs)} (workers={workers})", flush=True)
    wlock = threading.Lock()
    if jobs:
        def _do_one(jb):
            key, sid, order, tier, inst_label, followup, mp3 = jb
            res = call_astra_pairwise_judge(conn, inst_label, followup, mp3, cache_key=f"blind_j_{pedalm_name}_{astra_name}_{key}")
            p = res["parsed"]
            # Map anonymous A/B back to pedalm / astra
            w_raw = p["winner"]
            if order == "PA":
                s_ped, s_ast = p["score_A"], p["score_B"]
                w_model = "pedalm" if w_raw == "A" else ("astra" if w_raw == "B" else "tie")
            else:
                s_ast, s_ped = p["score_A"], p["score_B"]
                w_model = "astra" if w_raw == "A" else ("pedalm" if w_raw == "B" else "tie")
            return {
                "key": key,
                "pair_id": sid,
                "order": order,
                "edit_tier": tier,
                "winner_raw": w_raw,
                "winner_model": w_model,
                "score_pedalm": s_ped,
                "score_astra": s_ast,
                "reason_zh": p.get("reason_zh", ""),
                "elapsed_s": res["elapsed_s"],
            }

        for pass_i in range(2):
            rem = [jb for jb in jobs if jb[0] not in done]
            if not rem:
                break
            if pass_i > 0:
                print(f"[Blind Judge] Retrying {len(rem)} transient-failed calls...", flush=True)
            with ThreadPoolExecutor(max_workers=workers if pass_i == 0 else 2) as pool:
                futs = {pool.submit(_do_one, jb): jb[0] for jb in rem}
                for fut in as_completed(futs):
                    k_id = futs[fut]
                    try:
                        rec = fut.result()
                        with wlock:
                            done[rec["key"]] = rec
                            with ckpt_p.open("a", encoding="utf-8") as fh:
                                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        print(
                            f"  [{len(done)}/{len(selected)*2}] {rec['key']} -> winner={rec['winner_model']} "
                            f"(P={rec['score_pedalm'].get('overall_score')}, A={rec['score_astra'].get('overall_score')})",
                            flush=True,
                        )
                    except Exception as e:
                        print(f"  [JUDGE ERROR] {k_id}: {e}", flush=True)

    # Aggregate raw 40 calls + position-debiased 20 pairs + 4-axis absolute scores
    axes = ("instruction_adherence", "untouched_preservation", "musical_tone_quality", "overall_score")
    raw_counts = Counter()
    pair_counts = Counter()
    consistent_pairs = 0
    pos_A_picks = 0
    pos_B_picks = 0
    scores_ped = defaultdict(list)
    scores_ast = defaultdict(list)
    by_tier = defaultdict(lambda: Counter())
    per_sample_rows = []

    for raw in selected:
        sid = raw["pair_id"]
        tier = raw.get("edit_tier", "")
        r_pa = done.get(f"{sid}__PA")
        r_ap = done.get(f"{sid}__AP")
        if not r_pa or not r_ap:
            continue
        for r in (r_pa, r_ap):
            raw_counts[r["winner_model"]] += 1
            if r["winner_raw"] == "A":
                pos_A_picks += 1
            elif r["winner_raw"] == "B":
                pos_B_picks += 1
            for ax in axes:
                scores_ped[ax].append(float(r["score_pedalm"].get(ax, 0.0)))
                scores_ast[ax].append(float(r["score_astra"].get(ax, 0.0)))

        w1, w2 = r_pa["winner_model"], r_ap["winner_model"]
        if w1 == w2:
            consistent_pairs += 1
            final_w = w1
        elif "tie" in (w1, w2):
            final_w = w1 if w2 == "tie" else w2
        else:
            final_w = "inconsistent_tie"
        pair_counts[final_w] += 1
        by_tier[tier][final_w] += 1
        per_sample_rows.append({
            "pair_id": sid,
            "edit_tier": tier,
            "followup": raw["user_followup"].strip(),
            "pa_winner": w1,
            "ap_winner": w2,
            "debiased_winner": final_w,
            "pedalm_overall": round(0.5 * (float(r_pa["score_pedalm"]["overall_score"]) + float(r_ap["score_pedalm"]["overall_score"])), 2),
            "astra_overall": round(0.5 * (float(r_pa["score_astra"]["overall_score"]) + float(r_ap["score_astra"]["overall_score"])), 2),
            "pa_reason": r_pa["reason_zh"],
            "ap_reason": r_ap["reason_zh"],
        })

    n_pairs = len(per_sample_rows)
    n_raw = sum(raw_counts.values())
    return {
        "matchup": f"{pedalm_name} vs {astra_name}",
        "n_samples": n_pairs,
        "n_blind_calls": n_raw,
        "order_exact_consistency_pct": round(consistent_pairs / max(1, n_pairs) * 100.0, 1),
        "position_bias_check": {"slot_A_picks": pos_A_picks, "slot_B_picks": pos_B_picks, "ties": n_raw - pos_A_picks - pos_B_picks},
        "raw_40_calls": {
            "pedalm_win_pct": round(raw_counts["pedalm"] / max(1, n_raw) * 100.0, 1),
            "astra_win_pct": round(raw_counts["astra"] / max(1, n_raw) * 100.0, 1),
            "tie_pct": round(raw_counts["tie"] / max(1, n_raw) * 100.0, 1),
            "counts": dict(raw_counts),
        },
        "debiased_20_pairs": {
            "pedalm_win": pair_counts["pedalm"],
            "astra_win": pair_counts["astra"],
            "tie": pair_counts["tie"] + pair_counts["inconsistent_tie"],
            "inconsistent_flip": pair_counts["inconsistent_tie"],
            "pedalm_win_pct": round(pair_counts["pedalm"] / max(1, n_pairs) * 100.0, 1),
            "astra_win_pct": round(pair_counts["astra"] / max(1, n_pairs) * 100.0, 1),
            "tie_pct": round((pair_counts["tie"] + pair_counts["inconsistent_tie"]) / max(1, n_pairs) * 100.0, 1),
            # Standard Bradley-Terry / Arena effective win rate: (Win + 0.5*Tie) / N
            "pedalm_effective_wr_pct": round((pair_counts["pedalm"] + 0.5 * (pair_counts["tie"] + pair_counts["inconsistent_tie"])) / max(1, n_pairs) * 100.0, 1),
            "astra_effective_wr_pct": round((pair_counts["astra"] + 0.5 * (pair_counts["tie"] + pair_counts["inconsistent_tie"])) / max(1, n_pairs) * 100.0, 1),
        },
        "absolute_scores_1_10": {
            pedalm_name: {ax: round(float(np.mean(scores_ped[ax])), 2) for ax in axes},
            astra_name: {ax: round(float(np.mean(scores_ast[ax])), 2) for ax in axes},
        },
        "by_tier": {t: dict(c) for t, c in sorted(by_tier.items())},
        "per_sample": per_sample_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-mt", default=str(ROOT / "dataset/v8_multiturn_sp_dsl/test_multi_turn.jsonl"))
    ap.add_argument("--out-dir", default=str(ROOT / "checkpoints/eval_astra_mt20_fair_and_judge"))
    ap.add_argument("--old-astra-ckpt", default=str(ROOT / "checkpoints/eval_astra_mt20_clap/astra_mt20_ckpt.jsonl"))
    ap.add_argument("--pedalm-tag", default="v8_1_grpo")
    ap.add_argument("--max-rounds", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--judge-workers", type=int, default=6)
    ap.add_argument("--clap-device", default="cuda:0")
    ap.add_argument("--skip-astra-run", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    strip_dir = out_dir / "fair_strips"
    out_dir.mkdir(parents=True, exist_ok=True)
    strip_dir.mkdir(parents=True, exist_ok=True)

    selected = select_stratified_mt20(Path(args.test_mt))
    conn = json.loads(CONN_PATH.read_text(encoding="utf-8"))

    # 1. Run Fair-Harness Astra 6.3 Closed-Loop MT-20
    fair_ckpt_p = out_dir / "astra_fair_mt20_ckpt.jsonl"
    fair_done: Dict[str, Dict[str, Any]] = {}
    if fair_ckpt_p.exists():
        for l in fair_ckpt_p.read_text(encoding="utf-8").splitlines():
            if l.strip():
                try:
                    o = json.loads(l)
                    fair_done[o["pair_id"]] = o
                except Exception:
                    pass

    if not args.skip_astra_run:
        reg = json.loads((ROOT / "lv2_env/canonical_aliases.json").read_text(encoding="utf-8"))
        clean121_names = set(reg["active_canonical_vocab"])
        host = eng.LV2LinuxEngine(force_rebuild=False)
        sys_prompt = make_fair_system_prompt(build_clean121_catalog_text())
        wlock = threading.Lock()
        for pass_i in range(2):
            pending = [r for r in selected if r["pair_id"] not in fair_done]
            if not pending:
                break
            print(f"[Astra Fair MT-20 pass={pass_i+1}] Done={len(fair_done)}, Pending={len(pending)}, max_rounds={args.max_rounds}, workers={args.workers}", flush=True)
            with ThreadPoolExecutor(max_workers=args.workers if pass_i == 0 else 2) as pool:
                futs = {
                    pool.submit(run_one_mt_astra_fair, r, conn, sys_prompt, clean121_names, host, strip_dir, args.max_rounds): r["pair_id"]
                    for r in pending
                }
                for fut in as_completed(futs):
                    sid = futs[fut]
                    try:
                        rec = fut.result()
                        with wlock:
                            fair_done[sid] = rec
                            with fair_ckpt_p.open("a", encoding="utf-8") as fh:
                                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        print(
                            f"  [{len(fair_done)}/20] {sid} ({rec['edit_tier']}) | R={rec['n_rounds']} ({rec['total_elapsed_s']}s) "
                            f"| R0_phi={rec['round0']['eval'].get('phi')} -> Fin_phi={rec['final']['eval'].get('phi')} "
                            f"| closer={rec['final']['eval'].get('closer_to_gt')}",
                            flush=True,
                        )
                    except Exception as e:
                        print(f"  [ERROR] {sid}: {e}", flush=True)
                        traceback.print_exc()

    # Load old Astra ckpt for exact before/after harness ablation
    old_astra: Dict[str, Dict[str, Any]] = {}
    old_p = Path(args.old_astra_ckpt)
    if old_p.exists():
        for l in old_p.read_text(encoding="utf-8").splitlines():
            if l.strip():
                o = json.loads(l)
                old_astra[o["pair_id"]] = o

    # 2. Calibrated CLAP + Phi comparison table
    eval_dir = ROOT / "checkpoints/eval_v7_5_ab_compare"
    pedalm_preds = {
        "v7_5_grpo_b": eval_dir / "v7_5_grpo_b_preds.jsonl",
        "v8_grpo":     eval_dir / "v8_grpo_preds.jsonl",
        "v8_1_grpo":   eval_dir / "v8_1_grpo_preds.jsonl",
    }
    clap_table = score_clap_all(selected, old_astra, fair_done, pedalm_preds, device=args.clap_device)
    (out_dir / "fair_clap_summary.json").write_text(json.dumps(clap_table, ensure_ascii=False, indent=2), encoding="utf-8")

    # 3. Blind Audio-Only Pairwise Preference Judge (`v8_1_grpo` vs `astra_fair_final`)
    sid_set = {r["pair_id"] for r in selected}
    ped_dsl_map: Dict[str, str] = {}
    for l in pedalm_preds[args.pedalm_tag].open(encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l)
        rid = r.get("id") or r.get("pair_id")
        if rid in sid_set:
            ped_dsl_map[rid] = r.get("raw_output") or r.get("dsl") or ""
    ast_fin_dsl_map = {sid: rec["final"]["dsl"] for sid, rec in fair_done.items()}

    judge_summary = run_blind_pairwise_judge(
        selected=selected,
        pedalm_dsl_map=ped_dsl_map,
        astra_dsl_map=ast_fin_dsl_map,
        pedalm_name=args.pedalm_tag,
        astra_name="astra_fair_final",
        conn=conn,
        out_dir=out_dir,
        workers=args.judge_workers,
    )
    (out_dir / "blind_judge_summary.json").write_text(json.dumps(judge_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 4. Write clean Markdown report
    lines = [
        "# Fair-Harness Astra 6.3 MT-20 & Blind Audio-Only Pairwise Judge Report",
        "",
        "## 1. Calibrated CLAP & Phi Comparison (Active-RMS -26/-18 dBFS, larger_clap_music_and_speech)",
        "",
        "| Model | LV2 QC | Mean Phi ↓ | Phi Closer ↑ | **Mean CLAP ↑** | **CLAP Closer ↑** | Phys Dir ↑ | Untouched Pres ↑ | Latency (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k, m in clap_table.items():
        lines.append(
            f"| `{k}` | {m['lv2_ok_pct']}% | {m['mean_phi']} | {m['closer_to_gt_pct']}% | "
            f"**{m['mean_clap']}** | **{m['clap_closer_pct']}%** | {m['phys_dir']} | {m['untouched_pres_pct']}% | {m['avg_latency_s']} |"
        )

    db = judge_summary["debiased_20_pairs"]
    rw = judge_summary["raw_40_calls"]
    ab = judge_summary["absolute_scores_1_10"]
    p_sc = ab[args.pedalm_tag]
    a_sc = ab["astra_fair_final"]
    lines += [
        "",
        f"## 2. Blind Audio-Only Pairwise Preference (`{args.pedalm_tag}` vs `astra_fair_final`, Judge=`gpt-6.3-astra`)",
        f"- Protocol: Audio-only 3-segment strips (`[BEFORE] - [A] - [B]`, `-18 dBFS` Active-Body RMS), ZERO DSL/model identity leaked, full A/B position swap ({judge_summary['n_blind_calls']} calls over {judge_summary['n_samples']} pairs).",
        f"- Order Exact Consistency: **{judge_summary['order_exact_consistency_pct']}%** | Position Picks: `{judge_summary['position_bias_check']}`",
        f"- **Position-Debiased 20-Pair Result**: `{args.pedalm_tag}` Win = **{db['pedalm_win']}/20 ({db['pedalm_win_pct']}%)**, Tie/Flip = **{db['tie']}/20 ({db['tie_pct']}%, flips={db['inconsistent_flip']})**, `astra_fair_final` Win = **{db['astra_win']}/20 ({db['astra_win_pct']}%)**",
        f"- **Effective Win Rate (Win + 0.5×Tie)**: **`{args.pedalm_tag}` = {db['pedalm_effective_wr_pct']}%** vs **`astra_fair_final` = {db['astra_effective_wr_pct']}%**",
        f"- **Raw 40-Call Result**: `{args.pedalm_tag}` = {rw['pedalm_win_pct']}%, Tie = {rw['tie_pct']}%, `astra_fair_final` = {rw['astra_win_pct']}% (`{rw['counts']}`)",
        "",
        "### Absolute Audio-Only Judge Scores (1–10, averaged across both A/B slots)",
        "",
        "| Model | Instruction Adherence ↑ | Untouched Preservation ↑ | Musical Tone Quality ↑ | **Overall Score ↑** |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| `{args.pedalm_tag}` (0.6B, 0.6s, text-only) | {p_sc['instruction_adherence']} | {p_sc['untouched_preservation']} | {p_sc['musical_tone_quality']} | **{p_sc['overall_score']}** |",
        f"| `astra_fair_final` (multimodal closed-loop) | {a_sc['instruction_adherence']} | {a_sc['untouched_preservation']} | {a_sc['musical_tone_quality']} | **{a_sc['overall_score']}** |",
        "",
        "### By Edit Tier (Position-Debiased 20 Pairs)",
        "",
    ]
    for t, c in judge_summary["by_tier"].items():
        lines.append(f"- `{t}`: `{c}`")

    md = "\n".join(lines) + "\n"
    (out_dir / "REPORT.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
