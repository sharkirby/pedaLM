#!/usr/bin/env python3
"""True Closed-Loop Audio-Feedback Baseline for Frontier LALM (`gpt-6.3-astra`) on Commercial Neural DSP VST3s.

Runs directly on local Windows with real 48 kHz Neural DSP VST3 rendering (`LocalNDSPRenderVerifier`):
  - Round 0: Starts from the exact open-loop `Astra_6.3` Round-0 chains on the 16 Suite-S real guitarist prompts
             (strictly paired open-loop vs closed-loop comparison on the exact same 16.9k real-HW 113-device catalog!).
  - Rounds 1..K (default K=3 -> up to 4 total rounds):
      1. Renders current NDSP-113 chain through real commercial VST3 plugins at 48 kHz stereo.
      2. Builds loudness-matched (-18.0 dBFS Active-Body RMS) 2-segment stereo MP3 strip:
            [Segment 1: Dry DI] -- 0.45s silence -- [Segment 2: Current Round NDSP Rendered Tone]
      3. Computes GT-free DAW studio meters (Active RMS, Peak, Crest + ΔCrest, Centroid + ΔCentroid,
         Tail/Body ratio + ΔTail, Stereo Width / L-R corr, 6-band ΔdB vs Dry, param warnings).
      4. Calls `gpt-6.3-astra` (`/v1/responses` multimodal audio input) with full catalog + audio + meters + history.
      5. Allows early stopping (`satisfied=true`) from Round >= 1 once the rendered tone nails the prompt,
         or applies 1 immediate deterministic compiler/DSP error-feedback repair if the new DSL fails to render.
      6. Saves loudness-matched WAVs for every round (`R0`, `R1`, `R2`, `R3`, `Final`) + full JSON trajectories.
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
from pedalboard.io import AudioFile

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "evaluation", ROOT / "card_pipeline", ROOT / "lv2_env", ROOT / "inference"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import sp_dsl  # type: ignore
from eval_ndsp113_render_local import LocalNDSPRenderVerifier  # type: ignore

ASTRA_MODEL = "gpt-6.3-astra"
PROXY_URL = "http://127.0.0.1:7890"
RENDER_LOCK = threading.Lock()
CKPT_LOCK = threading.Lock()


def _try_parse_json(text: str) -> Optional[Dict[str, Any]]:
    t = (text or "").strip()
    if not t:
        return None
    cands = [t]
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", t, flags=re.S)
    if m:
        cands.insert(0, m.group(1))
    s, e = t.find("{"), t.rfind("}")
    if s >= 0 and e > s:
        cands.append(t[s : e + 1])
    for c in cands:
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def _compute_daw_meters(arr_lr: np.ndarray, dry_lr: np.ndarray, sr: int, act_sec: float) -> Dict[str, Any]:
    """GT-free DAW studio meters + Before(Dry)->After(Wet) relative ΔdB."""
    def _stats(x: np.ndarray) -> Dict[str, Any]:
        n_act = min(x.shape[1], max(1, int(act_sec * sr)))
        body = x[:, :n_act]
        tail = x[:, n_act:] if x.shape[1] > n_act + int(0.1 * sr) else x[:, -int(0.5 * sr) :]
        mono_b = 0.5 * (body[0] + body[1])
        mono_t = 0.5 * (tail[0] + tail[1])
        rms_b = float(np.sqrt(np.mean(mono_b ** 2) + 1e-12))
        rms_t = float(np.sqrt(np.mean(mono_t ** 2) + 1e-12))
        peak_b = float(np.max(np.abs(body)) + 1e-12)
        rms_db = 20.0 * np.log10(rms_b)
        peak_db = 20.0 * np.log10(peak_b)
        crest_db = peak_db - rms_db
        tail_rel_db = 20.0 * np.log10((rms_t + 1e-9) / (rms_b + 1e-9))

        # Stereo width (Side/Mid ratio & L-R corr)
        mid = 0.5 * (x[0] + x[1])
        side = 0.5 * (x[0] - x[1])
        sm_db = 20.0 * np.log10((float(np.sqrt(np.mean(side ** 2))) + 1e-9) / (float(np.sqrt(np.mean(mid ** 2))) + 1e-9))
        l0, r0 = x[0] - np.mean(x[0]), x[1] - np.mean(x[1])
        denom = float(np.sqrt(np.sum(l0 * l0) * np.sum(r0 * r0)) + 1e-12)
        lr_corr = float(np.sum(l0 * r0) / denom)

        # Spectrum (6 bands + centroid) on active body
        win = np.hanning(len(mono_b)).astype(np.float32)
        spec = np.abs(np.fft.rfft(mono_b * win)) ** 2
        freqs = np.fft.rfftfreq(len(mono_b), 1.0 / sr)
        tot = float(np.sum(spec) + 1e-18)
        centroid = float(np.sum(freqs * spec) / tot)
        bands = [
            ("Sub(20-80)", 20, 80),
            ("Low(80-250)", 80, 250),
            ("LoMid(250-800)", 250, 800),
            ("HiMid(800-2.5k)", 800, 2500),
            ("Pres(2.5k-6k)", 2500, 6000),
            ("Air(6k-16k)", 6000, 16000),
        ]
        b_db = {}
        for nm, lo, hi in bands:
            m = (freqs >= lo) & (freqs < hi)
            pwr = float(np.sum(spec[m]) / tot)
            b_db[nm] = 10.0 * np.log10(pwr + 1e-12)
        return {
            "rms_db": rms_db,
            "peak_db": peak_db,
            "crest_db": crest_db,
            "tail_rel_db": tail_rel_db,
            "side_mid_db": sm_db,
            "lr_corr": lr_corr,
            "centroid_hz": centroid,
            "bands_db": b_db,
        }

    s_w = _stats(arr_lr)
    s_d = _stats(dry_lr)
    deltas = {k: round(s_w["bands_db"][k] - s_d["bands_db"][k], 1) for k in s_w["bands_db"]}
    band_str = ", ".join(f"{k}:{v:+.1f}dB" for k, v in deltas.items())
    summary = (
        f"ActiveRMS={s_w['rms_db']:.1f}dBFS, Peak={s_w['peak_db']:.1f}dBFS, "
        f"Crest={s_w['crest_db']:.1f}dB (Δ{s_w['crest_db']-s_d['crest_db']:+.1f}dB vs Dry), "
        f"Centroid={s_w['centroid_hz']:.0f}Hz (Δ{s_w['centroid_hz']-s_d['centroid_hz']:+.0f}Hz), "
        f"Tail/Body={s_w['tail_rel_db']:.1f}dB (Δ{s_w['tail_rel_db']-s_d['tail_rel_db']:+.1f}dB), "
        f"Stereo(Side/Mid={s_w['side_mid_db']:.1f}dB, LR_corr={s_w['lr_corr']:.2f}), "
        f"6Band_ΔvsDry=[{band_str}]"
    )
    return {"summary": summary, "wet": s_w, "deltas_db": deltas}


def make_ab_strip_mp3(
    dry_lr: np.ndarray,
    wet_lr: np.ndarray,
    sr: int,
    act_sec: float,
    calib_mod: Any,
    out_mp3: Path,
) -> None:
    """Loudness-matched (-18.0 dBFS Active-Body RMS) 2-segment stereo MP3 strip."""
    def _prep(x: np.ndarray) -> np.ndarray:
        x = x[:, : int(5.0 * sr)]
        return calib_mod.loudness_norm_body_stereo(x, sr=sr, act_sec=min(act_sec, x.shape[1] / sr - 0.5), target_rms_db=-18.0)

    a = _prep(dry_lr)
    b = _prep(wet_lr)
    gap = np.zeros((2, int(0.45 * sr)), dtype=np.float32)
    strip = np.clip(np.concatenate([a, gap, b], axis=1), -0.99, 0.99).astype(np.float32)
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    with AudioFile(str(out_mp3), "w", sr, num_channels=2) as f:
        f.write(strip)


def make_system_prompt(catalog_text: str) -> str:
    return f"""You are a world-class electric guitar tone engineer operating a real 48 kHz commercial Neural DSP VST3 pedalboard engine (113 discrete modules across 8 suites).
Your job is to iteratively refine a pedalboard chain purely from the musician's tone request and real audio listening feedback (closed-loop studio tuning).

## Output Format (STRICT JSON ONLY)
Return ONLY a single valid JSON object with these exact 4 keys:
{{
  "audio_diagnosis": "Detailed acoustic diagnosis in Chinese of what you hear in Segment 2 vs the musician's request (gain/saturation character, amp/cab realism, low/mid/high balance, pick attack/dynamics, modulation/reverb tail depth, harshness/muddiness, or negative exclusion violations).",
  "satisfied": false,
  "tuning_plan": "Concrete knob/plugin/order adjustments for this round (empty string if satisfied=true).",
  "dsl": "Complete SP-DSL chain (one device per line, e.g. PluginA(p1=v1, p2=v2)\\nPluginB() — NO markdown fences, NO arrows, NO comments)."
}}

## CRITICAL RULES
1. Every plugin name MUST match the catalog below character-for-character (case & spelling exact!).
2. Every parameter name MUST match the exact parameter symbols listed for that plugin and stay within `[min..max]`. Pay special attention to inverted-polarity knobs marked with `反` / `↓` (e.g. `cut` higher = darker, `dry` higher = less compressed, `pos_l` higher = darker mic edge).
3. Keep chains practical (2-7 blocks, NEVER > 8 blocks; never stack two amp heads unless genuinely needed; pair standalone amp heads with a matching speaker cabinet).
4. Strictly obey negative exclusions (e.g. "绝对不要混响" / "不要延迟" / "干爽贴脸") in the ACTUAL RENDERED AUDIO.
5. Do NOT over-edit if Segment 2 already closely nails every aspect of the request — in Round >= 1, set `"satisfied": true` and repeat the current DSL when the tone already hits the mark cleanly; otherwise set `"satisfied": false` and output an improved `"dsl"`.

## Available 113 Commercial Modules & Exact Acoustic Cards
{catalog_text}
"""


def call_astra_multimodal(
    conn: Dict[str, str],
    system_prompt: str,
    user_text: str,
    mp3_path: Path,
    cache_key: str,
    max_output_tokens: int = 1200,
) -> Dict[str, Any]:
    url = conn["url"].rstrip("/") + "/v1/responses"
    key = conn["key"]
    b64 = base64.b64encode(mp3_path.read_bytes()).decode("ascii")
    payload = {
        "model": ASTRA_MODEL,
        "prompt_cache_key": cache_key,
        "instructions": system_prompt,
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": user_text},
                    {"type": "input_audio", "audio_url": f"data:audio/mpeg;base64,{b64}"},
                ],
            }
        ],
        "max_output_tokens": max_output_tokens,
    }
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": PROXY_URL, "https": PROXY_URL})
    )
    t0 = time.time()
    last_err = ""
    for attempt in range(12):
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
            if parsed and "dsl" in parsed:
                usage = data.get("usage") or {}
                return {
                    "ok": True,
                    "parsed": parsed,
                    "raw_text": text,
                    "usage": usage,
                    "elapsed_s": round(time.time() - t0, 2),
                }
            last_err = f"Unparseable JSON: {text[:220]}"
            payload["prompt_cache_key"] = f"{cache_key}_j{attempt}"
            time.sleep(0.8)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:260]
            last_err = f"HTTP {e.code}: {body}"
            payload["prompt_cache_key"] = f"{cache_key}_h{attempt}"
            if e.code == 400 and "Audio input is not supported" in body:
                time.sleep(0.4)
                continue
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(min(20.0, 2.0 * (1.4 ** min(attempt, 6))))
                continue
            time.sleep(1.2)
        except Exception as e:
            last_err = repr(e)
            payload["prompt_cache_key"] = f"{cache_key}_e{attempt}"
            time.sleep(min(12.0, 1.5 * (attempt + 1)))
    raise RuntimeError(f"Astra closed-loop failed after 12 attempts: {last_err}")


def _dsl_arrow_to_lines(dsl_str: str) -> str:
    if " -> " in dsl_str and "\n" not in dsl_str.strip():
        return "\n".join(p.strip() for p in dsl_str.split(" -> ") if p.strip())
    return dsl_str.strip()


def _parse_and_validate_board(verifier: LocalNDSPRenderVerifier, dsl_text: str, di_key: str) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any], str]:
    txt = _dsl_arrow_to_lines(dsl_text)
    board, err = sp_dsl.extract_board_from_text(txt, allow_json_fallback=False)
    if not board or not board.get("blocks"):
        return None, {"ok": False, "err": f"parse_failed:{err}"}, txt
    plgs = [str(b["plugin"]).strip() for b in board["blocks"]]
    unknown = [p for p in plgs if p not in verifier.all_names]
    if unknown:
        return None, {"ok": False, "err": f"unknown_plugins:{unknown}"}, txt
    bad_params = []
    for b in board["blocks"]:
        vp = verifier.valid_params(b["plugin"])
        for k in (b.get("params") or {}).keys():
            if k not in vp:
                bad_params.append(f"{b['plugin']}.{k}")
    if bad_params:
        return None, {"ok": False, "err": f"invalid_params:{bad_params}"}, txt
    with RENDER_LOCK:
        rr = verifier.render_board(board, di_key=di_key)
    if not rr.get("ok"):
        return None, {"ok": False, "err": rr.get("err") or "audio_qc_failed"}, txt
    clean_dsl = "\n".join(
        f"{b['plugin']}({', '.join(f'{k}={v}' for k, v in (b.get('params') or {}).items())})"
        for b in board["blocks"]
    )
    return board, rr, clean_dsl


def _save_norm_wav(verifier: LocalNDSPRenderVerifier, audio: np.ndarray, sr: int, act_sec: float, out_wav: Path) -> None:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    norm = verifier.calib.loudness_norm_body_stereo(audio, sr=sr, act_sec=act_sec, target_rms_db=-18.0)
    sf.write(str(out_wav), np.clip(norm.T, -0.99, 0.99), sr, subtype="PCM_16")


def run_one_sample(
    sample: Dict[str, Any],
    verifier: LocalNDSPRenderVerifier,
    conn: Dict[str, str],
    sys_prompt: str,
    out_dir: Path,
    max_refine_rounds: int,
) -> Dict[str, Any]:
    cid = sample["id"]
    di_key = sample["di"]
    q_txt = sample["q"]
    r0_dsl = _dsl_arrow_to_lines(sample["dsl"])

    wav_dir = out_dir / "rendered_wavs"
    strip_dir = out_dir / "strips"
    t0 = time.time()

    with RENDER_LOCK:
        dry_lr, sr, act_sec = verifier.get_di(di_key)

    cur_board, cur_rr, cur_dsl = _parse_and_validate_board(verifier, r0_dsl, di_key)
    if not cur_rr.get("ok"):
        raise RuntimeError(f"Round 0 failed to render for {cid}: {cur_rr}")
    _save_norm_wav(verifier, cur_rr["audio"], sr, act_sec, wav_dir / f"Astra_CL__R0__{cid}.wav")
    cur_meters = _compute_daw_meters(cur_rr["audio"], dry_lr, sr, act_sec)

    rounds_log: List[Dict[str, Any]] = [
        {
            "round": 0,
            "dsl": cur_dsl,
            "satisfied": False,
            "diagnosis": "(Open-loop Round 0 baseline)",
            "tuning_plan": "",
            "meters": cur_meters["summary"],
            "n_blocks": len(cur_board["blocks"]),
            "api_elapsed_s": 0.0,
        }
    ]
    history_lines = [f"- Round 0 (Open-Loop Draft): DSL=[{cur_dsl.replace(chr(10), ' -> ')}] | Meters: {cur_meters['summary']}"]
    tot_in_tok = tot_out_tok = tot_calls = 0

    for r_idx in range(1, max_refine_rounds + 1):
        mp3_p = strip_dir / f"{cid}_r{r_idx}.mp3"
        make_ab_strip_mp3(dry_lr, cur_rr["audio"], sr, act_sec, verifier.calib, mp3_p)
        user_msg = (
            f"## Closed-Loop Audio-Feedback Tuning on Commercial Neural DSP VST3 (Round {r_idx} of {max_refine_rounds})\n"
            f"- Instrument: Electric Guitar\n"
            f"- Musician's Tone Request: {q_txt}\n"
            f"- Attached Audio: Two loudness-matched (-18.0 dBFS Active-Body RMS) stereo clips separated by 0.45s silence:\n"
            f"    - Segment 1: Raw Dry DI\n"
            f"    - Segment 2: YOUR Round {r_idx - 1} real rendered Neural DSP tone\n"
            f"- Current Round {r_idx - 1} Pedalboard (SP-DSL):\n```dsl\n{cur_dsl}\n```\n"
            f"- Current Round {r_idx - 1} Objective DAW Meters: {cur_meters['summary']}\n\n"
            f"## Previous Rounds History\n" + "\n".join(history_lines) + "\n\n"
            f"Listen closely to Segment 2 and compare against the musician's tone request (and Segment 1). "
            f"Diagnose any remaining sonic mismatch (gain/clipping texture, amp/cab realism, low/mid/high balance, "
            f"pick attack/compression, modulation/delay/reverb wet level & tail, or negative exclusion violations). "
            f"If Segment 2 ALREADY closely nails every aspect of the request, set `\"satisfied\": true` and repeat the current DSL. "
            f"Otherwise set `\"satisfied\": false` and output an improved SP-DSL chain."
        )

        # Up to 1 deterministic compiler/DSP error repair retry
        new_board = None
        new_rr = None
        new_dsl = cur_dsl
        parsed: Dict[str, Any] = {}
        r_elapsed = 0.0
        repair_used = False

        for sub_try in range(2):
            prompt_use = user_msg
            if sub_try == 1 and new_rr is not None:
                repair_used = True
                prompt_use = (
                    user_msg
                    + f"\n\n## COMPILER / VST3 ERROR FROM PREVIOUS ATTEMPT\n"
                    + f"Your proposed DSL failed validation/rendering with error: `{new_rr.get('err')}`.\n"
                    + f"Broken DSL was:\n```dsl\n{parsed.get('dsl', '')}\n```\n"
                    + f"Fix exact plugin names / parameter symbols / silent output immediately and return valid JSON."
                )
            resp = call_astra_multimodal(
                conn,
                system_prompt=sys_prompt,
                user_text=prompt_use,
                mp3_path=mp3_p,
                cache_key=f"ndsp_cl_{cid}_r{r_idx}_t{sub_try}",
            )
            tot_calls += 1
            r_elapsed += resp["elapsed_s"]
            u = resp.get("usage") or {}
            tot_in_tok += int(u.get("input_tokens") or u.get("prompt_tokens") or 0)
            tot_out_tok += int(u.get("output_tokens") or u.get("completion_tokens") or 0)
            parsed = resp["parsed"]

            if bool(parsed.get("satisfied")):
                new_board, new_rr, new_dsl = cur_board, cur_rr, cur_dsl
                break

            cand_dsl = str(parsed.get("dsl") or "").strip()
            nb, nrr, nclean = _parse_and_validate_board(verifier, cand_dsl, di_key)
            if nrr.get("ok") and nb is not None:
                new_board, new_rr, new_dsl = nb, nrr, nclean
                break
            new_rr = nrr

        satisfied = bool(parsed.get("satisfied"))
        if new_board is not None and new_rr is not None and new_rr.get("ok"):
            cur_board, cur_rr, cur_dsl = new_board, new_rr, new_dsl
            cur_meters = _compute_daw_meters(cur_rr["audio"], dry_lr, sr, act_sec)
            render_ok = True
        else:
            render_ok = False

        _save_norm_wav(verifier, cur_rr["audio"], sr, act_sec, wav_dir / f"Astra_CL__R{r_idx}__{cid}.wav")
        diag = str(parsed.get("audio_diagnosis") or "")[:320]
        plan = str(parsed.get("tuning_plan") or "")[:240]
        rounds_log.append(
            {
                "round": r_idx,
                "dsl": cur_dsl,
                "satisfied": satisfied,
                "render_ok": render_ok,
                "repair_used": repair_used,
                "diagnosis": diag,
                "tuning_plan": plan,
                "meters": cur_meters["summary"],
                "n_blocks": len(cur_board["blocks"]),
                "api_elapsed_s": round(r_elapsed, 2),
            }
        )
        history_lines.append(
            f"- Round {r_idx} (satisfied={satisfied}): Diagnosis=[{diag[:160]}] | Plan=[{plan[:120]}] | "
            f"DSL=[{cur_dsl.replace(chr(10), ' -> ')}] | Meters: {cur_meters['summary']}"
        )
        if satisfied:
            # Also copy forward to remaining round slots for uniform per-round trajectory scoring
            for rem in range(r_idx + 1, max_refine_rounds + 1):
                _save_norm_wav(verifier, cur_rr["audio"], sr, act_sec, wav_dir / f"Astra_CL__R{rem}__{cid}.wav")
            break

    _save_norm_wav(verifier, cur_rr["audio"], sr, act_sec, wav_dir / f"Astra_CL__Final__{cid}.wav")
    changed_from_r0 = cur_dsl.strip() != rounds_log[0]["dsl"].strip()
    rec = {
        "id": cid,
        "di": di_key,
        "q": q_txt,
        "rounds_executed": len(rounds_log) - 1,  # audio refinement rounds executed (1..3)
        "changed_from_r0": changed_from_r0,
        "stopped_early": bool(rounds_log[-1].get("satisfied")),
        "total_api_calls": tot_calls,
        "input_tokens": tot_in_tok,
        "output_tokens": tot_out_tok,
        "elapsed_s": round(time.time() - t0, 2),
        "r0_dsl": rounds_log[0]["dsl"],
        "final_dsl": cur_dsl,
        "rounds": rounds_log,
    }
    print(
        f"  [{cid}] DONE in {rec['elapsed_s']:5.1f}s | refine_rounds={rec['rounds_executed']} "
        f"| early_stop={rec['stopped_early']} | changed={changed_from_r0} | calls={tot_calls}",
        flush=True,
    )
    return rec


def run_round_synchronous_batch(
    samples: List[Dict[str, Any]],
    verifier: LocalNDSPRenderVerifier,
    conn: Dict[str, str],
    sys_prompt: str,
    out_dir: Path,
    max_refine_rounds: int,
    workers: int,
    done_by_id: Dict[str, Dict[str, Any]],
    ckpt_p: Path,
) -> None:
    """100% Main-thread VST3 rendering + parallel HTTP Astra multimodal calls per round."""
    wav_dir = out_dir / "rendered_wavs"
    strip_dir = out_dir / "strips"
    todo = [s for s in samples if s["id"] not in done_by_id]
    if not todo:
        return

    # Initialize Round 0 states strictly on main thread
    states: Dict[str, Dict[str, Any]] = {}
    for s in todo:
        cid, di_key, q_txt = s["id"], s["di"], s["q"]
        r0_dsl = _dsl_arrow_to_lines(s["dsl"])
        dry_lr, sr, act_sec = verifier.get_di(di_key)
        cur_board, cur_rr, cur_dsl = _parse_and_validate_board(verifier, r0_dsl, di_key)
        if not cur_rr.get("ok") or cur_board is None:
            raise RuntimeError(f"Round 0 failed to render for {cid}: {cur_rr}")
        _save_norm_wav(verifier, cur_rr["audio"], sr, act_sec, wav_dir / f"Astra_CL__R0__{cid}.wav")
        cur_meters = _compute_daw_meters(cur_rr["audio"], dry_lr, sr, act_sec)
        states[cid] = {
            "id": cid,
            "di": di_key,
            "q": q_txt,
            "dry_lr": dry_lr,
            "sr": sr,
            "act_sec": act_sec,
            "cur_board": cur_board,
            "cur_rr": cur_rr,
            "cur_dsl": cur_dsl,
            "cur_meters": cur_meters,
            "active": True,
            "tot_in_tok": 0,
            "tot_out_tok": 0,
            "tot_calls": 0,
            "t0": time.time(),
            "rounds_log": [
                {
                    "round": 0,
                    "dsl": cur_dsl,
                    "satisfied": False,
                    "diagnosis": "(Open-loop Round 0 baseline)",
                    "tuning_plan": "",
                    "meters": cur_meters["summary"],
                    "n_blocks": len(cur_board["blocks"]),
                    "api_elapsed_s": 0.0,
                }
            ],
            "history_lines": [
                f"- Round 0 (Open-Loop Draft): DSL=[{cur_dsl.replace(chr(10), ' -> ')}] | Meters: {cur_meters['summary']}"
            ],
        }
    print(f"  [MainThread] Rendered all {len(states)} Round-0 baselines cleanly.", flush=True)

    for r_idx in range(1, max_refine_rounds + 1):
        active_ids = [cid for cid, st in states.items() if st["active"]]
        if not active_ids:
            break
        print(f"\n--- Round {r_idx}/{max_refine_rounds}: {len(active_ids)} active samples ---", flush=True)

        # Build MP3 strips & user prompts on main thread
        jobs: List[Dict[str, Any]] = []
        for cid in active_ids:
            st = states[cid]
            mp3_p = strip_dir / f"{cid}_r{r_idx}.mp3"
            make_ab_strip_mp3(st["dry_lr"], st["cur_rr"]["audio"], st["sr"], st["act_sec"], verifier.calib, mp3_p)
            user_msg = (
                f"## Closed-Loop Audio-Feedback Tuning on Commercial Neural DSP VST3 (Round {r_idx} of {max_refine_rounds})\n"
                f"- Instrument: Electric Guitar\n"
                f"- Musician's Tone Request: {st['q']}\n"
                f"- Attached Audio: Two loudness-matched (-18.0 dBFS Active-Body RMS) stereo clips separated by 0.45s silence:\n"
                f"    - Segment 1: Raw Dry DI\n"
                f"    - Segment 2: YOUR Round {r_idx - 1} real rendered Neural DSP tone\n"
                f"- Current Round {r_idx - 1} Pedalboard (SP-DSL):\n```dsl\n{st['cur_dsl']}\n```\n"
                f"- Current Round {r_idx - 1} Objective DAW Meters: {st['cur_meters']['summary']}\n\n"
                f"## Previous Rounds History\n" + "\n".join(st["history_lines"]) + "\n\n"
                f"Listen closely to Segment 2 and compare against the musician's tone request (and Segment 1). "
                f"Diagnose any remaining sonic mismatch (gain/clipping texture, amp/cab realism, low/mid/high balance, "
                f"pick attack/compression, modulation/delay/reverb wet level & tail, or negative exclusion violations). "
                f"If Segment 2 ALREADY closely nails every aspect of the request, set `\"satisfied\": true` and repeat the current DSL. "
                f"Otherwise set `\"satisfied\": false` and output an improved SP-DSL chain."
            )
            jobs.append({"cid": cid, "mp3_p": mp3_p, "user_msg": user_msg, "cache_key": f"ndsp_cl_{cid}_r{r_idx}_t0"})

        # Parallel HTTP API calls (pure network, zero VST3!)
        def _api_call(j: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
            return j["cid"], call_astra_multimodal(conn, sys_prompt, j["user_msg"], j["mp3_p"], j["cache_key"])

        with ThreadPoolExecutor(max_workers=workers) as ex:
            resps = dict(ex.map(_api_call, jobs))

        # Validate & render on MAIN THREAD; collect any repair retries
        repair_jobs: List[Dict[str, Any]] = []
        round_results: Dict[str, Dict[str, Any]] = {}
        job_by_cid = {j["cid"]: j for j in jobs}

        for cid in active_ids:
            st = states[cid]
            resp = resps[cid]
            st["tot_calls"] += 1
            u = resp.get("usage") or {}
            st["tot_in_tok"] += int(u.get("input_tokens") or u.get("prompt_tokens") or 0)
            st["tot_out_tok"] += int(u.get("output_tokens") or u.get("completion_tokens") or 0)
            parsed = resp["parsed"]

            if bool(parsed.get("satisfied")):
                round_results[cid] = {
                    "parsed": parsed,
                    "new_board": st["cur_board"],
                    "new_rr": st["cur_rr"],
                    "new_dsl": st["cur_dsl"],
                    "elapsed_s": resp["elapsed_s"],
                    "repair_used": False,
                }
                continue

            cand_dsl = str(parsed.get("dsl") or "").strip()
            nb, nrr, nclean = _parse_and_validate_board(verifier, cand_dsl, st["di"])
            if nrr.get("ok") and nb is not None:
                round_results[cid] = {
                    "parsed": parsed,
                    "new_board": nb,
                    "new_rr": nrr,
                    "new_dsl": nclean,
                    "elapsed_s": resp["elapsed_s"],
                    "repair_used": False,
                }
            else:
                j0 = job_by_cid[cid]
                rep_msg = (
                    j0["user_msg"]
                    + f"\n\n## COMPILER / VST3 ERROR FROM PREVIOUS ATTEMPT\n"
                    + f"Your proposed DSL failed validation/rendering with error: `{nrr.get('err')}`.\n"
                    + f"Broken DSL was:\n```dsl\n{cand_dsl}\n```\n"
                    + f"Fix exact plugin names / parameter symbols / silent output immediately and return valid JSON."
                )
                repair_jobs.append(
                    {
                        "cid": cid,
                        "mp3_p": j0["mp3_p"],
                        "user_msg": rep_msg,
                        "cache_key": f"ndsp_cl_{cid}_r{r_idx}_t1",
                        "prev_elapsed": resp["elapsed_s"],
                    }
                )

        if repair_jobs:
            print(f"  [Round {r_idx}] Running {len(repair_jobs)} compiler self-repair retries...", flush=True)
            with ThreadPoolExecutor(max_workers=min(workers, len(repair_jobs))) as ex:
                rep_resps = dict(ex.map(_api_call, repair_jobs))
            for rj in repair_jobs:
                cid = rj["cid"]
                st = states[cid]
                resp = rep_resps[cid]
                st["tot_calls"] += 1
                u = resp.get("usage") or {}
                st["tot_in_tok"] += int(u.get("input_tokens") or u.get("prompt_tokens") or 0)
                st["tot_out_tok"] += int(u.get("output_tokens") or u.get("completion_tokens") or 0)
                parsed = resp["parsed"]
                cand_dsl = str(parsed.get("dsl") or "").strip()
                nb, nrr, nclean = _parse_and_validate_board(verifier, cand_dsl, st["di"])
                round_results[cid] = {
                    "parsed": parsed,
                    "new_board": nb if (nrr.get("ok") and nb is not None) else None,
                    "new_rr": nrr if (nrr.get("ok") and nb is not None) else None,
                    "new_dsl": nclean if (nrr.get("ok") and nb is not None) else st["cur_dsl"],
                    "elapsed_s": round(rj["prev_elapsed"] + resp["elapsed_s"], 2),
                    "repair_used": True,
                }

        # Commit round state & save per-round WAVs
        for cid in active_ids:
            st = states[cid]
            rr_info = round_results[cid]
            parsed = rr_info["parsed"]
            satisfied = bool(parsed.get("satisfied"))
            if rr_info["new_board"] is not None and rr_info["new_rr"] is not None:
                st["cur_board"] = rr_info["new_board"]
                st["cur_rr"] = rr_info["new_rr"]
                st["cur_dsl"] = rr_info["new_dsl"]
                st["cur_meters"] = _compute_daw_meters(st["cur_rr"]["audio"], st["dry_lr"], st["sr"], st["act_sec"])
                render_ok = True
            else:
                render_ok = False

            _save_norm_wav(verifier, st["cur_rr"]["audio"], st["sr"], st["act_sec"], wav_dir / f"Astra_CL__R{r_idx}__{cid}.wav")
            diag = str(parsed.get("audio_diagnosis") or "")[:320]
            plan = str(parsed.get("tuning_plan") or "")[:240]
            st["rounds_log"].append(
                {
                    "round": r_idx,
                    "dsl": st["cur_dsl"],
                    "satisfied": satisfied,
                    "render_ok": render_ok,
                    "repair_used": rr_info["repair_used"],
                    "diagnosis": diag,
                    "tuning_plan": plan,
                    "meters": st["cur_meters"]["summary"],
                    "n_blocks": len(st["cur_board"]["blocks"]),
                    "api_elapsed_s": rr_info["elapsed_s"],
                }
            )
            st["history_lines"].append(
                f"- Round {r_idx} (satisfied={satisfied}): Diagnosis=[{diag[:160]}] | Plan=[{plan[:120]}] | "
                f"DSL=[{st['cur_dsl'].replace(chr(10), ' -> ')}] | Meters: {st['cur_meters']['summary']}"
            )
            print(
                f"  [{cid}] R{r_idx} ok={render_ok} satisfied={satisfied} repair={rr_info['repair_used']} "
                f"({rr_info['elapsed_s']}s) | plan={plan[:65]}",
                flush=True,
            )
            if satisfied:
                st["active"] = False
                for rem in range(r_idx + 1, max_refine_rounds + 1):
                    _save_norm_wav(verifier, st["cur_rr"]["audio"], st["sr"], st["act_sec"], wav_dir / f"Astra_CL__R{rem}__{cid}.wav")

    # Finalize & checkpoint all completed samples
    for s in todo:
        cid = s["id"]
        st = states[cid]
        _save_norm_wav(verifier, st["cur_rr"]["audio"], st["sr"], st["act_sec"], wav_dir / f"Astra_CL__Final__{cid}.wav")
        changed_from_r0 = st["cur_dsl"].strip() != st["rounds_log"][0]["dsl"].strip()
        rec = {
            "id": cid,
            "di": st["di"],
            "q": st["q"],
            "rounds_executed": len(st["rounds_log"]) - 1,
            "changed_from_r0": changed_from_r0,
            "stopped_early": bool(st["rounds_log"][-1].get("satisfied")),
            "total_api_calls": st["tot_calls"],
            "input_tokens": st["tot_in_tok"],
            "output_tokens": st["tot_out_tok"],
            "elapsed_s": round(time.time() - st["t0"], 2),
            "r0_dsl": st["rounds_log"][0]["dsl"],
            "final_dsl": st["cur_dsl"],
            "rounds": st["rounds_log"],
        }
        done_by_id[cid] = rec
        with ckpt_p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--r0-report", type=Path, required=True)
    ap.add_argument("--catalog-txt", type=Path, required=True)
    ap.add_argument("--conn-json", type=Path, required=True)
    ap.add_argument("--di-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-refine-rounds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_p = args.out_dir / "ckpt_astra_cl.jsonl"
    done_by_id: Dict[str, Dict[str, Any]] = {}
    if ckpt_p.exists():
        for ln in ckpt_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done_by_id[r["id"]] = r

    r0_rep = json.loads(args.r0_report.read_text(encoding="utf-8"))
    samples = r0_rep["models"]["Astra_6.3"]["S_scratch_free"]["samples"]
    catalog_txt = args.catalog_txt.read_text(encoding="utf-8")
    sys_prompt = make_system_prompt(catalog_txt)
    conn = json.loads(args.conn_json.read_text(encoding="utf-8"))

    t_start = time.time()
    print(f"Initializing LocalNDSPRenderVerifier (real commercial 48kHz Neural DSP VST3s, MainThread safe)...", flush=True)
    verifier = LocalNDSPRenderVerifier(args.di_dir, use_real_hw_names=True)
    todo = [s for s in samples if s["id"] not in done_by_id]
    print(
        f"Running Astra 6.3 Closed-Loop Audio-Feedback on NDSP-113: todo={len(todo)}/{len(samples)}, "
        f"max_refine_rounds={args.max_refine_rounds}, workers={args.workers}",
        flush=True,
    )

    run_round_synchronous_batch(
        samples=samples,
        verifier=verifier,
        conn=conn,
        sys_prompt=sys_prompt,
        out_dir=args.out_dir,
        max_refine_rounds=args.max_refine_rounds,
        workers=args.workers,
        done_by_id=done_by_id,
        ckpt_p=ckpt_p,
    )

    ordered = [done_by_id[s["id"]] for s in samples if s["id"] in done_by_id]
    summary = {
        "model": ASTRA_MODEL,
        "n_samples": len(ordered),
        "max_refine_rounds": args.max_refine_rounds,
        "avg_refine_rounds": round(float(np.mean([r["rounds_executed"] for r in ordered])), 2),
        "avg_api_calls": round(float(np.mean([r["total_api_calls"] for r in ordered])), 2),
        "changed_from_r0_n": sum(1 for r in ordered if r["changed_from_r0"]),
        "stopped_early_n": sum(1 for r in ordered if r["stopped_early"]),
        "avg_latency_s": round(float(np.mean([r["elapsed_s"] for r in ordered])), 1),
        "total_wall_s": round(time.time() - t_start, 1),
        "total_input_tokens": sum(r["input_tokens"] for r in ordered),
        "total_output_tokens": sum(r["output_tokens"] for r in ordered),
        "samples": ordered,
    }
    out_json = args.out_dir / "astra_ndsp113_closedloop_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\nDONE Astra 6.3 NDSP-113 Closed-Loop in {summary['total_wall_s']}s | "
        f"avg_refine_rounds={summary['avg_refine_rounds']} | changed={summary['changed_from_r0_n']}/16 | "
        f"early_stop={summary['stopped_early_n']}/16 | avg_lat={summary['avg_latency_s']}s -> {out_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
