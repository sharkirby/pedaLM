#!/usr/bin/env python3
"""
Zero-Shot Strong Multimodal LLM Closed-Loop Iterative Tone-Tuning Baseline (gpt-6.3-astra).

Architecture:
- Strictly ZERO-SHOT & GT-FREE (never sees GT audio, GT pedalboard, or GT acoustic targets).
- Given the curated 124-plugin MOD Desktop LV2 catalog (grouped by role with exact control symbols,
  ranges, defaults, and enum labels) + SP-Tree Line DSL specification:
  * Round 0 (Audio-Aware Initial Draft):
      - Single-turn: listens to Dry DI audio + user prompt -> outputs initial SP-DSL chain.
      - Multi-turn:  listens to Before (prev_pedalboard) audio + prev SP-DSL + edit request -> outputs edited SP-DSL.
  * LV2 Execution + Compiler Self-Repair:
      - Compiles SP-DSL -> Port-DAG -> renders real LV2 audio via LV2LinuxEngine.
      - On syntax/unknown-plugin/silent-or-clip error, gives 1 immediate deterministic error-feedback retry.
  * Rounds 1..K (Closed-Loop Audio-Feedback Iterative Tuning, default K=3 -> up to 4 total rounds):
      - Sends loudness-matched A/B audio strip:
          Single-turn: [Segment 1: Dry DI] -- 0.45s pause -- [Segment 2: Current Round Rendered Tone]
          Multi-turn:  [Segment 1: Before] -- 0.45s pause -- [Segment 2: Current Round Rendered Tone]
      - Sends GT-free DAW studio meters of the current render (RMS/Peak dBFS, Crest dB, Centroid Hz,
        6-band energy distribution, Reverb/Delay Tail ratio, Stereo Width, param clamp warnings) +
        full trajectory history of prior rounds' DSL & Astra's own audio critiques.
      - Astra listens, diagnoses sonic gaps vs. user prompt, and either stops early (`satisfied=true`,
        allowed from Round >= 1 after hearing its own render) or outputs an improved SP-DSL chain.
- Evaluates EVERY round (R0, R1, R2, R3, Final) with the exact same LV2 DSP metrics as eval_lv2_benchmark.py
  and saves loudness-matched MP3s for side-by-side CLAP & Human listening comparison.
"""

import argparse
import base64
import json
import math
import os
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

sys.path.insert(0, "/data/local/guitar_oia_train/lv2_env")
sys.path.insert(0, "/data/local/guitar_oia_train/scripts")

import lv2_engine_linux as eng
import lv2_rl_env as env
import sp_dsl

ROOT = Path("/data/local/guitar_oia_train")
CONN_PATH = ROOT / ".astra_channel_conn.json"
ASTRA_MODEL = "gpt-6.3-astra"
LV2_LOCK = threading.Lock()


def _fmt_num(v: Any) -> str:
    if v is None:
        return "?"
    fv = float(v)
    if not math.isfinite(fv):
        return "?"
    s = f"{fv:.4g}"
    return s


def build_v5_plugin_catalog_text() -> str:
    """Builds a clean, grouped, zero-shot catalog of all 124 V5 LV2 plugins with exact symbols & bounds."""
    port_index = json.loads((ROOT / "lv2_env/lv2_port_index_linux.json").read_text(encoding="utf-8"))
    v5_uris = json.loads((ROOT / "lv2_env/v5_124_uris.json").read_text(encoding="utf-8"))
    full_cat = json.loads((ROOT / "lv2_env/lv2_fx_catalog_full.json").read_text(encoding="utf-8"))
    cat_by_uri = {p["uri"]: p for p in full_cat.get("plugins", [])}

    group_order = [
        ("amp_cab_sim", "Amp / Preamp / Cabinet Simulation"),
        ("stompbox_drive", "Overdrive / Distortion / Fuzz"),
        ("dynamics_eq_filter", "Dynamics / Compressor / Gate / EQ / Filter / Wah"),
        ("ambient_mod_fx", "Reverb / Delay / Modulation / Pitch / Spatial"),
    ]
    grouped: Dict[str, List[str]] = defaultdict(list)

    for uri in sorted(v5_uris.keys()):
        meta = port_index.get(uri)
        if not meta:
            continue
        cmeta = cat_by_uri.get(uri, {})
        grp = cmeta.get("group", "ambient_mod_fx")
        lv2_cls = [c.replace("Plugin", "") for c in cmeta.get("lv2_classes", []) if c != "Plugin"]
        cls_tag = f" [{'/'.join(lv2_cls[:2])}]" if lv2_cls else ""

        # Map enum scale points from full_cat if present
        sp_by_sym: Dict[str, str] = {}
        for p in cmeta.get("parameters", []):
            pts = p.get("scale_points") or []
            if 1 <= len(pts) <= 6:
                sp_by_sym[p["symbol"].lower()] = "/".join(
                    f"{_fmt_num(pt['value'])}={pt['label']}" for pt in pts
                )

        # Always take authoritative port symbols/bounds from lv2_port_index_linux.json
        ctrl_ports = [p for p in meta.get("ports", []) if p.get("kind") == eng.PORT_CTRL_IN]
        p_chunks = []
        for p in ctrl_ports:
            sym = p["symbol"]
            rng = f"{_fmt_num(p.get('min'))}..{_fmt_num(p.get('max'))},def={_fmt_num(p.get('default'))}"
            enum_hint = sp_by_sym.get(sym.lower())
            if enum_hint:
                p_chunks.append(f"{sym}({rng}; {enum_hint})")
            else:
                p_chunks.append(f"{sym}({rng})")
        p_str = ", ".join(p_chunks) if p_chunks else "(no params)"
        grouped[grp].append(f"- {meta['name']}{cls_tag}: {p_str}")

    sections = []
    for gk, title in group_order:
        items = sorted(grouped.get(gk, []))
        if items:
            sections.append(f"### {title} ({len(items)})\n" + "\n".join(items))
    return "\n\n".join(sections)


def loudness_match_stereo(audio_lr: np.ndarray, target_rms: float = 0.14) -> np.ndarray:
    arr = np.asarray(audio_lr, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=0)
    if arr.shape[0] != 2 and arr.shape[1] == 2:
        arr = arr.T
    rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)) + 1e-9)
    if rms > 1e-6:
        arr = arr * min(target_rms / rms, 8.0)
    peak = float(np.max(np.abs(arr)) + 1e-9)
    if peak > 0.95:
        arr = arr * (0.95 / peak)
    return arr.astype(np.float32)


def encode_mp3(audio_lr: np.ndarray, sr: int, out_path: Path, match_loudness: bool = True) -> None:
    arr = loudness_match_stereo(audio_lr) if match_loudness else np.asarray(audio_lr, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=0)
    if arr.shape[0] == 2:
        arr = arr.T  # (N, 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = out_path.with_suffix(".tmp.wav")
    sf.write(str(tmp_wav), np.clip(arr, -1.0, 1.0), sr, subtype="PCM_16")
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(tmp_wav), "-codec:a", "libmp3lame", "-b:a", "192k", str(out_path)],
        check=True,
    )
    tmp_wav.unlink(missing_ok=True)


def make_ab_strip_mp3(seg1_lr: np.ndarray, seg2_lr: Optional[np.ndarray], sr: int, out_path: Path) -> None:
    s1 = loudness_match_stereo(seg1_lr)
    if seg2_lr is None:
        encode_mp3(s1, sr, out_path, match_loudness=False)
        return
    s2 = loudness_match_stereo(seg2_lr)
    gap = np.zeros((2, int(0.45 * sr)), dtype=np.float32)
    strip = np.concatenate([s1, gap, s2], axis=1)
    encode_mp3(strip, sr, out_path, match_loudness=False)


def format_gt_free_meters(metrics: Dict[str, Any], raw_audio_lr: np.ndarray, valid_score: float) -> str:
    """Returns strictly GT-free objective DAW telemetry of the current rendered audio."""
    arr = np.asarray(raw_audio_lr, dtype=np.float64)
    rms = float(np.sqrt(np.mean(arr ** 2)) + 1e-12)
    peak = float(np.max(np.abs(arr)) + 1e-12)
    rms_db = 20.0 * math.log10(rms)
    peak_db = 20.0 * math.log10(peak)
    b = metrics["bands_6"]
    b_str = (
        f"Sub(<100Hz)={b[0]*100:.1f}%, Bass(100-250Hz)={b[1]*100:.1f}%, "
        f"LowMid(250-700Hz)={b[2]*100:.1f}%, HiMid(0.7-2.2kHz)={b[3]*100:.1f}%, "
        f"Presence(2.2-5.5kHz)={b[4]*100:.1f}%, Air(>5.5kHz)={b[5]*100:.1f}%"
    )
    warn = ""
    if valid_score < 0.999:
        warn = f" | WARNING: some param symbol/bound penalty occurred (param_valid_score={valid_score:.3f}); double-check exact symbol names and ranges!"
    return (
        f"Raw Level: RMS={rms_db:.1f} dBFS, Peak={peak_db:.1f} dBFS | "
        f"Crest Factor={metrics['crest_db']:.1f} dB (lower=more compressed/saturated) | "
        f"Spectral Centroid={metrics['centroid_hz']:.0f} Hz | "
        f"Reverb/Delay Tail vs Body={metrics['tail_vs_body_db']:.1f} dB (higher=wetter tail) | "
        f"Stereo Width={metrics['stereo_width']:.2f} | "
        f"6-Band Share: {b_str}{warn}"
    )


def _try_parse_json(text: str) -> Optional[Dict[str, Any]]:
    t = text.strip()
    # Try fenced json first
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", t, re.S)
    cands = [m.group(1)] if m else []
    s = t.find("{")
    e = t.rfind("}")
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
            with urllib.request.urlopen(req, timeout=85) as r:
                data = json.loads(r.read().decode("utf-8"))
            text = "\n".join(
                c["text"]
                for item in data.get("output", [])
                if item.get("type") == "message"
                for c in item.get("content", [])
                if "text" in c
            ).strip()
            parsed = _try_parse_json(text)
            # Fallback if Astra returned ```dsl ... ``` directly instead of JSON
            if parsed is None:
                dsl_code = sp_dsl.extract_sp_dsl_code(text)
                if dsl_code:
                    parsed = {
                        "audio_diagnosis": text[:400],
                        "satisfied": False,
                        "tuning_plan": "extracted from fenced dsl",
                        "dsl": dsl_code,
                    }
            if parsed is None and attempt < 13:
                payload["prompt_cache_key"] = f"{cache_key}_p{attempt}"
                time.sleep(1.0)
                continue
            return {
                "parsed": parsed,
                "raw_text": text,
                "usage": data.get("usage", {}),
                "elapsed_s": round(time.time() - t0, 2),
            }
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:300]
            payload["prompt_cache_key"] = f"{cache_key}_h{attempt}"
            if e.code == 400 and "Audio input is not supported" in body and attempt < 13:
                time.sleep(0.4)
                continue
            if e.code in (429, 500, 502, 503, 504) and attempt < 13:
                time.sleep(min(20.0, 2.0 * (1.5 ** min(attempt, 5))))
                continue
            raise RuntimeError(f"Astra HTTP {e.code}: {body}")
        except Exception:
            payload["prompt_cache_key"] = f"{cache_key}_e{attempt}"
            if attempt < 13:
                time.sleep(min(12.0, 1.5 * (attempt + 1)))
                continue
            raise
    raise RuntimeError("Astra call failed after 14 attempts")


def select_stratified_20(raw_dir: Path, astra_ckpt_path: Path) -> List[Dict[str, Any]]:
    """
    Deterministically selects 20 representative Test samples:
    - 16 Single-Turn: 4 each from L1, L2, L3, L4, covering all 7 style buckets (2-3 per bucket),
      preferring samples already scored in astra_judge_ckpt.jsonl for rich reference continuity.
    - 4 Multi-Turn: tier1_param (2: 1 guitar + 1 bass), tier2_slot_swap (1), tier3_add_remove (1).
    """
    st_rows = [json.loads(l) for l in (raw_dir / "test_single_turn.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    mt_rows = [json.loads(l) for l in (raw_dir / "test_multi_turn.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    scored_ids = set()
    if astra_ckpt_path.exists():
        for l in astra_ckpt_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                try:
                    scored_ids.add(json.loads(l)["id"])
                except Exception:
                    pass

    # Target counts per style bucket (total 16) and granularity (4 each)
    bucket_quota = {
        "guitar_clean": 2,
        "guitar_overdrive_rock": 3,
        "guitar_high_gain": 2,
        "guitar_fuzz": 3,
        "guitar_ambient_mod": 2,
        "bass_clean": 2,
        "bass_grit_fx": 2,
    }
    gran_quota = {
        "L1_underspecified": 4,
        "L2_shuffled_colloquial": 4,
        "L3_detailed": 4,
        "L4_negative_exclusion": 4,
    }

    # Sort deterministically: already-in-astra-128 first, then by sample_id
    st_sorted = sorted(st_rows, key=lambda r: (0 if r["sample_id"] in scored_ids else 1, r["sample_id"]))
    used_boards = set()
    b_cnt = Counter()
    g_cnt = Counter()
    selected_st = []

    # Greedy stratified matching ensuring distinct underlying boards and exact quotas
    for pass_idx in range(3):
        for r in st_sorted:
            if len(selected_st) >= 16:
                break
            sid = r["sample_id"]
            if any(x["sample_id"] == sid for x in selected_st):
                continue
            b = r["style_bucket"]
            g = r["granularity"]
            board_key = r.get("board_id") or r["sample_id"].split("__")[0]
            if b_cnt[b] >= bucket_quota.get(b, 0):
                continue
            if g_cnt[g] >= gran_quota.get(g, 0):
                continue
            if pass_idx == 0 and board_key in used_boards:
                continue
            selected_st.append(r)
            used_boards.add(board_key)
            b_cnt[b] += 1
            g_cnt[g] += 1

    # Multi-turn: 2 tier1_param (1 guitar, 1 bass), 1 tier2_slot_swap, 1 tier3_add_remove
    mt_sorted = sorted(mt_rows, key=lambda r: r["pair_id"])
    selected_mt = []
    t1_g = [r for r in mt_sorted if r["edit_tier"] == "tier1_param" and r.get("instrument_family") != "bass"]
    t1_b = [r for r in mt_sorted if r["edit_tier"] == "tier1_param" and r.get("instrument_family") == "bass"]
    t2 = [r for r in mt_sorted if r["edit_tier"] == "tier2_slot_swap"]
    t3 = [r for r in mt_sorted if r["edit_tier"] == "tier3_add_remove"]
    for pool in (t1_g, t1_b, t2, t3):
        if pool:
            selected_mt.append(pool[0])

    out = []
    for r in selected_st:
        out.append({"task": "single_turn", "id": r["sample_id"], "raw": r})
    for r in selected_mt:
        out.append({"task": "multi_turn", "id": r["pair_id"], "raw": r})
    return out


def make_system_prompt(catalog_text: str) -> str:
    return f"""You are a world-class electric guitar and bass tone engineer operating a real MOD Desktop LV2 DSP pedalboard engine.
Your job is to design or iteratively refine an LV2 pedalboard chain purely from the musician's tone request and real audio listening feedback (closed-loop studio tuning).

## Output Format (STRICT JSON ONLY)
Return ONLY a single valid JSON object with these exact 4 keys:
{{
  "audio_diagnosis": "Detailed acoustic diagnosis in Chinese of what you hear in the audio clip (gain/saturation texture, low/mid/high balance, pick attack/dynamics, modulation/reverb tail depth, harshness/muddiness, and any gap vs. the user's request; for Round 0, describe the input audio and your initial chain design).",
  "satisfied": false,
  "tuning_plan": "Concrete knob/plugin/order adjustments for this round (empty string if satisfied=true).",
  "dsl": "Complete SP-Tree Line DSL pedalboard chain (newline-separated, max 8 blocks)."
}}

## SP-Tree Line DSL Syntax
- Serial chain: one device per line in exact signal order:
  <Exact Plugin Name>(param1=val1, param2=val2)
- Omitted parameters automatically take their plugin defaults. For all-default plugin write `<Exact Plugin Name>()`.
- Optional parallel split/merge (wet/dry blend, dual amp, bass crossover):
  split:
    A(w=0.7):
      <PluginA>(...)
    B(w=0.3):
      <PluginB>(...)
- CRITICAL RULES:
  1. Plugin names MUST match the catalog below character-for-character (case & punctuation exact!).
  2. Parameter symbols MUST match the exact symbols listed for that plugin and stay within `[min..max]`.
  3. Keep chains practical (typically 1-6 blocks, NEVER > 8 blocks).
  4. For negative exclusion constraints (e.g., "别加混响/失真", "增益别太猛", "留点干声"), ensure the ACTUAL RENDERED AUDIO strictly obeys them — not just the plugin list!
  5. For multi-turn editing, preserve untouched blocks from the initial chain unless the edit truly requires changing them, and focus tightly on the musician's requested direction & magnitude.
  6. The input Dry DI is ALREADY recorded on the specified instrument in its natural pitch register (an Electric Bass DI is already a real bass — NEVER add octave-down pitch shifters like `Drop` unless the musician explicitly asks for octave/pitch-shift effects!).
  7. In Round 0, ALWAYS set `"satisfied": false` (you have not heard your rendered tone yet). In Round >= 1, set `"satisfied": true` ONLY if the rendered audio in Segment 2 already closely nails every aspect of the user's prompt (including tone, dynamics, space, and exclusions); otherwise set `"satisfied": false` and provide an improved `"dsl"`.

## Available 124 LV2 Plugins & Exact Control Ports
{catalog_text}
"""


def parse_and_render_dsl(dsl_text: str, di_key: str) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    if not dsl_text or not str(dsl_text).strip():
        return None, {"ok": False, "valid_score": 0.0, "reason": "empty_dsl", "audio": None, "metrics": None}
    raw_txt = str(dsl_text).strip()
    cleaned = sp_dsl.extract_sp_dsl_code(raw_txt) if "```" in raw_txt else raw_txt
    if not cleaned:
        cleaned = raw_txt
    board, err = sp_dsl.parse_sp_dsl(cleaned)
    if board is None:
        return None, {"ok": False, "valid_score": 0.0, "reason": f"parse_error:{err}", "audio": None, "metrics": None}
    with LV2_LOCK:
        res = env.validate_and_render(board, di_key=di_key)
    return board, res


def evaluate_vs_gt(
    res: Dict[str, Any],
    board: Optional[Dict[str, Any]],
    task: str,
    raw: Dict[str, Any],
    gt_res: Dict[str, Any],
    prev_res: Optional[Dict[str, Any]],
    prev_board: Optional[Dict[str, Any]],
    di_key: str,
) -> Dict[str, Any]:
    if not res.get("ok") or board is None:
        return {"lv2_ok": False, "reason": res.get("reason", "fail"), "valid_score": res.get("valid_score", 0.0)}
    sr = res["sr"]
    act_sec = res["act_sec"]
    dist = env.composite_sound_matching_distance(
        res["audio"], res["metrics"], gt_res["audio"], gt_res["metrics"], sr, act_sec
    )
    out = {
        "lv2_ok": True,
        "reason": "ok",
        "valid_score": res["valid_score"],
        "d_act": round(float(dist["d_act"]), 4),
        "d_tail": round(float(dist["d_tail"]), 4),
        "d_phys": round(float(dist["d_phys"]), 4),
        "phi": round(float(dist["phi"]), 4),
    }
    if task == "multi_turn" and prev_res is not None and prev_board is not None and prev_res.get("ok"):
        prev_dist = env.composite_sound_matching_distance(
            prev_res["audio"], prev_res["metrics"], gt_res["audio"], gt_res["metrics"], sr, act_sec
        )
        phi_prev = float(prev_dist["phi"])
        da, dt = eng.split_active_tail_mr_stft(prev_res["audio"], res["audio"], sr, act_sec)
        dir_score, _ = env.verify_text_edit_direction(raw["user_followup"], prev_res["metrics"], res["metrics"], da, dt)
        pres = env.minimal_edit_preservation_score(
            raw["prev_pedalboard_json"]["blocks"],
            res["resolved_blocks"],
            expected_preserved=(raw.get("json_diff") or {}).get("strictly_preserved_plugins"),
        )
        out["phi_prev"] = round(phi_prev, 4)
        out["closer_to_gt"] = bool(out["phi"] < phi_prev)
        out["direction_score"] = round(float(dir_score), 4)
        out["preservation_pct"] = round(100.0 * float(pres), 2)
    return out


def run_one_sample(
    item: Dict[str, Any],
    conn: Dict[str, str],
    system_prompt: str,
    audio_dir: Path,
    strip_dir: Path,
    max_rounds: int = 4,
) -> Dict[str, Any]:
    sid = item["id"]
    task = item["task"]
    raw = item["raw"]
    di_key = "bass" if raw.get("instrument_family") == "bass" else "strat"
    _, di_lr, sr, act_sec = env.get_engine_and_di(di_key)
    is_mt = task == "multi_turn"

    # Render GT (for post-hoc offline evaluation ONLY; NEVER shown to Astra!)
    gt_board = raw["updated_pedalboard_json"] if is_mt else raw["target_pedalboard_json"]
    prev_board = raw["prev_pedalboard_json"] if is_mt else None
    with LV2_LOCK:
        gt_res = env.validate_and_render(gt_board, di_key=di_key)
        prev_res = env.validate_and_render(prev_board, di_key=di_key) if is_mt else None
    prev_dsl = sp_dsl.board_json_to_sp_dsl(prev_board) if is_mt else ""
    gt_dsl = sp_dsl.board_json_to_sp_dsl(gt_board)

    # Anchor audio (Dry DI for single-turn; Before tone for multi-turn)
    anchor_lr = prev_res["audio"] if (is_mt and prev_res and prev_res.get("ok")) else di_lr
    encode_mp3(di_lr, sr, audio_dir / f"{sid}_dry.mp3")
    if gt_res.get("ok"):
        encode_mp3(gt_res["audio"], sr, audio_dir / f"{sid}_gt.mp3")
    if is_mt and prev_res and prev_res.get("ok"):
        encode_mp3(prev_res["audio"], sr, audio_dir / f"{sid}_prev.mp3")

    prompt_txt = raw["user_followup"] if is_mt else raw["user_prompt"]
    inst_label = "Electric Bass" if di_key == "bass" else "Electric Guitar"
    t_sample0 = time.time()

    rounds_log: List[Dict[str, Any]] = []
    history_summaries: List[str] = []
    total_input_tok = 0
    total_output_tok = 0
    total_api_calls = 0

    cur_dsl = prev_dsl if is_mt else ""
    cur_res: Optional[Dict[str, Any]] = prev_res if is_mt else None
    cur_board: Optional[Dict[str, Any]] = prev_board if is_mt else None

    for r_idx in range(max_rounds):
        strip_mp3 = strip_dir / f"{sid}_in_r{r_idx}.mp3"
        if r_idx == 0:
            make_ab_strip_mp3(anchor_lr, None, sr, strip_mp3)
            if not is_mt:
                user_msg = (
                    f"## Task: Single-Turn Tone Design (Round 0 — Initial Draft)\n"
                    f"- Instrument: {inst_label}\n"
                    f"- Attached Audio: The raw Dry DI clip (4.0s: ~3.0s playing + 1.0s tail).\n"
                    f"- Musician's Tone Request: {prompt_txt}\n\n"
                    f"Listen closely to the Dry DI clip, then design your initial Round 0 SP-Tree Line DSL pedalboard chain. "
                    f"Set `\"satisfied\": false` since you will listen to your rendered result in Round 1."
                )
            else:
                prev_meters = format_gt_free_meters(prev_res["metrics"], prev_res["audio"], prev_res["valid_score"]) if (prev_res and prev_res.get("ok")) else "N/A"
                user_msg = (
                    f"## Task: Multi-Turn Tone Editing (Round 0 — Initial Edit)\n"
                    f"- Instrument: {inst_label}\n"
                    f"- Attached Audio: Current BEFORE tone rendered by the initial pedalboard.\n"
                    f"- Current BEFORE Pedalboard (SP-DSL):\n```dsl\n{prev_dsl}\n```\n"
                    f"- BEFORE Studio Meters: {prev_meters}\n"
                    f"- Musician's Edit Request: {prompt_txt}\n\n"
                    f"Listen closely to the BEFORE audio, keep untouched blocks stable where appropriate, "
                    f"and output your Round 0 edited SP-DSL chain. Set `\"satisfied\": false` so you can verify by ear in Round 1."
                )
        else:
            # Closed-loop listening round!
            if cur_res and cur_res.get("ok"):
                make_ab_strip_mp3(anchor_lr, cur_res["audio"], sr, strip_mp3)
                meters_str = format_gt_free_meters(cur_res["metrics"], cur_res["audio"], cur_res["valid_score"])
                seg1_name = "BEFORE tone (initial pedalboard)" if is_mt else "Dry DI"
                audio_desc = (
                    f"Two loudness-matched clips separated by 0.45s silence:\n"
                    f"  - Segment 1 (0.0s–4.0s): {seg1_name}\n"
                    f"  - Segment 2 (4.45s–8.45s): YOUR Round {r_idx-1} rendered tone"
                )
            else:
                make_ab_strip_mp3(anchor_lr, None, sr, strip_mp3)
                meters_str = f"RENDER FAILED: {cur_res.get('reason') if cur_res else 'unknown'}"
                audio_desc = "Only the input anchor clip (your previous chain failed LV2 rendering)."

            hist_block = "\n".join(history_summaries)
            extra_mt = f"- Initial BEFORE Pedalboard:\n```dsl\n{prev_dsl}\n```\n" if is_mt else ""
            user_msg = (
                f"## Closed-Loop Audio-Feedback Tuning (Round {r_idx} of {max_rounds - 1})\n"
                f"- Task: {'Multi-Turn Editing' if is_mt else 'Single-Turn Tone Design'} ({inst_label})\n"
                f"- Musician's Request: {prompt_txt}\n"
                f"{extra_mt}"
                f"- Attached Audio: {audio_desc}\n"
                f"- Current Round {r_idx-1} Pedalboard (SP-DSL):\n```dsl\n{cur_dsl}\n```\n"
                f"- Current Round {r_idx-1} Objective Studio Meters: {meters_str}\n\n"
                f"## Previous Rounds History\n{hist_block}\n\n"
                f"Listen carefully to Segment 2 and compare it against the musician's request (and Segment 1). "
                f"Diagnose any remaining sonic mismatch (gain/clipping character, EQ/harshness/muddiness, attack/dynamics, "
                f"modulation/reverb wet level & tail, or negative exclusion violations). "
                f"If Segment 2 ALREADY nails the request cleanly, set `\"satisfied\": true` and repeat the current DSL. "
                f"Otherwise set `\"satisfied\": false` and output an improved SP-DSL chain."
            )

        # Call Astra (with up to 1 immediate compiler self-repair if LV2/parse fails!)
        repair_used = False
        parsed = None
        board = None
        res = None
        cand_dsl = ""
        api_elapsed = 0.0

        for sub_try in range(2):
            prompt_use = user_msg
            if sub_try == 1:
                repair_used = True
                prompt_use = (
                    user_msg
                    + f"\n\n## COMPILER / DSP ERROR FROM PREVIOUS ATTEMPT\n"
                    + f"Your proposed DSL failed LV2 compilation/QC with error: `{res.get('reason')}`.\n"
                    + f"Broken DSL was:\n```dsl\n{cand_dsl}\n```\n"
                    + f"Fix the exact plugin name / syntax / extreme gain or silent output immediately and return valid JSON."
                )
            resp = call_astra_multimodal(
                conn,
                system_prompt=system_prompt,
                user_text=prompt_use,
                mp3_path=strip_mp3,
                cache_key=f"astra_zs20_{sid}_r{r_idx}_t{sub_try}",
            )
            total_api_calls += 1
            api_elapsed += resp["elapsed_s"]
            u = resp.get("usage") or {}
            total_input_tok += int(u.get("input_tokens") or 0)
            total_output_tok += int(u.get("output_tokens") or 0)

            parsed = resp.get("parsed") or {}
            cand_dsl = str(parsed.get("dsl") or "").strip()
            satisfied = bool(parsed.get("satisfied", False)) and (r_idx >= 1)

            # If Astra is satisfied in Round >= 1 and left dsl empty/same, keep previous valid board
            if satisfied and (not cand_dsl or cand_dsl == cur_dsl) and cur_res and cur_res.get("ok"):
                board, res = cur_board, cur_res
                cand_dsl = cur_dsl
                break

            board, res = parse_and_render_dsl(cand_dsl, di_key=di_key)
            if res.get("ok"):
                break

        # Evaluate this round offline against GT
        ev = evaluate_vs_gt(res, board, task, raw, gt_res, prev_res, prev_board, di_key)
        r_mp3_rel = None
        if res.get("ok"):
            r_mp3_name = f"{sid}_astra_r{r_idx}.mp3"
            encode_mp3(res["audio"], sr, audio_dir / r_mp3_name)
            r_mp3_rel = f"audio/{r_mp3_name}"

        satisfied_final = bool((parsed or {}).get("satisfied", False)) and (r_idx >= 1) and bool(res.get("ok"))
        diag_txt = str((parsed or {}).get("audio_diagnosis") or "").strip()
        plan_txt = str((parsed or {}).get("tuning_plan") or "").strip()

        rounds_log.append(
            {
                "round": r_idx,
                "satisfied": satisfied_final,
                "repair_used": repair_used,
                "api_elapsed_s": round(api_elapsed, 2),
                "audio_diagnosis": diag_txt,
                "tuning_plan": plan_txt,
                "dsl": cand_dsl,
                "mp3": r_mp3_rel,
                "eval": ev,
            }
        )

        # Update current state (if this round failed LV2 completely, retain previous valid board for next round? No, update DSL so it sees what failed, unless satisfied)
        cur_dsl = cand_dsl
        cur_board = board
        cur_res = res
        history_summaries.append(
            f"- Round {r_idx} ({'OK' if res.get('ok') else 'FAIL:' + str(res.get('reason'))}): "
            f"Diagnosis={diag_txt[:220]} | Plan={plan_txt[:160]}"
        )

        if satisfied_final:
            break

    # Final output = last LV2-valid round (or last round if none succeeded)
    final_rec = rounds_log[-1]
    if not final_rec["eval"].get("lv2_ok"):
        for r in reversed(rounds_log):
            if r["eval"].get("lv2_ok"):
                final_rec = r
                break

    return {
        "id": sid,
        "task": task,
        "granularity": raw.get("granularity", ""),
        "edit_tier": raw.get("edit_tier", ""),
        "style_bucket": raw.get("style_bucket", ""),
        "instrument_family": raw.get("instrument_family", ""),
        "prompt": prompt_txt,
        "prev_dsl": prev_dsl,
        "gt_dsl": gt_dsl,
        "dry_mp3": f"audio/{sid}_dry.mp3",
        "prev_mp3": f"audio/{sid}_prev.mp3" if is_mt else None,
        "gt_mp3": f"audio/{sid}_gt.mp3",
        "n_rounds_executed": len(rounds_log),
        "stopped_early": bool(rounds_log[-1]["satisfied"]),
        "total_api_calls": total_api_calls,
        "total_elapsed_s": round(time.time() - t_sample0, 2),
        "total_input_tokens": total_input_tok,
        "total_output_tokens": total_output_tok,
        "round0": rounds_log[0],
        "final": final_rec,
        "rounds": rounds_log,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-v5", default=str(ROOT / "dataset/raw_v5"))
    ap.add_argument("--astra-judge-ckpt", default=str(ROOT / "checkpoints/human_eval_sft_v5/astra_judge_ckpt.jsonl"))
    ap.add_argument("--out-dir", default=str(ROOT / "checkpoints/astra_zeroshot_20"))
    ap.add_argument("--max-rounds", type=int, default=4, help="Total rounds including R0 (4 = R0 + up to 3 listening rounds)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    audio_dir = out_dir / "audio"
    strip_dir = out_dir / "strips"
    out_dir.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)
    strip_dir.mkdir(parents=True, exist_ok=True)

    conn = json.loads(CONN_PATH.read_text(encoding="utf-8"))
    catalog_text = build_v5_plugin_catalog_text()
    system_prompt = make_system_prompt(catalog_text)
    (out_dir / "system_prompt_catalog.txt").write_text(system_prompt, encoding="utf-8")
    print(f"Built 124-plugin catalog system prompt ({len(system_prompt)} chars ~ {len(system_prompt)//3.5:.0f} tokens)", flush=True)

    subset = select_stratified_20(Path(args.raw_v5), Path(args.astra_judge_ckpt))
    if args.limit > 0:
        subset = subset[: args.limit]
    (out_dir / "subset20_ids.json").write_text(
        json.dumps(
            [
                {
                    "id": x["id"],
                    "task": x["task"],
                    "group": x["raw"].get("granularity") or x["raw"].get("edit_tier"),
                    "style_bucket": x["raw"].get("style_bucket"),
                }
                for x in subset
            ],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Selected {len(subset)} stratified Test samples (single={sum(x['task']=='single_turn' for x in subset)}, multi={sum(x['task']=='multi_turn' for x in subset)})", flush=True)

    # Pre-warm LV2 engine on main thread before ThreadPoolExecutor
    env.get_engine_and_di("strat")
    env.get_engine_and_di("bass")

    ckpt_path = out_dir / "astra_zeroshot_20_ckpt.jsonl"
    done: Dict[str, Dict[str, Any]] = {}
    if ckpt_path.exists():
        for l in ckpt_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                try:
                    o = json.loads(l)
                    done[o["id"]] = o
                except Exception:
                    pass

    pending = [x for x in subset if x["id"] not in done]
    print(f"Resuming: done={len(done)}, pending={len(pending)}, max_rounds={args.max_rounds}, workers={args.workers}", flush=True)

    write_lock = threading.Lock()
    t0 = time.time()

    def _worker(it: Dict[str, Any]) -> Dict[str, Any]:
        return run_one_sample(it, conn, system_prompt, audio_dir, strip_dir, max_rounds=args.max_rounds)

    if pending:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(_worker, it): it["id"] for it in pending}
            for fut in as_completed(futs):
                sid = futs[fut]
                try:
                    rec = fut.result()
                    with write_lock:
                        done[sid] = rec
                        with open(ckpt_path, "a", encoding="utf-8") as f:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    r0_phi = rec["round0"]["eval"].get("phi")
                    fin_phi = rec["final"]["eval"].get("phi")
                    print(
                        f"[{len(done)}/{len(subset)}] {sid} ({rec['task']}) | "
                        f"rounds={rec['n_rounds_executed']} (calls={rec['total_api_calls']}, {rec['total_elapsed_s']}s) | "
                        f"R0_phi={r0_phi} -> Final_phi={fin_phi} | ok={rec['final']['eval'].get('lv2_ok')}",
                        flush=True,
                    )
                except Exception as e:
                    print(f"[ERROR] {sid}: {e}", flush=True)
                    traceback.print_exc()

    # Aggregate summary by round
    ordered = [done[x["id"]] for x in subset if x["id"] in done]

    def _agg_round(recs: List[Dict[str, Any]], key_fn) -> Dict[str, Any]:
        phis, acts, tails, phys = [], [], [], []
        ok_cnt = 0
        closer, dirs, press = [], [], []
        for rec in recs:
            r_obj = key_fn(rec)
            ev = r_obj["eval"]
            if ev.get("lv2_ok"):
                ok_cnt += 1
                phis.append(ev["phi"])
                acts.append(ev["d_act"])
                tails.append(ev["d_tail"])
                phys.append(ev["d_phys"])
                if "closer_to_gt" in ev:
                    closer.append(1.0 if ev["closer_to_gt"] else 0.0)
                    dirs.append(ev["direction_score"])
                    press.append(ev["preservation_pct"])
        out = {
            "n": len(recs),
            "lv2_ok_pct": round(100.0 * ok_cnt / max(len(recs), 1), 2),
            "mean_phi": round(float(np.mean(phis)), 4) if phis else None,
            "mean_d_act": round(float(np.mean(acts)), 4) if acts else None,
            "mean_d_tail": round(float(np.mean(tails)), 4) if tails else None,
            "mean_d_phys": round(float(np.mean(phys)), 4) if phys else None,
        }
        if closer:
            out["closer_to_gt_pct"] = round(100.0 * float(np.mean(closer)), 2)
            out["mean_direction"] = round(float(np.mean(dirs)), 4)
            out["mean_preservation_pct"] = round(float(np.mean(press)), 2)
        return out

    st_recs = [r for r in ordered if r["task"] == "single_turn"]
    mt_recs = [r for r in ordered if r["task"] == "multi_turn"]

    # Round-by-round trajectory (carrying forward early-stopped samples to later round slots)
    def _at_round(rec, k):
        return rec["rounds"][min(k, len(rec["rounds"]) - 1)]

    summary = {
        "model": ASTRA_MODEL,
        "max_rounds": args.max_rounds,
        "n_completed": len(ordered),
        "avg_rounds_executed": round(float(np.mean([r["n_rounds_executed"] for r in ordered])), 2) if ordered else 0,
        "avg_api_calls": round(float(np.mean([r["total_api_calls"] for r in ordered])), 2) if ordered else 0,
        "avg_latency_sec": round(float(np.mean([r["total_elapsed_s"] for r in ordered])), 2) if ordered else 0,
        "total_wall_sec": round(time.time() - t0, 1),
        "single_turn": {
            f"round_{k}": _agg_round(st_recs, lambda r, k=k: _at_round(r, k))
            for k in range(args.max_rounds)
        }
        | {"final": _agg_round(st_recs, lambda r: r["final"])},
        "multi_turn": {
            f"round_{k}": _agg_round(mt_recs, lambda r, k=k: _at_round(r, k))
            for k in range(args.max_rounds)
        }
        | {"final": _agg_round(mt_recs, lambda r: r["final"])},
    }
    (out_dir / "astra_zeroshot_20_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n================ ASTRA 6.3 ZERO-SHOT CLOSED-LOOP SUMMARY ================", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
