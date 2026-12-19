#!/usr/bin/env python3
"""
V7 High-Gain & Full-NDSP Expansion Annotation Pipeline on Linux GPU server (CPU + Cloud LALM, 0 GPU usage!).

Mirrors the exact V5/V6 H-OIA-CoT / PIA-CoT annotation pipeline:
  Stage 2 (16-Core Deterministic LV2 Pre-Render):
    - Merges verified repaired MOD community heavy-metal boards + deduplicated full NDSP->MOD boards
    - Renders progressive signal-flow (DRY -> S1 -> ... -> FULL) + Role-Stratified Top-3 Parameter
      Sensitivity Contrasts (LOW 12% vs HIGH 85%) into compact 24kHz 96kbps labeled MP3s
    - Writes exact V5-compatible `manifests/single_turn_jobs.jsonl`
  Stage 3 (10-Worker Concurrent `gpt-6.3-astra` Audio-Grounded Anchor Factory):
    - Uses `/data/local/guitar_oia_train/.astra_channel_conn.json` (zero hardcoded secrets)
    - Uses exact natural first-person `build_astra_single_prompt` + `strict_audit`
      (100% plugin coverage, 0 meta leaks, 0 brand leaks, 0 probe-value leaks, 0 plugin names in prompt)
    - Crash-safe append-only `checkpoints/astra_single.jsonl` + `progress_status.json`

Usage on Linux GPU server:
  LD_PRELOAD=/data/local/guitar_oia_train/lv2_env/libdet_rng.so \
  /data/local/guitar_oia_train/venv/bin/python \
  /data/local/guitar_oia_train/scripts/annotate_expansion_v7_linux.py --stage both --workers 16 --astra-workers 10
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import multiprocessing
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import wave
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path("/data/local/guitar_oia_train")
sys.path.insert(0, str(ROOT / "lv2_env"))
import lv2_engine_linux as eng  # type: ignore
import sp_dsl  # type: ignore

WORK_DIR = ROOT / "dataset" / "high_gain_ndsp_expansion"
ANNO_DIR = WORK_DIR / "annotation_v7"
AUDIO_DIR = ANNO_DIR / "audio_single"
MANIFEST_DIR = ANNO_DIR / "manifests"
CKPT_DIR = ANNO_DIR / "checkpoints"
for _d in (AUDIO_DIR, MANIFEST_DIR, CKPT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

DI_DIR = ROOT / "di_bank"
CONN_PATH = ROOT / ".astra_channel_conn.json"
ASTRA_MODEL = "gpt-6.3-astra"
CATALOG_136_PATH = WORK_DIR / "plugin_catalog_136.json"

BYPASS_SYMBOLS = {"bypass", "lv2_enabled", "enabled", "enable", "on", "active", "sidech"}

PLAN_B_URIS = {
    "http://guitarix.sourceforge.net/plugins/gx_jcm800pre_#_jcm800pre_",
    "http://guitarix.sourceforge.net/plugins/gx_jcm800pre_#_jcm800pre_st",
    "http://guitarix.sourceforge.net/plugins/gxmetal_amp#metal_amp",
    "http://guitarix.sourceforge.net/plugins/gxmetal_head#metal_head",
    "http://guitarix.sourceforge.net/plugins/gx_mbdistortion_#_mbdistortion_",
    "http://guitarix.sourceforge.net/plugins/gx_shakatube_#_shakatube_",
    "http://guitarix.sourceforge.net/plugins/gx_rat_#_rat_",
    "http://guitarix.sourceforge.net/plugins/gxbooster#booster",
    "http://guitarix.sourceforge.net/plugins/gx_amp#GUITARIX",
    "http://guitarix.sourceforge.net/plugins/gx_amp_stereo#GUITARIX_ST",
    "http://guitarix.sourceforge.net/plugins/gxts9#ts9sim",
    "http://guitarix.sourceforge.net/plugins/gx_studiopre_#_studiopre_",
}

PLAYING_HINTS = {
    "Gibson_chug.wav": "tight palm-muted heavy metal rhythm chug riff",
    "Gibson_rock_solo.wav": "expressive high-gain electric guitar melodic solo phrasing",
    "Rock_strat.wav": "dynamic electric guitar rock rhythm chord strumming and riffing",
    "Funk_strat.wav": "percussive syncopated electric guitar funk rhythm comping",
    "Gibson_jazz.wav": "warm chord-melody electric guitar phrasing",
    "fingering_bass.wav": "fingerstyle electric bass groove",
}

LEAK_PAT = re.compile(
    r"(ground truth|audio clip|segment \d|contrast|telemetry|BEFORE/AFTER|探针|遥测|录音片段|对比音频|声学事实|事实表|由系统|系统默认|严禁臆造|tier1_param|tier2_slot_swap|tier3_add_remove|omitted_fx_zh|L1_underspecified|L2_shuffled_colloquial|L3_detailed|L4_negative_exclusion|user_prompt|acoustic_fact_sheet|per_block_heard_facts|param_tradeoffs_zh|\[[1-4]\.|约束提取|根风格锚定|信号流架构选型|声学参数双向权衡|现状诊断与意图拆解|最小充分编辑策略|变更与补偿校准|开放维度|视为开放)",
    re.I,
)
PROBE_NUM_PAT = re.compile(r"(?<![\d.])(0\.12|0\.85)(?![\d])")
BRAND_PAT = re.compile(r"\b(Fender|Stratocaster|Strat|Gibson|Les Paul|Neural DSP|Soldano|Nolly|Petrucci|Misha|Rabea|Cory Wong|John Mayer|Tone King|Darkglass|Plini|Mateus Asato)\b|芬达|吉布森", re.I)

LOCK_CKPT = threading.Lock()
LOCK_STATS = threading.Lock()


def _plugin_aliases(name: str) -> List[str]:
    aliases = [name.strip()]
    base = name.split(" - ")[0].strip()
    if len(base) >= 3 and base not in aliases:
        aliases.append(base)
    no_paren = re.sub(r"\s*\([^)]*\)\s*$", "", base).strip()
    if len(no_paren) >= 3 and no_paren not in aliases:
        aliases.append(no_paren)
    return aliases


def _plugin_mentioned(name: str, text: str) -> bool:
    tl = (text or "").lower()
    return any(a.lower() in tl for a in _plugin_aliases(name))


def _try_parse_json(text: str) -> Optional[Dict[str, Any]]:
    s = (text or "").strip()
    if not s:
        return None
    if "```" in s:
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.S)
        if m:
            s = m.group(1)
    i0 = s.find("{")
    i1 = s.rfind("}")
    if i0 >= 0 and i1 > i0:
        s = s[i0:i1 + 1]
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def strict_audit(cot: str, target_json: Dict[str, Any], user_prompt: str) -> Dict[str, Any]:
    cot_s = (cot or "").strip()
    leaks = LEAK_PAT.findall(cot_s)
    target_num_strs = set()
    for b in target_json.get("blocks", []):
        for v in b.get("params", {}).values():
            if isinstance(v, (int, float)):
                target_num_strs.add(str(v))
                target_num_strs.add(f"{v:.2f}")
                target_num_strs.add(f"{v:.3f}".rstrip("0").rstrip("."))
    for m in PROBE_NUM_PAT.findall(cot_s):
        if m not in target_num_strs:
            leaks.append(m)
    brand_leaks = BRAND_PAT.findall((user_prompt or "") + " " + cot_s)
    generic_words = {"reverb", "delay", "chorus", "flanger", "phaser", "tremolo", "overdrive", "distortion", "fuzz", "drop", "capo", "comp", "eq"}
    prompt_plugin_leaks = []
    up_l = (user_prompt or "").lower()
    for b in target_json["blocks"]:
        for a in _plugin_aliases(b["plugin"]):
            al = a.lower()
            if len(al) >= 4 and al not in generic_words and al in up_l:
                prompt_plugin_leaks.append(b["plugin"])
                break
    len_ok = len(cot_s) >= 100
    cov = sum(1 for b in target_json["blocks"] if _plugin_mentioned(b["plugin"], cot_s)) / max(len(target_json["blocks"]), 1)
    ok = bool(user_prompt and len_ok and cov >= 0.99 and not leaks and not brand_leaks and not prompt_plugin_leaks)
    return {
        "pass": ok,
        "len_ok": len_ok,
        "cot_chars": len(cot_s),
        "plugin_coverage": round(cov, 2),
        "leaks": leaks,
        "brand_leaks": brand_leaks,
        "prompt_plugin_leaks": prompt_plugin_leaks,
    }


def _role_for_plugin(name: str, group: str = "") -> str:
    low = (name + " " + group).lower()
    if "gate" in low:
        return "gate"
    if "comp" in low or "limiter" in low:
        return "dynamics"
    if "cab" in low:
        return "cabinet"
    if any(k in low for k in ("jcm800", "metalamp", "metalhead", "gxamplifier", "gxepic", "bottlerocket", "creammachine", "hotbox", "plexi", "svt", "vbass", "supersonic", "blueamp", "boobtube", "studiopre")):
        return "amp"
    if any(k in low for k in ("collision", "tubescreamer", "gxts9", "gxsd1", "booster", "metaltone", "rat", "shredmaster", "ds1", "shakatube", "tubedistortion", "multiband", "liquiddrive", "muff", "fuzz", "drive", "dist")):
        return "drive"
    if any(k in low for k in ("reverb", "roomy", "plate", "hall", "room", "shiroverb")):
        return "reverb"
    if any(k in low for k in ("delay", "echo", "modulay", "bollie")):
        return "delay"
    if any(k in low for k in ("chorus", "flanger", "phaser", "tremolo", "vibrato")):
        return "modulation"
    return "eq_filter"


def _param_bucket(role: str, sym: str) -> str:
    s = sym.lower()
    if role in ("reverb", "delay", "modulation") or any(k in s for k in ("decay", "fb", "wet", "delay", "late", "early", "mix", "depth", "freq")):
        return "space_mod"
    if any(k in s for k in ("gain", "drive", "dist", "p6v", "pregain", "sustain", "boost", "level", "volume", "input")):
        return "gain_drive"
    return "tone_cab_eq"


# ---------------------------------------------------------------------------
# Stage 2: 16-Core Linux LV2 Pre-Render Worker
# ---------------------------------------------------------------------------

_P_HOST: Optional[eng.LV2LinuxEngine] = None
_P_DIS: Dict[str, Tuple[np.ndarray, int, float]] = {}


def _init_prerender_worker() -> None:
    global _P_HOST, _P_DIS
    _P_HOST = eng.LV2LinuxEngine(sample_rate=48000)
    for fname in PLAYING_HINTS:
        fp = DI_DIR / fname
        if fp.exists():
            _P_DIS[fname] = eng.load_di_wav(str(fp), target_peak_db=-8.0, max_sec=2.4, tail_sec=0.55)


def _norm_clip(x: np.ndarray, sr: int = 48000, act_sec: float = 2.4) -> np.ndarray:
    y = np.nan_to_num(x.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0).copy()
    # Suppress cold-start 20ms LV2 filter pop
    zn = min(int(0.018 * sr), y.shape[1] // 8)
    fn = min(int(0.035 * sr), y.shape[1] // 4)
    if fn > zn:
        y[:, :zn] = 0.0
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fn - zn, dtype=np.float32)))
        y[:, zn:fn] *= ramp[None, :]
    s0 = min(int(0.08 * sr), y.shape[1] // 6)
    n_act = min(y.shape[1], int(act_sec * sr))
    body = y[:, s0:max(s0 + 1, n_act)]
    rms = float(np.sqrt(np.mean(body ** 2)) + 1e-12)
    if rms < 1e-7:
        return y
    g = min((10.0 ** (-18.0 / 20.0)) / rms, (10.0 ** (-1.0 / 20.0)) / (float(np.max(np.abs(y))) + 1e-12))
    return np.clip(y * g, -0.99, 0.99).astype(np.float32)


def _dsp_summary(audio_lr: np.ndarray, sr: int, act_sec: float) -> Dict[str, Any]:
    s0 = min(int(0.08 * sr), audio_lr.shape[1] // 6)
    n_act = min(audio_lr.shape[1], int(act_sec * sr))
    act = audio_lr[:, s0:n_act]
    tail = audio_lr[:, n_act:] if audio_lr.shape[1] > n_act + 100 else np.zeros((2, 1), dtype=np.float32)
    mono = 0.5 * (act[0].astype(np.float64) + act[1].astype(np.float64))
    mono = mono - np.mean(mono)
    tail_m = 0.5 * (tail[0].astype(np.float64) + tail[1].astype(np.float64))
    rms = float(np.sqrt(np.mean(mono ** 2)) + 1e-12)
    peak = float(np.percentile(np.abs(mono), 99.9) + 1e-12)
    rms_db = 20.0 * math.log10(rms)
    crest_db = 20.0 * math.log10(peak) - rms_db
    tail_db = 20.0 * math.log10(float(np.sqrt(np.mean(tail_m ** 2)) + 1e-12)) - rms_db
    side = 0.5 * (act[0].astype(np.float64) - act[1].astype(np.float64))
    sw = float(np.sqrt(np.mean(side ** 2)) / (rms + 1e-12))
    win = np.hanning(2048)
    mags = [np.abs(np.fft.rfft(mono[i:i+2048] * win)) for i in range(0, max(1, len(mono) - 2048), 1024) if len(mono[i:i+2048]) == 2048]
    mag = np.mean(mags, axis=0) if mags else np.abs(np.fft.rfft(mono))
    freqs = np.fft.rfftfreq(2048, d=1.0 / sr) if mags else np.fft.rfftfreq(len(mono), d=1.0 / sr)
    p = mag ** 2
    ps = float(np.sum(p) + 1e-12)
    cent = float(np.sum(freqs * mag) / (float(np.sum(mag)) + 1e-12))
    lo = round(100.0 * float(np.sum(p[freqs < 250])) / ps, 1)
    mid = round(100.0 * float(np.sum(p[(freqs >= 250) & (freqs < 2000)])) / ps, 1)
    hi = round(100.0 * float(np.sum(p[freqs >= 2000])) / ps, 1)
    return {
        "rms_db": round(rms_db, 2),
        "crest_db": round(crest_db, 2),
        "centroid_hz": round(cent, 1),
        "lmh_pct": [lo, mid, hi],
        "tail_db": round(tail_db, 1),
        "stereo_width": round(sw, 3),
    }


def _mr_stft_fast(a_lr: np.ndarray, b_lr: np.ndarray, sr: int = 48000, act_sec: float = 2.4) -> float:
    s0 = int(0.08 * sr)
    n = min(a_lr.shape[1], b_lr.shape[1], int(act_sec * sr))
    a = 0.5 * (a_lr[0, s0:n] + a_lr[1, s0:n])
    b = 0.5 * (b_lr[0, s0:n] + b_lr[1, s0:n])
    a = a / (np.sqrt(np.mean(a ** 2)) + 1e-8)
    b = b / (np.sqrt(np.mean(b ** 2)) + 1e-8)
    win = np.hanning(1024).astype(np.float32)
    nf = max(1, (len(a) - 1024) // 512)
    idx = np.arange(1024)[None, :] + (np.arange(nf) * 512)[:, None]
    sa = np.log1p(np.abs(np.fft.rfft(a[idx] * win[None, :], axis=1)))
    sb = np.log1p(np.abs(np.fft.rfft(b[idx] * win[None, :], axis=1)))
    return float(np.mean(np.abs(sa - sb)))


def _encode_concat_mp3(segments: List[Tuple[str, np.ndarray]], out_mp3: Path, sr: int = 48000, act_sec: float = 2.4) -> List[Dict[str, Any]]:
    gap = np.zeros((2, int(0.32 * sr)), dtype=np.float32)
    pieces = []
    manifest = []
    cur_t = 0.0
    for i, (lbl, aud) in enumerate(segments):
        seg = _norm_clip(aud, sr=sr, act_sec=act_sec)
        dur = seg.shape[1] / float(sr)
        manifest.append({"segment_index": i + 1, "label": lbl, "start_sec": round(cur_t, 2), "end_sec": round(cur_t + dur, 2)})
        pieces.append(seg)
        cur_t += dur
        if i < len(segments) - 1:
            pieces.append(gap)
            cur_t += 0.32
    full = np.hstack(pieces)
    inter = np.empty((full.shape[1] * 2,), dtype=np.int16)
    inter[0::2] = (full[0] * 32767.0).astype(np.int16)
    inter[1::2] = (full[1] * 32767.0).astype(np.int16)
    tmp_wav = out_mp3.with_suffix(".tmp.wav")
    with wave.open(str(tmp_wav), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(inter.tobytes())
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp_wav), "-ar", "24000", "-ac", "2", "-b:a", "96k", str(out_mp3)],
        check=True,
    )
    tmp_wav.unlink(missing_ok=True)
    return manifest


def _prerender_one_board(item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    board_id = item["board_id"]
    di_file = item["di_file"]
    di_lr, sr, act_sec = _P_DIS[di_file]
    blocks = item["blocks"]
    mp3_path = AUDIO_DIR / f"{board_id}_hoia.mp3"

    try:
        # 1. Progressive Signal-Flow Isolation: DRY -> S1 -> S1+S2 -> ... -> FULL
        cur = di_lr.copy()
        segments: List[Tuple[str, np.ndarray]] = [("DRY", di_lr)]
        stage_tele = [{"stage": 0, "label": "DRY", **_dsp_summary(di_lr, sr, act_sec)}]
        enriched_chain = []
        target_blocks = []

        for bi, b in enumerate(blocks):
            meta = _P_HOST.resolve(b["uri"])
            role = _role_for_plugin(meta["name"], meta.get("group", ""))
            cur = _P_HOST.run_plugin(meta["uri"], cur, b.get("params") or {})
            lbl = f"S{bi+1}: +{meta['name']}" if bi < len(blocks) - 1 else f"FULL (+{meta['name']})"
            segments.append((lbl, cur.copy()))
            stage_tele.append({"stage": bi + 1, "label": lbl, **_dsp_summary(cur, sr, act_sec)})

            pdict = {}
            by_sym = {p["symbol"]: p for p in meta["ports"] if p["kind"] == eng.PORT_CTRL_IN}
            for k, v in (b.get("params") or {}).items():
                pi = by_sym.get(k)
                if pi:
                    pdict[k] = {"value": v, "range": [round(float(pi["min"]), 3), round(float(pi["max"]), 3)], "name": pi.get("name", k)}
            enriched_chain.append({
                "slot": bi + 1,
                "role": role,
                "plugin_name": meta["name"],
                "uri": meta["uri"],
                "io": f"{meta['n_audio_in']}in->{meta['n_audio_out']}out",
                "params": pdict,
            })
            target_blocks.append({"slot": bi + 1, "role": role, "plugin": meta["name"], "uri": meta["uri"], "params": dict(b.get("params") or {})})

        full_audio = cur
        full_metrics = _dsp_summary(full_audio, sr, act_sec)

        # 2. Role-Stratified Top-3 Parameter Sensitivity Profiling (LOW 12% vs HIGH 85%)
        cands = []
        for bi, b in enumerate(blocks):
            meta = _P_HOST.resolve(b["uri"])
            role = _role_for_plugin(meta["name"], meta.get("group", ""))
            by_sym = {p["symbol"]: p for p in meta["ports"] if p["kind"] == eng.PORT_CTRL_IN}
            for sym, val in (b.get("params") or {}).items():
                pi = by_sym.get(sym)
                if not pi or sym.lower() in BYPASS_SYMBOLS or pi.get("is_toggled"):
                    continue
                pmin, pmax = float(pi["min"]), float(pi["max"])
                if pmax <= pmin:
                    continue
                low_v = round(pmin + 0.12 * (pmax - pmin), 3)
                high_v = round(pmin + 0.85 * (pmax - pmin), 3)
                if pi.get("is_integer"):
                    low_v, high_v = round(low_v), round(high_v)
                try:
                    b_lo = [dict(x, params=dict(x["params"])) for x in blocks]
                    b_hi = [dict(x, params=dict(x["params"])) for x in blocks]
                    b_lo[bi]["params"][sym] = low_v
                    b_hi[bi]["params"][sym] = high_v
                    a_lo = _P_HOST.run_serial_chain(b_lo, di_lr)
                    a_hi = _P_HOST.run_serial_chain(b_hi, di_lr)
                    dist = _mr_stft_fast(a_lo, a_hi, sr=sr, act_sec=act_sec)
                    m_lo = _dsp_summary(a_lo, sr, act_sec)
                    m_hi = _dsp_summary(a_hi, sr, act_sec)
                    score = dist + 0.00025 * abs(m_hi["centroid_hz"] - m_lo["centroid_hz"]) + 0.02 * abs(m_hi["crest_db"] - m_lo["crest_db"])
                    cands.append({
                        "bucket": _param_bucket(role, sym),
                        "block_index": bi,
                        "plugin": meta["name"],
                        "symbol": sym,
                        "range": [round(pmin, 3), round(pmax, 3)],
                        "actual": round(float(val), 3),
                        "actual_pct": round(100.0 * (float(val) - pmin) / (pmax - pmin + 1e-12), 1),
                        "low_val": low_v,
                        "high_val": high_v,
                        "score": round(score, 4),
                        "centroid_hz": [m_lo["centroid_hz"], full_metrics["centroid_hz"], m_hi["centroid_hz"]],
                        "crest_db": [m_lo["crest_db"], full_metrics["crest_db"], m_hi["crest_db"]],
                        "tail_db": [m_lo["tail_db"], full_metrics["tail_db"], m_hi["tail_db"]],
                        "a_lo": a_lo,
                        "a_hi": a_hi,
                    })
                except Exception:
                    continue

        cands.sort(key=lambda x: -x["score"])
        selected = []
        used_buckets = set()
        used_blocks = set()
        for c in cands:
            if c["bucket"] not in used_buckets and c["block_index"] not in used_blocks:
                selected.append(c)
                used_buckets.add(c["bucket"])
                used_blocks.add(c["block_index"])
                if len(selected) >= 3:
                    break
        for c in cands:
            if len(selected) >= 3:
                break
            if c not in selected:
                selected.append(c)

        param_tele = []
        for c in selected:
            segments.append((f"PARAM {c['plugin']}.{c['symbol']} LOW={c['low_val']}", c["a_lo"]))
            segments.append((f"PARAM {c['plugin']}.{c['symbol']} HIGH={c['high_val']}", c["a_hi"]))
            param_tele.append({k: v for k, v in c.items() if k not in ("a_lo", "a_hi", "block_index")})

        audio_manifest = _encode_concat_mp3(segments, mp3_path, sr=sr, act_sec=act_sec)
        target_json = {"topology": "serial", "blocks": target_blocks}
        target_sp_dsl = sp_dsl.board_json_to_sp_dsl(target_json)

        return {
            "board_id": board_id,
            "split": item["split"],
            "source_type": item["source_type"],
            "plan": item["plan"],
            "in_v5_124": item["plan"] == "plan_a",
            "style_bucket": item["style_bucket"],
            "instrument_family": item["instrument_family"],
            "di_file": di_file,
            "playing_style_hint": PLAYING_HINTS.get(di_file, "electric guitar phrasing"),
            "hoia_mp3": str(mp3_path),
            "audio_manifest": audio_manifest,
            "stage_telemetry": stage_tele,
            "param_telemetry": param_tele,
            "enriched_chain": enriched_chain,
            "target_json": target_json,
            "target_sp_dsl": target_sp_dsl,
            "full_metrics": full_metrics,
            "origin_meta": item.get("origin_meta"),
        }
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Stage 3: Exact V5/V6 gpt-6.3-astra Audio-Grounded Anchor Annotation
# ---------------------------------------------------------------------------

def build_astra_single_prompt(job: Dict[str, Any]) -> str:
    is_bass = "bass" in str(job.get("instrument_family", "")).lower()
    inst_zh = "电贝斯 (electric bass)" if is_bass else "电吉他 (electric guitar)"
    ts_lines = "\n".join([f"  {x['segment_index']}. [{x['start_sec']:.2f}s-{x['end_sec']:.2f}s] {x['label']}" for x in job["audio_manifest"]])
    stage_lines = "\n".join([
        f"  - {s['label']}: RMS={s['rms_db']}dB, Crest={s['crest_db']}dB, Centroid={s['centroid_hz']}Hz, "
        f"L/M/H={s['lmh_pct'][0]}/{s['lmh_pct'][1]}/{s['lmh_pct'][2]}%, Tail={s['tail_db']}dB, W={s['stereo_width']}"
        for s in job["stage_telemetry"]
    ])
    param_lines = "\n".join([
        f"  - [{p['bucket']}] {p['plugin']}.{p['symbol']} (actual={p['actual']} [{p['actual_pct']}% of {p['range']}]): "
        f"LOW={p['low_val']} vs ACTUAL={p['actual']} vs HIGH={p['high_val']} | "
        f"Cent={p['centroid_hz']}Hz, Crest={p['crest_db']}dB, Tail={p['tail_db']}dB"
        for p in job["param_telemetry"]
    ])
    return f"""You are a master guitar/bass tone engineer creating acoustically verified sound-design training data from real LV2 audio renders.

Instrument Category: {inst_zh}
Playing Context: {job['playing_style_hint']}
CRITICAL BRAND-FREE RULE: Do NOT mention guitar/bass brand or model names (never say Fender, Stratocaster, Strat, Gibson, Les Paul, Neural DSP, Soldano, etc.). Refer generically to 电吉他 / 电贝斯.

Concatenated Loudness-Matched Audio Evidence (Progressive Signal Flow + Role-Stratified Parameter Contrasts):
{ts_lines}

Measured LV2 DSP Telemetry:
Progressive Stages:
{stage_lines}
Top Sensitive Parameter Contrasts:
{param_lines}

Target LV2 Pedalboard JSON:
{json.dumps(job['enriched_chain'], ensure_ascii=False, indent=2)}

Output ONE valid JSON object (no markdown fences) with these exact keys:
1. "l3_caption_zh": Vivid, accurate 1-2 sentence Chinese tone request (L3 detailed) describing what FULL actually sounds like on {inst_zh} (gain/saturation, EQ/timbre, dynamics, space/modulation). NO plugin names, NO numbers, NO guitar/amp brand names.
2. "acoustic_fact_sheet":
   - "instrument_zh": "电吉他" or "电贝斯"
   - "gain_level": concise tag (e.g. "clean", "edge_of_breakup", "light_overdrive", "rock_crunch", "high_gain_metal", "fuzz", "ambient_clean", "clean_bass", "gritty_bass")
   - "root_style_zh": concise Chinese root style name (e.g. "现代紧致高增益金属", "经典英式重过载节奏", "浓郁法兹主音", "美式清亮清音")
   - "omitted_fx_zh": array of 2-4 FX categories intentionally absent (e.g. ["无混响", "无延迟", "无合唱调制"])
   - "per_block_heard_facts": array of {{"plugin": str, "heard_role_zh": str}}
   - "param_tradeoffs_zh": array of {{"plugin": str, "param": str, "actual": float, "tradeoff_zh": str}} explaining qualitatively what happens if dialed noticeably lower vs higher (NEVER quote raw probe values like 0.12 or 0.85!).
3. "l3_canonical_cot": A natural, coherent, concise first-person Chinese thinking trace (2-3 short paragraphs, ~180-360 Chinese chars) reflecting how a real guitar/bass tone engineer reasons forward from "l3_caption_zh" toward the Target LV2 Pedalboard JSON:
   - NO numbered headings, NO bracketed section tags, NO rubric language.
   - Paragraph 1: Naturally state the concrete sonic direction you're aiming for and why this overall signal-chain layout fits.
   - Paragraph 2-3: Walk step-by-step along the chain mentioning EVERY active plugin from Target JSON and its real heard role, focusing on the 2-4 most decisive knobs with their exact target numbers from Target JSON plus natural qualitative bidirectional tradeoffs.
   - STRICT RULES: Forward first-person tone-design thinking ONLY. NEVER mention brand names, NEVER mention "audio clip/segment/ground truth/telemetry/contrast/系统/声学事实/探针/遥测", and NEVER quote probe values unless they are actual target parameters.
"""


def call_astra(conn: Dict[str, str], prompt_text: str, mp3_path: Path, cache_key: str, max_tokens: int = 2300) -> Dict[str, Any]:
    b64 = base64.b64encode(mp3_path.read_bytes()).decode("ascii")
    payload = {
        "model": ASTRA_MODEL,
        "prompt_cache_key": cache_key,
        "input": [{
            "role": "user",
            "content": [
                {"type": "input_text", "text": prompt_text},
                {"type": "input_audio", "audio_url": f"data:audio/mpeg;base64,{b64}"},
            ],
        }],
        "max_output_tokens": max_tokens,
    }
    t0 = time.time()
    for attempt in range(12):
        req = urllib.request.Request(
            conn["url"],
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {conn['key']}",
                "Content-Type": "application/json",
                "User-Agent": "curl/8.0",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                data = json.loads(r.read().decode("utf-8"))
            text = "\n".join(
                c["text"]
                for item in data.get("output", [])
                if item.get("type") == "message"
                for c in item.get("content", [])
                if "text" in c
            ).strip()
            parsed = _try_parse_json(text)
            if parsed is None and attempt < 11:
                payload["prompt_cache_key"] = f"{cache_key}_j{attempt}"
                time.sleep(1.0)
                continue
            return {"parsed": parsed, "usage": data.get("usage", {}), "elapsed_s": round(time.time() - t0, 2), "attempts": attempt + 1}
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:240]
            if e.code == 400 and "Audio input is not supported" in body and attempt < 11:
                payload["prompt_cache_key"] = f"{cache_key}_r{attempt}"
                time.sleep(0.35)
                continue
            if e.code in (429, 500, 502, 503, 504) and attempt < 11:
                time.sleep(min(25.0, 2.0 * (1.5 ** min(attempt, 6))))
                continue
            raise RuntimeError(f"Astra HTTP {e.code}: {body}")
        except Exception:
            if attempt < 11:
                time.sleep(min(15.0, 1.5 * (attempt + 1)))
                continue
            raise
    raise RuntimeError("Astra failed after 12 attempts")


def build_dedup_board_queue(plan_mode: str = "hybrid_best", max_ndsp: int = 1200) -> List[Dict[str, Any]]:
    """Build deduplicated, acoustically diverse queue from repaired community metal + full NDSP translations."""
    queue: List[Dict[str, Any]] = []
    seen_dsls = set()

    # 1. ALL verified repaired MOD community heavy-metal boards (highest priority!)
    comm_p = WORK_DIR / "repaired_community_high_gain.jsonl"
    if comm_p.exists():
        for idx, ln in enumerate(comm_p.read_text(encoding="utf-8").splitlines()):
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r["dsl"] in seen_dsls:
                continue
            seen_dsls.add(r["dsl"])
            split = "val" if (idx % 20 == 0) else "train"
            queue.append({
                "board_id": f"v7_{split}_{r['id']}",
                "split": split,
                "source_type": r["source"],
                "plan": r["plan"],
                "style_bucket": r["style_bucket"],
                "instrument_family": r["instrument_family"],
                "di_file": r["di_file"],
                "blocks": r["blocks"],
                "origin_meta": {"title": r.get("title"), "metrics": r.get("metrics")},
            })

    # 2. Full NDSP -> MOD translated boards (sorted by acoustic fidelity MR-STFT, deduped by quantized acoustic+topology grid!)
    ndsp_p = WORK_DIR / "ndsp_full_translated_mod.jsonl"
    if ndsp_p.exists():
        ndsp_rows = [json.loads(ln) for ln in ndsp_p.read_text(encoding="utf-8").splitlines() if ln.strip()]

        def pick_fit(r: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], str]:
            if plan_mode == "plan_a":
                return r.get("plan_a"), "plan_a"
            if plan_mode == "plan_b":
                return (r.get("plan_b") or r.get("plan_a")), ("plan_b" if r.get("plan_b") else "plan_a")
            bp = r.get("best_plan", "plan_a")
            if bp == "plan_b" and r.get("plan_b"):
                return r["plan_b"], "plan_b"
            return r.get("plan_a"), "plan_a"

        # Rank high-gain / fuzz / bass_grit first, and best MR-STFT within each bucket!
        scored = []
        for r in ndsp_rows:
            fit, plan = pick_fit(r)
            if not fit:
                continue
            prio = 0 if r["style_bucket"] in ("guitar_high_gain", "guitar_fuzz", "bass_grit_fx") else 1
            scored.append((prio, float(fit["mr_stft"]), r, fit, plan))
        scored.sort(key=lambda x: (x[0], x[1]))

        seen_cluster = set()
        ndsp_added = 0
        for _, stft, r, fit, plan in scored:
            if ndsp_added >= max_ndsp:
                break
            dsl = fit["dsl"]
            if dsl in seen_dsls:
                continue
            # Acoustic + topology grid dedup so near-identical presets don't duplicate Astra spend
            m = fit["metrics"]
            cluster_key = (
                r["style_bucket"],
                fit["topology"],
                round(m["wet_crest_db"] / 0.8),
                round(m["centroid_hz"] / 220.0),
                round(m["hf_2_6k_pct"] / 1.8),
                round(max(-45.0, m["tail_vs_body_db"]) / 6.0),
            )
            if cluster_key in seen_cluster:
                continue
            seen_cluster.add(cluster_key)
            seen_dsls.add(dsl)
            ndsp_added += 1
            split = "val" if (ndsp_added % 25 == 0) else "train"
            h = hashlib.md5(r["id"].encode()).hexdigest()[:6]
            queue.append({
                "board_id": f"v7_{split}_{r['style_bucket']}_ndsp_{ndsp_added:04d}_{h}",
                "split": split,
                "source_type": "ndsp_translated_mod",
                "plan": plan,
                "style_bucket": r["style_bucket"],
                "instrument_family": r["instrument_family"],
                "di_file": r["di_file"],
                "blocks": fit["blocks"],
                "origin_meta": {"ndsp_plugin": r["ndsp_plugin"], "ndsp_preset": r["ndsp_preset"], "mr_stft": stft, "topology": fit["topology"]},
            })

    return queue


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["prerender", "astra", "both"], default="both")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--astra-workers", type=int, default=10)
    parser.add_argument("--plan-mode", choices=["hybrid_best", "plan_a", "plan_b"], default="hybrid_best")
    parser.add_argument("--max-ndsp", type=int, default=1200)
    args = parser.parse_args()

    jobs_path = MANIFEST_DIR / "single_turn_jobs.jsonl"
    ckpt_path = CKPT_DIR / "astra_single.jsonl"
    status_path = ANNO_DIR / "progress_status.json"

    if args.stage in ("prerender", "both"):
        t0 = time.perf_counter()
        queue = build_dedup_board_queue(plan_mode=args.plan_mode, max_ndsp=args.max_ndsp)
        src_c = Counter(q["source_type"] for q in queue)
        bkt_c = Counter(q["style_bucket"] for q in queue)
        pln_c = Counter(q["plan"] for q in queue)
        print(f"=== [STAGE 2] Pre-rendering {len(queue)} boards | sources={dict(src_c)} | plans={dict(pln_c)} | buckets={dict(bkt_c)} ===", flush=True)

        jobs: List[Dict[str, Any]] = []
        done = 0
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp_ctx, initializer=_init_prerender_worker) as ex:
            futs = [ex.submit(_prerender_one_board, q) for q in queue]
            for f in as_completed(futs):
                done += 1
                res = f.result()
                if res is not None:
                    jobs.append(res)
                if done % 100 == 0 or done == len(queue):
                    print(f"  [Pre-Render] {done}/{len(queue)} | ok={len(jobs)} ({round(time.perf_counter()-t0,1)}s)", flush=True)

        jobs.sort(key=lambda x: x["board_id"])
        with jobs_path.open("w", encoding="utf-8") as f:
            for j in jobs:
                f.write(json.dumps(j, ensure_ascii=False) + "\n")
        print(f"  DONE STAGE 2: wrote {len(jobs)} pre-rendered jobs to {jobs_path} in {round(time.perf_counter()-t0,1)}s", flush=True)

    if args.stage in ("astra", "both"):
        if not CONN_PATH.exists():
            raise RuntimeError(f"Missing Astra connection file: {CONN_PATH}")
        conn = json.loads(CONN_PATH.read_text(encoding="utf-8"))
        jobs = [json.loads(ln) for ln in jobs_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

        done_ids = set()
        if ckpt_path.exists():
            for ln in ckpt_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    try:
                        done_ids.add(json.loads(ln)["board_id"])
                    except Exception:
                        pass

        todo = [j for j in jobs if j["board_id"] not in done_ids]
        print(f"\n=== [STAGE 3] gpt-6.3-astra Annotation: total={len(jobs)}, already_done={len(done_ids)}, remaining={len(todo)} (workers={args.astra_workers}) ===", flush=True)

        counters = {"ok": len(done_ids), "audit_fail": 0, "err": 0, "started_at": time.time()}

        def process_job(job: Dict[str, Any]) -> None:
            bid = job["board_id"]
            prompt = build_astra_single_prompt(job)
            mp3 = Path(job["hoia_mp3"])
            last_rec = None
            for retry in range(2):
                try:
                    ckey = f"pedalm_v7_{job['style_bucket']}_{retry}"
                    res = call_astra(conn, prompt, mp3, cache_key=ckey)
                    parsed = res.get("parsed") or {}
                    cap = str(parsed.get("l3_caption_zh") or "").strip()
                    cot = str(parsed.get("l3_canonical_cot") or "").strip()
                    facts = parsed.get("acoustic_fact_sheet") or {}
                    aud = strict_audit(cot, job["target_json"], cap)
                    rec = {
                        "board_id": bid,
                        "split": job["split"],
                        "source_type": job["source_type"],
                        "plan": job["plan"],
                        "in_v5_124": job["in_v5_124"],
                        "style_bucket": job["style_bucket"],
                        "instrument_family": job["instrument_family"],
                        "l3_caption_zh": cap,
                        "acoustic_fact_sheet": facts,
                        "l3_canonical_cot": cot,
                        "target_json": job["target_json"],
                        "target_sp_dsl": job["target_sp_dsl"],
                        "origin_meta": job.get("origin_meta"),
                        "audit": aud,
                        "usage": res.get("usage", {}),
                    }
                    last_rec = rec
                    if aud["pass"]:
                        break
                    # Add concise repair feedback on retry 1
                    missing = [b["plugin"] for b in job["target_json"]["blocks"] if not _plugin_mentioned(b["plugin"], cot)]
                    prompt += f"\n\n[AUDIT FIX REQUIRED] Previous draft failed: missing_plugins={missing}, leaks={aud['leaks']}, brand_leaks={aud['brand_leaks']}, prompt_plugin_leaks={aud['prompt_plugin_leaks']}. Fix these strictly."
                except Exception as e:
                    if retry == 1:
                        with LOCK_STATS:
                            counters["err"] += 1
                        return

            if last_rec is not None:
                with LOCK_CKPT:
                    with ckpt_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(last_rec, ensure_ascii=False) + "\n")
                with LOCK_STATS:
                    if last_rec["audit"]["pass"]:
                        counters["ok"] += 1
                    else:
                        counters["audit_fail"] += 1
                    tot_done = counters["ok"] + counters["audit_fail"] + counters["err"]
                    if tot_done % 20 == 0 or tot_done == len(jobs):
                        el = max(1.0, time.time() - counters["started_at"])
                        rate = (tot_done - len(done_ids)) / el
                        status = {
                            "total": len(jobs),
                            "done": tot_done,
                            "pass": counters["ok"],
                            "audit_fail": counters["audit_fail"],
                            "err": counters["err"],
                            "rate_per_min": round(rate * 60.0, 1),
                            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        }
                        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
                        print(f"  [Astra] {tot_done}/{len(jobs)} | pass={counters['ok']} audit_fail={counters['audit_fail']} err={counters['err']} ({status['rate_per_min']}/min)", flush=True)

        with ThreadPoolExecutor(max_workers=args.astra_workers) as ex:
            list(ex.map(process_job, todo))

        print(f"=== DONE STAGE 3: pass={counters['ok']}, audit_fail={counters['audit_fail']}, err={counters['err']} ===", flush=True)


if __name__ == "__main__":
    main()
