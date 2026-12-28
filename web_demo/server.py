#!/usr/bin/env python3
"""
pedaLM — Live FastAPI Inference & Real MOD Desktop LV2 DSP Backend.

Serves:
  - Qwen3-0.6B (SP-Tree Line DSL SFT) on GPU (~0.55s/gen, ~1.3GB VRAM)
  - Real C/C++ MOD Desktop LV2 DSP Engine (~35ms/render, 124 plugins, serial + parallel SP-Tree DAG)
  - Strict same-origin serving at `/` by default (zero wildcard CORS, OpenAPI docs disabled unless PEDALM_ENABLE_DOCS=1, optional PEDALM_API_TOKEN auth)
  - Endpoints:
      GET  /api/health
      GET  /api/dis
      GET  /api/di/{di_key}.mp3
      POST /api/generate       (Single-turn text -> <think> + SP-DSL + real LV2 Wet/Dry MP3 + meters + interactive knobs)
      POST /api/edit           (Multi-turn prev_dsl + followup -> updated SP-DSL + Before/After MP3 + meters)
      POST /api/render_dsl     (Live knob slider / manual SP-DSL tweak -> real LV2 MP3 in ~50ms)
"""

import base64
from collections import defaultdict, deque
import hmac
import io
import json
import math
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

ROOT = Path(os.environ.get("PEDALM_ROOT", str(Path(__file__).resolve().parent.parent)))
for _p in (ROOT / "lv2_env", ROOT / "annotation_pipeline", ROOT / "scripts"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import lv2_engine_linux as eng
import sp_dsl
from sp_dsl_trie import SPDSLTrieIndex, load_default_allowed_uris
from pack_sft_dataset import format_multi_turn_user_msg, get_system_prompt

try:
    from tone_baker import NeuralToneBaker
except Exception:
    NeuralToneBaker = None

MODEL_SOURCE = os.environ.get(
    "GUITAR_MODEL_DIR",
    os.environ.get("PEDALM_MODEL_ID", "nitze/pedaLM-0.6B-v6"),
).strip()
HUB_BACKEND = os.environ.get("PEDALM_HUB", "huggingface").strip().lower()
ASSETS_REPO = os.environ.get("PEDALM_ASSETS_REPO", "").strip()
ASSETS_DIR = Path(os.environ.get("PEDALM_ASSETS_DIR", "/tmp/pedalm_assets"))
DI_DIR = Path(os.environ.get("PEDALM_DI_DIR", str(ROOT / "di_bank")))
WEB_DIR = Path(os.environ.get("GUITAR_WEB_DIR", str(ROOT / "docs")))
if not WEB_DIR.exists() and (ROOT / "web_demo/docs").exists():
    WEB_DIR = ROOT / "web_demo/docs"

DI_CATALOG = [
    {"key": "funk_strat", "file": "Funk_strat.wav", "instrument": "guitar", "label": "电吉他 · 放克切音 (Funk Strat)", "max_sec": 5.5, "act_rms_db": -27.0},
    {"key": "rock_strat", "file": "Rock_strat.wav", "instrument": "guitar", "label": "电吉他 · 摇滚节奏 (Rock Strat)", "max_sec": 5.5, "act_rms_db": -26.5},
    {"key": "gibson_jazz", "file": "Gibson_jazz.wav", "instrument": "guitar", "label": "电吉他 · 温暖爵士和弦 (Jazz Chords)", "max_sec": 5.5, "act_rms_db": -30.5},
    {"key": "gibson_chug", "file": "Gibson_chug.wav", "instrument": "guitar", "label": "电吉他 · 重型闷音 (Metal Chug)", "max_sec": 5.5, "act_rms_db": -25.5},
    {"key": "gibson_solo", "file": "Gibson_rock_solo.wav", "instrument": "guitar", "label": "电吉他 · 主音独奏 (Rock Solo)", "max_sec": 5.5, "act_rms_db": -26.0},
    {"key": "finger_bass", "file": "fingering_bass.wav", "instrument": "bass", "label": "电贝斯 · 指弹律动 (Fingerstyle Bass)", "max_sec": 5.5, "act_rms_db": -27.5},
    {"key": "slap_bass", "file": "Funky_slap_bass.wav", "instrument": "bass", "label": "电贝斯 · 放克拍弦 (Slap Bass)", "max_sec": 5.5, "act_rms_db": -27.0},
    {"key": "probe_strat", "file": "Composite_probe_strat.wav", "instrument": "guitar", "label": "测试干声 · 单线圈综合 (Probe Strat)", "max_sec": 3.0, "act_rms_db": -26.0},
    {"key": "probe_gibson", "file": "Composite_probe_gibson.wav", "instrument": "guitar", "label": "测试干声 · 双线圈综合 (Probe Humbucker)", "max_sec": 3.0, "act_rms_db": -26.0},
    {"key": "probe_bass", "file": "Composite_probe_bass.wav", "instrument": "bass", "label": "测试干声 · 电贝斯综合 (Probe Bass)", "max_sec": 3.0, "act_rms_db": -26.0},
]

_ENABLE_DOCS = os.environ.get("PEDALM_ENABLE_DOCS", "0") == "1"
_API_TOKEN = os.environ.get("PEDALM_API_TOKEN", "").strip()
_CORS_ORIGINS = [x.strip() for x in os.environ.get("PEDALM_CORS_ORIGINS", "").split(",") if x.strip()]
_RATE_LIMIT_RPM = int(os.environ.get("PEDALM_RATE_LIMIT_RPM", "20"))
_MAX_QUEUE = max(1, int(os.environ.get("PEDALM_MAX_QUEUE", "4")))
_RATE_BUCKETS: Dict[str, deque] = defaultdict(deque)
_RATE_LOCK = threading.Lock()
_QUEUE_SEM = threading.BoundedSemaphore(_MAX_QUEUE)
_RATE_LIMITED_PATHS = {"/api/generate", "/api/edit", "/api/bake"}

app = FastAPI(
    title="pedaLM · Guitar & Bass LV2 Tone Studio API",
    version="1.2.0",
    docs_url="/docs" if _ENABLE_DOCS else None,
    redoc_url="/redoc" if _ENABLE_DOCS else None,
    openapi_url="/openapi.json" if _ENABLE_DOCS else None,
)
if _CORS_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_CORS_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "Authorization", "X-API-Key"],
    )


def _client_ip(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for", "")
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


@app.middleware("http")
async def _security_and_rate_guard(request: Request, call_next):
    path = request.url.path
    if _API_TOKEN and path.startswith("/api/"):
        auth = request.headers.get("authorization", "")
        bearer = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        xkey = request.headers.get("x-api-key", "").strip()
        supplied = bearer or xkey
        if not supplied or not hmac.compare_digest(supplied, _API_TOKEN):
            return JSONResponse({"ok": False, "detail": "Unauthorized"}, status_code=401)
    if _RATE_LIMIT_RPM > 0 and path in _RATE_LIMITED_PATHS:
        now = time.monotonic()
        ip = _client_ip(request)
        with _RATE_LOCK:
            q = _RATE_BUCKETS[ip]
            while q and now - q[0] > 60.0:
                q.popleft()
            if len(q) >= _RATE_LIMIT_RPM:
                return JSONResponse(
                    {"ok": False, "detail": "请求过于频繁，请稍后再试 (Rate limit exceeded)"},
                    status_code=429,
                )
            q.append(now)
    return await call_next(request)

GEN_LOCK = threading.Lock()
LV2_LOCK = threading.Lock()

STATE: Dict[str, Any] = {
    "tok": None,
    "model": None,
    "trie_index": None,
    "host": None,
    "baker": None,
    "bake_enabled": False,
    "bake_cache": {},
    "dis": {},
    "di_mp3": {},
    "plugin_groups": {},
    "plugin_classes": {},
    "system_prompt": get_system_prompt("sp_dsl"),
}


def loudness_norm_body(audio_lr: np.ndarray, sr: int = 48000, act_sec: float = 4.0, target_rms_db: float = -17.5) -> np.ndarray:
    arr = np.nan_to_num(np.asarray(audio_lr, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=0)
    act_n = min(arr.shape[1], int(max(act_sec, 0.5) * sr))
    mono = 0.5 * (arr[0, :act_n] + arr[1, :act_n]).astype(np.float64)
    rms = float(np.sqrt(np.mean(mono ** 2)) + 1e-12)
    peak_in = float(np.max(np.abs(arr)) + 1e-12)
    if peak_in < 1e-6 or rms < 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    gain = min((10.0 ** (target_rms_db / 20.0)) / rms, 128.0)
    y = arr * float(gain)
    pk = float(np.max(np.abs(y)) + 1e-12)
    max_pk = 10.0 ** (-1.0 / 20.0)
    if pk > 2.5:
        y = max_pk * np.tanh(y / max_pk)
    elif pk > max_pk:
        y = y * (max_pk / pk)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def encode_mp3_bytes(audio_lr: np.ndarray, sr: int = 48000) -> bytes:
    with tempfile.TemporaryDirectory() as td:
        wav_p = Path(td) / "in.wav"
        mp3_p = Path(td) / "out.mp3"
        sf.write(str(wav_p), np.clip(audio_lr.T, -1.0, 1.0), sr, subtype="PCM_16")
        subprocess.run(
            ["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", str(wav_p), "-codec:a", "libmp3lame", "-b:a", "192k", str(mp3_p)],
            stdin=subprocess.DEVNULL,
            check=True,
        )
        return mp3_p.read_bytes()


def calibrate_di_active_rms(audio_lr: np.ndarray, sr: int, act_sec: float, target_act_rms_db: float = -26.5) -> np.ndarray:
    """Calibrates DI input by Active-RMS (not Peak!) so low-crest jazz/clean clips never overdrive clean amps."""
    arr = np.asarray(audio_lr, dtype=np.float32)
    act_n = min(arr.shape[1], int(max(act_sec, 0.5) * sr))
    mono = 0.5 * (arr[0, :act_n] + arr[1, :act_n]).astype(np.float64)
    win = max(1, int(0.05 * sr))
    frms = [math.sqrt(float(np.mean(mono[i : i + win] ** 2)) + 1e-12) for i in range(0, max(1, len(mono) - win), win)]
    peak_frm = max(frms) if frms else 1e-6
    act_vals = [v for v in frms if v > peak_frm * 0.15]
    act_rms = float(np.mean(act_vals)) if act_vals else math.sqrt(float(np.mean(mono ** 2)) + 1e-12)
    gain = (10.0 ** (target_act_rms_db / 20.0)) / (act_rms + 1e-12)
    y = (arr * float(gain)).astype(np.float32)
    # Soft digital ceiling at -4 dBFS to prevent spiky clips from hard-clipping before LV2
    pk = float(np.max(np.abs(y)) + 1e-12)
    max_pk = 10.0 ** (-4.0 / 20.0)
    if pk > max_pk:
        y = y * (max_pk / pk)
    return y.astype(np.float32)


def decode_custom_audio_b64(b64_str: str, max_sec: float = 8.0, tail_sec: float = 1.5) -> Tuple[np.ndarray, int, float]:
    raw_b64 = b64_str.split(",", 1)[-1]
    raw_bytes = base64.b64decode(raw_b64)
    if len(raw_bytes) > 12 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Uploaded audio exceeds 12MB limit.")
    with tempfile.TemporaryDirectory() as td:
        in_p = Path(td) / "upload.bin"
        in_p.write_bytes(raw_bytes)
        cmd = [
            "ffmpeg", "-nostdin", "-v", "error", "-i", str(in_p),
            "-ac", "2", "-ar", "48000", "-t", str(max_sec), "-f", "f32le", "-"
        ]
        pcm = subprocess.check_output(cmd, stdin=subprocess.DEVNULL)
    arr = np.frombuffer(pcm, dtype=np.float32).reshape(-1, 2).T.copy()  # (2, N)
    if arr.shape[1] < 4800:
        raise HTTPException(status_code=400, detail="Uploaded audio is too short (<0.1s).")
    sr = 48000
    act_sec = arr.shape[1] / sr
    # Calibrate custom DI by Active-RMS (-26.5 dBFS) so clean amps never accidentally clip!
    arr = calibrate_di_active_rms(arr, sr=sr, act_sec=act_sec, target_act_rms_db=-26.5)
    tail = np.zeros((2, int(tail_sec * sr)), dtype=np.float32)
    return np.concatenate([arr, tail], axis=1), sr, act_sec


def get_di_audio(di_key: str, custom_di_b64: Optional[str], input_trim_db: float = 0.0) -> Tuple[np.ndarray, int, float, str]:
    if custom_di_b64:
        y, sr, act_sec = decode_custom_audio_b64(custom_di_b64)
        dk = "custom"
    else:
        if di_key not in STATE["dis"]:
            di_key = "rock_strat" if "rock_strat" in STATE["dis"] else next(iter(STATE["dis"].keys()))
        y, sr, act_sec = STATE["dis"][di_key]
        dk = di_key
    trim = max(-30.0, min(18.0, float(input_trim_db or 0.0)))
    if abs(trim) > 1e-3:
        y = np.clip(y * float(10.0 ** (trim / 20.0)), -0.99, 0.99).astype(np.float32)
    return y, sr, act_sec, dk


def resolve_and_render_board(board: Dict[str, Any], di_lr: np.ndarray, sr: int, act_sec: float) -> Dict[str, Any]:
    host: eng.LV2LinuxEngine = STATE["host"]
    if not board or not isinstance(board.get("blocks"), list) or len(board["blocks"]) == 0:
        return {"ok": False, "error": "empty_or_invalid_board"}
    if len(board["blocks"]) > 8:
        return {"ok": False, "error": "too_many_blocks (max 8)"}

    resolved_blocks = []
    ui_blocks = []

    def _resolve_one(b: Dict[str, Any], node_id: str = ""):
        key = b.get("uri") or b.get("plugin")
        try:
            meta = host.resolve(key)
        except KeyError:
            return None, None, f"unknown_plugin:{key}"
        ctrl_ports = [p for p in meta["ports"] if p["kind"] == eng.PORT_CTRL_IN]
        by_sym_l = {p["symbol"].lower(): p for p in ctrl_ports}
        raw_params = b.get("params") or {}
        clean_params: Dict[str, float] = {}
        for k, v in raw_params.items():
            pinfo = by_sym_l.get(str(k).lower())
            if pinfo is None:
                continue
            try:
                fv = float(v)
            except Exception:
                continue
            if not math.isfinite(fv):
                continue
            if pinfo["min"] is not None:
                fv = max(float(pinfo["min"]), fv)
            if pinfo["max"] is not None:
                fv = min(float(pinfo["max"]), fv)
            clean_params[pinfo["symbol"]] = fv

        # Build UI knob descriptors (all control ports with active value + bounds)
        ui_params = []
        for p in ctrl_ports:
            sym = p["symbol"]
            df = float(p["default"]) if p.get("default") is not None else 0.0
            val = clean_params.get(sym, df)
            ui_params.append({
                "symbol": sym,
                "name": p.get("name") or sym,
                "value": round(val, 4),
                "default": round(df, 4),
                "min": round(float(p["min"]), 4) if p.get("min") is not None else 0.0,
                "max": round(float(p["max"]), 4) if p.get("max") is not None else 1.0,
                "is_set": sym in clean_params,
            })

        rb = {"uri": meta["uri"], "plugin": meta["name"], "params": clean_params}
        ub = {
            "node_id": node_id,
            "plugin": meta["name"],
            "uri": meta["uri"],
            "group": STATE["plugin_groups"].get(meta["uri"], "fx"),
            "params": ui_params,
        }
        return rb, ub, None

    has_dag = isinstance(board.get("nodes"), list) and isinstance(board.get("edges"), list)
    resolved_dag = None
    if has_dag:
        resolved_nodes = []
        for n in board["nodes"]:
            if n.get("kind", "fx") == "fx":
                rb, ub, err = _resolve_one(n, node_id=n.get("id", ""))
                if err:
                    return {"ok": False, "error": err}
                resolved_blocks.append(rb)
                ui_blocks.append(ub)
                resolved_nodes.append({"id": n["id"], "kind": "fx", **rb})
            else:
                resolved_nodes.append(dict(n))
        resolved_dag = {
            "topology": board.get("topology", "dag"),
            "input": board.get("input", "in"),
            "output": board.get("output", resolved_nodes[-1]["id"]),
            "nodes": resolved_nodes,
            "edges": board["edges"],
            "blocks": resolved_blocks,
        }
    else:
        for idx, b in enumerate(board["blocks"]):
            rb, ub, err = _resolve_one(b, node_id=f"n{idx}")
            if err:
                return {"ok": False, "error": err}
            resolved_blocks.append(rb)
            ui_blocks.append(ub)

    t0 = time.time()
    try:
        with LV2_LOCK:
            y_raw = host.run_dag(resolved_dag, di_lr) if resolved_dag is not None else host.run_serial_chain(resolved_blocks, di_lr)
        y_raw = np.asarray(y_raw, dtype=np.float32)
        if y_raw.size == 0:
            return {"ok": False, "error": "lv2_empty_audio", "render_ms": round((time.time() - t0) * 1000, 1), "ui_blocks": ui_blocks}
        non_finite_ratio = float(np.mean(~np.isfinite(y_raw)))
        if non_finite_ratio > 0.5:
            return {"ok": False, "error": "lv2_dsp_nan_unstable", "render_ms": round((time.time() - t0) * 1000, 1), "ui_blocks": ui_blocks}
        if non_finite_ratio > 0.0:
            y_raw = np.nan_to_num(y_raw, nan=0.0, posinf=0.0, neginf=0.0)
        metrics = eng.compute_guitar_psychoacoustics(y_raw, sr, act_sec)
    except Exception as e:
        return {"ok": False, "error": f"lv2_runtime_error:{e}"}
    render_ms = round((time.time() - t0) * 1000, 1)

    arr64 = np.asarray(y_raw, dtype=np.float64)
    rms_lin = float(np.sqrt(np.mean(arr64 ** 2)) + 1e-12)
    peak_lin = float(np.max(np.abs(arr64)) + 1e-12)
    rms_db = round(20.0 * math.log10(rms_lin), 1)
    peak_db = round(20.0 * math.log10(peak_lin), 1)

    qc_warning: Optional[str] = None
    if non_finite_ratio > 0.0:
        qc_warning = "non_finite_sanitized"
    elif peak_lin < 1e-6 or rms_lin < 1e-6:
        qc_warning = "output_silent_gated"
    elif not metrics.get("valid"):
        if float(metrics.get("rms_db", 0.0)) < -65.0:
            qc_warning = "quiet_input_auto_leveled"
        elif float(metrics.get("peak_db", 0.0)) > 15.0:
            qc_warning = "hot_float32_auto_leveled"
        else:
            qc_warning = "long_tail_or_resonance"

    y_norm = loudness_norm_body(y_raw, sr=sr, act_sec=act_sec)
    wet_mp3 = encode_mp3_bytes(y_norm, sr=sr)

    def _safe_f(val: Any, nd: int = 1, scale: float = 1.0) -> float:
        try:
            f = float(val) * scale
            return round(f, nd) if math.isfinite(f) else 0.0
        except Exception:
            return 0.0

    return {
        "ok": True,
        "error": None,
        "qc_warning": qc_warning,
        "render_ms": render_ms,
        "topology": board.get("topology", "serial"),
        "ui_blocks": ui_blocks,
        "wet_audio_b64": "data:audio/mpeg;base64," + base64.b64encode(wet_mp3).decode("ascii"),
        "meters": {
            "rms_db": rms_db,
            "peak_db": peak_db,
            "crest_db": _safe_f(metrics.get("crest_db", 0.0), 1),
            "centroid_hz": _safe_f(metrics.get("centroid_hz", 0.0), 0),
            "tail_vs_body_db": _safe_f(metrics.get("tail_vs_body_db", 0.0), 1),
            "stereo_width": _safe_f(metrics.get("stereo_width", 0.0), 2),
            "bands_6": [_safe_f(x, 1, 100.0) for x in (metrics.get("bands_6") or [0.0] * 6)],
        },
    }


def split_think_and_dsl(raw_text: str) -> Tuple[str, str]:
    think = ""
    m = re.search(r"<think>(.*?)</think>", raw_text, flags=re.S)
    if m:
        think = m.group(1).strip()
    dsl = sp_dsl.extract_sp_dsl_code(raw_text) or ""
    return think, dsl.strip()


def run_llm(messages: List[Dict[str, str]], temperature: float = 0.0, max_new_tokens: Optional[int] = None) -> Tuple[str, float]:
    tok = STATE["tok"]
    model = STATE["model"]
    default_cap = int(os.environ.get("PEDALM_MAX_NEW_TOKENS", "1280" if torch.cuda.is_available() else "768"))
    cap = int(max(128, min(max_new_tokens or default_cap, 1600)))
    text_in = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tok([text_in], return_tensors="pt", truncation=True, max_length=2048).to(model.device)
    if not _QUEUE_SEM.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="当前排队请求较多，请几秒后重试")
    try:
        t0 = time.time()
        with GEN_LOCK:
            with torch.no_grad():
                gen_kwargs: Dict[str, Any] = {
                    "max_new_tokens": cap,
                    "pad_token_id": tok.pad_token_id,
                }
                if temperature and temperature > 0.05:
                    gen_kwargs.update({"do_sample": True, "temperature": float(min(temperature, 1.2)), "top_p": 0.9})
                else:
                    gen_kwargs["do_sample"] = False
                trie_idx = STATE.get("trie_index")
                if trie_idx is not None:
                    gen_kwargs["logits_processor"] = LogitsProcessorList(
                        [trie_idx.make_processor(prompt_len=enc["input_ids"].shape[1])]
                    )
                out = model.generate(**enc, **gen_kwargs)
        gen_ms = round((time.time() - t0) * 1000, 1)
        decoded = tok.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True)
        return decoded, gen_ms
    finally:
        _QUEUE_SEM.release()


def _safe_extract_tar(tar_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_real = dest_dir.resolve()
    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf.getmembers():
            target = (dest_dir / member.name).resolve()
            if not str(target).startswith(str(dest_real)):
                continue
            tf.extract(member, dest_dir)


def _bootstrap_runtime_assets() -> Tuple[Path, str]:
    """Auto-fetch compact LV2 plugins, DI bank & model weights from ModelScope or Hugging Face Hub."""
    di_dir = DI_DIR
    resolved_model_source = MODEL_SOURCE
    repo = ASSETS_REPO or (MODEL_SOURCE if not Path(MODEL_SOURCE).exists() and "/" in MODEL_SOURCE else "")
    has_local_plugins = bool(eng._discover_lv2_bundles())
    has_local_dis = di_dir.exists() and any((di_dir / item["file"]).exists() for item in DI_CATALOG)

    if HUB_BACKEND == "modelscope" and not Path(MODEL_SOURCE).exists() and "/" in MODEL_SOURCE:
        from modelscope.hub.snapshot_download import snapshot_download as ms_snapshot_download

        print(f"[Startup] Downloading snapshot from ModelScope Hub ({MODEL_SOURCE})...", flush=True)
        ms_dir = Path(ms_snapshot_download(MODEL_SOURCE))
        resolved_model_source = str(ms_dir)
        ASSETS_DIR.mkdir(parents=True, exist_ok=True)
        if not has_local_plugins:
            plug_dir = ASSETS_DIR / "lv2_plugins"
            if not (plug_dir.exists() and any(plug_dir.rglob("*.lv2"))):
                lv2_tgz = ms_dir / "lv2_plugins_124.tar.gz"
                assert lv2_tgz.exists(), f"Missing {lv2_tgz} in ModelScope repo {MODEL_SOURCE}"
                _safe_extract_tar(lv2_tgz, plug_dir)
            os.environ["PEDALM_LV2_PLUGIN_DIR"] = str(plug_dir)
        if not has_local_dis:
            di_cache = ASSETS_DIR / "di_bank"
            if not (di_cache.exists() and any(di_cache.glob("*.wav"))):
                di_tgz = ms_dir / "di_bank_10.tar.gz"
                assert di_tgz.exists(), f"Missing {di_tgz} in ModelScope repo {MODEL_SOURCE}"
                _safe_extract_tar(di_tgz, di_cache)
            di_dir = di_cache
        return di_dir, resolved_model_source

    if repo and (not has_local_plugins or not has_local_dis):
        from huggingface_hub import hf_hub_download

        ASSETS_DIR.mkdir(parents=True, exist_ok=True)
        if not has_local_plugins:
            plug_dir = ASSETS_DIR / "lv2_plugins"
            if not (plug_dir.exists() and any(plug_dir.rglob("*.lv2"))):
                print(f"[Startup] Downloading lv2_plugins_124.tar.gz from {repo}...", flush=True)
                tgz = Path(hf_hub_download(repo_id=repo, filename="lv2_plugins_124.tar.gz"))
                _safe_extract_tar(tgz, plug_dir)
            os.environ["PEDALM_LV2_PLUGIN_DIR"] = str(plug_dir)
        if not has_local_dis:
            di_cache = ASSETS_DIR / "di_bank"
            if not (di_cache.exists() and any(di_cache.glob("*.wav"))):
                print(f"[Startup] Downloading di_bank_10.tar.gz from {repo}...", flush=True)
                tgz = Path(hf_hub_download(repo_id=repo, filename="di_bank_10.tar.gz"))
                _safe_extract_tar(tgz, di_cache)
            di_dir = di_cache
    return di_dir, resolved_model_source


@app.on_event("startup")
def startup_load():
    if STATE["model"] is not None:
        return
    di_dir, resolved_model_source = _bootstrap_runtime_assets()
    print(f"[Startup] Loading LV2LinuxEngine and DI bank from {di_dir}...", flush=True)
    STATE["host"] = eng.LV2LinuxEngine(force_rebuild=False)
    full_cat_p = eng.LV2_ENV_DIR / "lv2_fx_catalog_full.json"
    if full_cat_p.exists():
        cat = json.loads(full_cat_p.read_text(encoding="utf-8"))
        STATE["plugin_groups"] = {p["uri"]: p.get("group", "fx") for p in cat.get("plugins", [])}
        STATE["plugin_classes"] = {p["uri"]: p.get("lv2_classes", []) for p in cat.get("plugins", [])}

    has_cuda = torch.cuda.is_available()
    enable_bake = has_cuda and NeuralToneBaker is not None and os.environ.get("PEDALM_ENABLE_BAKE", "1") != "0"
    if enable_bake:
        STATE["baker"] = NeuralToneBaker(STATE["host"], STATE["plugin_classes"], device="cuda:0")
        STATE["bake_enabled"] = True
        print("[Startup] NeuralToneBaker initialized on CUDA.", flush=True)
    else:
        STATE["baker"] = None
        STATE["bake_enabled"] = False
        print("[Startup] Running in CPU-friendly mode (NAM-Nano baking disabled).", flush=True)

    for item in DI_CATALOG:
        p = di_dir / item["file"]
        if p.exists():
            y_lr, sr, act_sec = eng.load_di_wav(str(p), max_sec=item["max_sec"], tail_sec=1.5)
            # Calibrate DI input by Active-RMS (preventing low-crest jazz/clean DIs from clipping clean amps!)
            y_cal = calibrate_di_active_rms(y_lr, sr=sr, act_sec=act_sec, target_act_rms_db=item.get("act_rms_db", -26.5))
            STATE["dis"][item["key"]] = (y_cal, sr, act_sec)
            yn = loudness_norm_body(y_cal, sr=sr, act_sec=act_sec)
            STATE["di_mp3"][item["key"]] = encode_mp3_bytes(yn, sr=sr)
    print(f"[Startup] Loaded {len(STATE['dis'])} DI clips, {len(STATE['host'].index)} LV2 plugins.", flush=True)

    if not has_cuda:
        n_threads = int(os.environ.get("PEDALM_CPU_THREADS", str(min(4, max(1, os.cpu_count() or 2)))))
        torch.set_num_threads(n_threads)
    print(f"[Startup] Loading Qwen3-0.6B SP-DSL from {resolved_model_source}...", flush=True)
    tok = AutoTokenizer.from_pretrained(resolved_model_source, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    device = "cuda" if has_cuda else "cpu"
    use_cpu_bf16 = os.environ.get("PEDALM_CPU_BF16", "1") == "1"
    if has_cuda:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.bfloat16 if use_cpu_bf16 else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        resolved_model_source,
        dtype=dtype,
        device_map="auto" if has_cuda else None,
        low_cpu_mem_usage=True,
    ).eval()
    STATE["tok"] = tok
    STATE["model"] = model
    if os.environ.get("PEDALM_TRIE_CONSTRAINED", "1") != "0":
        t_trie = time.time()
        custom_uris = os.environ.get("PEDALM_ALLOWED_URIS_JSON", "").strip()
        if not custom_uris:
            ckpt_uris = Path(resolved_model_source) / "allowed_uris.json"
            if ckpt_uris.exists():
                custom_uris = str(ckpt_uris)
        allowed_uris = load_default_allowed_uris(eng.LV2_ENV_DIR, custom_path=custom_uris or None)
        constrain_params = os.environ.get("PEDALM_TRIE_PARAMS", "1") != "0"
        STATE["trie_index"] = SPDSLTrieIndex(
            tok,
            STATE["host"].index,
            allowed_uris=allowed_uris,
            constrain_params=constrain_params,
        )
        print(
            f"[Startup] SP-DSL Trie constrained decoding ready "
            f"({len(STATE['trie_index'].plugin_names)} plugins, params={constrain_params}) in {time.time()-t_trie:.2f}s.",
            flush=True,
        )
    print(f"[Startup] Ready! Model loaded on {device} ({dtype}).", flush=True)


class GenerateReq(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=1000)
    di_key: str = "rock_strat"
    temperature: float = 0.0
    input_trim_db: float = 0.0
    custom_di_b64: Optional[str] = None


class EditReq(BaseModel):
    prev_dsl: str = Field(..., min_length=1, max_length=4000)
    followup: str = Field(..., min_length=1, max_length=800)
    di_key: str = "rock_strat"
    temperature: float = 0.0
    input_trim_db: float = 0.0
    custom_di_b64: Optional[str] = None


class RenderDSLReq(BaseModel):
    dsl: str = Field(..., min_length=1, max_length=4000)
    di_key: str = "rock_strat"
    input_trim_db: float = 0.0
    custom_di_b64: Optional[str] = None


class BakeReq(BaseModel):
    dsl: str = Field(..., min_length=1, max_length=4000)
    di_key: str = "rock_strat"
    steps: int = 520


@app.get("/api/health")
def api_health():
    return {
        "ok": STATE["model"] is not None,
        "format": "sp_dsl",
        "dis_count": len(STATE["dis"]),
        "lv2_plugins": len(STATE["host"].index) if STATE["host"] is not None else 0,
        "bake_enabled": bool(STATE["bake_enabled"]),
        "trie_constrained": STATE.get("trie_index") is not None,
        "trie_plugins": len(STATE["trie_index"].plugin_names) if STATE.get("trie_index") is not None else 0,
    }


@app.get("/api/dis")
def api_dis():
    return {
        "dis": [
            {
                "key": d["key"],
                "label": d["label"],
                "instrument": d["instrument"],
                "audio_url": f"/api/di/{d['key']}.mp3",
            }
            for d in DI_CATALOG
            if d["key"] in STATE["dis"]
        ]
    }


@app.get("/api/di/{di_key}.mp3")
def api_di_mp3(di_key: str):
    if di_key not in STATE["di_mp3"]:
        raise HTTPException(status_code=404, detail="DI not found")
    return Response(content=STATE["di_mp3"][di_key], media_type="audio/mpeg")


@app.post("/api/generate")
def api_generate(req: GenerateReq):
    di_lr, sr, act_sec, resolved_dk = get_di_audio(req.di_key, req.custom_di_b64, req.input_trim_db)
    msgs = [
        {"role": "system", "content": STATE["system_prompt"]},
        {"role": "user", "content": req.prompt.strip()},
    ]
    raw_out, gen_ms = run_llm(msgs, temperature=req.temperature)
    think, dsl_code = split_think_and_dsl(raw_out)
    board, parse_err = sp_dsl.extract_board_from_text(raw_out, allow_json_fallback=True)

    dry_mp3_bytes = STATE["di_mp3"][resolved_dk] if resolved_dk in STATE["di_mp3"] else encode_mp3_bytes(loudness_norm_body(di_lr, sr, act_sec), sr)
    dry_b64 = "data:audio/mpeg;base64," + base64.b64encode(dry_mp3_bytes).decode("ascii")

    if board is None:
        return {
            "ok": False,
            "error": f"dsl_parse_error:{parse_err}",
            "gen_ms": gen_ms,
            "think": think,
            "dsl": dsl_code,
            "raw_output": raw_out,
            "dry_audio_b64": dry_b64,
            "di_key": resolved_dk,
        }

    rend = resolve_and_render_board(board, di_lr, sr, act_sec)
    return {
        "ok": rend["ok"],
        "error": rend.get("error"),
        "qc_warning": rend.get("qc_warning"),
        "gen_ms": gen_ms,
        "render_ms": rend.get("render_ms"),
        "di_key": resolved_dk,
        "think": think,
        "dsl": dsl_code,
        "raw_output": raw_out,
        "topology": rend.get("topology", "serial"),
        "ui_blocks": rend.get("ui_blocks", []),
        "dry_audio_b64": dry_b64,
        "wet_audio_b64": rend.get("wet_audio_b64"),
        "meters": rend.get("meters"),
    }


@app.post("/api/edit")
def api_edit(req: EditReq):
    di_lr, sr, act_sec, resolved_dk = get_di_audio(req.di_key, req.custom_di_b64, req.input_trim_db)
    prev_board, prev_err = sp_dsl.parse_sp_dsl(req.prev_dsl.strip())
    if prev_board is None:
        raise HTTPException(status_code=400, detail=f"Invalid prev_dsl: {prev_err}")

    prev_rend = resolve_and_render_board(prev_board, di_lr, sr, act_sec)
    user_msg = format_multi_turn_user_msg(prev_board, req.followup.strip(), fmt="sp_dsl")
    msgs = [
        {"role": "system", "content": STATE["system_prompt"]},
        {"role": "user", "content": user_msg},
    ]
    raw_out, gen_ms = run_llm(msgs, temperature=req.temperature)
    think, dsl_code = split_think_and_dsl(raw_out)
    board, parse_err = sp_dsl.extract_board_from_text(raw_out, allow_json_fallback=True)

    dry_mp3_bytes = STATE["di_mp3"][resolved_dk] if resolved_dk in STATE["di_mp3"] else encode_mp3_bytes(loudness_norm_body(di_lr, sr, act_sec), sr)
    dry_b64 = "data:audio/mpeg;base64," + base64.b64encode(dry_mp3_bytes).decode("ascii")

    if board is None:
        return {
            "ok": False,
            "error": f"dsl_parse_error:{parse_err}",
            "gen_ms": gen_ms,
            "think": think,
            "dsl": dsl_code,
            "raw_output": raw_out,
            "dry_audio_b64": dry_b64,
            "before_audio_b64": prev_rend.get("wet_audio_b64"),
            "di_key": resolved_dk,
        }

    rend = resolve_and_render_board(board, di_lr, sr, act_sec)
    return {
        "ok": rend["ok"],
        "error": rend.get("error"),
        "qc_warning": rend.get("qc_warning"),
        "gen_ms": gen_ms,
        "render_ms": rend.get("render_ms"),
        "di_key": resolved_dk,
        "think": think,
        "dsl": dsl_code,
        "raw_output": raw_out,
        "topology": rend.get("topology", "serial"),
        "ui_blocks": rend.get("ui_blocks", []),
        "dry_audio_b64": dry_b64,
        "before_audio_b64": prev_rend.get("wet_audio_b64"),
        "wet_audio_b64": rend.get("wet_audio_b64"),
        "meters": rend.get("meters"),
    }


@app.post("/api/render_dsl")
def api_render_dsl(req: RenderDSLReq):
    di_lr, sr, act_sec, resolved_dk = get_di_audio(req.di_key, req.custom_di_b64, req.input_trim_db)
    cleaned = sp_dsl.extract_sp_dsl_code(req.dsl) if "```" in req.dsl else req.dsl.strip()
    board, parse_err = sp_dsl.parse_sp_dsl(cleaned or req.dsl.strip())
    dry_mp3_bytes = STATE["di_mp3"][resolved_dk] if resolved_dk in STATE["di_mp3"] else encode_mp3_bytes(loudness_norm_body(di_lr, sr, act_sec), sr)
    dry_b64 = "data:audio/mpeg;base64," + base64.b64encode(dry_mp3_bytes).decode("ascii")

    if board is None:
        return {"ok": False, "error": f"dsl_parse_error:{parse_err}", "dry_audio_b64": dry_b64}

    rend = resolve_and_render_board(board, di_lr, sr, act_sec)
    return {
        "ok": rend["ok"],
        "error": rend.get("error"),
        "qc_warning": rend.get("qc_warning"),
        "render_ms": rend.get("render_ms"),
        "di_key": resolved_dk,
        "dsl": cleaned or req.dsl.strip(),
        "topology": rend.get("topology", "serial"),
        "ui_blocks": rend.get("ui_blocks", []),
        "dry_audio_b64": dry_b64,
        "wet_audio_b64": rend.get("wet_audio_b64"),
        "meters": rend.get("meters"),
    }


@app.post("/api/bake")
def api_bake(req: BakeReq):
    if not STATE["bake_enabled"] or STATE["baker"] is None:
        raise HTTPException(status_code=503, detail="Neural tone baking requires a GPU runtime.")
    cleaned = sp_dsl.extract_sp_dsl_code(req.dsl) if "```" in req.dsl else req.dsl.strip()
    dsl_str = (cleaned or req.dsl).strip()
    board, parse_err = sp_dsl.parse_sp_dsl(dsl_str)
    if board is None:
        return {"ok": False, "error": f"dsl_parse_error:{parse_err}"}

    inst = "bass" if "bass" in (req.di_key or "").lower() else "guitar"
    steps = max(200, min(int(req.steps or 520), 700))
    cache_key = (dsl_str, inst, steps)
    if cache_key in STATE["bake_cache"]:
        tp = STATE["bake_cache"][cache_key]
        return {"ok": True, "cached": True, "tonepack": tp}

    try:
        with GEN_LOCK:
            tp = STATE["baker"].bake_board(board, instrument=inst, steps=steps, lv2_lock=LV2_LOCK)
    except Exception:
        return {"ok": False, "error": "bake_error"}

    # Keep bounded RAM cache (last 24 baked tones)
    if len(STATE["bake_cache"]) >= 24:
        STATE["bake_cache"].pop(next(iter(STATE["bake_cache"])))
    STATE["bake_cache"][cache_key] = tp
    return {"ok": True, "cached": False, "tonepack": tp}


if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="static")
