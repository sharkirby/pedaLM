#!/usr/bin/env python3
"""
Shared Active-RMS DI Calibration & Input-Level-Invariant Evaluation Helpers.

Matches scripts/eval_clap_input_level_ablation.py & web_demo/server.py byte-for-byte:
  - Calibrates Dry DI by 50ms windowed Active-RMS (-26.0 dBFS, ignoring silence gaps)
    with a -4.0 dBFS soft peak ceiling (eliminates -8 dBFS peak clean-amp overdrive!).
  - Matches output audio loudness by Active-Body RMS (-18.0 dBFS, -1.0 dBFS peak ceiling)
    so CLAP and LLM-as-a-Judge evaluate timbre/chain quality rather than output volume.
  - Provides TRIM_GRID_DB = [-12, -9, -6, -3, 0, 3, 6] and SWEEP_DBS = [-12, -6, 0, 6]
    for Input-Trim-Aligned CLAP and Gain-Marginalized CLAP.
"""

import math
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

ROOT = Path("/data/local/guitar_oia_train")
DI_DIR = ROOT / "di_bank"
sys.path.insert(0, str(ROOT / "lv2_env"))
sys.path.insert(0, str(ROOT / "scripts"))

import lv2_engine_linux as eng
import lv2_rl_env as rl_env

TRIM_GRID_DB = [-12, -9, -6, -3, 0, 3, 6]
SWEEP_DBS = [-12, -6, 0, 6]
TARGET_DI_ACTIVE_RMS_DB = -26.0
TARGET_OUT_BODY_RMS_DB = -18.0


def select_di_key(instrument_family: str, style_bucket: str = "") -> str:
    inst = (instrument_family or "").lower()
    st = (style_bucket or "").lower()
    if "bass" in inst or st.startswith("bass"):
        return "bass"
    if st in ("guitar_high_gain", "guitar_fuzz"):
        return "gibson"
    return "strat"


def calibrate_di_active_rms(
    di_lr: np.ndarray,
    sr: int = 48000,
    act_sec: float = 3.0,
    target_act_rms_db: float = TARGET_DI_ACTIVE_RMS_DB,
) -> np.ndarray:
    """Calibrates DI clip by Active-RMS (ignoring silence gaps) instead of peak."""
    arr = np.asarray(di_lr, dtype=np.float32)
    act_n = min(arr.shape[1], int(max(act_sec, 0.5) * sr))
    mono = 0.5 * (arr[0, :act_n] + arr[1, :act_n]).astype(np.float64)
    win = max(1, int(0.05 * sr))
    frms = [
        math.sqrt(float(np.mean(mono[i : i + win] ** 2)) + 1e-12)
        for i in range(0, max(1, len(mono) - win), win)
    ]
    peak_frm = max(frms) if frms else 1e-6
    act_vals = [v for v in frms if v > peak_frm * 0.15]
    act_rms = float(np.mean(act_vals)) if act_vals else math.sqrt(float(np.mean(mono ** 2)) + 1e-12)
    gain = (10.0 ** (target_act_rms_db / 20.0)) / (act_rms + 1e-12)
    y = (arr * float(gain)).astype(np.float32)
    pk = float(np.max(np.abs(y)) + 1e-12)
    max_pk = 10.0 ** (-4.0 / 20.0)
    if pk > max_pk:
        y = y * (max_pk / pk)
    return y.astype(np.float32)


def loudness_norm_body_stereo(
    audio_lr: np.ndarray,
    sr: int = 48000,
    act_sec: float = 3.0,
    target_rms_db: float = TARGET_OUT_BODY_RMS_DB,
) -> np.ndarray:
    arr = np.asarray(audio_lr, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=0)
    act_n = min(arr.shape[1], int(max(act_sec, 0.5) * sr))
    mono = 0.5 * (arr[0, :act_n] + arr[1, :act_n]).astype(np.float64)
    rms = float(np.sqrt(np.mean(mono ** 2)) + 1e-12)
    gain = min((10.0 ** (target_rms_db / 20.0)) / rms, 15.0)
    y = arr * float(gain)
    pk = float(np.max(np.abs(y)) + 1e-12)
    max_pk = 10.0 ** (-1.0 / 20.0)
    if pk > max_pk:
        y = y * (max_pk / pk)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def loudness_norm_body_mono(
    audio_lr: np.ndarray,
    sr: int = 48000,
    act_sec: float = 3.0,
    target_rms_db: float = TARGET_OUT_BODY_RMS_DB,
) -> np.ndarray:
    y_st = loudness_norm_body_stereo(audio_lr, sr=sr, act_sec=act_sec, target_rms_db=target_rms_db)
    return (0.5 * (y_st[0] + y_st[1])).astype(np.float32)


_CAL_HOST: Optional[eng.LV2LinuxEngine] = None
_CAL_DIS: Dict[str, Tuple[np.ndarray, int, float]] = {}


def get_calibrated_engine_and_di(
    di_key: str = "strat",
    target_act_rms_db: float = TARGET_DI_ACTIVE_RMS_DB,
) -> Tuple[eng.LV2LinuxEngine, np.ndarray, int, float]:
    global _CAL_HOST, _CAL_DIS
    if _CAL_HOST is None:
        _CAL_HOST = eng.LV2LinuxEngine(force_rebuild=False)
    cache_k = f"{di_key}@{target_act_rms_db:.1f}"
    if cache_k not in _CAL_DIS:
        fname_map = {
            "strat": "Composite_probe_strat.wav",
            "guitar": "Composite_probe_strat.wav",
            "gibson": "Composite_probe_gibson.wav",
            "bass": "Composite_probe_bass.wav",
        }
        fn = fname_map.get(di_key, "Composite_probe_strat.wav")
        raw_lr, sr, act_sec = eng.load_di_wav(str(DI_DIR / fn), target_peak_db=-8.0, max_sec=3.0, tail_sec=1.0)
        cal_lr = calibrate_di_active_rms(raw_lr, sr=sr, act_sec=act_sec, target_act_rms_db=target_act_rms_db)
        _CAL_DIS[cache_k] = (cal_lr, sr, act_sec)
    di_lr, sr, act_sec = _CAL_DIS[cache_k]
    return _CAL_HOST, di_lr, sr, act_sec


def _resolve_board_on_host(host: eng.LV2LinuxEngine, board: Dict[str, Any]) -> Tuple[Optional[list], Optional[dict], float, str]:
    if board is None or not isinstance(board.get("blocks"), list) or len(board["blocks"]) == 0:
        return None, None, 0.0, "invalid_or_empty_board"
    if len(board["blocks"]) > 10:
        return None, None, 0.1, "too_many_blocks"
    has_dag = isinstance(board.get("nodes"), list) and isinstance(board.get("edges"), list) and board.get("topology") == "dag"
    resolved_blocks = []
    clamp_pen = 0.0

    def _one(b: Dict[str, Any]):
        nonlocal clamp_pen
        meta = host.resolve(b.get("uri") or b.get("plugin"))
        by_l = {p["symbol"].lower(): p for p in meta["ports"] if p["kind"] == eng.PORT_CTRL_IN}
        cp = {}
        for k, v in (b.get("params") or {}).items():
            pi = by_l.get(str(k).lower())
            if pi is None:
                continue
            fv = float(v)
            if not math.isfinite(fv):
                continue
            lo, hi = float(pi["min"]), float(pi["max"])
            if fv < lo or fv > hi:
                clamp_pen += 0.05
                fv = max(lo, min(hi, fv))
            cp[pi["symbol"]] = fv
        return {"uri": meta["uri"], "plugin": meta["name"], "params": cp}

    try:
        if has_dag:
            rnodes = []
            for n in board["nodes"]:
                if n.get("kind", "fx") == "fx":
                    rb = _one(n)
                    resolved_blocks.append(rb)
                    rnodes.append({"id": n["id"], "kind": "fx", **rb})
                else:
                    rnodes.append(dict(n))
            dag = {
                "topology": "dag",
                "input": board.get("input", "in"),
                "output": board.get("output"),
                "nodes": rnodes,
                "edges": board["edges"],
            }
            return resolved_blocks, dag, max(0.5, 1.0 - clamp_pen), "ok"
        else:
            for b in board["blocks"]:
                resolved_blocks.append(_one(b))
            return resolved_blocks, None, max(0.5, 1.0 - clamp_pen), "ok"
    except Exception as e:
        return None, None, 0.1, f"resolve_fail:{e}"


def validate_and_render_calibrated(
    board: Optional[Dict[str, Any]],
    di_key: str = "strat",
    input_trim_db: float = 0.0,
    target_act_rms_db: float = TARGET_DI_ACTIVE_RMS_DB,
) -> Dict[str, Any]:
    """Renders board on Active-RMS calibrated DI (-26.0 dBFS nominal + optional input_trim_db)."""
    host, di_lr, sr, act_sec = get_calibrated_engine_and_di(di_key, target_act_rms_db=target_act_rms_db)
    resolved_blocks, resolved_dag, valid_score, reason = _resolve_board_on_host(host, board)
    if resolved_blocks is None:
        return {"ok": False, "valid_score": valid_score, "reason": reason, "audio": None, "metrics": None}

    x_in = di_lr if abs(input_trim_db) < 1e-6 else (di_lr * float(10.0 ** (input_trim_db / 20.0))).astype(np.float32)
    try:
        audio_lr = host.run_dag(resolved_dag, x_in) if resolved_dag is not None else host.run_serial_chain(resolved_blocks, x_in)
    except Exception as e:
        return {"ok": False, "valid_score": 0.2, "reason": f"lv2_runtime_fail:{e}", "audio": None, "metrics": None}

    if not np.all(np.isfinite(audio_lr)):
        return {"ok": False, "valid_score": 0.2, "reason": "audio_qc_nan_or_inf", "audio": None, "metrics": None}
    rms = float(np.sqrt(np.mean(audio_lr.astype(np.float64) ** 2)) + 1e-12)
    if rms < 1e-6:
        return {"ok": False, "valid_score": 0.3, "reason": "audio_qc_fail_silent_or_clip", "audio": audio_lr, "metrics": None}

    metrics = eng.compute_guitar_psychoacoustics(audio_lr, sr=sr, active_sec=act_sec)
    if metrics.get("qc_fail", False) and rms < 1e-5:
        return {"ok": False, "valid_score": 0.3, "reason": "audio_qc_fail_silent_or_clip", "audio": audio_lr, "metrics": metrics}
    return {
        "ok": True,
        "valid_score": valid_score,
        "reason": "ok",
        "audio": audio_lr,
        "metrics": metrics,
        "resolved_blocks": resolved_blocks,
        "resolved_dag": resolved_dag,
        "sr": sr,
        "act_sec": act_sec,
    }
