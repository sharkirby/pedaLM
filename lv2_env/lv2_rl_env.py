"""
Stage 3 Core: Verifiable LV2 Acoustic Reward Kernel + Interactive K-Turn Studio Environment.
Works standalone (for parallel edit GRPO) AND as a TRL 1.14.2 `environment_factory`
for true K-turn closed-loop sound design RL (`Interactive multi-turn sound design using RL`).
"""

import json
import math
import re
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, "/data/local/guitar_oia_train/lv2_env")
sys.path.insert(0, "/data/local/guitar_oia_train/scripts")
import sp_dsl
import lv2_engine_linux as eng

DI_DIR = Path("/data/local/guitar_oia_train/di_bank")

# Lazily cached per-process Linux LV2 engine & DI bank (fast & fork-safe)
_ENGINE: Optional[eng.LV2LinuxEngine] = None
_DIS: Dict[str, Tuple[np.ndarray, int, float]] = {}
_INIT_LOCK = threading.Lock()


def get_engine_and_di(di_key: str = "strat") -> Tuple[eng.LV2LinuxEngine, np.ndarray, int, float]:
    global _ENGINE, _DIS
    if _ENGINE is None or not _DIS:
        with _INIT_LOCK:
            if _ENGINE is None:
                _ENGINE = eng.LV2LinuxEngine(force_rebuild=False)
            if not _DIS:
                mapping = {
                    "strat": "Composite_probe_strat.wav",
                    "guitar": "Composite_probe_strat.wav",
                    "gibson": "Composite_probe_gibson.wav",
                    "bass": "Composite_probe_bass.wav",
                }
                loaded = {}
                for k, fn in mapping.items():
                    p = DI_DIR / fn
                    if p.exists():
                        loaded[k] = eng.load_di_wav(str(p), max_sec=3.0, tail_sec=1.0)
                _DIS = loaded
    k_use = di_key if di_key in _DIS else "strat"
    di_lr, sr, act_sec = _DIS[k_use]
    return _ENGINE, di_lr, sr, act_sec


def extract_board_spec(text: str, allow_json_fallback: bool = True) -> Optional[Dict[str, Any]]:
    """Extracts pedalboard DAG IR from Line DSL / SP-Tree (or legacy JSON fallback) after </think>."""
    board, _ = sp_dsl.extract_board_from_text(text, allow_json_fallback=allow_json_fallback)
    return board


def extract_board_json(text: str) -> Optional[Dict[str, Any]]:
    """Backward-compatible alias supporting Line DSL / SP-Tree (primary) + JSON fallback."""
    return extract_board_spec(text, allow_json_fallback=True)


def validate_and_render(
    board: Optional[Dict[str, Any]],
    di_key: str = "strat",
) -> Dict[str, Any]:
    """
    Validates schema, plugin existence, knob names/bounds, and renders real LV2 audio in ~35 ms.
    Returns dict with valid_score in [0, 1], audio_lr, psychoacoustics, and diagnostic notes.
    """
    if board is None or not isinstance(board.get("blocks"), list) or len(board["blocks"]) == 0:
        return {"ok": False, "valid_score": 0.0, "reason": "invalid_or_empty_json", "audio": None, "metrics": None}
    if len(board["blocks"]) > 8:
        return {"ok": False, "valid_score": 0.1, "reason": "too_many_blocks", "audio": None, "metrics": None}

    host, di_lr, sr, act_sec = get_engine_and_di(di_key)
    resolved_blocks = []
    param_penalties = 0.0
    total_params = 0

    def _resolve_fx_entry(b: Dict[str, Any]):
        nonlocal param_penalties, total_params
        if not isinstance(b, dict) or not (b.get("plugin") or b.get("uri")):
            return None, {"ok": False, "valid_score": 0.1, "reason": "malformed_block", "audio": None, "metrics": None}
        key = b.get("uri") or b["plugin"]
        try:
            meta = host.resolve(key)
        except KeyError:
            return None, {"ok": False, "valid_score": 0.15, "reason": f"unknown_plugin:{key}", "audio": None, "metrics": None}
        valid_syms = {p["symbol"].lower(): p for p in meta["ports"] if p["kind"] == eng.PORT_CTRL_IN}
        clean_params = {}
        for k, v in (b.get("params") or {}).items():
            total_params += 1
            if not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                param_penalties += 1.0
                continue
            pinfo = valid_syms.get(str(k).lower())
            if pinfo is None:
                param_penalties += 0.5
                continue
            fv = float(v)
            if pinfo["min"] is not None and fv < pinfo["min"] - 1e-4:
                param_penalties += 0.3
            if pinfo["max"] is not None and fv > pinfo["max"] + 1e-4:
                param_penalties += 0.3
            clean_params[pinfo["symbol"]] = fv
        return {"uri": meta["uri"], "plugin": meta["name"], "params": clean_params}, None

    has_dag = isinstance(board.get("nodes"), list) and isinstance(board.get("edges"), list)
    resolved_dag = None
    if has_dag:
        resolved_nodes = []
        for n in board["nodes"]:
            if n.get("kind", "fx") == "fx":
                rb, err = _resolve_fx_entry(n)
                if err is not None:
                    return err
                resolved_blocks.append(rb)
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
        for b in board["blocks"]:
            rb, err = _resolve_fx_entry(b)
            if err is not None:
                return err
            resolved_blocks.append(rb)

    try:
        audio_lr = host.run_dag(resolved_dag, di_lr) if resolved_dag is not None else host.run_serial_chain(resolved_blocks, di_lr)
        metrics = eng.compute_guitar_psychoacoustics(audio_lr, sr, act_sec)
    except Exception as e:
        return {"ok": False, "valid_score": 0.2, "reason": f"lv2_runtime_err:{e}", "audio": None, "metrics": None}

    if not metrics["valid"]:
        return {"ok": False, "valid_score": 0.3, "reason": "audio_qc_fail_silent_or_clip", "audio": audio_lr, "metrics": metrics}

    param_acc = max(0.0, 1.0 - param_penalties / max(total_params, 1))
    valid_score = 0.7 + 0.3 * param_acc
    return {
        "ok": True,
        "valid_score": round(valid_score, 4),
        "reason": "ok",
        "audio": audio_lr,
        "metrics": metrics,
        "resolved_blocks": resolved_blocks,
        "sr": sr,
        "act_sec": act_sec,
    }


def psychoacoustic_distance(m_a: Dict[str, Any], m_b: Dict[str, Any]) -> float:
    """Normalized physical tone distance across 6 EQ bands, crest, centroid, tail, and stereo width."""
    b_a = np.array(m_a["bands_6"], dtype=np.float32)
    b_b = np.array(m_b["bands_6"], dtype=np.float32)
    d_eq = float(np.sum(np.abs(b_a - b_b)))
    d_cent = abs(m_a["centroid_hz"] - m_b["centroid_hz"]) / 1500.0
    d_crest = abs(m_a["crest_db"] - m_b["crest_db"]) / 12.0
    d_tail = abs(m_a["tail_vs_body_db"] - m_b["tail_vs_body_db"]) / 40.0
    d_width = abs(m_a["stereo_width"] - m_b["stereo_width"])
    return 0.35 * d_eq + 0.20 * min(d_cent, 2.0) + 0.20 * min(d_crest, 2.0) + 0.15 * min(d_tail, 2.0) + 0.10 * min(d_width, 1.5)


def composite_sound_matching_distance(
    y_cand: np.ndarray,
    m_cand: Dict[str, Any],
    y_target: np.ndarray,
    m_target: Dict[str, Any],
    sr: int = 48000,
    act_sec: float = 3.0,
    afx_cos_sim: Optional[float] = None,
) -> Dict[str, float]:
    """Dense continuous guitar/bass tone deviation scalar Phi(y_cand, y_target) >= 0 (lower is better)."""
    d_act, d_tail = eng.split_active_tail_mr_stft(y_cand, y_target, sr, act_sec)
    d_phys = psychoacoustic_distance(m_cand, m_target)
    if afx_cos_sim is not None:
        d_afx = max(0.0, 1.0 - float(afx_cos_sim))
        phi = 0.30 * d_act + 0.15 * d_tail + 0.25 * d_phys + 0.30 * d_afx
    else:
        d_afx = 0.0
        phi = 0.45 * d_act + 0.20 * d_tail + 0.35 * d_phys
    return {"phi": float(phi), "d_act": float(d_act), "d_tail": float(d_tail), "d_phys": float(d_phys), "d_afx": float(d_afx)}


def minimal_edit_preservation_score(
    prev_blocks: List[Dict[str, Any]],
    cand_blocks: List[Dict[str, Any]],
    expected_preserved: Optional[List[str]] = None,
) -> float:
    """Measures how faithfully untouched plugins & their params were preserved during an edit."""
    if not prev_blocks:
        return 1.0
    cand_by_name = {b["plugin"].lower(): b.get("params", {}) for b in cand_blocks}
    if expected_preserved:
        targets = [p for p in prev_blocks if p["plugin"] in expected_preserved]
    else:
        targets = prev_blocks
    if not targets:
        return 1.0
    score = 0.0
    for pb in targets:
        pname = pb["plugin"].lower()
        if pname not in cand_by_name:
            continue
        p_prev = pb.get("params", {})
        p_cand = cand_by_name[pname]
        if not p_prev:
            score += 1.0
            continue
        df = sp_dsl.plugin_defaults(pb["plugin"], pb.get("uri"))
        same = sum(1 for k, v in p_prev.items() if abs(float(p_cand.get(k, df.get(k, float("nan")))) - float(v)) < 1e-3)
        score += 0.5 + 0.5 * (same / len(p_prev))
    return score / len(targets)


def verify_text_edit_direction(
    instruction: str,
    m_prev: Dict[str, Any],
    m_cand: Dict[str, Any],
    d_act: float,
    d_tail: float,
) -> Tuple[float, int]:
    """
    Deterministic physical directional verifier for natural-language Chinese edit prompts.
    Returns (directional_score in [-1, 1], num_matched_rules).
    """
    t = instruction or ""
    checks = []
    d_cent = m_cand["centroid_hz"] - m_prev["centroid_hz"]
    d_crest = m_cand["crest_db"] - m_prev["crest_db"]
    d_tail_db = m_cand["tail_vs_body_db"] - m_prev["tail_vs_body_db"]
    d_width = m_cand["stereo_width"] - m_prev["stereo_width"]
    low_prev = m_prev["bands_6"][0] + m_prev["bands_6"][1]
    low_cand = m_cand["bands_6"][0] + m_cand["bands_6"][1]
    hmid_prev = m_prev["bands_6"][3] + m_prev["bands_6"][4]
    hmid_cand = m_cand["bands_6"][3] + m_cand["bands_6"][4]

    # Strip negated/preserved clauses before directional matching to avoid false positives
    t_clean = re.sub(r"[^，。；,;]*(保留|留着|维持|保持|不变|别动)[^，。；,;]*", "", t)
    # Brighter / more bite (ignore when user says "把中高频收一收/刺耳收一收" or "别太尖")
    want_darker = bool(re.search(r"(更暗|暗一点|圆润|柔和|别太刺|别太尖|收[一点些]*高频|把中高频[^，。]*收|中高频[^，。]*(收|降|减)|高频[^，。]*(收|降|压|柔和)|暖一点|闷一点)", t_clean))
    want_brighter = bool(re.search(r"(更亮|亮一点|再亮|通透|高频多|清脆|咬劲|中高频(多|突出|往前|更明显|强))", t_clean))
    if want_brighter and not re.search(r"(中高频[^，。]*(收|刺耳|降)|别太尖|高频柔和)", t_clean):
        checks.append(1.0 if (d_cent > 15 or (hmid_cand - hmid_prev) > 0.005) else -0.5)
    if want_darker:
        checks.append(1.0 if (d_cent < -15 or (hmid_cand - hmid_prev) < -0.005) else -0.5)
    if re.search(r"(低频收紧|低频[^，。]*(收|减|少|干净)|别太轰|收[一点些]*低频|别糊)", t_clean):
        checks.append(1.0 if (low_cand - low_prev) < -0.005 else -0.5)
    if re.search(r"(低频更厚|低频再厚|低音重|低频厚实|底子厚)", t_clean):
        checks.append(1.0 if (low_cand - low_prev) > 0.005 else -0.5)
    if re.search(r"(收干|干爽|少点混响|混响小|去掉混响|别太湿|混响[^，。]*(收|减|小|关|去))", t_clean):
        checks.append(1.0 if (d_tail_db < -1.5 or m_cand["tail_vs_body_db"] < -25.0) else -0.5)
    if re.search(r"(混响大|混响再湿|湿一点|加点混响|余韵长|氛围感|空间感(更强|更大|多一点|深一点))", t_clean):
        checks.append(1.0 if (d_tail_db > 1.5 or d_width > 0.03) else -0.5)
    if re.search(r"(动态放开|起音利落|别压太死|更有弹性)", t_clean):
        checks.append(1.0 if d_crest > 0.3 else -0.5)
    if re.search(r"(过载更猛|过载多一点|失真重|颗粒更强|再凶|压缩紧|加点.*过载)", t_clean):
        checks.append(1.0 if (d_crest < -0.3 or (m_cand["flatness"] - m_prev["flatness"]) > 0.003 or d_cent > 30) else -0.5)
    if re.search(r"(更宽|立体声|铺开|往两边拉开)", t_clean):
        checks.append(1.0 if d_width > 0.02 else -0.5)

    audible = (d_act + d_tail) >= 0.025
    if not audible:
        return -0.6, len(checks)
    if not checks:
        return 0.2, 0
    return float(np.mean(checks)), len(checks)


def format_studio_meter_feedback(
    m_cur: Dict[str, Any],
    m_tgt: Dict[str, Any],
    phi_cur: float,
    phi_prev: Optional[float] = None,
    step: int = 1,
) -> str:
    """Concise natural Chinese studio diagnostic feedback fed back to the LLM in K-turn RL."""
    notes = []
    low_d = (m_cur["bands_6"][0] + m_cur["bands_6"][1]) - (m_tgt["bands_6"][0] + m_tgt["bands_6"][1])
    hmid_d = (m_cur["bands_6"][3] + m_cur["bands_6"][4]) - (m_tgt["bands_6"][3] + m_tgt["bands_6"][4])
    cent_d = m_cur["centroid_hz"] - m_tgt["centroid_hz"]
    crest_d = m_cur["crest_db"] - m_tgt["crest_db"]
    tail_d = m_cur["tail_vs_body_db"] - m_tgt["tail_vs_body_db"]
    w_d = m_cur["stereo_width"] - m_tgt["stereo_width"]

    if abs(low_d) > 0.04:
        notes.append(f"低频偏{'多' if low_d > 0 else '少'}({low_d*100:+.1f}%)")
    if abs(cent_d) > 80:
        notes.append(f"中高频偏{'亮' if cent_d > 0 else '暗'}(质心差 {cent_d:+.0f}Hz)")
    if abs(hmid_d) > 0.03:
        notes.append(f"中高频咬劲偏{'强' if hmid_d > 0 else '弱'}({hmid_d*100:+.1f}%)")
    if abs(crest_d) > 1.2:
        notes.append(f"动态/过载偏{'干/松(可增增益或压实)' if crest_d > 0 else '压/过载过重(可降增益)'}(Crest差 {crest_d:+.1f}dB)")
    if abs(tail_d) > 4.0:
        notes.append(f"混响/延迟尾音偏{'湿' if tail_d > 0 else '干'}(Tail差 {tail_d:+.1f}dB)")
    if abs(w_d) > 0.08:
        notes.append(f"立体声宽度偏{'宽' if w_d > 0 else '窄'}(Width差 {w_d:+.2f})")

    diag = "、".join(notes) if notes else "整体频谱、动态与空间已非常接近目标！"
    prog_str = f"（较上轮改善 {phi_prev - phi_cur:+.4f}）" if phi_prev is not None else ""
    return f"[第{step}轮真实LV2试听诊断] {diag}。当前综合声学误差={phi_cur:.4f}{prog_str}。"


class LV2InteractiveStudioEnv:
    """
    TRL 1.14.2 `environment_factory` compatible K-Turn Interactive Sound Design RL Environment.
    The model iteratively calls `audition_pedalboard(pedalboard_json)` across up to K=4 turns,
    receiving real LV2 studio acoustic diagnostics until it converges to the target tone.
    """

    def __init__(self):
        self.di_key = "strat"
        self.y_target = None
        self.m_target = None
        self.sr = 48000
        self.act_sec = 3.0
        self.init_blocks: List[Dict[str, Any]] = []
        self.last_blocks: List[Dict[str, Any]] = []
        self.phi_history: List[float] = []
        self.valid_history: List[float] = []
        self.step_idx = 0

    def reset(
        self,
        target_board_json: str,
        init_board_json: str = "",
        di_key: str = "strat",
        **kwargs,
    ) -> Optional[str]:
        self.di_key = di_key
        self.step_idx = 0
        self.phi_history = []
        self.valid_history = []

        tgt = json.loads(target_board_json) if isinstance(target_board_json, str) else target_board_json
        res_t = validate_and_render(tgt, di_key=di_key)
        self.y_target = res_t["audio"]
        self.m_target = res_t["metrics"]
        self.sr = res_t.get("sr", 48000)
        self.act_sec = res_t.get("act_sec", 3.0)

        if init_board_json:
            ini = json.loads(init_board_json) if isinstance(init_board_json, str) else init_board_json
            self.init_blocks = ini.get("blocks", [])
            self.last_blocks = list(self.init_blocks)
            res_0 = validate_and_render(ini, di_key=di_key)
            if res_0["ok"] and self.y_target is not None:
                d0 = composite_sound_matching_distance(res_0["audio"], res_0["metrics"], self.y_target, self.m_target, self.sr, self.act_sec)
                self.phi_history.append(d0["phi"])
                return format_studio_meter_feedback(res_0["metrics"], self.m_target, d0["phi"], step=0)
        return None

    def audition_pedalboard(self, pedalboard_json: str) -> str:
        """
        Render a candidate LV2 pedalboard JSON through the real LV2 DSP engine and return
        acoustic comparison feedback against the target tone.

        Args:
            pedalboard_json: Compact Python DSL string defining node functions and `def pedalboard(x):`.

        Returns:
            Acoustic meter diagnostic feedback string for the next tuning iteration.
        """
        self.step_idx += 1
        board = extract_board_json(pedalboard_json)
        res = validate_and_render(board, di_key=self.di_key)
        self.valid_history.append(res["valid_score"])
        if not res["ok"] or self.y_target is None:
            self.phi_history.append(1.5)
            return f"[第{self.step_idx}轮试听失败] 无法执行：{res['reason']}。请修正插件名或参数范围后重试。"

        d = composite_sound_matching_distance(res["audio"], res["metrics"], self.y_target, self.m_target, self.sr, self.act_sec)
        phi_prev = self.phi_history[-1] if self.phi_history else None
        self.phi_history.append(d["phi"])
        self.last_blocks = res["resolved_blocks"]
        return format_studio_meter_feedback(res["metrics"], self.m_target, d["phi"], phi_prev=phi_prev, step=self.step_idx)

    def get_reward(self) -> float:
        """Potential-based multi-turn progress + final acoustic fidelity + executability gate."""
        if not self.valid_history:
            return -1.0
        best_phi = min(self.phi_history[1:]) if len(self.phi_history) > 1 else self.phi_history[-1]
        final_phi = self.phi_history[-1]
        init_phi = self.phi_history[0] if self.phi_history else 0.5
        avg_valid = float(np.mean(self.valid_history))

        progress = max(-0.5, min(1.0, (init_phi - final_phi) * 3.0))
        final_match = math.exp(-3.5 * final_phi)
        best_bonus = 0.25 * math.exp(-3.5 * best_phi)
        return float(avg_valid * (0.45 * progress + 0.55 * final_match + best_bonus) - (1.0 - avg_valid))
