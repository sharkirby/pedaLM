#!/usr/bin/env python3
"""
Acoustic-Grounded LLM-as-User Simulators for Online Multi-Turn Interactive Tone Sculpting (P1-1).

Provides TWO strictly zero-leakage (never reveals target plugin names or knob numbers) User Simulators:
  1. `QwenAcousticUserSim` (Training & Fast Large-Scale Eval, $0 local vLLM Qwen3.8-27B-FP8 on :8008):
     - Computes deterministic real-LV2 acoustic gaps between PedaLM's rendered audio `y_t` and the
       hidden target tone `y*` (6-band ΔdB, ΔCrest/Dynamics, ΔCentroid, ΔFlatness/Saturation,
       ΔTail-vs-Body dB, ΔStereoWidth, Phi, plus cross-turn overshoot / stagnation / regression flags).
     - Uses local `Qwen3.8-27B-FP8` (concurrently batched across episodes) with 5 rotating guitarist
       personas to translate the objective acoustic gap into realistic, colloquial Chinese guitarist
       feedback (12–48 chars), strictly scrubbed against plugin/symbol leakage.
     - Also outputs deterministic `expected_phys_axes` & `must_remove_cats` so online multi-turn GRPO
       can verify directional acoustic obedience with zero reward noise!

  2. `AstraAudioUserSim` (Disjoint Held-Out Real-Audio Evaluation via `gpt-6.3-astra`):
     - Sends loudness-matched (-18 dBFS Active-Body RMS) 2-segment MP3 `[TARGET_IN_HEAD] -- 0.45s -- [PEDALM_RENDER]`
       directly to multimodal `gpt-6.3-astra` with ZERO telemetry crutches and ZERO plugin leakage.
     - Astra listens by ear and responds as a real guitarist (`satisfied` or next natural Chinese critique).
"""

from __future__ import annotations

import base64
import json
import math
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_level_calib as calib  # type: ignore
import lv2_engine_linux as eng  # type: ignore
import lv2_rl_env as env  # type: ignore
from build_v7_6_mt_recovery import PLUGIN_TO_REM_CAT  # type: ignore

QWEN_URL = "http://127.0.0.1:8008/v1/chat/completions"


def is_reverb_plugin(name: str) -> bool:
    if PLUGIN_TO_REM_CAT.get(name) == "reverb":
        return True
    nl = (name or "").lower()
    return any(k in nl for k in ("reverb", "roomy", "mverb", "shiroverb", "capsplate", "dragonfly"))


def board_is_dry(board: Optional[Dict[str, Any]]) -> bool:
    if not board or not board.get("blocks"):
        return True
    return not any(is_reverb_plugin(str(b.get("plugin", ""))) for b in board["blocks"])
QWEN_MODEL = "Qwen3.8-27B-FP8"
CONN_PATH = ROOT / ".astra_channel_conn.json"
ASTRA_MODEL = "gpt-6.3-astra"
CANON_PATH = ROOT / "lv2_env/canonical_aliases.json"

PERSONAS = [
    ("concise_colloquial", "说话极简直接、像微信语音转文字的乐手，10-22个字，口语化（如“低频太轰了收紧点，高频再亮些”）。"),
    ("expressive_player", "注重演奏手感、颗粒感和动态的吉他手，18-38个字，会描述拨弦起音、闷音贴脸、毛刺或通透感。"),
    ("studio_engineer", "有棚录经验的乐手，表达克制准确，会明确说明“保持原有底色/其他别动”，只点出1-2个最关键听感落差。"),
    ("picky_bandmate", "排练室里挑剔的乐队成员，对过调或方向反了会立刻叫停（“太猛了糊成一团，往回收一半”），对多余混响零容忍。"),
    ("vague_musician", "偏向感受派的普通乐手，不用任何专业术语，只说“太闷/太刺耳/不够凶/太湿/太空了/太干瘪”。"),
]

_LEAK_RE = re.compile(
    r"\b(?:Gx[A-Za-z0-9_]+|Caps[A-Za-z0-9_]+|Zam[A-Za-z0-9_]+|Dragonfly[A-Za-z0-9_]+|"
    r"Tap[A-Za-z0-9_]+|Invada[A-Za-z0-9_]+|Calf[A-Za-z0-9_]+|dm-[A-Za-z0-9_]+|"
    r"ChowCentaur|CollisionDrive|MetalTone|Roomy|MVerb|Shiroverb|Kuiza|abGate|"
    r"HighPassFilter|LowPassFilter|X42EqMono|BollieDelay|PingPongPan|Drop|"
    r"TREBLE|BASS|MIDDLE|MIDS|DRIVE|GAIN|VOLUME|MASTER|RESONANCE|PUNCH|WetLevel|dry_level|late_level)\b",
    re.I,
)


def _load_active_plugin_names() -> List[str]:
    if CANON_PATH.exists():
        reg = json.loads(CANON_PATH.read_text(encoding="utf-8"))
        return list(reg.get("active_canonical_vocab") or [])
    return []


def compute_acoustic_gap(
    cur_metrics: Dict[str, Any],
    tgt_metrics: Dict[str, Any],
    phi_cur: float,
    clap_cur: Optional[float] = None,
    prev_metrics: Optional[Dict[str, Any]] = None,
    phi_prev: Optional[float] = None,
    cur_plugins: Optional[List[str]] = None,
    tgt_is_dry: bool = False,
    prev_expected_axes: Optional[List[Tuple[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Deterministically computes objective psychoacoustic gap between current rendered audio and hidden target.
    Returns structured diagnostics + exact `expected_phys_axes` for verifiable multi-turn RL rewards.
    """
    cb = [max(float(x), 1e-6) for x in cur_metrics["bands_6"]]
    tb = [max(float(x), 1e-6) for x in tgt_metrics["bands_6"]]
    # Bands: 0=Sub(<120), 1=Low(120-300), 2=LowMid(300-800), 3=HiMid(0.8-2.5k), 4=Presence(2.5-6k), 5=Air(>6k)
    band_gap_db = [round(10.0 * math.log10(c / t), 2) for c, t in zip(cb, tb)]

    low_gap = round(0.5 * (band_gap_db[0] + band_gap_db[1]), 2)       # >0: too boomy/muddy; <0: too thin
    mid_gap = round(0.5 * (band_gap_db[2] + band_gap_db[3]), 2)       # >0: too honky; <0: scooped/hollow
    high_gap = round(0.5 * (band_gap_db[4] + band_gap_db[5]), 2)      # >0: too harsh/bright; <0: too dark/muffled
    crest_gap = round(float(cur_metrics["crest_db"]) - float(tgt_metrics["crest_db"]), 2)  # >0: too clean/spiky; <0: over-distorted/squashed
    cent_gap = round(float(cur_metrics["centroid_hz"]) - float(tgt_metrics["centroid_hz"]), 1)
    tail_gap = round(float(cur_metrics["tail_vs_body_db"]) - float(tgt_metrics["tail_vs_body_db"]), 2)  # >0: too wet; <0: too dry
    width_gap = round(float(cur_metrics["stereo_width"]) - float(tgt_metrics["stereo_width"]), 3)       # >0: too wide/chorus; <0: too narrow/dry
    flat_gap = round(float(cur_metrics.get("flatness", 0.0)) - float(tgt_metrics.get("flatness", 0.0)), 4)

    # Cross-turn trajectory analysis (decoupled: overshot vs truly inverted vs collateral side-effect regression!)
    overshot_axes: List[str] = []
    stagnant = False
    regressed = False
    inverted = False
    side_effect_regressed = False
    if prev_metrics is not None and phi_prev is not None:
        pb = [max(float(x), 1e-6) for x in prev_metrics["bands_6"]]
        prev_band_gap = [10.0 * math.log10(p / t) for p, t in zip(pb, tb)]
        prev_low = 0.5 * (prev_band_gap[0] + prev_band_gap[1])
        prev_high = 0.5 * (prev_band_gap[4] + prev_band_gap[5])
        prev_crest = float(prev_metrics["crest_db"]) - float(tgt_metrics["crest_db"])
        prev_tail = float(prev_metrics["tail_vs_body_db"]) - float(tgt_metrics["tail_vs_body_db"])

        for nm, pg, cg, thr in [
            ("low", prev_low, low_gap, 1.8),
            ("high", prev_high, high_gap, 2.0),
            ("gain", prev_crest, crest_gap, 1.8),
            ("tail", prev_tail, tail_gap, 3.0),
        ]:
            if pg * cg < 0 and abs(pg) > thr and abs(cg) > thr:
                overshot_axes.append(nm)

        if prev_expected_axes:
            _, any_inv = verify_phys_axes_obedience(prev_metrics, cur_metrics, prev_expected_axes, [], cur_plugins or [])
            inverted = bool(any_inv)

        if phi_cur > phi_prev + 0.015:
            regressed = True
            if (not inverted) and (not overshot_axes):
                side_effect_regressed = True
        elif abs(phi_prev - phi_cur) < 0.008 and phi_cur > 0.14:
            stagnant = True

    # Rank most salient audible gaps (pick top 1-2 to keep user feedback natural & actionable!)
    salient: List[Tuple[float, str, str, str]] = []  # (priority, axis, desired_dir, zh_hint)

    # 1. Dry exclusion violation (ONLY if target board genuinely has NO reverb AND current board has a reverb plugin!)
    must_remove_cats: List[str] = []
    has_reverb_plg = any(is_reverb_plugin(p) for p in (cur_plugins or []))
    if tgt_is_dry and has_reverb_plg and (tail_gap > 5.0 or float(cur_metrics["tail_vs_body_db"]) > -26.0):
        salient.append((9.5, "tail", "down", f"混响尾音太多（比目标湿了+{tail_gap:.1f}dB），目标要求干爽贴脸不要混响"))
        must_remove_cats.append("reverb")
    elif abs(tail_gap) >= 4.5:
        if tail_gap > 0:
            salient.append((min(8.0, abs(tail_gap) * 0.55), "tail", "down", f"混响/尾音偏湿偏长（比目标多+{tail_gap:.1f}dB），需要收干/缩短尾音"))
        else:
            salient.append((min(8.0, abs(tail_gap) * 0.55), "tail", "up", f"声音太干缺少空间感（尾音比目标少{tail_gap:.1f}dB），需要加点混响/空间尾音"))

    # 2. Gain / Saturation / Compression (crest_gap > 0 means current is TOO CLEAN / not saturated enough!)
    if abs(crest_gap) >= 2.2:
        if crest_gap > 0:
            mag = "明显太干净、完全不够凶/不够过载" if crest_gap >= 5.0 else "过载/压缩力度还稍微不够，动态偏散"
            salient.append((min(9.0, crest_gap * 1.15), "gain", "up", f"{mag}（Crest比目标高+{crest_gap:.1f}dB）"))
        else:
            mag = "失真/压缩推得太猛有点糊、动态被压死了" if crest_gap <= -4.5 else "失真度稍微过头了一点，需要收一点留出拨弦动态"
            salient.append((min(9.0, abs(crest_gap) * 1.15), "gain", "down", f"{mag}（Crest比目标低{crest_gap:.1f}dB）"))

    # 3. High / Brightness (Presence + Air + Centroid)
    if abs(high_gap) >= 2.3 or abs(cent_gap) >= 260:
        if high_gap < -2.0 or cent_gap < -260:
            salient.append((min(8.5, max(abs(high_gap) * 0.85, abs(cent_gap) / 220.0)), "high", "up", f"声音偏闷发暗、高频通透度和拨弦清脆感不够（高频比目标少{high_gap:.1f}dB，质心低{cent_gap:.0f}Hz）"))
        elif high_gap > 2.0 or cent_gap > 260:
            salient.append((min(8.5, max(abs(high_gap) * 0.85, abs(cent_gap) / 220.0)), "high", "down", f"高频偏亮偏刺耳、有点毛刺感（高频比目标多+{high_gap:.1f}dB，质心高+{cent_gap:.0f}Hz）"))

    # 4. Low / Bottom-End Tightness
    if abs(low_gap) >= 2.0:
        if low_gap > 0:
            salient.append((min(8.0, low_gap * 0.9), "low", "down", f"低频偏多发轰/浑浊（低频比目标多+{low_gap:.1f}dB），需要收紧低频"))
        else:
            salient.append((min(8.0, abs(low_gap) * 0.9), "low", "up", f"声音偏单薄、低频厚度不足（低频比目标少{low_gap:.1f}dB），需要增加低频厚度"))

    # 5. Mid / Presence Body
    if abs(mid_gap) >= 2.2:
        if mid_gap < 0:
            salient.append((min(7.0, abs(mid_gap) * 0.8), "mid", "up", f"中频偏虚不够扎实有咬劲（中频比目标少{mid_gap:.1f}dB），需要推中频"))
        else:
            salient.append((min(7.0, mid_gap * 0.8), "mid", "down", f"中频偏突兀/鼻音重（中频比目标多+{mid_gap:.1f}dB），中频稍微收一点"))

    # 6. Stereo / Modulation Width
    if abs(width_gap) >= 0.14:
        if width_gap < 0:
            salient.append((min(6.5, abs(width_gap) * 18.0), "width", "up", f"声场偏窄偏干瘪（立体声宽度比目标少{width_gap:.2f}），可以增加合唱/空间宽度"))
        else:
            salient.append((min(6.5, width_gap * 18.0), "width", "down", f"声场/调制晃得太宽太散（宽度比目标高+{width_gap:.2f}），需要收紧聚焦一点"))

    salient.sort(key=lambda x: x[0], reverse=True)
    top_issues = salient[:2]
    if not top_issues and phi_cur > 0.13:
        # Fallback to largest relative gap so feedback is always grounded
        cands = [
            (abs(high_gap), "high", "up" if high_gap < 0 else "down", "高频亮度微调" if high_gap < 0 else "高频稍微柔和一点"),
            (abs(low_gap), "low", "up" if low_gap < 0 else "down", "低频再厚实一点" if low_gap < 0 else "低频再收紧一点"),
            (abs(crest_gap), "gain", "up" if crest_gap > 0 else "down", "增益/饱和度再多一点" if crest_gap > 0 else "增益稍微收一点"),
        ]
        cands.sort(key=lambda x: x[0], reverse=True)
        top_issues = [cands[0]]

    expected_phys_axes = [(ax, dr) for _, ax, dr, _ in top_issues]
    # Satisfaction condition: acoustically close AND zero exclusion violation
    satisfied = (phi_cur <= 0.125) and (not must_remove_cats) and (clap_cur is None or clap_cur >= 0.91)
    if phi_cur <= 0.095 and not must_remove_cats:
        satisfied = True

    return {
        "phi": round(float(phi_cur), 4),
        "clap": round(float(clap_cur), 4) if clap_cur is not None else None,
        "satisfied": bool(satisfied),
        "band_gap_db": band_gap_db,
        "low_gap_db": low_gap,
        "mid_gap_db": mid_gap,
        "high_gap_db": high_gap,
        "crest_gap_db": crest_gap,
        "centroid_gap_hz": cent_gap,
        "tail_gap_db": tail_gap,
        "width_gap": width_gap,
        "flat_gap": flat_gap,
        "overshot_axes": overshot_axes,
        "stagnant": stagnant,
        "regressed": regressed,
        "inverted": inverted,
        "side_effect_regressed": side_effect_regressed,
        "must_remove_cats": must_remove_cats,
        "expected_phys_axes": expected_phys_axes,
        "top_hints": [h for _, _, _, h in top_issues],
        "need_topology_jump": bool(crest_gap >= 5.5 and phi_cur >= 0.25),
    }


def verify_phys_axes_obedience(
    prev_metrics: Dict[str, Any],
    cur_metrics: Dict[str, Any],
    expected_phys_axes: List[Tuple[str, str]],
    must_remove_cats: List[str],
    cur_plugins: List[str],
) -> Tuple[float, bool]:
    """
    Deterministically verifies whether the LV2 audio actually moved in the acoustic direction requested
    by the LLM-as-User on this turn. Returns (score in [-1.0, +1.0], any_inverted).
    """
    if must_remove_cats:
        for cat in must_remove_cats:
            if cat == "reverb" and any(is_reverb_plugin(p) for p in cur_plugins):
                return -0.85, True

    if not expected_phys_axes:
        return 0.0, False

    pb = [max(float(x), 1e-6) for x in prev_metrics["bands_6"]]
    cb = [max(float(x), 1e-6) for x in cur_metrics["bands_6"]]
    d_b = [10.0 * math.log10(c / p) for c, p in zip(cb, pb)]
    d_low = 0.5 * (d_b[0] + d_b[1])
    d_mid = 0.5 * (d_b[2] + d_b[3])
    d_high = 0.5 * (d_b[4] + d_b[5])
    d_crest = float(cur_metrics["crest_db"]) - float(prev_metrics["crest_db"])
    d_cent = float(cur_metrics["centroid_hz"]) - float(prev_metrics["centroid_hz"])
    d_tail = float(cur_metrics["tail_vs_body_db"]) - float(prev_metrics["tail_vs_body_db"])
    d_wid = float(cur_metrics["stereo_width"]) - float(prev_metrics["stereo_width"])

    scores: List[float] = []
    any_inv = False
    for ax, dr in expected_phys_axes:
        if ax == "low":
            delta = d_low if dr == "up" else -d_low
            s = max(-1.0, min(1.0, delta / 1.5))
        elif ax == "mid":
            delta = d_mid if dr == "up" else -d_mid
            s = max(-1.0, min(1.0, delta / 1.5))
        elif ax == "high":
            delta_db = d_high if dr == "up" else -d_high
            delta_hz = (d_cent if dr == "up" else -d_cent) / 180.0
            s = max(-1.0, min(1.0, 0.65 * (delta_db / 1.6) + 0.35 * delta_hz))
        elif ax == "gain":
            # More gain/drive => lower crest factor (more compression/clipping) & often higher centroid
            delta = (-d_crest) if dr == "up" else d_crest
            s = max(-1.0, min(1.0, delta / 1.6))
        elif ax == "tail":
            delta = d_tail if dr == "up" else -d_tail
            s = max(-1.0, min(1.0, delta / 3.0))
        elif ax == "width":
            delta = d_wid if dr == "up" else -d_wid
            s = max(-1.0, min(1.0, delta / 0.08))
        else:
            s = 0.0
        if s < -0.35:
            any_inv = True
        scores.append(s)

    return round(float(np.mean(scores)), 4), any_inv


def _fallback_chinese_feedback(gap: Dict[str, Any], turn_idx: int) -> str:
    """Zero-latency deterministic fallback if vLLM ever glitches on a single request."""
    if gap["satisfied"]:
        return "就是这个音色，非常满意！"
    parts = []
    if gap.get("overshot_axes"):
        parts.append("刚才调得有点过头了，往回收回来一点")
    elif gap.get("inverted"):
        parts.append("这次听着方向调反了，请往反方向纠正")
    elif gap.get("side_effect_regressed") or gap.get("regressed"):
        parts.append("整体听感比刚才更偏了、带出了多余副效应，稳住原底色再调整")
    elif gap.get("stagnant"):
        parts.append("刚才改动太小几乎没听出来，幅度再明显些")
    for ax, dr in gap.get("expected_phys_axes", [])[:2]:
        m = {
            ("low", "down"): "低频收紧一点别太轰",
            ("low", "up"): "低频再厚实饱满些",
            ("mid", "up"): "中频往前推一点更有咬劲",
            ("mid", "down"): "中频稍微收一点别太突兀",
            ("high", "up"): "高频再亮脆通透些",
            ("high", "down"): "高频毛刺收柔和一点",
            ("gain", "up"): "失真/过载力度再推大一点" if not gap.get("need_topology_jump") else "现在还是太干净了，加个过载或换个更凶的箱头",
            ("gain", "down"): "失真度稍微收回来点留出动态",
            ("tail", "down"): "不要混响，尾音彻底收干" if gap.get("must_remove_cats") else "混响尾音收短干爽些",
            ("tail", "up"): "加一点空间混响让尾音更自然",
            ("width", "up"): "声场再宽阔一点带点调制流动感",
            ("width", "down"): "声场收紧聚焦一点别太散",
        }
        if (ax, dr) in m:
            parts.append(m[(ax, dr)])
    if not parts:
        parts.append("离想要的质感还差一点，帮我微调得更自然贴合些")
    return "，".join(parts) + "。"


class QwenAcousticUserSim:
    """Fast, $0-cost local vLLM Qwen3.8-27B-FP8 Acoustic-Grounded User Simulator."""

    def __init__(self, url: str = QWEN_URL, model: str = QWEN_MODEL, max_workers: int = 24, timeout_s: float = 30.0):
        self.url = url
        self.model = model
        self.max_workers = max_workers
        self.timeout_s = timeout_s

    def health_check(self) -> bool:
        try:
            u = self.url.rsplit("/chat/completions", 1)[0] + "/models"
            with urllib.request.urlopen(u, timeout=5) as r:
                d = json.loads(r.read().decode("utf-8"))
                return bool(d.get("data"))
        except Exception:
            return False

    def _call_one(self, req_item: Dict[str, Any]) -> str:
        gap = req_item["gap"]
        if gap["satisfied"]:
            return "很满意，就是我想要的音色！"

        persona_name, persona_desc = req_item["persona"]
        inst_zh = "电贝斯" if "bass" in (req_item.get("instrument") or "").lower() else "电吉他"
        goal_desc = req_item.get("goal_desc", "").strip()
        prev_user_msgs = req_item.get("prev_user_msgs") or []
        turn_idx = int(req_item.get("turn_idx", 2))

        traj_flags = []
        if gap.get("overshot_axes"):
            traj_flags.append(f"注意：上一轮调过头了（越过了目标，轴={','.join(gap['overshot_axes'])}），请自然地让对方“往回收回来一点/一半”！")
        if gap.get("inverted"):
            traj_flags.append("注意：上一轮请求的声学方向实际调反了，请明确指出方向反了并要求纠正。")
        elif gap.get("side_effect_regressed") or gap.get("regressed"):
            traj_flags.append("注意：上一轮虽然未必调反，但带出了过多副效应或频段失衡导致整体离目标更远了，请提醒对方稳住原有底色并把主要偏差收回来。")
        elif gap.get("stagnant"):
            traj_flags.append("注意：上一轮改动太保守、几乎听不出变化，请催促对方给足更明显的幅度。")
        if gap.get("need_topology_jump"):
            traj_flags.append("注意：当前音色远远不够凶/不够过载，单靠拧旋钮不够，可以自然地要求“加个过载推子”或“换个高增益/更凶的箱头”。")
        if gap.get("must_remove_cats"):
            traj_flags.append("注意：目标要求干爽无混响，请明确要求把混响去掉/关掉。")

        hints_txt = "\n".join(f"- {h}" for h in gap.get("top_hints", []))
        flags_txt = ("\n".join(traj_flags) + "\n") if traj_flags else ""
        hist_txt = " / ".join(prev_user_msgs[-2:]) if prev_user_msgs else "(首轮)"

        sys_p = (
            "你正在扮演一位真实在排练室/棚里试听音色的中文乐手。AI 音色师刚刚根据你的需求生成了一版新音色，你听完后给出下一轮简短自然的中文修改反馈。\n"
            f"你的说话风格：{persona_desc}\n"
            "严格要求：\n"
            "1. 只输出你对音色师说的一句自然中文反馈（10~45字），不要加引号、不要解释、不要列编号。\n"
            "2. 严禁出现任何效果器插件英文名、参数名、dB/Hz/Crest/Phi 等技术数值！只能用乐手耳朵听到的自然语言（如低频轰、闷、毛刺、太干、失真太猛、收回来一半、去掉混响等）。\n"
            "3. 必须紧扣下面给出的【当前听感落差】，不要胡编没提到的要求；尽量不要原样重复你上一轮说过的原话。"
        )
        usr_p = (
            f"乐器：{inst_zh}\n"
            f"心里想要的终极目标风格：{goal_desc[:140]}\n"
            f"你之前说过：{hist_txt}\n"
            f"当前是第 {turn_idx} 轮试听后的听感落差（客观声学对比结果）：\n{hints_txt}\n"
            f"{flags_txt}"
            "请直接说出你这一轮给音色师的中文反馈："
        )
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": usr_p},
            ],
            "temperature": 0.75,
            "top_p": 0.9,
            "max_tokens": 96,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        try:
            rq = urllib.request.Request(
                self.url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(rq, timeout=self.timeout_s) as resp:
                d = json.loads(resp.read().decode("utf-8"))
            txt = (d["choices"][0]["message"]["content"] or "").strip()
            # Strip stray thinking tags or quotes if any
            txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
            txt = txt.strip("“”\"'「」 \n")
            txt = re.sub(r"\s+", " ", txt)
            # Zero-leakage guard: reject if leaked plugin/param names or dB/Hz numbers or empty
            if (not txt) or len(txt) < 5 or len(txt) > 90 or _LEAK_RE.search(txt) or re.search(r"\b(?:dB|Hz|Phi|Crest|CLAP)\b", txt, re.I):
                return _fallback_chinese_feedback(gap, turn_idx)
            return txt
        except Exception:
            return _fallback_chinese_feedback(gap, turn_idx)

    def generate_batch(self, req_items: List[Dict[str, Any]]) -> List[str]:
        if not req_items:
            return []
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(req_items))) as pool:
            return list(pool.map(self._call_one, req_items))


def _write_2seg_mp3(tgt_lr: np.ndarray, cur_lr: np.ndarray, sr: int, act_sec: float, out_path: Path) -> None:
    s1 = calib.loudness_norm_body_stereo(tgt_lr, sr=sr, act_sec=act_sec, target_rms_db=-18.0)
    s2 = calib.loudness_norm_body_stereo(cur_lr, sr=sr, act_sec=act_sec, target_rms_db=-18.0)
    gap = np.zeros((2, int(0.45 * sr)), dtype=np.float32)
    arr = np.concatenate([s1, gap, s2], axis=1).T
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = out_path.with_suffix(".tmp.wav")
    sf.write(str(tmp_wav), np.clip(arr, -1.0, 1.0), sr, subtype="PCM_16")
    subprocess.run(
        ["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(tmp_wav), "-codec:a", "libmp3lame", "-b:a", "192k", str(out_path)],
        stdin=subprocess.DEVNULL,
        check=True,
    )
    tmp_wav.unlink(missing_ok=True)


class AstraAudioUserSim:
    """
    Disjoint Multimodal Real-Audio User Simulator (gpt-6.3-astra) for Held-Out Evaluation ONLY.
    Listens directly to [TARGET_AUDIO] vs [PEDALM_RENDERED_AUDIO] with ZERO telemetry crutches and ZERO plugin leakage.
    """

    def __init__(self, conn_path: Path = CONN_PATH):
        self.conn = json.loads(conn_path.read_text(encoding="utf-8"))

    def respond_by_ear(
        self,
        tgt_lr: np.ndarray,
        cur_lr: np.ndarray,
        sr: int,
        act_sec: float,
        instrument: str,
        goal_desc: str,
        prev_user_msgs: List[str],
        turn_idx: int,
        cache_key: str,
    ) -> Dict[str, Any]:
        inst_zh = "电贝斯" if "bass" in (instrument or "").lower() else "电吉他"
        hist = " / ".join(prev_user_msgs[-2:]) if prev_user_msgs else "(首轮)"
        prompt = f"""你正在扮演一位真实的中文{inst_zh}乐手，正在盲听 AI 音色师刚刚帮你调出来的音色。

## 附带音频（两段均已严格等响度对齐至 -18 dBFS Active-RMS，中间间隔 0.45 秒静音）
- **Segment 1（0.0s–4.0s）**：你脑海里想要达到的【目标参考音色】
- **Segment 2（4.45s–8.45s）**：AI 音色师这一轮（第 {turn_idx} 轮）刚刚调出来的【当前音色】

## 你的目标风格意图
- 目标意图：{goal_desc}
- 你前面说过的话：{hist}

## 任务
请**完全凭耳朵对比 Segment 2 和 Segment 1**：
1. 给 Segment 2 与你目标的听感贴合度打分 `satisfaction_score`（1–10 分，0.5 步长；>=8.5 且无明显听感缺口时设为 `satisfied: true`）。
2. 如果还不满意（`satisfied: false`），用 1 句自然、口语化的中文（12–42字）告诉音色师下一轮该怎么往 Segment 1 靠拢（**严禁提及任何插件英文名或参数名，只描述你听到的低/中/高频、过载失真度、动态、混响干湿、空间宽窄或是否调过头了**）。

请仅输出一个合法 JSON 对象：
{{"satisfied": false, "satisfaction_score": 7.0, "user_followup": "低频还是有点轰，收紧一点，过载颗粒再多给一些，其他别动。"}}"""

        with tempfile.TemporaryDirectory() as td:
            mp3 = Path(td) / "u.mp3"
            _write_2seg_mp3(tgt_lr, cur_lr, sr, act_sec, mp3)
            b64 = base64.b64encode(mp3.read_bytes()).decode("ascii")

        url = self.conn["url"].rstrip("/") + "/v1/responses"
        key = self.conn["key"]
        payload = {
            "model": ASTRA_MODEL,
            "prompt_cache_key": cache_key,
            "input": [{
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {"type": "input_audio", "audio_url": f"data:audio/mpeg;base64,{b64}"},
                ],
            }],
            "max_output_tokens": 350,
        }
        for attempt in range(28):
            payload["prompt_cache_key"] = f"{cache_key}_try{attempt}_{random.randint(1000,9999)}"
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "curl/8.0"},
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
                m = re.search(r"\{.*\}", text, flags=re.S)
                if m:
                    obj = json.loads(m.group(0))
                    fb = str(obj.get("user_followup") or "").strip()
                    fb = _LEAK_RE.sub("效果器", fb)
                    return {
                        "satisfied": bool(obj.get("satisfied", False)),
                        "satisfaction_score": float(obj.get("satisfaction_score", 5.0)),
                        "user_followup": fb or "离目标还差一点，帮我微调得更接近一些。",
                    }
                if attempt < 27:
                    time.sleep(0.8)
                    continue
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", errors="replace")[:260]
                if e.code == 400 and "Audio input is not supported" in body and attempt < 27:
                    time.sleep(0.6)
                    continue
                if e.code in (429, 500, 502, 503, 504) and attempt < 27:
                    time.sleep(min(20.0, 1.5 * (1.4 ** min(attempt, 6))))
                    continue
                raise RuntimeError(f"Astra User HTTP {e.code}: {body}")
            except Exception:
                if attempt < 27:
                    time.sleep(min(12.0, 1.2 * (attempt + 1)))
                    continue
                raise
        raise RuntimeError("AstraAudioUserSim failed after 28 attempts")
