"""Psychoacoustic Behavioral Card v2.0 compression (Card-Psycho v2).

Compresses raw 2-Pass calibrated DSP measurements (`raw/*.json`) into a 10-axis
psychoacoustic behavioral card with clean L0 / L1 / L2 / L3 layering:
  - L0 (optional, droppable for Hammer Stage 3): verified functional slot + compact preset role
  - L1 (100% acoustically grounded): character tags, topology hints, default-bypass/flat warnings
  - L2 (active-point verified Line-DSL): knob symbols, ranges, defaults, primary psychoacoustic axes,
    directions, intensities, side effects, breakpoints, and Pass-2 prerequisite conditions
  - L3 (offline): 10D psychoacoustic latent vector `default_psycho` + raw fingerprint (+ CLAP prototype)
"""
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common import GROUP_ZH, SLOT_ZH

# 10 psychoacoustic latent axes: (JND scale, zh_name, up_adj, down_adj)
AXES = {
    "saturation":      (1.0, "饱和/过载",     "饱和",   "干净"),
    "brightness":      (1.0, "明亮度",        "明亮",   "暗柔"),
    "low_weight":      (1.0, "低频厚度",      "厚重",   "紧薄"),
    "mid_presence":    (1.0, "中频咬劲",      "靠前",   "凹陷"),
    "compression":     (1.0, "动态压实",      "压实",   "开放"),
    "transient_punch": (1.0, "起音/释放动态", "冲/慢",  "平/快"),
    "space_wet":       (1.0, "空间湿润度",    "湿润",   "干爽"),
    "tail_length":     (1.0, "尾音/回声长度", "长",     "短"),
    "tail_tone":       (1.0, "尾音明亮度",    "亮脆",   "暗暖"),
    "mod_width":       (1.0, "调制/声场宽度", "宽晃",   "稳窄"),
    "mod_rate":        (1.0, "调制速度",      "快",     "慢"),
}


def _fmt(v: float) -> str:
    if abs(v) >= 100:
        return f"{v:.0f}"
    if abs(v) >= 10:
        return f"{v:.1f}".rstrip("0").rstrip(".")
    if abs(v) < 1e-3 and abs(v) > 0:
        return f"{v:.5f}".rstrip("0").rstrip(".")
    return f"{v:.2f}".rstrip("0").rstrip(".") if abs(v) > 1e-6 else "0"


def psycho_vec(m: Dict[str, Any]) -> Dict[str, float]:
    """Map one ProbeSet.measure dict `m` into the psychoacoustic latent space z (in ~JND units)."""
    r = m["resp_db"]
    # Anchor Bass/Treble EQ tilt at the neutral midrange pivot (500Hz-1kHz) so boosting treble
    # never shifts the broadband reference and fakes a low-frequency cut!
    ref = 0.5 * (r[3] + r[4])
    hi = 0.60 * r[6] + 0.40 * r[7] - ref
    lo = 0.25 * r[0] + 0.45 * r[1] + 0.30 * r[2] - ref
    mid = (0.30 * r[3] + 0.45 * r[4] + 0.25 * r[5]) - 0.50 * (r[1] + r[6])
    thd12 = float(m["thd_pct"]["-12"])
    thd24 = float(m["thd_pct"]["-24"])
    thd36 = float(m["thd_pct"].get("-36", 0.0))
    thd_eff = max(thd12, 0.7 * thd24)
    crest = float(m["di"]["crest_db"])
    cent = max(float(m["di"]["centroid_hz"]), 60.0)
    b6 = m["di"]["bands_6"]
    tail = float(np.clip(m["tail_db"], -55.0, 10.0))
    rt60 = float(m["rt60_s"] or 0.0) if tail > -36.0 else 0.0
    echo = float(m["echo_ms"] or 0.0) if (m.get("echo_ms") and m["echo_ms"] > 80.0 and m.get("echo_strength", 0.0) > 0.45 and tail > -36.0) else 0.0

    # Smooth physical gate suppressing nonlinear distortion self-noise/hiss masquerading as reverb tail
    # (real reverbs, delays, cab rooms, and amp spring reverbs have a linear wet tail with thd_eff < 3%)
    clean_tail = 1.0 / (1.0 + (max(0.0, thd_eff - 4.0) / 7.0) ** 2)

    # 1) saturation: multi-level harmonic distortion (-36/-24/-12 dBFS so high-gain pedals don't saturate at -12 alone!)
    sat = 2.0 * math.log1p(thd36 / 0.8) + 2.2 * math.log1p(thd24 / 1.0) + 1.8 * math.log1p(thd12 / 1.5)
    # 2) brightness: perceptual centroid + 4k/8k HF tilt + HF DI share (symmetric with low_weight!)
    bright = 2.8 * math.log2(cent / 500.0) + 0.55 * float(np.clip(hi, -30, 24)) + 4.5 * (b6[4] + b6[5])
    # 3) low weight: low-band EQ tilt (63/125/250Hz vs midrange pivot) + LF DI share
    low_w = 0.55 * float(np.clip(lo, -24, 24)) + 4.5 * (b6[0] + b6[1])
    # 4) mid presence: 500-2k bump vs 125/4k + DI high-mid bite
    mid_p = 0.72 * float(np.clip(mid, -24, 24)) + 4.5 * b6[3]
    # 5) compression: clean dynamic gain reduction (smoothly discounted under heavy harmonic clipping!)
    clean_comp = 1.0 / (1.0 + (thd_eff / 6.0) ** 2)
    slope = float(m["comp_slope"])
    dyn_gr = float(m.get("dyn_gr_db", 0.0))
    gr_comp = max(0.0, -dyn_gr) / 1.6
    comp = clean_comp * (max(0.0, (1.0 - slope) * 6.5) + gr_comp) + max(0.0, (14.0 - crest) * 0.18)
    # 6) transient_punch / envelope timing: ONLY for non-tail devices (never hijack reverb/delay decay!)
    has_real_tail = (tail > -34.0) and (clean_tail > 0.4)
    atk_ov = float(m.get("dyn_attack_overshoot_db", 0.0)) if not has_real_tail else 0.0
    rel_ms = float(m.get("dyn_release_ms", 0.0)) if not has_real_tail else 0.0
    rel_term = 0.95 * math.log1p(rel_ms / 25.0) if rel_ms >= 5.0 else 0.0
    tpunch = (0.28 * float(np.clip(atk_ov, -12.0, 20.0)) + rel_term) if not has_real_tail else 0.0
    # 7) space wet (floored at -40 dB so -55 -> -42 dB noise floor drift never triggers space_wet)
    space = clean_tail * max(0.0, (tail + 40.0) / 2.4)
    # 8) tail / echo length
    tlen = clean_tail * ((3.5 * math.log1p(rt60 * 2.0) if rt60 > 0.15 else 0.0) + (3.2 * math.log1p(echo / 150.0) if echo > 0 else 0.0))
    # 9) tail tone (damping / HF balance of wet tail; None when no genuine acoustic tail to prevent 0->9.09 threshold cliffs!)
    tb = m.get("tail_bright_db")
    ttone = (float(np.clip(tb, -35.0, 15.0)) / 3.0) if (tb is not None and has_real_tail and (rt60 >= 0.20 or echo > 0)) else None
    # 10) modulation & stereo width (combines sustained AM/FM/width + tail width + DI stereo width)
    am = float(min(m["am_depth_db"], 25.0))
    fm = float(min(m["fm_cents"], 80.0))
    wd = float(min(max(m["width"], float(m.get("tail_width", 0.0)), float(m["di"].get("stereo_width", 0.0))), 1.2))
    modw = am / 2.5 + fm / 7.5 + wd * 3.5
    # 11) modulation rate (log Hz when periodic modulation is clearly present)
    am_ok = am >= 1.2 and float(m.get("am_periodicity", 10.0)) >= 6.0 and float(m.get("am_rate_hz", 0.0)) > 0.1
    fm_ok = fm >= 2.5 and float(m.get("fm_rate_hz", 0.0)) > 0.1
    mrate_hz = float(m["am_rate_hz"]) if am_ok else (float(m["fm_rate_hz"]) if fm_ok else 0.0)
    mrate = 1.9 * math.log(max(mrate_hz, 0.1) / 0.1) if mrate_hz > 0.1 else 0.0

    return {
        "saturation": round(sat, 3),
        "brightness": round(bright, 3),
        "low_weight": round(low_w, 3),
        "mid_presence": round(mid_p, 3),
        "compression": round(comp, 3),
        "transient_punch": round(tpunch, 3),
        "space_wet": round(space, 3),
        "tail_length": round(tlen, 3),
        "tail_tone": round(ttone, 3) if ttone is not None else 0.0,
        "mod_width": round(modw, 3),
        "mod_rate": round(mrate, 3),
        "level": round(float(m["di"]["rms_db"]), 2),
        "_tail_tone_valid": ttone is not None,
        "_resp_med": round(float(np.median(r)), 2),
        "_thd12": thd12,
        "_thd24": thd24,
        "_thd_eff": thd_eff,
        "_rt60": rt60,
        "_echo": echo,
        "_atk_ov": atk_ov,
        "_rel_ms": rel_ms,
        "_mrate_hz": mrate_hz,
        "_gated": bool(m.get("gated", False)),
    }


def _intensity(span: float) -> str:
    if span < 2.2:
        return "弱"
    if span < 5.5:
        return "中"
    return "强"


def _sat_regime(thd12: float) -> str:
    if thd12 < 2.0:
        return "清音"
    if thd12 < 7.0:
        return "临界微破"
    if thd12 < 18.0:
        return "过载"
    return "高增益饱和"


def _analyze_knob(
    k_raw: Dict[str, Any],
    card_knob: Dict[str, Any],
    def_pv: Dict[str, float],
    *,
    slot: str = "",
    requires_enable_sym: Optional[str] = None,
) -> Dict[str, Any]:
    p = k_raw["param"]
    rows = k_raw["rows"]
    cond_note = k_raw.get("cond_note")
    probe_pass = int(k_raw.get("probe_pass", 1))
    # Suppress default-enabled bypass/enable toggles (only keep when requires_enable demands turning it ON!)
    if p["symbol"].lower() in ("lv2_enabled", "bypass", "enabled", "enable", "active") and p["symbol"] != requires_enable_sym:
        return {
            "symbol": p["symbol"],
            "audible": False,
            "hidden_bypass": True,
            "only_level": False,
            "primary_axis": None,
            "span": 0.0,
            "direction": 0,
            "probe_pass": probe_pass,
            "cond_note": cond_note,
            "summary": "默认已启用的旁通开关（隐藏）",
        }
    if not rows:
        return {"symbol": p["symbol"], "audible": False, "probe_pass": probe_pass, "cond_note": cond_note, "summary": "无可用测量档位"}

    pts = [(r["value"], psycho_vec(r["m"]), r["m"]) for r in rows]
    max_rms = max(pv["level"] for _, pv, _ in pts)

    def _is_sil(pv):
        return (pv["level"] < -50.0 and pv["level"] < max_rms - 20.0) or (pv.get("_resp_med", 0.0) <= -80.0)

    active_pts = [(v, pv, m) for v, pv, m in pts if not _is_sil(pv)]
    silent_vals = [v for v, pv, _ in pts if _is_sil(pv)]
    lv_span = max(pv["level"] for _, pv, _ in pts) - min(pv["level"] for _, pv, _ in pts)

    # Special case: noise gate threshold sweeping from open to fully gated (several silent positions!)
    gated_flags = [pv["_gated"] for _, pv, _ in pts]
    if any(gated_flags) and not all(gated_flags) and len(active_pts) >= 2:
        pass  # normal path handles gating well

    if len(active_pts) < 2:
        d = 1 if pts[-1][1]["level"] > pts[0][1]["level"] else -1
        c_s = f"，{cond_note}" if cond_note else ""
        return {
            "symbol": p["symbol"],
            "audible": lv_span >= 1.5,
            "only_level": True,
            "primary_axis": "level",
            "span": round(lv_span / 2.0, 2),
            "direction": d,
            "silent_vals": silent_vals,
            "probe_pass": probe_pass,
            "cond_note": cond_note,
            "summary": f"仅音量{'↑' if d > 0 else '↓'}（{_fmt(silent_vals[0])}附近静音{c_s}）" if silent_vals else f"仅音量{c_s}",
        }

    # Score all psychoacoustic axes across active (non-silent) positions
    spans: Dict[str, float] = {}
    for ax in AXES:
        if ax == "tail_tone":
            ys = [pv[ax] for _, pv, _ in active_pts if pv.get("_tail_tone_valid")]
            spans[ax] = (max(ys) - min(ys)) if len(ys) == len(active_pts) and len(ys) >= 2 else 0.0
        else:
            ys = [pv[ax] for _, pv, _ in active_pts]
            spans[ax] = max(ys) - min(ys)

    # Pure-physics disambiguation:
    # 1) When steady-state compression is strong (>=2.5 JND, e.g. threshold/ratio), transient overshoot is a side-effect, not primary!
    if spans["compression"] >= 2.5 and spans["transient_punch"] > 0:
        spans["transient_punch"] *= 0.45
    # 2) Mod rate is only a true primary axis if at least 2 positions have active periodic modulation at genuinely different rates
    nz_rates = [pv["_mrate_hz"] for _, pv, _ in active_pts if pv["_mrate_hz"] > 0.1]
    if len(nz_rates) < 2 or (max(nz_rates) / max(min(nz_rates), 0.1) < 1.6):
        spans["mod_rate"] *= 0.35
    elif spans["mod_width"] > 1.2 * spans["mod_rate"]:
        # Depth/mix knobs shift mod_width strongly even when rate readout jitters slightly
        spans["mod_rate"] *= 0.65
    # 3) Clean-to-distorted regime crossing: when a gain knob crosses from linear (<6% THD) to heavy clipping (>=15% THD),
    #    the newly generated upper harmonics are caused by saturation, not passive EQ brightness!
    min_t24 = min(pv["_thd24"] for _, pv, _ in active_pts)
    max_t24 = max(pv["_thd24"] for _, pv, _ in active_pts)
    if spans["saturation"] >= 6.0 and min_t24 < 6.0 and max_t24 >= 15.0:
        spans["saturation"] *= 1.40
    # 4) Suppress nonlinear distortion / resonant filter self-ringing tails on non-spatial slots
    max_teff = max(pv["_thd_eff"] for _, pv, _ in active_pts)
    if slot == "eq_filter":
        spans["space_wet"] = 0.0
        spans["tail_length"] = 0.0
    elif slot not in ("reverb", "delay", "mod_pitch") and max_teff >= 10.0 and spans["saturation"] >= 2.0:
        spans["space_wet"] *= 0.15
        spans["tail_length"] *= 0.15

    # Gate-state switching detection (e.g. abGate threshold / gaterange)
    gate_flip = any(gated_flags) != all(gated_flags)
    if gate_flip and spans["compression"] < 1.2 and spans["transient_punch"] < 1.8:
        spans["transient_punch"] = max(spans["transient_punch"], 3.5)

    # Prefer specific attack/release/hold semantic phrasing ONLY when steady compression isn't the dominant mover
    sl = p["symbol"].lower()
    nl = p["name"].lower()
    is_atk_knob = sl in ("attack", "att") or "attack" in nl
    is_rel_knob = sl in ("release", "rel", "hold") or "release" in nl
    if (is_atk_knob or is_rel_knob) and spans["transient_punch"] >= 0.8 and spans["compression"] < 2.5:
        spans["transient_punch"] = max(spans["transient_punch"] * 1.6, 1.5)

    # Avoid double-counting compression on pure distortion knobs unless comp is genuinely dominant
    ranked = sorted(((ax, sp) for ax, sp in spans.items() if sp >= 1.0), key=lambda x: -x[1])
    if not ranked:
        if lv_span >= 1.5:
            d = 1 if pts[-1][1]["level"] > pts[0][1]["level"] else -1
            extra_parts = []
            if silent_vals:
                extra_parts.append(f"{_fmt(silent_vals[0])}附近静音")
            if cond_note:
                extra_parts.append(cond_note)
            extra = "，" + "，".join(extra_parts) if extra_parts else ""
            return {
                "symbol": p["symbol"],
                "audible": True,
                "only_level": True,
                "primary_axis": "level",
                "span": round(lv_span / 2.0, 2),
                "direction": d,
                "silent_vals": silent_vals,
                "probe_pass": probe_pass,
                "cond_note": cond_note,
                "summary": f"仅音量{'↑' if d > 0 else '↓'}（{_intensity(lv_span / 3.0)}{extra}）",
            }
        return {
            "symbol": p["symbol"],
            "audible": False,
            "only_level": False,
            "primary_axis": None,
            "span": 0.0,
            "probe_pass": probe_pass,
            "cond_note": cond_note,
            "summary": "基本无听感变化",
        }

    prim_ax, prim_span = ranked[0]
    xs = [v for v, _, _ in active_pts]
    ys = [pv[prim_ax] for _, pv, _ in active_pts]
    net = ys[-1] - ys[0]
    tot_var = sum(abs(ys[i + 1] - ys[i]) for i in range(len(ys) - 1)) + 1e-9
    mono = abs(net) / tot_var >= 0.78
    direction = int(np.sign(net)) if mono else 0

    # Custom crisp labels for attack / release / gate knobs so the LLM never confuses transient_punch
    ax_label = AXES[prim_ax][1]
    up_adj, dn_adj = AXES[prim_ax][2], AXES[prim_ax][3]
    if prim_ax == "transient_punch":
        atk_span = max(pv["_atk_ov"] for _, pv, _ in active_pts) - min(pv["_atk_ov"] for _, pv, _ in active_pts)
        rel_vals = [pv["_rel_ms"] for _, pv, _ in active_pts if pv["_rel_ms"] > 0]
        rel_span = (max(rel_vals) - min(rel_vals)) if len(rel_vals) >= 2 else 0.0
        if gate_flip and not (is_atk_knob or is_rel_knob):
            ax_label, up_adj, dn_adj = "门限截断", "截断更狠", "开放直通"
            # Higher threshold => more gating; compute monotonic direction from gated_flags + level drop
            g_num = [1.0 if pv["_gated"] else 0.0 for _, pv, _ in active_pts]
            net = g_num[-1] - g_num[0]
            direction = int(np.sign(net)) if abs(net) > 0 else direction
        elif is_atk_knob or (atk_span >= 2.0 and atk_span * 15 >= rel_span):
            ax_label, up_adj, dn_adj = "起音瞬态保留", "保留拨弦冲击", "压平起音"
            ys_atk = [pv["_atk_ov"] for _, pv, _ in active_pts]
            net = ys_atk[-1] - ys_atk[0]
            tot_v2 = sum(abs(ys_atk[i + 1] - ys_atk[i]) for i in range(len(ys_atk) - 1)) + 1e-9
            mono = abs(net) / tot_v2 >= 0.75
            direction = int(np.sign(net)) if mono else 0
            ys = ys_atk
        elif is_rel_knob or rel_span >= 15.0:
            ax_label, up_adj, dn_adj = "释放恢复时间", "恢复更慢/稳延音", "释放更快"
            ys_rel = [pv["_rel_ms"] for _, pv, _ in active_pts]
            net = ys_rel[-1] - ys_rel[0]
            tot_v2 = sum(abs(ys_rel[i + 1] - ys_rel[i]) for i in range(len(ys_rel) - 1)) + 1e-9
            mono = abs(net) / tot_v2 >= 0.75
            direction = int(np.sign(net)) if mono else 0
            ys = ys_rel

    # Shape & breakpoint description in knob units
    if p.get("is_toggled") or len(xs) == 2:
        if p["symbol"].lower() in ("bypass", "enabled", "enable", "lv2_enabled", "active"):
            on_hi = abs(ys[-1]) > abs(ys[0]) or active_pts[-1][1]["saturation"] > active_pts[0][1]["saturation"]
            shape_txt = f"{_fmt(xs[0])}直通，{_fmt(xs[-1])}启用" if on_hi else f"{_fmt(xs[0])}启用，{_fmt(xs[-1])}直通"
        else:
            shape_txt = f"{_fmt(xs[0])}→{_fmt(xs[-1])}切换（更{up_adj if net > 0 else dn_adj}）"
    elif not mono:
        pk_i = int(np.argmax(ys))
        mn_i = int(np.argmin(ys))
        shape_txt = f"非单调：{_fmt(xs[pk_i])}附近最{up_adj}，{_fmt(xs[mn_i])}附近最{dn_adj}"
    else:
        diffs = [abs(ys[i + 1] - ys[i]) for i in range(len(ys) - 1)]
        tot_d = sum(diffs) + 1e-9
        mid_i = len(diffs) // 2
        front = sum(diffs[:mid_i]) / tot_d
        back = sum(diffs[mid_i:]) / tot_d
        if front > 0.75:
            shape_txt = f"主要在{_fmt(xs[0])}–{_fmt(xs[mid_i])}变化陡，{_fmt(xs[mid_i])}以上趋缓"
        elif back > 0.75:
            shape_txt = f"{_fmt(xs[mid_i])}以下变化弱，{_fmt(xs[mid_i])}–{_fmt(xs[-1])}才明显起效"
        else:
            shape_txt = "全程较线性"
        if direction < 0:
            shape_txt = f"反向（越小越{up_adj}），" + shape_txt

    # Concrete semantic regime anchors
    regime_txt = ""
    if prim_ax == "saturation" and len(active_pts) >= 3:
        regs = [_sat_regime(pv["_thd12"]) for _, pv, _ in active_pts]
        segs = []
        s_i = 0
        for i in range(1, len(regs) + 1):
            if i == len(regs) or regs[i] != regs[s_i]:
                a, b = _fmt(xs[s_i]), _fmt(xs[i - 1])
                segs.append(f"{a}–{b}{regs[s_i]}" if a != b else f"{a}附近{regs[s_i]}")
                s_i = i
        if len(segs) >= 2:
            regime_txt = "，".join(segs)
    elif prim_ax == "tail_length" and len(active_pts) >= 2:
        echos = [pv["_echo"] for _, pv, _ in active_pts if pv["_echo"] > 0]
        rt60s = [pv["_rt60"] for _, pv, _ in active_pts if pv["_rt60"] > 0.15]
        if len(echos) >= 2 and (max(echos) - min(echos) > 25.0):
            regime_txt = f"回声约{min(echos):.0f}–{max(echos):.0f}ms"
        elif len(rt60s) >= 2 and (max(rt60s) - min(rt60s) > 0.25):
            regime_txt = f"尾音RT60约{min(rt60s):.1f}–{max(rt60s):.1f}s"
    elif prim_ax == "mod_rate":
        rates = [pv["_mrate_hz"] for _, pv, _ in active_pts if pv["_mrate_hz"] > 0.1]
        if len(rates) >= 2 and (max(rates) - min(rates) > 0.2):
            regime_txt = f"约{min(rates):.1f}–{max(rates):.1f}Hz"
    elif prim_ax == "transient_punch" and ax_label == "释放恢复时间":
        rels = [pv["_rel_ms"] for _, pv, _ in active_pts if pv["_rel_ms"] > 0]
        if len(rels) >= 2 and (max(rels) - min(rels) > 10.0):
            regime_txt = f"恢复约{min(rels):.0f}–{max(rels):.0f}ms"

    # Side effects
    sides = []
    for ax2, sp2 in ranked[1:3]:
        if sp2 >= 1.8 and not (prim_ax == "saturation" and ax2 == "compression" and sp2 < 3.5):
            if prim_ax == "compression" and ax2 == "transient_punch" and sp2 < 3.0:
                continue
            y2 = [pv[ax2] for _, pv, _ in active_pts]
            d2 = 1 if y2[-1] >= y2[0] else -1
            sides.append(f"{AXES[ax2][1]}{'↑' if d2 > 0 else '↓'}")
    if lv_span >= 6.0 and prim_ax != "level":
        d_lv = 1 if pts[-1][1]["level"] > pts[0][1]["level"] else -1
        sides.append(f"音量{'↑' if d_lv > 0 else '↓'}")
    if silent_vals:
        sides.append(f"{_fmt(silent_vals[0])}附近静音")
    it = card_knob.get("interaction")
    if it and abs(it["ratio"] - 1.0) > 0.3:
        sides.append("高增益下作用" + ("减弱" if it["ratio"] < 1.0 else "增强"))

    arrow = "↑" if direction > 0 else ("↓" if direction < 0 else "↕")
    qual = [_intensity(prim_span)]
    if cond_note:
        qual.append(cond_note)
    if sides:
        qual.append("附带" + "/".join(sides))
    head_eff = f"{ax_label}{arrow}（{'，'.join(qual)}）"
    tail_parts = [t for t in (regime_txt, shape_txt) if t]
    return {
        "symbol": p["symbol"],
        "audible": True,
        "only_level": False,
        "primary_axis": prim_ax,
        "axis_label": ax_label,
        "span": round(prim_span, 2),
        "direction": direction,
        "side_effects": sides,
        "silent_vals": silent_vals,
        "regime": regime_txt,
        "shape": shape_txt,
        "probe_pass": probe_pass,
        "cond_note": cond_note,
        "summary": f"{head_eff} | {'；'.join(tail_parts)}",
        "active_pts": [(v, round(float(y), 3)) for (v, _, _), y in zip(active_pts, ys)],
    }


def infer_slot(card: Dict[str, Any], k_profiles: List[Dict[str, Any]]) -> str:
    """Infer fine-grained functional slot from preset_role, group, and measured acoustics."""
    nm = card["name"].lower()
    grp = card["group"]
    s = card["static"]
    if card.get("preset_role") == "cab_sim" or "cab" in nm:
        return "cab"
    if grp == "amp_cab_sim":
        return "amp"
    if grp == "stompbox_drive":
        return "drive"
    if grp == "dynamics_eq_filter":
        if "gate" in nm or s.get("gated"):
            return "gate"
        if "comp" in nm or any(k.get("primary_axis") == "compression" for k in k_profiles if k.get("audible")):
            return "comp"
        return "eq_filter"
    if grp == "ambient_mod_fx":
        if any(w in nm for w in ("chorus", "flanger", "phaser", "tremolo", "vibe", "whammy", "capo", "drop", "octav", "detune", "harmoniz", "doubler", "pan", "wider", "paranoia", "slowgear")):
            return "mod_pitch"
        if any(w in nm for w in ("delay", "echo", "modulay", "scape", "reflector", "avocado", "floaty")) or s.get("echo_ms"):
            return "delay"
        if any(w in nm for w in ("reverb", "verb", "plate", "room", "hall", "dragonfly", "freaktail")) or (s.get("rt60_s") or 0) > 0.35:
            return "reverb"
        return "mod_pitch"
    return "amp"


def build_psycho_profile(raw: Dict[str, Any], card: Dict[str, Any]) -> Dict[str, Any]:
    """Compute a complete Card-Psycho v2 profile from 2-Pass raw measurements + card metadata."""
    m_def = raw["default"]["m"]
    pv_def = psycho_vec(m_def)
    s = card["static"]
    pct = card.get("percentile_in_group") or {}

    # 1) Per-knob behavioral summaries (infer slot from card first so non-spatial self-ringing guard is exact)
    ck_map = {k["symbol"]: k for k in card["knobs"]}
    req_en_sym = (s.get("requires_enable") or {}).get("symbol")
    prelim_slot = infer_slot(card, [])
    k_profiles = []
    for kr in raw["knobs"]:
        sym = kr["param"]["symbol"]
        kp = _analyze_knob(kr, ck_map.get(sym, {}), pv_def, slot=prelim_slot, requires_enable_sym=req_en_sym)
        ck = ck_map.get(sym, {})
        kp.update({
            "min": kr["param"]["min"],
            "max": kr["param"]["max"],
            "default": kr["param"]["default"],
            "type": ck.get("type", "lin"),
            "unsafe_values": ck.get("unsafe_values"),
        })
        k_profiles.append(kp)

    slot = infer_slot(card, k_profiles)

    # 2) L1 Character tags (grounded in calibrated -26 dBFS DI + group percentiles)
    tags = []
    if s.get("requires_enable"):
        re_info = s["requires_enable"]
        tags.append(f"默认旁通(必须设{re_info['symbol']}={_fmt(re_info['active_value'])}才起效)")

    thd12 = m_def["thd_pct"]["-12"]
    thd24 = m_def["thd_pct"]["-24"]
    if thd12 < 1.5 and thd24 < 1.5:
        tags.append("清音/线性底色")
    elif thd12 < 7.0:
        tags.append("临界微破/轻饱和")
    elif thd12 < 18.0:
        tags.append("中等过载")
    else:
        tags.append("浓烈高增益/法兹饱和")

    br = pct.get("亮度")
    if br is not None:
        if br >= 70:
            tags.append("偏亮有穿透")
        elif br <= 30:
            tags.append("偏暗暖厚")
        else:
            tags.append("明暗均衡")
    lo = pct.get("低频量")
    if lo is not None:
        if lo >= 75:
            tags.append("低频厚实")
        elif lo <= 25:
            tags.append("低频偏紧收")
    if s["comp_slope"] < 0.75 or s.get("dyn_gr_db", 0.0) < -3.0:
        tags.append("动态压实")
    elif s["comp_slope"] > 1.15:
        tags.append("动态开放/低电平收敛")
    if s["gated"]:
        tags.append("带门限截断")
    if s["has_tail"]:
        if s.get("echo_ms"):
            tags.append(f"带回声(默约{s['echo_ms']:.0f}ms)")
        elif s.get("rt60_s"):
            ln = "短空间" if s["rt60_s"] < 1.0 else ("中混响" if s["rt60_s"] < 2.5 else "长混响")
            tags.append(f"{ln}(RT60约{s['rt60_s']:.1f}s)")
        else:
            tags.append("带空间尾音")
    if s["modulation"]:
        tags.append("带周期调制")
    if s["width"] > 0.15:
        tags.append("立体声偏宽")
    if s.get("no_effect_default"):
        if slot == "comp":
            tags.append("默认直通(需调低阈值且设ratio>1才压缩)")
        elif slot == "gate":
            tags.append("默认直通(需提高threshold才触发门限)")
        elif slot == "eq_filter":
            tags.append("默认平直(需调频段gain≠0或开启开关才起效)")
        else:
            tags.append("默认直通(需调高湿声/深度参数才起效)")

    topo = []
    if slot == "cab":
        topo.append("独立箱体模拟，通常接在箱头/前级之后滤除高频毛刺")
    elif s.get("builtin_cab_like"):
        topo.append("自带箱体高频滚降，后面通常不再接箱体")
    elif s.get("hf_rolloff_steep"):
        topo.append("高频滚降较明显")
    if s["has_tail"] or slot in ("reverb", "delay"):
        topo.append("通常放在失真/箱头之后以保持尾音清晰")
    elif slot in ("comp", "gate"):
        topo.append("常放在信号链前端控制动态或压底噪")
    elif s["nonlinear"]:
        topo.append("非线性单元，前级电平越高越容易推饱和")

    return {
        "card_version": "psycho-v2.0",
        "device_id": card["device_id"],
        "base_uri": card.get("base_uri", card["device_id"]),
        "name": card["name"],
        "group": card["group"],
        "slot": slot,
        "l0_desc": card.get("l0_desc", ""),
        "core_knobs": card.get("core_knobs") or [],
        "requires_enable": s.get("requires_enable"),
        "io": card["io"],
        "character_tags": tags,
        "topology_hints": topo,
        "default_psycho": pv_def,
        "knobs": k_profiles,
        "analogs": card.get("analogs", []),
    }


def _compact_summary(s: str) -> str:
    """Lossless compact compression of knob summary for multi-card GearRAG prompt budgets."""
    s = s.replace("；全程较线性", "").replace(" | 全程较线性", "").replace("，全程较线性", "")
    s = s.replace("低于信号电平", "调低").replace("偏离中位", "偏离默认").replace("在有效频段", "有效")
    return s


def render_line_dsl_card(
    profile: Dict[str, Any],
    alias: Optional[str] = None,
    param_alias: Optional[Dict[str, str]] = None,
    include_l0: bool = True,
    include_analog: bool = False,
    analog_alias: Optional[Dict[str, str]] = None,
    max_knobs: int = 10,
    compact: bool = False,
) -> str:
    """Render Card-Psycho v2 in Line-DSL call-signature style (1-to-1 with SP-DSL output).
    `include_l0=False` cleanly drops L0 prior tags (used for Stage 3 Hammer ablation).
    `compact=True` strips low-information boilerplate ('全程较线性') for tight GearRAG budgets."""
    pa = param_alias or {}
    name = alias or profile["name"]
    ch = "单声道" if profile["io"]["out"] == 1 else f"{profile['io']['in']}->{profile['io']['out']}立体声"
    slot_label = SLOT_ZH.get(profile.get("slot", ""), GROUP_ZH.get(profile["group"], profile["group"]))

    hdr_parts = [slot_label if include_l0 else GROUP_ZH.get(profile["group"], profile["group"]), ch]
    if include_l0 and profile.get("l0_desc"):
        hdr_parts.append(profile["l0_desc"])
    if profile["topology_hints"] and not compact:
        hdr_parts.append(profile["topology_hints"][0])
    elif profile["topology_hints"] and compact:
        # Keep only critical topology constraints in compact mode
        th = profile["topology_hints"][0]
        if any(k in th for k in ("独立箱体", "自带箱体", "失真/箱头之后", "前端")):
            hdr_parts.append(th.split("，")[0])

    lines = [f"# [{' | '.join(hdr_parts)}]", "# 性格: " + "、".join(profile["character_tags"])]
    if include_analog and profile.get("analogs"):
        aa = analog_alias or {}
        good = [a for a in profile["analogs"] if a["dist"] < 0.9]
        if good:
            lines[-1] += " | 相近: " + "、".join(aa.get(a["name"], a["name"]) for a in good)

    req_en_sym = (profile.get("requires_enable") or {}).get("symbol")
    core_set = {s.lower() for s in (profile.get("core_knobs") or [])}
    eff_max = min(max_knobs, 8) if compact else max_knobs

    active, omit = [], []
    for k in profile["knobs"]:
        if k["audible"] or k["symbol"] == req_en_sym:
            active.append(k)
        else:
            omit.append(k)

    # Sort priority: (0) requires_enable, (1) core_knobs (when plugin has >eff_max), (2) psychoacoustic > level-only, (3) span desc
    use_core_boost = len(active) > eff_max and bool(core_set)
    active.sort(
        key=lambda k: (
            0 if k["symbol"] == req_en_sym else 1,
            0 if (use_core_boost and k["symbol"].lower() in core_set) else 1,
            1 if k.get("only_level", False) else 0,
            -k.get("span", 0.0),
        )
    )
    shown = active[:eff_max]
    omit = active[eff_max:] + omit

    lines.append(f"{name}(")
    for k in shown:
        nm = pa.get(k["symbol"], k["symbol"])
        rng_s = "开关" if k["type"] == "toggle" else f"{_fmt(k['min'])}..{_fmt(k['max'])}"
        u = f" 禁:{','.join(_fmt(x) for x in k['unsafe_values'])}" if k.get("unsafe_values") else ""
        lhs = f"  {nm}={_fmt(k['default'])},"
        summ = _compact_summary(k["summary"]) if compact else k["summary"]
        lines.append(f"{lhs:<18s} # [{rng_s}{u}] {summ}")
    if omit:
        cap = 6 if compact else 10
        omit_s = ", ".join(f"{pa.get(k['symbol'], k['symbol'])}={_fmt(k['default'])}" for k in omit[:cap])
        if len(omit) > cap:
            omit_s += f" 等{len(omit)}项"
        lines.append(f"  # 其余可省略参数: {omit_s}")
    lines.append(")")
    return "\n".join(lines)


# Legacy alias for backward compatibility
render_psycho_card = render_line_dsl_card
