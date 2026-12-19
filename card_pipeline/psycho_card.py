"""Psychoacoustic Behavioral Card compression (Card-Psycho).

Compresses raw multi-probe DSP measurements (`raw/*.json`) into an 8-axis psychoacoustic
behavioral card:
  - Output side (sound effect): abstract, calibrated psychoacoustic axes + intensity (弱/中/强) + side effects
  - Input side (knob scale): concrete regime breakpoints, dead zones, taper shape, and inversion cues

Underlying exact measurements stay in `raw/*.json` & `cards.jsonl` for RL verification and evaluation.
"""
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common import GROUP_ZH

# 8 psychoacoustic latent axes: (JND scale, zh_name, up_adj, down_adj)
AXES = {
    "saturation":   (1.0, "饱和/过载",   "饱和",   "干净"),
    "brightness":   (1.0, "明亮度",      "明亮",   "暗柔"),
    "low_weight":   (1.0, "低频厚度",    "厚重",   "紧薄"),
    "mid_presence": (1.0, "中频咬劲",    "靠前",   "凹陷"),
    "compression":  (1.0, "动态压实",    "压实",   "开放"),
    "space_wet":    (1.0, "空间湿润度",  "湿润",   "干爽"),
    "tail_length":  (1.0, "尾音/回声长度", "长",   "短"),
    "mod_width":    (1.0, "调制/声场宽度", "宽晃", "稳窄"),
}


def _fmt(v: float) -> str:
    if abs(v) >= 100:
        return f"{v:.0f}"
    if abs(v) >= 10:
        return f"{v:.1f}".rstrip("0").rstrip(".")
    return f"{v:.2f}".rstrip("0").rstrip(".") if abs(v) > 1e-6 else "0"


def psycho_vec(m: Dict[str, Any]) -> Dict[str, float]:
    """Map one ProbeSet.measure dict `m` into the 8-axis psychoacoustic latent space z (in ~JND units)."""
    r = m["resp_db"]
    ref = (r[3] + r[4] + r[5]) / 3.0  # 500/1k/2k
    hi = 0.5 * (r[6] + r[7]) - ref
    lo = 0.5 * (r[1] + r[2]) - ref
    mid = 0.5 * (r[4] + r[5]) - 0.5 * (r[2] + r[6])
    thd12 = float(m["thd_pct"]["-12"])
    thd24 = float(m["thd_pct"]["-24"])
    thd_eff = max(thd12, 0.7 * thd24)
    crest = float(m["di"]["crest_db"])
    cent = max(float(m["di"]["centroid_hz"]), 60.0)
    b6 = m["di"]["bands_6"]
    tail = float(np.clip(m["tail_db"], -55.0, 10.0))
    rt60 = float(m["rt60_s"] or 0.0) if tail > -40.0 else 0.0
    echo = float(m["echo_ms"] or 0.0) if (m.get("echo_ms") and m["echo_ms"] > 80.0 and m.get("echo_strength", 0.0) > 0.45 and tail > -40.0) else 0.0
    # 1) saturation: pure harmonic distortion (separated from clean compression!)
    sat = 3.8 * math.log1p(thd_eff / 1.5)  # 0%->0, 2%->3.2, 8%->7.0, 20%->10.1, 35%->12.1
    # 2) brightness: perceptual centroid + high-band tilt
    bright = 4.5 * math.log2(cent / 500.0) + 0.25 * np.clip(hi, -30, 15)
    # 3) low weight: low bands (125/250Hz) + DI sub/low energy
    low_w = 0.45 * np.clip(lo, -20, 20) + 12.0 * (b6[0] + b6[1])
    # 4) mid presence: 1-2k bump vs 250/4k + DI high-mid bite
    mid_p = 0.45 * np.clip(mid, -20, 20) + 10.0 * b6[3]
    # 5) compression: comp_slope drop below 1.0 + DI crest drop (excluding low-level expansion)
    slope = float(m["comp_slope"])
    comp = max(0.0, (1.0 - slope) * 5.0) + max(0.0, (14.0 - crest) * 0.25)
    # 6) space wet
    space = (tail + 55.0) / 2.6
    # 7) tail / echo length
    tlen = (3.5 * math.log1p(rt60 * 2.0) if rt60 > 0.15 else 0.0) + (3.2 * math.log1p(echo / 150.0) if echo > 0 else 0.0)
    # 8) modulation & stereo width (width = 1-corr saturates perceptually at 1.0)
    am = float(min(m["am_depth_db"], 25.0))
    fm = float(min(m["fm_cents"], 80.0))
    wd = float(min(m["width"], 1.0))
    modw = am / 3.2 + fm / 10.0 + wd * 2.6
    return {
        "saturation": round(sat, 3),
        "brightness": round(bright, 3),
        "low_weight": round(low_w, 3),
        "mid_presence": round(mid_p, 3),
        "compression": round(comp, 3),
        "space_wet": round(space, 3),
        "tail_length": round(tlen, 3),
        "mod_width": round(modw, 3),
        "level": round(float(m["di"]["rms_db"]), 2),
        "_thd12": thd12,
        "_rt60": rt60,
        "_echo": echo,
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


def _analyze_knob(k_raw: Dict[str, Any], card_knob: Dict[str, Any], def_rms: float, def_pv: Dict[str, float]) -> Dict[str, Any]:
    p = k_raw["param"]
    rows = k_raw["rows"]
    if not rows:
        return {"symbol": p["symbol"], "audible": False, "summary": "无可用测量档位"}
    pts = [(r["value"], psycho_vec(r["m"]), r["m"]) for r in rows]
    max_rms = max(pv["level"] for _, pv, _ in pts)
    # truly silent positions only (<-45 dBFS and >=18 dB below max) corrupt relative spectral features
    def _is_sil(lv):
        return lv < -45.0 and lv < max_rms - 18.0
    active_pts = [(v, pv, m) for v, pv, m in pts if not _is_sil(pv["level"])]
    silent_vals = [v for v, pv, _ in pts if _is_sil(pv["level"])]
    lv_span = max(pv["level"] for _, pv, _ in pts) - min(pv["level"] for _, pv, _ in pts)

    if len(active_pts) < 2:
        return {
            "symbol": p["symbol"], "audible": lv_span >= 1.5, "only_level": True, "primary_axis": "level",
            "span": round(lv_span / 2.0, 2), "direction": int(np.sign(pts[-1][1]["level"] - pts[0][1]["level"])),
            "silent_vals": silent_vals, "summary": f"仅音量{'↑' if pts[-1][1]['level'] > pts[0][1]['level'] else '↓'}（{_fmt(silent_vals[0])}附近静音）" if silent_vals else "仅音量",
        }

    # score all 8 psychoacoustic axes across active (non-silent) positions
    spans = {}
    for ax in AXES:
        ys = [pv[ax] for _, pv, _ in active_pts]
        spans[ax] = max(ys) - min(ys)
    # don't double-count compression when saturation itself dominates a drive knob unless comp is huge
    ranked = sorted(((ax, sp) for ax, sp in spans.items() if sp >= 1.0), key=lambda x: -x[1])
    if not ranked:
        if lv_span >= 1.5:
            d = 1 if pts[-1][1]["level"] > pts[0][1]["level"] else -1
            extra = f"，{_fmt(silent_vals[0])}附近静音" if silent_vals else ""
            return {"symbol": p["symbol"], "audible": True, "only_level": True, "primary_axis": "level",
                    "span": round(lv_span / 2.0, 2), "direction": d, "silent_vals": silent_vals,
                    "summary": f"仅音量{'↑' if d > 0 else '↓'}（{_intensity(lv_span / 3.0)}{extra}）"}
        return {"symbol": p["symbol"], "audible": False, "only_level": False, "primary_axis": None, "span": 0.0, "summary": "基本无听感变化"}

    prim_ax, prim_span = ranked[0]
    xs = [v for v, _, _ in active_pts]
    ys = [pv[prim_ax] for _, pv, _ in active_pts]
    net = ys[-1] - ys[0]
    tot_var = sum(abs(ys[i + 1] - ys[i]) for i in range(len(ys) - 1)) + 1e-9
    mono = abs(net) / tot_var >= 0.78
    direction = int(np.sign(net)) if mono else 0

    # shape & breakpoint description in knob units (input side stays concrete!)
    notes = []
    if p.get("is_toggled") or len(xs) == 2:
        if p["symbol"].lower() in ("bypass", "enabled", "enable", "on"):
            on_hi = abs(ys[-1]) > abs(ys[0]) or active_pts[-1][1]["saturation"] > active_pts[0][1]["saturation"]
            shape_txt = f"{_fmt(xs[0])}直通，{_fmt(xs[-1])}启用" if on_hi else f"{_fmt(xs[0])}启用，{_fmt(xs[-1])}直通"
        else:
            shape_txt = f"{_fmt(xs[0])}→{_fmt(xs[-1])}切换（更{AXES[prim_ax][2 if net > 0 else 3]}）"
    elif not mono:
        pk_i = int(np.argmax(ys))
        mn_i = int(np.argmin(ys))
        shape_txt = f"非单调：{_fmt(xs[pk_i])}附近最{AXES[prim_ax][2]}，{_fmt(xs[mn_i])}附近最{AXES[prim_ax][3]}"
    else:
        diffs = [abs(ys[i + 1] - ys[i]) for i in range(len(ys) - 1)]
        mid_i = len(diffs) // 2
        front = sum(diffs[:mid_i]) / tot_var
        back = sum(diffs[mid_i:]) / tot_var
        if front > 0.75:
            shape_txt = f"主要在{_fmt(xs[0])}–{_fmt(xs[mid_i])}变化陡，{_fmt(xs[mid_i])}以上趋缓"
        elif back > 0.75:
            shape_txt = f"{_fmt(xs[mid_i])}以下变化弱，{_fmt(xs[mid_i])}–{_fmt(xs[-1])}才明显起效"
        else:
            shape_txt = "全程较线性"
        if direction < 0:
            shape_txt = f"反向（越小越{AXES[prim_ax][2]}），" + shape_txt

    # concrete semantic regime anchors for saturation / tail_length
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

    # side effects (secondary axis with >= 1.8 JND, or notable level change >= 5 dB)
    sides = []
    for ax2, sp2 in ranked[1:3]:
        if sp2 >= 1.8 and not (prim_ax == "saturation" and ax2 == "compression" and sp2 < 3.5):
            y2 = [pv[ax2] for _, pv, _ in active_pts]
            d2 = 1 if y2[-1] >= y2[0] else -1
            sides.append(f"{AXES[ax2][1]}{'↑' if d2 > 0 else '↓'}")
    if lv_span >= 6.0:
        d_lv = 1 if pts[-1][1]["level"] > pts[0][1]["level"] else -1
        sides.append(f"音量{'↑' if d_lv > 0 else '↓'}")
    if silent_vals:
        sides.append(f"{_fmt(silent_vals[0])}附近静音")
    it = card_knob.get("interaction")
    if it and abs(it["ratio"] - 1.0) > 0.3:
        sides.append("高增益下作用" + ("减弱" if it["ratio"] < 1.0 else "增强"))

    arrow = "↑" if direction > 0 else ("↓" if direction < 0 else "↕")
    head_eff = f"{AXES[prim_ax][1]}{arrow}（{_intensity(prim_span)}" + (f"，附带{'/'.join(sides)}" if sides else "") + "）"
    tail_parts = [t for t in (regime_txt, shape_txt) if t]
    return {
        "symbol": p["symbol"], "audible": True, "only_level": False,
        "primary_axis": prim_ax, "span": round(prim_span, 2), "direction": direction,
        "side_effects": sides, "silent_vals": silent_vals, "regime": regime_txt, "shape": shape_txt,
        "summary": f"{head_eff} | {'；'.join(tail_parts)}",
        "active_pts": [(v, pv[prim_ax]) for v, pv, _ in active_pts],
    }


def build_psycho_profile(raw: Dict[str, Any], card: Dict[str, Any]) -> Dict[str, Any]:
    """Compute a complete psychoacoustic behavioral profile from raw measurements + card metadata."""
    m_def = raw["default"]["m"]
    pv_def = psycho_vec(m_def)
    s = card["static"]
    pct = card.get("percentile_in_group") or {}

    # 1) Character tags (grounded in measured thresholds & group percentiles)
    tags = []
    thd12 = m_def["thd_pct"]["-12"]
    if thd12 < 1.5 and m_def["thd_pct"]["-24"] < 1.5:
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
    if s["comp_slope"] < 0.75:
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
        tags.append("默认直通(需调阈值/参数才起效)")

    topo = []
    if s.get("builtin_cab_like"):
        topo.append("自带箱体高频滚降，后面通常不再接箱体")
    elif s.get("hf_rolloff_steep"):
        topo.append("高频滚降较明显")
    if s["has_tail"]:
        topo.append("通常放在失真/箱头之后以保持尾音清晰")
    elif s["nonlinear"]:
        topo.append("非线性单元，前级电平越高越容易推饱和")

    # 2) Per-knob behavioral summaries
    ck_map = {k["symbol"]: k for k in card["knobs"]}
    k_profiles = []
    for kr in raw["knobs"]:
        sym = kr["param"]["symbol"]
        kp = _analyze_knob(kr, ck_map.get(sym, {}), pv_def["level"], pv_def)
        ck = ck_map.get(sym, {})
        kp.update({
            "min": kr["param"]["min"], "max": kr["param"]["max"], "default": kr["param"]["default"],
            "type": ck.get("type", "lin"), "unsafe_values": ck.get("unsafe_values"),
        })
        k_profiles.append(kp)

    return {
        "device_id": card["device_id"], "name": card["name"], "group": card["group"], "io": card["io"],
        "character_tags": tags, "topology_hints": topo, "default_psycho": pv_def,
        "knobs": k_profiles, "analogs": card.get("analogs", []),
    }


def render_psycho_card(profile: Dict[str, Any], alias: Optional[str] = None, param_alias: Optional[Dict[str, str]] = None,
                       include_analog: bool = False, analog_alias: Optional[Dict[str, str]] = None, max_knobs: int = 8) -> str:
    pa = param_alias or {}
    name = alias or profile["name"]
    ch = "单声道" if profile["io"]["out"] == 1 else f"{profile['io']['in']}进{profile['io']['out']}出立体声"
    head = f"【{name}】{GROUP_ZH.get(profile['group'], profile['group'])} | {ch}"
    if profile["topology_hints"]:
        head += " | " + "；".join(profile["topology_hints"][:1])
    lines = [head, "性格: " + "、".join(profile["character_tags"])]
    active = [k for k in profile["knobs"] if k["audible"]]
    inactive = [k for k in profile["knobs"] if not k["audible"]]
    # prioritize psychoacoustic knobs over level-only, sorted by span descending
    active.sort(key=lambda k: (k.get("only_level", False), -k.get("span", 0.0)))
    shown = active[:max_knobs]
    if shown:
        lines.append("旋钮:")
        for k in shown:
            nm = pa.get(k["symbol"], k["symbol"])
            rng_s = "开关" if k["type"] == "toggle" else f"{_fmt(k['min'])}–{_fmt(k['max'])}"
            u = f"(禁:{','.join(_fmt(x) for x in k['unsafe_values'])})" if k.get("unsafe_values") else ""
            lines.append(f"- {nm}[{rng_s},默{_fmt(k['default'])}]{u}: {k['summary']}")
    rest_cnt = len(active) - len(shown) + len(inactive)
    if inactive and len(inactive) <= 4:
        lines.append("微弱/默认未触发旋钮: " + "、".join(pa.get(k["symbol"], k["symbol"]) for k in inactive))
    elif rest_cnt > 0:
        lines.append(f"（另有 {rest_cnt} 个微弱/未触发旋钮略）")
    if include_analog and profile.get("analogs"):
        aa = analog_alias or {}
        good = [a for a in profile["analogs"] if a["dist"] < 0.9]
        if good:
            lines.append("相近设备: " + "，".join(f"{aa.get(a['name'], a['name'])}" for a in good))
    return "\n".join(lines)


def render_line_dsl_card(
    profile: Dict[str, Any],
    alias: Optional[str] = None,
    param_alias: Optional[Dict[str, str]] = None,
    include_analog: bool = False,
    analog_alias: Optional[Dict[str, str]] = None,
    max_knobs: int = 8,
) -> str:
    """Render a psychoacoustic behavioral card in Line-DSL call-signature style (1-to-1 with sp_dsl output)."""
    pa = param_alias or {}
    name = alias or profile["name"]
    ch = "单声道" if profile["io"]["out"] == 1 else f"{profile['io']['in']}->{profile['io']['out']}立体声"
    hdr = f"# [{GROUP_ZH.get(profile['group'], profile['group'])} | {ch}"
    if profile["topology_hints"]:
        hdr += " | " + profile["topology_hints"][0]
    hdr += "]"
    lines = [hdr, "# 性格: " + "、".join(profile["character_tags"])]
    if include_analog and profile.get("analogs"):
        aa = analog_alias or {}
        good = [a for a in profile["analogs"] if a["dist"] < 0.9]
        if good:
            lines[-1] += " | 相近: " + "、".join(aa.get(a["name"], a["name"]) for a in good)

    # Separate active knobs, default-enabled bypass switches, and weak/inactive knobs
    active, omit = [], []
    for k in profile["knobs"]:
        sym_l = k["symbol"].lower()
        if sym_l in ("bypass", "enabled", "enable") and k["type"] == "toggle" and float(k["default"]) >= 0.5:
            omit.append(k)
            continue
        if k["audible"]:
            active.append(k)
        else:
            omit.append(k)
    active.sort(key=lambda k: (k.get("only_level", False), -k.get("span", 0.0)))
    shown = active[:max_knobs]
    omit = active[max_knobs:] + omit

    lines.append(f"{name}(")
    for k in shown:
        nm = pa.get(k["symbol"], k["symbol"])
        rng_s = "开关" if k["type"] == "toggle" else f"{_fmt(k['min'])}..{_fmt(k['max'])}"
        u = f" 禁:{','.join(_fmt(x) for x in k['unsafe_values'])}" if k.get("unsafe_values") else ""
        lhs = f"  {nm}={_fmt(k['default'])},"
        lines.append(f"{lhs:<18s} # [{rng_s}{u}] {k['summary']}")
    if omit:
        omit_s = ", ".join(f"{pa.get(k['symbol'], k['symbol'])}={_fmt(k['default'])}" for k in omit[:8])
        if len(omit) > 8:
            omit_s += f" 等{len(omit)}项"
        lines.append(f"  # 可省略默认/弱参数: {omit_s}")
    lines.append(")")
    return "\n".join(lines)
