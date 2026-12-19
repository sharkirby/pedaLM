"""Render a structured card into compact LLM-readable text (supports anonymised device / param aliases)."""
from typing import Any, Dict, Optional

from common import GROUP_ZH


def _fmt_pos(v: float) -> str:
    if abs(v) >= 100:
        return f"{v:.0f}"
    if abs(v) >= 10:
        return f"{v:.1f}".rstrip("0").rstrip(".")
    return f"{v:.2f}".rstrip("0").rstrip(".") if v != 0 else "0"


def _fmt_val(e: Dict[str, Any], x) -> str:
    if x is None:
        return "静音"
    if e["mode"] == "delta":
        if e.get("feature") == "level" and x < -60.0:
            return "静音"
        return f"{x:+.1f}"
    if e["mode"] in ("abs_echo", "abs_centroid"):
        return f"{x:.0f}"
    return f"{x:g}"


def render_card(card: Dict[str, Any], alias: Optional[str] = None, param_alias: Optional[Dict[str, str]] = None,
                include_percept: bool = True, include_analog: bool = True, analog_alias: Optional[Dict[str, str]] = None,
                max_knobs: int = 10) -> str:
    pa = param_alias or {}
    name = alias or card["name"]
    s = card["static"]
    L = [f"【设备 {name}】类别: {GROUP_ZH.get(card['group'], card['group'])} | 声道 {card['io']['in']}→{card['io']['out']}"]
    st = []
    if s["nonlinear"]:
        tc = s["thd_curve_pct"]
        eo = s.get("even_odd")
        harm = "" if eo is None else ("，以偶次谐波为主" if eo > 1.5 else ("，奇偶谐波相当" if eo > 0.5 else "，以奇次谐波为主"))
        st.append(f"非线性(THD@输入-36/-24/-12dBFS: {tc['-36']:g}/{tc['-24']:g}/{tc['-12']:g}%{harm})")
    else:
        st.append("线性/近线性")
    if s.get("builtin_cab_like"):
        st.append(f"自带箱体式高频滚降(8k相对1k {s['hf_rolloff_db']:+.0f}dB)，后面通常不再接箱体")
    elif s.get("hf_rolloff_steep"):
        st.append(f"高频显著滚降(8k相对1k {s['hf_rolloff_db']:+.0f}dB)")
    if s["comp_slope"] < 0.8:
        st.append(f"压缩(输入每+1dB输出+{s['comp_slope']:g}dB)")
    elif s["comp_slope"] > 1.15:
        st.append(f"低电平扩展(输入每+1dB输出+{s['comp_slope']:g}dB)")
    if s["has_tail"]:
        t = f"有尾音(尾音能量 {s['tail_db']:+.0f}dB"
        if s.get("rt60_s"):
            t += f", RT60≈{s['rt60_s']:g}s"
        if s.get("echo_ms"):
            t += f", 回声间隔≈{s['echo_ms']:g}ms"
        st.append(t + ")")
    if s["modulation"]:
        st.append("带周期调制")
    if s["width"] > 0.1:
        st.append(f"立体声展宽 {s['width']:g}")
    if s["gated"]:
        st.append("低电平被门限截断")
    if s.get("no_effect_default"):
        st.append("默认状态下接近直通(需调节参数，或部分插件需加载外部模型/IR)")
    L.append("静态: " + "；".join(st))
    sh = card["default_shape_db"]
    L.append("默认频响(相对500–2k,dB): " + " ".join(f"{k if int(k) < 1000 else str(int(k)//1000)+'k'}:{v:+.0f}" for k, v in sh.items()))
    L.append("旋钮:")
    knobs_sorted = sorted(card["knobs"], key=lambda kk: (not kk["audible"], kk["only_level"]))
    shown = knobs_sorted[:max_knobs]
    for k in shown:
        nm = pa.get(k["symbol"], k["symbol"])
        rng_s = "开关" if k["type"] == "toggle" else f"{_fmt_pos(k['min'])}–{_fmt_pos(k['max'])}{',对数' if k['type']=='log' else ''}"
        head = f"- {nm}[{rng_s},默{_fmt_pos(k['default'])}]"
        if k.get("unsafe_values"):
            head += f"(禁:{','.join(_fmt_pos(u) for u in k['unsafe_values'])})"
        if not k["audible"]:
            L.append(head + ": 无明显变化")
            continue
        if k["only_level"]:
            e = k["effects"][0]
            L.append(head + f": 仅音量Δ{'/'.join(_fmt_val(e, x) for x in e['values'])}dB@{'/'.join(_fmt_pos(p) for p in k['positions'])}")
            continue
        pos_s = "/".join(_fmt_pos(p) for p in k["positions"])
        eff_parts = [f"{e['label']}:{'/'.join(_fmt_val(e, x) for x in e['values'])}{e['unit']}" for e in k["effects"][:2]]
        extra = []
        if include_percept:
            ws = [e["percept"] for e in k["effects"][:2] if e.get("percept")]
            if ws:
                extra.append("大→" + "/".join(dict.fromkeys(ws)))
        it = k.get("interaction")
        if it and abs(it["ratio"] - 1) > 0.3:
            extra.append(f"高增益({pa.get(it['drive_knob'], it['drive_knob'])})×{it['ratio']:g}")
        tail_s = (" | " + "；".join(extra)) if extra else ""
        L.append(f"{head}@{pos_s} => {' ; '.join(eff_parts)}{tail_s}")
    omitted = len(card["knobs"]) - len(shown)
    if omitted > 0:
        L.append(f"（另有 {omitted} 个次要/弱作用旋钮未列出）")
    if include_percept and card.get("percentile_in_group"):
        L.append("同类库内百分位: " + " ".join(f"{k}{v}" for k, v in card["percentile_in_group"].items()))
    if include_analog and card.get("analogs"):
        aa = analog_alias or {}
        good = [a for a in card["analogs"] if a["dist"] < 1.0]
        if good:
            L.append("响应相似: " + "，".join(f"{aa.get(a['name'], a['name'])}(距离{a['dist']:g})" for a in good))
    return "\n".join(L)
