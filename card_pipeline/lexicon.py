"""Shared acoustic vocabulary (v2.0): measured feature -> perceptual words, used by
(1) card perceptual layer, (2) Astra blind-annotation consistency checks, (3) RL intent & lexicon calibration."""
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

BANDS = [63, 125, 250, 500, 1000, 2000, 4000, 8000]

# feature name -> (scale = ~1 "just noticeable" unit, zh label, unit, display mode)
FEATURES = {
    "level": (1.0, "输出电平", "dB", "delta"),
    "shape_63": (1.5, "63Hz", "dB", "delta"),
    "shape_125": (1.0, "125Hz", "dB", "delta"),
    "shape_250": (1.0, "250Hz", "dB", "delta"),
    "shape_500": (1.0, "500Hz", "dB", "delta"),
    "shape_1000": (1.0, "1kHz", "dB", "delta"),
    "shape_2000": (1.0, "2kHz", "dB", "delta"),
    "shape_4000": (1.0, "4kHz", "dB", "delta"),
    "shape_8000": (1.5, "8kHz", "dB", "delta"),
    "thd_db": (2.0, "失真度THD@-24dBFS", "%", "abs_thd"),
    "comp_slope": (0.08, "压缩斜率(输出/输入)", "dB/dB", "abs"),
    "dyn_gr_db": (1.5, "动态压缩量", "dB", "abs"),
    "dyn_attack_db": (1.5, "起音瞬态保留", "dB", "abs"),
    "dyn_release_log": (0.28, "释放恢复时间", "ms", "abs_rel"),
    "tail_db": (2.0, "尾音能量(相对直达)", "dB", "abs"),
    "rt60_log": (0.18, "衰减时间RT60", "s", "abs_rt60"),
    "echo_log": (0.1, "回声间隔", "ms", "abs_echo"),
    "tail_bright_db": (2.0, "尾音明亮度", "dB", "abs"),
    "tail_width": (0.06, "尾音声场宽度", "", "abs"),
    "am_depth_db": (1.0, "幅度起伏深度", "dB", "abs"),
    "fm_cents": (3.0, "音高摇曳", "cents", "abs"),
    "mod_rate_log": (0.30, "调制速度", "Hz", "abs_modrate"),
    "width": (0.05, "立体声宽度(1-相关)", "", "abs"),
    "centroid_log": (0.05, "频谱质心(吉他DI)", "Hz", "abs_centroid"),
    "crest_db": (1.0, "峰均比(吉他DI)", "dB", "abs"),
}


def _eff_mod_rate(m: Dict[str, Any]) -> float:
    am_ok = float(m.get("am_depth_db", 0.0)) >= 1.2 and float(m.get("am_periodicity", 10.0)) >= 6.0
    fm_ok = float(m.get("fm_cents", 0.0)) >= 2.5 and float(m.get("fm_rate_hz", 0.0)) > 0.1
    if am_ok and float(m.get("am_rate_hz", 0.0)) > 0.1:
        return float(m["am_rate_hz"])
    if fm_ok:
        return float(m["fm_rate_hz"])
    return 0.0


def feat_vec(m: Dict[str, Any]) -> Dict[str, float]:
    r = m["resp_db"]
    ref = (r[4] + r[5] + r[3]) / 3.0  # 500/1k/2k reference
    v = {f"shape_{fc}": r[i] - ref for i, fc in enumerate(BANDS)}
    v["level"] = float(m["di"]["rms_db"])
    v["thd_db"] = 20 * math.log10(max(m["thd_pct"]["-24"], 0.7 * m["thd_pct"]["-12"]) + 0.1)
    v["comp_slope"] = float(m["comp_slope"])
    v["dyn_gr_db"] = float(m.get("dyn_gr_db", 0.0))
    v["dyn_attack_db"] = float(m.get("dyn_attack_overshoot_db", 0.0))
    rel_ms = float(m.get("dyn_release_ms", 0.0))
    v["dyn_release_log"] = math.log(max(rel_ms, 5.0)) if rel_ms >= 5.0 else 0.0
    v["tail_db"] = float(np.clip(m["tail_db"], -80, 10))
    v["rt60_log"] = math.log(max(m["rt60_s"] or 0.05, 0.05))
    echo = m.get("echo_ms")
    v["echo_log"] = math.log(echo) if (echo and echo > 80.0 and m.get("echo_strength", 0.0) > 0.45 and m["tail_db"] > -40.0) else 0.0
    v["tail_bright_db"] = float(m["tail_bright_db"]) if (m.get("tail_bright_db") is not None and m["tail_db"] > -45.0) else 0.0
    v["tail_width"] = float(max(m.get("tail_width", 0.0), m["di"].get("stereo_width", 0.0)))
    v["am_depth_db"] = float(min(m["am_depth_db"], 30.0))
    v["fm_cents"] = float(min(m["fm_cents"], 100.0))
    mr = _eff_mod_rate(m)
    v["mod_rate_log"] = math.log(max(mr, 0.1)) if mr > 0.1 else 0.0
    v["width"] = float(m["width"])
    v["centroid_log"] = math.log(max(m["di"]["centroid_hz"], 50.0))
    v["crest_db"] = float(m["di"]["crest_db"])
    return v


def display_value(feat: str, m: Dict[str, Any], v: Dict[str, float], v_ref: Dict[str, float]) -> float:
    mode = FEATURES[feat][3]
    if mode == "delta":
        return round(v[feat] - v_ref[feat], 1)
    if mode == "abs_thd":
        return round(max(m["thd_pct"]["-24"], 0.7 * m["thd_pct"]["-12"]), 1)
    if mode == "abs_rt60":
        return round(m["rt60_s"] or 0.0, 2)
    if mode == "abs_echo":
        em = m.get("echo_ms")
        return round(em, 0) if (em and em > 80.0 and m.get("echo_strength", 0.0) > 0.45 and m["tail_db"] > -40.0) else 0.0
    if mode == "abs_rel":
        return round(float(m.get("dyn_release_ms", 0.0)), 1)
    if mode == "abs_modrate":
        return round(_eff_mod_rate(m), 2)
    if mode == "abs_centroid":
        return round(m["di"]["centroid_hz"], 0)
    return round(v[feat], 2)


# ---------- perceptual words for a signed feature change
def percept_words(feat: str, sign: int) -> Optional[str]:
    up = sign > 0
    if feat.startswith("shape_"):
        fc = int(feat.split("_")[1])
        if fc <= 125:
            return "低频更厚重" if up else "低频收紧/变薄"
        if fc == 250:
            return "中低频更饱满温暖" if up else "中低频更干净"
        if fc == 500:
            return "中频更厚/略闷" if up else "中频挖空"
        if fc in (1000, 2000):
            return "中频咬劲更靠前" if up else "中频退后"
        if fc == 4000:
            return "更明亮有穿透" if up else "变暗变柔"
        return "高频更亮/更毛" if up else "高频更柔/去毛刺"
    return {
        "level": ("音量变大" if up else "音量变小"),
        "thd_db": ("失真颗粒增加" if up else "更干净"),
        "comp_slope": ("动态更开放" if up else "压缩感更强/更平"),
        "dyn_gr_db": ("动态更开放" if up else "动态压实更强"),
        "dyn_attack_db": ("保留拨弦起音冲击" if up else "起音压得更平顺"),
        "dyn_release_log": ("释放恢复更慢/延音稳" if up else "释放更快/颗粒感强"),
        "tail_db": ("空间更湿" if up else "更干"),
        "rt60_log": ("尾音更长" if up else "尾音更短"),
        "echo_log": ("回声间隔更长" if up else "回声间隔更短"),
        "tail_bright_db": ("尾音更明亮清脆" if up else "尾音更暗暖柔和"),
        "tail_width": ("空间声场更宽" if up else "空间声场更窄"),
        "am_depth_db": ("幅度起伏更明显" if up else "起伏减弱"),
        "fm_cents": ("音高摇曳/合唱感更强" if up else "摇曳减弱"),
        "mod_rate_log": ("调制速度更快" if up else "调制速度更慢"),
        "width": ("声场更宽" if up else "声场更窄"),
        "centroid_log": ("整体更亮" if up else "整体更暗"),
        "crest_db": ("起音更有冲击" if up else "起音更平"),
    }.get(feat)


# ---------- text attribute vocabulary (instructions / captions) -> measurable descriptor deltas
ATTRS = {
    "brightness": {"pos": ["亮", "通透", "清脆", "穿透", "刺", "咬劲"], "neg": ["暗", "闷", "柔和", "圆润", "收点高频", "别太刺"]},
    "low_weight": {"pos": ["低频厚", "低频更厚", "厚实", "低音重", "更有厚度", "低频多"], "neg": ["低频收", "收紧", "别太轰", "低频干净", "别糊", "低频少"]},
    "gain": {"pos": ["过载更", "失真重", "更脏", "颗粒更", "再凶", "推狠", "加点过载", "加点失真"], "neg": ["干净", "收干净", "失真小", "过载收", "少点失真"]},
    "compression": {"pos": ["压缩", "压实", "更紧", "动态稳", "延音更平"], "neg": ["松一点", "动态更开放", "自然动态", "别压太死"]},
    "space": {"pos": ["湿", "混响大", "空间感", "加点混响", "余韵长", "尾音长", "拖长"], "neg": ["干", "少点混响", "去掉混响", "别太湿", "尾音短", "收短"]},
    "width": {"pos": ["更宽", "铺开", "拉宽", "两边"], "neg": ["收窄", "往中间", "窄"]},
    "modulation": {"pos": ["晃", "波动", "合唱感", "颤", "摇曳"], "neg": ["别晃", "去掉晃", "稳一点"]},
}


def desc_attrs(d: Dict[str, Any]) -> Dict[str, float]:
    """Map a DI-render descriptor dict (compute_guitar_psychoacoustics) to attribute scalars."""
    b = d["bands_6"]
    return {
        "brightness": math.log(max(d["centroid_hz"], 50.0)) * 10 + 20 * (b[4] + b[5]),
        "low_weight": 100 * (b[0] + b[1]),
        "gain": -d["crest_db"] + 30 * d["flatness"],
        "space": float(np.clip(d["tail_vs_body_db"], -80, 20)),
        "width": 100 * d["stereo_width"],
    }


ATTR_JND = {"brightness": 0.6, "low_weight": 1.5, "gain": 0.8, "space": 2.0, "width": 3.0}


def parse_text_attrs(text: str) -> Dict[str, int]:
    """Very small keyword parser (v0). Clauses with 保持/留着 are ignored. Returns attr -> +1/-1."""
    import re
    out: Dict[str, int] = {}
    for clause in re.split(r"[，,。；;！!？?、]", text or ""):
        if not clause or re.search(r"(留着|保持|不变|别动|维持)", clause):
            continue
        for a, kw in ATTRS.items():
            if any(k in clause for k in kw["neg"]):
                out[a] = -1
            elif any(k in clause for k in kw["pos"]):
                out[a] = +1
    return out


def check_delta(attr_dirs: Dict[str, int], d_before: Dict[str, Any], d_after: Dict[str, Any]) -> Dict[str, Any]:
    """Consistency of claimed attribute directions vs measured descriptor change."""
    a0, a1 = desc_attrs(d_before), desc_attrs(d_after)
    res = {}
    for a, s in attr_dirs.items():
        if a not in a0:
            continue
        dv = (a1[a] - a0[a]) / ATTR_JND[a]
        res[a] = {"claimed": s, "measured_jnd": round(dv, 2), "ok": (dv * s > 0.5) or (abs(dv) < 0.5 and False)}
    n = len(res)
    return {"checked": n, "agree": sum(r["ok"] for r in res.values()), "detail": res,
            "consistent": n == 0 or all(r["ok"] for r in res.values())}
