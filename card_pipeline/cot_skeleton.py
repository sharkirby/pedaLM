"""Card-grounded CoT: programmatic fact skeleton (card lookup + in-chain OIA measurement) -> LLM paraphrase
-> consistency checker. Facts are the ONLY allowed source of numeric / causal claims in the CoT."""
import json
import re
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common import GROUP_ZH, SR, DI_DIR, eng

QWEN_URL = "http://127.0.0.1:8008/v1/chat/completions"
QWEN_MODEL = "Qwen3.8-27B-FP8"
_NOPROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_DI = {}


def di(inst: str):
    if inst not in _DI:
        fn = "Composite_probe_bass.wav" if inst == "bass" else "Composite_probe_strat.wav"
        _DI[inst] = eng.load_di_wav(str(DI_DIR / fn), max_sec=3.0, tail_sec=1.0)
    return _DI[inst]


def _desc(y, act):
    d = eng.compute_guitar_psychoacoustics(y, SR, act)
    b = d["bands_6"]
    return {"centroid": d["centroid_hz"], "low": b[0] + b[1], "bite": b[3], "crest": d["crest_db"], "level": d["rms_db"],
            "tail": float(np.clip(d["tail_vs_body_db"], -80, 20)), "width": d["stereo_width"]}


def _interp(card_knob: Dict[str, Any], eff: Dict[str, Any], v: float) -> Optional[float]:
    xs = [p for p, y in zip(card_knob["positions"], eff["values"]) if y is not None]
    ys = [y for y in eff["values"] if y is not None]
    if len(xs) < 2:
        return None
    return float(np.interp(v, xs, ys))


def _num(x: float, mode: str) -> str:
    if mode == "delta":
        return f"{x:+.1f}"
    if mode in ("abs_echo", "abs_centroid"):
        return f"{x:.0f}"
    return f"{x:.2g}" if abs(x) < 10 else f"{x:.0f}"


def _fmtv(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".") if abs(v) < 100 else f"{v:.0f}"


def build_facts(chain: List[Dict[str, Any]], inst: str = "guitar") -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """chain: [{device, vparams, alias, palias:{sym->alias}, card}] in signal order (serial)."""
    x, _, act = di(inst)
    facts: List[Dict[str, Any]] = []
    cur = x.copy()
    d_prev = _desc(cur, act)
    d0 = dict(d_prev)
    seen_nonlinear = False
    for bi, blk in enumerate(chain):
        dev, card, alias, pa = blk["device"], blk["card"], blk["alias"], blk.get("palias", {})
        s = card["static"]
        role = GROUP_ZH.get(card["group"], card["group"])
        stat = []
        if s["nonlinear"]:
            stat.append(f"非线性，-24dBFS 输入时 THD {s['thd_curve_pct']['-24']:g}%")
        if s["builtin_cab_like"]:
            stat.append("自带箱体式高频滚降")
        if s["has_tail"]:
            stat.append("有尾音" + (f"，RT60约{s['rt60_s']:g}s" if s.get("rt60_s") else ""))
        if s["modulation"]:
            stat.append("带周期调制")
        nums = [f"{s['thd_curve_pct']['-24']:g}"] if s["nonlinear"] else []
        if s.get("rt60_s"):
            nums.append(f"{s['rt60_s']:g}")
        facts.append({"id": f"b{bi}.role", "block": alias, "type": "role", "text": f"{alias}是{role}" + ("（" + "，".join(stat) + "）" if stat else ""), "nums": nums})
        # level entering a nonlinear block (gain staging)
        if s["nonlinear"] and bi > 0 and abs(d_prev["level"] - d0["level"]) > 3:
            dl = d_prev["level"] - d0["level"]
            facts.append({"id": f"b{bi}.stage", "block": alias, "type": "gain_staging", "nums": [f"{dl:+.0f}"],
                          "text": f"进入{alias}的电平比原始DI{'高' if dl > 0 else '低'}{abs(dl):.0f}dB（{dl:+.0f}dB），{'会把它推得更饱和' if dl > 0 else '它的饱和会减轻'}"})
        if s["has_tail"] and seen_nonlinear:
            facts.append({"id": f"b{bi}.topo", "block": alias, "type": "topology", "nums": [], "text": f"{alias}放在失真之后，尾音不会被再次失真，保持清楚"})
        if s["builtin_cab_like"] and any(c["card"]["group"] == "amp_cab_sim" and "cab" in c["card"]["name"].lower() for c in chain[bi + 1:]):
            facts.append({"id": f"b{bi}.topo2", "block": alias, "type": "topology", "nums": [], "text": f"{alias}已自带箱体式滚降，后面再接箱体会让高频更暗"})
        seen_nonlinear |= s["nonlinear"]
        # decisive knobs: audible, weighted by distance from default
        vp = blk["vparams"]
        scored = []
        for k in card["knobs"]:
            if not k["audible"] or k["symbol"] not in vp:
                continue
            span = (k["max"] - k["min"]) or 1.0
            dist = abs(vp[k["symbol"]] - k["default"]) / span
            scored.append((dist * (0.5 + k["effects"][0]["magnitude"] / 10.0) + 0.05 * k["effects"][0]["magnitude"] / 10.0, k))
        for _sc, k in sorted(scored, key=lambda t: -t[0])[:2]:
            v = vp[k["symbol"]]
            name = pa.get(k["symbol"], k["symbol"])
            e = k["effects"][0]
            est = _interp(k, e, v)
            est_def = _interp(k, e, k["default"])
            if est is None:
                continue
            side = np.sign(v - k["default"])
            local_delta = (est - est_def) if est_def is not None else 0.0
            from lexicon import FEATURES, percept_words
            dead = abs(local_delta) < (0.05 * max(1.0, abs(est_def or 0.0)) if e["mode"] != "delta" else 0.5)
            ref = "（相对默认档）" if e["mode"] == "delta" else ""
            if dead:
                word = "与默认档接近"
            else:
                word = percept_words(e["feature"], int(np.sign(local_delta)) if e["feature"] != "echo_log" else int(np.sign(local_delta)))
            n = _num(est, e["mode"])
            nums_k = [_fmtv(v), _fmtv(k["default"]), n]
            txt = f"{alias}的{name}设为{_fmtv(v)}（默认{_fmtv(k['default'])}），该档位{e['label']}约{n}{e['unit']}{ref}" + (f"，听感上{word}" if word else "")
            facts.append({"id": f"b{bi}.k.{k['symbol']}", "block": alias, "type": "knob", "param": name, "dir": 0 if dead else int(side),
                          "value": _fmtv(v), "nums": nums_k, "text": txt})
        # in-chain measured change
        cur = dev.render(cur, vp)
        d_new = _desc(cur, act)
        ch, nums = [], []
        dc = d_new["centroid"] - d_prev["centroid"]
        if abs(dc) > 60:
            ch.append(f"质心{dc:+.0f}Hz"); nums.append(f"{dc:+.0f}")
        dl = 100 * (d_new["low"] - d_prev["low"])
        if abs(dl) > 3:
            ch.append(f"低频占比{dl:+.0f}%"); nums.append(f"{dl:+.0f}")
        dcr = d_new["crest"] - d_prev["crest"]
        if abs(dcr) > 1.5:
            ch.append(f"峰均比{dcr:+.1f}dB（{'更压缩/更饱和' if dcr < 0 else '起音更突出'}）"); nums.append(f"{dcr:+.1f}")
        dt = d_new["tail"] - d_prev["tail"]
        if abs(dt) > 3:
            ch.append(f"尾音{dt:+.0f}dB"); nums.append(f"{dt:+.0f}")
        dw = d_new["width"] - d_prev["width"]
        if abs(dw) > 0.05:
            ch.append(f"宽度{dw:+.2f}"); nums.append(f"{dw:+.2f}")
        if ch:
            facts.append({"id": f"b{bi}.chain", "block": alias, "type": "in_chain", "nums": nums, "text": f"信号经过{alias}后实测：" + "，".join(ch)})
        d_prev = d_new
    summary = {"centroid_hz": round(d_prev["centroid"]), "low_pct": round(100 * d_prev["low"]), "crest_db": round(d_prev["crest"], 1), "tail_db": round(d_prev["tail"])}
    return facts, summary


# ---------------- paraphrase
SYS = (
    "你是电吉他/电贝斯音色工程师，在<think>里用自然、简洁的第一人称中文写调音思路。\n"
    "硬性规则：1) 只能使用【事实】里给出的数字与因果关系，不得新增任何数值、频率、百分比或旋钮效果；可以省略次要事实。"
    "2) 设备名、旋钮名必须与事实里的写法完全一致。3) 每个设备至少提到一次，按信号顺序推进，并把用户需求和选择理由串起来。"
    "4) 不要编号标题、不要列表、不要出现“事实/卡片/测量表/骨架”等字样，像自己在想。5) 不提任何品牌和拾音器类型。6) 150~380字。只输出思路正文。"
)


def paraphrase(user_req: str, facts: List[Dict[str, Any]], temperature: float = 0.6, timeout: int = 120) -> Optional[str]:
    fact_txt = "\n".join(f"- {f['text']}" for f in facts)
    payload = {"model": QWEN_MODEL, "temperature": temperature, "max_tokens": 900,
               "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": f"用户需求：{user_req}\n【事实】\n{fact_txt}"}],
               "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(QWEN_URL, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
    try:
        with _NOPROXY.open(req, timeout=timeout) as r:
            out = json.loads(r.read().decode("utf-8"))
        txt = out["choices"][0]["message"]["content"].strip()
        return re.sub(r"</?think>", "", txt).strip()
    except Exception:
        return None


def template_cot(user_req: str, facts: List[Dict[str, Any]]) -> str:
    """Deterministic fallback when the local LLM is unavailable (always passes the checker)."""
    parts = []
    for f in facts:
        t = f["text"]
        parts.append(t if t.endswith("。") else t + "。")
    return "".join(parts)


# ---------------- checker
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?")
UP = re.compile(r"(调高|提高|拉高|推高|加大|开大|往上|增加|抬高|提到|推到|拉到|拧大)")
DOWN = re.compile(r"(调低|降低|收小|减小|关小|往下|压低|降到|收到|拧小|压到)")
STYLE = re.compile(r"(^\s*\d+[.、)]|^\s*[-*•]\s|【|事实|卡片|测量表|fact)", re.M)
BRAND = re.compile(r"(fender|strat|gibson|les ?paul|芬达|吉布森|单线圈|双线圈|拾音器)", re.I)


def check_cot(cot: str, facts: List[Dict[str, Any]], aliases: List[str], param_names: List[str], user_req: str = "") -> Dict[str, Any]:
    errs = []
    allowed = []
    for f in facts:
        for n in f.get("nums", []):
            try:
                allowed.append(float(n))
            except ValueError:
                pass
        for n in NUM.findall(f.get("text", "")):
            allowed.append(float(n))
    for n in NUM.findall(user_req):
        allowed.append(float(n))
    scrub = cot
    for a in sorted(aliases + param_names, key=len, reverse=True):
        scrub = scrub.replace(a, " ")
    for m in NUM.finditer(scrub):
        x = float(m.group(0))
        if not any(abs(x - a) <= max(0.051, 0.02 * abs(a)) or abs(abs(x) - abs(a)) <= max(0.051, 0.02 * abs(a)) for a in allowed):
            errs.append(f"unsupported_number:{m.group(0)}")
    for a in aliases:
        if a not in cot:
            errs.append(f"device_not_mentioned:{a}")
    for tok in re.findall(r"\b(?:V?DEV-[A-Z0-9]+|K\d+)\b", cot):
        if tok not in aliases and tok not in param_names:
            errs.append(f"unknown_entity:{tok}")
    for f in facts:
        if f.get("type") != "knob" or not f.get("dir"):
            continue
        for sent in re.split(r"[。；;！!？?]", cot):
            if f["param"] in sent and f["block"] in sent:
                up, dn = bool(UP.search(sent)), bool(DOWN.search(sent))
                if (f["dir"] > 0 and dn and not up) or (f["dir"] < 0 and up and not dn):
                    errs.append(f"direction_conflict:{f['block']}.{f['param']}")
    if STYLE.search(cot):
        errs.append("style_violation")
    if BRAND.search(cot):
        errs.append("brand_or_pickup")
    if not (80 <= len(cot) <= 1200):
        errs.append(f"length:{len(cot)}")
    return {"pass": not errs, "errors": errs}
