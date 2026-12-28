"""Slot-Stratified GearRAG for Card-Psycho v2 (Zero-GPU <3ms CPU retrieval + Audio CLAP hook).

Retrieves a compact, slot-balanced bank of `Card-Psycho v2` hardware cards for:
  1) Scratch / Turn 1: K=10 slot-stratified cards (amp + cab + drive + requested/adaptive FX)
  2) Multi-Turn Edit: 100% pinned `Cards(current_board)` + intent-triggered 2-4 add/swap candidates
     (including implicit missing-slot detection, e.g. "压缩感再强点" with no compressor -> injects InvadaCompMono & ZamComp!)

Usage:
  python gear_rag.py --card-dir out/cards_v2 --benchmark
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

ROOT = Path("/data/local/guitar_oia_train")
CP = Path(__file__).resolve().parent
if str(CP) not in sys.path:
    sys.path.insert(0, str(CP))

from common import GROUP_ZH, SLOT_ZH, load_jsonl
from psycho_card import AXES, _fmt


# ---------- Ultra-compact lossless RAG card renderer (~130-165 Qwen3 tokens/card) ----------

def _shorten_rag_summary(k: Dict[str, Any]) -> str:
    """Lossless compact knob behavioral summary for multi-card prompt injection."""
    if not k.get("audible"):
        return "极弱"
    if k.get("only_level"):
        d = "↑" if k.get("direction", 1) > 0 else "↓"
        sil = k.get("silent_vals") or []
        cn = k.get("cond_note")
        parts = [f"仅音量{d}"]
        if sil:
            parts.append(f"{_fmt(sil[0])}静音")
        if cn:
            parts.append(cn.replace("低于信号电平", "调低"))
        return "(".join([parts[0], ",".join(parts[1:]) + ")"]) if len(parts) > 1 else parts[0]

    ax_lbl = k.get("axis_label") or AXES.get(k.get("primary_axis", ""), (1, "", "", ""))[1]
    ax_lbl = (
        ax_lbl.replace("调制/声场宽度", "调制/宽度")
        .replace("尾音/回声长度", "尾音/回声长")
        .replace("空间湿润度", "空间湿润")
        .replace("释放恢复时间", "释放恢复")
        .replace("起音瞬态保留", "起音瞬态")
        .replace("饱和/过载", "饱和过载")
    )
    d = k.get("direction", 0)
    arrow = "↑" if d > 0 else ("↓" if d < 0 else "↕")
    span = float(k.get("span", 0.0))
    inten = "弱" if span < 2.2 else ("中" if span < 5.5 else "强")

    meta = [inten]
    if k.get("cond_note"):
        cn = k["cond_note"].replace("低于信号电平", "调低").replace("偏离中位", "偏离默认").replace("在有效频段", "有效")
        meta.append(cn)
    if d < 0:
        # Explicitly keep reverse-direction warning (crucial for threshold / dry_level / low-pass!)
        up_adj = AXES.get(k.get("primary_axis", ""), (1, "", "强", ""))[2]
        if k.get("axis_label") == "起音瞬态保留":
            up_adj = "冲"
        elif k.get("axis_label") == "释放恢复时间":
            up_adj = "慢"
        meta.append(f"反:越小越{up_adj}")

    sides = k.get("side_effects") or []
    kept_sides = []
    for s in sides[:1]:
        s2 = s.replace("饱和/过载", "饱和").replace("调制/声场宽度", "宽晃").replace("尾音/回声长度", "尾音长").replace("空间湿润度", "湿润").replace("低频厚度", "低频").replace("中频咬劲", "中频").replace("动态压实", "压实")
        kept_sides.append(s2)
    if kept_sides:
        meta.append("附" + "/".join(kept_sides))

    # Keep only concise breakpoint/non-monotonic/regime cue (<=24 chars)
    extra = ""
    if k.get("regime"):
        extra = k["regime"].replace("高增益饱和", "高增益").replace("临界微破", "微破")
    else:
        sh = k.get("shape") or ""
        if "非单调" in sh:
            extra = sh.replace("非单调：", "").replace("附近最", "最")
        elif "直通" in sh or "切换" in sh:
            extra = sh
        elif "变化陡" in sh or "才明显起效" in sh:
            sh2 = re.sub(r"^反向（[^）]+），", "", sh)
            extra = sh2.replace("主要在", "").replace("变化陡，", "陡,").replace("以上趋缓", "后缓").replace("以下变化弱，", "以下弱,").replace("才明显起效", "起效")

    out = f"{ax_lbl}{arrow}({','.join(meta)})"
    if extra:
        out += " " + extra[:48]
    return out


def render_rag_card(
    profile: Dict[str, Any],
    include_l0: bool = True,
    alias: Optional[str] = None,
    param_alias: Optional[Dict[str, str]] = None,
    max_knobs: int = 6,
) -> str:
    """Compact ~130-165 token Line-DSL Card-Psycho v2 tailored for multi-card GearRAG context."""
    pa = param_alias or {}
    name = alias or profile["name"]
    ch = "单声道" if profile["io"]["out"] == 1 else "立体声"
    slot_lbl = SLOT_ZH.get(profile.get("slot", ""), GROUP_ZH.get(profile["group"], profile["group"]))

    hdr = [slot_lbl if include_l0 else GROUP_ZH.get(profile["group"], profile["group"]), ch]
    if include_l0 and profile.get("l0_desc"):
        hdr.append(profile["l0_desc"])
    if profile.get("topology_hints"):
        th = profile["topology_hints"][0]
        if "独立箱体" in th:
            hdr.append("独立箱体,接箱头后")
        elif "自带箱体" in th:
            hdr.append("自带箱体滚降")
        elif "失真/箱头之后" in th:
            hdr.append("置失真/箱头后")
        elif "前端" in th:
            hdr.append("常置链首")

    tags = "、".join(profile.get("character_tags") or [])
    l1_prose = (profile.get("l1_audio_prose") or "").strip()
    l1_role = (profile.get("l1_best_role") or "").strip()
    if l1_prose:
        lines = [f"# {name} [{'|'.join(hdr)}]"]
        role_s = f"；适:{l1_role}" if l1_role else ""
        lines.append(f"# 听感:{l1_prose}{role_s}")
    else:
        lines = [f"# {name} [{'|'.join(hdr)}] {tags}"]

    req_en_sym = (profile.get("requires_enable") or {}).get("symbol")
    core_set = {s.lower() for s in (profile.get("core_knobs") or [])}

    active, omit = [], []
    for k in profile["knobs"]:
        if k.get("audible") or k["symbol"] == req_en_sym:
            active.append(k)
        else:
            omit.append(k)

    use_core_boost = len(active) > max_knobs and bool(core_set)
    active.sort(
        key=lambda k: (
            0 if k["symbol"] == req_en_sym else 1,
            0 if (use_core_boost and k["symbol"].lower() in core_set) else 1,
            1 if k.get("only_level", False) else 0,
            -k.get("span", 0.0),
        )
    )
    shown = active[:max_knobs]
    omit = active[max_knobs:] + omit

    lines.append(f"{name}(")
    for k in shown:
        nm = pa.get(k["symbol"], k["symbol"])
        rng_s = "开关" if k.get("type") == "toggle" else f"{_fmt(k['min'])}..{_fmt(k['max'])}"
        u = f" 禁:{','.join(_fmt(x) for x in k['unsafe_values'])}" if k.get("unsafe_values") else ""
        summ = _shorten_rag_summary(k)
        lines.append(f"  {nm}={_fmt(k['default'])}, # [{rng_s}{u}] {summ}")
    if omit:
        omit_s = ",".join(f"{pa.get(k['symbol'], k['symbol'])}" for k in omit[:5])
        if len(omit) > 5:
            omit_s += f" 等{len(omit)}项"
        lines.append(f"  # 其余默认:{omit_s}")
    lines.append(")")
    return "\n".join(lines)


# ---------- Lightweight Intent & Acoustic Query Parser (<0.2ms CPU) ----------

_SLOT_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "comp": ("压缩", "压实", "动态压", "动态稳", "放克", "funk", "slap", "击弦", "延音平", "compressor", "comp"),
    "gate": ("噪声门", "噪音门", "降噪", "底噪", "切干", "停顿干净", "gate", "chug", "djent", "重金属", "死核"),
    "eq_filter": ("均衡", "eq", "高通", "低通", "滤波", "filter", "auto-wah", "自动哇", "哇音", "wah", "切低", "切高", "扫频"),
    "reverb": ("混响", "空间", "厅堂", "板式", "房间", "弹簧", "氛围", "余韵", "教堂", "shimmer", "reverb", "plate", "hall", "room", "湿润", "开阔", "飘渺"),
    "delay": ("延迟", "回声", "磁带", "echo", "delay", "slapback", "pingpong", "乒乓", "节奏回声", "颗粒延迟", "重复"),
    "mod_pitch": ("合唱", "镶边", "相位", "颤音", "移调", "降调", "八度", "和声", "微调音高", "加倍", "宽广", "摇曳", "波动", "晃动", "水波", "chorus", "flanger", "phaser", "tremolo", "vibe", "whammy", "octaver", "pitch", "detune", "harmoniz", "capo", "drop"),
    "drive": ("过载", "失真", "法兹", "fuzz", "推子", "激励", "boost", "drive", "overdrive", "distortion", "crunch", "颗粒", "咆哮", "沙砾", "ts9", "tubescreamer", "rat", "ds1", "sd1", "muff", "bigmuff", "klon", "centaur", "ojd", "ocd", "金属单块"),
    "amp": ("箱头", "前级", "音箱", "amp", "preamp", "plexi", "jcm", "marshall", "vox", "ac30", "fender", "twin", "bassman", "svt", "ampeg", "alembic", "mesa", "清音", "过载", "高增益", "金属", "摇滚", "布鲁斯", "爵士", "布鲁斯"),
    "cab": ("箱体", "cab", "4x12", "2x12", "1x15", "喇叭", "箱声"),
}

_ADD_RE = re.compile(r"(加个|加上|加一个|加点|加些|加一|增加|补个|补上|添个|接入|来个|来点|给它加|挂个|串个|前面加|后面加|最前面加|链首加|链尾加)")
_SWAP_RE = re.compile(r"(换个|换成|换一台|换掉|改用|替换|换一个|换款|改换成)")
_REMOVE_RE = re.compile(r"(不要|去掉|移除|删掉|关掉|取消|去个|别要|无混响|不要混响|零混响)")
_BASS_RE = re.compile(r"(电贝斯|贝斯|bass|slap|指弹贝斯|svt|4弦|5弦|低音吉他)", re.I)

# Acoustic target direction cues -> aligned with 11 psycho_vec axes
_AXIS_CUES: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]] = {
    "saturation": (
        ("高增益", "金属", "重失真", "法兹", "fuzz", "凶猛", "炸裂", "浓烈", "粗粝", "失真", "过载", "crunch", "颗粒", "饱和", "脏", "摇滚", "主音", "solo", "推狠"),
        ("清音", "干净", "纯净", "透明", "无失真", "爵士", "jazz", "清澈", "放克", "funk", "木吉他感", "清爽"),
    ),
    "brightness": (
        ("明亮", "亮", "清脆", "通透", "穿透", "高频", "脆亮", "玻璃", "铃铛", "单线圈", "sharp", "bright", "切音", "现代"),
        ("暗", "温暖", "暖厚", "圆润", "柔和", "闷", "爵士", "jazz", "复古", "厚暖", "dark", "warm", "毛刺少"),
    ),
    "low_weight": (
        ("低频厚", "厚实", "厚重", "浑厚", "低音重", "贝斯", "bass", "沉重", "饱满", "下潜", "重型", "chug", "doom", "stoner"),
        ("低频收紧", "紧致", "干脆", "利落", "紧薄", "不糊", "干净低频", "切低", "放克", "funk", "单线圈"),
    ),
    "mid_presence": (
        ("中频", "咬劲", "靠前", "穿透", "英伦", "marshall", "plexi", "tubescreamer", "ts", "主音", "solo", "日系", "摇滚"),
        ("凹中频", "挖中频", "scoop", "美式金属", "mesa", "新金属", "现代金属"),
    ),
    "compression": (
        ("压缩", "压实", "放克", "funk", "slap", "均匀", "紧实延音", "动态稳"),
        ("开放", "动态大", "松弛", "自然动态"),
    ),
    "space_wet": (
        ("混响", "空间", "湿润", "湿", "氛围", "厅堂", "板式", "房间", "教堂", "飘渺", "ambient", "shoegaze", "后摇", "延迟", "回声", "余韵"),
        ("干声", "干爽", "贴脸", "直接", "无混响", "不要混响", "干脆", "紧凑"),
    ),
    "tail_length": (
        ("尾音长", "长混响", "大厅", "教堂", "大气", "氛围", "后摇", "shoegaze", "长延迟", "回声长", "shimmer"),
        ("短混响", "短空间", "紧凑", "房间", "贴脸", "干爽", "slapback", "不拖沓"),
    ),
    "mod_width": (
        ("合唱", "镶边", "相位", "颤音", "宽广", "立体声", "摇曳", "水波", "飘", "chorus", "flanger", "phaser", "tremolo", "dream", "梦幻"),
        ("单声道", "集中", "直给", "贴脸", "紧凑", "稳"),
    ),
}

# Explicit hardware/style alias tokens for L0 lexical recall (disabled cleanly when include_l0=False!)
_STYLE_HINTS: List[Tuple[str, Tuple[str, ...]]] = [
    (r"(ac30|vox|英伦清音|钟鸣|铃铛|jangle)", ("GxCabAC30", "GxUVox720k", "GxVMK2", "GxBlueAmp")),
    (r"(mesa|rectifier|美式金属|凹中频|重型金属|金属|metal|djent|chug|死核|重失真)", ("GxCabMesa", "GxCabHighGain", "GxUltraCab", "GxMetalAmp", "GxEpic", "GxCreamMachine", "CollisionDrive", "abGate")),
    (r"(marshall|plexi|jcm|800|英伦摇滚|经典摇滚|硬摇|摇滚|rock|crunch|过载|主音|solo)", ("GxPlexi", "GxSupersonic", "GxCreamMachine", "GxHotBox", "GxJcm800Pre", "GxCabMarshall", "GxUltraCab")),
    (r"(fender|twin|美式清音|清音|干净|玻璃|surf|funk|放克|蓝调|布鲁斯|blues|爵士|jazz|清脆|流行|pop|indie)", ("GxSupersonic", "GxBlueAmp", "GxMicroAmp", "GxCabTwin", "GxCabBassman", "GxUltraCab")),
    (r"(svt|ampeg|alembic|贝斯|bass|slap)", ("GxSVT", "GxVBassPreAmp", "GxAlembic", "GxCabBass15", "GxCabBassman", "GxUltraCab")),
    (r"(fuzz|法兹|muff|墙音|stoner|doom|迷幻|shoegaze)", ("OpenBigMuff", "dm-Fuzz", "GxSuperFuzz", "GxSunFace", "GxVintageFuzz", "GxVoodooFuzz")),
    (r"(tubescreamer|ts9|ts808|推子|中频过载|绿色过载)", ("dm-TubeScreamer", "dm-SD1", "ChowCentaur", "CollisionDrive", "GxEternity")),
    (r"(rat|ds1|sd1|shred|日系|朋克|punk|crunchy|失真单块|失真)", ("dm-Rat", "dm-DS1", "dm-SD1", "dm-Shredmaster", "SchrammelOJD", "GxSaturator", "MetalTone")),
    (r"(板式|plate)", ("DragonflyPlate", "CapsPlateX2")),
    (r"(大厅|厅堂|hall|教堂|shimmer|后摇|氛围|ambient)", ("DragonflyHall", "Shiroverb", "MVerb", "dm-Reverb", "reverb")),
    (r"(房间|room|小空间|自然空间)", ("DragonflyRoom", "DragonflyER", "Roomy")),
    (r"(磁带|space\s*echo|tape|复古延迟)", ("dm-SpaceEcho", "Modulay", "BollieDelay", "TapStereoEcho")),
    (r"(乒乓|ping\s*pong|立体声延迟|节奏延迟)", ("TapStereoEcho", "BollieDelay", "PingPongPan", "CapsScape", "InvadaDelaySum")),
    (r"(合唱|chorus|flanger|镶边)", ("TapChorusFlanger", "CsChorus1", "TripleChorus")),
    (r"(相位|phaser)", ("InvadaPhaserStereo", "CapsPhaserII", "CsPhaser1")),
    (r"(颤音|tremolo)", ("TapTremolo",)),
    (r"(哇音|wah|auto\s*wah|滤波|envelope)", ("AutoWah", "CapsAutoFilter", "Filta")),
    (r"(压缩|comp)", ("InvadaCompMono", "ZamComp")),
    (r"(噪声门|降噪|gate)", ("abGate", "GxSlowGear")),
    (r"(均衡|eq|高通|低通)", ("X42EqMono", "ZamEQ2", "Kuiza", "HighPassFilter", "LowPassFilter")),
    (r"(八度|降调|移调|和声|octav|drop|capo|whammy|detune)", ("dm-Octaver", "Drop", "Capo", "SuperWhammy", "MdaDetune", "Harmonizer2")),
]


def parse_query_intent(text: str, instrument: str = "guitar") -> Dict[str, Any]:
    tl = (text or "").lower()
    is_bass = ("bass" in (instrument or "").lower()) or bool(_BASS_RE.search(tl))
    explicit_slots: Set[str] = set()
    for sl, kws in _SLOT_KEYWORDS.items():
        if any(kw in tl for kw in kws):
            explicit_slots.add(sl)

    # Check if user explicitly asks to remove a slot (so we don't retrieve it for addition!)
    removed_slots: Set[str] = set()
    if _REMOVE_RE.search(tl):
        for sl in ("reverb", "delay", "mod_pitch", "comp", "gate", "drive", "eq_filter"):
            if sl in explicit_slots and re.search(r"(不要|去掉|移除|删掉|关掉|取消|无|零).{0,6}(" + "|".join(re.escape(k) for k in _SLOT_KEYWORDS[sl][:6]) + ")", tl):
                removed_slots.add(sl)

    target_z: Dict[str, float] = {}
    for ax, (pos_kws, neg_kws) in _AXIS_CUES.items():
        p_hit = sum(1 for k in pos_kws if k in tl)
        n_hit = sum(1 for k in neg_kws if k in tl)
        if p_hit > n_hit:
            target_z[ax] = min(2.0, 0.8 + 0.4 * (p_hit - n_hit))
        elif n_hit > p_hit:
            target_z[ax] = -min(2.0, 0.8 + 0.4 * (n_hit - p_hit))

    style_boost: Set[str] = set()
    for pat, devs in _STYLE_HINTS:
        if re.search(pat, tl, re.I):
            style_boost.update(devs)

    return {
        "text": text,
        "is_bass": is_bass,
        "explicit_slots": explicit_slots,
        "removed_slots": removed_slots,
        "want_add": bool(_ADD_RE.search(tl)),
        "want_swap": bool(_SWAP_RE.search(tl)),
        "want_remove": bool(_REMOVE_RE.search(tl)),
        "target_z": target_z,
        "style_boost": style_boost,
    }


class SlotStratifiedGearRAG:
    """Fast CPU Slot-Stratified Retriever over Card-Psycho v2 profiles + L3 vectors."""

    def __init__(self, card_dir: str | Path = ROOT / "card_pipeline" / "out" / "cards_v2"):
        self.card_dir = Path(card_dir)
        self.profiles: List[Dict[str, Any]] = load_jsonl(self.card_dir / "profiles_psycho.jsonl")
        self.by_name: Dict[str, Dict[str, Any]] = {p["name"]: p for p in self.profiles}
        self.by_lower: Dict[str, Dict[str, Any]] = {p["name"].lower(): p for p in self.profiles}
        self.by_slot: Dict[str, List[str]] = defaultdict(list)
        for p in self.profiles:
            self.by_slot[p["slot"]].append(p["name"])

        # Normalize 11D psychoacoustic vectors WITHIN EACH SLOT (prevents extreme outliers dominating!)
        self.ax_keys = list(AXES.keys())
        Z_raw = np.array([[float(p["default_psycho"].get(k, 0.0)) for k in self.ax_keys] for p in self.profiles], dtype=np.float32)
        self.z_mu = Z_raw.mean(axis=0)
        self.z_sd = Z_raw.std(axis=0) + 1e-5
        self.Z_norm = (Z_raw - self.z_mu) / self.z_sd
        self.idx_by_name = {p["name"]: i for i, p in enumerate(self.profiles)}

        self.Z_slot = np.zeros_like(Z_raw)
        for sl, nms in self.by_slot.items():
            idxs = [self.idx_by_name[n] for n in nms]
            sub = Z_raw[idxs]
            mu_s = sub.mean(axis=0)
            sd_s = sub.std(axis=0)
            sd_s = np.where(sd_s < 1e-3, 1.0, sd_s)
            self.Z_slot[idxs] = (sub - mu_s) / sd_s

        # Precompute controllable axes per device (from Card-Psycho v2 audible knobs — domain-agnostic!)
        self.ctrl_axes: Dict[str, Set[str]] = {}
        self.n_audible_knobs: Dict[str, int] = {}
        for p in self.profiles:
            nm = p["name"]
            cax = {k.get("primary_axis", "") for k in p["knobs"] if k.get("audible") and not k.get("only_level")}
            self.ctrl_axes[nm] = {a for a in cax if a}
            self.n_audible_knobs[nm] = sum(1 for k in p["knobs"] if k.get("audible"))

        # Precompute searchable text, TF-IDF vectors (full L0+L1 vs blind L1-only), & strict bass-only affinity
        self.doc_text: Dict[str, str] = {}
        self.doc_l1_only: Dict[str, str] = {}
        self.is_bass_dev: Dict[str, bool] = {}
        for p in self.profiles:
            nm = p["name"]
            nl = nm.lower()
            # Only flag dedicated bass amps/cabs as bass-exclusive (never dual-use guitar/bass FX or Bassman!)
            self.is_bass_dev[nm] = any(k in nl for k in ("vbass", "bass15", "svt", "alembic"))
            l1_part = " ".join([
                (p.get("l1_audio_prose") or "").lower(),
                (p.get("l1_best_role") or "").lower(),
                " ".join(p.get("character_tags") or []).lower(),
                " ".join(p.get("topology_hints") or []).lower(),
                " ".join((k.get("axis_label") or "") for k in p["knobs"] if k.get("audible")),
            ])
            l0_m = p.get("l0_meta") or {}
            l0_part = " ".join([
                nm.lower(),
                (p.get("l0_desc") or "").lower(),
                (l0_m.get("archetype") or "").lower(),
                (l0_m.get("styles") or "").lower(),
                (l0_m.get("artists") or "").lower(),
                " ".join(k["symbol"].lower() for k in p["knobs"] if k.get("audible")),
            ])
            self.doc_l1_only[nm] = l1_part
            self.doc_text[nm] = (l0_part + " " + l1_part).strip()

        self._idf_full, self._vec_full = self._build_tfidf({p["name"]: self.doc_text[p["name"]] for p in self.profiles})
        self._idf_l1, self._vec_l1 = self._build_tfidf({p["name"]: self.doc_l1_only[p["name"]] for p in self.profiles})

        # Load optional L3 CLAP audio prototypes for audio-to-tone retrieval
        self.clap_audio: Optional[np.ndarray] = None
        l3_p = self.card_dir / "l3_embeddings.npz"
        if l3_p.exists():
            d3 = np.load(l3_p, allow_pickle=True)
            nm3 = list(d3["names"])
            mat = d3["clap_audio"]
            aligned = np.zeros((len(self.profiles), mat.shape[1]), dtype=np.float32)
            for j, n in enumerate(nm3):
                if n in self.idx_by_name:
                    aligned[self.idx_by_name[n]] = mat[j]
            self.clap_audio = aligned

    @staticmethod
    def _tokenize_hybrid(text: str) -> List[str]:
        """Fast Chinese char-2/3-gram + English word tokenizer for zero-GPU TF-IDF card retrieval."""
        tl = (text or "").lower()
        toks: List[str] = re.findall(r"[a-z0-9][a-z0-9\-_]{1,}", tl)
        for seg in re.findall(r"[\u4e00-\u9fff]{2,}", tl):
            n = len(seg)
            for i in range(n - 1):
                toks.append(seg[i : i + 2])
            for i in range(n - 2):
                toks.append(seg[i : i + 3])
        return toks

    def _build_tfidf(self, docs: Dict[str, str]) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
        df: Counter = Counter()
        tfs: Dict[str, Counter] = {}
        for nm, txt in docs.items():
            c = Counter(self._tokenize_hybrid(txt))
            tfs[nm] = c
            for tok in c:
                df[tok] += 1
        N = max(len(docs), 1)
        idf = {tok: math.log((N + 1.0) / (cnt + 1.0)) + 1.0 for tok, cnt in df.items()}
        vecs: Dict[str, Dict[str, float]] = {}
        for nm, c in tfs.items():
            v = {tok: (1.0 + math.log(cnt)) * idf[tok] for tok, cnt in c.items()}
            norm = math.sqrt(sum(val * val for val in v.values())) + 1e-9
            vecs[nm] = {tok: val / norm for tok, val in v.items()}
        return idf, vecs

    def _tfidf_sim(self, query_text: str, name: str, include_l0: bool) -> float:
        idf = self._idf_full if include_l0 else self._idf_l1
        dvec = self._vec_full[name] if include_l0 else self._vec_l1[name]
        if not dvec:
            return 0.0
        qc = Counter(self._tokenize_hybrid(query_text))
        if not qc:
            return 0.0
        q_norm_sq = 0.0
        dot = 0.0
        for tok, cnt in qc.items():
            w = (1.0 + math.log(cnt)) * idf.get(tok, 1.0)
            q_norm_sq += w * w
            if tok in dvec:
                dot += w * dvec[tok]
        return dot / (math.sqrt(q_norm_sq) + 1e-9)

    def resolve_name(self, name: str) -> Optional[str]:
        if name in self.by_name:
            return name
        p = self.by_lower.get((name or "").lower())
        return p["name"] if p else None

    def _score_device(self, name: str, intent: Dict[str, Any], include_l0: bool = True) -> float:
        p = self.by_name[name]
        i = self.idx_by_name[name]
        sc = 0.0

        # 1) Within-slot bounded target-point acoustic alignment (avoids extreme outlier domination!)
        sl = p["slot"]
        rel_axes = {
            "cab": {"brightness", "low_weight", "mid_presence"},
            "reverb": {"space_wet", "tail_length", "tail_tone", "brightness", "mod_width"},
            "delay": {"space_wet", "tail_length", "tail_tone", "brightness", "mod_width"},
            "mod_pitch": {"mod_width", "mod_rate", "brightness", "low_weight"},
            "comp": {"compression", "transient_punch"},
            "gate": {"compression", "transient_punch"},
        }.get(sl)
        cax = self.ctrl_axes[name]
        for ax, w in intent["target_z"].items():
            if rel_axes is not None and ax not in rel_axes:
                continue
            if ax in self.ax_keys:
                j = self.ax_keys.index(ax)
                z_s = float(np.clip(self.Z_slot[i, j], -2.2, 2.2))
                # Target operating point in within-slot std units (soft Gaussian proximity, not unbounded linear!)
                t_z = float(np.clip(0.85 * w, -1.65, 1.65))
                sc += 0.65 * math.exp(-0.5 * ((z_s - t_z) / 0.95) ** 2) - 0.14 * abs(z_s - t_z)
                # Controllability bonus: device has an audible knob on the requested axis!
                if ax in cax:
                    sc += 0.30

        # General tone-shaping versatility (multi-knob amps/cabs beat 1-knob rigid devices on open prompts)
        if sl == "amp":
            sc += 0.22 * min(len(cax), 5)
        elif sl == "cab":
            sc += 0.40 * min(len(cax), 5)

        # 2) Instrument affinity (bass vs guitar)
        if intent["is_bass"]:
            if self.is_bass_dev[name]:
                sc += 3.2
            elif sl in ("amp", "cab"):
                sc -= 0.4
        else:
            if self.is_bass_dev[name] and sl in ("amp", "cab") and "bassman" not in name.lower():
                sc -= 2.6

        # 3) Direct name / style-prior hit (only active when include_l0=True)
        if include_l0:
            if name.lower() in intent["text"].lower():
                sc += 8.0
            if name in intent["style_boost"]:
                sc += 1.8

        # 4) IDF-weighted L0+L1 (or blind L1-only when include_l0=False) semantic TF-IDF cosine similarity!
        sim = self._tfidf_sim(intent["text"], name, include_l0=include_l0)
        sc += (4.8 if include_l0 else 4.2) * sim

        # 5) Slight preference against default-bypass or niche weird/pitch-shift FX unless explicitly matched
        if p.get("requires_enable") and name not in intent["style_boost"]:
            sc -= 0.3
        if name in ("Shiroverb", "Freaktail", "avocado", "paranoia", "floaty", "Capo", "Drop", "SuperWhammy", "Harmonizer2", "dm-Octaver", "MdaDetune", "GxMultiBandDist") and name not in intent["style_boost"]:
            sc -= 1.1
        return sc

    def _select_diverse_in_slot(
        self,
        slot: str,
        q: int,
        intent: Dict[str, Any],
        include_l0: bool,
        already: Set[str],
    ) -> List[str]:
        """MMR-diversified top-q selection within a slot so amp/drive candidates span distinct voicings."""
        cands = [nm for nm in self.by_slot[slot] if nm not in already]
        base_sc = {nm: self._score_device(nm, intent, include_l0=include_l0) for nm in cands}
        picked: List[str] = []
        div_w = 0.55 if slot in ("amp", "drive", "reverb") else 0.25
        while len(picked) < q and cands:
            if not picked:
                best = max(cands, key=lambda nm: base_sc[nm])
            else:
                def _mmr(nm: str) -> float:
                    v = self.Z_slot[self.idx_by_name[nm]]
                    vn = float(np.linalg.norm(v)) + 1e-6
                    max_sim = max(
                        float(np.dot(v, self.Z_slot[self.idx_by_name[p]])) / (vn * (float(np.linalg.norm(self.Z_slot[self.idx_by_name[p]])) + 1e-6))
                        for p in picked
                    )
                    return base_sc[nm] - div_w * max(0.0, max_sim)
                best = max(cands, key=_mmr)
            picked.append(best)
            cands.remove(best)
        return picked

    def retrieve_scratch(
        self,
        query: str,
        instrument: str = "guitar",
        k: int = 10,
        include_l0: bool = True,
        must_include: Optional[Sequence[str]] = None,
        rng: Optional[random.Random] = None,
    ) -> List[str]:
        intent = parse_query_intent(query, instrument=instrument)
        ex = intent["explicit_slots"] - intent["removed_slots"]

        want_high_gain = intent["target_z"].get("saturation", 0.0) >= 1.55
        want_dry = intent["target_z"].get("space_wet", 0.0) < -0.5 or ("reverb" in intent["removed_slots"])

        # Adaptive stratified quotas: K=9 (compact 2-amp) vs K>=11 (broader 3-amp + 2-cab + 2-3 drive selection!)
        quotas: Dict[str, int] = {
            "amp": 3 if k >= 11 else 2,
            "cab": (2 if not intent["is_bass"] else 1) if k >= 11 else 1,
            "drive": 1 if (intent["is_bass"] or intent["target_z"].get("saturation", 0.0) < -0.5) else (3 if k >= 12 else 2),
            "comp": 1,
            "eq_filter": 1 if "eq_filter" in ex else 0,
            "reverb": 0 if want_dry else (2 if ("reverb" in ex or k >= 12) else 1),
            "delay": 1,
            "mod_pitch": 1,
            "gate": 1 if ("gate" in ex or want_high_gain) else 0,
        }
        if "reverb" in ex and not want_dry and k >= 10:
            quotas["reverb"] = 2

        # Fill remaining quota up to k in balanced musical priority order
        fill_order = ["amp", "drive", "cab", "reverb", "eq_filter", "comp", "delay", "mod_pitch"]
        while sum(quotas.values()) < k:
            progressed = False
            for sl in fill_order:
                if sum(quotas.values()) >= k:
                    break
                if sl == "reverb" and want_dry:
                    continue
                cap = (4 if k >= 12 else 2) if sl in ("amp", "drive") else (2 if sl in ("cab", "reverb") else 1)
                if quotas.get(sl, 0) < min(cap, len(self.by_slot[sl])):
                    quotas[sl] = quotas.get(sl, 0) + 1
                    progressed = True
            if not progressed:
                break

        # Trim if over k (protect amp>=2/3, cab>=1, drive>=1, reverb>=1 and explicitly requested slots!)
        trim_order = ["drive", "eq_filter", "delay", "mod_pitch", "gate", "comp", "reverb", "cab", "amp"]
        while sum(quotas.values()) > k:
            trimmed = False
            for sl in trim_order:
                if sum(quotas.values()) <= k:
                    break
                amp_min = 3 if k >= 11 else 2
                min_q = amp_min if sl == "amp" else (1 if (sl in ex or sl in ("cab", "drive", "comp", "reverb") and not (sl == "reverb" and want_dry)) else 0)
                if quotas.get(sl, 0) > min_q:
                    quotas[sl] -= 1
                    trimmed = True
            if not trimmed:
                for sl in ("amp", "drive", "cab", "reverb", "delay", "mod_pitch", "comp"):
                    if sum(quotas.values()) <= k:
                        break
                    if quotas.get(sl, 0) > 1:
                        quotas[sl] -= 1
                        trimmed = True
            if not trimmed:
                break

        # Score and MMR-select top diverse devices per slot
        selected: List[str] = []
        selected_set: Set[str] = set()
        for sl, q in quotas.items():
            if q <= 0:
                continue
            for nm in self._select_diverse_in_slot(sl, q, intent, include_l0=include_l0, already=selected_set):
                selected.append(nm)
                selected_set.add(nm)

        # Training-only GT coverage injection (replaces lowest-score same-slot distractor, then shuffles!)
        if must_include:
            must_res = [r for m in must_include if (r := self.resolve_name(m)) is not None]
            must_set = set(must_res)
            for nm in must_res:
                if nm in selected_set:
                    continue
                sl = self.by_name[nm]["slot"]
                # Prefer replacing a non-must device in the same slot; else global lowest non-must
                same_slot_disp = [x for x in selected if x not in must_set and self.by_name[x]["slot"] == sl]
                if same_slot_disp:
                    victim = min(same_slot_disp, key=lambda x: self._score_device(x, intent, include_l0=include_l0))
                    selected[selected.index(victim)] = nm
                    selected_set.remove(victim)
                    selected_set.add(nm)
                elif len(selected) >= k:
                    any_disp = [x for x in selected if x not in must_set]
                    if any_disp:
                        victim = min(any_disp, key=lambda x: self._score_device(x, intent, include_l0=include_l0))
                        selected[selected.index(victim)] = nm
                        selected_set.remove(victim)
                        selected_set.add(nm)
                    else:
                        selected.append(nm)
                        selected_set.add(nm)
                else:
                    selected.append(nm)
                    selected_set.add(nm)

        if rng is not None:
            rng.shuffle(selected)
        else:
            # Deterministic query-seeded shuffle matching SFT training order (prevents consecutive same-slot card stacking!)
            random.Random(sum(ord(ch) * (idx + 1) for idx, ch in enumerate(query)) & 0xFFFFFFFF).shuffle(selected)
        return selected

    def retrieve_multiturn(
        self,
        query: str,
        cur_plugins: Sequence[str],
        instrument: str = "guitar",
        k_add: int = 3,
        max_total: int = 10,
        include_l0: bool = True,
        include_distractors: int = 0,
        must_include: Optional[Sequence[str]] = None,
        rng: Optional[random.Random] = None,
    ) -> List[str]:
        """Multi-turn retrieval: 100% pins current board + triggers add/swap candidates when needed."""
        intent = parse_query_intent(query, instrument=instrument)
        pinned: List[str] = []
        pinned_set: Set[str] = set()
        cur_slots: Set[str] = set()
        for raw_nm in cur_plugins:
            rn = self.resolve_name(raw_nm)
            if rn and rn not in pinned_set:
                pinned.append(rn)
                pinned_set.add(rn)
                cur_slots.add(self.by_name[rn]["slot"])

        # Determine which candidate slots to retrieve incrementally
        cand_slots: List[str] = []
        active_ex = intent["explicit_slots"] - intent["removed_slots"]

        # 1) Missing-slot capability gap (e.g. "压缩感再强点" or "加个压缩" when board has NO comp!)
        for sl in ("comp", "gate", "reverb", "delay", "mod_pitch", "eq_filter", "drive", "cab", "amp"):
            if sl in active_ex and sl not in cur_slots:
                cand_slots.append(sl)

        # 2) Explicit add or swap intent on an existing slot (e.g. "换个更凶的箱头", "加个推子")
        if intent["want_add"] or intent["want_swap"]:
            for sl in active_ex:
                if sl not in cand_slots:
                    cand_slots.append(sl)
            if not cand_slots:
                # Generic swap/add without clear slot keyword -> infer from acoustic axes
                if intent["target_z"].get("saturation", 0) > 0:
                    cand_slots.extend(["drive", "amp"])
                elif intent["target_z"].get("space_wet", 0) > 0:
                    cand_slots.extend(["reverb", "delay"])
                elif intent["target_z"].get("compression", 0) > 0:
                    cand_slots.append("comp")
                elif intent["target_z"].get("mod_width", 0) > 0:
                    cand_slots.append("mod_pitch")
                else:
                    cand_slots.extend(["amp", "drive", "eq_filter"])

        extras: List[str] = []
        extras_set: Set[str] = set(pinned_set)
        budget = max(0, min(k_add, max_total - len(pinned)))

        if cand_slots and budget > 0:
            # Round-robin across requested candidate slots so multi-slot adds get covered
            ranked_by_sl = {
                sl: [nm for nm in sorted(self.by_slot[sl], key=lambda x: -self._score_device(x, intent, include_l0=include_l0)) if nm not in extras_set]
                for sl in cand_slots
            }
            ptr = {sl: 0 for sl in cand_slots}
            while len(extras) < budget:
                progressed = False
                for sl in cand_slots:
                    if len(extras) >= budget:
                        break
                    lst = ranked_by_sl[sl]
                    if ptr[sl] < len(lst):
                        nm = lst[ptr[sl]]
                        ptr[sl] += 1
                        if nm not in extras_set:
                            extras.append(nm)
                            extras_set.add(nm)
                            progressed = True
                if not progressed:
                    break

        # Optional training distractors on pure-edit turns so model learns NOT to blindly add every card in context
        if include_distractors > 0 and len(extras) == 0 and len(pinned) < max_total:
            n_dist = min(include_distractors, max_total - len(pinned))
            pool = [nm for nm in self.by_name if nm not in extras_set]
            if rng is not None:
                chosen = rng.sample(pool, min(n_dist, len(pool)))
            else:
                chosen = sorted(pool, key=lambda x: -self._score_device(x, intent, include_l0=include_l0))[:n_dist]
            for nm in chosen:
                extras.append(nm)
                extras_set.add(nm)

        selected = pinned + extras
        selected_set = set(selected)

        # Training-only GT coverage injection (never drop pinned current board!)
        if must_include:
            must_res = [r for m in must_include if (r := self.resolve_name(m)) is not None]
            must_set = set(must_res)
            for nm in must_res:
                if nm in selected_set:
                    continue
                if len(selected) < max_total:
                    selected.append(nm)
                    selected_set.add(nm)
                else:
                    disp = [x for x in selected if x not in pinned_set and x not in must_set]
                    if disp:
                        victim = disp[-1]
                        selected[selected.index(victim)] = nm
                        selected_set.remove(victim)
                        selected_set.add(nm)
                    else:
                        selected.append(nm)
                        selected_set.add(nm)

        if rng is not None:
            # Keep pinned board cards mixed with extras during training so position isn't a shortcut
            rng.shuffle(selected)
        return selected

    def retrieve_by_audio(self, clap_emb: np.ndarray, k: int = 8) -> List[str]:
        """L3 CLAP audio-to-tone retrieval hook (512D normalized cosine similarity)."""
        if self.clap_audio is None:
            return []
        q = np.asarray(clap_emb, dtype=np.float32).reshape(-1)
        q = q / (float(np.linalg.norm(q)) + 1e-9)
        sims = self.clap_audio @ q
        order = np.argsort(-sims)[:k]
        return [self.profiles[int(i)]["name"] for i in order]

    def format_card_bank(
        self,
        names: Sequence[str],
        include_l0: bool = True,
        max_knobs: int = 6,
    ) -> str:
        blocks = [render_rag_card(self.by_name[nm], include_l0=include_l0, max_knobs=max_knobs) for nm in names if nm in self.by_name]
        return "\n".join(blocks)


def run_benchmark(card_dir: Path):
    rag = SlotStratifiedGearRAG(card_dir)
    d8 = ROOT / "dataset" / "v8_multiturn_sp_dsl"

    # Load tokenizer for exact token budget measurement
    tok = None
    for mp in (ROOT / "checkpoints" / "qwen3_0.6b_grpo_v9_llm_user", Path("/data/local/models/Qwen3-0.6B")):
        if mp.exists():
            try:
                from transformers import AutoTokenizer
                tok = AutoTokenizer.from_pretrained(str(mp))
                break
            except Exception:
                pass

    # 1) Scratch Single-Turn Test (n=359)
    st_rows = load_jsonl(d8 / "test_single_turn.jsonl")
    t0 = time.time()
    slot_cov_hits, exact_hits, exact_tot = 0, 0, 0
    tok_lens_st = []
    for r in st_rows:
        inst = "bass" if "bass" in str(r.get("instrument_family", "")).lower() else "guitar"
        got = rag.retrieve_scratch(r["user_prompt"], instrument=inst, k=10, include_l0=True)
        got_set = set(got)
        got_slots = {rag.by_name[n]["slot"] for n in got}
        gt_plgs = [rag.resolve_name(b["plugin"]) for b in r["target_pedalboard_json"]["blocks"]]
        gt_plgs = [p for p in gt_plgs if p]
        gt_slots = {rag.by_name[p]["slot"] for p in gt_plgs}
        if gt_slots.issubset(got_slots):
            slot_cov_hits += 1
        for p in gt_plgs:
            exact_tot += 1
            if p in got_set:
                exact_hits += 1
        if tok is not None:
            tok_lens_st.append(len(tok.encode(rag.format_card_bank(got), add_special_tokens=False)))
    st_ms = 1000.0 * (time.time() - t0) / max(len(st_rows), 1)
    print(f"=== GearRAG BENCHMARK (ZERO-PEEKING TEST) ===")
    print(f"[ST Scratch n={len(st_rows)}, K=10] Full-Slot-Coverage={100*slot_cov_hits/len(st_rows):.1f}% | Exact-Plugin-Recall={100*exact_hits/max(exact_tot,1):.1f}% | latency={st_ms:.2f}ms/q")
    if tok_lens_st:
        s = sorted(tok_lens_st)
        print(f"  ST Bank Tokens (K=10): mean={sum(s)/len(s):.0f} median={s[len(s)//2]} p95={s[int(0.95*len(s))]} max={s[-1]}")

    # 2) Multi-Turn Test (n=214)
    mt_rows = load_jsonl(d8 / "test_multi_turn.jsonl")
    t0 = time.time()
    mt_all_slot_cov, mt_new_slot_cov, mt_new_tot = 0, 0, 0
    mt_pin_ok, mt_tok_lens = 0, []
    for r in mt_rows:
        inst = "bass" if "bass" in str(r.get("instrument_family", "")).lower() else "guitar"
        prev_plgs = [b["plugin"] for b in r["prev_pedalboard_json"]["blocks"]]
        tgt_plgs = [rag.resolve_name(b["plugin"]) for b in r["updated_pedalboard_json"]["blocks"]]
        tgt_plgs = [p for p in tgt_plgs if p]
        prev_res = {rag.resolve_name(p) for p in prev_plgs if rag.resolve_name(p)}
        got = rag.retrieve_multiturn(r["user_followup"], prev_plgs, instrument=inst, k_add=3, max_total=10)
        got_set = set(got)
        got_slots = {rag.by_name[n]["slot"] for n in got}
        if prev_res.issubset(got_set):
            mt_pin_ok += 1
        tgt_slots = {rag.by_name[p]["slot"] for p in tgt_plgs}
        if tgt_slots.issubset(got_slots):
            mt_all_slot_cov += 1
        added_plgs = [p for p in tgt_plgs if p not in prev_res]
        if added_plgs:
            mt_new_tot += 1
            added_slots = {rag.by_name[p]["slot"] for p in added_plgs}
            if added_slots.issubset(got_slots):
                mt_new_slot_cov += 1
        if tok is not None:
            mt_tok_lens.append(len(tok.encode(rag.format_card_bank(got), add_special_tokens=False)))
    mt_ms = 1000.0 * (time.time() - t0) / max(len(mt_rows), 1)
    print(f"[MT Edit n={len(mt_rows)}] Cur-Board-Pinned={100*mt_pin_ok/len(mt_rows):.1f}% | All-Slot-Coverage={100*mt_all_slot_cov/len(mt_rows):.1f}% | Added/Swapped-Slot-Coverage={100*mt_new_slot_cov/max(mt_new_tot,1):.1f}% ({mt_new_slot_cov}/{mt_new_tot}) | latency={mt_ms:.2f}ms/q")
    if mt_tok_lens:
        s = sorted(mt_tok_lens)
        print(f"  MT Bank Tokens: mean={sum(s)/len(s):.0f} median={s[len(s)//2]} p95={s[int(0.95*len(s))]} max={s[-1]}")

    # 3) Sanity check on user's real bad-case turns!
    print("\n=== REAL USER BAD-CASE RETRIEVAL SANITY ===")
    cur_funk = ["GxBlueAmp", "GxCabAC30", "TapChorusFlanger", "DragonflyPlate"]
    for q, cur in [
        ("压缩感再强点", cur_funk),
        ("加个压缩", cur_funk),
        ("整段效果器链前加个压缩块", cur_funk),
        ("压缩再狠一点", ["InvadaCompMono"] + cur_funk),
        ("低频低一点，高频要很亮很突出", cur_funk),
        ("合唱有点听不清，调的湿一点", ["GxBlueAmp", "GxUltraCab", "TapChorusFlanger", "DragonflyRoom"]),
        ("不要混响", ["GxPlexi", "GxSaturator", "GxUltraCab", "dm-Reverb"]),
        ("做个日系常用的crunchy过载音色", []),
    ]:
        got = rag.retrieve_multiturn(q, cur, k_add=3) if cur else rag.retrieve_scratch(q, k=10)
        print(f"  Q='{q}' cur={len(cur)} -> ({len(got)} cards) {got}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--card-dir", default=str(ROOT / "card_pipeline" / "out" / "cards_v2"))
    ap.add_argument("--benchmark", action="store_true")
    args = ap.parse_args()
    if args.benchmark:
        run_benchmark(Path(args.card_dir))
