#!/usr/bin/env python3
"""First-Principles Full-121 Static Dense Gear Catalog (V12).

Single source of truth shared across dataset building, Shared-Prefix SFT,
Shared-Prefix auraloss GRPO, evaluation, and production KV-cached inference.

Design properties:
  - ZERO retrieval / GearRAG in the loop (100% recall of all Clean-121 plugins).
  - ZERO truncation of L0 hardware/style/artist tags or Astra blind-ear L1 prose.
  - Up to `max_k=8` audible knobs per plugin (covers 100% of knobs for 111/121 plugins
    and every non-default tuned knob in the V8/V10/V11 benchmarks).
  - Canonical fixed slot+alphabetical ordering (~18.3k tokens total -> ~2.0 GB BF16 KV /
    ~1.0 GB Q8_0 KV, <45% of Qwen3-0.6B's 40,960 native context window).
  - Supports Shuffled-Order and Hammer-Aliased (`anon_dev` / `anon_full`, `include_l0=False`)
    catalogs for anti-position-memorization and unseen-gear zero-shot generalization.
"""
from __future__ import annotations

import copy
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from audiocommons_psycho_v3 import compile_universal_psycho_tags
from hammer_alias import HammerAliasMap
from psycho_card import _fmt

SLOT_ORDER: Tuple[str, ...] = (
    "amp",
    "cab",
    "drive",
    "comp",
    "gate",
    "eq_filter",
    "mod_pitch",
    "delay",
    "reverb",
)

SLOT_CN: Dict[str, str] = {
    "amp": "AMP/箱头",
    "cab": "CAB/箱体",
    "drive": "DRIVE/过载失真",
    "comp": "COMP/压缩",
    "gate": "GATE/噪声门",
    "eq_filter": "EQ/滤波均衡",
    "mod_pitch": "MOD/调制音高",
    "delay": "DELAY/延迟",
    "reverb": "REVERB/混响",
}

AX_SHORT: Dict[str, str] = {
    "饱和/过载": "饱和",
    "调制/声场宽度": "调制",
    "尾音/回声长度": "尾音",
    "空间湿润度": "湿润",
    "低频厚度": "低频",
    "动态压实": "压实",
    "明亮度": "亮度",
    "尾音明亮度": "尾亮",
    "释放恢复时间": "释放",
    "中频突出度": "中频",
    "音高/八度": "音高",
    "门限降噪": "门限",
}

SYSTEM_PROMPT_V12_TEMPLATE = (
    "你是专业电吉他与电贝斯音色工程师，负责设计并多轮微调 MOD Desktop LV2 效果器链。\n"
    "请先在 <think>...</think> 中给出简明声学推理，再输出 ```dsl ... ``` 格式的 SP-DSL 效果器链（仅写偏离默认值的核心旋钮，严禁编造卡片未列出的插件或旋钮符号）。\n"
    "核心规则：\n"
    "1. 单轮生成时每条吉他/贝斯信号链通常只选 1 个主音箱头（勿把多个音箱头串联，也勿给吉他混用贝斯专用箱头），并按需搭配箱体与周边效果器。\n"
    "2. 多轮微调时严格保持未涉及单块及其全部参数原样不动；直接调节目标槽位/最显著旋钮，注意带 !开1 标记的启用开关、标有 ↓反 的反向旋钮与压缩器 (需低thr)/(需rat>1) 生效条件。\n"
    "3. 禁止挂接 100% 干声（零效果）的无效单块；如用户要求移除某效果器，必须从链中彻底删除。\n\n"
    "以下为全部可用 LV2 效果器完整声学卡片库（格式：[插件名|M单/S双] 简介｜听感，下行为 旋钮=默认[最小..最大]声学轴方向）：\n"
    "{card_bank}"
)


def _fmt_clean(v: float) -> str:
    if abs(float(v)) < 1e-4:
        return "0"
    return _fmt(float(v))


def _has_real_artist(art: str) -> bool:
    return bool(re.search(r"[A-Za-z]{2,}", art or ""))


def select_visible_knobs_v12(p: Dict[str, Any], max_k: int = 8) -> List[Dict[str, Any]]:
    """Single source of truth for which knobs are printed on a Dense-V12/V13 Gear Card."""
    req_en = (p.get("requires_enable") or {}).get("symbol")
    core = {s.lower() for s in (p.get("core_knobs") or [])}
    _HIDDEN_BYPASS = {"lv2_enabled", "bypass", "enabled", "enable", "active"}
    act = [
        k for k in p["knobs"]
        if (k.get("audible") or k["symbol"] == req_en)
        and not k.get("hidden_bypass")
        and not (k["symbol"].lower() in _HIDDEN_BYPASS and k["symbol"] != req_en)
    ]
    act.sort(
        key=lambda k: (
            0 if k["symbol"] == req_en else 1,
            0 if k["symbol"].lower() in core else 1,
            1 if k.get("only_level") else 0,
            -float(k.get("span", 0.0)),
        )
    )
    return list(act[:max_k])


def render_card_v12(
    p: Dict[str, Any],
    *,
    include_l0: bool = True,
    max_k: int = 8,
    hmap: Optional[HammerAliasMap] = None,
) -> str:
    """Render one zero-truncation Dense-V12 card (optionally Hammer-v2 masked + shuffled + affine-flipped)."""
    real_nm = p["name"]
    disp_nm = hmap.dev_to_alias.get(real_nm, real_nm) if (hmap is not None and hmap.mode not in ("real", "affine_real")) else real_nm
    km = hmap.knob_to_alias.get(real_nm, {}) if (hmap is not None and hmap.mode == "anon_full") else {}
    k_aff = (hmap.knob_affine.get(real_nm) or {}) if (hmap is not None and getattr(hmap, "knob_affine", None)) else {}
    k_ord = (hmap.knob_order.get(real_nm) or []) if (hmap is not None and getattr(hmap, "knob_order", None)) else []

    ch = "M" if int(p["io"]["out"]) == 1 else "S"
    req_en = (p.get("requires_enable") or {}).get("symbol")
    selected = select_visible_knobs_v12(p, max_k=max_k)
    if k_ord:
        ord_pos = {sym: i for i, sym in enumerate(k_ord)}
        selected.sort(key=lambda k: ord_pos.get(k["symbol"], 999))

    kparts: List[str] = []
    for k in selected:
        sym = k["symbol"]
        disp_sym = km.get(sym, sym)
        aff = k_aff.get(sym)
        if aff and k.get("type") != "toggle":
            lo_v, hi_v = aff["new_lo"], aff["new_hi"]
            def_v = hmap.transform_val_fwd(real_nm, sym, float(k["default"]))
            dir_v = -int(k.get("direction") or 0) if aff["flip"] else int(k.get("direction") or 0)
            rng = f"{_fmt_clean(lo_v)}..{_fmt_clean(hi_v)}"
        else:
            def_v = float(k["default"])
            dir_v = int(k.get("direction") or 0)
            rng = "0/1" if k.get("type") == "toggle" else f"{_fmt_clean(k['min'])}..{_fmt_clean(k['max'])}"
        d = "↑" if dir_v > 0 else ("↓反" if dir_v < 0 else "↕")
        raw_ax = k.get("axis_label") or ("电平" if k.get("only_level") else "")
        ax = AX_SHORT.get(raw_ax, raw_ax[:2])
        note = ""
        if sym == req_en:
            note = "!开1"
        elif k.get("cond_note"):
            cn = str(k["cond_note"])
            if "ratio" in cn and ("thresh" in cn or "thr" in cn):
                note = "(需thr+rat)"
            elif "ratio" in cn:
                note = "(需rat>1)"
            elif "thresh" in cn or "thr" in cn:
                note = "(需低thr)"
        dh = (k.get("display_hint") or "").strip() if not km else ""
        dh_s = f"({dh})" if dh else ""
        kparts.append(f"{disp_sym}={_fmt_clean(def_v)}[{rng}]{ax}{d}{note}{dh_s}")

    l0m = p.get("l0_meta") or {}
    l0_desc = (p.get("l0_desc") or "").strip()
    prose = (p.get("l1_audio_prose") or "").strip()
    role = (p.get("l1_best_role") or "").strip()
    pv3 = p.get("psycho_v3") or compile_universal_psycho_tags(p, p.get("ac_v3"), max_tags=3)
    v3_str = pv3.get("compact_str") or ""
    dz_note = (p.get("default_zero_note") or "").strip()
    if dz_note:
        v3_pref = f"【{v3_str}|{dz_note}】" if v3_str else f"【{dz_note}】"
    else:
        v3_pref = f"【{v3_str}】" if v3_str else ""
    use_l0 = include_l0 and (hmap is None or hmap.mode in ("real", "affine_real"))
    if use_l0 and l0m:
        arch = re.sub(r"（注意默认旁通[^）]*）", "", (l0m.get("archetype") or "").strip())
        sty = (l0m.get("styles") or "").strip()
        art = (l0m.get("artists") or "").strip()
        parts = [arch, sty]
        if _has_real_artist(art):
            parts.append(art)
        tail_txt = f"{v3_pref}{prose}" if prose else v3_pref
        if tail_txt:
            parts.append(tail_txt)
        hdr = f"[{disp_nm}|{ch}] " + "｜".join(x for x in parts if x)
    elif use_l0 and l0_desc:
        parts = [l0_desc]
        tail_txt = f"{v3_pref}{prose}" if prose else v3_pref
        if tail_txt:
            parts.append(tail_txt)
        hdr = f"[{disp_nm}|{ch}] " + "｜".join(parts)
    else:
        # Pure acoustics mode (Hammer / unseen zero-shot): universal AudioCommons tags + blind-ear role & prose (0 brand leakage)
        body_parts = [x for x in (f"{v3_pref}{role}" if role else v3_pref, prose) if x]
        hdr = f"[{disp_nm}|{ch}] " + "｜".join(body_parts) if body_parts else f"[{disp_nm}|{ch}]"

    return f"{hdr}\n  " + "; ".join(kparts)


class DenseCatalogV12:
    """Loads all Clean-121 v2.5 profiles and builds static or shuffled/aliased system prompts."""

    def __init__(self, card_dir: str | Path):
        self.card_dir = Path(card_dir)
        prof_path = self.card_dir / "profiles_psycho.jsonl"
        self.profiles: List[Dict[str, Any]] = [
            json.loads(line) for line in prof_path.open(encoding="utf-8") if line.strip()
        ]
        self.by_name: Dict[str, Dict[str, Any]] = {p["name"]: p for p in self.profiles}
        self.by_slot: Dict[str, List[str]] = {sl: [] for sl in SLOT_ORDER}
        for p in self.profiles:
            self.by_slot.setdefault(p["slot"], []).append(p["name"])
        for sl in self.by_slot:
            self.by_slot[sl].sort()
        self.canonical_names: List[str] = [nm for sl in SLOT_ORDER for nm in self.by_slot.get(sl, [])]

    def build_card_bank(
        self,
        *,
        slot_order: Sequence[str] = SLOT_ORDER,
        card_orders_by_slot: Optional[Dict[str, Sequence[str]]] = None,
        include_l0: bool = True,
        max_k: int = 8,
        hmap: Optional[HammerAliasMap] = None,
    ) -> str:
        blocks: List[str] = []
        for sl in slot_order:
            names = list(card_orders_by_slot.get(sl, [])) if card_orders_by_slot is not None else list(self.by_slot.get(sl, []))
            if not names:
                continue
            blocks.append(f"## {SLOT_CN.get(sl, sl)}")
            for nm in names:
                blocks.append(render_card_v12(self.by_name[nm], include_l0=include_l0, max_k=max_k, hmap=hmap))
        return "\n".join(blocks)

    def build_system_prompt(
        self,
        *,
        slot_order: Sequence[str] = SLOT_ORDER,
        card_orders_by_slot: Optional[Dict[str, Sequence[str]]] = None,
        include_l0: bool = True,
        max_k: int = 8,
        hmap: Optional[HammerAliasMap] = None,
    ) -> str:
        bank = self.build_card_bank(
            slot_order=slot_order,
            card_orders_by_slot=card_orders_by_slot,
            include_l0=include_l0,
            max_k=max_k,
            hmap=hmap,
        )
        return SYSTEM_PROMPT_V12_TEMPLATE.format(card_bank=bank)

    def canonical_system_prompt(self, max_k: int = 8) -> str:
        return self.build_system_prompt(include_l0=True, max_k=max_k)

    def sample_shuffled_catalog(
        self,
        rng: random.Random,
        *,
        mode: str = "real",
        namespace: str = "train",
        max_k: int = 8,
        style: str = "legacy",
    ) -> Tuple[str, HammerAliasMap]:
        """Build a shuffled Full-121 catalog (real or Hammer-aliased) and return (sys_prompt, hmap)."""
        sl_order = list(SLOT_ORDER)
        rng.shuffle(sl_order)
        orders_by_slot: Dict[str, List[str]] = {}
        for sl in sl_order:
            nms = list(self.by_slot.get(sl, []))
            rng.shuffle(nms)
            orders_by_slot[sl] = nms

        hmap = HammerAliasMap.sample(self.canonical_names, self.by_name, rng, mode=mode, namespace=namespace, style=style)
        sys_p = self.build_system_prompt(
            slot_order=sl_order,
            card_orders_by_slot=orders_by_slot,
            include_l0=(mode == "real"),
            max_k=max_k,
            hmap=hmap,
        )
        return sys_p, hmap


def split_qwen3_prefix_and_suffix(
    tokenizer: Any,
    sys_prompt: str,
    non_sys_msgs: List[Dict[str, str]],
    add_generation_prompt: bool = False,
) -> Tuple[str, str]:
    """Split Qwen3 chat-template text right before `<|im_start|>user\\n` for exact Shared-Prefix KV reuse."""
    full_txt = tokenizer.apply_chat_template(
        [{"role": "system", "content": sys_prompt}] + non_sys_msgs,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
    )
    marker = "<|im_start|>user\n"
    idx = full_txt.index(marker)
    return full_txt[:idx], full_txt[idx:]


def render_qwen3_system_prefix(tokenizer: Any, sys_prompt: str) -> str:
    """Render ONLY the immutable `<|im_start|>system\\n...<|im_end|>\\n` prefix text."""
    pref, _ = split_qwen3_prefix_and_suffix(
        tokenizer, sys_prompt, [{"role": "user", "content": "__PROBE__"}], add_generation_prompt=False
    )
    return pref
