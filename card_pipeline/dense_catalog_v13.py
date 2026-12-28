#!/usr/bin/env python3
"""V13 First-Principles Full-121 Static Dense Gear Catalog + Measured-Acoustics Top Routing Index.

Preserves 100% of V12's zero-RAG static KV-cache architecture (`~19.2k` tokens total) while adding
a compact (~900 token) top-level acoustic index computed STRICTLY from measured LV2 DSP profiles
(default THD, brightness, low-end, stereo width, functional category) — ZERO human brand rules!

Because the top index is derived purely from measured LV2 DSP properties:
  - It works identically for real names (`canonical` / `shuf_real`) AND Hammer-aliased unseen gears
    (`anon_dev` / `anon_full`, `include_l0=False`), preserving zero-shot acoustic generalization.
  - It relieves 0.6B attention over 19k tokens by letting the model locate candidate devices by
    measured acoustic regime + functional slot in <1k tokens before reading full knob cards below.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from audiocommons_psycho_v3 import (
    compile_universal_psycho_tags,
    sort_slot_by_dominant_physical_axis,
)
from dense_catalog_v12 import (
    DenseCatalogV12,
    SLOT_CN,
    SLOT_ORDER,
    render_card_v12,
    render_qwen3_system_prefix,
    split_qwen3_prefix_and_suffix,
)
from hammer_alias import HammerAliasMap

BASS_EXCLUSIVE = {"GxSVT", "GxVBassPreAmp", "GxCabBass15", "GxAlembic"}

# Functional FX sub-tags grounded in LV2 plugin DSP classes/functions (zero brand rules)
FX_SUBGROUP = {
    "TapChorusFlanger": "合唱/镶边", "CsChorus1": "合唱/镶边", "TripleChorus": "合唱/镶边",
    "CapsPhaserII": "移相", "CsPhaser1": "移相", "InvadaPhaserStereo": "移相",
    "TapTremolo": "颤音/声像", "PingPongPan": "颤音/声像", "CapsWider": "声场展宽",
    "AutoWah": "哇音/包络滤波", "GxQuack": "哇音/包络滤波", "CapsAutoFilter": "哇音/包络滤波",
    "dm-Octaver": "移调/八度", "Drop": "移调/八度", "Capo": "移调/八度", "SuperWhammy": "移调/八度", "Harmonizer2": "移调/八度",
    "GxSlowGear": "起音包络",
}

SYSTEM_PROMPT_V13_TEMPLATE = (
    "你是专业电吉他与电贝斯音色工程师，负责设计并多轮微调多平台效果器链（LV2 / VST3 等）。\n"
    "请先在 <think>...</think> 中给出简明声学推理，再输出 ```dsl ... ``` 格式的 SP-DSL 效果器链（仅写偏离默认值的核心旋钮，严禁编造卡片未列出的插件或旋钮符号）。\n"
    "核心规则：\n"
    "1. 意图对齐与完整链/单块路由：当用户描述完整吉他/贝斯音色需求时，通常只选 1 个主音箱头（勿串联多个音箱头，勿给吉他混用贝斯专用箱头），并按声学听感搭配合适箱体与所需效果器（清音/爵士/贝斯选纯净线性箱体；点名合唱/延迟/混响/压缩/噪声门/法兹时务必挂齐；要求不要混响/干爽贴脸时严禁挂混响）。但当用户明确只要求单个效果器块或特定槽位（如“给我放一个清亮的过载块”“来个长尾立体声混响”）时，仅输出符合目标听感的该单块，不要强行补全箱头或箱体。\n"
    "2. 显式硬件与听感检索：当用户点名具体品牌、硬件原型或经典型号（如 Marshall / JCM800 / Fender Twin / Mesa / Vox / Tube Screamer / Klon / Big Muff / RAT / SVT 等）时，优先在卡片简介中精确匹配对应原型设备并围绕其搭建；未点名硬件时依据实测心理声学标签与听感选型。\n"
    "3. 多轮微调时严格保持未涉及单块及其全部参数原样不动；直接调节目标槽位/最显著旋钮，注意带 !开1 标记的启用开关、标有 ↓反 的反向旋钮、标有 需调高... 的默认零湿声调制块与压缩器 (需低thr)/(需rat>1) 生效条件。\n"
    "4. 禁止挂接 100% 干声（零效果）的无效单块；如用户要求移除某效果器，必须从链中彻底删除。\n\n"
    "【实测心理声学速查索引（按槽位内主物理轴连续排序，括号内为 AudioCommons/心理声学实测活跃听感，便于先定型再查下方详卡）】：\n"
    "{top_index}\n\n"
    "以下为全部可用效果器完整声学卡片库（格式：[插件名|M单/S双] 简介｜【实测听感标签】听感，下行为 旋钮=默认[最小..最大]声学轴方向）：\n"
    "{card_bank}"
)


def build_universal_top_index_from_profiles(
    by_name: Dict[str, Dict[str, Any]],
    *,
    slot_order: Sequence[str] = SLOT_ORDER,
    card_orders_by_slot: Optional[Dict[str, Sequence[str]]] = None,
    hmap: Optional[HammerAliasMap] = None,
    max_index_tags: int = 2,
) -> str:
    """First-principles, slot-agnostic TopIndex shared identically by LV2-121, NDSP-113, and Hammer unseen pools.

    - Zero hardcoded 3-tier amp gain schemas or engine-specific THD thresholds.
    - Each slot automatically sorts its devices continuously along its highest-variance universal
      AudioCommons/physical axis (e.g. saturation for amp/drive, RT60/echo for reverb/delay,
      brightness/depth for cab/eq, width for mod, compression for comp).
    - Each device displays only its top-2 active measured psychoacoustic tags above JND.
    """
    def _disp(nm: str) -> str:
        if hmap is not None and hmap.mode not in ("real", "affine_real"):
            return hmap.dev_to_alias.get(nm, nm)
        return nm

    by_slot_fallback: Dict[str, List[str]] = {}
    if card_orders_by_slot is None:
        for nm, prof in by_name.items():
            by_slot_fallback.setdefault(prof["slot"], []).append(nm)

    lines: List[str] = []
    for sl in slot_order:
        nms = list(card_orders_by_slot.get(sl, [])) if card_orders_by_slot is not None else list(by_slot_fallback.get(sl, []))
        profs_sl = [by_name[n] for n in nms if n in by_name]
        if not profs_sl:
            continue
        _, sorted_profs = sort_slot_by_dominant_physical_axis(profs_sl)
        entries: List[str] = []
        for p in sorted_profs:
            nm = p["name"]
            pv3 = p.get("psycho_v3") or compile_universal_psycho_tags(p, p.get("ac_v3"), max_tags=3)
            tlist = list(pv3.get("compact_tags") or [])[:max_index_tags]
            if nm in BASS_EXCLUSIVE and (hmap is None or hmap.mode in ("real", "affine_real")):
                tlist = ["贝斯"] + tlist[:1]
            tag_s = "/".join(tlist)
            entries.append(f"{_disp(nm)}({tag_s})" if tag_s else _disp(nm))
        lines.append(f"- {SLOT_CN.get(sl, sl)}: " + ", ".join(entries))
    return "\n".join(lines)


class DenseCatalogV13(DenseCatalogV12):
    """Full Static Dense Catalog with a universal slot-agnostic AudioCommons/psychoacoustic TopIndex."""

    def build_measured_top_index(
        self,
        *,
        slot_order: Sequence[str] = SLOT_ORDER,
        card_orders_by_slot: Optional[Dict[str, Sequence[str]]] = None,
        hmap: Optional[HammerAliasMap] = None,
    ) -> str:
        return build_universal_top_index_from_profiles(
            self.by_name,
            slot_order=slot_order,
            card_orders_by_slot=card_orders_by_slot,
            hmap=hmap,
            max_index_tags=2,
        )

    def build_system_prompt(
        self,
        *,
        slot_order: Sequence[str] = SLOT_ORDER,
        card_orders_by_slot: Optional[Dict[str, Sequence[str]]] = None,
        include_l0: bool = True,
        max_k: int = 8,
        hmap: Optional[HammerAliasMap] = None,
    ) -> str:
        top_idx = self.build_measured_top_index(
            slot_order=slot_order,
            card_orders_by_slot=card_orders_by_slot,
            hmap=hmap,
        )
        bank = self.build_card_bank(
            slot_order=slot_order,
            card_orders_by_slot=card_orders_by_slot,
            include_l0=include_l0,
            max_k=max_k,
            hmap=hmap,
        )
        return SYSTEM_PROMPT_V13_TEMPLATE.format(top_index=top_idx, card_bank=bank)

    def sample_sub_catalog(
        self,
        rng: random.Random,
        *,
        allowed_devs: Optional[Sequence[str]] = None,
        k_target: int = 32,
        mode: str = "anon_dev",
        namespace: str = "train",
        max_k: int = 8,
        style: str = "legacy",
        shuffle_knobs: bool = False,
        affine_prob: float = 0.0,
        flip_prob: float = 0.0,
        exclude_devs: Optional[Sequence[str]] = None,
    ) -> Tuple[str, HammerAliasMap, List[str]]:
        """Build a compact K-device sub-catalog (`K=16..48`) in exact V13 format with guaranteed slot coverage."""
        excl = set(exclude_devs or [])
        chosen: List[str] = []
        chosen_set = set()
        if allowed_devs:
            for nm in allowed_devs:
                if nm in self.by_name and nm not in chosen_set and nm not in excl:
                    chosen.append(nm)
                    chosen_set.add(nm)
        # Guarantee at least 1-2 representative devices per major slot for balanced context
        slot_min = {"amp": 5, "cab": 4, "drive": 4, "comp": 2, "gate": 1, "eq_filter": 2, "mod_pitch": 4, "delay": 2, "reverb": 3}
        for sl in SLOT_ORDER:
            pool = [n for n in self.by_slot.get(sl, []) if n not in chosen_set and n not in excl]
            rng.shuffle(pool)
            need = max(0, slot_min.get(sl, 1) - sum(1 for n in chosen if self.by_name[n]["slot"] == sl))
            for n in pool[:need]:
                chosen.append(n)
                chosen_set.add(n)
        if len(chosen) < k_target:
            rest = [n for n in self.canonical_names if n not in chosen_set and n not in excl]
            rng.shuffle(rest)
            for n in rest[: max(0, k_target - len(chosen))]:
                chosen.append(n)
                chosen_set.add(n)

        sl_order = list(SLOT_ORDER)
        rng.shuffle(sl_order)
        orders_by_slot: Dict[str, List[str]] = {sl: [] for sl in SLOT_ORDER}
        for nm in chosen:
            orders_by_slot.setdefault(self.by_name[nm]["slot"], []).append(nm)
        for sl in orders_by_slot:
            rng.shuffle(orders_by_slot[sl])

        hmap = HammerAliasMap.sample(
            chosen,
            self.by_name,
            rng,
            mode=mode,
            namespace=namespace,
            style=style,
            shuffle_knobs=shuffle_knobs,
            affine_prob=affine_prob,
            flip_prob=flip_prob,
        )
        sys_p = self.build_system_prompt(
            slot_order=sl_order,
            card_orders_by_slot=orders_by_slot,
            include_l0=(mode in ("real", "affine_real")),
            max_k=max_k,
            hmap=hmap,
        )
        return sys_p, hmap, chosen
