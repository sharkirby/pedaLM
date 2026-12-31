#!/usr/bin/env python3
"""Shared deterministic prompt transforms for Phase C controlled ablations (`w/o CoT`, `w/o Psychoacoustic Card`)."""
from __future__ import annotations

import re

_CARD_HDR_RE = re.compile(r"^(\[[^\]|]+\|[MS]\])(?:\s+.*)?$")
_KNOB_TOKEN_RE = re.compile(r"([A-Za-z0-9_]+)=([^\s\[\];]+\[[^\]]+\])")
_THINK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.S)


def apply_no_cot_prompt(sys_prompt: str) -> str:
    """Replace the CoT instruction in the system prompt with direct-DSL instruction."""
    out = sys_prompt.replace(
        "请先在 <think>...</think> 中给出简明声学推理，再输出 ```dsl ... ``` 格式的 SP-DSL 效果器链（仅写偏离默认值的核心旋钮，严禁编造卡片未列出的插件或旋钮符号）。",
        "请直接输出 ```dsl ... ``` 格式的 SP-DSL 效果器链（无需输出任何思考过程，仅写偏离默认值的核心旋钮，严禁编造卡片未列出的插件或旋钮符号）。",
    )
    out = out.replace(
        "先在 <think>...</think> 中做简明声学推理，再输出 ```dsl ... ``` 格式的 SP-DSL 效果器链",
        "直接输出 ```dsl ... ``` 格式的 SP-DSL 效果器链（无需输出思考过程）",
    )
    return out


def strip_think_from_completion(completion: str) -> str:
    """Strip leading <think>...</think> block from assistant completion for w/o CoT ablation."""
    return _THINK_RE.sub("", completion).lstrip()


def apply_raw_schema_prompt(sys_prompt: str) -> str:
    """Strip ALL psychoacoustic semantics:
      - V13 psychoacoustic quick-index block (`【实测心理声学速查索引...】` + its `- slot: ...` lines)
      - L0 hardware prototype, styles, artists, PV3 AudioCommons tags, and L1 blind-ear prose
      - Knob axis labels, polarity arrows (`↑/↓反/↕`), cond_notes, and display_hints
    Leaving ONLY raw plugin names, channel flags, category headers, and exact `sym=default[min..max]`.
    """
    out_lines = []
    in_card = False
    in_psy_index = False
    for line in sys_prompt.splitlines():
        if line.startswith("【实测心理声学速查索引") or line.startswith("【心理声学速查索引"):
            in_psy_index = True
            in_card = False
            continue
        if in_psy_index:
            if line.startswith("## ") or line.startswith("[") or line.startswith("以下为全部可用"):
                in_psy_index = False
            else:
                continue
        if line.startswith("以下为全部可用"):
            out_lines.append("以下为全部可用效果器基础参数列表（格式：[插件名|M单/S双]，下行为 旋钮=默认[最小..最大]）：")
            in_card = False
            continue
        if "注意带 !开1 标记的启用开关、标有 ↓反 的反向旋钮" in line:
            out_lines.append("2. 多轮微调时严格保持未涉及单块及其全部参数原样不动，直接调节目标旋钮数值。")
            in_card = False
            continue
        m = _CARD_HDR_RE.match(line)
        if m:
            out_lines.append(m.group(1))
            in_card = True
            continue
        if in_card and line.startswith("  "):
            pairs = [f"{k}={v}" for k, v in _KNOB_TOKEN_RE.findall(line)]
            if pairs:
                out_lines.append("  " + "; ".join(pairs))
            else:
                out_lines.append(line)
            in_card = False
            continue
        in_card = False
        out_lines.append(line)
    return "\n".join(out_lines)
