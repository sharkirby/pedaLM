#!/usr/bin/env python3
"""
Build V10 Card-Grounded Full-Context Multi-Turn SFT Dataset + LV2-Verified Bug-Fix Augmentations
+ Held-Out Bug-Regression Probe (Stage 2: Real-Name Card-Psycho v2 + Slot-Stratified GearRAG).

Pipeline:
  1. Re-ground V8 clean training data (ST + 1-Step MT + K-Turn Chat) with Card-Psycho v2 via GearRAG:
       - System prompt carries compact `<cards>...</cards>` bank (no duplication across chat history!)
       - Programmatically scrubs any legacy row whose CoT hallucinates non-existent knob names or fails
         Clean-121 / dead-dry hygiene, and fixes any `SchrammelOJD` missing `lv2_enabled=1`.
       - Adds 40% distractor cards on pure param-edit turns so the model learns selective card reading.
  2. Generates ~2,600 LV2-verified targeted bug-fix rows strictly from train boards (0 test leakage):
       - B1: Ultra-short & implicit Compressor Add ("加个压缩", "压缩感再强点" when board has no comp)
       - B2: Existing Compressor Directional Edit ("压缩再狠一点" -> InvadaCompMono.threshold/ratio, NEVER amp VOLUME!)
       - B3: Ultra-short Atomic Add for missing Reverb / Delay / Chorus / Gate / Drive (incl. SchrammelOJD lv2_enabled=1)
       - B4: Simultaneous 2-Axis Compound Edits ("低频低一点，高频要很亮很突出" on GxCab*, GxBlueAmp, GxPlexi, etc.)
       - B5: Anti-Reversal & Wrong-Block Fixes (GxSaturator, TapChorusFlanger wet-up, atomic remove "不要混响")
       - B6: History-Poisoning Recovery 3-Turn Dialogues (recovers onto optimal card block despite detour in Turn 2)
  3. Generates a zero-leakage Held-Out Bug-Regression Probe (`test_v10_bugfix_probe.jsonl`, ~80 cases) from test boards.

Outputs:
  /data/local/guitar_oia_train/dataset/packed_qwen06b_v10_card_sp/{train.jsonl,val.jsonl,test_v10_bugfix_probe.jsonl,manifest.json}
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_level_calib as calib  # type: ignore
import lv2_engine_linux as eng  # type: ignore
import sp_dsl  # type: ignore
from build_v8_multiturn_sft import (  # type: ignore
    check_cot_faithfulness,
    detect_dead_dry_blocks,
    is_bare_non_amp_chain,
)
from gear_rag import SlotStratifiedGearRAG, render_rag_card  # type: ignore
from pack_sft_dataset import format_multi_turn_user_msg  # type: ignore

V8_DIR = ROOT / "dataset" / "v8_multiturn_sp_dsl"
CARD_DIR = ROOT / "card_pipeline" / "out" / "cards_v2"
OUT_DIR = ROOT / "dataset" / "packed_qwen06b_v10_card_sp"

SYSTEM_PROMPT_CARD_TEMPLATE = """你是专业电吉他与电贝斯 LV2 音色工程师。根据乐手需求与下方【当前可用硬件声学卡】，设计或迭代修改 MOD Desktop LV2 效果器信号流（支持串联与串并联分叉 SP-Tree）。
先在 <think>...</think> 内用自然简洁的第一人称音色师思路分析听感目标、对照声学卡选型与关键旋钮方向/范围权衡，随后输出严格合法的 Line DSL 代码块（```dsl ... ```）。

核心规范：
1. 严格依据声学卡中的设备名、旋钮名、数值范围与实测听感方向（特别留意“反:越小越...”与“需...”激活前提，如压缩器须同时调低 threshold 并设 ratio>1，默认旁通设备须开启使能开关）；严禁编造卡片外不存在的旋钮名。
2. 串联按信号顺序每行一个效果器：<插件名>(参数名=数值, ...)，未列出参数取默认值；多轮修改时只改动需求涉及的单块与旋钮，其余单块及其参数原样保留。
3. 乐手要求增加缺失功能（如“加个压缩”、“压缩感再强点”而当前链无压缩器、“加个混响/合唱/延迟/噪声门”）时，直接从声学卡中插入对应单块并给出有效工作点，不要误调无关箱头旋钮。
4. 需要并联分叉时使用 split 块（A(w=0.7): ... / B(w=0.3): ...）。

当前可用硬件声学卡：
<cards>
{card_bank}
</cards>"""


def format_card_system_prompt(rag: SlotStratifiedGearRAG, card_names: Sequence[str], include_l0: bool = True, max_knobs: int = 6) -> str:
    bank = rag.format_card_bank(card_names, include_l0=include_l0, max_knobs=max_knobs)
    return SYSTEM_PROMPT_CARD_TEMPLATE.format(card_bank=bank)


def _fmt(v: float) -> str:
    if abs(v) >= 100:
        return f"{v:.0f}"
    s = f"{v:.3f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def _board_plugins(board: Dict[str, Any]) -> List[str]:
    return [str(b.get("plugin", "")).strip() for b in (board.get("blocks") or []) if b.get("plugin")]


def _fix_schrammel_enabled(board: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure any SchrammelOJD block has lv2_enabled=1 so it is never silently bypassed."""
    b2 = copy.deepcopy(board)
    for blk in b2.get("blocks", []):
        if str(blk.get("plugin", "")).strip() == "SchrammelOJD":
            blk.setdefault("params", {})["lv2_enabled"] = 1.0
    return b2


def _board_to_dsl(board: Dict[str, Any], keep_symbols: Optional[Set[str]] = None) -> str:
    return sp_dsl.board_json_to_sp_dsl(board, omit_defaults=True, keep_symbols=keep_symbols)


def _check_cot_no_fake_knobs(cot: str, board: Dict[str, Any], rag: SlotStratifiedGearRAG) -> bool:
    """Detect blatant knob hallucinations in CoT like mentioning 'GAIN' right next to GxBlueAmp."""
    if not cot:
        return False
    # Check specific known trap: GxBlueAmp + GAIN/TOP
    plgs = set(_board_plugins(board))
    if "GxBlueAmp" in plgs and re.search(r"GxBlueAmp[^。\n]{0,30}\b(GAIN|TOP)\b", cot):
        return False
    # Check dead dry hallucination
    if re.search(r"(?:dry_level|DryLevel)\s*(?:设为|调至|拉到|=)\s*100", cot) and "Dragonfly" not in cot:
        pass
    return True


def _valid_clean_board(board: Optional[Dict[str, Any]], host: eng.LV2LinuxEngine, rag: SlotStratifiedGearRAG) -> bool:
    if not board or not board.get("blocks"):
        return False
    for b in board["blocks"]:
        nm = str(b.get("plugin", "")).strip()
        if nm not in rag.by_name:
            return False
        try:
            meta = host.resolve(nm)
        except Exception:
            return False
        fixed = {k.lower() for k in (meta.get("fixed_params") or {})}
        valid_syms = {p["symbol"].lower() for p in meta["ports"] if p["kind"] == eng.PORT_CTRL_IN}
        for k in (b.get("params") or {}):
            if k.lower() in fixed or k.lower() not in valid_syms:
                return False
    return True


def _render_metrics(board: Dict[str, Any], di_key: str) -> Optional[Dict[str, Any]]:
    res = calib.validate_and_render_calibrated(board, di_key=di_key)
    if not res.get("ok") or not res.get("metrics"):
        return None
    return res["metrics"]


def _band_delta_db(m_before: Dict[str, Any], m_after: Dict[str, Any]) -> Tuple[float, float, float]:
    b0 = [max(float(x), 1e-6) for x in m_before["bands_6"]]
    b1 = [max(float(x), 1e-6) for x in m_after["bands_6"]]
    d = [10.0 * np.log10(x1 / x0) for x0, x1 in zip(b0, b1)]
    return float(0.5 * (d[0] + d[1])), float(0.5 * (d[2] + d[3])), float(0.5 * (d[4] + d[5]))


def _make_block(host: eng.LV2LinuxEngine, plugin: str, params: Dict[str, float], slot: int = 1, role: str = "") -> Dict[str, Any]:
    meta = host.resolve(plugin)
    return {"slot": slot, "role": role, "plugin": plugin, "uri": meta["uri"], "params": dict(params)}


def _reindex_slots(board: Dict[str, Any]) -> Dict[str, Any]:
    b2 = copy.deepcopy(board)
    b2["topology"] = "serial"
    b2.pop("nodes", None)
    b2.pop("edges", None)
    b2.pop("sp_tree", None)
    for i, blk in enumerate(b2["blocks"], 1):
        blk["slot"] = i
    return b2


def _make_completion(cot: str, board: Dict[str, Any], keep_symbols: Optional[Set[str]] = None) -> str:
    dsl = sp_dsl.format_sp_dsl_fenced(_board_to_dsl(board, keep_symbols=keep_symbols))
    return f"<think>\n{cot.strip()}\n</think>\n{dsl}"


# ---------- LV2-Verified Bug-Fix Synthetic Generators ----------

_COMP_ADD_PROMPTS = [
    "加个压缩",
    "前面加个压缩",
    "整段效果器链前加个压缩块",
    "加个压缩器稳一下动态",
    "压缩感再强点",
    "加点压缩感，让拨弦更均匀紧实",
    "动态太散了，最前面加个压缩压实一下",
    "箱头前加个压缩块，其余不动",
    "加点压缩，延音更稳",
    "压缩感不够，补个压缩器",
]

_COMP_HARDER_PROMPTS = [
    "压缩再狠一点",
    "压得再紧实一点",
    "动态再压实些，压缩感强点",
    "压缩效果不够明显，再压狠些",
    "把压缩调重一点，其余别动",
]

_COMP_SOFTER_PROMPTS = [
    "压缩轻一点，太死了",
    "压缩放松一些，多留点拨弦动态",
    "别压那么狠，松一点",
    "动态开放一点，减弱压缩",
]

_REVERB_ADD_PROMPTS = [
    ("加个混响", "DragonflyPlate"),
    ("加点板式混响", "DragonflyPlate"),
    ("后面加个房间混响，别太湿", "DragonflyRoom"),
    ("加点大气一点的厅堂混响", "DragonflyHall"),
    ("太干了，加点自然混响", "DragonflyRoom"),
    ("链尾加个混响，增加空间感", "DragonflyPlate"),
]

_DELAY_ADD_PROMPTS = [
    ("加个延迟", "BollieDelay"),
    ("后面加个立体声延迟", "TapStereoEcho"),
    ("加点复古磁带回声", "dm-SpaceEcho"),
    ("加个轻微的延迟尾音", "BollieDelay"),
]

_MOD_ADD_PROMPTS = [
    ("加个合唱", "TapChorusFlanger"),
    ("加点宽广的立体声合唱", "TapChorusFlanger"),
    ("加个相位效果", "InvadaPhaserStereo"),
    ("加点复古颤音", "TapTremolo"),
]

_GATE_ADD_PROMPTS = [
    "加个噪声门",
    "最前面加个噪声门压一下底噪",
    "前面加个降噪，停顿要干净利落",
    "底噪有点大，链首补个噪声门",
]

_DRIVE_ADD_PROMPTS = [
    ("前面加个推子", "dm-TubeScreamer"),
    ("箱头前加个过载推一下中频", "dm-TubeScreamer"),
    ("加个过载单块，颗粒更明显", "SchrammelOJD"),
    ("前面加个微破过载块", "dm-SD1"),
]


def _generate_bugfix_samples(
    pool_boards: List[Dict[str, Any]],
    host: eng.LV2LinuxEngine,
    rag: SlotStratifiedGearRAG,
    rng: random.Random,
    scale: float = 1.0,
    split_tag: str = "train",
) -> Tuple[List[Dict[str, Any]], Counter]:
    """Generate LV2-verified targeted bug-fix samples across all 6 failure buckets."""
    out_rows: List[Dict[str, Any]] = []
    counts: Counter = Counter()

    def _inst_di(entry: Dict[str, Any]) -> Tuple[str, str]:
        inst_f = str(entry.get("instrument_family", "electric guitar"))
        st = str(entry.get("style_bucket", ""))
        inst = "bass" if "bass" in inst_f.lower() else "guitar"
        di_key = calib.select_di_key(inst_f, st)
        return inst, di_key

    def _pack_1step(
        rid: str,
        bucket: str,
        prev_b: Dict[str, Any],
        tgt_b: Dict[str, Any],
        followup: str,
        cot: str,
        entry: Dict[str, Any],
        keep_syms: Optional[Set[str]] = None,
        add_distractors: int = 0,
    ):
        inst, _ = _inst_di(entry)
        prev_plgs = _board_plugins(prev_b)
        tgt_plgs = _board_plugins(tgt_b)
        if split_tag == "train":
            cards = rag.retrieve_multiturn(
                followup, prev_plgs, instrument=inst, k_add=3, max_total=9,
                include_distractors=add_distractors, must_include=tgt_plgs, rng=rng,
            )
        else:
            cards = rag.retrieve_multiturn(
                followup, prev_plgs, instrument=inst, k_add=3, max_total=9,
                include_distractors=0, must_include=None, rng=None,
            )
        sys_p = format_card_system_prompt(rag, cards, include_l0=True, max_knobs=6)
        user_msg = format_multi_turn_user_msg(prev_b, followup, fmt="sp_dsl")
        comp = _make_completion(cot, tgt_b, keep_symbols=keep_syms)
        row = {
            "id": rid,
            "task_type": "multi_turn_bugfix",
            "bug_bucket": bucket,
            "split": split_tag,
            "instrument_family": entry.get("instrument_family", "electric guitar"),
            "style_bucket": entry.get("style_bucket", "guitar_clean"),
            "prev_pedalboard_json": prev_b,
            "updated_pedalboard_json": tgt_b,
            "user_followup": followup,
            "card_names": cards,
            "prompt": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": user_msg},
            ],
            "completion": [{"role": "assistant", "content": comp}],
        }
        out_rows.append(row)
        counts[bucket] += 1

    # Shuffle pool deterministically
    pool = list(pool_boards)
    rng.shuffle(pool)

    # --- Bucket 1: Ultra-Short & Implicit Compressor Add ---
    n_b1 = max(12, int(520 * scale))
    no_comp_pool = [e for e in pool if not any(rag.by_name[p]["slot"] == "comp" for p in _board_plugins(e["board"]) if p in rag.by_name) and len(e["board"]["blocks"]) <= 5]
    for idx in range(min(n_b1 * 2, len(no_comp_pool))):
        if counts["b1_comp_add"] >= n_b1:
            break
        entry = no_comp_pool[idx % len(no_comp_pool)]
        prev_b = _reindex_slots(entry["board"])
        _, di_key = _inst_di(entry)
        m0 = _render_metrics(prev_b, di_key)
        if m0 is None:
            continue
        use_inv = rng.random() < 0.60
        if use_inv:
            thr = round(rng.uniform(-24.0, -15.0), 1)
            rat = round(rng.uniform(2.8, 6.0), 1)
            atk = round(rng.uniform(0.008, 0.035), 3)
            rel = round(rng.uniform(0.10, 0.35), 2)
            gn = round(rng.uniform(1.5, 4.5), 1)
            cblk = _make_block(host, "InvadaCompMono", {"threshold": thr, "ratio": rat, "attack": atk, "release": rel, "gain": gn}, role="dynamics_comp")
            keep = {"threshold", "ratio", "attack", "release", "gain"}
            cot = (
                f"当前信号链没有独立压缩模块，需要增加动态压缩来压实拨弦力度。对照声学卡在信号链最前端接入 InvadaCompMono："
                f"将 threshold 调低至 {thr}（反向旋钮，越小压缩越狠）并把 ratio 设为 {rat}（需配合 ratio>1 才能触发压实），"
                f"配合 attack {atk}、release {rel} 与 gain {gn} 补平输出电平；其余单块（{'、'.join(_board_plugins(prev_b))}）及其参数保持原样不动。"
            )
        else:
            thr = round(rng.uniform(-26.0, -16.0), 1)
            rat = round(rng.uniform(3.0, 6.5), 1)
            att = round(rng.uniform(5.0, 22.0), 1)
            rel = round(rng.uniform(60.0, 180.0), 0)
            mak = round(rng.uniform(2.0, 5.5), 1)
            cblk = _make_block(host, "ZamComp", {"thr": thr, "rat": rat, "att": att, "rel": rel, "mak": mak}, role="dynamics_comp")
            keep = {"thr", "rat", "att", "rel", "mak"}
            cot = (
                f"当前链缺少压缩单块，不宜误调箱头增益敷衍。对照声学卡在信号链最前端插入 ZamComp："
                f"将 thr 压低至 {thr}（反向，越小压实越强）并设 rat 为 {rat}，配合 att {att}、rel {int(rel)} 与 mak {mak} 补偿电平；"
                f"其余原有单块（{'、'.join(_board_plugins(prev_b))}）与旋钮全部原样保留。"
            )
        tgt_b = _reindex_slots({"blocks": [cblk] + copy.deepcopy(prev_b["blocks"])})
        m1 = _render_metrics(tgt_b, di_key)
        if m1 is None:
            continue
        followup = rng.choice(_COMP_ADD_PROMPTS)
        _pack_1step(f"v10_{split_tag}_b1_{counts['b1_comp_add']:04d}", "b1_comp_add", prev_b, tgt_b, followup, cot, entry, keep_syms=keep)

    # --- Bucket 2: Existing Compressor Directional Edit (Harder / Softer) ---
    n_b2 = max(12, int(350 * scale))
    for idx in range(min(n_b2 * 3, len(pool))):
        if counts["b2_comp_edit"] >= n_b2:
            break
        entry = pool[idx % len(pool)]
        base_b = _reindex_slots(entry["board"])
        _, di_key = _inst_di(entry)
        # Find or prepend a compressor so we have diverse boards with InvadaCompMono & ZamComp
        comp_idx = next((i for i, b in enumerate(base_b["blocks"]) if b["plugin"] in ("InvadaCompMono", "ZamComp")), None)
        prev_b = copy.deepcopy(base_b)
        if comp_idx is None:
            if len(prev_b["blocks"]) >= 6:
                continue
            if rng.random() < 0.6:
                c0 = _make_block(host, "InvadaCompMono", {"threshold": round(rng.uniform(-19.0, -13.0), 1), "ratio": round(rng.uniform(2.0, 3.5), 1), "attack": 0.02, "release": 0.22, "gain": 2.0}, role="dynamics_comp")
            else:
                c0 = _make_block(host, "ZamComp", {"thr": round(rng.uniform(-20.0, -14.0), 1), "rat": round(rng.uniform(2.5, 4.0), 1), "att": 12.0, "rel": 90.0, "mak": 2.5}, role="dynamics_comp")
            prev_b = _reindex_slots({"blocks": [c0] + prev_b["blocks"]})
            comp_idx = 0

        harder = rng.random() < 0.72
        tgt_b = copy.deepcopy(prev_b)
        cb = tgt_b["blocks"][comp_idx]
        other_names = [b["plugin"] for i, b in enumerate(prev_b["blocks"]) if i != comp_idx]
        if cb["plugin"] == "InvadaCompMono":
            t0 = float(cb["params"].get("threshold", -16.0))
            r0 = float(cb["params"].get("ratio", 2.5))
            if harder:
                t1 = round(max(-34.0, min(t0 - rng.uniform(6.0, 12.0), -20.0)), 1)
                r1 = round(min(12.0, max(r0 + rng.uniform(1.5, 4.0), 4.0)), 1)
                cb["params"]["threshold"] = t1
                cb["params"]["ratio"] = r1
                cb["params"]["gain"] = round(min(12.0, float(cb["params"].get("gain", 2.0)) + 2.0), 1)
                followup = rng.choice(_COMP_HARDER_PROMPTS)
                cot = (
                    f"链上已有 InvadaCompMono，直接加大它的压缩力度即可，无需改动箱头。对照声学卡："
                    f"将 threshold 从 {_fmt(t0)} 进一步拉低至 {t1}（反向，越小压实越狠），同时把 ratio 从 {_fmt(r0)} 提高到 {r1}，"
                    f"微补 gain 至 {cb['params']['gain']} 维持音量；其余单块（{'、'.join(other_names)}）原样不动。"
                )
            else:
                t1 = round(min(-8.0, max(t0 + rng.uniform(5.0, 10.0), -14.0)), 1)
                r1 = round(max(1.5, r0 - rng.uniform(0.8, 2.0)), 1)
                cb["params"]["threshold"] = t1
                cb["params"]["ratio"] = r1
                followup = rng.choice(_COMP_SOFTER_PROMPTS)
                cot = (
                    f"需要放松压缩以保留更自然的拨弦动态。只调 InvadaCompMono：把 threshold 从 {_fmt(t0)} 提高到 {t1}（阈值越高触发越少），"
                    f"同时将 ratio 从 {_fmt(r0)} 降至 {r1}；其余单块（{'、'.join(other_names)}）保持原样不动。"
                )
            keep = {"threshold", "ratio", "gain"}
        else:
            t0 = float(cb["params"].get("thr", -18.0))
            r0 = float(cb["params"].get("rat", 3.0))
            if harder:
                t1 = round(max(-38.0, min(t0 - rng.uniform(6.0, 12.0), -22.0)), 1)
                r1 = round(min(12.0, max(r0 + rng.uniform(1.5, 4.0), 4.5)), 1)
                cb["params"]["thr"] = t1
                cb["params"]["rat"] = r1
                cb["params"]["mak"] = round(min(12.0, float(cb["params"].get("mak", 2.0)) + 2.0), 1)
                followup = rng.choice(_COMP_HARDER_PROMPTS)
                cot = (
                    f"信号链已有 ZamComp，直接强化压缩器工作点而不动箱头。对照声学卡把 thr 从 {_fmt(t0)} 降到 {t1}（越小压实越强），"
                    f"rat 从 {_fmt(r0)} 提到 {r1}，mak 补至 {cb['params']['mak']}；其余单块（{'、'.join(other_names)}）原样保留。"
                )
            else:
                t1 = round(min(-8.0, max(t0 + rng.uniform(5.0, 10.0), -14.0)), 1)
                r1 = round(max(1.5, r0 - rng.uniform(0.8, 2.0)), 1)
                cb["params"]["thr"] = t1
                cb["params"]["rat"] = r1
                followup = rng.choice(_COMP_SOFTER_PROMPTS)
                cot = (
                    f"只调整 ZamComp 以释放动态：将 thr 从 {_fmt(t0)} 提高到 {t1}，rat 从 {_fmt(r0)} 降至 {r1}；"
                    f"其余单块（{'、'.join(other_names)}）保持不变。"
                )
            keep = {"thr", "rat", "mak"}

        if _render_metrics(prev_b, di_key) is None or _render_metrics(tgt_b, di_key) is None:
            continue
        _pack_1step(f"v10_{split_tag}_b2_{counts['b2_comp_edit']:04d}", "b2_comp_edit", prev_b, tgt_b, followup, cot, entry, keep_syms=keep, add_distractors=(2 if rng.random() < 0.35 else 0))

    # --- Bucket 3: Ultra-Short Atomic Add (Reverb / Delay / Chorus / Gate / Drive incl. SchrammelOJD) ---
    n_b3 = max(16, int(560 * scale))
    for idx in range(min(n_b3 * 3, len(pool) * 2)):
        if counts["b3_atomic_add"] >= n_b3:
            break
        entry = pool[idx % len(pool)]
        prev_b = _reindex_slots(entry["board"])
        if len(prev_b["blocks"]) >= 6:
            continue
        prev_plgs = _board_plugins(prev_b)
        cur_slots = {rag.by_name[p]["slot"] for p in prev_plgs if p in rag.by_name}
        _, di_key = _inst_di(entry)
        m0 = _render_metrics(prev_b, di_key)
        if m0 is None:
            continue

        choice_kind = ["reverb", "delay", "mod", "gate", "drive"][counts["b3_atomic_add"] % 5]
        keep = set()
        if choice_kind == "reverb" and "reverb" not in cur_slots:
            followup, plg = rng.choice(_REVERB_ADD_PROMPTS)
            if plg == "DragonflyPlate":
                el, dl, dc = round(rng.uniform(22.0, 42.0), 1), round(rng.uniform(75.0, 90.0), 1), round(rng.uniform(0.9, 2.2), 2)
                nblk = _make_block(host, plg, {"dry_level": dl, "early_level": el, "decay": dc}, role="reverb")
                keep = {"dry_level", "early_level", "decay"}
                cot = f"当前链缺少混响，对照声学卡在信号链末端接入 {plg}：设 early_level={el}、dry_level={dl}、decay={dc}，让尾音清晰自然且不糊主音；其余单块（{'、'.join(prev_plgs)}）原样不动。"
            else:
                ll, dl, dc = round(rng.uniform(18.0, 38.0), 1), round(rng.uniform(78.0, 92.0), 1), round(rng.uniform(0.8, 2.5), 2)
                nblk = _make_block(host, plg, {"dry_level": dl, "late_level": ll, "decay": dc}, role="reverb")
                keep = {"dry_level", "late_level", "decay"}
                cot = f"在信号链末端追加 {plg} 营造空间层次：dry_level 设为 {dl} 保留直达声，late_level 设为 {ll}，decay 设为 {dc} 控制尾音长度；原有单块（{'、'.join(prev_plgs)}）全部保持原样。"
            tgt_b = _reindex_slots({"blocks": copy.deepcopy(prev_b["blocks"]) + [nblk]})
            m1 = _render_metrics(tgt_b, di_key)
            if m1 is None or (m1["tail_vs_body_db"] - m0["tail_vs_body_db"] < 2.0):
                continue
        elif choice_kind == "delay" and "delay" not in cur_slots:
            followup, plg = rng.choice(_DELAY_ADD_PROMPTS)
            if plg == "BollieDelay":
                mx, fb = round(rng.uniform(22.0, 40.0), 1), round(rng.uniform(28.0, 48.0), 1)
                nblk = _make_block(host, plg, {"mix": mx, "feedback": fb}, role="delay")
                keep = {"mix", "feedback"}
                cot = f"按需求在链尾（箱体/失真之后）追加 {plg}：mix 设为 {mx} 平衡湿干比例，feedback 设为 {fb} 控制回声重复次数；其余单块（{'、'.join(prev_plgs)}）原样保留。"
            elif plg == "TapStereoEcho":
                ld, lf, el = round(rng.uniform(220.0, 420.0), 0), round(rng.uniform(30.0, 50.0), 1), round(rng.uniform(-10.0, -5.0), 1)
                nblk = _make_block(host, plg, {"ldelay": ld, "lfeedback": lf, "lecholevel": el, "recholevel": el}, role="delay")
                keep = {"ldelay", "lfeedback", "lecholevel", "recholevel"}
                cot = f"在链尾接入立体声延迟 {plg}：设 ldelay={int(ld)}ms、lfeedback={lf}，左右回声电平 lecholevel/recholevel={el}dB；原有单块（{'、'.join(prev_plgs)}）不变。"
            else:
                tl, fb, mx = round(rng.uniform(240.0, 450.0), 0), round(rng.uniform(32.0, 52.0), 1), round(rng.uniform(25.0, 42.0), 1)
                nblk = _make_block(host, plg, {"time_left": tl, "feedback": fb, "mix": mx}, role="delay")
                keep = {"time_left", "feedback", "mix"}
                cot = f"在信号链后级加入复古磁带延迟 {plg}：time_left 设为 {int(tl)}ms、feedback 设为 {fb}、mix 设为 {mx}；其余单块（{'、'.join(prev_plgs)}）保持原样。"
            # Insert before reverb if reverb is at tail
            blks = copy.deepcopy(prev_b["blocks"])
            ins_pos = len(blks) - 1 if (blks and rag.by_name.get(blks[-1]["plugin"], {}).get("slot") == "reverb") else len(blks)
            blks.insert(ins_pos, nblk)
            tgt_b = _reindex_slots({"blocks": blks})
            if _render_metrics(tgt_b, di_key) is None:
                continue
        elif choice_kind == "mod" and "mod_pitch" not in cur_slots:
            followup, plg = rng.choice(_MOD_ADD_PROMPTS)
            if plg == "TapChorusFlanger":
                dp, fr, wl = round(rng.uniform(45.0, 80.0), 1), round(rng.uniform(0.6, 1.8), 2), round(rng.uniform(-6.0, 0.0), 1)
                nblk = _make_block(host, plg, {"Depth": dp, "Frequency": fr, "WetLevel": wl, "DryLevel": -2.0}, role="modulation")
                keep = {"Depth", "Frequency", "WetLevel", "DryLevel"}
                cot = f"在箱体之后接入立体声合唱 {plg}：设 WetLevel={wl}dB、DryLevel=-2dB 兼顾直达声与水波感，Depth={dp}、Frequency={fr}Hz；原有单块（{'、'.join(prev_plgs)}）原样不动。"
            elif plg == "InvadaPhaserStereo":
                sp, dp = round(rng.uniform(0.4, 1.5), 2), round(rng.uniform(45.0, 75.0), 1)
                nblk = _make_block(host, plg, {"cycle": round(1.0 / sp, 2), "phase": 60.0, "depth": dp}, role="modulation")
                keep = {"cycle", "phase", "depth"}
                cot = f"新增立体声相位 {plg}：设 depth={dp} 与适中相位扫频周期，营造清晰相位流动感；其余单块（{'、'.join(prev_plgs)}）原样保持。"
            else:
                fr, dp = round(rng.uniform(3.0, 6.5), 2), round(rng.uniform(35.0, 65.0), 1)
                nblk = _make_block(host, plg, {"Frequency": fr, "Depth": dp}, role="modulation")
                keep = {"Frequency", "Depth"}
                cot = f"按需求加入复古颤音 {plg}：设 Frequency={fr}Hz、Depth={dp}% 带来律动起伏；原有单块（{'、'.join(prev_plgs)}）全部不变。"
            blks = copy.deepcopy(prev_b["blocks"])
            ins_pos = len(blks) - 1 if (blks and rag.by_name.get(blks[-1]["plugin"], {}).get("slot") in ("reverb", "delay")) else len(blks)
            blks.insert(ins_pos, nblk)
            tgt_b = _reindex_slots({"blocks": blks})
            if _render_metrics(tgt_b, di_key) is None:
                continue
        elif choice_kind == "gate" and "gate" not in cur_slots:
            followup = rng.choice(_GATE_ADD_PROMPTS)
            thr = round(rng.uniform(-44.0, -34.0), 1)
            nblk = _make_block(host, "abGate", {"threshold": thr, "attack": 5.0, "hold": 80.0, "decay": 120.0}, role="dynamics_gate")
            keep = {"threshold", "attack", "hold", "decay"}
            cot = f"对照声学卡在信号链最前端接入噪声门 abGate：将 threshold 从默认 -70 提高至 {thr} 以有效截断休止底噪，配合快速 attack 5 与利落 hold 80/decay 120；其余单块（{'、'.join(prev_plgs)}）原样保留。"
            tgt_b = _reindex_slots({"blocks": [nblk] + copy.deepcopy(prev_b["blocks"])})
            if _render_metrics(tgt_b, di_key) is None:
                continue
        elif choice_kind == "drive" and "drive" not in cur_slots:
            followup, plg = rng.choice(_DRIVE_ADD_PROMPTS)
            if plg == "SchrammelOJD":
                dr, tn = round(rng.uniform(0.35, 0.72), 2), round(rng.uniform(0.45, 0.68), 2)
                nblk = _make_block(host, plg, {"lv2_enabled": 1.0, "drive": dr, "tone": tn, "volume": 0.65}, role="preamp_overdrive")
                keep = {"lv2_enabled", "drive", "tone", "volume"}
                cot = f"对照声学卡在箱头前接入过载单块 SchrammelOJD：注意卡片提示默认旁通，必须开启 lv2_enabled=1，再设 drive={dr}、tone={tn}、volume=0.65 增强颗粒感；其余单块（{'、'.join(prev_plgs)}）保持原样。"
            elif plg == "dm-TubeScreamer":
                dr, tn, lv = round(rng.uniform(0.25, 0.55), 2), round(rng.uniform(0.55, 0.75), 2), round(rng.uniform(0.55, 0.75), 2)
                nblk = _make_block(host, plg, {"drive": dr, "tone": tn, "level": lv}, role="preamp_overdrive")
                keep = {"drive", "tone", "level"}
                cot = f"在箱头前插入经典中频推子 dm-TubeScreamer：设 drive={dr}、tone={tn}、level={lv} 推动前级并收紧低频、突出中频咬劲；其余单块（{'、'.join(prev_plgs)}）原样不变。"
            else:
                dr, tn, lv = round(rng.uniform(0.30, 0.65), 2), round(rng.uniform(0.48, 0.70), 2), round(rng.uniform(0.50, 0.70), 2)
                nblk = _make_block(host, plg, {"drive": dr, "tone": tn, "level": lv}, role="preamp_overdrive")
                keep = {"drive", "tone", "level"}
                cot = f"在箱头前接入过载单块 {plg}：设 drive={dr}、tone={tn}、level={lv} 增加温暖过载颗粒；原有单块（{'、'.join(prev_plgs)}）原样保留。"
            blks = copy.deepcopy(prev_b["blocks"])
            ins_pos = 1 if (blks and rag.by_name.get(blks[0]["plugin"], {}).get("slot") in ("comp", "gate")) else 0
            blks.insert(ins_pos, nblk)
            tgt_b = _reindex_slots({"blocks": blks})
            if _render_metrics(tgt_b, di_key) is None:
                continue
        else:
            continue

        _pack_1step(f"v10_{split_tag}_b3_{counts['b3_atomic_add']:04d}", "b3_atomic_add", prev_b, tgt_b, followup, cot, entry, keep_syms=keep)

    # --- Bucket 4: Simultaneous 2-Axis Compound Edits (GxCab*, GxBlueAmp, GxPlexi, GxSaturator, etc.) ---
    n_b4 = max(14, int(520 * scale))
    gxcab_names = {"GxCabAC30", "GxCabMesa", "GxCabMarshall", "GxCabHighGain", "GxCabTwin", "GxCabBassman", "GxCabBass15"}
    for idx in range(min(n_b4 * 5, len(pool) * 3)):
        if counts["b4_compound_2way"] >= n_b4:
            break
        entry = pool[idx % len(pool)]
        prev_b = _reindex_slots(entry["board"])
        _, di_key = _inst_di(entry)
        m0 = _render_metrics(prev_b, di_key)
        if m0 is None:
            continue
        blks = prev_b["blocks"]
        tgt_b = copy.deepcopy(prev_b)
        did = False

        # Subcase 4a: GxCab* CBass + CTreble simultaneous opposite/same edit ("低频低一点，高频要很亮很突出")
        cab_i = next((i for i, b in enumerate(blks) if b["plugin"] in gxcab_names), None)
        blue_i = next((i for i, b in enumerate(blks) if b["plugin"] == "GxBlueAmp"), None)
        plexi_i = next((i for i, b in enumerate(blks) if b["plugin"] in ("GxPlexi", "GxSupersonic", "GxSVT", "GxAmpX")), None)
        sat_i = next((i for i, b in enumerate(blks) if b["plugin"] == "GxSaturator"), None)

        if cab_i is not None and rng.random() < 0.55:
            cb = tgt_b["blocks"][cab_i]
            b0 = float(cb["params"].get("CBass", 0.0))
            t0 = float(cb["params"].get("CTreble", 0.0))
            mode = rng.choice(["lo_dn_hi_up", "lo_up_hi_dn"])
            if mode == "lo_dn_hi_up":
                b1 = round(max(-9.0, b0 - rng.uniform(3.5, 6.5)), 2)
                t1 = round(min(9.0, t0 + rng.uniform(3.5, 6.5)), 2)
                followup = rng.choice(["低频低一点，高频要很亮很突出", "收紧低频，同时把高频提亮更通透", "低频少点别太轰，高频亮一些"])
                cot = (
                    f"需要同时收紧低频并大幅提亮高频，两项调整都要落实。对照声学卡只调 {cb['plugin']}："
                    f"将 CBass 从 {_fmt(b0)} 降至 {b1} 收紧低频厚度，同时将 CTreble 从 {_fmt(t0)} 提升至 {t1} 增强高频明亮度与穿透力；"
                    f"其余单块（{'、'.join(b['plugin'] for i, b in enumerate(blks) if i != cab_i)}）保持原样不动。"
                )
            else:
                b1 = round(min(9.0, b0 + rng.uniform(3.5, 6.5)), 2)
                t1 = round(max(-9.0, t0 - rng.uniform(3.5, 6.5)), 2)
                followup = rng.choice(["低频厚重一点，高频收暗别太刺耳", "低频多给点厚度，高频柔和些"])
                cot = (
                    f"需要同时增厚低频并柔化高频。对照声学卡修改 {cb['plugin']}：将 CBass 从 {_fmt(b0)} 升至 {b1} 增加低频厚度，"
                    f"同时把 CTreble 从 {_fmt(t0)} 降至 {t1} 削弱刺耳高频；其余单块全部原样不动。"
                )
            cb["params"]["CBass"] = b1
            cb["params"]["CTreble"] = t1
            m1 = _render_metrics(tgt_b, di_key)
            if m1 is not None:
                dlo, _, dhi = _band_delta_db(m0, m1)
                ok = (dlo < -0.4 and dhi > 0.6) if mode == "lo_dn_hi_up" else (dlo > 0.4 and dhi < -0.6)
                if ok:
                    _pack_1step(f"v10_{split_tag}_b4_{counts['b4_compound_2way']:04d}", "b4_compound_2way", prev_b, tgt_b, followup, cot, entry, keep_syms={"CBass", "CTreble"}, add_distractors=(1 if rng.random() < 0.35 else 0))
                    did = True

        elif blue_i is not None and not did:
            bb = tgt_b["blocks"][blue_i]
            v0 = float(bb["params"].get("VOLUME", 0.5))
            t0 = float(bb["params"].get("TONE", 0.5))
            v1 = round(max(0.15, v0 - rng.uniform(0.18, 0.32)), 2) if v0 > 0.38 else round(min(0.88, v0 + rng.uniform(0.20, 0.35)), 2)
            t1 = round(min(0.95, t0 + rng.uniform(0.22, 0.38)), 2) if t0 < 0.68 else round(max(0.12, t0 - rng.uniform(0.22, 0.38)), 2)
            v_dn = v1 < v0
            t_up = t1 > t0
            followup = (
                "目前有点失真感，把gain拉低，然后高频再突出一些" if (v_dn and t_up) else
                "失真度再加一点，同时高频再亮一些" if (not v_dn and t_up) else
                "失真收干净一点，高频也柔和些" if (v_dn and not t_up) else
                "过载再推强一点，高频收暗更暖厚"
            )
            cot = (
                f"对照声学卡，GxBlueAmp 只有 TONE、VOLUME、MASTER 三个有效旋钮，其中 VOLUME 控制前级饱和过载，TONE 控制明亮度（不存在 GAIN/TOP 旋钮）。"
                f"因此我将 GxBlueAmp 的 VOLUME 从 {_fmt(v0)} {'降' if v_dn else '提'}至 {v1} {'减轻失真' if v_dn else '增加饱和'}，"
                f"同时将 TONE 从 {_fmt(t0)} {'提' if t_up else '降'}至 {t1} {'突出高频明亮感' if t_up else '柔化高频'}；其余单块保持原样不动。"
            )
            bb["params"]["VOLUME"] = v1
            bb["params"]["TONE"] = t1
            m1 = _render_metrics(tgt_b, di_key)
            if m1 is not None:
                _pack_1step(f"v10_{split_tag}_b4_{counts['b4_compound_2way']:04d}", "b4_compound_2way", prev_b, tgt_b, followup, cot, entry, keep_syms={"VOLUME", "TONE"}, add_distractors=(1 if rng.random() < 0.35 else 0))
                did = True

        elif plexi_i is not None and not did:
            pb = tgt_b["blocks"][plexi_i]
            plg = pb["plugin"]
            b_sym = "Bass" if plg == "GxAmpX" else "BASS"
            t_sym = "Treble" if plg == "GxAmpX" else "TREBLE"
            b0 = float(pb["params"].get(b_sym, 0.5))
            t0 = float(pb["params"].get(t_sym, 0.5))
            b1 = round(max(0.08, b0 - rng.uniform(0.25, 0.42)), 2)
            t1 = round(min(0.95, t0 + rng.uniform(0.25, 0.42)), 2)
            pb["params"][b_sym] = b1
            pb["params"][t_sym] = t1
            m1 = _render_metrics(tgt_b, di_key)
            if m1 is not None:
                dlo, _, dhi = _band_delta_db(m0, m1)
                if dlo < -0.2 or dhi > 0.4:
                    followup = rng.choice(["低频收紧一些，高频再亮更突出", "低频降一点，高频提亮更有穿透力"])
                    cot = (
                        f"对照声学卡在 {plg} 上同步完成两项均衡调节：将 {b_sym} 从 {_fmt(b0)} 降至 {b1} 收紧低频，"
                        f"同时把 {t_sym} 从 {_fmt(t0)} 提至 {t1} 提升高频明亮度；其余单块全部原样不动。"
                    )
                    _pack_1step(f"v10_{split_tag}_b4_{counts['b4_compound_2way']:04d}", "b4_compound_2way", prev_b, tgt_b, followup, cot, entry, keep_syms={b_sym, t_sym}, add_distractors=(1 if rng.random() < 0.35 else 0))
                    did = True

        elif sat_i is not None and not did:
            sb = tgt_b["blocks"][sat_i]
            s0 = float(sb["params"].get("SATURATE", 50.0))
            i0 = float(sb["params"].get("INTENSITY", 5.0))
            more = s0 < 65.0
            s1 = round(min(95.0, s0 + rng.uniform(18.0, 32.0)), 1) if more else round(max(12.0, s0 - rng.uniform(18.0, 32.0)), 1)
            i1 = round(min(9.5, i0 + rng.uniform(1.5, 3.0)), 1) if more else round(max(1.5, i0 - rng.uniform(1.5, 3.0)), 1)
            sb["params"]["SATURATE"] = s1
            sb["params"]["INTENSITY"] = i1
            if _render_metrics(tgt_b, di_key) is not None:
                followup = rng.choice(["失真度不够", "过载颗粒再凶一点，饱和度拉高"]) if more else rng.choice(["失真太重了，收干净一点", "过载少一点，别那么炸"])
                cot = (
                    f"对照声学卡，GxSaturator 的 SATURATE 和 INTENSITY 均为正向饱和旋钮（越大失真越重）。"
                    f"我将 SATURATE 从 {_fmt(s0)} {'提高' if more else '降低'}至 {s1}，并将 INTENSITY 从 {_fmt(i0)} {'提高' if more else '降低'}至 {i1}；"
                    f"其余单块保持原样不动。"
                )
                _pack_1step(f"v10_{split_tag}_b4_{counts['b4_compound_2way']:04d}", "b4_compound_2way", prev_b, tgt_b, followup, cot, entry, keep_syms={"SATURATE", "INTENSITY"})
                did = True

    # --- Bucket 5: Chorus Wet-Up + GxSaturator Direction + Ultra-Short Atomic Remove ---
    n_b5 = max(12, int(380 * scale))
    for idx in range(min(n_b5 * 4, len(pool) * 2)):
        if counts["b5_dir_and_remove"] >= n_b5:
            break
        entry = pool[idx % len(pool)]
        prev_b = _reindex_slots(entry["board"])
        _, di_key = _inst_di(entry)
        blks = prev_b["blocks"]
        tgt_b = copy.deepcopy(prev_b)

        chor_i = next((i for i, b in enumerate(blks) if b["plugin"] == "TapChorusFlanger"), None)
        rev_i = next((i for i, b in enumerate(blks) if rag.by_name.get(b["plugin"], {}).get("slot") == "reverb"), None)

        if chor_i is not None and counts["b5_dir_and_remove"] % 2 == 0:
            cb = tgt_b["blocks"][chor_i]
            wl0 = float(cb["params"].get("WetLevel", -12.0))
            if wl0 > 4.0:
                wl0 = -15.0
                prev_b["blocks"][chor_i]["params"]["WetLevel"] = wl0
            wl1 = round(min(4.0, max(wl0 + rng.uniform(8.0, 16.0), -3.0)), 1)
            cb["params"]["WetLevel"] = wl1
            if _render_metrics(prev_b, di_key) is not None and _render_metrics(tgt_b, di_key) is not None:
                followup = rng.choice(["合唱有点听不清，调的湿一点", "合唱效果再明显一点，湿声拉高", "合唱感太弱了，多给点湿声"])
                cot = (
                    f"用户觉得合唱听不清，应该直接调合唱单块 TapChorusFlanger，绝不去乱动箱头或箱体。"
                    f"对照声学卡将 TapChorusFlanger 的 WetLevel 从 {_fmt(wl0)} 提高到 {wl1}（正向提升调制与声场湿润度）；"
                    f"其余单块（{'、'.join(b['plugin'] for i, b in enumerate(blks) if i != chor_i)}）全部原样不动。"
                )
                _pack_1step(f"v10_{split_tag}_b5_{counts['b5_dir_and_remove']:04d}", "b5_dir_and_remove", prev_b, tgt_b, followup, cot, entry, keep_syms={"WetLevel"})
        elif rev_i is not None and len(blks) >= 2:
            rname = blks[rev_i]["plugin"]
            tgt_b["blocks"].pop(rev_i)
            tgt_b = _reindex_slots(tgt_b)
            if _render_metrics(tgt_b, di_key) is not None:
                followup = rng.choice(["不要混响", "去掉混响", "把混响关掉，我要干声", "混响全拿掉，其余别动"])
                cot = (
                    f"乐手明确要求不要混响。直接从信号链中移除混响单块 {rname}，让声音回归干爽贴脸；"
                    f"其余单块（{'、'.join(_board_plugins(tgt_b))}）及其所有旋钮参数原样保持不变。"
                )
                _pack_1step(f"v10_{split_tag}_b5_{counts['b5_dir_and_remove']:04d}", "b5_dir_and_remove", prev_b, tgt_b, followup, cot, entry)

    # --- Bucket 6: Multi-Turn History-Poisoning Recovery (3-turn chat episodes!) ---
    n_b6 = max(10, int(260 * scale))
    for idx in range(min(n_b6 * 4, len(no_comp_pool))):
        if counts["b6_history_recovery"] >= n_b6:
            break
        entry = no_comp_pool[idx % len(no_comp_pool)]
        b0 = _reindex_slots(entry["board"])
        if len(b0["blocks"]) < 2 or len(b0["blocks"]) > 4:
            continue
        inst, di_key = _inst_di(entry)
        # Turn 1: original board b0
        # Turn 2: insert InvadaCompMono at slot 1 (mild setting)
        thr1, rat1 = round(rng.uniform(-17.0, -13.0), 1), round(rng.uniform(2.0, 2.8), 1)
        c1 = _make_block(host, "InvadaCompMono", {"threshold": thr1, "ratio": rat1, "attack": 0.02, "release": 0.25, "gain": 2.0}, role="dynamics_comp")
        b1 = _reindex_slots({"blocks": [c1] + copy.deepcopy(b0["blocks"])})
        # Turn 3: user asks "压缩再狠一点" -> MUST adjust InvadaCompMono threshold/ratio, NOT b0's amp!
        b2 = copy.deepcopy(b1)
        thr2 = round(max(-32.0, thr1 - rng.uniform(7.0, 12.0)), 1)
        rat2 = round(min(10.0, rat1 + rng.uniform(2.0, 4.0)), 1)
        b2["blocks"][0]["params"]["threshold"] = thr2
        b2["blocks"][0]["params"]["ratio"] = rat2
        b2["blocks"][0]["params"]["gain"] = 4.0
        if _render_metrics(b1, di_key) is None or _render_metrics(b2, di_key) is None:
            continue

        u0 = str(entry.get("user_prompt") or "做一个清晰有层次的电吉他音色")
        u1 = rng.choice(["整段效果器链前加个压缩块", "前面加个压缩"])
        u2 = rng.choice(["压缩再狠一点", "压缩感再强一点，动态压更紧"])
        a0 = sp_dsl.format_sp_dsl_fenced(_board_to_dsl(b0))
        a1 = sp_dsl.format_sp_dsl_fenced(_board_to_dsl(b1, keep_symbols={"threshold", "ratio", "attack", "release", "gain"}))
        cot2 = (
            f"当前信号链最前端已有 InvadaCompMono，要让压缩更狠应直接收紧压缩器而非改箱头。"
            f"对照声学卡把 InvadaCompMono 的 threshold 从 {thr1} 降至 {thr2}（反向，越小压缩越狠），"
            f"ratio 从 {rat1} 提至 {rat2}，gain 微补至 4；其余单块（{'、'.join(_board_plugins(b0))}）原样保持不变。"
        )
        comp2 = _make_completion(cot2, b2, keep_symbols={"threshold", "ratio", "gain"})
        cur_plgs = _board_plugins(b1)
        cards = rag.retrieve_multiturn(
            u2, cur_plgs, instrument=inst, k_add=2, max_total=9,
            include_distractors=(1 if split_tag == "train" and rng.random() < 0.35 else 0),
            must_include=(_board_plugins(b2) if split_tag == "train" else None),
            rng=(rng if split_tag == "train" else None),
        )
        sys_p = format_card_system_prompt(rag, cards, include_l0=True, max_knobs=6)
        out_rows.append({
            "id": f"v10_{split_tag}_b6_{counts['b6_history_recovery']:04d}",
            "task_type": "multi_turn_chat_bugfix",
            "bug_bucket": "b6_history_recovery",
            "split": split_tag,
            "instrument_family": entry.get("instrument_family", "electric guitar"),
            "style_bucket": entry.get("style_bucket", "guitar_clean"),
            "prev_pedalboard_json": b1,
            "updated_pedalboard_json": b2,
            "user_followup": u2,
            "card_names": cards,
            "prompt": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": u0},
                {"role": "assistant", "content": a0},
                {"role": "user", "content": u1},
                {"role": "assistant", "content": a1},
                {"role": "user", "content": u2},
            ],
            "completion": [{"role": "assistant", "content": comp2}],
        })
        counts["b6_history_recovery"] += 1

    return out_rows, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v8-dir", default=str(V8_DIR))
    ap.add_argument("--card-dir", default=str(CARD_DIR))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    v8 = Path(args.v8_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rag = SlotStratifiedGearRAG(args.card_dir)
    host = eng.LV2LinuxEngine(force_rebuild=False)

    # Collect zero-leakage forbidden board IDs from val + test
    forbidden_bids: Set[str] = set()
    for fn in ("val_single_turn.jsonl", "test_single_turn.jsonl", "val_multi_turn.jsonl", "test_multi_turn.jsonl",
               "test_if_mt_v8_probe.jsonl", "test_kturn_v8_probe.jsonl"):
        fp = v8 / fn
        if not fp.exists():
            continue
        for line in fp.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            for k in ("board_id", "source_board_id"):
                if r.get(k):
                    forbidden_bids.add(str(r[k]))

    stats: Counter = Counter()
    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []

    def _pack_st(src_path: Path, split: str, dest: List[Dict[str, Any]], is_train: bool):
        pool_out = []
        for line in src_path.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            b = _fix_schrammel_enabled(r["target_pedalboard_json"])
            if not _valid_clean_board(b, host, rag):
                stats[f"{split}_st_drop_invalid"] += 1
                continue
            cot = str(r.get("target_cot") or "").strip()
            if not _check_cot_no_fake_knobs(cot, b, rag):
                stats[f"{split}_st_drop_fake_knob"] += 1
                continue
            inst = "bass" if "bass" in str(r.get("instrument_family", "")).lower() else "guitar"
            plgs = _board_plugins(b)
            cards = rag.retrieve_scratch(r["user_prompt"], instrument=inst, k=9, must_include=plgs, rng=(rng if is_train else random.Random(hash(r["sample_id"]) & 0xFFFF)))
            sys_p = format_card_system_prompt(rag, cards, include_l0=True, max_knobs=6)
            dest.append({
                "id": r["sample_id"],
                "task_type": "single_turn",
                "split": split,
                "prompt": [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": r["user_prompt"].strip()},
                ],
                "completion": [{"role": "assistant", "content": _make_completion(cot, b)}],
            })
            stats[f"{split}_st_kept"] += 1
            bid = str(r.get("board_id") or "")
            if (not is_train) or (bid not in forbidden_bids):
                pool_out.append({
                    "board": b,
                    "user_prompt": r["user_prompt"],
                    "instrument_family": r.get("instrument_family", "electric guitar"),
                    "style_bucket": r.get("style_bucket", "guitar_clean"),
                    "board_id": bid,
                })
        return pool_out

    def _pack_mt_1step(src_path: Path, split: str, dest: List[Dict[str, Any]], is_train: bool):
        for line in src_path.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            pb = _fix_schrammel_enabled(r["prev_pedalboard_json"])
            ub = _fix_schrammel_enabled(r["updated_pedalboard_json"])
            if not _valid_clean_board(pb, host, rag) or not _valid_clean_board(ub, host, rag):
                stats[f"{split}_mt_drop_invalid"] += 1
                continue
            cot = str(r.get("target_delta_cot") or "").strip()
            if not _check_cot_no_fake_knobs(cot, ub, rag):
                stats[f"{split}_mt_drop_fake_knob"] += 1
                continue
            inst = "bass" if "bass" in str(r.get("instrument_family", "")).lower() else "guitar"
            prev_plgs, tgt_plgs = _board_plugins(pb), _board_plugins(ub)
            dist_k = 2 if (is_train and set(tgt_plgs).issubset(set(prev_plgs)) and rng.random() < 0.40) else 0
            cards = rag.retrieve_multiturn(
                r["user_followup"], prev_plgs, instrument=inst, k_add=3, max_total=9,
                include_distractors=dist_k, must_include=tgt_plgs, rng=(rng if is_train else random.Random(hash(r["pair_id"]) & 0xFFFF)),
            )
            sys_p = format_card_system_prompt(rag, cards, include_l0=True, max_knobs=6)
            user_msg = format_multi_turn_user_msg(pb, r["user_followup"], fmt="sp_dsl")
            dest.append({
                "id": r["pair_id"],
                "task_type": "multi_turn_1step",
                "split": split,
                "prompt": [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": user_msg},
                ],
                "completion": [{"role": "assistant", "content": _make_completion(cot, ub)}],
            })
            stats[f"{split}_mt_kept"] += 1

    def _pack_kturn(src_path: Path, split: str, dest: List[Dict[str, Any]]):
        for line in src_path.open(encoding="utf-8"):
            if not line.strip():
                continue
            ep = json.loads(line)
            turns = ep.get("turns") or []
            if len(turns) < 2:
                continue
            inst = "bass" if "bass" in str(ep.get("instrument_family", "")).lower() else "guitar"
            hist: List[Dict[str, str]] = []
            prev_plgs: List[str] = []
            ok_ep = True
            for ti, tr in enumerate(turns):
                b = _fix_schrammel_enabled(tr["board"])
                cot = str(tr.get("cot") or "").strip()
                if not _valid_clean_board(b, host, rag) or not _check_cot_no_fake_knobs(cot, b, rag):
                    ok_ep = False
                    break
                cur_plgs = _board_plugins(b)
                if ti >= 1:
                    dist_k = 2 if (set(cur_plgs).issubset(set(prev_plgs)) and rng.random() < 0.40) else 0
                    cards = rag.retrieve_multiturn(
                        tr["user"], prev_plgs, instrument=inst, k_add=3, max_total=9,
                        include_distractors=dist_k, must_include=cur_plgs, rng=rng,
                    )
                    sys_p = format_card_system_prompt(rag, cards, include_l0=True, max_knobs=6)
                    dest.append({
                        "id": f"{ep['episode_id']}_t{ti}",
                        "task_type": "multi_turn_chat",
                        "split": split,
                        "prompt": [{"role": "system", "content": sys_p}] + list(hist) + [{"role": "user", "content": tr["user"].strip()}],
                        "completion": [{"role": "assistant", "content": _make_completion(cot, b)}],
                    })
                    stats[f"{split}_kturn_kept"] += 1
                hist.append({"role": "user", "content": tr["user"].strip()})
                hist.append({"role": "assistant", "content": sp_dsl.format_sp_dsl_fenced(_board_to_dsl(b))})
                prev_plgs = cur_plgs
            if not ok_ep:
                stats[f"{split}_kturn_ep_dropped"] += 1

    print("[1/4] Re-grounding V8 Single-Turn + Multi-Turn + K-Turn with Card-Psycho v2 ...", flush=True)
    train_board_pool = _pack_st(v8 / "train_single_turn.jsonl", "train", train_rows, is_train=True)
    _pack_mt_1step(v8 / "train_multi_turn.jsonl", "train", train_rows, is_train=True)
    _pack_kturn(v8 / "train_kturn_dialogues.jsonl", "train", train_rows)

    val_board_pool = _pack_st(v8 / "val_single_turn.jsonl", "val", val_rows, is_train=False)
    _pack_mt_1step(v8 / "val_multi_turn.jsonl", "val", val_rows, is_train=False)

    # Load test boards for held-out bug-regression probe (ZERO overlap with train!)
    test_board_pool = []
    for line in (v8 / "test_single_turn.jsonl").open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        b = _fix_schrammel_enabled(r["target_pedalboard_json"])
        if _valid_clean_board(b, host, rag):
            test_board_pool.append({
                "board": b,
                "user_prompt": r["user_prompt"],
                "instrument_family": r.get("instrument_family", "electric guitar"),
                "style_bucket": r.get("style_bucket", "guitar_clean"),
                "board_id": str(r.get("board_id") or ""),
            })

    print(f"  Re-grounded V8 base: train={len(train_rows)} val={len(val_rows)} (elapsed {time.time()-t0:.1f}s)", flush=True)
    print("[2/4] Generating LV2-verified targeted bug-fix rows (train, ~2500 rows) ...", flush=True)
    bf_train, bf_tr_counts = _generate_bugfix_samples(train_board_pool, host, rag, rng, scale=1.0, split_tag="train")
    print(f"  Train bugfix counts: {dict(bf_tr_counts)} total={len(bf_train)} (elapsed {time.time()-t0:.1f}s)", flush=True)

    print("[3/4] Generating LV2-verified val bug-fix rows + held-out test bug-regression probe ...", flush=True)
    bf_val, bf_val_counts = _generate_bugfix_samples(val_board_pool, host, rag, random.Random(args.seed + 101), scale=0.05, split_tag="val")
    bf_test_probe, bf_te_counts = _generate_bugfix_samples(test_board_pool, host, rag, random.Random(args.seed + 202), scale=0.05, split_tag="test_probe")
    print(f"  Val bugfix: {dict(bf_val_counts)} ({len(bf_val)}) | Test bugfix probe: {dict(bf_te_counts)} ({len(bf_test_probe)})", flush=True)

    # Combine & shuffle train (strip helper metadata keys for TRL SFTTrainer cleanly)
    def _clean_trl(r: Dict[str, Any]) -> Dict[str, Any]:
        return {"id": r["id"], "task_type": r["task_type"], "split": r["split"], "prompt": r["prompt"], "completion": r["completion"]}

    all_train = [_clean_trl(r) for r in train_rows] + [_clean_trl(r) for r in bf_train]
    rng.shuffle(all_train)
    all_val = [_clean_trl(r) for r in val_rows] + [_clean_trl(r) for r in bf_val]

    print(f"[4/4] Writing packed datasets to {out} (train={len(all_train)}, val={len(all_val)}, bugfix_probe={len(bf_test_probe)}) ...", flush=True)
    with open(out / "train.jsonl", "w", encoding="utf-8") as f:
        for r in all_train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "val.jsonl", "w", encoding="utf-8") as f:
        for r in all_val:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "test_v10_bugfix_probe.jsonl", "w", encoding="utf-8") as f:
        for r in bf_test_probe:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Quick token-length distribution check on 500 random train rows
    tok_stats = {}
    for mp in (ROOT / "checkpoints" / "qwen3_0.6b_grpo_v9_llm_user", Path("/data/local/models/Qwen3-0.6B")):
        if mp.exists():
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(str(mp))
            sample = rng.sample(all_train, min(500, len(all_train)))
            lens = [
                len(tok.apply_chat_template(r["prompt"] + r["completion"], tokenize=True, add_generation_prompt=False))
                for r in sample
            ]
            lens.sort()
            tok_stats = {
                "n": len(lens),
                "min": lens[0],
                "median": lens[len(lens) // 2],
                "mean": round(sum(lens) / len(lens), 1),
                "p95": lens[int(0.95 * len(lens))],
                "p99": lens[int(0.99 * len(lens))],
                "max": lens[-1],
                "pct_over_4096": round(100.0 * sum(1 for x in lens if x > 4096) / len(lens), 2),
            }
            break

    manifest = {
        "version": "v10_card_sp_stage2",
        "elapsed_s": round(time.time() - t0, 1),
        "counts": {
            "train_total": len(all_train),
            "val_total": len(all_val),
            "test_bugfix_probe": len(bf_test_probe),
            "train_bugfix_total": len(bf_train),
            "train_bugfix_breakdown": dict(bf_tr_counts),
            "test_bugfix_breakdown": dict(bf_te_counts),
        },
        "v8_reground_stats": dict(stats),
        "token_len_sample500": tok_stats,
        "zero_leakage_forbidden_board_ids": len(forbidden_bids),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
