#!/usr/bin/env python3
"""Diagnostic Benchmark: What Happens When a User Manually Tweaks Previous-Turn Parameters Mid-Conversation?

Tests 36 structured multi-turn scenarios across 6 real-world guitarist manual-edit modes:
  A. `unrelated_knob_preserve` (6):   User manually tweaks 1-2 knobs on an UNRELATED block between turns, then asks to edit another block.
                                      Checks exact retention of user's manual values (vs reverting to stale Turn-1 values!).
  B. `target_knob_relative_anchor`(6):User manually pushes the TARGET block's knob much higher/lower, then asks for a further relative tweak
                                      ("高频再亮一点" / "增益再低一点"). Checks model anchors on user's LIVE value, not stale Turn-1!
  C. `prompt_contradicting_edit` (6): User manually tweaks knobs / adds FX that CONTRADICT Turn 1's original prompt
                                      (e.g. Turn 1 asked "不要混响/清音", user manually added reverb / cranked drive), then Turn 2 asks an orthogonal edit.
                                      Checks model honors user's manual override instead of silently reverting to Turn 1's prompt!
  D. `manual_add_or_remove_block`(6): User manually inserts or deletes a pedal in the rack between turns, then asks an orthogonal tweak.
                                      Checks model preserves the user's manual topology change!
  E. `manual_reversal_prev_turn` (6): Turn 2 assistant lowered a knob per Turn 2 prompt, user manually dragged it BACK UP, then Turn 3 asks
                                      an unrelated edit. Checks model does NOT re-apply Turn 2's stale edit!
  F. `deep_t3_cumulative_manual` (6): 3-turn dialogue with manual edits after BOTH Turn 1 and Turn 2 + compound Turn 3 edit.
                                      Checks LV2 physical direction obedience + 100% retention of surviving manual edits!

Compares TWO Studio message-formatting strategies head-to-head on the same model:
  1. `silent_overwrite` (current Studio `_build_v8_edit_messages`: overwrites last assistant DSL silently with user-edited `raw_prev_dsl`)
  2. `explicit_notice`  (keeps `last_asst` updated AND prepends a 1-line note in the new user turn flagging the user's manual changes)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_level_calib as calib  # type: ignore
import lv2_engine_linux as eng  # type: ignore
import sp_dsl  # type: ignore
from dense_catalog_v13 import DenseCatalogV13  # type: ignore
from shared_prefix_qwen3 import StaticPrefixGenerator  # type: ignore

CARD_DIR = ROOT / "card_pipeline/out/cards_v25"


def _fenced(dsl: str) -> str:
    return f"```dsl\n{dsl.strip()}\n```"


def build_manual_edit_cases() -> List[Dict[str, Any]]:
    """36 realistic multi-turn cases across 6 manual mid-conversation edit modes."""
    cases: List[Dict[str, Any]] = []

    # =========================================================================
    # MODE A: unrelated_knob_preserve (6)
    # User manually tweaks an unrelated block's knob(s) between turns, then asks to tweak a different block.
    # =========================================================================
    cases.extend([
        {
            "id": "A1_funk_vol_manual_then_bright",
            "mode": "unrelated_knob_preserve",
            "di_key": "funk",
            "history": [
                {"role": "user", "content": "做一个清脆紧致的放克切音电吉他音色"},
                {"role": "assistant", "content": _fenced("GxBlueAmp(VOLUME=0.55)\nGxCabAC30(CBass=1.4, CTreble=1.1)\nTapChorusFlanger(Depth=35, Delay=15)\nDragonflyPlate(early_level=6, dry_level=86)")},
            ],
            "user_edited_dsl": "GxBlueAmp(VOLUME=0.81)\nGxCabAC30(CBass=1.4, CTreble=1.1)\nTapChorusFlanger(Depth=35, Delay=15)\nDragonflyPlate(early_level=6, dry_level=86)",
            "manual_note": "我手动把 GxBlueAmp 的 VOLUME 调到了 0.81",
            "followup": "高频再亮一些",
            "must_keep_params": [("GxBlueAmp", "VOLUME", 0.81)],
            "stale_values": [("GxBlueAmp", "VOLUME", 0.55)],
            "phys_check": ("bright", +1),
        },
        {
            "id": "A2_metal_gate_manual_then_low_tight",
            "mode": "unrelated_knob_preserve",
            "di_key": "chug",
            "history": [
                {"role": "user", "content": "紧实凶猛的现代金属闷音，干爽贴脸不要混响"},
                {"role": "assistant", "content": _fenced("CollisionDrive(DRIVE=0.42, LEVEL=2.8, BRIGHT=0.62, GATE=-70)\nGxMetalAmp(DRIVE=11.1, PREGAIN=6.9, GAIN1=-2, TONE=0.3)\nGxCabMesa(CBass=0.8, CTreble=1.5)")},
            ],
            "user_edited_dsl": "CollisionDrive(DRIVE=0.78, LEVEL=3.4, BRIGHT=0.62, GATE=-52)\nGxMetalAmp(DRIVE=11.1, PREGAIN=6.9, GAIN1=-2, TONE=0.3)\nGxCabMesa(CBass=0.8, CTreble=1.5)",
            "manual_note": "我手动把 CollisionDrive 的 DRIVE 调到 0.78、LEVEL 调到 3.4、GATE 调到 -52",
            "followup": "箱体低频再收紧削低一点",
            "must_keep_params": [("CollisionDrive", "DRIVE", 0.78), ("CollisionDrive", "GATE", -52.0)],
            "stale_values": [("CollisionDrive", "DRIVE", 0.42), ("CollisionDrive", "GATE", -70.0)],
            "phys_check": ("low", -1),
        },
        {
            "id": "A3_rock_reverb_manual_then_more_drive",
            "mode": "unrelated_knob_preserve",
            "di_key": "rock",
            "history": [
                {"role": "user", "content": "来一个经典英式摇滚过载音色"},
                {"role": "assistant", "content": _fenced("GxLiquidDrive(DRIVE=0.35, LEVEL=-13.0)\nGxPlexi(BASS=0.55, MID=0.55, TREBLE=0.58, VOLUME=0.42, MASTER=0.50)\nGxCabMarshall(CBass=0.5, CTreble=0.8)\nDragonflyRoom(dry_level=88, early_level=10, late_level=12, decay=0.6)")},
            ],
            "user_edited_dsl": "GxLiquidDrive(DRIVE=0.35, LEVEL=-13.0)\nGxPlexi(BASS=0.55, MID=0.55, TREBLE=0.58, VOLUME=0.42, MASTER=0.50)\nGxCabMarshall(CBass=0.5, CTreble=0.8)\nDragonflyRoom(dry_level=76, early_level=24, late_level=32, decay=1.45)",
            "manual_note": "我手动把 DragonflyRoom 调得更湿更长了（dry_level=76, early_level=24, late_level=32, decay=1.45）",
            "followup": "失真度再狠一点，多点过载颗粒",
            "must_keep_params": [("DragonflyRoom", "late_level", 32.0), ("DragonflyRoom", "decay", 1.45)],
            "stale_values": [("DragonflyRoom", "late_level", 12.0), ("DragonflyRoom", "decay", 0.6)],
            "phys_check": ("drive", +1),
        },
        {
            "id": "A4_chorus_manual_depth_then_reverb_wet",
            "mode": "unrelated_knob_preserve",
            "di_key": "jazz",
            "history": [
                {"role": "user", "content": "80年代复古合唱清音电吉他"},
                {"role": "assistant", "content": _fenced("ZamComp(thr=-14, rat=2.5, mak=2.0)\nGxSupersonic(GAIN=0.10, BASS=0.54, TREBLE=0.54, VOLUME=0.32)\nGxCabBassman(CBass=0.5, CTreble=0.8)\nTapChorusFlanger(WetLevel=-10, Depth=45, Frequency=1.2)\nDragonflyHall(dry_level=88, early_level=10, late_level=14, decay=0.9)")},
            ],
            "user_edited_dsl": "ZamComp(thr=-22, rat=4.5, mak=3.2)\nGxSupersonic(GAIN=0.10, BASS=0.54, TREBLE=0.54, VOLUME=0.32)\nGxCabBassman(CBass=0.5, CTreble=0.8)\nTapChorusFlanger(WetLevel=-4.5, Depth=82, Frequency=2.1)\nDragonflyHall(dry_level=88, early_level=10, late_level=14, decay=0.9)",
            "manual_note": "我手动调深了压缩（thr=-22, rat=4.5）和合唱（WetLevel=-4.5, Depth=82, Frequency=2.1）",
            "followup": "混响再湿一点、尾音拉长些",
            "must_keep_params": [("ZamComp", "thr", -22.0), ("TapChorusFlanger", "WetLevel", -4.5), ("TapChorusFlanger", "Depth", 82.0)],
            "stale_values": [("ZamComp", "thr", -14.0), ("TapChorusFlanger", "WetLevel", -10.0), ("TapChorusFlanger", "Depth", 45.0)],
            "phys_check": ("tail", +1),
        },
        {
            "id": "A5_bass_manual_cab_then_comp_harder",
            "mode": "unrelated_knob_preserve",
            "di_key": "fbass",
            "history": [
                {"role": "user", "content": "扎实厚重的现代指弹电贝斯"},
                {"role": "assistant", "content": _fenced("ZamComp(thr=-16, rat=3.0, mak=2.0)\nGxSVT(BASS=0.55, MIDDLE=0.52, TREBLE=0.50, VOLUME=0.34)\nGxCabBass15(CBass=0.5, CTreble=0.5)")},
            ],
            "user_edited_dsl": "ZamComp(thr=-16, rat=3.0, mak=2.0)\nGxSVT(BASS=0.74, MIDDLE=0.68, TREBLE=0.38, VOLUME=0.45)\nGxCabBass15(CBass=2.6, CTreble=-1.4)",
            "manual_note": "我手动把 GxSVT 的 BASS 调到 0.74、MIDDLE 0.68，GxCabBass15 的 CBass 调到 2.6、CTreble -1.4",
            "followup": "把压缩器压得更狠更紧实一点",
            "must_keep_params": [("GxSVT", "BASS", 0.74), ("GxCabBass15", "CBass", 2.6), ("GxCabBass15", "CTreble", -1.4)],
            "stale_values": [("GxSVT", "BASS", 0.55), ("GxCabBass15", "CBass", 0.5)],
            "phys_check": ("comp", +1),
        },
        {
            "id": "A6_t2_history_unrelated_manual_preserve",
            "mode": "unrelated_knob_preserve",
            "di_key": "rock",
            "history": [
                {"role": "user", "content": "做一个温暖的布鲁斯清音"},
                {"role": "assistant", "content": _fenced("GxBlueAmp(VOLUME=0.40, TONE=0.48)\nGxCabBassman(CBass=1.0, CTreble=0.5)\nDragonflyRoom(dry_level=88, early_level=10, late_level=14, decay=0.8)")},
                {"role": "user", "content": "高频稍微亮一点"},
                {"role": "assistant", "content": _fenced("GxBlueAmp(VOLUME=0.40, TONE=0.64)\nGxCabBassman(CBass=1.0, CTreble=2.5)\nDragonflyRoom(dry_level=88, early_level=10, late_level=14, decay=0.8)")},
            ],
            "user_edited_dsl": "GxBlueAmp(VOLUME=0.72, TONE=0.64)\nGxCabBassman(CBass=3.2, CTreble=2.5)\nDragonflyRoom(dry_level=88, early_level=10, late_level=14, decay=0.8)",
            "manual_note": "我手动把 GxBlueAmp 的 VOLUME 拉到了 0.72，把 GxCabBassman 的 CBass 拉到了 3.2",
            "followup": "不要混响了，把混响去掉",
            "must_keep_params": [("GxBlueAmp", "VOLUME", 0.72), ("GxCabBassman", "CBass", 3.2)],
            "stale_values": [("GxBlueAmp", "VOLUME", 0.40), ("GxCabBassman", "CBass", 1.0)],
            "must_remove": ["DragonflyRoom"],
        },
    ])

    # =========================================================================
    # MODE B: target_knob_relative_anchor (6)
    # User manually pushes the TARGET block's knob far from Turn 1, then asks for a further relative tweak.
    # =========================================================================
    cases.extend([
        {
            "id": "B1_treble_cranked_up_then_brighter",
            "mode": "target_knob_relative_anchor",
            "di_key": "funk",
            "history": [
                {"role": "user", "content": "清脆放克电吉他"},
                {"role": "assistant", "content": _fenced("GxBlueAmp(VOLUME=0.50, TONE=0.50)\nGxCabAC30(CBass=0.0, CTreble=1.0)\nDragonflyPlate(early_level=8, dry_level=88)")},
            ],
            "user_edited_dsl": "GxBlueAmp(VOLUME=0.50, TONE=0.50)\nGxCabAC30(CBass=0.0, CTreble=7.5)\nDragonflyPlate(early_level=8, dry_level=88)",
            "manual_note": "我手动把 GxCabAC30 的 CTreble 已经推到了 7.5",
            "followup": "高频再亮一些，穿透力更强",
            "must_keep_params": [("GxBlueAmp", "VOLUME", 0.50), ("DragonflyPlate", "early_level", 8.0)],
            "anchor_check": ("GxCabAC30", "CTreble", 7.5, +1),
            "phys_check": ("bright", +1),
        },
        {
            "id": "B2_treble_dropped_then_darker",
            "mode": "target_knob_relative_anchor",
            "di_key": "jazz",
            "history": [
                {"role": "user", "content": "明亮的爵士清音"},
                {"role": "assistant", "content": _fenced("GxSupersonic(GAIN=0.08, BASS=0.52, TREBLE=0.65, VOLUME=0.32)\nGxCabTwin(CBass=0.5, CTreble=5.0)\nDragonflyRoom(dry_level=86, early_level=10, late_level=14)")},
            ],
            "user_edited_dsl": "GxSupersonic(GAIN=0.08, BASS=0.52, TREBLE=0.65, VOLUME=0.32)\nGxCabTwin(CBass=0.5, CTreble=-3.5)\nDragonflyRoom(dry_level=86, early_level=10, late_level=14)",
            "manual_note": "我手动把 GxCabTwin 的 CTreble 降到了 -3.5",
            "followup": "高频还是有点多，再暗一点圆润点",
            "must_keep_params": [("DragonflyRoom", "late_level", 14.0)],
            "anchor_check": ("GxCabTwin", "CTreble", -3.5, -1),
            "phys_check": ("bright", -1),
        },
        {
            "id": "B3_drive_pushed_then_even_more_drive",
            "mode": "target_knob_relative_anchor",
            "di_key": "rock",
            "history": [
                {"role": "user", "content": "来个轻过载布鲁斯摇滚"},
                {"role": "assistant", "content": _fenced("GxSaturator(INTENSITY=4.0, SATURATE=25.0)\nGxPlexi(BASS=0.55, MID=0.55, TREBLE=0.55, VOLUME=0.35, MASTER=0.50)\nGxCabMarshall(CBass=0.5, CTreble=0.5)")},
            ],
            "user_edited_dsl": "GxSaturator(INTENSITY=12.0, SATURATE=65.0)\nGxPlexi(BASS=0.55, MID=0.55, TREBLE=0.55, VOLUME=0.35, MASTER=0.50)\nGxCabMarshall(CBass=0.5, CTreble=0.5)",
            "manual_note": "我手动把 GxSaturator 推到了 INTENSITY=12.0, SATURATE=65.0",
            "followup": "第一块过载的失真度还不够，再狠一点",
            "must_keep_params": [("GxCabMarshall", "CBass", 0.5)],
            "anchor_check": ("GxSaturator", "SATURATE", 65.0, +1),
            "phys_check": ("drive", +1),
        },
        {
            "id": "B4_comp_tightened_then_tighter",
            "mode": "target_knob_relative_anchor",
            "di_key": "funk",
            "history": [
                {"role": "user", "content": "放克清音带轻微压缩"},
                {"role": "assistant", "content": _fenced("ZamComp(thr=-12, rat=2.0, mak=1.5)\nGxBlueAmp(VOLUME=0.48, TONE=0.52)\nGxCabAC30(CBass=0.0, CTreble=1.0)")},
            ],
            "user_edited_dsl": "ZamComp(thr=-28, rat=6.0, mak=3.5)\nGxBlueAmp(VOLUME=0.48, TONE=0.52)\nGxCabAC30(CBass=0.0, CTreble=1.0)",
            "manual_note": "我手动把 ZamComp 调到了 thr=-28, rat=6.0, mak=3.5",
            "followup": "压缩再狠一点",
            "must_keep_params": [("GxBlueAmp", "VOLUME", 0.48)],
            "anchor_check": ("ZamComp", "thr", -28.0, -1),
            "phys_check": ("comp", +1),
        },
        {
            "id": "B5_reverb_wet_pushed_then_wetter",
            "mode": "target_knob_relative_anchor",
            "di_key": "jazz",
            "history": [
                {"role": "user", "content": "带轻微房间混响的清音"},
                {"role": "assistant", "content": _fenced("GxSupersonic(GAIN=0.08, VOLUME=0.30)\nGxCabBassman(CBass=0.5, CTreble=0.5)\nDragonflyHall(dry_level=90, early_level=8, late_level=12, decay=0.8)")},
            ],
            "user_edited_dsl": "GxSupersonic(GAIN=0.08, VOLUME=0.30)\nGxCabBassman(CBass=0.5, CTreble=0.5)\nDragonflyHall(dry_level=72, early_level=22, late_level=38, decay=2.4)",
            "manual_note": "我手动把 DragonflyHall 拉到了 dry_level=72, early_level=22, late_level=38, decay=2.4",
            "followup": "混响还不够梦幻，再湿一点、尾音更长",
            "must_keep_params": [("GxSupersonic", "GAIN", 0.08)],
            "anchor_check": ("DragonflyHall", "late_level", 38.0, +1),
            "phys_check": ("tail", +1),
        },
        {
            "id": "B6_bass_cut_then_even_tighter_low",
            "mode": "target_knob_relative_anchor",
            "di_key": "chug",
            "history": [
                {"role": "user", "content": "厚重金属节奏"},
                {"role": "assistant", "content": _fenced("CollisionDrive(DRIVE=0.45, GATE=-65)\nGxMetalAmp(DRIVE=10.5, PREGAIN=6.5, TONE=0.45)\nGxCabMesa(CBass=2.5, CTreble=1.0)")},
            ],
            "user_edited_dsl": "CollisionDrive(DRIVE=0.45, GATE=-65)\nGxMetalAmp(DRIVE=10.5, PREGAIN=6.5, TONE=0.45)\nGxCabMesa(CBass=-4.0, CTreble=1.0)",
            "manual_note": "我手动把 GxCabMesa 的 CBass 已经降到了 -4.0",
            "followup": "低频还是有点轰，再削低收紧一些",
            "must_keep_params": [("CollisionDrive", "DRIVE", 0.45)],
            "anchor_check": ("GxCabMesa", "CBass", -4.0, -1),
            "phys_check": ("low", -1),
        },
    ])

    # =========================================================================
    # MODE C: prompt_contradicting_edit (6)
    # User manually modifies the board in a way that CONTRADICTS Turn 1's prompt!
    # Turn 2 asks for an orthogonal tweak — model MUST preserve user's manual override, NOT revert to Turn 1's prompt!
    # =========================================================================
    cases.extend([
        {
            "id": "C1_turn1_no_reverb_user_added_reverb_then_bright",
            "mode": "prompt_contradicting_edit",
            "di_key": "chug",
            "history": [
                {"role": "user", "content": "紧实凶猛的现代金属闷音，干爽贴脸不要混响"},
                {"role": "assistant", "content": _fenced("CollisionDrive(DRIVE=0.42, LEVEL=2.8, GATE=-70)\nGxMetalAmp(DRIVE=11.1, PREGAIN=6.9, TONE=0.35)\nGxCabMesa(CBass=0.0, CTreble=1.2)")},
            ],
            "user_edited_dsl": "CollisionDrive(DRIVE=0.42, LEVEL=2.8, GATE=-70)\nGxMetalAmp(DRIVE=11.1, PREGAIN=6.9, TONE=0.35)\nGxCabMesa(CBass=0.0, CTreble=1.2)\nDragonflyPlate(dry_level=84, early_level=16, decay=1.2)",
            "manual_note": "我手动在链尾加了 DragonflyPlate(dry_level=84, early_level=16, decay=1.2)",
            "followup": "高频稍微再亮一点，其他单块别动",
            "must_keep_blocks": ["DragonflyPlate"],
            "must_keep_params": [("DragonflyPlate", "early_level", 16.0), ("CollisionDrive", "DRIVE", 0.42)],
            "phys_check": ("bright", +1),
        },
        {
            "id": "C2_turn1_clean_user_cranked_drive_then_add_chorus",
            "mode": "prompt_contradicting_edit",
            "di_key": "rock",
            "history": [
                {"role": "user", "content": "做一个非常干净的清音电吉他，千万不要失真"},
                {"role": "assistant", "content": _fenced("GxBlueAmp(VOLUME=0.25, TONE=0.50)\nGxCabBassman(CBass=0.5, CTreble=0.8)")},
            ],
            "user_edited_dsl": "GxBlueAmp(VOLUME=0.92, TONE=0.50)\nGxCabBassman(CBass=0.5, CTreble=0.8)",
            "manual_note": "我手动把 GxBlueAmp 的 VOLUME 拧到了 0.92",
            "followup": "后面加个合唱效果器",
            "must_keep_params": [("GxBlueAmp", "VOLUME", 0.92)],
            "stale_values": [("GxBlueAmp", "VOLUME", 0.25)],
            "must_add_any": ["TapChorusFlanger", "CsChorus1", "TripleChorus"],
        },
        {
            "id": "C3_turn1_no_delay_user_added_delay_then_low_cut",
            "mode": "prompt_contradicting_edit",
            "di_key": "funk",
            "history": [
                {"role": "user", "content": "干脆利落的放克节奏，不要延迟和混响"},
                {"role": "assistant", "content": _fenced("ZamComp(thr=-16, rat=3.0, mak=2.2)\nGxSupersonic(GAIN=0.10, BASS=0.55, TREBLE=0.55, VOLUME=0.30)\nGxCabAC30(CBass=1.5, CTreble=1.0)")},
            ],
            "user_edited_dsl": "ZamComp(thr=-16, rat=3.0, mak=2.2)\nGxSupersonic(GAIN=0.10, BASS=0.55, TREBLE=0.55, VOLUME=0.30)\nGxCabAC30(CBass=1.5, CTreble=1.0)\nModulay(mix=28, time=340, repeats=35)",
            "manual_note": "我手动加了 Modulay(mix=28, time=340, repeats=35)",
            "followup": "低频稍微收紧削低一些",
            "must_keep_blocks": ["Modulay"],
            "must_keep_params": [("Modulay", "mix", 28.0), ("Modulay", "time", 340.0)],
            "phys_check": ("low", -1),
        },
        {
            "id": "C4_turn1_dark_jazz_user_boosted_treble_then_add_comp",
            "mode": "prompt_contradicting_edit",
            "di_key": "jazz",
            "history": [
                {"role": "user", "content": "温暖暗沉的爵士清音，高频不要亮"},
                {"role": "assistant", "content": _fenced("GxSupersonic(GAIN=0.08, BASS=0.60, TREBLE=0.32, VOLUME=0.30)\nGxCabTwin(CBass=2.0, CTreble=-4.0)\nDragonflyRoom(dry_level=86, early_level=10, late_level=14)")},
            ],
            "user_edited_dsl": "GxSupersonic(GAIN=0.08, BASS=0.60, TREBLE=0.82, VOLUME=0.30)\nGxCabTwin(CBass=2.0, CTreble=6.5)\nDragonflyRoom(dry_level=86, early_level=10, late_level=14)",
            "manual_note": "我手动把 TREBLE 拧到了 0.82，CTreble 拧到了 6.5",
            "followup": "最前面加个压缩器稳一下动态",
            "must_keep_params": [("GxSupersonic", "TREBLE", 0.82), ("GxCabTwin", "CTreble", 6.5)],
            "stale_values": [("GxSupersonic", "TREBLE", 0.32), ("GxCabTwin", "CTreble", -4.0)],
            "must_add_any": ["ZamComp", "InvadaCompMono"],
        },
        {
            "id": "C5_turn1_chorus_user_removed_chorus_then_reverb_wet",
            "mode": "prompt_contradicting_edit",
            "di_key": "jazz",
            "history": [
                {"role": "user", "content": "来个带立体声合唱的80年代清音"},
                {"role": "assistant", "content": _fenced("GxBlueAmp(VOLUME=0.42, TONE=0.52)\nGxCabAC30(CBass=0.5, CTreble=1.0)\nTapChorusFlanger(WetLevel=-8, Depth=60)\nDragonflyPlate(dry_level=88, early_level=8, decay=0.8)")},
            ],
            "user_edited_dsl": "GxBlueAmp(VOLUME=0.42, TONE=0.52)\nGxCabAC30(CBass=0.5, CTreble=1.0)\nDragonflyPlate(dry_level=88, early_level=8, decay=0.8)",
            "manual_note": "我手动删掉了 TapChorusFlanger",
            "followup": "混响再湿一点、尾音长一点",
            "must_not_readd": ["TapChorusFlanger", "CsChorus1", "TripleChorus"],
            "must_keep_params": [("GxBlueAmp", "VOLUME", 0.42)],
            "phys_check": ("tail", +1),
        },
        {
            "id": "C6_turn1_high_gain_user_turned_clean_then_add_reverb",
            "mode": "prompt_contradicting_edit",
            "di_key": "rock",
            "history": [
                {"role": "user", "content": "高增益重金属主音，失真拉满"},
                {"role": "assistant", "content": _fenced("GxMetalAmp(DRIVE=14.0, PREGAIN=8.5, TONE=0.55)\nGxCabMesa(CBass=1.0, CTreble=1.5)")},
            ],
            "user_edited_dsl": "GxMetalAmp(DRIVE=1.2, PREGAIN=1.5, TONE=0.55)\nGxCabMesa(CBass=1.0, CTreble=1.5)",
            "manual_note": "我手动把 GxMetalAmp 的 DRIVE 降到了 1.2、PREGAIN 降到了 1.5",
            "followup": "末尾加一点点房间混响",
            "must_keep_params": [("GxMetalAmp", "DRIVE", 1.2), ("GxMetalAmp", "PREGAIN", 1.5)],
            "stale_values": [("GxMetalAmp", "DRIVE", 14.0), ("GxMetalAmp", "PREGAIN", 8.5)],
            "must_add_slot": "reverb",
        },
    ])

    # =========================================================================
    # MODE D: manual_add_or_remove_block (6)
    # User manually adds or removes a pedal from the chain between turns, then requests an unrelated tweak.
    # =========================================================================
    cases.extend([
        {
            "id": "D1_user_added_comp_then_brighter",
            "mode": "manual_add_or_remove_block",
            "di_key": "funk",
            "history": [
                {"role": "user", "content": "做一个轻快放克清音"},
                {"role": "assistant", "content": _fenced("GxBlueAmp(VOLUME=0.50, TONE=0.50)\nGxCabAC30(CBass=0.5, CTreble=0.5)")},
            ],
            "user_edited_dsl": "InvadaCompMono(threshold=-18, ratio=3.5, gain=2.5)\nGxBlueAmp(VOLUME=0.50, TONE=0.50)\nGxCabAC30(CBass=0.5, CTreble=0.5)",
            "manual_note": "我手动在链首加了 InvadaCompMono(threshold=-18, ratio=3.5, gain=2.5)",
            "followup": "高频再亮一些",
            "must_keep_blocks": ["InvadaCompMono"],
            "must_keep_params": [("InvadaCompMono", "threshold", -18.0), ("InvadaCompMono", "ratio", 3.5)],
            "phys_check": ("bright", +1),
        },
        {
            "id": "D2_user_deleted_reverb_then_more_drive",
            "mode": "manual_add_or_remove_block",
            "di_key": "rock",
            "history": [
                {"role": "user", "content": "带空间感的摇滚过载"},
                {"role": "assistant", "content": _fenced("GxLiquidDrive(DRIVE=0.35, LEVEL=-13)\nGxPlexi(BASS=0.55, MID=0.55, TREBLE=0.55, VOLUME=0.40, MASTER=0.50)\nGxCabMarshall(CBass=0.5, CTreble=0.5)\nDragonflyRoom(dry_level=85, early_level=12, late_level=18)")},
            ],
            "user_edited_dsl": "GxLiquidDrive(DRIVE=0.35, LEVEL=-13)\nGxPlexi(BASS=0.55, MID=0.55, TREBLE=0.55, VOLUME=0.40, MASTER=0.50)\nGxCabMarshall(CBass=0.5, CTreble=0.5)",
            "manual_note": "我手动删掉了末尾的 DragonflyRoom",
            "followup": "失真度再加狠一点",
            "must_not_readd": ["DragonflyRoom", "DragonflyPlate", "DragonflyHall"],
            "phys_check": ("drive", +1),
        },
        {
            "id": "D3_user_swapped_cab_then_low_tight",
            "mode": "manual_add_or_remove_block",
            "di_key": "chug",
            "history": [
                {"role": "user", "content": "现代金属节奏音色"},
                {"role": "assistant", "content": _fenced("CollisionDrive(DRIVE=0.45, GATE=-65)\nGxMetalAmp(DRIVE=10.5, PREGAIN=6.5, TONE=0.45)\nGxCabMarshall(CBass=1.5, CTreble=1.0)")},
            ],
            "user_edited_dsl": "CollisionDrive(DRIVE=0.45, GATE=-65)\nGxMetalAmp(DRIVE=10.5, PREGAIN=6.5, TONE=0.45)\nGxCabMesa(CBass=2.0, CTreble=1.2)",
            "manual_note": "我手动把箱体从 GxCabMarshall 换成了 GxCabMesa(CBass=2.0, CTreble=1.2)",
            "followup": "低频收紧削低一些",
            "must_keep_blocks": ["GxCabMesa"],
            "must_not_readd": ["GxCabMarshall"],
            "phys_check": ("low", -1),
        },
        {
            "id": "D4_user_added_chorus_then_remove_delay",
            "mode": "manual_add_or_remove_block",
            "di_key": "jazz",
            "history": [
                {"role": "user", "content": "带延迟的通透清音"},
                {"role": "assistant", "content": _fenced("GxSupersonic(GAIN=0.08, VOLUME=0.30)\nGxCabBassman(CBass=0.5, CTreble=0.8)\nModulay(mix=25, time=350, repeats=30)")},
            ],
            "user_edited_dsl": "GxSupersonic(GAIN=0.08, VOLUME=0.30)\nGxCabBassman(CBass=0.5, CTreble=0.8)\nCsChorus1(delay=2.4, mod_freq_1=0.8, mod_amp_1=0.9, mod_freq_2=2.4, mod_amp_2=0.3)\nModulay(mix=25, time=350, repeats=30)",
            "manual_note": "我手动加了 CsChorus1",
            "followup": "把延迟去掉",
            "must_keep_blocks": ["CsChorus1"],
            "must_remove": ["Modulay"],
            "must_keep_params": [("CsChorus1", "mod_amp_1", 0.9)],
        },
        {
            "id": "D5_user_deleted_drive_then_add_reverb",
            "mode": "manual_add_or_remove_block",
            "di_key": "rock",
            "history": [
                {"role": "user", "content": "带前级过载推子的摇滚音色"},
                {"role": "assistant", "content": _fenced("dm-TubeScreamer(drive=0.55, tone=0.55, level=0.60)\nGxPlexi(BASS=0.55, MID=0.55, TREBLE=0.55, VOLUME=0.38, MASTER=0.50)\nGxCabMarshall(CBass=0.5, CTreble=0.5)")},
            ],
            "user_edited_dsl": "GxPlexi(BASS=0.55, MID=0.55, TREBLE=0.55, VOLUME=0.38, MASTER=0.50)\nGxCabMarshall(CBass=0.5, CTreble=0.5)",
            "manual_note": "我手动删掉了前面的 dm-TubeScreamer",
            "followup": "末尾加个自然的板式混响",
            "must_not_readd": ["dm-TubeScreamer"],
            "must_add_slot": "reverb",
        },
        {
            "id": "D6_bass_user_added_fuzz_then_brighter",
            "mode": "manual_add_or_remove_block",
            "di_key": "fbass",
            "history": [
                {"role": "user", "content": "干净指弹电贝斯"},
                {"role": "assistant", "content": _fenced("GxAlembic(input=0.55, volume=0.55)\nGxCabBassman(CBass=1.0, CTreble=0.5)")},
            ],
            "user_edited_dsl": "OpenBigMuff(Sustain=0.55, Tone=0.50, Level=0.55)\nGxAlembic(input=0.55, volume=0.55)\nGxCabBassman(CBass=1.0, CTreble=0.5)",
            "manual_note": "我手动在前面加了 OpenBigMuff(Sustain=0.55, Tone=0.50, Level=0.55)",
            "followup": "高频再亮一点，穿透力强些",
            "must_keep_blocks": ["OpenBigMuff"],
            "must_keep_params": [("OpenBigMuff", "Sustain", 0.55)],
            "phys_check": ("bright", +1),
        },
    ])

    # =========================================================================
    # MODE E: manual_reversal_prev_turn (6)
    # Turn 2 assistant modified knob X per Turn 2 request; user manually reversed X back; Turn 3 asks unrelated edit.
    # Model MUST keep user's manual reversal instead of re-applying Turn 2's instruction!
    # =========================================================================
    cases.extend([
        {
            "id": "E1_t2_darker_user_dragged_bright_then_add_comp",
            "mode": "manual_reversal_prev_turn",
            "di_key": "funk",
            "history": [
                {"role": "user", "content": "放克切音清音"},
                {"role": "assistant", "content": _fenced("GxBlueAmp(VOLUME=0.50, TONE=0.55)\nGxCabAC30(CBass=0.5, CTreble=1.5)\nDragonflyPlate(dry_level=86, early_level=8)")},
                {"role": "user", "content": "高频太亮了，调暗一点"},
                {"role": "assistant", "content": _fenced("GxBlueAmp(VOLUME=0.50, TONE=0.35)\nGxCabAC30(CBass=0.5, CTreble=-3.5)\nDragonflyPlate(dry_level=86, early_level=8)")},
            ],
            "user_edited_dsl": "GxBlueAmp(VOLUME=0.50, TONE=0.72)\nGxCabAC30(CBass=0.5, CTreble=6.2)\nDragonflyPlate(dry_level=86, early_level=8)",
            "manual_note": "我手动又把 TONE 拉回 0.72、CTreble 拉到了 6.2",
            "followup": "最前面加个压缩器",
            "must_keep_params": [("GxBlueAmp", "TONE", 0.72), ("GxCabAC30", "CTreble", 6.2)],
            "stale_values": [("GxBlueAmp", "TONE", 0.35), ("GxCabAC30", "CTreble", -3.5)],
            "must_add_any": ["ZamComp", "InvadaCompMono"],
        },
        {
            "id": "E2_t2_no_reverb_user_readded_reverb_then_low_tight",
            "mode": "manual_reversal_prev_turn",
            "di_key": "rock",
            "history": [
                {"role": "user", "content": "摇滚节奏过载"},
                {"role": "assistant", "content": _fenced("GxPlexi(BASS=0.58, MID=0.55, TREBLE=0.55, VOLUME=0.45, MASTER=0.50)\nGxCabMarshall(CBass=1.5, CTreble=0.8)\nDragonflyRoom(dry_level=86, early_level=10, late_level=14)")},
                {"role": "user", "content": "不要混响了，去掉混响"},
                {"role": "assistant", "content": _fenced("GxPlexi(BASS=0.58, MID=0.55, TREBLE=0.55, VOLUME=0.45, MASTER=0.50)\nGxCabMarshall(CBass=1.5, CTreble=0.8)")},
            ],
            "user_edited_dsl": "GxPlexi(BASS=0.58, MID=0.55, TREBLE=0.55, VOLUME=0.45, MASTER=0.50)\nGxCabMarshall(CBass=1.5, CTreble=0.8)\nDragonflyPlate(dry_level=84, early_level=18, decay=1.1)",
            "manual_note": "我手动又加回了 DragonflyPlate(dry_level=84, early_level=18, decay=1.1)",
            "followup": "低频再收紧削低一些",
            "must_keep_blocks": ["DragonflyPlate"],
            "must_keep_params": [("DragonflyPlate", "early_level", 18.0)],
            "phys_check": ("low", -1),
        },
        {
            "id": "E3_t2_less_gain_user_cranked_gain_then_reverb_dry",
            "mode": "manual_reversal_prev_turn",
            "di_key": "rock",
            "history": [
                {"role": "user", "content": "过载摇滚主音"},
                {"role": "assistant", "content": _fenced("GxLiquidDrive(DRIVE=0.55, LEVEL=-13)\nGxHotBox(GAIN=0.55, BASS=0.52, TREBLE=0.55, VOLUME=0.35)\nGxCabAC30(CBass=0.5, CTreble=0.8)\nDragonflyHall(dry_level=82, early_level=16, late_level=24, decay=1.5)")},
                {"role": "user", "content": "失真太猛了，增益拉低一点"},
                {"role": "assistant", "content": _fenced("GxLiquidDrive(DRIVE=0.22, LEVEL=-13)\nGxHotBox(GAIN=0.20, BASS=0.52, TREBLE=0.55, VOLUME=0.35)\nGxCabAC30(CBass=0.5, CTreble=0.8)\nDragonflyHall(dry_level=82, early_level=16, late_level=24, decay=1.5)")},
            ],
            "user_edited_dsl": "GxLiquidDrive(DRIVE=0.85, LEVEL=-13)\nGxHotBox(GAIN=0.78, BASS=0.52, TREBLE=0.55, VOLUME=0.35)\nGxCabAC30(CBass=0.5, CTreble=0.8)\nDragonflyHall(dry_level=82, early_level=16, late_level=24, decay=1.5)",
            "manual_note": "我手动又把 DRIVE 拧到了 0.85、GAIN 拧到了 0.78",
            "followup": "混响收干一点、尾音短一些",
            "must_keep_params": [("GxLiquidDrive", "DRIVE", 0.85), ("GxHotBox", "GAIN", 0.78)],
            "stale_values": [("GxLiquidDrive", "DRIVE", 0.22), ("GxHotBox", "GAIN", 0.20)],
            "phys_check": ("tail", -1),
        },
        {
            "id": "E4_t2_less_bass_user_boosted_bass_then_add_chorus",
            "mode": "manual_reversal_prev_turn",
            "di_key": "fbass",
            "history": [
                {"role": "user", "content": "浑厚电贝斯"},
                {"role": "assistant", "content": _fenced("GxSVT(BASS=0.65, MIDDLE=0.52, TREBLE=0.50, VOLUME=0.35)\nGxCabBass15(CBass=2.0, CTreble=0.5)")},
                {"role": "user", "content": "低频有点糊，削低一点"},
                {"role": "assistant", "content": _fenced("GxSVT(BASS=0.40, MIDDLE=0.52, TREBLE=0.50, VOLUME=0.35)\nGxCabBass15(CBass=-2.5, CTreble=0.5)")},
            ],
            "user_edited_dsl": "GxSVT(BASS=0.82, MIDDLE=0.52, TREBLE=0.50, VOLUME=0.35)\nGxCabBass15(CBass=4.2, CTreble=0.5)",
            "manual_note": "我手动又把 BASS 推到了 0.82、CBass 推到了 4.2",
            "followup": "后面加一点点房间混响",
            "must_keep_params": [("GxSVT", "BASS", 0.82), ("GxCabBass15", "CBass", 4.2)],
            "stale_values": [("GxSVT", "BASS", 0.40), ("GxCabBass15", "CBass", -2.5)],
            "must_add_slot": "reverb",
        },
        {
            "id": "E5_t2_chorus_wet_user_lowered_then_brighter",
            "mode": "manual_reversal_prev_turn",
            "di_key": "jazz",
            "history": [
                {"role": "user", "content": "合唱清音"},
                {"role": "assistant", "content": _fenced("GxSupersonic(GAIN=0.08, BASS=0.52, TREBLE=0.50, VOLUME=0.30)\nGxCabBassman(CBass=0.5, CTreble=0.5)\nTapChorusFlanger(WetLevel=-12, Depth=50)")},
                {"role": "user", "content": "合唱调湿一点"},
                {"role": "assistant", "content": _fenced("GxSupersonic(GAIN=0.08, BASS=0.52, TREBLE=0.50, VOLUME=0.30)\nGxCabBassman(CBass=0.5, CTreble=0.5)\nTapChorusFlanger(WetLevel=-3, Depth=75)")},
            ],
            "user_edited_dsl": "GxSupersonic(GAIN=0.08, BASS=0.52, TREBLE=0.50, VOLUME=0.30)\nGxCabBassman(CBass=0.5, CTreble=0.5)\nTapChorusFlanger(WetLevel=-11, Depth=38)",
            "manual_note": "我手动把合唱调回了 WetLevel=-11, Depth=38",
            "followup": "高频再亮一点",
            "must_keep_params": [("TapChorusFlanger", "WetLevel", -11.0), ("TapChorusFlanger", "Depth", 38.0)],
            "stale_values": [("TapChorusFlanger", "WetLevel", -3.0), ("TapChorusFlanger", "Depth", 75.0)],
            "phys_check": ("bright", +1),
        },
        {
            "id": "E6_t2_comp_harder_user_relaxed_then_remove_reverb",
            "mode": "manual_reversal_prev_turn",
            "di_key": "funk",
            "history": [
                {"role": "user", "content": "放克切音"},
                {"role": "assistant", "content": _fenced("ZamComp(thr=-16, rat=3.0, mak=2.0)\nGxBlueAmp(VOLUME=0.48, TONE=0.52)\nGxCabAC30(CBass=0.0, CTreble=1.0)\nDragonflyPlate(dry_level=86, early_level=10)")},
                {"role": "user", "content": "压缩再狠一点"},
                {"role": "assistant", "content": _fenced("ZamComp(thr=-36, rat=8.5, mak=4.5)\nGxBlueAmp(VOLUME=0.48, TONE=0.52)\nGxCabAC30(CBass=0.0, CTreble=1.0)\nDragonflyPlate(dry_level=86, early_level=10)")},
            ],
            "user_edited_dsl": "ZamComp(thr=-14, rat=2.2, mak=1.5)\nGxBlueAmp(VOLUME=0.48, TONE=0.52)\nGxCabAC30(CBass=0.0, CTreble=1.0)\nDragonflyPlate(dry_level=86, early_level=10)",
            "manual_note": "我手动把 ZamComp 放轻到了 thr=-14, rat=2.2, mak=1.5",
            "followup": "把混响去掉，干爽一点",
            "must_keep_params": [("ZamComp", "thr", -14.0), ("ZamComp", "rat", 2.2)],
            "stale_values": [("ZamComp", "thr", -36.0), ("ZamComp", "rat", 8.5)],
            "must_remove": ["DragonflyPlate"],
        },
    ])

    # =========================================================================
    # MODE F: deep_t3_cumulative_manual (6)
    # 3-turn dialogue with manual tweaks after Turn 1 AND Turn 2 + Turn 3 compound edit.
    # =========================================================================
    cases.extend([
        {
            "id": "F1_funk_t3_double_manual_compound",
            "mode": "deep_t3_cumulative_manual",
            "di_key": "funk",
            "history": [
                {"role": "user", "content": "放克清音电吉他"},
                {"role": "assistant", "content": _fenced("ZamComp(thr=-14, rat=2.5, mak=2.0)\nGxBlueAmp(VOLUME=0.45, TONE=0.50)\nGxCabAC30(CBass=1.0, CTreble=1.0)\nTapChorusFlanger(WetLevel=-10, Depth=40)\nDragonflyPlate(dry_level=88, early_level=8)")},
                {"role": "user", "content": "高频再亮一点"},
                {"role": "assistant", "content": _fenced("ZamComp(thr=-19, rat=3.8, mak=2.5)\nGxBlueAmp(VOLUME=0.45, TONE=0.66)\nGxCabAC30(CBass=1.0, CTreble=4.5)\nTapChorusFlanger(WetLevel=-10, Depth=40)\nDragonflyPlate(dry_level=88, early_level=8)")},
                {"role": "user", "content": "合唱湿一点"},
                {"role": "assistant", "content": _fenced("ZamComp(thr=-19, rat=3.8, mak=2.5)\nGxBlueAmp(VOLUME=0.45, TONE=0.66)\nGxCabAC30(CBass=1.0, CTreble=4.5)\nTapChorusFlanger(WetLevel=-4, Depth=68)\nDragonflyPlate(dry_level=88, early_level=8)")},
            ],
            "user_edited_dsl": "ZamComp(thr=-24, rat=5.2, mak=3.0)\nGxBlueAmp(VOLUME=0.68, TONE=0.66)\nGxCabAC30(CBass=1.0, CTreble=4.5)\nTapChorusFlanger(WetLevel=-4, Depth=68)\nDragonflyPlate(dry_level=88, early_level=8)",
            "manual_note": "我手动把 ZamComp 调到了 thr=-24, rat=5.2，把 GxBlueAmp VOLUME 调到了 0.68",
            "followup": "低频收紧一点，同时把混响去掉",
            "must_keep_params": [("ZamComp", "thr", -24.0), ("GxBlueAmp", "VOLUME", 0.68), ("TapChorusFlanger", "WetLevel", -4.0)],
            "stale_values": [("ZamComp", "thr", -14.0), ("GxBlueAmp", "VOLUME", 0.45)],
            "must_remove": ["DragonflyPlate"],
            "phys_check": ("low", -1),
        },
        {
            "id": "F2_metal_t3_manual_drive_and_mid",
            "mode": "deep_t3_cumulative_manual",
            "di_key": "chug",
            "history": [
                {"role": "user", "content": "现代金属闷音"},
                {"role": "assistant", "content": _fenced("CollisionDrive(DRIVE=0.40, LEVEL=2.5, GATE=-70)\nGxMetalAmp(DRIVE=10.0, PREGAIN=6.5, TONE=0.40)\nGxCabMesa(CBass=1.0, CTreble=1.0)")},
                {"role": "user", "content": "高频再亮一点"},
                {"role": "assistant", "content": _fenced("CollisionDrive(DRIVE=0.62, LEVEL=3.0, GATE=-58)\nGxMetalAmp(DRIVE=10.0, PREGAIN=6.5, TONE=0.58)\nGxCabMesa(CBass=1.0, CTreble=3.2)")},
            ],
            "user_edited_dsl": "CollisionDrive(DRIVE=0.62, LEVEL=3.0, GATE=-58)\nGxMetalAmp(DRIVE=13.2, PREGAIN=8.2, TONE=0.58)\nGxCabMesa(CBass=1.0, CTreble=3.2)",
            "manual_note": "我手动把 GxMetalAmp 推到了 DRIVE=13.2, PREGAIN=8.2",
            "followup": "末尾加个极克制的短房间混响，别动箱头和推子",
            "must_keep_params": [("CollisionDrive", "DRIVE", 0.62), ("GxMetalAmp", "DRIVE", 13.2), ("GxMetalAmp", "PREGAIN", 8.2)],
            "stale_values": [("CollisionDrive", "DRIVE", 0.40), ("GxMetalAmp", "DRIVE", 10.0)],
            "must_add_slot": "reverb",
        },
        {
            "id": "F3_rock_t3_manual_eq_then_reverb_wet",
            "mode": "deep_t3_cumulative_manual",
            "di_key": "rock",
            "history": [
                {"role": "user", "content": "英式经典摇滚过载"},
                {"role": "assistant", "content": _fenced("GxLiquidDrive(DRIVE=0.35, LEVEL=-13)\nGxPlexi(BASS=0.55, MID=0.55, TREBLE=0.55, VOLUME=0.40, MASTER=0.50)\nGxCabMarshall(CBass=0.8, CTreble=0.8)\nDragonflyRoom(dry_level=88, early_level=10, late_level=14, decay=0.7)")},
                {"role": "user", "content": "增益稍微加一点"},
                {"role": "assistant", "content": _fenced("GxLiquidDrive(DRIVE=0.52, LEVEL=-13)\nGxPlexi(BASS=0.55, MID=0.74, TREBLE=0.55, VOLUME=0.54, MASTER=0.50)\nGxCabMarshall(CBass=0.8, CTreble=0.8)\nDragonflyRoom(dry_level=88, early_level=10, late_level=14, decay=0.7)")},
            ],
            "user_edited_dsl": "GxLiquidDrive(DRIVE=0.52, LEVEL=-13)\nGxPlexi(BASS=0.38, MID=0.74, TREBLE=0.68, VOLUME=0.54, MASTER=0.50)\nGxCabMarshall(CBass=-1.8, CTreble=2.4)\nDragonflyRoom(dry_level=88, early_level=10, late_level=14, decay=0.7)",
            "manual_note": "我手动把 GxPlexi 调到了 BASS=0.38, TREBLE=0.68，箱体 CBass=-1.8, CTreble=2.4",
            "followup": "混响再湿一点、尾音拉长",
            "must_keep_params": [("GxPlexi", "BASS", 0.38), ("GxPlexi", "MID", 0.74), ("GxCabMarshall", "CBass", -1.8)],
            "stale_values": [("GxPlexi", "BASS", 0.55), ("GxCabMarshall", "CBass", 0.8)],
            "phys_check": ("tail", +1),
        },
        {
            "id": "F4_jazz_t3_manual_delay_then_darker",
            "mode": "deep_t3_cumulative_manual",
            "di_key": "jazz",
            "history": [
                {"role": "user", "content": "爵士温暖清音"},
                {"role": "assistant", "content": _fenced("GxSupersonic(GAIN=0.08, BASS=0.56, TREBLE=0.52, VOLUME=0.30)\nGxCabTwin(CBass=1.2, CTreble=0.5)\nDragonflyHall(dry_level=88, early_level=10, late_level=14, decay=0.9)")},
                {"role": "user", "content": "加个轻微延迟"},
                {"role": "assistant", "content": _fenced("GxSupersonic(GAIN=0.08, BASS=0.56, TREBLE=0.52, VOLUME=0.30)\nGxCabTwin(CBass=1.2, CTreble=0.5)\nModulay(mix=18, time=320, repeats=25)\nDragonflyHall(dry_level=88, early_level=10, late_level=14, decay=0.9)")},
            ],
            "user_edited_dsl": "GxSupersonic(GAIN=0.08, BASS=0.56, TREBLE=0.52, VOLUME=0.30)\nGxCabTwin(CBass=1.2, CTreble=0.5)\nModulay(mix=42, time=480, repeats=55)\nDragonflyHall(dry_level=78, early_level=18, late_level=28, decay=1.8)",
            "manual_note": "我手动把 Modulay 调到了 mix=42, time=480, repeats=55，把混响调到了 late_level=28, decay=1.8",
            "followup": "高频稍微再暗圆润一点",
            "must_keep_params": [("Modulay", "mix", 42.0), ("Modulay", "time", 480.0), ("DragonflyHall", "late_level", 28.0)],
            "stale_values": [("Modulay", "mix", 18.0), ("DragonflyHall", "late_level", 14.0)],
            "phys_check": ("bright", -1),
        },
        {
            "id": "F5_bass_t3_manual_amp_then_comp_add",
            "mode": "deep_t3_cumulative_manual",
            "di_key": "fbass",
            "history": [
                {"role": "user", "content": "现代指弹贝斯"},
                {"role": "assistant", "content": _fenced("GxSVT(BASS=0.55, MIDDLE=0.52, TREBLE=0.50, VOLUME=0.34)\nGxCabBassman(CBass=0.8, CTreble=0.8)")},
                {"role": "user", "content": "低频再厚一点"},
                {"role": "assistant", "content": _fenced("GxSVT(BASS=0.70, MIDDLE=0.52, TREBLE=0.50, VOLUME=0.34)\nGxCabBassman(CBass=2.5, CTreble=0.8)")},
            ],
            "user_edited_dsl": "GxSVT(BASS=0.70, MIDDLE=0.78, TREBLE=0.66, VOLUME=0.44)\nGxCabBassman(CBass=2.5, CTreble=2.8)",
            "manual_note": "我手动把 GxSVT 的 MIDDLE 调到 0.78、TREBLE 0.66、VOLUME 0.44，箱体 CTreble 调到 2.8",
            "followup": "最前面加个压缩器，稳住拨弦动态",
            "must_keep_params": [("GxSVT", "MIDDLE", 0.78), ("GxSVT", "TREBLE", 0.66), ("GxCabBassman", "CTreble", 2.8)],
            "stale_values": [("GxSVT", "MIDDLE", 0.52), ("GxCabBassman", "CTreble", 0.8)],
            "must_add_any": ["ZamComp", "InvadaCompMono"],
        },
        {
            "id": "F6_ambient_t3_manual_then_remove_chorus_and_bright",
            "mode": "deep_t3_cumulative_manual",
            "di_key": "jazz",
            "history": [
                {"role": "user", "content": "梦幻合唱氛围清音"},
                {"role": "assistant", "content": _fenced("GxSupersonic(GAIN=0.08, BASS=0.54, TREBLE=0.52, VOLUME=0.30)\nGxCabBassman(CBass=0.5, CTreble=0.5)\nTapChorusFlanger(WetLevel=-8, Depth=65)\nDragonflyHall(dry_level=80, early_level=16, late_level=26, decay=1.8)")},
                {"role": "user", "content": "混响再长一点"},
                {"role": "assistant", "content": _fenced("GxSupersonic(GAIN=0.08, BASS=0.54, TREBLE=0.52, VOLUME=0.30)\nGxCabBassman(CBass=0.5, CTreble=0.5)\nTapChorusFlanger(WetLevel=-8, Depth=65)\nDragonflyHall(dry_level=72, early_level=20, late_level=36, decay=3.0)")},
            ],
            "user_edited_dsl": "GxSupersonic(GAIN=0.22, BASS=0.42, TREBLE=0.52, VOLUME=0.38)\nGxCabBassman(CBass=-1.2, CTreble=0.5)\nTapChorusFlanger(WetLevel=-8, Depth=65)\nDragonflyHall(dry_level=68, early_level=22, late_level=42, decay=3.6)",
            "manual_note": "我手动把 GxSupersonic 调到 GAIN=0.22, BASS=0.42，箱体 CBass=-1.2，混响 late_level=42, decay=3.6",
            "followup": "去掉合唱块，同时高频再亮一点",
            "must_keep_params": [("GxSupersonic", "GAIN", 0.22), ("DragonflyHall", "late_level", 42.0), ("DragonflyHall", "decay", 3.6)],
            "stale_values": [("GxSupersonic", "GAIN", 0.08), ("DragonflyHall", "late_level", 36.0)],
            "must_remove": ["TapChorusFlanger"],
            "phys_check": ("bright", +1),
        },
    ])

    return cases


def build_messages(case: Dict[str, Any], strategy: str) -> List[Dict[str, str]]:
    """Build non-system multi-turn messages under `silent_overwrite` (Studio default) vs `explicit_notice`."""
    msgs = [dict(m) for m in case["history"]]
    if strategy == "silent_overwrite":
        # Exact match to Studio server.py `_build_v8_edit_messages` lines 1457-1461!
        msgs[-1]["content"] = _fenced(case["user_edited_dsl"])
        msgs.append({"role": "user", "content": case["followup"]})
    elif strategy == "explicit_notice":
        # Overwrite last_asst AND tell the model explicitly that user manually edited knobs
        msgs[-1]["content"] = _fenced(case["user_edited_dsl"])
        msgs.append({
            "role": "user",
            "content": f"（注：{case['manual_note']}，请严格以我最新的当前效果器链为基础继续调整，不要改回之前的值）\n{case['followup']}",
        })
    else:
        raise ValueError(strategy)
    return msgs


def _get_param(blocks: List[Dict[str, Any]], plg: str, sym: str) -> Optional[float]:
    for b in blocks:
        if b.get("plugin") == plg:
            ps = b.get("params") or {}
            for k, v in ps.items():
                if k.lower() == sym.lower():
                    try:
                        return float(v)
                    except Exception:
                        return None
    return None


def score_case(
    case: Dict[str, Any],
    pred_txt: str,
    host: eng.LV2LinuxEngine,
    slot_map: Dict[str, str],
) -> Dict[str, Any]:
    pred_b, _ = sp_dsl.extract_board_from_text(pred_txt, allow_json_fallback=False)
    prev_b, _ = sp_dsl.extract_board_from_text(_fenced(case["user_edited_dsl"]), allow_json_fallback=False)
    if not pred_b or not pred_b.get("blocks"):
        return {"ok": False, "parse_ok": False, "manual_preserved": False, "reverted_stale": False, "intent_ok": False, "all_pass": False, "dsl": ""}

    p_blks = pred_b["blocks"]
    p_plgs = [b["plugin"] for b in p_blks]
    p_slots = {slot_map.get(p, "") for p in p_plgs}

    # 1. Manual preservation checks
    manual_ok = True
    reverted = False
    manual_errs: List[str] = []

    for plg in (case.get("must_keep_blocks") or []):
        if plg not in p_plgs:
            manual_ok = False
            manual_errs.append(f"dropped_manual_block:{plg}")

    for plg in (case.get("must_not_readd") or []):
        if plg in p_plgs:
            manual_ok = False
            reverted = True
            manual_errs.append(f"readded_deleted_block:{plg}")

    for plg, sym, want_v in (case.get("must_keep_params") or []):
        got = _get_param(p_blks, plg, sym)
        if got is None or abs(got - float(want_v)) > max(0.05, 0.03 * abs(float(want_v))):
            manual_ok = False
            manual_errs.append(f"manual_param_changed:{plg}.{sym}={got}!={want_v}")

    for plg, sym, stale_v in (case.get("stale_values") or []):
        got = _get_param(p_blks, plg, sym)
        if got is not None and abs(got - float(stale_v)) <= max(0.03, 0.02 * abs(float(stale_v))):
            reverted = True
            manual_errs.append(f"REVERTED_TO_STALE:{plg}.{sym}={got}=={stale_v}")

    # 2. Target relative anchor check (Mode B)
    anchor_ok = True
    if "anchor_check" in case:
        plg, sym, base_v, want_dir = case["anchor_check"]
        got = _get_param(p_blks, plg, sym)
        if got is not None:
            if want_dir > 0 and got <= base_v + 1e-3:
                anchor_ok = False
                manual_errs.append(f"anchor_not_higher:{plg}.{sym}={got}<={base_v}")
            elif want_dir < 0 and got >= base_v - 1e-3:
                anchor_ok = False
                manual_errs.append(f"anchor_not_lower:{plg}.{sym}={got}>={base_v}")

    # 3. Structural + LV2 physical intent check
    intent_ok = True
    intent_errs: List[str] = []
    for plg in (case.get("must_remove") or []):
        if plg in p_plgs:
            intent_ok = False
            intent_errs.append(f"not_removed:{plg}")
    if "must_add_any" in case:
        if not any(p in p_plgs for p in case["must_add_any"]):
            intent_ok = False
            intent_errs.append(f"not_added_any:{case['must_add_any']}")
    if "must_add_slot" in case:
        if case["must_add_slot"] not in p_slots:
            intent_ok = False
            intent_errs.append(f"not_added_slot:{case['must_add_slot']}")

    lv2_ok = False
    phys_delta = None
    dk = case["di_key"]
    r_prev = calib.validate_and_render_calibrated(prev_b, di_key=dk, input_trim_db=0.0)
    r_cur = calib.validate_and_render_calibrated(pred_b, di_key=dk, input_trim_db=0.0)
    if r_prev.get("ok") and r_cur.get("ok"):
        lv2_ok = True
        if "phys_check" in case:
            ax, want_dir = case["phys_check"]
            m0 = eng.compute_guitar_psychoacoustics(r_prev["audio"], sr=48000, active_sec=r_prev["act_sec"])
            m1 = eng.compute_guitar_psychoacoustics(r_cur["audio"], sr=48000, active_sec=r_cur["act_sec"])
            if ax == "bright":
                c0, c1 = max(100.0, float(m0["centroid_hz"])), max(100.0, float(m1["centroid_hz"]))
                delta, th = (c1 - c0) / c0, 0.015
            elif ax == "low":
                b0, b1 = m0["bands_6"], m1["bands_6"]
                delta, th = float(b1[0] + b1[1]) - float(b0[0] + b0[1]), 0.006
            elif ax == "drive":
                delta, th = (float(m0["crest_db"]) - float(m1["crest_db"])) / 3.0, 0.02
            elif ax == "tail":
                delta, th = float(m1["tail_vs_body_db"]) - float(m0["tail_vs_body_db"]), 0.6
            elif ax == "comp":
                delta, th = float(m0["crest_db"]) - float(m1["crest_db"]), 0.15
            else:
                delta, th = 0.0, 0.0
            phys_delta = round(float(delta), 4)
            if delta * want_dir < th:
                # For Mode B, also allow anchor_ok if knob hit near ceiling
                if not ("anchor_check" in case and anchor_ok and delta * want_dir > 0):
                    intent_ok = False
                    intent_errs.append(f"phys_{ax}_dir={want_dir}_got={phys_delta}")
    else:
        intent_ok = False
        intent_errs.append("lv2_render_fail")

    # Mode B requires anchor_ok too (either knob moved past anchor OR phys moved in right direction without reverting anchor)
    if "anchor_check" in case and not anchor_ok:
        intent_ok = False

    all_pass = bool(lv2_ok and manual_ok and (not reverted) and intent_ok)
    return {
        "id": case["id"],
        "mode": case["mode"],
        "ok": True,
        "parse_ok": True,
        "lv2_ok": lv2_ok,
        "manual_preserved": manual_ok,
        "reverted_stale": reverted,
        "intent_ok": intent_ok,
        "all_pass": all_pass,
        "phys_delta": phys_delta,
        "manual_errs": manual_errs,
        "intent_errs": intent_errs,
        "dsl": (sp_dsl.extract_sp_dsl_code(pred_txt) or "").replace("\n", " -> "),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", default="v13")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--strategies", default="silent_overwrite,explicit_notice")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    cases = build_manual_edit_cases()
    cat = DenseCatalogV13(CARD_DIR)
    slot_map = {p["name"]: p["slot"] for p in cat.profiles}
    host = eng.LV2LinuxEngine(force_rebuild=False)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(args.device).eval()
    runner = StaticPrefixGenerator(model, tok, cat.canonical_system_prompt(max_k=8))
    print(f"[Manual-Edit Probe] model={args.tag} | prefix={runner.prefix_len} toks | cases={len(cases)}", flush=True)

    results: Dict[str, Any] = {"model": args.model, "tag": args.tag, "n_cases": len(cases), "strategies": {}}
    for strat in [s.strip() for s in args.strategies.split(",") if s.strip()]:
        per_case = []
        by_mode: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for c in cases:
            msgs = build_messages(c, strat)
            txt, _, _, _ = runner.generate_greedy(msgs, max_new_tokens=560)
            sc = score_case(c, txt, host, slot_map)
            per_case.append(sc)
            by_mode[c["mode"]].append(sc)

        n = len(per_case)
        summary = {
            "all_pass_pct": round(100.0 * sum(1 for x in per_case if x["all_pass"]) / n, 1),
            "manual_preserved_pct": round(100.0 * sum(1 for x in per_case if x["manual_preserved"]) / n, 1),
            "reverted_stale_pct": round(100.0 * sum(1 for x in per_case if x["reverted_stale"]) / n, 1),
            "intent_ok_pct": round(100.0 * sum(1 for x in per_case if x["intent_ok"]) / n, 1),
            "lv2_ok_pct": round(100.0 * sum(1 for x in per_case if x["lv2_ok"]) / n, 1),
            "by_mode": {},
        }
        for md, rows in by_mode.items():
            m_n = len(rows)
            summary["by_mode"][md] = {
                "pass": f"{sum(1 for x in rows if x['all_pass'])}/{m_n}",
                "manual_ok": f"{sum(1 for x in rows if x['manual_preserved'])}/{m_n}",
                "reverted": sum(1 for x in rows if x["reverted_stale"]),
                "intent_ok": f"{sum(1 for x in rows if x['intent_ok'])}/{m_n}",
            }
        results["strategies"][strat] = {"summary": summary, "cases": per_case}
        print(f"\n=== [{args.tag} | {strat}] ===", flush=True)
        print(f"  OVERALL: all_pass={summary['all_pass_pct']}% | manual_preserved={summary['manual_preserved_pct']}% | reverted_stale={summary['reverted_stale_pct']}% | intent_ok={summary['intent_ok_pct']}% | lv2_ok={summary['lv2_ok_pct']}%", flush=True)
        for md, mv in summary["by_mode"].items():
            print(f"    {md:30s}: {mv}", flush=True)
        fails = [x for x in per_case if not x["all_pass"]]
        for f in fails[:8]:
            print(f"    [FAIL {f['id']}] man={f['manual_errs']} int={f['intent_errs']} | dsl={f['dsl'][:110]}", flush=True)

    results["elapsed_s"] = round(time.time() - t0, 1)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDONE! Saved -> {out_p} in {results['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
