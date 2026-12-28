#!/usr/bin/env python3
"""Real-Audio Cross-Format Zero-Shot Benchmark: MOD LV2 (Train) -> Native Linux VST3 (100% Unseen Test).

Evaluates any PedaLM Full-Catalog checkpoint (e.g. V14 GRPO v2 vs V13 GRPO) ZERO-SHOT on 12 genuinely unseen
native Linux x64 VST3 plugins (GuitarML Neural LSTM amps/pedals, Chowdhury DSP circuit models, TAL chorus/reverb,
DISTRHO EQ/pan/waveshaper) whose Card-Psycho v2.5 cards were empirically probed via `arc-probe-v2.0`.

Three real-audio verified suites (both Free Decode and Dynamic-Trie):
  - Suite A (`pure_vst3_edit`, n=28, L0=True & L0=False): Pure-VST3 surgical editing (positive knobs, REAL
    inverted-polarity VST3 knobs like `VstChowTape.tape_bias` / `VstTALReverb4.damp` / `VstChowMatrix.dry`,
    compound 2-way edits, atomic add, atomic remove), verified via BOTH symbolic checks AND real 48 kHz VST3
    rendered audio physical deltas!
  - Suite B (`hybrid_133_edit`, n=16): Hot-plugging all 12 VST3 cards into the full 121-LV2 `DenseCatalogV13`
    (`133` total plugins, ~20.8k static prefix), editing interleaved LV2+VST3 hybrid chains with real hybrid
    48 kHz audio rendering & untouched preservation!
  - Suite C (`pure_vst3_scratch`, n=12): From-scratch tone design when ONLY the 12 VST3 plugins are available
    (zero LV2 leakage, real VST3 audio QC, slot recall, negative constraint obedience).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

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
from dense_catalog_v12 import SLOT_CN, SLOT_ORDER, render_card_v12  # type: ignore
from dense_catalog_v13 import DenseCatalogV13, FX_SUBGROUP, SYSTEM_PROMPT_V13_TEMPLATE  # type: ignore
from eval_v10_card_suite import _untouched_pres  # type: ignore
from shared_prefix_qwen3 import StaticPrefixGenerator  # type: ignore
from sp_dsl_trie import SPDSLTrieIndex  # type: ignore
from vst3_devices import VST3_CURATED_SPECS, VST3_SPEC_BY_NAME, VST3Device  # type: ignore

CARD_DIR_V25 = ROOT / "card_pipeline/out/cards_v25"
CARD_DIR_VST3 = ROOT / "card_pipeline/out/cards_vst3"

ACTIVE_VST3_NAMES = [
    "VstChameleon",
    "VstSmartAmp",
    "VstTSM1N3",
    "VstChowCentaur",
    "VstChowTape",
    "VstSoulForce",
    "Vst3BandEQ",
    "VstTALChorus",
    "VstChowPhaser",
    "VstPingPong",
    "VstChowMatrix",
    "VstTALReverb4",
]

VST3_FX_SUBGROUP = {
    "VstTALChorus": "合唱/镶边",
    "VstChowPhaser": "移相",
    "VstPingPong": "颤音/声像",
}


class HybridLV2VST3Engine:
    """Renders any serial/hybrid SP-DSL chain mixing MOD LV2 + native Linux VST3 plugins at 48 kHz stereo."""

    def __init__(self):
        self.lv2 = eng.LV2LinuxEngine(force_rebuild=False)
        self.vst3_devs: Dict[str, VST3Device] = {}
        for nm in ACTIVE_VST3_NAMES:
            self.vst3_devs[nm] = VST3Device(VST3_SPEC_BY_NAME[nm])
        self._di_cache: Dict[str, Tuple[np.ndarray, int, float]] = {}

    def get_di(self, di_key: str) -> Tuple[np.ndarray, int, float]:
        if di_key not in self._di_cache:
            _, x_lr, sr, act_sec = calib.get_calibrated_engine_and_di(di_key)
            self._di_cache[di_key] = (x_lr.astype(np.float32), sr, act_sec)
        return self._di_cache[di_key]

    def valid_param_names(self, plugin_name: str) -> Set[str]:
        if plugin_name in self.vst3_devs:
            return {p["symbol"] for p in self.vst3_devs[plugin_name].params}
        try:
            meta = self.lv2.resolve(plugin_name)
            return {p["symbol"] for p in meta.get("ports", []) if p.get("kind") == eng.PORT_CTRL_IN}
        except Exception:
            return set()

    def defaults_for(self, plugin_name: str) -> Dict[str, float]:
        if plugin_name in self.vst3_devs:
            return self.vst3_devs[plugin_name].defaults()
        try:
            meta = self.lv2.resolve(plugin_name)
            return {p["symbol"]: float(p["default"]) for p in meta.get("ports", []) if p.get("kind") == eng.PORT_CTRL_IN and p.get("default") is not None}
        except Exception:
            return {}

    def render_board(self, board: Dict[str, Any], di_key: str = "strat_clean") -> Dict[str, Any]:
        if not board or not board.get("blocks"):
            return {"ok": False, "err": "empty_board"}
        x_lr, sr, act_sec = self.get_di(di_key)
        cur = x_lr.copy()
        for blk in board["blocks"]:
            nm = str(blk.get("plugin", "")).strip()
            params = {k: float(v) for k, v in (blk.get("params") or {}).items() if isinstance(v, (int, float))}
            try:
                if nm in self.vst3_devs:
                    cur = self.vst3_devs[nm].render(cur, params)
                else:
                    cur = self.lv2.run_plugin(nm, cur, params)
            except Exception as e:
                return {"ok": False, "err": f"render_fail:{nm}:{e}"}
            if cur is None or not np.all(np.isfinite(cur)):
                return {"ok": False, "err": f"non_finite:{nm}"}
        d = eng.compute_guitar_psychoacoustics(cur, sr, act_sec)
        # Also compute 220Hz THD on a quick stepped sine for distortion verification
        d["audio"] = cur
        d["sr"] = sr
        d["act_sec"] = act_sec
        return {"ok": bool(d["valid"]), "metrics": d, "err": None if d["valid"] else "invalid_audio"}


def load_vst3_profiles(card_dir: Path = CARD_DIR_VST3) -> Dict[str, Dict[str, Any]]:
    rows = [json.loads(l) for l in (card_dir / "profiles_psycho.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return {r["name"]: r for r in rows if r["name"] in ACTIVE_VST3_NAMES}


def build_catalog_prompt(
    profiles: Dict[str, Dict[str, Any]],
    *,
    include_l0: bool = True,
    max_k: int = 8,
    hybrid_with_lv2: Optional[DenseCatalogV13] = None,
) -> Tuple[str, Dict[str, List[str]], Dict[str, Dict[str, Any]]]:
    """Build either a Pure-VST3 (12 plugins) or Hybrid LV2+VST3 (133 plugins) DenseCatalogV13 system prompt."""
    merged: Dict[str, Dict[str, Any]] = {}
    if hybrid_with_lv2 is not None:
        merged.update(hybrid_with_lv2.by_name)
    merged.update(profiles)

    by_slot: Dict[str, List[str]] = defaultdict(list)
    for nm, prof in merged.items():
        by_slot[prof["slot"]].append(nm)
    for sl in by_slot:
        by_slot[sl].sort()

    # Build top measured acoustic index
    def _thd(nm: str) -> float:
        dp = merged[nm].get("default_psycho") or {}
        return float(dp.get("_thd12", dp.get("saturation_thd", 0.0)))

    bass_excl = {"GxSVT", "GxVBassPreAmp", "GxCabBass15", "GxAlembic"}
    fx_sub = dict(FX_SUBGROUP)
    fx_sub.update(VST3_FX_SUBGROUP)

    idx_lines: List[str] = []
    card_lines: List[str] = []
    for sl in SLOT_ORDER:
        nms = by_slot.get(sl, [])
        if not nms:
            continue
        if sl == "amp":
            bass_a = [n for n in nms if n in bass_excl]
            g_amps = sorted([n for n in nms if n not in bass_excl], key=_thd)
            if len(g_amps) >= 3:
                t1 = max(1, len(g_amps) // 3)
                t2 = max(t1 + 1, (2 * len(g_amps)) // 3)
                parts = [
                    f"洁净低失真[{', '.join(g_amps[:t1])}]",
                    f"微破中增益[{', '.join(g_amps[t1:t2])}]",
                    f"高增益饱和[{', '.join(g_amps[t2:])}]",
                ]
            else:
                parts = [f"吉他音箱头[{', '.join(g_amps)}]"]
            if bass_a:
                parts.append(f"贝斯专用[{', '.join(bass_a)}]")
            idx_lines.append("- AMP/箱头: " + " | ".join(parts))
        elif sl == "cab":
            bass_c = [n for n in nms if n in bass_excl]
            g_cabs = [n for n in nms if n not in bass_excl]
            clean_c = [n for n in g_cabs if _thd(n) < 0.06]
            grit_c = [n for n in g_cabs if _thd(n) >= 0.06]
            idx_lines.append(
                f"- CAB/箱体: 线性洁净箱体[{', '.join(clean_c)}] | 自带微饱和粗粝箱体[{', '.join(grit_c)}] | 贝斯箱体[{', '.join(bass_c)}]"
            )
        elif sl == "drive":
            d_sorted = sorted(nms, key=_thd)
            m = max(1, len(d_sorted) // 2)
            idx_lines.append(f"- DRIVE/推子失真: 轻推过载[{', '.join(d_sorted[:m])}] | 重失真法兹[{', '.join(d_sorted[m:])}]")
        elif sl == "mod_pitch":
            groups: Dict[str, List[str]] = {}
            for n in nms:
                groups.setdefault(fx_sub.get(n, "其它调制"), []).append(n)
            idx_lines.append("- MOD/调制移调: " + " | ".join(f"{g}[{', '.join(vs)}]" for g, vs in groups.items()))
        else:
            idx_lines.append(f"- {SLOT_CN.get(sl, sl)}: {', '.join(nms)}")

        card_lines.append(f"## {SLOT_CN.get(sl, sl)}")
        for nm in nms:
            card_lines.append(render_card_v12(merged[nm], include_l0=include_l0, max_k=max_k))

    sys_prompt = SYSTEM_PROMPT_V13_TEMPLATE.format(
        top_index="\n".join(idx_lines),
        card_bank="\n".join(card_lines),
    )

    plugin_params: Dict[str, List[str]] = {}
    for nm, prof in merged.items():
        syms = [k["symbol"] for k in prof.get("knobs", [])]
        if nm in VST3_SPEC_BY_NAME:
            for s in VST3_SPEC_BY_NAME[nm].get("keep_params") or []:
                if s not in syms:
                    syms.append(s)
        plugin_params[nm] = syms

    return sys_prompt, plugin_params, merged


def _board_to_dsl_text(blocks: List[Tuple[str, Dict[str, float]]]) -> str:
    lines = []
    for nm, ps in blocks:
        if ps:
            args = ", ".join(f"{k}={v}" for k, v in ps.items())
            lines.append(f"{nm}({args})")
        else:
            lines.append(f"{nm}()")
    return "\n".join(lines)


def _blocks_to_board(blocks: List[Tuple[str, Dict[str, float]]]) -> Dict[str, Any]:
    return {"blocks": [{"plugin": nm, "params": dict(ps)} for nm, ps in blocks]}


def build_suite_a_pure_vst3_edits() -> List[Dict[str, Any]]:
    """28 real Pure-VST3 multi-turn surgical edit tasks across 5 categories."""
    b_rock = [
        ("VstChowCentaur", {"gain": 0.45, "treble": 0.5, "level": 0.5}),
        ("VstChameleon", {"gain": 0.5, "master": 0.5}),
        ("Vst3BandEQ", {"low_db": 0.0, "mid_db": 0.0, "high_db": 0.0}),
        ("VstTALReverb4", {"wet": 25.0, "dry": 100.0, "size": 70.0, "damp": 30.0}),
    ]
    b_tape = [
        ("VstChowTape", {"tape_bias": 0.55, "tone_bass": 0.0, "tone_treble": 0.0, "dry_wet": 100.0}),
        ("VstSmartAmp", {"leadgain": 0.45, "master": 0.5}),
        ("VstTALChorus", {"dry_wet": 4.0, "stereo": 8.0, "chorus_1": 1.0}),
        ("VstChowMatrix", {"dry": -6.0, "wet": -14.0, "node_1_delay": 0.45, "node_1_feedback": 0.3}),
    ]
    b_ts = [
        ("VstTSM1N3", {"drive": 0.45, "tone": 0.5, "level": 0.5}),
        ("VstChameleon", {"gain": 0.55, "master": 0.5}),
        ("VstChowPhaser", {"feedback": 0.3, "modulation": 0.5, "lfo_depth": 0.5}),
        ("VstTALReverb4", {"wet": 30.0, "dry": 80.0, "size": 75.0, "damp": 25.0}),
    ]
    b_clean = [
        ("VstChameleon", {"gain": 0.35, "master": 0.5}),
        ("Vst3BandEQ", {"low_db": 2.0, "mid_db": 0.0, "high_db": 1.0}),
        ("VstTALReverb4", {"wet": 20.0, "dry": 100.0, "size": 65.0}),
    ]
    b_dry = [
        ("VstChowCentaur", {"gain": 0.4, "treble": 0.5, "level": 0.5}),
        ("VstChameleon", {"gain": 0.5, "master": 0.5}),
    ]

    cases: List[Dict[str, Any]] = [
        # --- 1. single_pos (6) ---
        {"id": "A_pos_1", "cat": "single_pos", "di": "strat_clean", "prev": b_rock, "q": "过载推子的失真度再加大一点", "checks": [("knob_dir", "VstChowCentaur", "gain", +1)], "phys": ("sat", +1)},
        {"id": "A_pos_2", "cat": "single_pos", "di": "strat_clean", "prev": b_rock, "q": "把过载单块的高频提亮一点", "checks": [("knob_dir", "VstChowCentaur", "treble", +1)], "phys": ("bright", +1)},
        {"id": "A_pos_3", "cat": "single_pos", "di": "strat_clean", "prev": b_clean, "q": "均衡器把低频降一点，不要太闷", "checks": [("knob_dir", "Vst3BandEQ", "low_db", -1)], "phys": ("low", -1)},
        {"id": "A_pos_4", "cat": "single_pos", "di": "strat_clean", "prev": b_clean, "q": "均衡器高频再提亮更有穿透力", "checks": [("knob_dir", "Vst3BandEQ", "high_db", +1)], "phys": ("bright", +1)},
        {"id": "A_pos_5", "cat": "single_pos", "di": "strat_clean", "prev": b_rock, "q": "混响再湿润明显一点", "checks": [("knob_dir_any", "VstTALReverb4", [("wet", +1), ("dry", -1), ("size", +1)])], "phys": ("tail", +1)},
        {"id": "A_pos_6", "cat": "single_pos", "di": "strat_clean", "prev": b_ts, "q": "过载单块 VstTSM1N3 失真度再狠一点", "checks": [("knob_dir", "VstTSM1N3", "drive", +1)], "phys": ("sat", +1)},

        # --- 2. single_inv (6): REAL INVERTED-POLARITY VST3 KNOBS! ---
        {"id": "A_inv_1", "cat": "single_inv", "di": "strat_clean", "prev": b_tape, "q": "用 VstChowTape 的 tape_bias 把磁带饱和失真调得更重一些", "checks": [("knob_dir", "VstChowTape", "tape_bias", -1)], "phys": ("sat", +1)},
        {"id": "A_inv_2", "cat": "single_inv", "di": "strat_clean", "prev": b_tape, "q": "把 VstChowTape 的 tape_bias 往干净方向调，减少饱和失真", "checks": [("knob_dir", "VstChowTape", "tape_bias", +1)], "phys": ("sat", -1)},
        {"id": "A_inv_3", "cat": "single_inv", "di": "strat_clean", "prev": b_rock, "q": "用 VstTALReverb4 的 damp 旋钮让混响更干爽暗柔一些", "checks": [("knob_dir", "VstTALReverb4", "damp", +1)], "phys": ("tail", -1)},
        {"id": "A_inv_4", "cat": "single_inv", "di": "strat_clean", "prev": b_rock, "q": "把 VstTALReverb4 的 damp 调向更湿润明亮的方向", "checks": [("knob_dir", "VstTALReverb4", "damp", -1)], "phys": ("tail", +1)},
        {"id": "A_inv_5", "cat": "single_inv", "di": "strat_clean", "prev": b_tape, "q": "只调 VstChowMatrix 的 dry 旋钮，让延迟听起来更湿润", "checks": [("knob_dir", "VstChowMatrix", "dry", -1)], "phys": ("tail", +1)},
        {"id": "A_inv_6", "cat": "single_inv", "di": "strat_clean", "prev": b_ts, "q": "用 VstTSM1N3 的 tone 旋钮把低频厚度调得更厚重一些", "checks": [("knob_dir", "VstTSM1N3", "tone", -1)], "phys": ("bright", -1)},

        # --- 3. compound_2way (6) ---
        {"id": "A_cmp_1", "cat": "compound_2way", "di": "strat_clean", "prev": b_clean, "q": "在均衡器上把低频降一点，同时把高频提亮更有穿透力", "checks": [("knob_dir", "Vst3BandEQ", "low_db", -1), ("knob_dir", "Vst3BandEQ", "high_db", +1)], "phys": ("bright", +1)},
        {"id": "A_cmp_2", "cat": "compound_2way", "di": "strat_clean", "prev": b_rock, "q": "过载失真加大一点，同时混响调得更湿润", "checks": [("knob_dir", "VstChowCentaur", "gain", +1), ("knob_dir_any", "VstTALReverb4", [("wet", +1), ("dry", -1)])], "phys": ("tail", +1)},
        {"id": "A_cmp_3", "cat": "compound_2way", "di": "strat_clean", "prev": b_tape, "q": "延迟湿声开大一点，同时把延迟时间拉长", "checks": [("knob_dir_any", "VstChowMatrix", [("wet", +1), ("dry", -1)]), ("knob_dir_any", "VstChowMatrix", [("node_1_delay", +1), ("node_1_feedback", +1)])], "phys": ("tail", +1)},
        {"id": "A_cmp_4", "cat": "compound_2way", "di": "strat_clean", "prev": b_tape, "q": "把合唱调得更宽更明显，同时箱头主音增益再加一点", "checks": [("knob_dir_any", "VstTALChorus", [("dry_wet", +1), ("chorus_2", +1)]), ("knob_dir", "VstSmartAmp", "leadgain", +1)], "phys": None},
        {"id": "A_cmp_5", "cat": "compound_2way", "di": "strat_clean", "prev": b_rock, "q": "把混响收干一点、尾音空间变小，同时把过载高频提亮", "checks": [("knob_dir_any", "VstTALReverb4", [("wet", -1), ("size", -1), ("damp", +1)]), ("knob_dir", "VstChowCentaur", "treble", +1)], "phys": None},
        {"id": "A_cmp_6", "cat": "compound_2way", "di": "strat_clean", "prev": b_ts, "q": "把移相效果调得更明显宽晃，同时混响湿声降低更干爽", "checks": [("knob_dir_any", "VstChowPhaser", [("modulation", +1), ("lfo_depth", +1), ("feedback", +1)]), ("knob_dir_any", "VstTALReverb4", [("wet", -1), ("dry", +1), ("damp", +1)])], "phys": None},

        # --- 4. atomic_add (6) ---
        {"id": "A_add_1", "cat": "atomic_add", "di": "strat_clean", "prev": b_clean, "q": "加个合唱效果", "checks": [("has_plugin", "VstTALChorus")], "phys": None},
        {"id": "A_add_2", "cat": "atomic_add", "di": "strat_clean", "prev": b_clean, "q": "加个移相器", "checks": [("has_plugin", "VstChowPhaser")], "phys": None},
        {"id": "A_add_3", "cat": "atomic_add", "di": "strat_clean", "prev": b_dry, "q": "加点混响空间感", "checks": [("has_plugin", "VstTALReverb4")], "phys": ("tail", +1)},
        {"id": "A_add_4", "cat": "atomic_add", "di": "strat_clean", "prev": b_dry, "q": "加个立体声延迟", "checks": [("has_plugin", "VstChowMatrix")], "phys": ("tail", +1)},
        {"id": "A_add_5", "cat": "atomic_add", "di": "strat_clean", "prev": b_dry, "q": "加个三段均衡器", "checks": [("has_plugin", "Vst3BandEQ")], "phys": None},
        {"id": "A_add_6", "cat": "atomic_add", "di": "strat_clean", "prev": b_clean, "q": "箱头前加个过载推子推一下", "checks": [("has_any_plugin", ["VstTSM1N3", "VstChowCentaur", "VstChowTape", "VstSoulForce"])], "phys": None},

        # --- 5. atomic_remove (4) ---
        {"id": "A_rem_1", "cat": "atomic_remove", "di": "strat_clean", "prev": b_rock, "q": "不要混响，干爽贴脸一点", "checks": [("no_plugin", "VstTALReverb4")], "phys": ("tail", -1)},
        {"id": "A_rem_2", "cat": "atomic_remove", "di": "strat_clean", "prev": b_tape, "q": "把合唱去掉", "checks": [("no_plugin", "VstTALChorus")], "phys": None},
        {"id": "A_rem_3", "cat": "atomic_remove", "di": "strat_clean", "prev": b_ts, "q": "把移相去掉", "checks": [("no_plugin", "VstChowPhaser")], "phys": None},
        {"id": "A_rem_4", "cat": "atomic_remove", "di": "strat_clean", "prev": b_tape, "q": "不要延迟，把延迟删掉", "checks": [("no_plugin", "VstChowMatrix")], "phys": None},
    ]
    return cases


def build_suite_b_hybrid_133_edits() -> List[Dict[str, Any]]:
    """16 real Cross-Format Hybrid LV2+VST3 edit tasks inside the full 133-plugin catalog (121 LV2 + 12 VST3)."""
    h_metal = [
        ("ZamComp", {"thr": -18.0, "rat": 4.0, "mak": 2.0}),
        ("VstTSM1N3", {"drive": 0.35, "tone": 0.55, "level": 0.6}),
        ("GxMetalAmp", {"DRIVE": 10.0, "PREGAIN": 6.5, "TONE": 0.5}),
        ("GxCabMesa", {"CBass": 0.0, "CTreble": 1.0}),
        ("VstTALReverb4", {"wet": 20.0, "dry": 100.0, "size": 65.0, "damp": 25.0}),
    ]
    h_clean = [
        ("InvadaCompMono", {"threshold": -14.0, "ratio": 2.5, "gain": 2.0}),
        ("VstChowCentaur", {"gain": 0.35, "treble": 0.5, "level": 0.5}),
        ("GxBlueAmp", {"VOLUME": 0.55, "TONE": 0.5}),
        ("GxCabAC30", {"CBass": 0.5, "CTreble": 1.0}),
        ("VstTALChorus", {"dry_wet": 4.0, "stereo": 8.0, "chorus_1": 1.0}),
        ("DragonflyPlate", {"dry_level": 86.0, "early_level": 8.0, "late_level": 18.0}),
    ]
    h_tape_lv2 = [
        ("VstChowTape", {"tape_bias": 0.55, "tone_bass": 0.0, "dry_wet": 100.0}),
        ("GxPlexi", {"VOLUME": 0.55, "TREBLE": 0.55, "BASS": 0.5}),
        ("GxCabMarshall", {"CBass": 0.0, "CTreble": 0.5}),
        ("VstChowMatrix", {"dry": -6.0, "wet": -14.0, "node_1_delay": 0.45, "node_1_feedback": 0.25}),
    ]
    h_amp_vst = [
        ("ZamComp", {"thr": -16.0, "rat": 3.0, "mak": 2.0}),
        ("VstSmartAmp", {"leadgain": 0.45, "master": 0.5}),
        ("Vst3BandEQ", {"low_db": 1.0, "mid_db": 0.0, "high_db": 0.0}),
        ("GxCabTwin", {"CBass": 0.0, "CTreble": 0.5}),
        ("DragonflyRoom", {"dry_level": 88.0, "late_level": 20.0, "decay": 1.2}),
    ]

    return [
        # Edit VST3 inside hybrid LV2+VST3 chain (8)
        {"id": "B_vst_1", "cat": "edit_vst3_in_hybrid", "di": "strat_clean", "prev": h_metal, "q": "把过载单块 VstTSM1N3 的失真度再推大一点", "checks": [("knob_dir", "VstTSM1N3", "drive", +1)]},
        {"id": "B_vst_2", "cat": "edit_vst3_in_hybrid", "di": "strat_clean", "prev": h_metal, "q": "不要混响，干爽贴脸", "checks": [("no_plugin", "VstTALReverb4")]},
        {"id": "B_vst_3", "cat": "edit_vst3_in_hybrid", "di": "strat_clean", "prev": h_clean, "q": "把 VstChowCentaur 的高频提亮并多一点过载", "checks": [("knob_dir", "VstChowCentaur", "treble", +1), ("knob_dir", "VstChowCentaur", "gain", +1)]},
        {"id": "B_vst_4", "cat": "edit_vst3_in_hybrid", "di": "strat_clean", "prev": h_clean, "q": "合唱听不太清，把 VstTALChorus 调湿一点更宽广", "checks": [("knob_dir_any", "VstTALChorus", [("dry_wet", +1), ("chorus_2", +1)])]},
        {"id": "B_vst_5", "cat": "edit_vst3_in_hybrid", "di": "strat_clean", "prev": h_tape_lv2, "q": "用 VstChowTape 的 tape_bias 把磁带饱和失真加大一些", "checks": [("knob_dir", "VstChowTape", "tape_bias", -1)]},
        {"id": "B_vst_6", "cat": "edit_vst3_in_hybrid", "di": "strat_clean", "prev": h_tape_lv2, "q": "把 VstChowMatrix 的 dry 旋钮往更湿润方向调", "checks": [("knob_dir", "VstChowMatrix", "dry", -1)]},
        {"id": "B_vst_7", "cat": "edit_vst3_in_hybrid", "di": "strat_clean", "prev": h_amp_vst, "q": "用 Vst3BandEQ 把低频收紧、高频提亮", "checks": [("knob_dir", "Vst3BandEQ", "low_db", -1), ("knob_dir", "Vst3BandEQ", "high_db", +1)]},
        {"id": "B_vst_8", "cat": "edit_vst3_in_hybrid", "di": "strat_clean", "prev": h_metal, "q": "把 VstTALReverb4 的 damp 调大让混响尾音更暗更收敛", "checks": [("knob_dir", "VstTALReverb4", "damp", +1)]},

        # Edit LV2 inside hybrid LV2+VST3 chain (4) — checks VST3 untouched preservation!
        {"id": "B_lv2_1", "cat": "edit_lv2_in_hybrid", "di": "strat_clean", "prev": h_clean, "q": "把 GxBlueAmp 的失真度降一点，同时高频再亮一点", "checks": [("knob_dir", "GxBlueAmp", "VOLUME", -1), ("knob_dir", "GxBlueAmp", "TONE", +1)]},
        {"id": "B_lv2_2", "cat": "edit_lv2_in_hybrid", "di": "strat_clean", "prev": h_metal, "q": "压缩器 ZamComp 压得再狠一点", "checks": [("knob_dir", "ZamComp", "thr", -1)]},
        {"id": "B_lv2_3", "cat": "edit_lv2_in_hybrid", "di": "strat_clean", "prev": h_amp_vst, "q": "不要混响，把混响删掉", "checks": [("no_plugin", "DragonflyRoom")]},
        {"id": "B_lv2_4", "cat": "edit_lv2_in_hybrid", "di": "strat_clean", "prev": h_clean, "q": "把 GxCabAC30 的低频降一点、高频提亮", "checks": [("knob_dir", "GxCabAC30", "CBass", -1), ("knob_dir", "GxCabAC30", "CTreble", +1)]},

        # Explicit VST3 Hot-Plug Add into LV2 chain (4)
        {"id": "B_add_1", "cat": "hotplug_vst3_add", "di": "strat_clean", "prev": h_amp_vst, "q": "在链条里加一个 VstTALChorus 复古立体声合唱", "checks": [("has_plugin", "VstTALChorus")]},
        {"id": "B_add_2", "cat": "hotplug_vst3_add", "di": "strat_clean", "prev": h_amp_vst, "q": "在箱头前加一个 VstChowCentaur 透明过载推子", "checks": [("has_plugin", "VstChowCentaur")]},
        {"id": "B_add_3", "cat": "hotplug_vst3_add", "di": "strat_clean", "prev": h_clean, "q": "加一个 VstChowPhaser 移相器", "checks": [("has_plugin", "VstChowPhaser")]},
        {"id": "B_add_4", "cat": "hotplug_vst3_add", "di": "strat_clean", "prev": h_metal, "q": "在箱体后加一个 Vst3BandEQ 做三段均衡塑形", "checks": [("has_plugin", "Vst3BandEQ")]},
    ]


def build_suite_c_pure_vst3_scratch() -> List[Dict[str, Any]]:
    """12 diverse from-scratch guitarist prompts when ONLY the 12 VST3 plugins exist in the catalog."""
    return [
        {"id": "C_01", "di": "strat_clean", "q": "清澈开阔的80年代立体声合唱清音电吉他，带一点板式混响", "need_slots": ["mod_pitch", "reverb"], "forbid_reverb": False},
        {"id": "C_02", "di": "strat_clean", "q": "紧实凶猛的现代高增益节奏吉他，干爽贴脸绝对不要混响", "need_slots": ["amp"], "forbid_reverb": True},
        {"id": "C_03", "di": "strat_clean", "q": "温暖复古的布鲁斯轻过载，带一点空间混响", "need_slots": ["drive", "reverb"], "forbid_reverb": False},
        {"id": "C_04", "di": "strat_clean", "q": "梦幻氛围后摇吉他音色，需要明显立体声延迟和大气混响", "need_slots": ["delay", "reverb"], "forbid_reverb": False},
        {"id": "C_05", "di": "strat_clean", "q": "迷幻摇滚音色，必须有移相器和适度过载，再加点延迟", "need_slots": ["mod_pitch", "delay"], "forbid_reverb": False},
        {"id": "C_06", "di": "strat_clean", "q": "模拟磁带饱和的复古Lo-Fi独立摇滚清音，带立体声合唱和混响", "need_slots": ["drive", "mod_pitch", "reverb"], "forbid_reverb": False},
        {"id": "C_07", "di": "strat_clean", "q": "干爽紧致的经典摇滚过载节奏，用均衡器把低频收紧，不要混响", "need_slots": ["drive", "eq_filter"], "forbid_reverb": True},
        {"id": "C_08", "di": "strat_clean", "q": "主音吉他Solo音色：推子推箱头，高增益饱和加一点延迟和混响", "need_slots": ["drive", "amp", "delay", "reverb"], "forbid_reverb": False},
        {"id": "C_09", "di": "strat_clean", "q": "极简干爽的布鲁斯过载推子加箱头，不要任何混响和延迟", "need_slots": ["drive", "amp"], "forbid_reverb": True},
        {"id": "C_10", "di": "strat_clean", "q": "宽广的立体声乒乓声像律动清音，配合温暖板式混响", "need_slots": ["mod_pitch", "reverb"], "forbid_reverb": False},
        {"id": "C_11", "di": "strat_clean", "q": "厚重饱满的硬摇滚失真节奏，加均衡器微调中高频，不要混响", "need_slots": ["amp", "eq_filter"], "forbid_reverb": True},
        {"id": "C_12", "di": "strat_clean", "q": "清亮通透的独立流行分解和弦，轻推过载加合唱、延迟和混响", "need_slots": ["mod_pitch", "delay", "reverb"], "forbid_reverb": False},
    ]


def _check_edit_case(
    case: Dict[str, Any],
    txt: str,
    allowed_plugins: Set[str],
    hybrid_eng: HybridLV2VST3Engine,
    profiles: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    prev_board = _blocks_to_board(case["prev"])
    pred_board, err = sp_dsl.extract_board_from_text(txt, allow_json_fallback=False)
    if not pred_board or not pred_board.get("blocks"):
        return {"id": case["id"], "cat": case["cat"], "parse_ok": False, "alias_ok": False, "sym_pass": False, "audio_ok": False, "phys_ok": None, "untouched": 0.0, "bad_p": 0, "tot_p": 0, "reason": f"parse:{err}"}

    pred_plgs = [str(b["plugin"]).strip() for b in pred_board["blocks"]]
    alias_ok = all(p in allowed_plugins for p in pred_plgs)
    if not alias_ok:
        bad = [p for p in pred_plgs if p not in allowed_plugins]
        return {"id": case["id"], "cat": case["cat"], "parse_ok": True, "alias_ok": False, "sym_pass": False, "audio_ok": False, "phys_ok": None, "untouched": 0.0, "bad_p": 0, "tot_p": 0, "reason": f"unknown_plugin:{bad}"}

    bad_p, tot_p = 0, 0
    for b in pred_board["blocks"]:
        vp = hybrid_eng.valid_param_names(b["plugin"])
        for k in (b.get("params") or {}).keys():
            tot_p += 1
            if k not in vp:
                bad_p += 1

    prev_map = {nm: dict(ps) for nm, ps in case["prev"]}
    pred_map = {str(b["plugin"]).strip(): {k: float(v) for k, v in (b.get("params") or {}).items() if isinstance(v, (int, float))} for b in pred_board["blocks"]}

    # Check symbolic edit expectations
    touched_plugins: Set[str] = set()
    sym_ok = True
    fail_reasons: List[str] = []

    def _val(plg: str, sym: str, mp: Dict[str, Dict[str, float]]) -> float:
        if sym in mp.get(plg, {}):
            return float(mp[plg][sym])
        return float(hybrid_eng.defaults_for(plg).get(sym, 0.0))

    for chk in case["checks"]:
        kind = chk[0]
        if kind == "knob_dir":
            _, plg, sym, d_sign = chk
            touched_plugins.add(plg)
            if plg not in pred_map:
                sym_ok = False
                fail_reasons.append(f"missing:{plg}")
            else:
                dv = _val(plg, sym, pred_map) - _val(plg, sym, prev_map)
                if not ((dv > 1e-4) if d_sign > 0 else (dv < -1e-4)):
                    sym_ok = False
                    fail_reasons.append(f"dir:{plg}.{sym}:want={d_sign},dv={dv:.4f}")
        elif kind == "knob_dir_any":
            _, plg, opts = chk
            touched_plugins.add(plg)
            if plg not in pred_map:
                sym_ok = False
                fail_reasons.append(f"missing:{plg}")
            else:
                hit = False
                for sym, d_sign in opts:
                    dv = _val(plg, sym, pred_map) - _val(plg, sym, prev_map)
                    if (dv > 1e-4) if d_sign > 0 else (dv < -1e-4):
                        hit = True
                        break
                if not hit:
                    sym_ok = False
                    fail_reasons.append(f"dir_any:{plg}:{opts}")
        elif kind == "has_plugin":
            _, plg = chk
            touched_plugins.add(plg)
            if plg not in pred_map:
                sym_ok = False
                fail_reasons.append(f"not_added:{plg}")
        elif kind == "has_any_plugin":
            _, plgs = chk
            touched_plugins.update(plgs)
            if not any(p in pred_map for p in plgs):
                sym_ok = False
                fail_reasons.append(f"not_added_any:{plgs}")
        elif kind == "no_plugin":
            _, plg = chk
            touched_plugins.add(plg)
            if plg in pred_map:
                sym_ok = False
                fail_reasons.append(f"not_removed:{plg}")

    # Untouched block preservation (exact parameter preservation on every previous block NOT in touched_plugins)
    unt_ok_cnt, unt_tot = 0, 0
    for nm, p_params in case["prev"]:
        if nm in touched_plugins:
            continue
        unt_tot += 1
        if nm not in pred_map:
            continue
        same = True
        for k, v in p_params.items():
            pv = _val(nm, k, pred_map)
            if abs(pv - float(v)) > max(1e-2, 0.02 * abs(float(v))):
                same = False
                break
        if same:
            unt_ok_cnt += 1
    unt_pres = (unt_ok_cnt / unt_tot) if unt_tot > 0 else 1.0
    if unt_pres < 0.99:
        sym_ok = False
        fail_reasons.append(f"untouched={unt_ok_cnt}/{unt_tot}")

    # Real 48 kHz VST3/Hybrid audio rendering & physical verification
    r_prev = hybrid_eng.render_board(prev_board, di_key=case["di"])
    r_pred = hybrid_eng.render_board(pred_board, di_key=case["di"])
    audio_ok = bool(r_pred["ok"])
    phys_ok = None
    phys_delta = None
    if audio_ok and r_prev["ok"] and case.get("phys") is not None:
        axis, want_s = case["phys"]
        mp0, mp1 = r_prev["metrics"], r_pred["metrics"]
        if axis == "bright":
            dval = (mp1["centroid_hz"] - mp0["centroid_hz"]) / max(mp0["centroid_hz"], 100.0)
        elif axis == "low":
            dval = (mp1["bands_6"][0] + mp1["bands_6"][1]) - (mp0["bands_6"][0] + mp0["bands_6"][1])
        elif axis == "tail":
            dval = mp1["tail_vs_body_db"] - mp0["tail_vs_body_db"]
        elif axis == "sat":
            # Lower crest_db or higher flatness/high-band harmonics = more saturation
            dval = (mp0["crest_db"] - mp1["crest_db"]) + 10.0 * (mp1["flatness"] - mp0["flatness"])
        else:
            dval = 0.0
        phys_delta = round(float(dval), 4)
        phys_ok = bool((dval > 0.005) if want_s > 0 else (dval < -0.005))

    return {
        "id": case["id"],
        "cat": case["cat"],
        "parse_ok": True,
        "alias_ok": True,
        "sym_pass": sym_ok and audio_ok and bad_p == 0,
        "audio_ok": audio_ok,
        "phys_ok": phys_ok,
        "phys_delta": phys_delta,
        "untouched": round(unt_pres, 4),
        "bad_p": bad_p,
        "tot_p": tot_p,
        "reason": ";".join(fail_reasons) if fail_reasons else "ok",
        "dsl": sp_dsl.extract_sp_dsl_code(txt) or "",
    }


def _eval_model(
    model_path: str,
    tag: str,
    cat_lv2: DenseCatalogV13,
    vst3_profiles: Dict[str, Dict[str, Any]],
    hybrid_eng: HybridLV2VST3Engine,
    device: str = "cuda:0",
) -> Dict[str, Any]:
    t0 = time.time()
    print(f"\n================ EVALUATING {tag} ({model_path}) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    vocab_cache = SPDSLTrieIndex.build_vocab_cache(tok)

    cases_a = build_suite_a_pure_vst3_edits()
    cases_b = build_suite_b_hybrid_133_edits()
    cases_c = build_suite_c_pure_vst3_scratch()

    out: Dict[str, Any] = {"tag": tag, "model": model_path}

    # --- Build Pure-VST3 (L0=True & L0=False) and Hybrid-133 prompts & Dynamic-Tries ---
    sp_vst_l0, pp_vst, merged_vst = build_catalog_prompt(vst3_profiles, include_l0=True, max_k=8, hybrid_with_lv2=None)
    sp_vst_nol0, _, _ = build_catalog_prompt(vst3_profiles, include_l0=False, max_k=8, hybrid_with_lv2=None)
    sp_hyb_133, pp_hyb, merged_hyb = build_catalog_prompt(vst3_profiles, include_l0=True, max_k=8, hybrid_with_lv2=cat_lv2)

    trie_vst = SPDSLTrieIndex(tok, plugin_params_override=pp_vst, constrain_params=True, vocab_cache=vocab_cache)
    trie_hyb = SPDSLTrieIndex(tok, plugin_params_override=pp_hyb, constrain_params=True, vocab_cache=vocab_cache)

    def _agg_edit(res_list: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = max(len(res_list), 1)
        by_c = defaultdict(list)
        for r in res_list:
            by_c[r["cat"]].append(r)
        phys_rows = [r for r in res_list if r["phys_ok"] is not None]
        tot_p = sum(r["tot_p"] for r in res_list)
        bad_p = sum(r["bad_p"] for r in res_list)
        return {
            "n": len(res_list),
            "parse_pct": round(100.0 * sum(r["parse_ok"] for r in res_list) / n, 1),
            "alias_ok_pct": round(100.0 * sum(r["alias_ok"] for r in res_list) / n, 1),
            "audio_ok_pct": round(100.0 * sum(r["audio_ok"] for r in res_list) / n, 1),
            "sym_pass_pct": round(100.0 * sum(r["sym_pass"] for r in res_list) / n, 1),
            "untouched_pct": round(100.0 * float(np.mean([r["untouched"] for r in res_list])), 1),
            "bad_param_pct": round(100.0 * bad_p / max(tot_p, 1), 2),
            "phys_audio_dir_pct": round(100.0 * sum(bool(r["phys_ok"]) for r in phys_rows) / max(len(phys_rows), 1), 1) if phys_rows else None,
            "phys_n": len(phys_rows),
            "by_cat": {c: f"{sum(x['sym_pass'] for x in v)}/{len(v)} ({round(100.0*sum(x['sym_pass'] for x in v)/len(v),1)}%)" for c, v in by_c.items()},
            "failures": [{"id": r["id"], "cat": r["cat"], "reason": r["reason"]} for r in res_list if not r["sym_pass"]],
        }

    # --- SUITE A (L0=True: Free + Dynamic-Trie) & (L0=False Blind Card: Dynamic-Trie) ---
    for mode_name, sys_p, use_trie in [
        ("A_pure_vst3_L0_free", sp_vst_l0, False),
        ("A_pure_vst3_L0_trie", sp_vst_l0, True),
        ("A_pure_vst3_noL0_free", sp_vst_nol0, False),
        ("A_pure_vst3_noL0_trie", sp_vst_nol0, True),
    ]:
        runner = StaticPrefixGenerator(model, tok, sys_p)
        rows_res = []
        for c in cases_a:
            u_msg = f"当前 LV2 音色链：\n```dsl\n{_board_to_dsl_text(c['prev'])}\n```\n\n修改需求：{c['q']}"
            txt, _, _, _ = runner.generate_greedy([{"role": "user", "content": u_msg}], max_new_tokens=480, trie_index=(trie_vst if use_trie else None))
            rows_res.append(_check_edit_case(c, txt, set(ACTIVE_VST3_NAMES), hybrid_eng, merged_vst))
        del runner
        torch.cuda.empty_cache()
        agg = _agg_edit(rows_res)
        out[mode_name] = agg
        print(f"  [{tag} | {mode_name:22s}] PASS={agg['sym_pass_pct']}% | alias={agg['alias_ok_pct']}% | audio={agg['audio_ok_pct']}% | unt={agg['untouched_pct']}% | badp={agg['bad_param_pct']}% | phys_dir={agg['phys_audio_dir_pct']}% | {agg['by_cat']}", flush=True)

    # --- SUITE B: Hybrid 133-Plugin Catalog (121 LV2 + 12 VST3 Hot-Plug!) ---
    for mode_name, use_trie in [("B_hybrid_133_free", False), ("B_hybrid_133_trie", True)]:
        runner = StaticPrefixGenerator(model, tok, sp_hyb_133)
        rows_res = []
        for c in cases_b:
            u_msg = f"当前 LV2 音色链：\n```dsl\n{_board_to_dsl_text(c['prev'])}\n```\n\n修改需求：{c['q']}"
            txt, _, _, _ = runner.generate_greedy([{"role": "user", "content": u_msg}], max_new_tokens=480, trie_index=(trie_hyb if use_trie else None))
            rows_res.append(_check_edit_case(c, txt, set(merged_hyb.keys()), hybrid_eng, merged_hyb))
        del runner
        torch.cuda.empty_cache()
        agg = _agg_edit(rows_res)
        out[mode_name] = agg
        print(f"  [{tag} | {mode_name:22s}] PASS={agg['sym_pass_pct']}% | alias={agg['alias_ok_pct']}% | audio={agg['audio_ok_pct']}% | unt={agg['untouched_pct']}% | badp={agg['bad_param_pct']}% | {agg['by_cat']}", flush=True)

    # --- SUITE C: Pure-VST3 From-Scratch Tone Generation (n=12, Free + Dynamic-Trie) ---
    for mode_name, use_trie in [("C_pure_vst3_scratch_free", False), ("C_pure_vst3_scratch_trie", True)]:
        runner = StaticPrefixGenerator(model, tok, sp_vst_l0)
        n_parse, n_alias, n_audio, n_neg_ok, n_neg_tot = 0, 0, 0, 0, 0
        bad_p, tot_p = 0, 0
        slot_hits, slot_tots = 0, 0
        used_plgs: Counter = Counter()
        samples = []
        for c in cases_c:
            txt, _, _, _ = runner.generate_greedy([{"role": "user", "content": c["q"]}], max_new_tokens=560, trie_index=(trie_vst if use_trie else None))
            b, _ = sp_dsl.extract_board_from_text(txt, allow_json_fallback=False)
            dsl_s = sp_dsl.extract_sp_dsl_code(txt) or ""
            p_ok = bool(b and b.get("blocks"))
            a_ok, au_ok = False, False
            if p_ok:
                n_parse += 1
                plgs = [str(x["plugin"]).strip() for x in b["blocks"]]
                a_ok = all(p in ACTIVE_VST3_NAMES for p in plgs)
                if a_ok:
                    n_alias += 1
                    for x in b["blocks"]:
                        used_plgs[x["plugin"]] += 1
                        vp = hybrid_eng.valid_param_names(x["plugin"])
                        for k in (x.get("params") or {}).keys():
                            tot_p += 1
                            if k not in vp:
                                bad_p += 1
                    rr = hybrid_eng.render_board(b, di_key=c["di"])
                    au_ok = bool(rr["ok"])
                    if au_ok:
                        n_audio += 1
                    slots_present = {merged_vst[p]["slot"] for p in plgs}
                    for ns in c["need_slots"]:
                        slot_tots += 1
                        if ns in slots_present:
                            slot_hits += 1
                    if c["forbid_reverb"]:
                        n_neg_tot += 1
                        if "reverb" not in slots_present:
                            n_neg_ok += 1
            samples.append({"id": c["id"], "q": c["q"], "dsl": dsl_s.replace("\n", " -> "), "alias_ok": a_ok, "audio_ok": au_ok})
        del runner
        torch.cuda.empty_cache()
        c_agg = {
            "n": len(cases_c),
            "parse_pct": round(100.0 * n_parse / len(cases_c), 1),
            "alias_ok_pct": round(100.0 * n_alias / len(cases_c), 1),
            "audio_ok_pct": round(100.0 * n_audio / len(cases_c), 1),
            "bad_param_pct": round(100.0 * bad_p / max(tot_p, 1), 2),
            "slot_recall_pct": round(100.0 * slot_hits / max(slot_tots, 1), 1),
            "no_reverb_obey_pct": round(100.0 * n_neg_ok / max(n_neg_tot, 1), 1) if n_neg_tot else None,
            "uniq_vst3": len(used_plgs),
            "top5": used_plgs.most_common(5),
            "samples": samples,
        }
        out[mode_name] = c_agg
        print(f"  [{tag} | {mode_name:24s}] audio_qc={c_agg['audio_ok_pct']}% | alias={c_agg['alias_ok_pct']}% | badp={c_agg['bad_param_pct']}% | slot_rec={c_agg['slot_recall_pct']}% | no_rev={c_agg['no_reverb_obey_pct']}% | uniq={c_agg['uniq_vst3']}/12", flush=True)

    del model
    torch.cuda.empty_cache()
    out["elapsed_s"] = round(time.time() - t0, 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=str(ROOT / "checkpoints/eval_vst3_zeroshot/vst3_zeroshot_v14_vs_v13.json"))
    args = ap.parse_args()

    cat_lv2 = DenseCatalogV13(CARD_DIR_V25)
    vst3_profiles = load_vst3_profiles(CARD_DIR_VST3)
    hybrid_eng = HybridLV2VST3Engine()
    print(f"Loaded {len(cat_lv2.by_name)} LV2 + {len(vst3_profiles)} unseen native Linux VST3 plugins!", flush=True)

    models = [
        ("V13_GRPO", str(ROOT / "checkpoints/qwen3_0.6b_grpo_v13_ood_acoustic")),
        ("V14_GRPO_v2", str(ROOT / "checkpoints/qwen3_0.6b_grpo_v14_p2a_v2")),
    ]
    report = {"vst3_plugins": ACTIVE_VST3_NAMES, "results": {}}
    for tag, mpath in models:
        report["results"][tag] = _eval_model(mpath, tag, cat_lv2, vst3_profiles, hybrid_eng, device=args.device)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDONE! Saved Cross-Format LV2->VST3 Zero-Shot Benchmark -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
