#!/usr/bin/env python3
"""Platform-agnostic VST3Device(Device) adapter for native Linux/Windows VST3 plugins via Spotify pedalboard.

Supports both:
  1. Direct 2-Pass `arc-probe-v2.0` + `Card-Psycho v2.5` generation (`card_gen.py` / `psycho_card.py`).
  2. Real-time / offline hybrid LV2 + VST3 chain rendering for cross-format zero-shot evaluation.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "card_pipeline", ROOT / "lv2_env", ROOT / "scripts"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import Device, SR  # type: ignore

VST3_BUNDLES_DIR = ROOT / "vst3_plugins" / "bundles"

# 13 curated 100% unseen native Linux x64 VST3 plugins (zero overlap with MOD LV2 Clean-121)
# Each entry specifies: canonical name, bundle filename, group, slot, exposed musical params (None = auto),
# fixed overrides (e.g. ensure bypass=False / active switches), and optional raw_value [0..1] params.
VST3_CURATED_SPECS: List[Dict[str, Any]] = [
    {
        "name": "VstChameleon",
        "bundle": "Chameleon.vst3",
        "group": "amp_cab_sim",
        "slot": "amp",
        "fx_subgroup": "",
        "l0_desc": "三通道神经电子管吉他音箱头(LSTM建模)",
        "fixed": {"bypass": False},
        "keep_params": ["gain", "bass", "mid", "treble", "presence", "master"],
    },
    {
        "name": "VstSmartAmp",
        "bundle": "SmartAmp.vst3",
        "group": "amp_cab_sim",
        "slot": "amp",
        "fx_subgroup": "",
        "l0_desc": "双通道神经吉他箱头(清音/主音双EQ栈)",
        "fixed": {"bypass": False},
        "keep_params": ["cleangain", "cleanbass", "cleanmid", "cleantreble", "leadgain", "leadbass", "leadmid", "leadtreble", "presence", "master"],
    },
    {
        "name": "VstTSM1N3",
        "bundle": "TS-M1N3.vst3",
        "group": "stompbox_drive",
        "slot": "drive",
        "fx_subgroup": "",
        "l0_desc": "经典绿色神经管式过载推子(LSTM建模)",
        "fixed": {"bypass": False},
        "keep_params": ["drive", "tone", "level"],
    },
    {
        "name": "VstChowCentaur",
        "bundle": "ChowCentaur.vst3",
        "group": "stompbox_drive",
        "slot": "drive",
        "fx_subgroup": "",
        "l0_desc": "电路建模金马透明过载推子",
        "fixed": {"bypass": False, "mono": False},
        "keep_params": ["gain", "treble", "level"],
    },
    {
        "name": "VstChowTape",
        "bundle": "CHOWTapeModel.vst3",
        "group": "stompbox_drive",
        "slot": "drive",
        "fx_subgroup": "",
        "l0_desc": "模拟磁带饱和失真与复古压缩暖色效果器",
        "fixed": {"tape_on_off": True, "tone_on_off": True, "compression_on_off": True},
        "keep_params": ["tape_drive", "tape_saturation", "tape_bias", "tone_bass", "tone_treble", "compression_amount", "dry_wet", "output_gain"],
    },
    {
        "name": "VstSoulForce",
        "bundle": "SoulForce.vst3",
        "group": "stompbox_drive",
        "slot": "drive",
        "fx_subgroup": "",
        "l0_desc": "波形整形反馈失真与饱和单块",
        "fixed": {"foot": 1.0},
        "keep_params": ["shape", "fback"],
    },
    {
        "name": "Vst3BandEQ",
        "bundle": "3BandEQ.vst3",
        "group": "dynamics_eq_filter",
        "slot": "eq_filter",
        "fx_subgroup": "",
        "l0_desc": "三段分频均衡器(低/中/高独立增益与分频点)",
        "fixed": {},
        "keep_params": ["low_db", "mid_db", "high_db", "master_db", "low_mid_freq_hz", "mid_high_freq_hz"],
    },
    {
        "name": "VstTALChorus",
        "bundle": "TAL-Chorus-LX.vst3",
        "group": "ambient_mod_fx",
        "slot": "mod_pitch",
        "fx_subgroup": "合唱/镶边",
        "l0_desc": "复古立体声BBD双模式合唱",
        "fixed": {"bypass": False},
        "keep_params": ["dry_wet", "stereo", "chorus_1", "chorus_2", "volume"],
    },
    {
        "name": "VstChowPhaser",
        "bundle": "ChowPhaserStereo.vst3",
        "group": "ambient_mod_fx",
        "slot": "mod_pitch",
        "fx_subgroup": "移相",
        "l0_desc": "电路建模立体声多级移相器",
        "fixed": {"bypass": False},
        "keep_params": ["feedback", "modulation", "lfo_freq", "lfo_depth", "skew", "stages"],
    },
    {
        "name": "VstPingPong",
        "bundle": "PingPongPan.vst3",
        "group": "ambient_mod_fx",
        "slot": "mod_pitch",
        "fx_subgroup": "颤音/声像",
        "l0_desc": "立体声乒乓自动声像调制器",
        "fixed": {},
        "keep_params": ["frequency", "width"],
    },
    {
        "name": "VstChowMatrix",
        "bundle": "ChowMatrix.vst3",
        "group": "ambient_mod_fx",
        "slot": "delay",
        "fx_subgroup": "",
        "l0_desc": "立体声多节点矩阵延迟效果器",
        "fixed": {"sync": False},
        "keep_params": ["dry", "wet", "node_1_delay", "node_1_feedback", "node_1_lpf", "node_1_hpf", "node_1_diffusion", "insanity"],
        "raw_params": ["node_1_delay", "node_1_feedback"],
        "clamp_ranges": {"dry": (-48.0, 6.0), "wet": (-48.0, 6.0)},
    },
    {
        "name": "VstTALReverb4",
        "bundle": "TAL-Reverb-4.vst3",
        "group": "ambient_mod_fx",
        "slot": "reverb",
        "fx_subgroup": "",
        "l0_desc": "复古扩散板式立体声混响(含高频阻尼与滤波)",
        "fixed": {"on_off": 1.0, "bypass": False},
        "keep_params": ["wet", "dry", "size", "high_cut_freq", "low_cut_freq", "diffuse", "damp", "stereo_width", "modulation_depth"],
    },
    {
        "name": "VstTALReverb3",
        "bundle": "TAL-Reverb-3.vst3",
        "group": "ambient_mod_fx",
        "slot": "reverb",
        "fx_subgroup": "",
        "l0_desc": "经典立体声板式混响(含高低频搁架均衡)",
        "fixed": {"power": 1.0, "bypass": False},
        "keep_params": ["wet", "dry", "room_size", "pre_delay", "low_shelf_gain", "high_shelf_gain", "stereo"],
    },
]

VST3_SPEC_BY_NAME: Dict[str, Dict[str, Any]] = {s["name"]: s for s in VST3_CURATED_SPECS}


class VST3Device(Device):
    """Black-box VST3 audio device backed by Spotify pedalboard, 100% compatible with `arc-probe-v2.0`."""

    def __init__(self, spec: Dict[str, Any], bundles_dir: Path = VST3_BUNDLES_DIR):
        import pedalboard

        self.spec = dict(spec)
        self.bundle_path = str(bundles_dir / spec["bundle"])
        self.name = spec["name"]
        self.legacy_name = spec["bundle"]
        self.base_uri = f"vst3://{spec['bundle']}"
        self.device_id = f"vst3://{spec['name']}"
        self.render_key = self.name
        self.is_virtual_preset = False
        self.fixed_params: Dict[str, Any] = dict(spec.get("fixed") or {})
        self.group = spec["group"]
        self.slot_override = spec.get("slot")
        self.preset_role = ""
        self.l0_desc = spec.get("l0_desc", "")
        self.core_knobs: List[str] = list(spec.get("keep_params") or [])
        self.n_in, self.n_out = 2, 2
        self._raw_params = set(spec.get("raw_params") or [])
        self._clamp_ranges: Dict[str, Tuple[float, float]] = dict(spec.get("clamp_ranges") or {})

        self._plugin = pedalboard.load_plugin(self.bundle_path)
        self._apply_fixed(self._plugin)

        keep = spec.get("keep_params")
        self.params: List[Dict[str, Any]] = []
        for k, pr in self._plugin.parameters.items():
            if keep is not None and k not in keep:
                continue
            if k in self._raw_params:
                lo, hi, default = 0.0, 1.0, float(pr.raw_value)
                is_tog, is_int, is_log = False, False, False
            else:
                r = pr.range if hasattr(pr, "range") else (pr.min_value, pr.max_value, pr.step_size)
                if r[0] is None or r[1] is None or isinstance(r[0], bool) or isinstance(r[1], bool):
                    continue
                lo, hi = float(r[0]), float(r[1])
                if k in self._clamp_ranges:
                    lo, hi = self._clamp_ranges[k]
                if not math.isfinite(lo):
                    lo = -48.0
                if not math.isfinite(hi):
                    hi = 12.0
                if hi <= lo:
                    continue
                cur = getattr(self._plugin, k)
                default = float(cur) if isinstance(cur, (int, float)) and math.isfinite(float(cur)) else (lo + hi) * 0.5
                default = max(lo, min(hi, default))
                is_tog = False
                is_int = False
                is_log = bool(lo > 0 and hi / lo >= 50.0)
            self.params.append({
                "symbol": k,
                "name": k,
                "min": round(lo, 4),
                "max": round(hi, 4),
                "default": round(default, 4),
                "is_toggled": is_tog,
                "is_integer": is_int,
                "is_log": is_log,
            })

    def _apply_fixed(self, plugin) -> None:
        for fk, fv in self.fixed_params.items():
            if fk in plugin.parameters:
                setattr(plugin, fk, fv)

    def render(self, x_lr: np.ndarray, vparams: Optional[Dict[str, float]] = None) -> np.ndarray:
        v = self.defaults()
        v.update(vparams or {})
        self._plugin.reset()
        self._apply_fixed(self._plugin)
        for p in self.params:
            k = p["symbol"]
            val = float(max(p["min"], min(p["max"], v[k])))
            if k in self._raw_params:
                self._plugin.parameters[k].raw_value = val
            else:
                setattr(self._plugin, k, val)
        x = np.ascontiguousarray(x_lr, dtype=np.float32)
        if x.ndim == 1:
            x = np.vstack([x, x])
        y = self._plugin(x, SR)
        if y.ndim == 1:
            y = np.vstack([y, y])
        if not np.all(np.isfinite(y)):
            y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
        return y.astype(np.float32)


def probe_all_vst3(out_dir: Path, bundles_dir: Path = VST3_BUNDLES_DIR) -> None:
    """Run exact 2-Pass arc-probe-v2.0 + psycho_card.py on all 13 curated VST3 plugins."""
    import time
    import card_gen as cg  # type: ignore
    from psycho_card import build_psycho_profile, render_line_dsl_card  # type: ignore
    from common import dump_jsonl  # type: ignore

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    (out_dir / "text").mkdir(parents=True, exist_ok=True)
    (out_dir / "text_nol0").mkdir(parents=True, exist_ok=True)

    # Monkey-patch card_gen.make_device to support type == "vst3"
    orig_make = cg.make_device

    def _make_vst3(sp: Dict[str, Any]):
        if sp.get("type") == "vst3":
            return VST3Device(sp["vst3_spec"], bundles_dir=bundles_dir)
        return orig_make(sp)

    cg.make_device = _make_vst3

    t0 = time.time()
    raws: List[Dict[str, Any]] = []
    for i, vsp in enumerate(VST3_CURATED_SPECS):
        sp = {"type": "vst3", "name": vsp["name"], "vst3_spec": vsp}
        raw_p = out_dir / "raw" / f"{vsp['name']}.json"
        print(f"[{i+1}/{len(VST3_CURATED_SPECS)}] Probing VST3 {vsp['name']} ({vsp['bundle']}) ...", flush=True)
        r = cg.measure_device(sp, safe_isolated=False)
        r["slot_override"] = vsp["slot"]
        r["vst3_bundle"] = vsp["bundle"]
        raws.append(r)
        raw_p.write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
        print(f"    done {vsp['name']} in {r['elapsed_s']}s | p2={r.get('pass2_upgraded', 0)} | n_knobs={len(r['knobs'])}", flush=True)

    raw_by_id = {r["device_id"]: r for r in raws}
    cards = [cg.build_card(r) for r in raws]
    # Merge with Clean-121 cards for library_pass so percentiles & analogs align with the 121 LV2 space!
    lv2_cards_p = ROOT / "card_pipeline/out/cards_v2/cards.jsonl"
    if lv2_cards_p.exists():
        lv2_cards = [json.loads(l) for l in lv2_cards_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        cg.library_pass(lv2_cards + cards)
    else:
        cg.library_pass(cards)

    profiles: List[Dict[str, Any]] = []
    for c in cards:
        raw = raw_by_id[c["device_id"]]
        prof = build_psycho_profile(raw, c)
        # Honor curated slot if unambiguous (e.g. neural amp vs drive)
        if raw.get("slot_override"):
            prof["slot"] = raw["slot_override"]
        prof["format"] = "vst3"
        prof["vst3_bundle"] = raw.get("vst3_bundle", "")
        profiles.append(prof)
        (out_dir / "text" / f"{c['name']}.txt").write_text(render_line_dsl_card(prof, include_l0=True, compact=True), encoding="utf-8")
        (out_dir / "text_nol0" / f"{c['name']}.txt").write_text(render_line_dsl_card(prof, include_l0=False, compact=True), encoding="utf-8")

    dump_jsonl(cards, out_dir / "cards.jsonl")
    dump_jsonl(profiles, out_dir / "profiles_psycho.jsonl")
    print(f"\nALL {len(profiles)} VST3 Card-Psycho v2.5 PROFILES BUILT in {time.time() - t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else (ROOT / "card_pipeline/out/cards_vst3")
    probe_all_vst3(out)
