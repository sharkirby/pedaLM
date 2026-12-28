"""Shared paths, engine singleton, Clean-121 registry, and the Device abstraction
(real LV2 plugin, virtual preset like GxCabAC30, or virtual re-parameterised device)."""
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np

ROOT = Path("/data/local/guitar_oia_train")
CP = ROOT / "card_pipeline"
OUT = CP / "out"
RAW_V5 = ROOT / "dataset" / "raw_v5"
DI_DIR = ROOT / "di_bank"
sys.path.insert(0, str(ROOT / "lv2_env"))
sys.path.insert(0, str(ROOT / "scripts"))
import lv2_engine_linux as eng  # noqa: E402

SR = 48000
_ENGINE = None
_INDEX = None
_CANON_REG = None

# Non-musical LV2 host/UI utility ports that should never be probed or exposed as user knobs
HOST_IGNORE_PORTS: Set[str] = {"lv2_freewheel", "peakreset"}

# Master bypass / enable ports (polarity is discovered empirically during Pass 0!)
BYPASS_LIKE_PORTS: Set[str] = {"bypass", "enabled", "enable", "active", "lv2_enabled", "switch"}

# Explicit group assignment for the 8 Clean-121 devices missing group tags in legacy V5 catalog
GROUP_OVERRIDES: Dict[str, str] = {
    "GxAlembic": "amp_cab_sim",
    "GxAmpX": "amp_cab_sim",
    "GxJcm800Pre": "amp_cab_sim",
    "GxMetalAmp": "amp_cab_sim",
    "GxRedeyeChump": "amp_cab_sim",
    "GxStudioPre": "amp_cab_sim",
    "GxBooster": "stompbox_drive",
    "GxMultiBandDist": "stompbox_drive",
}

GROUP_ZH = {
    "amp_cab_sim": "箱头/前级/箱体模拟",
    "stompbox_drive": "过载/失真/法兹类单块",
    "ambient_mod_fx": "空间/调制类",
    "dynamics_eq_filter": "动态/均衡/滤波类",
}

SLOT_ZH = {
    "amp": "箱头/前级",
    "cab": "独立箱体",
    "drive": "过载/失真/法兹",
    "comp": "压缩/动态",
    "gate": "噪声门/包络",
    "eq_filter": "均衡/滤波",
    "reverb": "混响",
    "delay": "延迟/回声",
    "mod_pitch": "调制/移调",
}


def engine() -> "eng.LV2LinuxEngine":
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = eng.LV2LinuxEngine(force_rebuild=False)
    return _ENGINE


def port_index() -> Dict[str, Any]:
    global _INDEX
    if _INDEX is None:
        _INDEX = json.loads((ROOT / "lv2_env" / "lv2_port_index_linux.json").read_text(encoding="utf-8"))
    return _INDEX


def canonical_registry() -> Dict[str, Any]:
    global _CANON_REG
    if _CANON_REG is None:
        p = ROOT / "lv2_env" / "canonical_aliases.json"
        _CANON_REG = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return _CANON_REG


def clean121_names() -> List[str]:
    reg = canonical_registry()
    return list(reg.get("active_canonical_vocab") or [])


def v5_uris() -> List[str]:
    return json.loads((ROOT / "lv2_env" / "v5_124_uris.json").read_text(encoding="utf-8"))


def load_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def dump_jsonl(rows, p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


class Device:
    """A controllable audio device (Clean-121 canonical LV2 plugin, virtual preset, or virtual subclass)."""

    def __init__(self, key: str, canonical_name: Optional[str] = None):
        reg = canonical_registry()
        vpresets = reg.get("virtual_presets") or {}
        uri_to_canon = reg.get("uri_to_canonical") or {}
        core_knobs_map = reg.get("core_knobs") or {}

        meta = engine().resolve(key)
        # Determine canonical short name (matching SP-DSL & Trie)
        if canonical_name:
            cname = canonical_name
        elif key in vpresets or key in (reg.get("canonical_to_uri") or {}):
            cname = key
        else:
            cname = uri_to_canon.get(meta["uri"], meta["name"])

        self.base_uri = meta["uri"]
        self.base_meta = meta
        self.fixed_params: Dict[str, float] = {k: float(v) for k, v in (meta.get("fixed_params") or {}).items()}
        self.is_virtual_preset = bool(cname in vpresets or self.fixed_params)
        self.render_key = cname if self.is_virtual_preset else self.base_uri
        self.device_id = f"{self.base_uri}#preset:{cname}" if self.is_virtual_preset else self.base_uri
        self.name = cname
        self.legacy_name = meta.get("name", cname)
        vp_info = vpresets.get(cname) or {}
        grp = vp_info.get("group") or GROUP_OVERRIDES.get(cname) or meta.get("group", "")
        if not grp or grp == "unknown":
            grp = GROUP_OVERRIDES.get(cname, "unknown")
        self.group = grp
        self.preset_role = vp_info.get("role", "")
        self.l0_desc = vp_info.get("desc", "")
        self.core_knobs: List[str] = list(core_knobs_map.get(cname) or [])
        self.n_in, self.n_out = meta["n_audio_in"], meta["n_audio_out"]

        fixed_lo = {k.lower() for k in self.fixed_params}
        self.params = [
            {k: p[k] for k in ("symbol", "name", "min", "max", "default", "is_toggled", "is_integer", "is_log")}
            for p in meta["ports"]
            if p["kind"] == eng.PORT_CTRL_IN
            and not p.get("hidden")
            and p["symbol"].lower() not in fixed_lo
            and p["symbol"].lower() not in HOST_IGNORE_PORTS
            and p["min"] is not None
            and p["max"] is not None
            and p["max"] > p["min"]
        ]

    # --- parameter mapping (identity for real devices)
    def to_base(self, vparams: Dict[str, float]) -> Dict[str, float]:
        return dict(vparams)

    def defaults(self) -> Dict[str, float]:
        return {p["symbol"]: float(p["default"]) for p in self.params}

    def render(self, x_lr: np.ndarray, vparams: Optional[Dict[str, float]] = None) -> np.ndarray:
        v = self.defaults()
        v.update(vparams or {})
        out_p = self.to_base(v)
        if self.fixed_params:
            out_p.update(self.fixed_params)
        return engine().run_plugin(self.render_key, x_lr, out_p)

    def param(self, sym: str) -> Dict[str, Any]:
        for p in self.params:
            if p["symbol"] == sym:
                return p
        raise KeyError(sym)

    def sweep_values(self, p: Dict[str, Any], n: int = 5) -> List[float]:
        lo, hi = float(p["min"]), float(p["max"])
        if p.get("is_toggled"):
            return [lo, hi]
        if p.get("is_integer"):
            vals = list(range(int(math.ceil(lo)), int(math.floor(hi)) + 1))
            if len(vals) <= 6:
                return [float(v) for v in vals]
            idx = np.linspace(0, len(vals) - 1, n).round().astype(int)
            return [float(vals[i]) for i in idx]
        if p.get("is_log") and lo > 0:
            return [float(lo * (hi / lo) ** r) for r in np.linspace(0, 1, n)]
        return [float(lo + r * (hi - lo)) for r in np.linspace(0, 1, n)]
