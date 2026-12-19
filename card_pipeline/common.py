"""Shared paths, engine singleton, and the Device abstraction (real LV2 plugin or virtual re-parameterised device)."""
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

ROOT = Path("/data/local/guitar_oia_train")
CP = ROOT / "card_pipeline"
OUT = CP / "out"
RAW_V5 = ROOT / "dataset" / "raw_v5"
DI_DIR = ROOT / "di_bank"
sys.path.insert(0, str(ROOT / "lv2_env"))
import lv2_engine_linux as eng  # noqa: E402

SR = 48000
_ENGINE = None
_INDEX = None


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


def v5_uris() -> List[str]:
    return json.loads((ROOT / "lv2_env" / "v5_124_uris.json").read_text(encoding="utf-8"))


GROUP_ZH = {
    "amp_cab_sim": "箱头/前级/箱体模拟",
    "stompbox_drive": "过载/失真/法兹类单块",
    "ambient_mod_fx": "空间/调制类",
    "dynamics_eq_filter": "动态/均衡/滤波类",
}


def load_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def dump_jsonl(rows, p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


class Device:
    """A controllable audio device. Real LV2 plugin: identity mapping. Subclasses override `to_base`."""

    def __init__(self, base_uri: str):
        meta = engine().resolve(base_uri)
        self.base_uri = meta["uri"]
        self.base_meta = meta
        self.device_id = meta["uri"]
        self.name = meta["name"]
        self.group = meta.get("group", "")
        self.n_in, self.n_out = meta["n_audio_in"], meta["n_audio_out"]
        self.params = [
            {k: p[k] for k in ("symbol", "name", "min", "max", "default", "is_toggled", "is_integer", "is_log")}
            for p in meta["ports"]
            if p["kind"] == eng.PORT_CTRL_IN and p["min"] is not None and p["max"] is not None and p["max"] > p["min"]
        ]

    # --- parameter mapping (identity for real devices)
    def to_base(self, vparams: Dict[str, float]) -> Dict[str, float]:
        return dict(vparams)

    def defaults(self) -> Dict[str, float]:
        return {p["symbol"]: float(p["default"]) for p in self.params}

    def render(self, x_lr: np.ndarray, vparams: Optional[Dict[str, float]] = None) -> np.ndarray:
        v = self.defaults()
        v.update(vparams or {})
        return engine().run_plugin(self.base_uri, x_lr, self.to_base(v))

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
