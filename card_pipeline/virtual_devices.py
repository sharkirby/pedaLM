"""Virtual devices: deterministic re-parameterisations of real LV2 plugins.

Each virtual device exposes knobs with new names / display ranges / tapers / inversions / sub-ranges
(and optionally macros + hidden fixed params) but renders through the real base plugin, so the
ground truth of any setting is exact. They multiply card diversity for card-reading training.

  python virtual_devices.py --per-device 6 --out out/virtual/virtual_devices.jsonl
"""
import argparse
import json
import math
import random
import re
from pathlib import Path
from typing import Any, Dict, List

from common import OUT, Device, engine, v5_uris, dump_jsonl

SYN = [
    (r"^(gain|drive|dist|distortion|pregain|pre|overdrive|saturat\w*|fuzz)$", ["Drive", "Gain", "Dirt", "Pre", "Heat"]),
    (r"^(treble|treb|high|hi|top|highs)$", ["High", "Treb", "Top", "Air"]),
    (r"^(bass|low|lows|bottom)$", ["Low", "Bottom", "Lows", "Body"]),
    (r"^(mid|mids|middle|midrange)$", ["Mid", "Middle", "Mids"]),
    (r"^(presence|pres)$", ["Pres", "Edge", "Bite"]),
    (r"^(volume|level|master|output|out|vol)$", ["Level", "Output", "Vol", "Master"]),
    (r"^(tone|color|colour|filter)$", ["Tone", "Color", "Voice"]),
    (r"^(mix|wet|blend|dry_wet|drywet)$", ["Mix", "Blend", "Wet"]),
    (r"^(decay|time|tail|length|size|roomsize)$", ["Decay", "Length", "Size", "Time"]),
    (r"^(rate|speed|freq|frequency)$", ["Rate", "Speed"]),
    (r"^(depth|intensity|amount|width)$", ["Depth", "Intensity", "Amount"]),
    (r"^(feedback|repeats|regen|fb)$", ["Feedback", "Repeats", "Regen"]),
]
DISPLAY_RANGES = [(0.0, 1.0), (0.0, 10.0), (1.0, 10.0), (0.0, 100.0)]


def rename(sym: str, rng: random.Random, opaque_p: float, used: set) -> str:
    base = None
    if rng.random() >= opaque_p:
        for pat, opts in SYN:
            if re.match(pat, sym.strip().lower()):
                base = rng.choice(opts)
                break
        if base is None and rng.random() < 0.5:
            base = sym  # keep original
    if base is None:
        base = f"K{len(used) + 1}"
    name, i = base, 2
    while name in used:
        name, i = f"{base}{i}", i + 1
    used.add(name)
    return name


class VirtualDevice(Device):
    def __init__(self, spec: Dict[str, Any]):
        super().__init__(spec["base_uri"])
        self.spec = spec
        self.device_id = spec["vid"]
        self.name = spec["vid"]
        self.base_params = {p["symbol"]: p for p in self.params}
        self.params = [dict(v) for v in spec["params"]]

    def to_base(self, vparams: Dict[str, float]) -> Dict[str, float]:
        out = dict(self.spec.get("fixed", {}))
        for vp in self.spec["params"]:
            v = float(vparams.get(vp["symbol"], vp["default"]))
            if vp["kind"] == "passthrough":
                out[vp["base"]] = v
                continue
            r = (v - vp["min"]) / (vp["max"] - vp["min"])
            r = min(1.0, max(0.0, r)) ** vp["gamma"]
            if vp["invert"]:
                r = 1.0 - r
            targets = vp["base"] if vp["kind"] == "macro" else [[vp["base"], vp["sub"][0], vp["sub"][1]]]
            for bsym, a, b in targets:
                bp = self.base_params[bsym]
                rel = a + r * (b - a)
                out[bsym] = bp["min"] + rel * (bp["max"] - bp["min"])
        return out

    def from_base_value(self, vsym: str, base_value: float):
        """Inverse map for 'map' params (used to translate dataset boards into virtual units). None if not representable."""
        vp = next(p for p in self.spec["params"] if p["symbol"] == vsym)
        if vp["kind"] == "passthrough":
            return base_value
        if vp["kind"] != "map":
            return None
        bp = self.base_params[vp["base"]]
        rel = (base_value - bp["min"]) / (bp["max"] - bp["min"])
        a, b = vp["sub"]
        if not (a - 1e-6 <= rel <= b + 1e-6):
            return None
        r = (rel - a) / (b - a)
        if vp["invert"]:
            r = 1.0 - r
        r = max(0.0, min(1.0, r)) ** (1.0 / vp["gamma"])
        return vp["min"] + r * (vp["max"] - vp["min"])


def make_virtual(base_uri: str, rng: random.Random, idx: int, representable_only: bool = False) -> Dict[str, Any]:
    dev = Device(base_uri)
    used: set = set()
    params, fixed = [], {}
    cont = [p for p in dev.params if not p.get("is_toggled") and not p.get("is_integer")]
    hide_ok = not representable_only and len(dev.params) > 3
    macro_pair = None
    if not representable_only and len(cont) >= 3 and rng.random() < 0.25:
        macro_pair = rng.sample(cont, 2)
    for p in dev.params:
        if macro_pair and p in macro_pair:
            continue
        if hide_ok and rng.random() < 0.2 and len(params) + 1 < len(dev.params):
            fixed[p["symbol"]] = p["min"] + rng.uniform(0.1, 0.9) * (p["max"] - p["min"])
            continue
        vs = rename(p["symbol"], rng, opaque_p=0.25, used=used)
        if p.get("is_toggled") or p.get("is_integer"):
            params.append({"symbol": vs, "name": vs, "kind": "passthrough", "base": p["symbol"], "min": p["min"], "max": p["max"],
                           "default": p["default"], "is_toggled": p.get("is_toggled", False), "is_integer": p.get("is_integer", False), "is_log": False})
            continue
        lo, hi = rng.choice(DISPLAY_RANGES)
        gamma = rng.choice([0.5, 0.7, 1.0, 1.0, 1.4, 2.0])
        invert = rng.random() < 0.2
        sub = [0.0, 1.0] if (representable_only or rng.random() > 0.3) else [round(rng.uniform(0, 0.15), 3), round(rng.uniform(0.85, 1.0), 3)]
        vp = {"symbol": vs, "name": vs, "kind": "map", "base": p["symbol"], "min": lo, "max": hi, "gamma": gamma, "invert": invert,
              "sub": sub, "is_toggled": False, "is_integer": False, "is_log": False, "default": lo}
        params.append(vp)
    if macro_pair:
        vs = rename("macro", rng, opaque_p=1.0, used=used)
        params.append({"symbol": vs, "name": vs, "kind": "macro", "min": 0.0, "max": 10.0, "gamma": 1.0, "invert": False,
                       "base": [[macro_pair[0]["symbol"], 0.0, 1.0], [macro_pair[1]["symbol"], 0.0 if rng.random() < 0.5 else 1.0, 1.0 if rng.random() < 0.5 else 0.0]],
                       "is_toggled": False, "is_integer": False, "is_log": False, "default": 5.0})
    spec = {"vid": f"VDEV-{idx:05d}", "base_uri": dev.base_uri, "base_name": dev.name, "group": dev.group, "params": params, "fixed": fixed,
            "representable": representable_only}
    vd = VirtualDevice(spec)
    for vp in spec["params"]:  # default = image of base default where invertible
        if vp["kind"] == "map":
            inv = vd.from_base_value(vp["symbol"], vd.base_params[vp["base"]]["default"])
            vp["default"] = round(inv, 4) if inv is not None else round(vp["min"] + 0.5 * (vp["max"] - vp["min"]), 4)
    return spec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-device", type=int, default=6)
    ap.add_argument("--representable-frac", type=float, default=0.5)
    ap.add_argument("--exclude", default=str(OUT / "splits" / "device_split.json"), help="held-out devices are never virtualised")
    ap.add_argument("--cards", default=str(OUT / "cards" / "cards.jsonl"), help="skip plugins with unsafe crash values or pass-through defaults")
    ap.add_argument("--out", default=str(OUT / "virtual" / "virtual_devices.jsonl"))
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    held = set()
    if Path(args.exclude).exists():
        held = set(json.load(open(args.exclude))["heldout_uris"])
    skip_bad = set()
    if Path(args.cards).exists():
        for l in Path(args.cards).read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            c = json.loads(l)
            if any(k.get("unsafe_values") for k in c["knobs"]) or all((not k["audible"]) or k["only_level"] for k in c["knobs"]):
                skip_bad.add(c["device_id"])
    specs, i = [], 0
    for u in v5_uris():
        if u in held or u in skip_bad:
            continue
        for _ in range(args.per_device):
            specs.append(make_virtual(u, rng, i, representable_only=rng.random() < args.representable_frac))
            i += 1
    dump_jsonl(specs, Path(args.out))
    print(f"{len(specs)} virtual devices from {len(v5_uris()) - len(held | skip_bad)} base plugins (held-out: {len(held)}, skipped unsafe/flat: {len(skip_bad - held)}) -> {args.out}")


if __name__ == "__main__":
    main()
