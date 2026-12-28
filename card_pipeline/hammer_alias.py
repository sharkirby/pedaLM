"""Hammer Device & Knob Name Randomization / Anonymization Engine (Stage 3).

Provides deterministic, bijective renaming of LV2 plugin names (Regime A) and both
plugin names + knob symbols (Regime B) across:
  - Card-Psycho v2 hardware card banks (`include_l0=False`)
  - SP-DSL / board JSON chains (serial & SP-Tree)
  - `<think>` CoT traces and multi-turn conversation histories

Strictly partitions synthetic alias namespaces into `train` vs `test` so every
Hammer evaluation alias is 100% unseen during training.
"""
from __future__ import annotations

import copy
import random
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# Strictly disjoint alias prefixes & stems for train vs test:
# Test prefixes use initial letters {A, C, D, E, H, M, N, O, P, R, S, T, V, Z}.
# Train prefixes EXCLUSIVELY use disjoint initial letters {B, F, G, I, J, K, L, Q, U, W, Y}
# -> ZERO 1st-letter overlap and ZERO lexical collision (e.g. eliminates Orbit vs Orion, Aether vs Aurelia)!
_TRAIN_DEV_PREFIXES = (
    "Bay", "Block", "Boreal", "Basalt", "Bolt", "Bridge", "Beacon", "Brass",
    "Feral", "Flux", "Forge", "Flint", "Frame", "Frost", "Foil",
    "Gear", "Granite", "Grid", "Grove", "Glyph", "Gale",
    "Iron", "Index", "Ivory", "Inlet", "Ion",
    "Jolt", "Jade", "Jet", "Junction",
    "Kestrel", "Kernel", "Key", "Kilo", "Krypton",
    "Lumen", "Lattice", "Link", "Loft", "Lynx",
    "Quarry", "Quartz", "Quill", "Quake",
    "Unit", "Uplift", "Umber",
    "Wave", "Wedge", "Wire", "Wren",
    "Yoke", "Yield", "Yarrow",
)
_TRAIN_DEV_SUFFIXES = (
    "A1", "B2", "C3", "D4", "E5", "F6", "G7", "H8", "J9", "K0",
    "Mk1", "Mk2", "Pro", "SE", "Plus", "X1", "X2", "S1", "V1", "V2",
    "One", "Two", "Lab", "Box", "Pre", "Sim", "FX", "DSP",
    "01", "02", "03", "04", "07", "09", "11", "17",
)

_TEST_DEV_PREFIXES = (
    "Node", "Dev", "Slot", "Synth", "Proc", "Rack",
    "Valkyrie", "Solstice", "Helios", "Mirage", "Obsidian", "Caldera", "Tempest", "Orion",
    "Nautilus", "Aurelia", "Citadel", "Equinox", "Halcyon", "Monolith", "Polaris", "Zenith",
)
_TEST_DEV_SUFFIXES = (
    "Z1", "Z2", "Z3", "Q4", "Q5", "W6", "W7", "R8", "R9", "T0",
    "Alpha", "Beta", "Gamma", "Delta", "Zero", "Neo", "Evo", "Max",
)

_TRAIN_KNOB_POOLS = (
    ("p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10", "p11", "p12"),
    ("k_a", "k_b", "k_c", "k_d", "k_e", "k_f", "k_g", "k_h", "k_i", "k_j", "k_k", "k_l"),
    ("ctrl1", "ctrl2", "ctrl3", "ctrl4", "ctrl5", "ctrl6", "ctrl7", "ctrl8", "ctrl9", "ctrl10", "ctrl11", "ctrl12"),
    ("dial_a", "dial_b", "dial_c", "dial_d", "dial_e", "dial_f", "dial_g", "dial_h", "dial_i", "dial_j", "dial_k", "dial_l"),
    ("param_1", "param_2", "param_3", "param_4", "param_5", "param_6", "param_7", "param_8", "param_9", "param_10", "param_11", "param_12"),
    ("v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12"),
    ("m_a", "m_b", "m_c", "m_d", "m_e", "m_f", "m_g", "m_h", "m_i", "m_j", "m_k", "m_l"),
    ("g1", "g2", "g3", "g4", "g5", "g6", "g7", "g8", "g9", "g10", "g11", "g12"),
)

_TEST_KNOB_POOLS = (
    ("x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12"),
    ("knob_m", "knob_n", "knob_o", "knob_p", "knob_q", "knob_r", "knob_s", "knob_t", "knob_u", "knob_v", "knob_w", "knob_z"),
    ("reg_1", "reg_2", "reg_3", "reg_4", "reg_5", "reg_6", "reg_7", "reg_8", "reg_9", "reg_10", "reg_11", "reg_12"),
)

# ---------------------------------------------------------------------------
# V14.2 Diverse Realistic Multi-Format Aliasing (ZERO `_A1`/`Orbit_*` prior,
# ZERO `*Amp` slot-suffix bias, ZERO overlap with Clean-121 LV2 or NDSP-113!)
# ---------------------------------------------------------------------------
_REALISTIC_TRAIN_BRANDS = (
    "Kestrel", "Boreal", "Quarry", "Lumen", "Granite", "Wren", "Forge", "Yarrow",
    "Basalt", "Lynx", "Beacon", "Flint", "Quartz", "Ivory", "Brass", "Wedge",
    "Jolt", "Grove", "Glyph", "Lattice", "Krypton", "Umber", "Uplift", "Feral",
    "Bayou", "Briar", "Kodiak", "Gale", "Iron", "Jade", "Jet", "Loft",
    "Quill", "Quake", "Wire", "Yoke", "Waver", "Kernel", "Flux", "Foil",
)
_REALISTIC_TRAIN_MODELS = (
    "Twin", "Plexi", "Tweed", "Brit", "Cali", "Texas", "Super", "Deluxe", "Custom",
    "Studio", "Vintage", "Modern", "Boutique", "Classic", "Prime", "Ultra", "Clean",
    "Crunch", "Lead", "Rhythm", "Tube", "Opto", "Tape", "Spring", "Plate", "Hall",
    "Room", "Echo", "Chorus", "Flange", "Phase", "Trem", "Fuzz", "Drive", "Boost",
    "Comp", "Filter", "Tone", "Pre", "Head", "Cab", "Stack", "Dual", "Stereo",
    "Analog", "Digital", "Shimmer", "Ambient", "Tight", "Warm", "Velvet", "Grit",
)
_REALISTIC_TRAIN_NUMS = (
    "15", "20", "30", "45", "50", "64", "65", "68", "72", "80", "83", "90",
    "100", "112", "115", "201", "212", "300", "412", "515", "800", "808", "900",
    "MkII", "Pro", "SE", "Plus", "X", "V2", "V3", "GT", "HD", "FX",
)
_REALISTIC_TRAIN_CODES = (
    "KLX", "BVR", "QTX", "LMN", "GRN", "WRN", "FRG", "YRW",
    "BSL", "LNX", "BCN", "FLT", "QTZ", "IVR", "BRS", "WDG",
    "JLT", "GRV", "GLP", "LTC", "KRP", "UMB", "FRL", "BYU",
)
# Diverse realistic unseen DSP knob vocabularies (mixed with short symbolic pools)
_REALISTIC_TRAIN_KNOB_POOLS = (
    ("contour", "bite", "soak", "damp", "focus", "grit", "sheen", "bloom", "taper", "girth", "snap", "swell"),
    ("edge", "sparkle", "weight", "spread", "warmth", "punch_k", "tilt_q", "air_k", "drive_k", "trim_k", "len_k", "amt_k"),
    ("lo_eq", "mid_eq", "hi_eq", "sat_lvl", "wet_mix", "dry_mix", "dyn_amt", "mod_spd", "tail_tm", "out_lvl", "pre_drv", "cut_fq"),
    ("bias_x", "trim_y", "edge_z", "body_w", "mix_v", "len_u", "rate_t", "depth_s", "gain_r", "tone_q", "gate_p", "lvl_n"),
    ("c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c9", "c10", "c11", "c12"),
    ("k_a", "k_b", "k_c", "k_d", "k_e", "k_f", "k_g", "k_h", "k_i", "k_j", "k_k", "k_l"),
)


# ---------------------------------------------------------------------------
# Hammer-v2 (ICLR 2025, arXiv:2410.04587): True Random Alphanumeric Masking
# + Intra-Card Knob Order Shuffling + Acoustic-Equivalent Affine Reparameterization
# ---------------------------------------------------------------------------
_ALPHA_FIRST = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
_ALNUM_ALL = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"

_AFFINE_TARGET_RANGES: Tuple[Tuple[float, float], ...] = (
    (0.0, 100.0),
    (0.0, 100.0),   # weighted 2x: commercial VST3s (NDSP/Helix/etc.) heavily use 0..100
    (0.0, 10.0),
    (-12.0, 12.0),
    (-10.0, 10.0),
    (0.0, 1.0),
    (-48.0, 0.0),
    (-24.0, 24.0),
)


def _sample_iclr25_rand_ident(rng: random.Random, used: Set[str], min_len: int = 5, max_len: int = 13) -> str:
    """Faithful Hammer (ICLR 2025) random alphanumeric string generator: [A-Za-z][A-Za-z0-9]{L-1}.
    Search space > 10^17: zero prefix attractors (no Orbit_*), zero semantic word leakage.
    """
    for _ in range(256):
        L = rng.randint(min_len, max_len)
        cand = rng.choice(_ALPHA_FIRST) + "".join(rng.choice(_ALNUM_ALL) for _ in range(L - 1))
        if cand not in used:
            used.add(cand)
            return cand
    cand = f"x{len(used)}R{rng.randint(1000, 9999)}"
    used.add(cand)
    return cand


def _round_for_span(val: float, lo: float, hi: float) -> float:
    span = abs(hi - lo)
    if span >= 40.0:
        v = round(val, 1)
    elif span >= 5.0:
        v = round(val, 2)
    else:
        v = round(val, 3)
    return 0.0 if abs(v) < 1e-6 else v


def _affine_fwd(x: float, lo: float, hi: float, new_lo: float, new_hi: float, flip: bool) -> float:
    if hi <= lo:
        return x
    t = max(0.0, min(1.0, (float(x) - lo) / (hi - lo)))
    if flip:
        t = 1.0 - t
    return _round_for_span(new_lo + t * (new_hi - new_lo), new_lo, new_hi)


def _affine_inv(x_new: float, lo: float, hi: float, new_lo: float, new_hi: float, flip: bool) -> float:
    if new_hi <= new_lo or hi <= lo:
        return x_new
    t = max(0.0, min(1.0, (float(x_new) - new_lo) / (new_hi - new_lo)))
    if flip:
        t = 1.0 - t
    return _round_for_span(lo + t * (hi - lo), lo, hi)


def _sample_realistic_dev_alias(rng: random.Random, used: Set[str]) -> str:
    """Sample a realistic multi-format hardware identifier with ZERO `_A1` or `*Amp` bias."""
    for _ in range(128):
        roll = rng.random()
        b = rng.choice(_REALISTIC_TRAIN_BRANDS)
        m1 = rng.choice(_REALISTIC_TRAIN_MODELS)
        if roll < 0.42:
            # CamelCase 2-3 part commercial hardware style: e.g. KestrelTwin65, BorealOptoComp
            if rng.random() < 0.55:
                cand = f"{b}{m1}{rng.choice(_REALISTIC_TRAIN_NUMS)}"
            else:
                m2 = rng.choice(_REALISTIC_TRAIN_MODELS)
                while m2 == m1:
                    m2 = rng.choice(_REALISTIC_TRAIN_MODELS)
                cand = f"{b}{m1}{m2}"
        elif roll < 0.70:
            # Brand + ModelDigits: e.g. Jolt515, Frost800, Grove30
            cand = f"{b}{rng.choice(_REALISTIC_TRAIN_NUMS)}"
        elif roll < 0.88:
            # Brand + Single Hardware Word: e.g. BasaltDrive, LynxChorus, WrenPlate
            cand = f"{b}{m1}"
        else:
            # Compact alphanumeric rack code: e.g. KLX-900, BVR45
            code = rng.choice(_REALISTIC_TRAIN_CODES)
            num = rng.choice(_REALISTIC_TRAIN_NUMS)
            cand = f"{code}-{num}" if rng.random() < 0.5 else f"{code}{num}"
        if cand not in used and "amp" not in cand.lower():
            used.add(cand)
            return cand
    cand = f"KestrelUnit{len(used) + 101}"
    used.add(cand)
    return cand

# Real brand / hardware names that shouldn't be anonymized on Single-Turn prompts if explicitly requested by user
_EXPLICIT_BRAND_RE = re.compile(
    r"(marshall|plexi|jcm\s*800|vox|ac30|fender|twin\s*reverb|bassman|mesa|rectifier|"
    r"ampeg|svt|alembic|tube\s*screamer|ts9|ts808|big\s*muff|klon|centaur|rat|ds-?1|sd-?1|"
    r"ocd|ojd|space\s*echo|shredmaster|whammy|gx[a-z0-9]+|dragonfly|invada|zamcomp|abgate|"
    r"tapchorus|bollie|shiroverb|mverb|roomy|dm-[a-z]+)",
    re.I,
)


def prompt_mentions_real_brand(text: str) -> bool:
    """True if the user explicitly requested a specific named real hardware/plugin."""
    return bool(_EXPLICIT_BRAND_RE.search(text or ""))


class HammerAliasMap:
    """Per-episode bijective mapping between real Clean-121 names/knobs/scales and synthetic unseen aliases.

    Supports Hammer-v2 (`style='hammer_iclr25'`, faithful to ICLR 2025 arXiv:2410.04587):
      - Pure random alphanumeric strings `[A-Za-z][A-Za-z0-9]{4..13}` (zero prefix attractors / semantic leaks)
      - Intra-card knob order shuffling (`knob_order`)
      - Acoustic-equivalent linear affine reparameterization (`knob_affine`: randomized ranges, defaults, and 50% polarity flip)
    """

    def __init__(
        self,
        dev_to_alias: Dict[str, str],
        knob_to_alias: Optional[Dict[str, Dict[str, str]]] = None,
        mode: str = "real",
        knob_order: Optional[Dict[str, List[str]]] = None,
        knob_affine: Optional[Dict[str, Dict[str, Dict[str, Any]]]] = None,
    ):
        self.mode = mode  # "real" | "anon_dev" | "anon_full" | "affine_real"
        self.dev_to_alias: Dict[str, str] = dict(dev_to_alias)
        self.alias_to_dev: Dict[str, str] = {v: k for k, v in self.dev_to_alias.items()}
        self.knob_to_alias: Dict[str, Dict[str, str]] = {k: dict(v) for k, v in (knob_to_alias or {}).items()}
        self.alias_to_knob: Dict[str, Dict[str, str]] = {
            dev: {av: kv for kv, av in km.items()} for dev, km in self.knob_to_alias.items()
        }
        self.knob_order: Dict[str, List[str]] = {k: list(v) for k, v in (knob_order or {}).items()}
        # knob_affine[real_dev][real_knob] = {"lo": a, "hi": b, "new_lo": a', "new_hi": b', "flip": bool}
        self.knob_affine: Dict[str, Dict[str, Dict[str, Any]]] = {
            dev: {k: dict(spec) for k, spec in d.items()} for dev, d in (knob_affine or {}).items()
        }

    def to_worker_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "alias_to_dev": dict(self.alias_to_dev),
            "alias_to_knob": {d: dict(m) for d, m in self.alias_to_knob.items()},
            "knob_affine": {d: {k: dict(s) for k, s in m.items()} for d, m in self.knob_affine.items()},
        }

    def transform_val_fwd(self, real_dev: str, real_knob: str, val: Any) -> Any:
        spec = (self.knob_affine.get(real_dev) or {}).get(real_knob)
        if not spec or not isinstance(val, (int, float)):
            return val
        return _affine_fwd(float(val), spec["lo"], spec["hi"], spec["new_lo"], spec["new_hi"], bool(spec["flip"]))

    def transform_val_inv(self, real_dev: str, real_knob: str, val: Any) -> Any:
        spec = (self.knob_affine.get(real_dev) or {}).get(real_knob)
        if not spec or not isinstance(val, (int, float)):
            return val
        return _affine_inv(float(val), spec["lo"], spec["hi"], spec["new_lo"], spec["new_hi"], bool(spec["flip"]))

    @classmethod
    def sample(
        cls,
        card_names: Sequence[str],
        profiles_by_name: Dict[str, Dict[str, Any]],
        rng: random.Random,
        mode: str = "anon_dev",
        namespace: str = "train",
        style: str = "legacy",
        shuffle_knobs: bool = False,
        affine_prob: float = 0.0,
        flip_prob: float = 0.0,
    ) -> "HammerAliasMap":
        if mode == "real" and not shuffle_knobs and affine_prob <= 0.0 and flip_prob <= 0.0:
            return cls({nm: nm for nm in card_names}, {}, mode="real")

        prefs = _TRAIN_DEV_PREFIXES if namespace == "train" else _TEST_DEV_PREFIXES
        suffs = _TRAIN_DEV_SUFFIXES if namespace == "train" else _TEST_DEV_SUFFIXES
        if style == "realistic_v142" and namespace == "train":
            kpools = _REALISTIC_TRAIN_KNOB_POOLS
        else:
            kpools = _TRAIN_KNOB_POOLS if namespace == "train" else _TEST_KNOB_POOLS

        used_aliases: Set[str] = set()
        dev_map: Dict[str, str] = {}
        knob_maps: Dict[str, Dict[str, str]] = {}
        knob_orders: Dict[str, List[str]] = {}
        knob_affines: Dict[str, Dict[str, Dict[str, Any]]] = {}

        # Sort deterministically before sampling so RNG draws don't depend on card shuffle order
        for nm in sorted(set(card_names)):
            if mode in ("real", "affine_real"):
                dev_map[nm] = nm
            elif style == "hammer_iclr25":
                dev_map[nm] = _sample_iclr25_rand_ident(rng, used_aliases, min_len=6, max_len=13)
            elif style == "realistic_v142" and namespace == "train":
                dev_map[nm] = _sample_realistic_dev_alias(rng, used_aliases)
            else:
                for _ in range(64):
                    cand = f"{rng.choice(prefs)}_{rng.choice(suffs)}"
                    if cand not in used_aliases:
                        used_aliases.add(cand)
                        dev_map[nm] = cand
                        break
                else:
                    cand = f"{prefs[0]}_{len(used_aliases) + 100}"
                    used_aliases.add(cand)
                    dev_map[nm] = cand

            if nm in profiles_by_name:
                prof = profiles_by_name[nm]
                knobs = list(prof.get("knobs") or [])
                all_syms = [k["symbol"] for k in knobs]
                req_en = (prof.get("requires_enable") or {}).get("symbol")

                if mode == "anon_full":
                    km: Dict[str, str] = {}
                    if style == "hammer_iclr25":
                        used_k: Set[str] = set()
                        for sym in all_syms:
                            km[sym] = _sample_iclr25_rand_ident(rng, used_k, min_len=4, max_len=9)
                    else:
                        pool = list(rng.choice(kpools))
                        rng.shuffle(pool)
                        for idx, sym in enumerate(all_syms):
                            km[sym] = pool[idx] if idx < len(pool) else f"k_{idx + 1}"
                    knob_maps[nm] = km

                if shuffle_knobs or style == "hammer_iclr25":
                    ord_syms = list(all_syms)
                    rng.shuffle(ord_syms)
                    knob_orders[nm] = ord_syms

                if affine_prob > 0.0 or flip_prob > 0.0:
                    aff_dev: Dict[str, Dict[str, Any]] = {}
                    for k in knobs:
                        sym = k["symbol"]
                        ktype = str(k.get("type") or "")
                        if sym == req_en or ktype in ("toggle", "enum", "int_enum") or k.get("is_enum"):
                            continue
                        lo = float(k.get("min", 0.0))
                        hi = float(k.get("max", 1.0))
                        if hi <= lo + 1e-6:
                            continue
                        do_scale = rng.random() < affine_prob
                        # Only flip polarity on directional knobs so ↑ <-> ↓反 is acoustically meaningful!
                        has_dir = int(k.get("direction") or 0) != 0
                        do_flip = has_dir and (rng.random() < flip_prob)
                        if not do_scale and not do_flip:
                            continue
                        new_lo, new_hi = rng.choice(_AFFINE_TARGET_RANGES) if do_scale else (lo, hi)
                        aff_dev[sym] = {
                            "lo": lo,
                            "hi": hi,
                            "new_lo": float(new_lo),
                            "new_hi": float(new_hi),
                            "flip": bool(do_flip),
                        }
                    if aff_dev:
                        knob_affines[nm] = aff_dev

        return cls(dev_map, knob_maps, mode=mode, knob_order=knob_orders, knob_affine=knob_affines)

    def alias_board(self, board: Dict[str, Any]) -> Dict[str, Any]:
        """Rename plugins, knob keys (anon_full), AND apply affine value forward transform."""
        if self.mode == "real" and not self.knob_affine:
            return copy.deepcopy(board)
        b2 = copy.deepcopy(board)
        for blk in b2.get("blocks") or []:
            nm = str(blk.get("plugin", "")).strip()
            if nm in self.dev_to_alias:
                blk["plugin"] = self.dev_to_alias[nm]
                km = self.knob_to_alias.get(nm, {}) if self.mode == "anon_full" else {}
                ps = blk.get("params") or {}
                new_ps: Dict[str, Any] = {}
                for k, v in ps.items():
                    v_t = self.transform_val_fwd(nm, k, v)
                    new_ps[km.get(k, k)] = v_t
                blk["params"] = new_ps
        return b2

    def unalias_board(self, board: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Invert alias mapping AND inverse affine transform back to real Clean-121 LV2 values."""
        if board is None or (self.mode == "real" and not self.knob_affine):
            return copy.deepcopy(board)
        b2 = copy.deepcopy(board)
        a2d_lower = {k.lower(): v for k, v in self.alias_to_dev.items()}
        for blk in b2.get("blocks") or []:
            anm = str(blk.get("plugin", "")).strip()
            real_nm = self.alias_to_dev.get(anm) or a2d_lower.get(anm.lower())
            if real_nm:
                blk["plugin"] = real_nm
                akm = self.alias_to_knob.get(real_nm, {}) if self.mode == "anon_full" else {}
                akm_l = {k.lower(): v for k, v in akm.items()}
                ps = blk.get("params") or {}
                new_ps: Dict[str, Any] = {}
                for k, v in ps.items():
                    rk = akm.get(k, akm_l.get(k.lower(), k)) if akm else k
                    new_ps[rk] = self.transform_val_inv(real_nm, rk, v)
                blk["params"] = new_ps
        return b2

    def alias_dsl_text(self, dsl_text: str) -> str:
        """Rewrite plugin names, parameter symbols, and affine-transformed values inside SP-DSL."""
        if (self.mode == "real" and not self.knob_affine) or not dsl_text:
            return dsl_text
        out_lines: List[str] = []
        for line in dsl_text.splitlines():
            m = re.match(r"^(\s*)([A-Za-z0-9_\-]+)\((.*)\)(\s*)$", line)
            if m:
                indent, nm, body, trail = m.groups()
                if nm in self.dev_to_alias:
                    anm = self.dev_to_alias[nm]
                    km = self.knob_to_alias.get(nm, {}) if self.mode == "anon_full" else {}
                    if body.strip():
                        parts = []
                        for tok in body.split(","):
                            tok_s = tok.strip()
                            if "=" in tok_s:
                                k, v = tok_s.split("=", 1)
                                k_s = k.strip()
                                v_s = v.strip()
                                try:
                                    v_num = float(v_s)
                                    v_t = self.transform_val_fwd(nm, k_s, v_num)
                                    v_out = f"{v_t:g}" if isinstance(v_t, (int, float)) else str(v_t)
                                except Exception:
                                    v_out = v_s
                                parts.append(f"{km.get(k_s, k_s)}={v_out}")
                            elif tok_s:
                                parts.append(tok_s)
                        body = ", ".join(parts)
                    out_lines.append(f"{indent}{anm}({body}){trail}")
                    continue
            out_lines.append(line)
        return "\n".join(out_lines)

    def alias_cot_text(self, cot: str, involved_devs: Optional[Sequence[str]] = None) -> str:
        """Rewrite plugin names (and knob symbols in anon_full mode) cleanly inside Chinese/English CoT."""
        if self.mode == "real" or not cot:
            return cot
        txt = cot
        # 1) Replace knob symbols first (scoped to involved devices so common words aren't mangled)
        if self.mode == "anon_full":
            devs = list(involved_devs) if involved_devs else list(self.knob_to_alias.keys())
            # Collect unique real->alias knob replacements across involved devices; skip ambiguous collisions
            k_counts: Dict[str, Set[str]] = {}
            for d in devs:
                for rk, ak in self.knob_to_alias.get(d, {}).items():
                    k_counts.setdefault(rk, set()).add(ak)
            # First do device-adjacent replacements (handles collisions when two devices share e.g. VOLUME/gain!)
            for d in sorted(devs, key=len, reverse=True):
                km = self.knob_to_alias.get(d, {})
                if not km:
                    continue
                # Split by Chinese/English sentence boundaries and replace knobs inside sentences mentioning device d
                sents = re.split(r"([。；;！!\n])", txt)
                for si in range(0, len(sents), 2):
                    if d in sents[si]:
                        for rk in sorted(km.keys(), key=len, reverse=True):
                            if len(rk) < 2:
                                continue
                            sents[si] = re.sub(
                                rf"(?<![A-Za-z0-9_]){re.escape(rk)}(?![A-Za-z0-9_])",
                                km[rk],
                                sents[si],
                            )
                txt = "".join(sents)
            # Then replace remaining unambiguous knob symbols (length >= 3 to avoid short English words)
            for rk in sorted(k_counts.keys(), key=len, reverse=True):
                if len(k_counts[rk]) == 1 and len(rk) >= 3:
                    ak = next(iter(k_counts[rk]))
                    txt = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(rk)}(?![A-Za-z0-9_])", ak, txt)

        # 2) Replace all device names (longest-first to avoid prefix collisions like GxCab vs GxCabAC30)
        for real_nm in sorted(self.dev_to_alias.keys(), key=len, reverse=True):
            anm = self.dev_to_alias[real_nm]
            if real_nm == anm:
                continue
            txt = re.sub(rf"(?<![A-Za-z0-9_\-]){re.escape(real_nm)}(?![A-Za-z0-9_\-])", anm, txt)
        return txt

    def format_card_bank(self, rag, card_names: Sequence[str], include_l0: bool = True, max_knobs: int = 6) -> str:
        """Render the card bank with Hammer aliasing and L0 dropout applied."""
        from gear_rag import render_rag_card

        use_l0 = include_l0 if self.mode == "real" else False
        blocks = []
        for nm in card_names:
            if nm not in rag.by_name:
                continue
            al_nm = self.dev_to_alias.get(nm, nm) if self.mode != "real" else None
            p_al = self.knob_to_alias.get(nm) if self.mode == "anon_full" else None
            blocks.append(render_rag_card(rag.by_name[nm], include_l0=use_l0, alias=al_nm, param_alias=p_al, max_knobs=max_knobs))
        return "\n".join(blocks)

    def map_keep_symbols(self, board: Dict[str, Any], keep_symbols: Optional[Set[str]]) -> Optional[Set[str]]:
        if not keep_symbols or self.mode != "anon_full":
            return keep_symbols
        out: Set[str] = set()
        for blk in board.get("blocks") or []:
            nm = str(blk.get("plugin", "")).strip()
            km = self.knob_to_alias.get(nm, {})
            for s in keep_symbols:
                out.add(km.get(s, s))
        return out


_SLOT_SHORT_CN = {
    "amp": "箱头",
    "cab": "箱体",
    "drive": "失真/过载",
    "comp": "压缩",
    "gate": "噪声门",
    "eq_filter": "均衡/滤波",
    "mod_pitch": "调制/移调",
    "delay": "延迟",
    "reverb": "混响",
}


def build_card_lookup_anchor(
    tgt_board: Dict[str, Any],
    hmap: HammerAliasMap,
    profiles_by_name: Dict[str, Dict[str, Any]],
    prev_board: Optional[Dict[str, Any]] = None,
) -> str:
    """Build a crisp 1-line Card-Lookup Anchor prepended to `<think>` for Hammer unseen-gear copying."""
    if hmap.mode == "real" or not tgt_board or not tgt_board.get("blocks"):
        return ""

    def _alias_dev(nm: str) -> str:
        return hmap.dev_to_alias.get(nm, nm)

    def _alias_kn(dev: str, sym: str) -> str:
        if hmap.mode == "anon_full":
            return hmap.knob_to_alias.get(dev, {}).get(sym, sym)
        return sym

    if prev_board is None:
        parts: List[str] = []
        for blk in tgt_board.get("blocks") or []:
            rnm = str(blk.get("plugin", "")).strip()
            anm = _alias_dev(rnm)
            sl = _SLOT_SHORT_CN.get(str((profiles_by_name.get(rnm) or {}).get("slot", "")), "单块")
            ps = blk.get("params") or {}
            if ps:
                ks = ",".join(_alias_kn(rnm, k) for k in list(ps.keys())[:3])
                parts.append(f"{anm}[{sl}:{ks}]")
            else:
                parts.append(f"{anm}[{sl}]")
        return "【查卡锚定】按声学卡片从目录选定链条：" + " → ".join(parts) + "。"

    # Multi-turn edit anchor: explicitly list added/removed/edited aliased device(s) & target knobs
    prev_map = {str(b.get("plugin", "")).strip(): (b.get("params") or {}) for b in (prev_board.get("blocks") or [])}
    tgt_map = {str(b.get("plugin", "")).strip(): (b.get("params") or {}) for b in (tgt_board.get("blocks") or [])}
    added = [nm for nm in tgt_map if nm not in prev_map]
    removed = [nm for nm in prev_map if nm not in tgt_map]
    edited: List[str] = []
    for nm, ps in tgt_map.items():
        if nm in prev_map and ps != prev_map[nm]:
            ch_ks = [k for k in set(ps.keys()) | set(prev_map[nm].keys()) if ps.get(k) != prev_map[nm].get(k)]
            ks_str = ",".join(_alias_kn(nm, k) for k in sorted(ch_ks)[:4])
            edited.append(f"{_alias_dev(nm)}({ks_str})" if ks_str else _alias_dev(nm))
    ops: List[str] = []
    if added:
        ops.append("新增 " + "、".join(f"{_alias_dev(n)}[{_SLOT_SHORT_CN.get(str((profiles_by_name.get(n) or {}).get('slot','')), '单块')}]" for n in added))
    if removed:
        ops.append("移除 " + "、".join(_alias_dev(n) for n in removed))
    if edited:
        ops.append("调节 " + "、".join(edited))
    if not ops:
        return ""
    return "【查卡锚定】对照卡片确认目标：" + "；".join(ops) + "，其余单块与参数原样保持。"


def build_hammer_v2_grounded_cot(
    tgt_board_real: Dict[str, Any],
    hmap: HammerAliasMap,
    profiles_by_name: Dict[str, Dict[str, Any]],
    prev_board_real: Optional[Dict[str, Any]] = None,
) -> str:
    """Generate a 100% verbatim, contradiction-free Quote-Before-Compute `<think>` under Hammer-v2 + Affine Flip.

    Never leaks stale original names, stale LV2 ranges, or pre-flip direction words!
    Quotes each modified `<DevAlias>.<KnobAlias>` with its exact card `[lo..hi]` and `↑`/`↓反` marker
    before computing the target numerical value.
    """
    from dense_catalog_v12 import AX_SHORT  # local import to avoid cycle

    def _fmt_v(v: float) -> str:
        s = f"{float(v):.3f}".rstrip("0").rstrip(".")
        return "0" if s in ("", "-0") else s

    def _k_meta(real_dev: str, real_k: str) -> Tuple[str, float, float, float, int, str]:
        prof = profiles_by_name.get(real_dev) or {}
        ak = hmap.knob_to_alias.get(real_dev, {}).get(real_k, real_k) if hmap.mode == "anon_full" else real_k
        aff = (hmap.knob_affine.get(real_dev) or {}).get(real_k)
        kobj = next((x for x in (prof.get("knobs") or []) if x.get("symbol") == real_k), None)
        if kobj is None:
            return ak, 0.0, 1.0, 0.5, 0, ""
        raw_ax = kobj.get("axis_label") or ("电平" if kobj.get("only_level") else "")
        ax = AX_SHORT.get(raw_ax, raw_ax[:2])
        if aff and kobj.get("type") != "toggle":
            lo, hi = float(aff["new_lo"]), float(aff["new_hi"])
            df = float(hmap.transform_val_fwd(real_dev, real_k, float(kobj.get("default", 0.0))))
            dv = -int(kobj.get("direction") or 0) if aff["flip"] else int(kobj.get("direction") or 0)
        else:
            lo, hi = float(kobj.get("min", 0.0)), float(kobj.get("max", 1.0))
            df = float(kobj.get("default", 0.0))
            dv = int(kobj.get("direction") or 0)
        return ak, lo, hi, df, dv, ax

    def _disp_d(real_dev: str) -> str:
        return hmap.dev_to_alias.get(real_dev, real_dev) if hmap.mode not in ("real", "affine_real") else real_dev

    if prev_board_real is None:
        # Single-turn grounded CoT: quote each block's role + acoustic prose + exact transformed knobs
        steps: List[str] = []
        for blk in tgt_board_real.get("blocks") or []:
            rdev = str(blk.get("plugin", "")).strip()
            adev = _disp_d(rdev)
            prof = profiles_by_name.get(rdev) or {}
            sl = _SLOT_SHORT_CN.get(str(prof.get("slot", "")), "效果器")
            prose = (prof.get("l1_audio_prose") or "").strip()[:36]
            ps = blk.get("params") or {}
            k_descs: List[str] = []
            for rk, rv in list(ps.items())[:5]:
                if not isinstance(rv, (int, float)):
                    continue
                ak, lo, hi, df, dv, ax = _k_meta(rdev, rk)
                tv = float(hmap.transform_val_fwd(rdev, rk, float(rv)))
                dtok = "↑" if dv > 0 else ("↓反" if dv < 0 else "↕")
                if abs(tv - df) > 1e-4:
                    move = "调高" if tv > df else "调低"
                    k_descs.append(f"{ak}({ax}{dtok},[{_fmt_v(lo)}..{_fmt_v(hi)}])从默认{_fmt_v(df)}{move}至{_fmt_v(tv)}")
                else:
                    k_descs.append(f"{ak}设{_fmt_v(tv)}")
            head = f"选用{sl} {adev}" + (f"（{prose}）" if prose else "")
            if k_descs:
                steps.append(head + "，设置" + "、".join(k_descs) + "。")
            else:
                steps.append(head + "，保持默认参数。")
        return "<think>\n对照声学卡片与目录符号逐级搭建信号链：" + "".join(steps) + "\n</think>"

    # Multi-turn Quote-Before-Compute grounded CoT
    prev_map = {str(b.get("plugin", "")).strip(): (b.get("params") or {}) for b in (prev_board_real.get("blocks") or [])}
    tgt_map = {str(b.get("plugin", "")).strip(): (b.get("params") or {}) for b in (tgt_board_real.get("blocks") or [])}
    ops: List[str] = []
    for rdev in prev_map:
        if rdev not in tgt_map:
            ops.append(f"从信号链中移除 {_disp_d(rdev)}")
    for rdev, ps in tgt_map.items():
        adev = _disp_d(rdev)
        if rdev not in prev_map:
            sl = _SLOT_SHORT_CN.get(str((profiles_by_name.get(rdev) or {}).get("slot", "")), "单块")
            k_strs = []
            for rk, rv in list(ps.items())[:4]:
                if isinstance(rv, (int, float)):
                    ak, lo, hi, df, dv, ax = _k_meta(rdev, rk)
                    tv = float(hmap.transform_val_fwd(rdev, rk, float(rv)))
                    dtok = "↑" if dv > 0 else ("↓反" if dv < 0 else "↕")
                    k_strs.append(f"{ak}({ax}{dtok})={_fmt_v(tv)}")
            ops.append(f"新增{sl} {adev}" + (f"（{', '.join(k_strs)}）" if k_strs else ""))
        else:
            p_prev = prev_map[rdev]
            ch_descs = []
            for rk in sorted(set(ps.keys()) | set(p_prev.keys())):
                v1 = ps.get(rk)
                v0 = p_prev.get(rk)
                if v1 == v0:
                    continue
                ak, lo, hi, df, dv, ax = _k_meta(rdev, rk)
                t0 = float(hmap.transform_val_fwd(rdev, rk, float(v0))) if isinstance(v0, (int, float)) else df
                t1 = float(hmap.transform_val_fwd(rdev, rk, float(v1))) if isinstance(v1, (int, float)) else df
                if abs(t1 - t0) < 1e-4:
                    continue
                dtok = "↑" if dv > 0 else ("↓反" if dv < 0 else "↕")
                num_word = "调大" if t1 > t0 else "调小"
                pol_note = "（反向极性，数值减小增强/增大减弱）" if dv < 0 else ""
                ch_descs.append(f"查卡 {adev}.{ak} 为 {ax}{dtok}[{_fmt_v(lo)}..{_fmt_v(hi)}]{pol_note}，由 {_fmt_v(t0)} {num_word}至 {_fmt_v(t1)}")
            if ch_descs:
                ops.append("；".join(ch_descs))
    unt = [_disp_d(rdev) for rdev in tgt_map if rdev in prev_map and tgt_map[rdev] == prev_map[rdev]]
    tail = f"其余单块（{'、'.join(unt)}）及参数原样保持不变。" if unt else ""
    return "<think>\n按修改需求对照声学卡片逐旋钮核对极性与量程：" + "；".join(ops) + "。" + tail + "\n</think>"
