"""Acoustic Response Card v2.0 generator with Black-Box 2-Pass Active-Operating-Point Probing.

Usage:
  python card_gen.py --devices clean121 --workers 24 --out out/cards_v2
  python card_gen.py --devices InvadaCompMono,ZamComp,abGate,SchrammelOJD,GxCabAC30 --workers 4 --out out/cards_v2_smoke
  python card_gen.py --virtual out/virtual/virtual_devices.jsonl --workers 24 --out out/cards_v2_virtual

Outputs:
  <out>/raw/<slug>.json       Full Pass-1 + Pass-2 probe measurements
  <out>/cards.jsonl           Structured cards (with group percentiles, analogs, active operating points)
  <out>/profiles_psycho.jsonl Card-Psycho v2 structured profiles (L0/L1/L2/L3)
  <out>/text/<slug>.txt       Card-Psycho v2 Line-DSL rendering (real names, with L0)
  <out>/text_nol0/<slug>.txt  Card-Psycho v2 Line-DSL rendering (L0 dropped, pure L1+L2)
"""
import argparse
import json
import math
import os
import re
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from common import (
    BYPASS_LIKE_PORTS,
    OUT,
    Device,
    clean121_names,
    dump_jsonl,
    engine,
    load_jsonl,
    v5_uris,
)
from lexicon import FEATURES, display_value, feat_vec, percept_words

PROBE_VERSION = "arc-probe-v2.0"
CARD_DIR = OUT / "cards_v2"


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")[:80]


def _instrument_for(dev: Device) -> str:
    n = dev.name.lower()
    return "bass" if ("bass" in n or "svt" in n or "alembic" in n) else "guitar"


_PROBES: Dict[str, Any] = {}


def probes_for(inst: str):
    from probes import ProbeSet
    if inst not in _PROBES:
        _PROBES[inst] = ProbeSet(inst)
    return _PROBES[inst]


def make_device(spec: Dict[str, Any]) -> Device:
    if spec.get("type") == "virtual":
        from virtual_devices import VirtualDevice
        return VirtualDevice(spec["spec"])
    if spec.get("name"):
        return Device(spec["name"], canonical_name=spec["name"])
    return Device(spec["uri"])


def _is_flat_measure(m: Dict[str, Any]) -> bool:
    r = m["resp_db"]
    thd = m["thd_pct"]
    return (
        max(abs(x) for x in r) < 0.25
        and max(thd["-24"], thd["-12"]) < 0.15
        and m["tail_db"] < -55.0
        and abs(m["comp_slope"] - 1.0) < 0.03
        and abs(float(m.get("dyn_gr_db", 0.0))) < 0.5
        and float(m.get("am_depth_db", 0.0)) < 0.5
        and float(m.get("fm_cents", 0.0)) < 1.0
        and not m.get("gated", False)
    )


def _safe_measure_one(spec: Dict[str, Any], vp: Dict[str, float], timeout: int = 20):
    """Run one ProbeSet.measure call in an isolated subprocess so SIGFPE/SIGABRT never kill the pool."""
    import subprocess
    import sys
    import tempfile

    code = (
        "import json, sys\n"
        "sys.path.insert(0, '/data/local/guitar_oia_train/card_pipeline')\n"
        "from card_gen import make_device, probes_for, _instrument_for\n"
        "spec, vp, outp = json.loads(sys.argv[1]), json.loads(sys.argv[2]), sys.argv[3]\n"
        "dev = make_device(spec); ps = probes_for(_instrument_for(dev))\n"
        "m = ps.measure(dev, vp)\n"
        "open(outp, 'w').write(json.dumps(m))\n"
    )
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        outp = tf.name
    try:
        r = subprocess.run(
            [sys.executable, "-c", code, json.dumps(spec), json.dumps(vp), outp],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if r.returncode != 0:
            return None, f"rc={r.returncode}"
        return json.loads(Path(outp).read_text(encoding="utf-8")), None
    except subprocess.TimeoutExpired:
        return None, f"timeout>{timeout}s"
    finally:
        Path(outp).unlink(missing_ok=True)


def _silent(m: Dict[str, Any]) -> bool:
    return m["di"]["rms_db"] < -60.0


def _guard(rows, v_ref):
    """Near-silent settings make spectral/THD features meaningless: keep only their level."""
    for r in rows:
        if _silent(r["m"]):
            lv = r["v"]["level"]
            r["v"] = dict(v_ref)
            r["v"]["level"] = lv
            r["silent"] = True
    return rows


def _effects(k, v_ref) -> Dict[str, float]:
    if not k["rows"]:
        return {}
    rows = _guard([dict(r) for r in k["rows"]], v_ref)
    mags: Dict[str, float] = {}
    for f, (scale, *_r) in FEATURES.items():
        if f in ("echo_log", "dyn_release_log", "mod_rate_log", "tail_bright_db"):
            if f == "tail_bright_db":
                vals = [r["v"][f] for r in rows if r["m"].get("tail_bright_db") is not None and r["m"]["tail_db"] > -45.0]
            else:
                vals = [r["v"][f] for r in rows if r["v"][f] > 0]
            if len(vals) >= 2:
                mags[f] = (max(vals) - min(vals)) / scale
            elif len(vals) == 1 and v_ref[f] != 0 and f != "tail_bright_db":
                mags[f] = abs(vals[0] - v_ref[f]) / scale
            else:
                mags[f] = 0.0
            continue
        vals = [r["v"][f] for r in rows]
        span = max(vals) - min(vals)
        dev = max(abs(x - v_ref[f]) for x in vals)
        mags[f] = max(span, dev) / scale
    return mags


def _top_nonlevel_mag(mags: Dict[str, float]) -> float:
    return max((mg for k, mg in mags.items() if k != "level"), default=0.0)


def _sweep_knob(dev: Device, ps, spec, base: Dict[str, float], p: Dict[str, Any], safe_isolated: bool = False):
    vals = dev.sweep_values(p)
    rows = []
    unsafe = []
    for val in vals:
        vp = dict(base)
        vp[p["symbol"]] = val
        if safe_isolated:
            m, err = _safe_measure_one(spec, vp)
            if m is None:
                unsafe.append(round(val, 4))
                continue
        else:
            m = ps.measure(dev, vp)
        rows.append({"value": round(val, 4), "m": m, "v": feat_vec(m)})
    return rows, unsafe


def _clamp_p(p: Dict[str, Any], v: float) -> float:
    return float(max(float(p["min"]), min(float(p["max"]), v)))


def _active_val(p: Dict[str, Any], frac: float = 0.7) -> float:
    lo, hi = float(p["min"]), float(p["max"])
    if p.get("is_toggled"):
        return hi if float(p["default"]) <= (lo + hi) * 0.5 else lo
    if p.get("is_log") and lo > 0:
        return float(lo * (hi / lo) ** frac)
    return float(lo + frac * (hi - lo))


def _is_thresh_port(p: Dict[str, Any]) -> bool:
    s = p["symbol"].lower()
    n = p["name"].lower()
    return any(tok in s or tok in n for tok in ("thresh", "tresh", "thr"))


def _is_ratio_port(p: Dict[str, Any]) -> bool:
    s = p["symbol"].lower()
    n = p["name"].lower()
    return (s in ("ratio", "rat") or "ratio" in n) and float(p["max"]) >= 2.0


def _build_pass2_contexts(
    dev: Device,
    p_target: Dict[str, Any],
    active_base: Dict[str, float],
    master_bypass_syms: set,
) -> List[Tuple[Dict[str, float], str]]:
    """Purely generic, zero-plugin-name conditional operating point discovery for dead/masked knobs."""
    sym = p_target["symbol"]
    sl = sym.lower()
    nl = p_target["name"].lower()
    others = [q for q in dev.params if q["symbol"] != sym and q["symbol"] not in master_bypass_syms]
    by_lo = {q["symbol"].lower(): q for q in others}
    ctxs: List[Tuple[Dict[str, float], str]] = []

    def add_ctx(overrides: Dict[str, float], note: str):
        clean = {k: round(float(v), 4) for k, v in overrides.items() if k != sym and abs(float(v) - float(active_base.get(k, 0.0))) > 1e-5}
        if not clean:
            return
        if not any(c[0] == clean for c in ctxs):
            ctxs.append((clean, note))

    # --- Context 1: Dynamics (Compressor / Gate / SlowGear) operating point ---
    thr_ports = [q for q in others if _is_thresh_port(q)]
    rat_ports = [q for q in others if _is_ratio_port(q)]
    if thr_ports or rat_ports or _is_thresh_port(p_target) or _is_ratio_port(p_target):
        ov: Dict[str, float] = {}
        notes: List[str] = []
        for q in thr_ports:
            lo, hi = float(q["min"]), float(q["max"])
            if lo <= -18.0 and hi >= -6.0:
                ov[q["symbol"]] = _clamp_p(q, -22.0)
                notes.append(f"需{q['symbol']}低于信号电平")
            elif lo >= 0.0 and hi >= 5.0:
                ov[q["symbol"]] = _clamp_p(q, lo + 0.35 * (hi - lo))
                notes.append(f"需{q['symbol']}起效")
        for q in rat_ports:
            if float(active_base.get(q["symbol"], q["default"])) <= 2.5 or _is_thresh_port(p_target):
                ov[q["symbol"]] = _clamp_p(q, min(float(q["max"]), 6.0))
                notes.append(f"需{q['symbol']}>1")
        # For release/knee/slew/rms, ensure attack isn't overly slow
        if any(k in sl or k in nl for k in ("rel", "knee", "kn", "slew", "rms", "clip")):
            for q in others:
                if q["symbol"].lower() in ("attack", "att"):
                    ov[q["symbol"]] = _clamp_p(q, 0.005 if float(q["max"]) <= 1.0 else 5.0)
        # For gate hold/decay, ensure sibling hold/decay isn't blocking measurement within the 0.85s post window
        if sl == "decay" and "hold" in by_lo:
            ov[by_lo["hold"]["symbol"]] = _clamp_p(by_lo["hold"], 20.0)
        if sl == "hold" and "decay" in by_lo:
            ov[by_lo["decay"]["symbol"]] = _clamp_p(by_lo["decay"], 40.0)
        if ov:
            add_ctx(ov, "且".join(notes[:2]))

    # --- Context 2: Exact Sibling Partner (EQ band / Filter switch / Amp sub-FX / Delay link) ---
    ov_p: Dict[str, float] = {}
    p_notes: List[str] = []

    # 2a) Highpass / Lowpass filter frequency & resonance/Q partners
    if re.match(r"^(hp|highpass|high_?pass|high_|hi_)", sl) or "highpass" in nl or "high cut" in nl or "low cut" in nl:
        for cand in ("highpass", "high_on", "low_on", "hp", "hp_on"):
            if cand in by_lo and float(active_base.get(by_lo[cand]["symbol"], 0.0)) < 0.5:
                q = by_lo[cand]
                if (sl.startswith("low") and cand == "low_on") or (sl.startswith(("hp", "high")) and cand in ("highpass", "high_on", "hp", "hp_on")):
                    ov_p[q["symbol"]] = float(q["max"])
                    p_notes.append(f"需{q['symbol']}=1")
        if any(k in sl for k in ("q", "res", "bw")):
            for q in others:
                ql = q["symbol"].lower()
                if (sl.startswith("hp") and ql == "hpfreq") or (sl.startswith("highpass") and ql == "highpass_freq") or (sl.startswith("high_") and ql == "high_f"):
                    ov_p[q["symbol"]] = _clamp_p(q, 1200.0)
                    p_notes.append(f"需{q['symbol']}在有效频段")
    if re.match(r"^(lp|lowpass|low_?pass|low_)", sl) or "lowpass" in nl:
        for cand in ("lowpass", "low_on", "lp", "lp_on"):
            if cand in by_lo and float(active_base.get(by_lo[cand]["symbol"], 0.0)) < 0.5:
                q = by_lo[cand]
                if (sl.startswith(("lp", "lowpass")) and cand in ("lowpass", "lp", "lp_on")) or (sl.startswith("low_") and cand == "low_on"):
                    ov_p[q["symbol"]] = float(q["max"])
                    p_notes.append(f"需{q['symbol']}=1")
        if any(k in sl for k in ("q", "res", "bw")):
            for q in others:
                ql = q["symbol"].lower()
                if (sl.startswith("lp") and ql == "lpfreq") or (sl.startswith("lowpass") and ql == "lowpass_freq") or (sl.startswith("low_") and ql == "low_f"):
                    ov_p[q["symbol"]] = _clamp_p(q, 2000.0 if "lp" in sl or "lowpass" in sl else 400.0)
                    p_notes.append(f"需{q['symbol']}在有效频段")

    # 2b) Parametric EQ band frequency/Q/BW -> activate corresponding gain/boost (+9 dB) & section enable
    m_band = re.match(r"^(?:freq|f|q|bw|bandwidth)_?([1-4]|ls|hs|l|h)$", sl) or re.match(r"^(ls|hs)(?:freq|q|bw)$", sl)
    if m_band:
        b = m_band.group(1)
        gain_cands = [f"gain{b}", f"boost{b}", f"{b}gain", f"{b}_gain", f"f{b}_gain"]
        sec_cands = [f"sec{b}", f"{b}sec", f"sec_{b}"]
        for sc in sec_cands:
            if sc in by_lo and float(active_base.get(by_lo[sc]["symbol"], 1.0)) < 0.5:
                ov_p[by_lo[sc]["symbol"]] = float(by_lo[sc]["max"])
        for gc in gain_cands:
            if gc in by_lo:
                q = by_lo[gc]
                ov_p[q["symbol"]] = _clamp_p(q, 9.0 if float(q["max"]) >= 6.0 else _active_val(q, 0.85))
                p_notes.append(f"需{q['symbol']}≠0")
                break
        # If probing bandwidth/Q, ensure center frequency isn't at an extreme
        if sl.startswith(("q", "bw")) or sl.endswith("q"):
            for fc in (f"freq{b}", f"f{b}", f"{b}freq"):
                if fc in by_lo:
                    qf = by_lo[fc]
                    ov_p[qf["symbol"]] = _clamp_p(qf, float(qf["default"]))
    # Midfreq -> middle; locomp -> logain; boost_freq -> low_boost
    if "midfreq" in sl and "middle" in by_lo:
        q = by_lo["middle"]
        ov_p[q["symbol"]] = _clamp_p(q, _active_val(q, 0.95))
        p_notes.append(f"需{q['symbol']}偏离中位")
    if sl == "locomp" and "logain" in by_lo:
        q = by_lo["logain"]
        ov_p[q["symbol"]] = float(q["max"])
        p_notes.append(f"需{q['symbol']}>0")
    if sl == "boost_freq" and "low_boost" in by_lo:
        q = by_lo["low_boost"]
        ov_p[q["symbol"]] = float(q["max"])
        p_notes.append(f"需{q['symbol']}>0")

    # 2c) Delay / Reverb / Mod sub-module switches & links
    if "reverb" in sl and "reverb" in by_lo and sl != "reverb":
        q = by_lo["reverb"]
        ov_p[q["symbol"]] = _active_val(q, 0.8) if not q.get("is_toggled") else float(q["max"])
        p_notes.append(f"需{q['symbol']}开启")
    if sl == "decay" and "reverb" in by_lo and float(active_base.get(by_lo["reverb"]["symbol"], 0.0)) < 1.0:
        q = by_lo["reverb"]
        ov_p[q["symbol"]] = _active_val(q, 0.8)
        p_notes.append(f"需{q['symbol']}>0")
    if sl in ("speed", "depth", "sinewave", "vibe") and any(k in by_lo for k in ("vibe", "intensity")):
        if "vibe" in by_lo and float(active_base.get(by_lo["vibe"]["symbol"], 0.0)) < 0.2:
            q = by_lo["vibe"]
            ov_p[q["symbol"]] = float(q["max"]) if q.get("is_toggled") or q.get("is_integer") else _active_val(q, 0.8)
            p_notes.append(f"需{q['symbol']}开启")
        if "intensity" in by_lo and float(active_base.get(by_lo["intensity"]["symbol"], 0.0)) < 0.2:
            q = by_lo["intensity"]
            ov_p[q["symbol"]] = _active_val(q, 0.7)
            p_notes.append(f"需{q['symbol']}>0")
    if sl == "mrbselect" and "mrb" in by_lo:
        ov_p[by_lo["mrb"]["symbol"]] = float(by_lo["mrb"]["max"])
        p_notes.append("需MRB=1")
    if sl == "time_right" and "time_link" in by_lo:
        ov_p[by_lo["time_link"]["symbol"]] = float(by_lo["time_link"]["min"])
        p_notes.append("需time_link=0")
    if sl == "tempo_user" and "tempo_mode" in by_lo:
        ov_p[by_lo["tempo_mode"]["symbol"]] = 1.0
        p_notes.append("需tempo_mode=1")
    if sl == "lfocycle" and "lfodepth" in by_lo:
        ov_p[by_lo["lfodepth"]["symbol"]] = _active_val(by_lo["lfodepth"], 0.75)
        p_notes.append("需LFOdepth>0")
    if sl == "xover" and "rt_low" in by_lo and "rt_mid" in by_lo:
        ov_p[by_lo["rt_low"]["symbol"]] = _active_val(by_lo["rt_low"], 0.8)
        ov_p[by_lo["rt_mid"]["symbol"]] = _active_val(by_lo["rt_mid"], 0.05)
        p_notes.append("rt_low≠rt_mid时实测")
    if sl in ("interval_2", "gain2") and "mode" in by_lo:
        ov_p[by_lo["mode"]["symbol"]] = float(by_lo["mode"]["max"])
        p_notes.append("需多声部Mode")
    if sl == "speed" and "depth" in by_lo:
        q = by_lo["depth"]
        if abs(float(active_base.get(q["symbol"], q["default"]))) < 0.25 * (float(q["max"]) - float(q["min"])):
            ov_p[q["symbol"]] = _active_val(q, 0.85)
            p_notes.append(f"需{q['symbol']}加大")
    if sl in ("crossmode", "swapoutputs") and "ldelay" in by_lo and "rhaasdelay" in by_lo:
        ov_p[by_lo["ldelay"]["symbol"]] = 180.0
        ov_p[by_lo["rhaasdelay"]["symbol"]] = 420.0
        p_notes.append("左右延迟不同时实测")

    # Ensure wet signal is audible when testing delay/reverb sub-filters
    if ov_p and any(k in by_lo for k in ("mix", "out_mix", "wet_level", "early_level", "late_level")):
        for wk in ("mix", "out_mix", "wet_level"):
            if wk in by_lo:
                q = by_lo[wk]
                ov_p.setdefault(q["symbol"], _active_val(q, 0.75))
        if "dry_level" in by_lo and any(k in sl for k in ("damp", "cut", "boost", "width", "spin", "wander", "low_", "high_")):
            ov_p.setdefault(by_lo["dry_level"]["symbol"], float(by_lo["dry_level"]["min"]))
        if "early_level" in by_lo and "late_level" in by_lo:
            ov_p.setdefault(by_lo["late_level"]["symbol"], _active_val(by_lo["late_level"], 0.8))
        elif "early_level" in by_lo:
            ov_p.setdefault(by_lo["early_level"]["symbol"], _active_val(by_lo["early_level"], 0.8))

    if ov_p:
        add_ctx(ov_p, "，".join(dict.fromkeys(p_notes)) or "激活态实测")

    # --- Context 3: Global Wet / Tail / Modulation Active Point (Reverbs, Choruses, Phasers) ---
    ov_wm: Dict[str, float] = {}
    wm_notes: List[str] = []
    # Activate wet/mix & suppress dry if probing tail tone/width/mod
    is_tail_detail = any(k in sl for k in ("damp", "width", "spin", "wander", "cut", "boost", "absorb", "tilt", "stereo", "diffuse", "xover", "tone", "bandwidth", "density"))
    for q in others:
        ql = q["symbol"].lower()
        lo, hi = float(q["min"]), float(q["max"])
        df = float(active_base.get(q["symbol"], q["default"]))
        if ql in ("out_mix", "mix", "wet_level", "wetlevel"):
            if df <= lo + 0.55 * (hi - lo) or (lo < 0 and abs(df) < 0.1):
                ov_wm[q["symbol"]] = 0.7 * hi if lo < 0 else _active_val(q, 0.85 if is_tail_detail else 0.7)
                wm_notes.append("高湿态")
        elif ql in ("early_level", "late_level") and is_tail_detail:
            ov_wm[q["symbol"]] = _active_val(q, 0.85)
            wm_notes.append("高湿态")
        elif ql == "dry_level" and is_tail_detail:
            ov_wm[q["symbol"]] = lo
        elif ql == "decay" and is_tail_detail and df < lo + 0.25 * (hi - lo):
            ov_wm[q["symbol"]] = _active_val(q, 0.4)
        elif ql in ("mod_amp_1", "mod_amp_2", "mod_gain", "lfodepth"):
            if df <= lo + 0.1 * (hi - lo):
                # For mod_freq_2 only activate mod_amp_2; for mod_freq_1 activate mod_amp_1
                if ("_2" in sl and "_1" in ql) or ("_1" in sl and "_2" in ql):
                    continue
                ov_wm[q["symbol"]] = _active_val(q, 0.5)
                wm_notes.append(f"需{q['symbol']}>0")
        elif ql == "delay" and df <= lo + 1e-4 and any(k in by_lo or k == sl for k in ("mod_amp_1", "mod_freq_1")):
            ov_wm[q["symbol"]] = _clamp_p(q, min(hi, 10.0))
        elif ql in ("mod_freq_1", "lfo_freq") and df <= lo + 0.05 * (hi - lo):
            ov_wm[q["symbol"]] = _clamp_p(q, 1.5)
        elif ql == "sections" and df <= 2.0:
            ov_wm[q["symbol"]] = _clamp_p(q, 6.0)
        elif ql == "fb_gain" and abs(df) < 0.05:
            ov_wm[q["symbol"]] = _clamp_p(q, 0.45)

    if ov_wm:
        add_ctx(ov_wm, "，".join(dict.fromkeys(wm_notes[:2])) or "高湿/调制激活态实测")

    return ctxs


def _needs_pass2(dev: Device, p: Dict[str, Any], mags: Dict[str, float], active_base: Dict[str, float], is_flat_def: bool) -> bool:
    sl = p["symbol"].lower()
    top_nl = _top_nonlevel_mag(mags)
    top_all = max(mags.values(), default=0.0)
    if top_all < 1.1:
        return True
    # Always probe compressor threshold with active ratio>1 when default ratio<=1.5 (e.g. InvadaCompMono!)
    if _is_thresh_port(p):
        for q in dev.params:
            if q["symbol"] != p["symbol"] and _is_ratio_port(q) and float(active_base.get(q["symbol"], q["default"])) <= 1.5:
                return True
    # Only-level or very weak non-level effect on dynamics/EQ/tail/mod knobs
    if top_nl < 1.2 and (
        is_flat_def
        or _is_thresh_port(p)
        or _is_ratio_port(p)
        or any(k in sl for k in ("damp", "width", "spin", "wander", "cut", "boost", "freq", "bw", "q", "res", "speed", "rate", "lfo", "xover", "stereo", "decay", "hold", "attack", "att", "rel", "knee", "kn", "slew", "rms", "range"))
    ):
        return True
    return False


def measure_device(spec: Dict[str, Any], safe_isolated: bool = False) -> Dict[str, Any]:
    t0 = time.time()
    dev = make_device(spec)
    ps = probes_for(_instrument_for(dev))
    base_def = dev.defaults()

    def _run_m(vp: Dict[str, float]):
        if safe_isolated:
            m, err = _safe_measure_one(spec, vp)
            if m is None:
                raise RuntimeError(f"render failed: {err}")
            return m
        return ps.measure(dev, vp)

    # --- Pass 0: Default state & empirical master bypass / default-disabled detection ---
    m_def = _run_m(base_def)
    is_flat_def = _is_flat_measure(m_def)
    active_base = dict(base_def)
    requires_enable = None
    master_bypass_syms: set = set()

    for p in dev.params:
        sl = p["symbol"].lower()
        if sl not in BYPASS_LIKE_PORTS:
            continue
        lo, hi = float(p["min"]), float(p["max"])
        df = float(base_def[p["symbol"]])
        opp = hi if df <= (lo + hi) * 0.5 else lo
        vp_test = dict(base_def)
        vp_test[p["symbol"]] = opp
        try:
            m_flip = _run_m(vp_test)
        except Exception:
            continue
        flip_flat = _is_flat_measure(m_flip)
        if is_flat_def and not flip_flat:
            # Device is BYPASSED by default! (e.g., SchrammelOJD lv2_enabled=0 -> 1)
            requires_enable = {"symbol": p["symbol"], "default_value": round(df, 4), "active_value": round(opp, 4)}
            active_base[p["symbol"]] = opp
            m_def = m_flip
            is_flat_def = False
        elif (not is_flat_def and flip_flat) or (
            is_flat_def
            and flip_flat
            and ((sl == "bypass" and df <= (lo + hi) * 0.5) or (sl != "bypass" and df >= (lo + hi) * 0.5))
        ):
            # Standard default-ON master bypass switch -> hide from sound-shaping knobs
            master_bypass_syms.add(p["symbol"])

    v_def = feat_vec(m_def)

    # --- Pass 1: Single-knob sweep around active_base ---
    knobs = []
    pass2_upgraded = 0
    for p in dev.params:
        if p["symbol"] in master_bypass_syms:
            continue
        rows, unsafe = _sweep_knob(dev, ps, spec, active_base, p, safe_isolated=safe_isolated)
        mags1 = _effects({"rows": rows}, v_def) if rows else {}
        entry: Dict[str, Any] = {
            "param": p,
            "rows": [{"value": r["value"], "m": r["m"]} for r in rows],
            "probe_pass": 1,
        }
        if unsafe:
            entry["unsafe_values"] = unsafe

        # --- Pass 2: Conditional Active-Operating-Point Probing for dead/masked knobs ---
        if not safe_isolated and _needs_pass2(dev, p, mags1, active_base, is_flat_def):
            ctxs = _build_pass2_contexts(dev, p, active_base, master_bypass_syms)
            best_score = _top_nonlevel_mag(mags1)
            best_pack = None
            for ov, note in ctxs:
                ctx_base = dict(active_base)
                ctx_base.update(ov)
                try:
                    m_ctx = ps.measure(dev, ctx_base)
                    v_ctx = feat_vec(m_ctx)
                    rows2, unsafe2 = _sweep_knob(dev, ps, spec, ctx_base, p, safe_isolated=False)
                except Exception:
                    continue
                if not rows2:
                    continue
                mags2 = _effects({"rows": rows2}, v_ctx)
                sc2 = _top_nonlevel_mag(mags2)
                # Accept Pass-2 if it clearly unlocks a psychoacoustic response (>=1.0 JND and >1.35x Pass-1)
                if sc2 >= 1.0 and sc2 > max(best_score * 1.35, best_score + 0.5):
                    best_score = sc2
                    best_pack = (rows2, unsafe2, ov, note, m_ctx, v_ctx)
            if best_pack is not None:
                rows2, unsafe2, ov, note, m_ctx, v_ctx = best_pack
                entry["rows"] = [{"value": r["value"], "m": r["m"]} for r in rows2]
                entry["probe_pass"] = 2
                entry["probe_context"] = ov
                entry["cond_note"] = note
                entry["ctx_ref"] = {"m": m_ctx, "v": v_ctx}
                if unsafe2:
                    entry["unsafe_values"] = unsafe2
                pass2_upgraded += 1

        knobs.append(entry)

    # --- Interaction probe: EQ-like knobs under low/high drive ---
    inter = {}
    eff = {
        k["param"]["symbol"]: _effects(
            {"rows": [{"value": r["value"], "m": r["m"], "v": feat_vec(r["m"])} for r in k["rows"]]},
            (k.get("ctx_ref") or {"v": v_def})["v"],
        )
        for k in knobs
        if k["rows"]
    }
    if max(m_def["thd_pct"]["-24"], m_def["thd_pct"]["-12"]) > 2.0 and not safe_isolated:
        cand = [(s, e.get("thd_db", 0)) for s, e in eff.items()]
        drive_sym, drive_mag = max(cand, key=lambda x: x[1]) if cand else (None, 0)
        if drive_sym and drive_mag >= 1.5:
            dp = dev.param(drive_sym)
            lo_v = dp["min"] + 0.15 * (dp["max"] - dp["min"])
            hi_v = dp["min"] + 0.9 * (dp["max"] - dp["min"])
            for s, e in eff.items():
                if s == drive_sym or not e:
                    continue
                top = max(e, key=e.get)
                if not top.startswith("shape_"):
                    continue
                p = dev.param(s)
                spans = []
                for dv in (lo_v, hi_v):
                    vv = []
                    for pos in (p["min"], p["max"]):
                        vp = dict(active_base)
                        vp[drive_sym] = dv
                        vp[s] = pos
                        vv.append(feat_vec(ps.measure(dev, vp))[top])
                    spans.append(abs(vv[1] - vv[0]))
                if spans[0] > 0.5:
                    inter[s] = {
                        "drive_knob": drive_sym,
                        "feature": top,
                        "span_low_drive": round(spans[0], 2),
                        "span_high_drive": round(spans[1], 2),
                        "ratio": round(spans[1] / (spans[0] + 1e-9), 2),
                    }

    return {
        "spec": spec,
        "device_id": dev.device_id,
        "base_uri": dev.base_uri,
        "name": dev.name,
        "legacy_name": dev.legacy_name,
        "group": dev.group,
        "preset_role": dev.preset_role,
        "l0_desc": dev.l0_desc,
        "core_knobs": dev.core_knobs,
        "fixed_params": dev.fixed_params,
        "io": {"in": dev.n_in, "out": dev.n_out},
        "params": [p for p in dev.params if p["symbol"] not in master_bypass_syms],
        "master_bypass_ports": sorted(master_bypass_syms),
        "requires_enable": requires_enable,
        "default": {"m": m_def, "v": v_def},
        "knobs": knobs,
        "pass2_upgraded": pass2_upgraded,
        "interaction": inter,
        "probe_version": PROBE_VERSION,
        "elapsed_s": round(time.time() - t0, 1),
    }


def build_card(raw: Dict[str, Any]) -> Dict[str, Any]:
    m_def, v_def = raw["default"]["m"], raw["default"]["v"]
    knobs = []
    for k in raw["knobs"]:
        p = k["param"]
        v_ref = (k.get("ctx_ref") or {"v": v_def})["v"]
        rows = [{"value": r["value"], "m": r["m"], "v": feat_vec(r["m"])} for r in k["rows"]]
        mags = _effects({"rows": rows}, v_ref)
        ranked = sorted(((f, mg) for f, mg in mags.items() if mg >= 1.0), key=lambda x: -x[1])
        effects = []
        for f, mg in ranked[:3]:
            vals = [None if (r.get("silent") and f != "level") else display_value(f, r["m"], r["v"], v_ref) for r in rows]
            lo_i, hi_i = 0, len(rows) - 1
            sign = int(np.sign(rows[hi_i]["v"][f] - rows[lo_i]["v"][f]))
            effects.append({
                "feature": f,
                "label": FEATURES[f][1],
                "unit": FEATURES[f][2],
                "mode": FEATURES[f][3],
                "values": vals,
                "magnitude": round(mg, 2),
                "direction": sign,
                "percept": percept_words(f, sign) if sign else None,
            })
        only_level = bool(effects) and effects[0]["feature"] == "level" and all(e["magnitude"] < 1.5 for e in effects[1:])
        kn = {
            "symbol": p["symbol"],
            "name": p["name"],
            "min": p["min"],
            "max": p["max"],
            "default": p["default"],
            "type": "toggle" if p.get("is_toggled") else ("int" if p.get("is_integer") else ("log" if p.get("is_log") else "lin")),
            "positions": [r["value"] for r in rows],
            "audible": bool(effects),
            "only_level": only_level,
            "effects": effects,
            "interaction": raw["interaction"].get(p["symbol"]),
            "probe_pass": k.get("probe_pass", 1),
            "cond_note": k.get("cond_note"),
            "probe_context": k.get("probe_context"),
        }
        if k.get("unsafe_values"):
            kn["unsafe_values"] = k["unsafe_values"]
        knobs.append(kn)

    r = m_def["resp_db"]
    thd = m_def["thd_pct"]
    is_flat = _is_flat_measure(m_def)
    static = {
        "nonlinear": max(thd["-24"], thd["-12"]) > 2.0,
        "thd_m24_pct": thd["-24"],
        "thd_m12_pct": thd["-12"],
        "thd_curve_pct": {lv: thd[lv] for lv in ("-36", "-24", "-12")},
        "gain_curve_db": {lv: m_def["gain_db"][lv] for lv in ("-36", "-24", "-12")},
        "even_odd": m_def["even_odd"],
        "hf_rolloff_db": round(r[7] - r[4], 1),
        "hf_rolloff_steep": bool(r[7] - r[4] < -18.0),
        "builtin_cab_like": bool(raw["group"] == "amp_cab_sim" and raw.get("preset_role") != "cab_sim" and r[7] - r[4] < -20.0),
        "no_effect_default": bool(is_flat),
        "requires_enable": raw.get("requires_enable"),
        "gated": m_def["gated"],
        "comp_slope": m_def["comp_slope"],
        "dyn_gr_db": float(m_def.get("dyn_gr_db", 0.0)),
        "tail_db": m_def["tail_db"],
        "has_tail": bool(m_def["tail_db"] > -35 or (m_def["rt60_s"] or 0) > 0.4),
        "rt60_s": m_def["rt60_s"],
        "echo_ms": m_def["echo_ms"] if (m_def.get("echo_ms") and m_def["echo_ms"] > 80.0 and m_def.get("echo_strength", 0.0) > 0.45 and m_def["tail_db"] > -40.0) else None,
        "modulation": bool(m_def["am_depth_db"] > 1.5 or m_def["fm_cents"] > 4),
        "width": max(float(m_def["width"]), float(m_def.get("tail_width", 0.0)), float(m_def["di"].get("stereo_width", 0.0))),
        "centroid_hz": m_def["di"]["centroid_hz"],
        "di_level_db": m_def["di"]["rms_db"],
    }
    return {
        "card_version": "arc-v2.0",
        "probe_version": raw["probe_version"],
        "device_id": raw["device_id"],
        "base_uri": raw.get("base_uri", raw["device_id"]),
        "name": raw["name"],
        "legacy_name": raw.get("legacy_name", raw["name"]),
        "group": raw["group"],
        "preset_role": raw.get("preset_role", ""),
        "l0_desc": raw.get("l0_desc", ""),
        "core_knobs": raw.get("core_knobs") or [],
        "fixed_params": raw.get("fixed_params") or {},
        "master_bypass_ports": raw.get("master_bypass_ports") or [],
        "io": raw["io"],
        "static": static,
        "default_shape_db": {str(fc): round(v_def[f"shape_{fc}"], 1) for fc in (63, 125, 250, 500, 1000, 2000, 4000, 8000)},
        "knobs": knobs,
        "fingerprint": v_def,
        "spec": raw["spec"],
    }


def library_pass(cards: List[Dict[str, Any]]):
    """Percentiles within group + nearest analog devices (fingerprint distance)."""
    keys = ["shape_125", "shape_250", "shape_1000", "shape_2000", "shape_4000", "shape_8000", "thd_db", "comp_slope", "tail_db", "width", "centroid_log", "crest_db"]
    X = np.array([[c["fingerprint"][k] for k in keys] for c in cards], dtype=float)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    groups = [c["group"] for c in cards]
    for i, c in enumerate(cards):
        same = [j for j in range(len(cards)) if groups[j] == groups[i]]
        pct = {}
        for kk, lab in [("centroid_log", "亮度"), ("thd_db", "失真度"), ("shape_125", "低频量"), ("shape_2000", "中频咬劲"), ("tail_db", "尾音量"), ("width", "宽度")]:
            col = keys.index(kk)
            vals = np.array([X[j, col] for j in same])
            pct[lab] = int(round(100 * float(np.mean(vals <= X[i, col]))))
        c["percentile_in_group"] = pct
        d = [
            (float(np.linalg.norm(Z[i] - Z[j]) / math.sqrt(len(keys))), cards[j]["name"])
            for j in same
            if j != i and cards[j]["spec"].get("type") != "virtual"
        ]
        c["analogs"] = [{"name": n, "dist": round(dd, 2)} for dd, n in sorted(d)[:2]]


def _worker(spec):
    try:
        return measure_device(spec)
    except Exception as e:
        return {"spec": spec, "error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-800:]}


def _worker_safe(spec):
    try:
        return measure_device(spec, safe_isolated=True)
    except Exception as e:
        return {"spec": spec, "error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-800:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--devices", default="clean121")
    ap.add_argument("--virtual", default="")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default=str(CARD_DIR))
    ap.add_argument("--resume", action="store_true", help="reuse existing raw/<slug>.json measurements")
    ap.add_argument("--rebuild-only", action="store_true", help="rebuild cards.jsonl + Card-Psycho v2 from raw/*.json")
    ap.add_argument("--safe-isolated", action="store_true", help="run each knob measurement in a subprocess (for crashy plugins)")
    ap.add_argument("--timeout", type=int, default=420, help="per-device seconds")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "text").mkdir(parents=True, exist_ok=True)
    (out / "text_compact").mkdir(parents=True, exist_ok=True)
    (out / "text_nol0").mkdir(parents=True, exist_ok=True)

    specs: List[Dict[str, Any]] = []
    if args.virtual:
        specs = [{"type": "virtual", "spec": v} for v in load_jsonl(Path(args.virtual))]
    elif args.devices == "clean121":
        specs = [{"type": "real", "name": nm} for nm in clean121_names()]
    elif args.devices == "v5":
        specs = [{"type": "real", "uri": u} for u in v5_uris()]
    else:
        specs = [{"type": "real", "name": n.strip()} for n in args.devices.split(",") if n.strip()]

    t0 = time.time()
    raws, errs = [], []

    def key_of(sp):
        if sp["type"] == "virtual":
            return slug(sp["spec"]["vid"])
        if sp.get("name"):
            return slug(sp["name"])
        return slug(engine().resolve(sp["uri"])["name"])

    todo = []
    if args.rebuild_only:
        for rp in sorted((out / "raw").glob("*.json")):
            raws.append(json.loads(rp.read_text(encoding="utf-8")))
    else:
        for sp in specs:
            rp = out / "raw" / f"{key_of(sp)}.json"
            if args.resume and rp.exists():
                raws.append(json.loads(rp.read_text(encoding="utf-8")))
            else:
                todo.append(sp)

    print(f"[card_gen v2] resumed={len(raws)} measuring={len(todo)} out={out}", flush=True)
    if todo:
        if args.safe_isolated:
            for i, sp in enumerate(todo):
                r = _worker_safe(sp)
                if "error" in r:
                    errs.append(r)
                    print("ERR", r["spec"], r["error"], flush=True)
                    continue
                raws.append(r)
                (out / "raw" / f"{key_of(sp)}.json").write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
                print(f"[{i+1}/{len(todo)}] {r['name']} {r['elapsed_s']}s p2={r.get('pass2_upgraded',0)} (safe)", flush=True)
        else:
            import multiprocessing as mp
            pool = mp.get_context("spawn").Pool(args.workers)
            jobs = [(sp, pool.apply_async(_worker, (sp,))) for sp in todo]
            for i, (sp, j) in enumerate(jobs):
                try:
                    r = j.get(timeout=args.timeout)
                except mp.TimeoutError:
                    r = {"spec": sp, "error": f"timeout>{args.timeout}s (plugin hang?)"}
                if "error" in r:
                    errs.append(r)
                    print("ERR", r["spec"], r["error"], flush=True)
                    continue
                raws.append(r)
                (out / "raw" / f"{key_of(sp)}.json").write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
                print(f"[{i+1}/{len(todo)}] {r['name']} {r['elapsed_s']}s p2={r.get('pass2_upgraded',0)}", flush=True)
            pool.terminate()

    raw_by_id = {r["device_id"]: r for r in raws}
    cards = [build_card(r) for r in raws]
    lib = cards
    if args.virtual and (CARD_DIR / "cards.jsonl").exists():
        lib = load_jsonl(CARD_DIR / "cards.jsonl") + cards
    library_pass(lib)

    from psycho_card import build_psycho_profile, render_line_dsl_card

    profiles = []
    for c in cards:
        raw = raw_by_id[c["device_id"]]
        prof = build_psycho_profile(raw, c)
        profiles.append(prof)
        key = slug(c["name"] if c["spec"]["type"] == "real" else c["device_id"])
        (out / "text" / f"{key}.txt").write_text(render_line_dsl_card(prof, include_l0=True), encoding="utf-8")
        (out / "text_compact" / f"{key}.txt").write_text(render_line_dsl_card(prof, include_l0=True, compact=True), encoding="utf-8")
        (out / "text_nol0" / f"{key}.txt").write_text(render_line_dsl_card(prof, include_l0=False, compact=True), encoding="utf-8")

    dump_jsonl(cards, out / "cards.jsonl")
    dump_jsonl(profiles, out / "profiles_psycho.jsonl")
    json.dump(
        {
            "probe_version": PROBE_VERSION,
            "n_ok": len(cards),
            "n_err": len(errs),
            "total_pass2_knobs": sum(int(r.get("pass2_upgraded", 0)) for r in raws),
            "errors": [{"spec": e["spec"], "error": e["error"]} for e in errs],
            "elapsed_s": round(time.time() - t0, 1),
        },
        open(out / "gen_report.json", "w", encoding="utf-8"),
        ensure_ascii=False,
        indent=2,
    )
    print(f"done: {len(cards)} cards, {len(errs)} errors, p2_knobs={sum(int(r.get('pass2_upgraded', 0)) for r in raws)}, {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
