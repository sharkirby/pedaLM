"""Acoustic Response Card generator.

  python card_gen.py --devices v5 --workers 24            # all 124 V5 LV2 plugins
  python card_gen.py --devices GxPlexi,GxUltraCab --workers 2
  python card_gen.py --virtual out/virtual/virtual_devices.jsonl --workers 24

Outputs: out/cards/raw/<slug>.json (all measurements), out/cards/cards.jsonl (structured cards, library pass
applied: percentiles + analogs), out/cards/text/<slug>.txt (default rendering, real names).
"""
import argparse
import json
import math
import re
import time
import traceback
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from common import OUT, Device, GROUP_ZH, engine, v5_uris, dump_jsonl, load_jsonl
from lexicon import FEATURES, feat_vec, display_value, percept_words

PROBE_VERSION = "arc-probe-v0.1"
CARD_DIR = OUT / "cards"


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")[:80]


def _instrument_for(dev: Device) -> str:
    n = dev.name.lower()
    return "bass" if ("bass" in n or "svt" in n) else "guitar"


_PROBES = {}


def probes_for(inst: str):
    from probes import ProbeSet
    if inst not in _PROBES:
        _PROBES[inst] = ProbeSet(inst)
    return _PROBES[inst]


def make_device(spec: Dict[str, Any]) -> Device:
    if spec.get("type") == "virtual":
        from virtual_devices import VirtualDevice
        return VirtualDevice(spec["spec"])
    return Device(spec["uri"])


def _safe_measure_one(spec: Dict[str, Any], vp: Dict[str, float], timeout: int = 20):
    """Run one ProbeSet.measure call in an isolated subprocess so SIGFPE/SIGABRT never kill the pool."""
    import subprocess, sys, tempfile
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
        r = subprocess.run([sys.executable, "-c", code, json.dumps(spec), json.dumps(vp), outp],
                           capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            return None, f"rc={r.returncode}"
        return json.loads(Path(outp).read_text(encoding="utf-8")), None
    except subprocess.TimeoutExpired:
        return None, f"timeout>{timeout}s"
    finally:
        Path(outp).unlink(missing_ok=True)


def measure_device(spec: Dict[str, Any], safe_isolated: bool = False) -> Dict[str, Any]:
    t0 = time.time()
    dev = make_device(spec)
    ps = probes_for(_instrument_for(dev))
    base = dev.defaults()
    if safe_isolated:
        m_def, err = _safe_measure_one(spec, base)
        if m_def is None:
            raise RuntimeError(f"default render failed: {err}")
    else:
        m_def = ps.measure(dev, base)
    v_def = feat_vec(m_def)
    knobs = []
    for p in dev.params:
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
        entry = {"param": p, "rows": [{"value": r["value"], "m": r["m"]} for r in rows]}
        if unsafe:
            entry["unsafe_values"] = unsafe
        knobs.append(entry)
    # interaction: EQ-like knobs under low/high drive (check at -24 or -12 dBFS so tube amps that break up hotter are included)
    inter = {}
    eff = {k["param"]["symbol"]: _effects({"rows": [{"value": r["value"], "m": r["m"], "v": feat_vec(r["m"])} for r in k["rows"]]}, v_def) for k in knobs if k["rows"]}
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
                        vp = dict(base); vp[drive_sym] = dv; vp[s] = pos
                        vv.append(feat_vec(ps.measure(dev, vp))[top])
                    spans.append(abs(vv[1] - vv[0]))
                if spans[0] > 0.5:
                    inter[s] = {"drive_knob": drive_sym, "feature": top, "span_low_drive": round(spans[0], 2),
                                "span_high_drive": round(spans[1], 2), "ratio": round(spans[1] / (spans[0] + 1e-9), 2)}
    return {"spec": spec, "device_id": dev.device_id, "name": dev.name, "group": dev.group,
            "io": {"in": dev.n_in, "out": dev.n_out}, "params": dev.params, "default": {"m": m_def, "v": v_def},
            "knobs": knobs,
            "interaction": inter, "probe_version": PROBE_VERSION, "elapsed_s": round(time.time() - t0, 1)}


def _silent(m) -> bool:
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
    rows = _guard(k["rows"], v_ref)
    mags = {}
    for f, (scale, *_r) in FEATURES.items():
        if f == "echo_log":
            # compare echo interval only across positions that actually exhibit an echo (>80ms);
            # tail_db already captures echo/reverb presence vs silence.
            echos = [r["v"][f] for r in rows if r["v"][f] > 0]
            if len(echos) >= 2:
                mags[f] = (max(echos) - min(echos)) / scale
            elif len(echos) == 1 and v_ref[f] > 0:
                mags[f] = abs(echos[0] - v_ref[f]) / scale
            else:
                mags[f] = 0.0
            continue
        mags[f] = max(abs(r["v"][f] - v_ref[f]) for r in rows) / scale
    return mags


def build_card(raw: Dict[str, Any]) -> Dict[str, Any]:
    m_def, v_def = raw["default"]["m"], raw["default"]["v"]
    knobs = []
    for k in raw["knobs"]:
        p = k["param"]
        rows = [{"value": r["value"], "m": r["m"], "v": feat_vec(r["m"])} for r in k["rows"]]
        mags = _effects({"rows": rows}, v_def)
        # level changes also shift THD/centroid etc. -> rank, then drop features explained by level only
        ranked = sorted(((f, mg) for f, mg in mags.items() if mg >= 1.0), key=lambda x: -x[1])
        effects = []
        for f, mg in ranked[:3]:
            vals = [None if (r.get("silent") and f != "level") else display_value(f, r["m"], r["v"], v_def) for r in rows]
            lo_i, hi_i = 0, len(rows) - 1
            sign = int(np.sign(rows[hi_i]["v"][f] - rows[lo_i]["v"][f]))
            effects.append({"feature": f, "label": FEATURES[f][1], "unit": FEATURES[f][2], "mode": FEATURES[f][3],
                            "values": vals, "magnitude": round(mg, 2), "direction": sign,
                            "percept": percept_words(f, sign) if sign else None})
        only_level = bool(effects) and effects[0]["feature"] == "level" and all(e["magnitude"] < 1.5 for e in effects[1:])
        kn = {"symbol": p["symbol"], "name": p["name"], "min": p["min"], "max": p["max"], "default": p["default"],
              "type": "toggle" if p.get("is_toggled") else ("int" if p.get("is_integer") else ("log" if p.get("is_log") else "lin")),
              "positions": [r["value"] for r in rows], "audible": bool(effects), "only_level": only_level,
              "effects": effects, "interaction": raw["interaction"].get(p["symbol"])}
        if k.get("unsafe_values"):
            kn["unsafe_values"] = k["unsafe_values"]
        knobs.append(kn)
    r = m_def["resp_db"]
    thd = m_def["thd_pct"]
    is_flat = max(abs(x) for x in r) < 0.2 and thd["-12"] < 0.1 and m_def["tail_db"] < -60 and abs(m_def["comp_slope"] - 1.0) < 0.02
    static = {
        "nonlinear": max(thd["-24"], thd["-12"]) > 2.0,
        "thd_m24_pct": thd["-24"],
        "thd_curve_pct": {lv: thd[lv] for lv in ("-36", "-24", "-12")},
        "gain_curve_db": {lv: m_def["gain_db"][lv] for lv in ("-36", "-24", "-12")},
        "even_odd": m_def["even_odd"],
        "hf_rolloff_db": round(r[7] - r[4], 1),
        "hf_rolloff_steep": bool(r[7] - r[4] < -18.0),
        "builtin_cab_like": bool(raw["group"] == "amp_cab_sim" and r[7] - r[4] < -20.0),
        "no_effect_default": bool(is_flat),
        "gated": m_def["gated"],
        "comp_slope": m_def["comp_slope"],
        "tail_db": m_def["tail_db"],
        "has_tail": bool(m_def["tail_db"] > -35 or (m_def["rt60_s"] or 0) > 0.4),
        "rt60_s": m_def["rt60_s"],
        "echo_ms": m_def["echo_ms"] if (m_def.get("echo_ms") and m_def["echo_ms"] > 80.0 and m_def.get("echo_strength", 0.0) > 0.45 and m_def["tail_db"] > -40.0) else None,
        "modulation": bool(m_def["am_depth_db"] > 1.5 or m_def["fm_cents"] > 4),
        "width": m_def["width"],
        "centroid_hz": m_def["di"]["centroid_hz"],
        "di_level_db": m_def["di"]["rms_db"],
    }
    return {"card_version": "arc-v0.1", "probe_version": raw["probe_version"], "device_id": raw["device_id"],
            "name": raw["name"], "group": raw["group"], "io": raw["io"], "static": static,
            "default_shape_db": {str(fc): round(v_def[f"shape_{fc}"], 1) for fc in (63, 125, 250, 500, 1000, 2000, 4000, 8000)},
            "knobs": knobs, "fingerprint": v_def, "spec": raw["spec"]}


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
        d = [(float(np.linalg.norm(Z[i] - Z[j]) / math.sqrt(len(keys))), cards[j]["name"]) for j in same if j != i and cards[j]["spec"].get("type") != "virtual"]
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
    ap.add_argument("--devices", default="v5")
    ap.add_argument("--virtual", default="")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default=str(CARD_DIR))
    ap.add_argument("--resume", action="store_true", help="reuse existing raw/<slug>.json measurements")
    ap.add_argument("--rebuild-only", action="store_true", help="rebuild cards.jsonl + text/*.txt from existing raw/*.json")
    ap.add_argument("--safe-isolated", action="store_true", help="run each knob measurement in a subprocess (for crashy plugins)")
    ap.add_argument("--timeout", type=int, default=420, help="per-device seconds; hung plugins are reported, not waited on")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "text").mkdir(parents=True, exist_ok=True)
    specs = []
    if args.virtual:
        specs = [{"type": "virtual", "spec": v} for v in load_jsonl(Path(args.virtual))]
    elif args.devices == "v5":
        specs = [{"type": "real", "uri": u} for u in v5_uris()]
    else:
        specs = [{"type": "real", "uri": engine().resolve(n.strip())["uri"]} for n in args.devices.split(",")]
    t0 = time.time()
    raws, errs = [], []

    def key_of(sp):
        return slug(engine().resolve(sp["uri"])["name"]) if sp["type"] == "real" else slug(sp["spec"]["vid"])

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
    print(f"resumed {len(raws)}, measuring {len(todo)}", flush=True)
    if todo:
        if args.safe_isolated:
            for i, sp in enumerate(todo):
                r = _worker_safe(sp)
                if "error" in r:
                    errs.append(r); print("ERR", r["spec"], r["error"], flush=True); continue
                raws.append(r)
                (out / "raw" / f"{key_of(sp)}.json").write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
                print(f"[{i+1}/{len(todo)}] {r['name']} {r['elapsed_s']}s (safe)", flush=True)
        else:
            import multiprocessing as mp
            pool = mp.get_context("spawn").Pool(args.workers)  # spawn: some FFT/thread-based plugins deadlock after fork
            jobs = [(sp, pool.apply_async(_worker, (sp,))) for sp in todo]
            for i, (sp, j) in enumerate(jobs):
                try:
                    r = j.get(timeout=args.timeout)
                except mp.TimeoutError:
                    r = {"spec": sp, "error": f"timeout>{args.timeout}s (plugin hang?)"}
                if "error" in r:
                    errs.append(r); print("ERR", r["spec"], r["error"], flush=True); continue
                raws.append(r)
                (out / "raw" / f"{key_of(sp)}.json").write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
                print(f"[{i+1}/{len(todo)}] {r['name']} {r['elapsed_s']}s", flush=True)
            pool.terminate()
    cards = [build_card(r) for r in raws]
    lib = cards
    if args.virtual and (CARD_DIR / "cards.jsonl").exists():
        lib = load_jsonl(CARD_DIR / "cards.jsonl") + cards
    library_pass(lib)
    from card_text import render_card
    for c in cards:
        key = slug(c["name"] if c["spec"]["type"] == "real" else c["device_id"])
        (out / "text" / f"{key}.txt").write_text(render_card(c), encoding="utf-8")
    dump_jsonl(cards, out / "cards.jsonl")
    json.dump({"n_ok": len(cards), "n_err": len(errs), "errors": [{"spec": e["spec"], "error": e["error"]} for e in errs],
               "elapsed_s": round(time.time() - t0, 1)}, open(out / "gen_report.json", "w"), ensure_ascii=False, indent=1)
    print(f"done: {len(cards)} cards, {len(errs)} errors, {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
