"""Comprehensive Acoustic Grounding Audit for Card-Psycho v2.

Checks:
  1) Coverage (121/121), groups (0 unknown), slot distribution
  2) Zero leaked fixed_params (c_model), host ports (lv2_freewheel/peakreset), or default-ON master bypass
  3) Pass-2 active-operating-point recovery stats vs v0.1
  4) Physical sign & causal sanity assertions across key devices (compressors, cabs, reverbs, EQs, default-bypass)
  5) Token budget distribution under Qwen3 tokenizer (if available)
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path("/data/local/guitar_oia_train")
sys.path.insert(0, str(ROOT / "card_pipeline"))
from common import HOST_IGNORE_PORTS, clean121_names, load_jsonl
from card_gen import slug


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--card-dir", default=str(ROOT / "card_pipeline" / "out" / "cards_v2"))
    ap.add_argument("--print-samples", default="InvadaCompMono,ZamComp,abGate,SchrammelOJD,GxBlueAmp,GxCabAC30,TapChorusFlanger,DragonflyPlate,ZamEQ2,X42EqMono,CsChorus1,CsPhaser1,BollieDelay")
    args = ap.parse_args()

    cdir = Path(args.card_dir)
    cards = load_jsonl(cdir / "cards.jsonl")
    profiles = load_jsonl(cdir / "profiles_psycho.jsonl")
    c_by_name = {c["name"]: c for c in cards}
    p_by_name = {p["name"]: p for p in profiles}

    expected = set(clean121_names())
    got = set(c_by_name.keys())
    print(f"=== CARD-PSYCHO V2 AUDIT ({cdir}) ===")
    print(f"Cards: {len(cards)} | Clean-121 overlap: {len(expected & got)}/{len(expected)} | Missing: {sorted(expected - got)}")
    print("Group counts:", dict(Counter(c["group"] for c in cards)))
    print("Slot counts: ", dict(Counter(p["slot"] for p in profiles)))

    # Hygiene checks
    leaked_fixed, leaked_host, unknown_grp = [], [], []
    p2_knobs, total_knobs, aud_knobs, dead_by_dev = 0, 0, 0, []
    for c in cards:
        if c["group"] == "unknown":
            unknown_grp.append(c["name"])
        prof = p_by_name[c["name"]]
        fixed_lo = {k.lower() for k in (c.get("fixed_params") or {})}
        dead = []
        for k in prof["knobs"]:
            total_knobs += 1
            if k["symbol"].lower() in fixed_lo:
                leaked_fixed.append((c["name"], k["symbol"]))
            if k["symbol"].lower() in HOST_IGNORE_PORTS:
                leaked_host.append((c["name"], k["symbol"]))
            if k.get("probe_pass") == 2:
                p2_knobs += 1
            if k.get("audible"):
                aud_knobs += 1
            else:
                dead.append(k["symbol"])
        if dead:
            dead_by_dev.append((c["name"], len(prof["knobs"]), dead))

    print(f"Hygiene: unknown_group={len(unknown_grp)} leaked_fixed={leaked_fixed} leaked_host={leaked_host}")
    print(f"Knobs: total={total_knobs} audible={aud_knobs} ({100*aud_knobs/max(total_knobs,1):.1f}%) pass2_unlocked={p2_knobs}")
    print(f"Devices with >=1 remaining inaudible knob ({len(dead_by_dev)}):")
    for nm, tot, dl in sorted(dead_by_dev, key=lambda x: -len(x[2]))[:20]:
        print(f"  {nm:22s} ({len(dl)}/{tot} dead): {dl}")

    # Physical sign & sanity assertions
    checks = []

    def chk(name: str, ok: bool, detail: str):
        checks.append((name, ok, detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    print("\n=== PHYSICAL GROUNDING ASSERTIONS ===")
    if "InvadaCompMono" in p_by_name:
        km = {k["symbol"]: k for k in p_by_name["InvadaCompMono"]["knobs"]}
        chk("InvadaCompMono.threshold", km["threshold"]["audible"] and km["threshold"]["primary_axis"] == "compression" and km["threshold"]["direction"] < 0, km["threshold"]["summary"])
        chk("InvadaCompMono.ratio", km["ratio"]["audible"] and km["ratio"]["primary_axis"] == "compression" and km["ratio"]["direction"] > 0, km["ratio"]["summary"])
        chk("InvadaCompMono.attack", km["attack"]["audible"], km["attack"]["summary"])
        chk("InvadaCompMono.release", km["release"]["audible"], km["release"]["summary"])
    if "ZamComp" in p_by_name:
        km = {k["symbol"]: k for k in p_by_name["ZamComp"]["knobs"]}
        chk("ZamComp.thr", km["thr"]["audible"] and km["thr"]["primary_axis"] == "compression" and km["thr"]["direction"] < 0, km["thr"]["summary"])
        chk("ZamComp.rat", km["rat"]["audible"] and km["rat"]["primary_axis"] == "compression" and km["rat"]["direction"] > 0, km["rat"]["summary"])
        chk("ZamComp.att", km["att"]["audible"], km["att"]["summary"])
        chk("ZamComp.rel", km["rel"]["audible"], km["rel"]["summary"])
    if "abGate" in p_by_name:
        km = {k["symbol"]: k for k in p_by_name["abGate"]["knobs"]}
        chk("abGate.threshold", km["threshold"]["audible"], km["threshold"]["summary"])
        chk("abGate.gaterange/decay/hold", sum(1 for s in ("gaterange", "decay", "hold", "attack") if km[s]["audible"]) >= 3,
            {s: km[s]["audible"] for s in ("attack", "hold", "decay", "gaterange")})
    if "SchrammelOJD" in p_by_name:
        p = p_by_name["SchrammelOJD"]
        km = {k["symbol"]: k for k in p["knobs"]}
        chk("SchrammelOJD.requires_enable", bool(p.get("requires_enable")), str(p.get("requires_enable")))
        chk("SchrammelOJD.drive_audible", km["drive"]["audible"] and km["drive"]["primary_axis"] == "saturation", km["drive"]["summary"])
    if "GxCabAC30" in p_by_name:
        km = {k["symbol"]: k for k in p_by_name["GxCabAC30"]["knobs"]}
        chk("GxCabAC30.no_c_model", "c_model" not in km and "BYPASS" not in km, f"knobs={list(km.keys())}")
        chk("GxCabAC30.CBass", km["CBass"]["audible"] and km["CBass"]["primary_axis"] == "low_weight" and km["CBass"]["direction"] > 0, km["CBass"]["summary"])
        chk("GxCabAC30.CTreble", km["CTreble"]["audible"] and km["CTreble"]["primary_axis"] == "brightness" and km["CTreble"]["direction"] > 0, km["CTreble"]["summary"])
    if "DragonflyPlate" in p_by_name:
        km = {k["symbol"]: k for k in p_by_name["DragonflyPlate"]["knobs"]}
        chk("DragonflyPlate.decay", km["decay"]["audible"] and km["decay"]["primary_axis"] == "tail_length" and km["decay"]["direction"] > 0, km["decay"]["summary"])
        chk("DragonflyPlate.high_cut", km["high_cut"]["audible"] and km["high_cut"]["primary_axis"] in ("tail_tone", "brightness"), km["high_cut"]["summary"])
        chk("DragonflyPlate.width", km["width"]["audible"], km["width"]["summary"])
    if "ZamEQ2" in p_by_name:
        km = {k["symbol"]: k for k in p_by_name["ZamEQ2"]["knobs"]}
        chk("ZamEQ2.f1_f2_unlocked", km["f1"]["audible"] and km["f2"]["audible"], f"f1={km['f1']['summary']} | f2={km['f2']['summary']}")
    if "CsChorus1" in p_by_name:
        km = {k["symbol"]: k for k in p_by_name["CsChorus1"]["knobs"]}
        chk("CsChorus1.mod_freq_1", km["mod_freq_1"]["audible"], km["mod_freq_1"]["summary"])
    if "CsPhaser1" in p_by_name:
        km = {k["symbol"]: k for k in p_by_name["CsPhaser1"]["knobs"]}
        chk("CsPhaser1.unlocked>=5", sum(1 for k in km.values() if k["audible"]) >= 5, f"{sum(1 for k in km.values() if k['audible'])}/{len(km)} audible")

    # Token count stats
    tok = None
    for mp in (ROOT / "checkpoints" / "qwen3_0.6b_grpo_v9_llm_user", Path("/data/local/models/Qwen3-0.6B")):
        if mp.exists():
            try:
                from transformers import AutoTokenizer
                tok = AutoTokenizer.from_pretrained(str(mp))
                break
            except Exception:
                pass
    txts = sorted((cdir / "text").glob("*.txt"))
    if tok is not None and txts:
        lens = [len(tok.encode(p.read_text(encoding="utf-8"), add_special_tokens=False)) for p in txts]
        print(f"\nToken lengths FULL (Qwen3, n={len(lens)}): min={min(lens)} median={sorted(lens)[len(lens)//2]} mean={sum(lens)/len(lens):.1f} p95={sorted(lens)[int(0.95*len(lens))]} max={max(lens)}")
    ctxts = sorted((cdir / "text_compact").glob("*.txt")) if (cdir / "text_compact").exists() else []
    if tok is not None and ctxts:
        clens = [len(tok.encode(p.read_text(encoding="utf-8"), add_special_tokens=False)) for p in ctxts]
        print(f"Token lengths COMPACT (Qwen3, n={len(clens)}): min={min(clens)} median={sorted(clens)[len(clens)//2]} mean={sum(clens)/len(clens):.1f} p95={sorted(clens)[int(0.95*len(clens))]} max={max(clens)}")

    l3_p = cdir / "l3_embeddings.npz"
    if l3_p.exists():
        import numpy as np
        d3 = np.load(l3_p, allow_pickle=True)
        nm3 = list(d3["names"])
        clap = d3["clap_audio"]
        slots3 = list(d3["slots"])
        print("\n=== L3 CLAP AUDIO NEAREST NEIGHBORS (512D cosine) ===")
        sims = clap @ clap.T
        for q in ("GxPlexi", "GxCabAC30", "GxCabMesa", "InvadaCompMono", "DragonflyPlate", "TapChorusFlanger", "dm-TubeScreamer", "OpenBigMuff", "GxSVT"):
            if q in nm3:
                i = nm3.index(q)
                order = np.argsort(-sims[i])
                nbs = [(nm3[j], slots3[j], round(float(sims[i, j]), 3)) for j in order if j != i][:4]
                print(f"  {q:18s} ({slots3[i]:9s}) -> {nbs}")

    print("\n=== SAMPLE RENDERED CARDS ===")
    for nm in [s.strip() for s in args.print_samples.split(",") if s.strip()]:
        fp = cdir / "text" / f"{slug(nm)}.txt"
        if fp.exists():
            print(f"\n--- {nm} ---")
            print(fp.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
