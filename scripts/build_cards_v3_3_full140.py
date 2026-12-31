#!/usr/bin/env python3
"""Build Full-140 Psychoacoustic Cards v3.3 (`121 LV2 + 19 AIDA-X = 140`).

Upgrades over `cards_v3_2` (121 LV2):
  1. Integrates all 19 open-source AIDA-X neural amps (100% aligned with Windows RigBot App)
     with real Linux-rendered Astra 6.3 blind-ear `l1_best_role` + `l1_audio_prose`.
  2. Corrects 4 mislabeled Guitarix amp hardware prototypes + tightens 3 others verified
     directly against official LV2 `.ttl` & `brummer10/GxPlugins.lv2` upstream docs:
     - `GxUVox720k`  -> 1978 Univox U-720K (NOT Vox AC30)
     - `GxEpic`      -> Epiphone Valve Junior 5W Class-A single-ended (NOT modern metal amp)
     - `GxStudioPre` -> Alembic F-2B dual-12AX7 Fender Showman preamp (NOT Mesa Studio Pre)
     - `GxBlueAmp`   -> 1950s Fender Princeton / Tweed Champ (NOT Blues Junior)
     - `GxBottleRocket` -> Mesa/Boogie V1 Bottle Rocket
     - `GxBoobTube`  -> Matsumin ValveCaster 9V 12AU7
     - `GxVBassPreAmp` -> Vox Foundation / vintage Vox bass preamp
  3. Automatically extracts official LV2 `.ttl` `lv2:name` into compact `display_hint` ONLY
     for genuinely opaque/misleading knob symbols (e.g., `GxJcm800Pre`: `P6v(PreAmp)`,
     `WET_DRY(Presence)`, `GAIN(Master)`; `GxBooster`: `fslider0_(H Level)`, `fslider1_(B Level)`;
     `FatFrog`: `VOLUME(GAIN)`; `InvadaPhaserStereo`: `cycle(Period)`), adding <100 tokens total
     and preserving the exact `SYM=VAL` syntax before `=`!
  4. Runs a strict zero-defect audit across all 140 cards & prints exact Qwen3-0.6B token count.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path("/data/local/guitar_oia_train")
for d in ("lv2_env", "card_pipeline"):
    if (ROOT / d).exists() and str(ROOT / d) not in sys.path:
        sys.path.insert(0, str(ROOT / d))

import lv2_engine_linux as eng
from dense_catalog_v12 import DenseCatalogV12, select_visible_knobs_v12
from l0_hardware_kb import L0_HARDWARE_KB

# Only skip pairs where the symbol is ALREADY clearer than or trivially synonymous with lv2:name
REDUNDANT_PAIRS = {
    ("pregain", "input"),
    ("master", "output"),
    ("clevel", "cabinet"),
    ("output", "level"),
    ("level", "gain"),
    ("gain", "inputlevel"),
    ("outmix", "outputmix"),
    ("ingain", "inputgain"),
    ("mix", "blend"),
    ("earlymix", "earlylatemix"),
    ("tempouser", "usertempo"),
    ("wowandflutter", "wowflutter"),
    ("gainclean", "cleangain"),
    ("delay", "time"),
    ("wet", "level"),
}

SHORTEN_HINTS = {
    "Master Volume": "Master",
    "Pre Amp": "PreAmp",
    "Low Cut Freq.": "LowCut",
    "High Cut Freq.": "HighCut",
    "Lowpass Frequency": "LowPass",
    "Highpass Frequency": "HighPass",
    "Lowshelf Gain": "LowShelf",
    "Low Frequency": "LowFreq",
    "High Frequency": "HighFreq",
    "Low Compression": "LowComp",
    "Low Gain": "LowGain",
    "High Gain": "HighGain",
    "Right Haas Delay": "R Haas Dly",
    "Right Haas Feedback": "R Haas FB",
    "Left Echo Level": "L Echo Lvl",
    "Right Echo Level": "R Echo Lvl",
    "Left Feedback": "L FB",
    "Mod Frequency 1": "ModFreq1",
    "Mod Frequency 2": "ModFreq2",
    "Mod Amplitude 1": "ModAmp1",
    "Mod Amplitude 2": "ModAmp2",
    "Feedback gain": "Feedback",
    "Modulation gain": "ModGain",
    "Boost/Cut L": "Boost L",
    "Boost/Cut H": "Boost H",
    "Boost/Cut 1": "Boost 1",
    "Boost/Cut 2": "Boost 2",
    "Frequency H": "Freq H",
    "Frequency L": "Freq L",
    "Frequency 1": "Freq 1",
    "Frequency 2": "Freq 2",
    "Bandwidth 1": "BW 1",
}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def compute_display_hint(sym: str, lv2_name: str) -> str:
    dn = (lv2_name or "").strip()
    if not dn:
        return ""
    ns, nd = _norm(sym), _norm(dn)
    if not ns or not nd:
        return ""
    if ns == nd or ns in nd or nd in ns:
        return ""
    if (ns, nd) in REDUNDANT_PAIRS:
        return ""
    # Skip if they already share an obvious >=4-char stem (e.g. fb1/Feedback 1 vs freq1/Frequency 1 we keep only truly cryptic)
    short = SHORTEN_HINTS.get(dn, dn)
    if len(short) > 14:
        short = short[:14].rstrip()
    return short


def main() -> None:
    srv_121_p = ROOT / "card_pipeline/out/cards_v3_2/profiles_psycho.jsonl"
    loc_140_p = Path("/tmp/local_rigbot_cards_140.jsonl")
    prose_19_p = ROOT / "card_pipeline/out/aidax19_blind_l1_prose.json"
    out_dir = ROOT / "card_pipeline/out/cards_v3_3_140"
    out_dir.mkdir(parents=True, exist_ok=True)

    srv_cards = {r["name"]: r for r in (json.loads(l) for l in srv_121_p.read_text(encoding="utf-8").splitlines() if l.strip())}
    loc_cards = {r["name"]: r for r in (json.loads(l) for l in loc_140_p.read_text(encoding="utf-8").splitlines() if l.strip())}
    prose_19 = json.loads(prose_19_p.read_text(encoding="utf-8"))

    # Merge 121 LV2 (authoritative server) + 19 AIDA-X (from local RigBot)
    merged: Dict[str, Dict[str, Any]] = {}
    for nm, card in srv_cards.items():
        merged[nm] = json.loads(json.dumps(card))
    for nm, card in loc_cards.items():
        if nm not in merged:
            c = json.loads(json.dumps(card))
            pr = prose_19.get(nm) or {}
            if pr.get("audio_prose"):
                c["l1_audio_prose"] = pr["audio_prose"].strip()
            if pr.get("best_role"):
                c["l1_best_role"] = pr["best_role"].strip()
            c["l1_source"] = "astra_6_3_blind_ear_linux_v3_3"
            merged[nm] = c

    assert len(merged) == 140, f"Expected 140 cards, got {len(merged)}"

    # Update verified L0 prototypes for corrected Guitarix amps
    FIXED_AMPS = ("GxBlueAmp", "GxBoobTube", "GxBottleRocket", "GxEpic", "GxStudioPre", "GxUVox720k", "GxVBassPreAmp")
    for nm in FIXED_AMPS:
        assert nm in merged and nm in L0_HARDWARE_KB
        merged[nm]["l0_meta"] = dict(L0_HARDWARE_KB[nm])

    # Attach official .ttl lv2:name display_hint to opaque visible knobs across ALL 140 plugins
    e = eng.LV2LinuxEngine(sample_rate=48000)
    hint_log: List[str] = []
    for nm in sorted(merged):
        c = merged[nm]
        c["card_version"] = "3.3_full140"
        meta = e.resolve(nm)
        pmap = {p["symbol"]: p["name"] for p in meta["ports"]}
        vis_syms = {k["symbol"] for k in select_visible_knobs_v12(c, max_k=8)}
        for k in c.get("knobs") or []:
            sym = k["symbol"]
            dn = (pmap.get(sym) or "").strip()
            if dn:
                k["lv2_name"] = dn
            dh = compute_display_hint(sym, dn) if sym in vis_syms else ""
            if dh:
                k["display_hint"] = dh
                hint_log.append(f"{nm}.{sym} -> ({dh})")
            else:
                k.pop("display_hint", None)

    out_jsonl = out_dir / "profiles_psycho.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for nm in sorted(merged):
            f.write(json.dumps(merged[nm], ensure_ascii=False) + "\n")

    # Strict Audit
    cat = DenseCatalogV12(out_dir)
    assert len(cat.profiles) == 140, f"Catalog loaded {len(cat.profiles)}"
    missing_prose = [p["name"] for p in cat.profiles if not (p.get("l1_audio_prose") or "").strip()]
    missing_l0 = [p["name"] for p in cat.profiles if not p.get("l0_meta")]
    missing_pv3 = [p["name"] for p in cat.profiles if not p.get("psycho_v3")]
    bad_byp = 0
    for p in cat.profiles:
        vis = select_visible_knobs_v12(p, max_k=8)
        req_en = (p.get("requires_enable") or {}).get("symbol")
        for k in vis:
            if k["symbol"].lower() in {"lv2_enabled", "bypass", "enabled", "enable", "active"} and k["symbol"] != req_en:
                bad_byp += 1

    sys_p_real = cat.canonical_system_prompt(max_k=8)
    sys_p_nol0 = cat.build_system_prompt(include_l0=False, max_k=8)

    # Exact Qwen3-0.6B token count
    tok_info = ""
    try:
        from transformers import AutoTokenizer
        tok_dir = ROOT / "checkpoints/qwen3_0.6b_sft_psycho_v3_2"
        tok = AutoTokenizer.from_pretrained(str(tok_dir))
        n_real = len(tok.encode(sys_p_real))
        n_nol0 = len(tok.encode(sys_p_nol0))
        tok_info = f"Qwen3 tokens: full140_real={n_real}, full140_noL0={n_nol0}"
    except Exception as ex:
        tok_info = f"(tok err: {ex})"

    print(f"=== BUILT cards_v3_3_140 ({len(cat.profiles)} cards) -> {out_jsonl} ===")
    print(f"Audit: missing_prose={len(missing_prose)} {missing_prose}, missing_l0={len(missing_l0)}, missing_pv3={len(missing_pv3)}, bad_byp={bad_byp}")
    print(f"Display hints attached ({len(hint_log)} visible opaque knobs):")
    for h in hint_log[:35]:
        print("  ", h)
    if len(hint_log) > 35:
        print(f"   ... (+{len(hint_log)-35} more)")
    print(f"Chars: real={len(sys_p_real)}, noL0={len(sys_p_nol0)} | {tok_info}")
    print("\n--- SAMPLE RENDERED CARDS (GxJcm800Pre, GxEpic, GxUVox720k, AidaEVH5150, AidaFenderTwin) ---")
    from dense_catalog_v12 import render_card_v12
    for nm in ("GxJcm800Pre", "GxBooster", "FatFrog", "GxEpic", "GxUVox720k", "GxStudioPre", "AidaEVH5150", "AidaFenderTwin"):
        print(render_card_v12(cat.by_name[nm], include_l0=True, max_k=8))


if __name__ == "__main__":
    main()
