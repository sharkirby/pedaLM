#!/usr/bin/env python3
"""Step 2: Multi-Source External MOD Desktop / LV2 / Patchstorage / GitHub Pedalboard Harvester & DSP Verifier.

Harvests real human- and sound-designer-authored pedalboards from:
  1. `mod-audio/mod-factory-user-data` (MOD Duo / Duo X / Dwarf official factory .pedalboard/.ttl)
  2. `mod-audio/mod-lv2-data` & `BlokasLabs/modep` (official MOD / MODEP .pedalboard/.ttl)
  3. Patchstorage (`PiPedal` .pipreset + `Pisound` MODEP .zip + `LV2 Plugins` pedalboard posts)
  4. `legacy_win_pipeline/local_presets_processed/master_runnable_pedalboards.jsonl` + `preset_pedalboards.json`
     (recovering Clean-109 boards missed by `clean_human_seeds.jsonl`)
  5. Live MOD Audio Cloud API (`https://api.mod.audio/v2/pedalboards/`) full metadata crawl
     (harvesting 2024-2026 new guitar/bass rig descriptions & long-tail styles for Astra 2-turn synthesis!)

Strict First-Principles Quality Gates:
  - ZERO Unseen-12 holdout plugin leakage (entire board dropped if any block hits Unseen-12).
  - ZERO dead/bypassed blocks, ZERO multi-amp chains, ZERO duplicate consecutive blocks.
  - Strips default-enabled hidden bypass knobs (`lv2_enabled/BYPASS/active`) & near-default knobs (`<= 1.5%` span).
  - Real LV2 48 kHz DSP render + AudioCommons 7-dim perceptual measurement on calibrated Guitar/Bass DI (-26 dBFS);
    drops silent, NaN/Inf, clipping/exploding, or 100% dry-identical boards!
"""
from __future__ import annotations

import io
import json
import re
import sys
import time
import urllib.error
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline", ROOT / "third_party/timbral_models"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_level_calib as calib  # type: ignore
import lv2_engine_linux as eng  # type: ignore
from audiocommons_psycho_v3 import (  # type: ignore
    SR,
    compute_clip_aux_physics,
    extract_audiocommons_7,
    loudness_norm_mono,
)

OUT_DIR = ROOT / "dataset/external_mod_v32"
PROXY = "http://127.0.0.1:7890"
BASS_EXCL = {"GxSVT", "GxVBassPreAmp", "GxCabBass15", "GxAlembic"}
HIDDEN_BYPASS = {"lv2_enabled", "bypass", "enabled", "enable", "active"}

# Pure routing / metering / utility plugins transparently bridged when extracting serial FX chains
UTILITY_PAT = re.compile(
    r"(?:gain2x2|tinygain|/gain$|xfade|switchbox|switchtrigger|tuner|monotostereo|stereotomono|"
    r"volume|mixer|crossfade|mod-cv|cv-|midi|meter|scope|peak|shiro-lfo|auto-input-selector|"
    r"hardware|balance|splitter|router|passthrough|mute|pad|attenuat|a-inline|controlto)",
    re.I,
)

# Exact same-circuit LV2 URI aliases (identical DSP circuit, same parameter semantics, strictly inside Clean-109!)
EXACT_CIRCUIT_ALIAS: Dict[str, Tuple[str, Dict[str, str]]] = {
    "http://moddevices.com/plugins/caps/Plate": (
        "CapsPlateX2",
        {"blend": "blend", "bandwidth": "bandwidth", "tail": "tail", "damping": "damping"},
    ),
    "http://moddevices.com/plugins/mod-devel/DS1": (
        "dm-DS1",
        {"Tone": "Tone", "Level": "Level", "Dist": "Dist", "tone": "Tone", "level": "Level", "dist": "Dist"},
    ),
    "http://guitarix.sourceforge.net/plugins/gxts9#ts9sim": (
        "dm-TubeScreamer",
        {"drive": "Drive", "tone": "Tone", "level": "Level", "DRIVE": "Drive", "TONE": "Tone", "LEVEL": "Level"},
    ),
}


def _make_opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({"http": PROXY, "https": PROXY}))


def _http_get(opener, url: str, timeout: int = 25) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 PedaLM-Research/1.0"})
    with opener.open(req, timeout=timeout) as r:
        return r.read()


def parse_mod_ttl(ttl_text: str) -> Tuple[str, List[Dict[str, Any]], bool]:
    """Parse MOD `.pedalboard/*.ttl` into (title, ordered_enabled_blocks, is_parallel)."""
    m_title = re.search(r"doap:name\s+\"([^\"]+)\"", ttl_text)
    title = m_title.group(1).strip() if m_title else ""

    blocks: Dict[str, Dict[str, Any]] = {}
    for stmt in re.split(r"\s+\.\s*(?:\n|$)", ttl_text):
        m_sub = re.match(r"\s*<([^>]+)>\s+(.*)", stmt, flags=re.S)
        if not m_sub:
            continue
        sub, body = m_sub.group(1), m_sub.group(2)
        if "/" not in sub and "ingen:Block" in body:
            m_uri = re.search(r"lv2:prototype\s+<([^>]+)>", body)
            m_en = re.search(r"ingen:enabled\s+(true|false)", body)
            if m_uri:
                blocks[sub] = {
                    "instance": sub,
                    "uri": m_uri.group(1),
                    "enabled": (m_en.group(1) == "true") if m_en else True,
                    "params": {},
                }
        elif "/" in sub and "ingen:value" in body:
            inst, sym = sub.split("/", 1)
            m_val = re.search(r"ingen:value\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", body)
            if m_val and sym != ":bypass":
                blocks.setdefault(inst, {"instance": inst, "uri": "", "enabled": True, "params": {}})
                blocks[inst]["params"][sym] = float(m_val.group(1))
            elif sym == ":bypass" and m_val:
                blocks.setdefault(inst, {"instance": inst, "uri": "", "enabled": True, "params": {}})
                if float(m_val.group(1)) > 0.5:
                    blocks[inst]["enabled"] = False

    adj: Dict[str, Set[str]] = defaultdict(set)
    rev_adj: Dict[str, Set[str]] = defaultdict(set)
    for stmt in re.split(r"\s+\.\s*(?:\n|$)", ttl_text):
        mt = re.search(r"ingen:tail\s+<([^>]+)>", stmt)
        mh = re.search(r"ingen:head\s+<([^>]+)>", stmt)
        if mt and mh:
            t_node = mt.group(1).split("/")[0]
            h_node = mh.group(1).split("/")[0]
            if t_node != h_node:
                adj[t_node].add(h_node)
                rev_adj[h_node].add(t_node)

    # Nodes reachable from capture* AND reaching playback*
    starts = [n for n in adj if n.startswith("capture")]
    ends = [n for n in rev_adj if n.startswith("playback")]
    if not starts or not ends:
        return title, [], False

    # Backward reachability from playback*
    reach_out: Set[str] = set()
    q = list(ends)
    while q:
        c = q.pop(0)
        if c in reach_out:
            continue
        reach_out.add(c)
        for p in rev_adj.get(c, ()):
            if p not in reach_out:
                q.append(p)

    # Topological walk from capture* among nodes that reach playback*
    vis: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    q = list(starts)
    max_branch = 1
    while q:
        cur = q.pop(0)
        if cur in seen:
            continue
        seen.add(cur)
        if cur in blocks and blocks[cur]["uri"] and cur in reach_out:
            vis.append(blocks[cur])
        nxts = [x for x in sorted(adj.get(cur, ())) if x in reach_out and x not in seen]
        non_util_nxts = [x for x in nxts if x in blocks and not UTILITY_PAT.search(blocks[x]["uri"])]
        if len(non_util_nxts) > max_branch:
            max_branch = len(non_util_nxts)
        for x in nxts:
            q.append(x)

    enabled = [b for b in vis if b["enabled"]]
    return title, enabled, (max_branch >= 2)


def parse_pipreset_json(raw_bytes: bytes, fallback_title: str) -> List[Tuple[str, List[Dict[str, Any]]]]:
    """Parse PiPedal `.pipreset` JSON file into list of (preset_name, ordered_enabled_blocks)."""
    out: List[Tuple[str, List[Dict[str, Any]]]] = []
    try:
        data = json.loads(raw_bytes.decode("utf-8", errors="replace"))
    except Exception:
        return out
    presets = data.get("presets") if isinstance(data, dict) else (data if isinstance(data, list) else [])
    if isinstance(data, dict) and "items" in data:
        presets = [data]

    def _walk_items(items: List[Dict[str, Any]], acc: List[Dict[str, Any]]) -> bool:
        par = False
        for it in items or []:
            if not isinstance(it, dict):
                continue
            if it.get("isEnabled") is False:
                continue
            if "topChain" in it or "bottomChain" in it:
                par = True
                _walk_items(it.get("topChain") or [], acc)
                continue
            uri = str(it.get("uri") or "")
            if not uri or "split" in uri.lower():
                continue
            ps: Dict[str, float] = {}
            for cv in it.get("controlValues") or []:
                k = cv.get("key")
                v = cv.get("value")
                if k and isinstance(v, (int, float)):
                    ps[str(k)] = float(v)
            acc.append({"instance": uri, "uri": uri, "enabled": True, "params": ps})
        return par

    for pr in presets or []:
        if not isinstance(pr, dict):
            continue
        nm = str(pr.get("name") or fallback_title).strip()
        acc: List[Dict[str, Any]] = []
        par = _walk_items(pr.get("items") or [], acc)
        if acc and not par:
            out.append((nm, acc))
    return out


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    opener = _make_opener()

    host = eng.LV2LinuxEngine(force_rebuild=False)
    unseen = set(json.loads((ROOT / "dataset/unseen_benchmarks/unseen_lv2_holdout_meta.json").read_text())["unseen_lv2_plugins"])
    c121_list = [json.loads(l) for l in (ROOT / "card_pipeline/out/cards_v3_2/profiles_psycho.jsonl").open(encoding="utf-8") if l.strip()]
    c121 = {p["name"]: p for p in c121_list}
    c109 = {nm: p for nm, p in c121.items() if nm not in unseen}

    uri_to_name: Dict[str, str] = {}
    for p in c121_list:
        uri_to_name[p["base_uri"]] = p["name"]
        uri_to_name[p["device_id"]] = p["name"]

    def resolve_block(blk: Dict[str, Any]) -> Tuple[str, Optional[str], Dict[str, float]]:
        """Returns (status, plugin_name, mapped_params): status in {'ok','util','unseen','unmapped'}."""
        uri = str(blk.get("uri") or "")
        ps_in = blk.get("params") or {}
        if uri in EXACT_CIRCUIT_ALIAS:
            nm, kmap = EXACT_CIRCUIT_ALIAS[uri]
            if nm in unseen:
                return "unseen", None, {}
            mapped_ps = {kmap[k]: v for k, v in ps_in.items() if k in kmap and isinstance(v, (int, float))}
            return "ok", nm, mapped_ps
        nm = uri_to_name.get(uri)
        if not nm:
            try:
                m = host.resolve(uri)
                if m and m["name"] in c121:
                    nm = m["name"]
            except Exception:
                pass
        if nm in unseen:
            return "unseen", None, {}
        if nm in c109:
            return "ok", nm, {k: float(v) for k, v in ps_in.items() if isinstance(v, (int, float))}
        if UTILITY_PAT.search(uri) or UTILITY_PAT.search(str(blk.get("instance") or "")):
            return "util", None, {}
        return "unmapped", None, {}

    def clean_chain_to_board(raw_blocks: List[Dict[str, Any]]) -> Tuple[str, Optional[Dict[str, Any]]]:
        mapped: List[Dict[str, Any]] = []
        for b in raw_blocks:
            st, nm, raw_ps = resolve_block(b)
            if st == "unseen":
                return "unseen12", None
            if st == "unmapped":
                return "unmapped_fx", None
            if st == "util" or not nm:
                continue
            prof = c109[nm]
            req_en = (prof.get("requires_enable") or {}).get("symbol")
            # Reject dead bypassed SchrammelOJD / CsChorus1 / TripleChorus / CsPhaser1!
            if nm == "SchrammelOJD" and float(raw_ps.get("lv2_enabled", 0.0)) < 0.5:
                return "dead_bypassed", None
            if nm in ("CsChorus1", "TripleChorus"):
                if not any(abs(float(raw_ps.get(k, 0.0))) > 1e-4 for k in ("mod_amp_1", "mod_amp_2", "delay")):
                    return "dead_bypassed", None
            if nm == "CsPhaser1" and abs(float(raw_ps.get("out_mix", 0.0))) < 1e-4:
                return "dead_bypassed", None

            kmap = {k["symbol"]: k for k in prof["knobs"]}
            clean_ps: Dict[str, float] = {}
            for k, v in raw_ps.items():
                if k not in kmap:
                    continue
                ko = kmap[k]
                if ko.get("hidden_bypass") or (k.lower() in HIDDEN_BYPASS and k != req_en):
                    continue
                lo, hi, df = float(ko["min"]), float(ko["max"]), float(ko["default"])
                fv = float(np.clip(float(v), lo, hi))
                if k != req_en:
                    span = max(abs(hi - lo), 1e-6)
                    if abs(fv - df) <= 0.015 * span:
                        continue
                clean_ps[k] = round(fv, 4)
            if req_en and req_en not in clean_ps:
                clean_ps[req_en] = 1.0
            mapped.append({"plugin": nm, "params": clean_ps})

        if not mapped:
            return "empty", None
        # Reject duplicate consecutive plugins & multi-amp chains
        for i in range(len(mapped) - 1):
            if mapped[i]["plugin"] == mapped[i + 1]["plugin"]:
                return "dup_consecutive", None
        amps = [b["plugin"] for b in mapped if c109[b["plugin"]]["slot"] == "amp"]
        if len(amps) >= 2:
            return "multi_amp", None
        return "ok", {"topology": "serial", "blocks": mapped}

    # Collect raw candidate boards: (source, id_str, title, desc, raw_blocks)
    candidates: List[Tuple[str, str, str, str, List[Dict[str, Any]]]] = []
    src_counts = Counter()

    # 1. Local cloned mod-audio/mod-factory-user-data (skip nested effect-*/effect.ttl!)
    mf_dir = OUT_DIR / "mod_factory_user_data"
    if mf_dir.exists():
        for ttl in sorted(mf_dir.rglob("*.ttl")):
            if ttl.name == "manifest.ttl" or ttl.name == "effect.ttl" or not ttl.parent.name.endswith(".pedalboard"):
                continue
            title, blks, is_par = parse_mod_ttl(ttl.read_text(encoding="utf-8", errors="replace"))
            if blks and not is_par:
                candidates.append(("mod_factory", str(ttl.relative_to(mf_dir)), title or ttl.stem, "", blks))
                src_counts["raw_mod_factory"] += 1

    # 2. Direct GitHub raw fetch for mod-audio/mod-lv2-data & BlokasLabs/modep .ttl
    gh_ttls = [
        ("mod_lv2_data", "https://raw.githubusercontent.com/mod-audio/mod-lv2-data/master/pedalboards/Guitar_AmpCabVerbStereo.pedalboard/Guitar_AmpCabVerbStereo.ttl", "Guitar AmpCabVerbStereo"),
        ("mod_lv2_data", "https://raw.githubusercontent.com/mod-audio/mod-lv2-data/master/pedalboards/Guitar_SoundscapeMono.pedalboard/Guitar_SoundscapeMono.ttl", "Guitar SoundscapeMono"),
        ("mod_lv2_data", "https://raw.githubusercontent.com/mod-audio/mod-lv2-data/master/pedalboards/Guitar_SoundscapeStereo.pedalboard/Guitar_SoundscapeStereo.ttl", "Guitar SoundscapeStereo"),
        ("blokas_modep", "https://raw.githubusercontent.com/BlokasLabs/modep/modep/stage4/01-install-button-pedalboards/files/pedalboards/DISTORTION.pedalboard/DISTORTION.ttl", "MODEP Distortion"),
    ]
    for sname, url, tname in gh_ttls:
        try:
            txt = _http_get(opener, url, timeout=20).decode("utf-8", errors="replace")
            title, blks, is_par = parse_mod_ttl(txt)
            if blks and not is_par:
                candidates.append((sname, tname, title or tname, "", blks))
                src_counts[f"raw_{sname}"] += 1
        except Exception as e:
            print(f"  [warn] {sname} {tname}: {e}", flush=True)

    # 3. Patchstorage PiPedal (10361) + Pisound (1558) + search=pedalboard
    ps_seen: Set[int] = set()
    ps_urls = [
        "https://patchstorage.com/api/beta/patches?platforms=10361&per_page=100&page=1",
        "https://patchstorage.com/api/beta/patches?platforms=1558&per_page=100&page=1",
        "https://patchstorage.com/api/beta/patches?search=pedalboard&per_page=100&page=1",
    ]
    for u in ps_urls:
        try:
            items = json.loads(_http_get(opener, u, timeout=20).decode("utf-8"))
        except Exception:
            continue
        for it in items or []:
            pid = int(it.get("id", 0))
            if not pid or pid in ps_seen:
                continue
            ps_seen.add(pid)
            try:
                det = json.loads(_http_get(opener, f"https://patchstorage.com/api/beta/patches/{pid}", timeout=20).decode("utf-8"))
            except Exception:
                continue
            ptitle = str(det.get("title") or "").strip()
            pdesc = re.sub(r"<[^>]+>", " ", str(det.get("content") or det.get("excerpt") or "")).strip()[:300]
            for fobj in det.get("files") or []:
                fname = str(fobj.get("filename") or "").lower()
                furl = str(fobj.get("url") or "")
                fsize = int(fobj.get("filesize") or 0)
                if not furl or fsize > 4_000_000:
                    continue
                if fname.endswith(".pipreset") or fname.endswith(".json"):
                    try:
                        rb = _http_get(opener, furl, timeout=25)
                        for pnm, blks in parse_pipreset_json(rb, ptitle):
                            candidates.append(("patchstorage_pipedal", f"ps_{pid}_{pnm}", pnm, pdesc, blks))
                            src_counts["raw_ps_pipedal"] += 1
                    except Exception:
                        pass
                elif fname.endswith(".zip"):
                    try:
                        rb = _http_get(opener, furl, timeout=25)
                        with zipfile.ZipFile(io.BytesIO(rb)) as zf:
                            for zn in zf.namelist():
                                if zn.endswith(".ttl") and not zn.endswith("manifest.ttl") and not zn.endswith("effect.ttl"):
                                    txt = zf.read(zn).decode("utf-8", errors="replace")
                                    title, blks, is_par = parse_mod_ttl(txt)
                                    if blks and not is_par:
                                        candidates.append(("patchstorage_zip", f"ps_{pid}_{zn}", title or ptitle, pdesc, blks))
                                        src_counts["raw_ps_zip"] += 1
                    except Exception:
                        pass

    # 4. Recover extra Clean-109 community boards from legacy_win_pipeline/master_runnable_pedalboards.jsonl
    chs_set = {json.loads(l)["bundle_name"] for l in (ROOT / "dataset/production_v5/clean_human_seeds.jsonl").open()}
    mrp_p = ROOT / "legacy_win_pipeline/local_presets_processed/master_runnable_pedalboards.jsonl"
    if mrp_p.exists():
        for line in mrp_p.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("bundle_name") in chs_set or r.get("is_parallel"):
                continue
            blks_map = r.get("blocks") or {}
            edges = r.get("edges") or []
            # Walk edges from capture* if available
            adj = defaultdict(set)
            for e in edges:
                if isinstance(e, (list, tuple)) and len(e) == 2:
                    adj[str(e[0]).split("/")[0]].add(str(e[1]).split("/")[0])
            starts = [n for n in adj if n.startswith("capture")]
            ordered = []
            seen_n = set()
            q = list(starts)
            while q:
                c = q.pop(0)
                if c in seen_n:
                    continue
                seen_n.add(c)
                if c in blks_map and blks_map[c].get("enabled", True):
                    ordered.append(blks_map[c])
                for nxt in sorted(adj.get(c, ())):
                    if nxt not in seen_n:
                        q.append(nxt)
            if not ordered:
                ordered = [b for b in blks_map.values() if b.get("enabled", True)]
            if ordered:
                candidates.append(("legacy_mrp_extra", r["bundle_name"], str(r.get("title") or r["bundle_name"]), "", ordered))
                src_counts["raw_legacy_extra"] += 1

    print(f"[1/3] Collected {len(candidates)} raw external candidate boards: {dict(src_counts)}", flush=True)

    # Load existing v8 Clean-109 board signatures for strict deduplication
    existing_sigs: Set[str] = set()
    for line in (ROOT / "dataset/v8_multiturn_sp_dsl/train_single_turn.jsonl").open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        blks = (r.get("target_pedalboard_json") or {}).get("blocks") or []
        sig = "|".join(f"{b['plugin']}:{sorted((b.get('params') or {}).items())}" for b in blks)
        existing_sigs.add(sig)

    # Filter + LV2 DSP Verify + AudioCommons 7-Dim Extraction
    filter_stats = Counter()
    verified: List[Dict[str, Any]] = []
    seen_new_sigs: Set[str] = set()

    # Precompute reference Dry DI AudioCommons for guitar & bass
    ref_ac: Dict[str, Tuple[np.ndarray, float, Dict[str, float]]] = {}
    for role, dk in [("guitar", "guitar_rock"), ("bass", "bass_clean")]:
        _, di_wav, sr, act_sec = calib.get_calibrated_engine_and_di(calib.select_di_key("electric bass" if role == "bass" else "electric guitar", dk))
        ac_d = extract_audiocommons_7(loudness_norm_mono(di_wav, sr=SR, act_sec=act_sec), sr=SR, act_sec=act_sec)
        ac_d.update(compute_clip_aux_physics(di_wav, sr=SR, act_sec=act_sec))
        ref_ac[role] = (di_wav, float(act_sec), ac_d)

    for src, cid, title, desc, raw_blks in candidates:
        status, board = clean_chain_to_board(raw_blks)
        filter_stats[status] += 1
        if status != "ok" or not board:
            continue
        sig = "|".join(f"{b['plugin']}:{sorted((b.get('params') or {}).items())}" for b in board["blocks"])
        if sig in existing_sigs or sig in seen_new_sigs:
            filter_stats["dup_existing"] += 1
            continue

        nms = [b["plugin"] for b in board["blocks"]]
        is_bass = any(n in BASS_EXCL for n in nms) or ("bass" in title.lower() and not any(c109[n]["slot"] == "cab" and n != "GxCabBass15" for n in nms))
        role = "bass" if is_bass else "guitar"
        di_key = calib.select_di_key("electric bass" if is_bass else "electric guitar", "bass_clean" if is_bass else "guitar_rock")
        try:
            res = calib.validate_and_render_calibrated(board, di_key=di_key)
        except Exception:
            filter_stats["dsp_error"] += 1
            continue
        if not res.get("ok"):
            filter_stats["dsp_not_ok"] += 1
            continue
        y = np.asarray(res["audio"], dtype=np.float32)
        if not np.all(np.isfinite(y)):
            filter_stats["dsp_nan"] += 1
            continue
        di_wav, act_sec, r_ac = ref_ac[role]
        n = min(y.shape[1], di_wav.shape[1])
        rms_db = float(10.0 * np.log10(float(np.mean(y[:, :int(act_sec * SR)].astype(np.float64) ** 2)) + 1e-18))
        peak = float(np.max(np.abs(y)))
        diff = float(np.sqrt(np.mean((y[:, :n] - di_wav[:, :n]).astype(np.float64) ** 2)))
        if rms_db < -48.0:
            filter_stats["dsp_silent"] += 1
            continue
        if peak > 3.5:
            filter_stats["dsp_clipping"] += 1
            continue
        if diff < 1e-4:
            filter_stats["dsp_zero_effect"] += 1
            continue

        mono_n = loudness_norm_mono(y, sr=SR, act_sec=act_sec)
        w_ac = extract_audiocommons_7(mono_n, sr=SR, act_sec=act_sec)
        w_ac.update(compute_clip_aux_physics(y, sr=SR, act_sec=act_sec))
        ac_delta = {k: round(float(w_ac[k]) - float(r_ac[k]), 2) for k in ("brightness", "warmth", "hardness", "depth", "roughness", "sharpness", "boominess")}
        slots = [c109[n]["slot"] for n in nms]
        has_amp = "amp" in slots
        has_cab = "cab" in slots or any("自带箱体" in str(t) for n in nms for t in (c109[n].get("topology_hints") or []))

        seen_new_sigs.add(sig)
        verified.append({
            "harvest_id": f"{src}__{len(verified):04d}",
            "source": src,
            "orig_id": cid,
            "title": title,
            "description": desc,
            "instrument": "electric bass" if is_bass else "electric guitar",
            "board": board,
            "plugins": nms,
            "slots": slots,
            "n_blocks": len(nms),
            "is_complete_rig": bool(has_amp and has_cab),
            "is_single_block": len(nms) == 1,
            "rms_db": round(rms_db, 2),
            "ac_wet": w_ac,
            "ac_delta": ac_delta,
        })

    out_boards = OUT_DIR / "harvested_verified_boards.jsonl"
    out_boards.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in verified) + "\n", encoding="utf-8")
    print(f"[2/3] Verified NEW Clean-109 external boards: {len(verified)} | filter={dict(filter_stats)}", flush=True)
    print("  By source:", Counter(x["source"] for x in verified))
    print("  By n_blocks:", Counter(x["n_blocks"] for x in verified))
    print("  Complete rigs vs single/fx:", Counter((x["is_complete_rig"], x["is_single_block"]) for x in verified))

    # 5. Crawl full live MOD Audio Cloud API catalog (2016..2026-12) to harvest fresh 2024-2026 community rig intents!
    print("[3/3] Crawling live MOD Audio Cloud API catalog ...", flush=True)
    live_all: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    for skip in range(0, 2000, 50):
        try:
            arr = json.loads(_http_get(opener, f"https://api.mod.audio/v2/pedalboards/?limit=50&skip={skip}", timeout=25).decode("utf-8"))
        except Exception as e:
            print(f"  MOD API skip={skip} err: {e}", flush=True)
            break
        if not arr:
            break
        new_in_page = 0
        for it in arr:
            pid = str(it.get("id") or "")
            if pid and pid not in seen_ids:
                seen_ids.add(pid)
                live_all.append({
                    "id": pid,
                    "title": str(it.get("title") or "").strip(),
                    "description": str(it.get("description") or "").strip(),
                    "author": str(it.get("author") or "").strip(),
                    "created": str(it.get("created") or ""),
                    "audio_href": str(it.get("audio_href") or ""),
                    "plugins": [
                        {"title": p.get("title", ""), "uri": p.get("uri", ""), "enabled": p.get("enabled", True)}
                        for p in ((it.get("data") or {}).get("plugins") or [])
                    ],
                })
                new_in_page += 1
        if new_in_page == 0 or len(arr) < 50:
            break

    # Identify brand-new boards not in legacy 1137 snapshot + rich guitar/bass style rigs (shoegaze/ambient/metal/funk/jazz/blues)
    old_ids = set()
    old_p = ROOT / "legacy_win_pipeline/catalog/mod_community_pedalboards_all.json"
    if old_p.exists():
        old_ids = {str(x.get("id") or "") for x in json.loads(old_p.read_text(encoding="utf-8"))}
    new_delta = [x for x in live_all if x["id"] not in old_ids]
    (OUT_DIR / "mod_cloud_live_catalog.json").write_text(json.dumps(live_all, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT_DIR / "mod_cloud_new_delta.json").write_text(json.dumps(new_delta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(
        f"[DONE in {time.time()-t0:.1f}s] Live MOD Cloud total={len(live_all)} | NEW since legacy snapshot={len(new_delta)} -> {OUT_DIR}",
        flush=True,
    )


if __name__ == "__main__":
    main()
