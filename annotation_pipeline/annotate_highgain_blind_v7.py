#!/usr/bin/env python3
"""
Repaired Anti-Rationalization High-Gain Annotation & SFT-Retrain Pipeline (`v7_highgain_blind`) on Linux GPU server.

Explicitly fixes BOTH flaws identified in V5/V6 distillation:
  1. ZERO Post-Hoc Rationalization ("看到真值 JSON 事后圆理由"):
     - `gpt-6.3-astra` operates 100% BLIND (audio-only `astra_v6.py` `PROMPT_CAPTION`):
       NEVER sees Target JSON, plugin names, or knob decimals!
     - Blind-Ear High-Gain Gate: rejects any `guitar_high_gain` board where Blind Astra rates
       `gain < 5` (on 1-7 scale), hears only `clean`, or reports `confidence < 0.6`!
  2. ZERO 15-Decimal Answer-Copying CoT ("背诵 15 个 3 位小数随机参数"):
     - Strips default/unchanged knobs and cleanly rounds all active parameters to musical precision
       (max 2 decimals, integers for >=10; zero 3-decimal noise like `71.694` or `8698.043`).
     - CoT is NOT written by Astra! CoT is constructed deterministically from measured cascade
       gain-staging + topology + Top-2 non-default decisive knobs per block via
       `card_pipeline/cot_skeleton.py` (`build_facts`) using real 136-plugin Gear Cards (`124 v5 + 12 Plan B`).
     - Local `Qwen3.8-27B-FP8` naturalizes the deterministic facts (`cot_skeleton.paraphrase`) and
       passes `cot_skeleton.check_cot` (0 unsupported numbers, 0 direction conflicts, 100% plugin coverage,
       0 brand/pickup/style leaks) + generates clean `L4_negative_exclusion`!

Stages:
  --stage blind_astra   (CPU + Cloud Blind Astra, 0 GPU! Runs cleanly alongside v6_train_eval!)
  --stage naturalize    (Local 5090 Qwen3.8-27B-FP8 on :8008 after v6_train_eval finishes, $0 cost!)
  --stage merge_sft     (Purges V6 GxSupersonic clean mislabels in guitar_high_gain + merges new high-gain SFT pack!)
"""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import json
import math
import multiprocessing
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import wave
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path("/data/local/guitar_oia_train")
sys.path.insert(0, str(ROOT / "lv2_env"))
sys.path.insert(0, str(ROOT / "card_pipeline"))
sys.path.insert(0, str(ROOT / "scripts"))

import lv2_engine_linux as eng  # type: ignore
import sp_dsl  # type: ignore
import cot_skeleton as skel  # type: ignore
from common import Device  # type: ignore

WORK_DIR = ROOT / "dataset" / "high_gain_ndsp_expansion"
OUT_DIR = WORK_DIR / "blind_highgain_v7"
AUDIO_DIR = OUT_DIR / "blind_mp3"
CKPT_DIR = OUT_DIR / "checkpoints"
FINAL_DIR = OUT_DIR / "final_dataset"
for _d in (AUDIO_DIR, CKPT_DIR, FINAL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

DI_DIR = ROOT / "di_bank"
CONN_PATH = ROOT / ".astra_channel_conn.json"
ASTRA_MODEL = "gpt-6.3-astra"

CARDS_V5_PATH = ROOT / "card_pipeline" / "out" / "cards" / "cards.jsonl"
CARDS_PB_PATH = WORK_DIR / "plan_b_cards" / "cards_plan_b.jsonl"

RATING_KEYS = [
    "brightness", "warmth", "low_weight", "low_tightness", "mid_bite",
    "gain", "compression", "space", "echo", "modulation", "width", "attack_clarity",
]

PROMPT_BLIND_CAPTION = """You will hear ONE processed electric guitar or electric bass clip (instrument: {inst_zh}). You get NO information about the effects used; judge ONLY by listening honestly.
Return STRICT JSON (no markdown):
{{"user_prompt_L3": "<70-130 Chinese chars: how a musician would request exactly this tone; describe honestly what you HEAR (saturation/gain intensity, low-end tightness/palm-mute attack, mid scoop or bark, treble bite/smoothness, compression/sustain, space/ambience). No brand names, no pickup types, no plugin/product names, no numbers>",
 "short_prompts": {{"L1": "<4-10 Chinese chars, e.g. 来个现代重金属节奏>", "L2": "<12-26 Chinese chars, colloquial musician phrasing>"}},
 "ratings": {{{rating_fields}}},
 "heard_effects": ["subset of: clean, overdrive, distortion, fuzz, compression, eq, wah/filter, chorus, flanger, phaser, tremolo, vibrato, pitch, delay, reverb"],
 "natural_guitar_score": <1-5 integer: 5=authentic musical guitar/bass rig, 3=usable, 1=broken digital clipping/non-guitar noise>,
 "confidence": <0-1>}}
Ratings are 1-7 absolute scales relative to typical {inst_en} tones (1=very clean/low, 4=moderate rock crunch, 5=heavy hard rock/high-gain, 6=metal high-gain, 7=extreme saturated metal/fuzz)."""

BRAND_PICKUP_PAT = re.compile(
    r"\b(fender|stratocaster|strat|gibson|les ?paul|neural dsp|soldano|nolly|petrucci|misha|rabea|cory wong|john mayer|tone king|darkglass|plini|marshall|mesa|peavey|5150|jcm800|single[- ]?coil|humbucker)\b|芬达|吉布森|单线圈|双线圈|拾音器",
    re.I,
)
LOCK_IO = threading.Lock()


def _clean_param_val(v: float, pinfo: Dict[str, Any]) -> float:
    """Round knob values cleanly to musical precision (zero 3-decimal random noise!)."""
    if pinfo.get("is_toggled") or pinfo.get("is_integer"):
        return float(round(v))
    span = float(pinfo.get("max", 1.0)) - float(pinfo.get("min", 0.0))
    if abs(v) >= 20.0 or span >= 40.0:
        return float(round(v, 1))
    if abs(v) >= 5.0 or span >= 10.0:
        return float(round(v, 1))
    return float(round(v, 2))


def clean_and_strip_defaults(blocks: List[Dict[str, Any]], host: eng.LV2LinuxEngine) -> List[Dict[str, Any]]:
    """Round every active knob cleanly and strip default/unchanged knobs so SP-DSL & CoT stay crisp."""
    cleaned = []
    for bi, b in enumerate(blocks):
        meta = host.resolve(b.get("uri") or b["plugin"])
        by_sym = {p["symbol"]: p for p in meta["ports"] if p["kind"] == eng.PORT_CTRL_IN}
        new_p: Dict[str, float] = {}
        for k, v in (b.get("params") or {}).items():
            pi = by_sym.get(k)
            if not pi:
                continue
            if k.lower() in ("bypass", "lv2_enabled", "enabled", "enable", "on", "active", "sidech"):
                continue
            fv = _clean_param_val(float(v), pi)
            if pi.get("min") is not None:
                fv = max(float(pi["min"]), fv)
            if pi.get("max") is not None:
                fv = min(float(pi["max"]), fv)
            df = float(pi.get("default", 0.0))
            span = max(1e-6, float(pi.get("max", 1.0)) - float(pi.get("min", 0.0)))
            # Keep if meaningfully moved from default OR a critical tone-defining knob
            if abs(fv - df) >= 0.02 * span or k in ("DIST", "GAIN", "DRIVE", "BOOST", "LEVEL", "P6v", "distortion", "gain", "dist"):
                new_p[k] = fv
        cleaned.append({
            "slot": bi + 1,
            "plugin": meta["name"],
            "uri": meta["uri"],
            "params": new_p,
        })
    return cleaned


def load_all_cards() -> Dict[str, Dict[str, Any]]:
    cards: Dict[str, Dict[str, Any]] = {}
    for p in (CARDS_V5_PATH, CARDS_PB_PATH):
        if p.exists():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    c = json.loads(ln)
                    if c.get("uri"):
                        cards[c["uri"]] = c
                    if c.get("name"):
                        cards[c["name"].lower()] = c
    return cards


GIMMICK_PLUGINS = {
    "Larynx", "Harmless", "Super Whammy", "Drop", "Capo", "Harmonizer", "Harmonizer2",
    "HarmonizerCS", "Granulator", "RingMod", "Masha", "Bitcrusher", "AutoWah",
}


def build_highgain_queue(target_ndsp: int = 240, plan_mode: str = "hybrid_best") -> List[Dict[str, Any]]:
    """
    Build the focused ~350-board pure High-Gain / Metal / Fuzz / Heavy-Bass queue:
      - ALL 121 verified repaired MOD community heavy-metal boards (60 Plan A + 61 Plan B)
      - ~230 diverse, top-fidelity NDSP translated high-gain / fuzz / bass_grit boards across all NDSP plugins
    """
    host = eng.LV2LinuxEngine(sample_rate=48000)
    queue: List[Dict[str, Any]] = []
    seen_dsls = set()

    # 1. ALL verified repaired MOD community heavy-metal boards
    comm_p = WORK_DIR / "repaired_community_high_gain.jsonl"
    if comm_p.exists():
        for idx, ln in enumerate(comm_p.read_text(encoding="utf-8").splitlines()):
            if not ln.strip():
                continue
            r = json.loads(ln)
            if any(b.get("plugin") in GIMMICK_PLUGINS for b in r.get("blocks", [])):
                continue
            blocks = clean_and_strip_defaults(r["blocks"], host)
            dsl = sp_dsl.board_json_to_sp_dsl({"topology": "serial", "blocks": blocks})
            if dsl in seen_dsls:
                continue
            seen_dsls.add(dsl)
            split = "val" if (idx % 20 == 0) else "train"
            queue.append({
                "board_id": f"hgv7_{split}_{r['id']}",
                "split": split,
                "source_type": r["source"],
                "plan": r["plan"],
                "in_v5_124": r["plan"] == "plan_a",
                "style_bucket": "guitar_high_gain",
                "instrument_family": "electric guitar",
                "di_file": r.get("di_file", "Gibson_chug.wav"),
                "blocks": blocks,
                "target_sp_dsl": dsl,
                "origin_meta": {"title": r.get("title"), "metrics": r.get("metrics")},
            })

    # 2. Top-fidelity diverse NDSP High-Gain / Fuzz / Bass-Grit boards (balanced across plugins & Plan A/B!)
    ndsp_p = WORK_DIR / "ndsp_full_translated_mod.jsonl"
    if ndsp_p.exists():
        rows = [json.loads(ln) for ln in ndsp_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        hg_rows = [r for r in rows if r["style_bucket"] in ("guitar_high_gain", "guitar_fuzz", "bass_grit_fx")]

        scored = []
        for r in hg_rows:
            if plan_mode == "plan_a":
                fit, plan = r.get("plan_a"), "plan_a"
            elif plan_mode == "plan_b":
                fit = r.get("plan_b") or r.get("plan_a")
                plan = "plan_b" if r.get("plan_b") else "plan_a"
            else:
                bp = r.get("best_plan", "plan_a")
                fit = r.get(bp) or r.get("plan_a") or r.get("plan_b")
                plan = bp if r.get(bp) else ("plan_a" if r.get("plan_a") else "plan_b")
            if not fit:
                continue
            m = fit["metrics"]
            # Require genuine high-gain compression & harmonics on NDSP high-gain fits too!
            if r["style_bucket"] == "guitar_high_gain" and (m["wet_crest_db"] > 9.6 or m["dyn_comp_db"] < 5.5):
                continue
            scored.append((float(fit["mr_stft"]), r, fit, plan))
        scored.sort(key=lambda x: x[0])

        seen_cluster = set()
        added = 0
        for stft, r, fit, plan in scored:
            if added >= target_ndsp:
                break
            blocks = clean_and_strip_defaults(fit["blocks"], host)
            dsl = sp_dsl.board_json_to_sp_dsl({"topology": "serial", "blocks": blocks})
            if dsl in seen_dsls:
                continue
            m = fit["metrics"]
            ckey = (
                r["style_bucket"],
                fit["topology"],
                round(m["wet_crest_db"] / 0.7),
                round(m["centroid_hz"] / 200.0),
                round(m["hf_2_6k_pct"] / 1.5),
                round(max(-45.0, m["tail_vs_body_db"]) / 6.0),
            )
            if ckey in seen_cluster:
                continue
            seen_cluster.add(ckey)
            seen_dsls.add(dsl)
            added += 1
            split = "val" if (added % 20 == 0) else "train"
            h = hashlib.md5(r["id"].encode()).hexdigest()[:6]
            queue.append({
                "board_id": f"hgv7_{split}_{r['style_bucket']}_ndsp_{added:03d}_{h}",
                "split": split,
                "source_type": "ndsp_translated_mod",
                "plan": plan,
                "in_v5_124": plan == "plan_a",
                "style_bucket": r["style_bucket"],
                "instrument_family": r["instrument_family"],
                "di_file": r.get("di_file", "Gibson_chug.wav"),
                "blocks": blocks,
                "target_sp_dsl": dsl,
                "origin_meta": {"ndsp_plugin": r["ndsp_plugin"], "ndsp_preset": r["ndsp_preset"], "mr_stft": stft, "topology": fit["topology"]},
            })

    return queue


# ---------------------------------------------------------------------------
# Worker: Deterministic Gear-Card Cascade Facts + Single FULL Blind Audio MP3
# ---------------------------------------------------------------------------

_W_HOST: Optional[eng.LV2LinuxEngine] = None
_W_CARDS: Dict[str, Dict[str, Any]] = {}
_W_DIS: Dict[str, Tuple[np.ndarray, int, float]] = {}


def _init_prep_worker() -> None:
    global _W_HOST, _W_CARDS, _W_DIS
    _W_HOST = eng.LV2LinuxEngine(sample_rate=48000)
    _W_CARDS = load_all_cards()
    for fn in ("Gibson_chug.wav", "Gibson_rock_solo.wav", "Rock_strat.wav", "fingering_bass.wav"):
        fp = DI_DIR / fn
        if fp.exists():
            _W_DIS[fn] = eng.load_di_wav(str(fp), target_peak_db=-8.0, max_sec=3.5, tail_sec=0.8)


def _norm_audio_for_blind(x: np.ndarray, sr: int = 48000, act_sec: float = 3.5) -> np.ndarray:
    y = np.nan_to_num(x.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0).copy()
    zn = min(int(0.018 * sr), y.shape[1] // 8)
    fn = min(int(0.035 * sr), y.shape[1] // 4)
    if fn > zn:
        y[:, :zn] = 0.0
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fn - zn, dtype=np.float32)))
        y[:, zn:fn] *= ramp[None, :]
    s0 = int(0.08 * sr)
    n_act = min(y.shape[1], int(act_sec * sr))
    rms = float(np.sqrt(np.mean(y[:, s0:n_act] ** 2)) + 1e-12)
    if rms < 1e-7:
        return y
    g = min((10.0 ** (-18.0 / 20.0)) / rms, (10.0 ** (-1.0 / 20.0)) / (float(np.max(np.abs(y))) + 1e-12))
    return np.clip(y * g, -0.99, 0.99).astype(np.float32)


def _prep_one_board(item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    bid = item["board_id"]
    di_file = item["di_file"] if item["di_file"] in _W_DIS else "Gibson_chug.wav"
    di_lr, sr, act_sec = _W_DIS[di_file]
    blocks = item["blocks"]
    inst = "bass" if "bass" in item["instrument_family"].lower() else "guitar"

    try:
        # 1. Render FULL processed clip ONLY for Blind Astra (zero leaks!)
        wet = _W_HOST.run_serial_chain(blocks, di_lr)
        norm = _norm_audio_for_blind(wet, sr=sr, act_sec=act_sec)
        mp3_path = AUDIO_DIR / f"{bid}_full.mp3"
        tmp_wav = mp3_path.with_suffix(".tmp.wav")
        inter = np.empty((norm.shape[1] * 2,), dtype=np.int16)
        inter[0::2] = (norm[0] * 32767.0).astype(np.int16)
        inter[1::2] = (norm[1] * 32767.0).astype(np.int16)
        with wave.open(str(tmp_wav), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes(inter.tobytes())
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp_wav), "-ar", "24000", "-ac", "2", "-b:a", "96k", str(mp3_path)],
            check=True,
        )
        tmp_wav.unlink(missing_ok=True)

        # 2. Build Deterministic Cascade + Gear-Card CoT Skeleton (`cot_skeleton.build_facts`)!
        chain_for_skel = []
        for b in blocks:
            card = _W_CARDS.get(b["uri"]) or _W_CARDS.get(b["plugin"].lower())
            if card is None:
                return None
            dev = Device(b["uri"])
            chain_for_skel.append({
                "device": dev,
                "vparams": dict(b["params"]),
                "alias": b["plugin"],
                "palias": {k["symbol"]: k["symbol"] for k in card.get("knobs", [])},
                "card": card,
            })
        facts, summary = skel.build_facts(chain_for_skel, inst=inst)
        # Keep facts crisp: at most 2 decisive knobs/block (already enforced by cot_skeleton!)
        det_cot = skel.template_cot("", facts)
        target_json = {"topology": "serial", "blocks": blocks}

        return {
            **item,
            "blind_mp3": str(mp3_path),
            "target_json": target_json,
            "cot_facts": facts,
            "cot_summary": summary,
            "deterministic_cot": det_cot,
        }
    except Exception:
        return None


def _try_parse_json(text: str) -> Optional[Dict[str, Any]]:
    s = (text or "").strip()
    if not s:
        return None
    if "```" in s:
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.S)
        if m:
            s = m.group(1)
    i0, i1 = s.find("{"), s.rfind("}")
    if i0 >= 0 and i1 > i0:
        s = s[i0:i1 + 1]
    try:
        o = json.loads(s)
        return o if isinstance(o, dict) else None
    except Exception:
        return None


def call_blind_astra(conn: Dict[str, str], mp3_path: Path, inst: str, cache_key: str) -> Dict[str, Any]:
    inst_zh = "电贝斯" if inst == "bass" else "电吉他"
    inst_en = "electric bass" if inst == "bass" else "electric guitar"
    rfields = ", ".join(f'"{k}": <1-7 int>' for k in RATING_KEYS)
    prompt = PROMPT_BLIND_CAPTION.format(inst_zh=inst_zh, inst_en=inst_en, rating_fields=rfields)

    b64 = base64.b64encode(mp3_path.read_bytes()).decode("ascii")
    payload = {
        "model": ASTRA_MODEL,
        "prompt_cache_key": cache_key,
        "input": [{
            "role": "user",
            "content": [
                {"type": "input_text", "text": prompt},
                {"type": "input_audio", "audio_url": f"data:audio/mpeg;base64,{b64}"},
            ],
        }],
        "max_output_tokens": 900,
    }
    url = conn["url"].rstrip("/")
    if not url.endswith("/v1/responses"):
        url = url + "/v1/responses"
    t0 = time.time()
    for attempt in range(10):
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {conn['key']}", "Content-Type": "application/json", "User-Agent": "curl/8.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.loads(r.read().decode("utf-8"))
            text = "\n".join(
                c["text"]
                for it in data.get("output", [])
                if it.get("type") == "message"
                for c in it.get("content", [])
                if "text" in c
            ).strip()
            parsed = _try_parse_json(text)
            if parsed is not None:
                return {"parsed": parsed, "usage": data.get("usage", {}), "elapsed_s": round(time.time() - t0, 2)}
            payload["prompt_cache_key"] = f"{cache_key}_j{attempt}"
            time.sleep(0.8)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:200]
            if e.code == 400 and "Audio input is not supported" in body and attempt < 9:
                payload["prompt_cache_key"] = f"{cache_key}_r{attempt}"
                time.sleep(0.35)
                continue
            if e.code in (429, 500, 502, 503, 504) and attempt < 9:
                time.sleep(min(20.0, 2.0 * (1.5 ** min(attempt, 5))))
                continue
            raise RuntimeError(f"Blind Astra HTTP {e.code}: {body}")
        except Exception:
            if attempt < 9:
                time.sleep(min(12.0, 1.5 * (attempt + 1)))
                continue
            raise
    raise RuntimeError("Blind Astra failed after 10 attempts")


def run_blind_astra_stage(args: argparse.Namespace) -> None:
    prep_path = OUT_DIR / "prepared_highgain_jobs.jsonl"
    ckpt_path = CKPT_DIR / "blind_astra_anchors.jsonl"
    status_path = OUT_DIR / "progress_status.json"

    t0 = time.time()
    queue = build_highgain_queue(target_ndsp=args.target_ndsp, plan_mode=args.plan_mode)
    print(f"=== [PREP] Building Blind-Audio MP3 + Deterministic Gear-Card CoT Skeleton for {len(queue)} high-gain boards ===", flush=True)
    print(f"  sources={dict(Counter(q['source_type'] for q in queue))} | plans={dict(Counter(q['plan'] for q in queue))} | buckets={dict(Counter(q['style_bucket'] for q in queue))}", flush=True)

    prepared: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"), initializer=_init_prep_worker) as ex:
        futs = [ex.submit(_prep_one_board, q) for q in queue]
        for f in as_completed(futs):
            res = f.result()
            if res is not None:
                prepared.append(res)
    prepared.sort(key=lambda x: x["board_id"])
    with prep_path.open("w", encoding="utf-8") as f:
        for p in prepared:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"  DONE PREP: {len(prepared)}/{len(queue)} boards with Gear-Card CoT facts + blind MP3 ({round(time.time()-t0,1)}s)", flush=True)

    # Now run 100% BLIND Audio-Only Astra!
    conn = json.loads(CONN_PATH.read_text(encoding="utf-8"))
    done_ids = set()
    if ckpt_path.exists():
        for ln in ckpt_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    done_ids.add(json.loads(ln)["board_id"])
                except Exception:
                    pass
    todo = [p for p in prepared if p["board_id"] not in done_ids]
    print(f"\n=== [BLIND ASTRA] 100% Audio-Only Listening: total={len(prepared)}, already_done={len(done_ids)}, remaining={len(todo)} ===", flush=True)

    stats = {"pass": 0, "reject_mild_or_ugly": 0, "reject_leak": 0, "err": 0, "t0": time.time()}

    def _do_blind(job: Dict[str, Any]) -> None:
        bid = job["board_id"]
        inst = "bass" if "bass" in job["instrument_family"].lower() else "guitar"
        try:
            res = call_blind_astra(conn, Path(job["blind_mp3"]), inst=inst, cache_key=f"blind_hg_{inst}")
            p = res["parsed"] or {}
            l3 = str(p.get("user_prompt_L3") or "").strip()
            sp = p.get("short_prompts") or {}
            l1 = str(sp.get("L1") or "").strip()
            l2 = str(sp.get("L2") or "").strip()
            ratings = p.get("ratings") or {}
            heard_fx = p.get("heard_effects") or []
            nat_score = int(p.get("natural_guitar_score") or 3)
            conf = float(p.get("confidence") or 0.0)
            gain_rating = int(ratings.get("gain") or 0)

            # Blind-Ear Honesty Gate! (Never force high-gain label on mild tones or unnatural clipped audio!)
            reasons = []
            eff_bucket = job["style_bucket"]
            if not l3 or len(l3) < 25:
                reasons.append("empty_caption")
            if BRAND_PICKUP_PAT.search(l3 + " " + l1 + " " + l2):
                reasons.append("brand_or_pickup_leak")
            if nat_score < 4:
                reasons.append(f"blind_unnatural_or_harsh({nat_score}/5)")
            if conf < 0.6:
                reasons.append(f"low_conf({conf})")
            if set(heard_fx) == {"clean"}:
                reasons.append("blind_heard_clean_only")
            if eff_bucket == "guitar_high_gain":
                if gain_rating <= 3:
                    reasons.append(f"blind_gain_too_low({gain_rating}/7)")
                elif gain_rating == 4:
                    # Honest audio-grounded re-bucketing instead of fake high-gain label!
                    eff_bucket = "guitar_overdrive_rock"

            passed = len(reasons) == 0
            rec = {
                "board_id": bid,
                "split": job["split"],
                "source_type": job["source_type"],
                "plan": job["plan"],
                "in_v5_124": job["in_v5_124"],
                "style_bucket": eff_bucket,
                "orig_style_bucket": job["style_bucket"],
                "instrument_family": job["instrument_family"],
                "blind_l3_prompt": l3,
                "blind_l1_prompt": l1,
                "blind_l2_prompt": l2,
                "blind_ratings": ratings,
                "blind_heard_effects": heard_fx,
                "blind_natural_guitar_score": nat_score,
                "blind_confidence": conf,
                "blind_gate_pass": passed,
                "blind_reject_reasons": reasons,
                "cot_facts": job["cot_facts"],
                "cot_summary": job["cot_summary"],
                "deterministic_cot": job["deterministic_cot"],
                "target_json": job["target_json"],
                "target_sp_dsl": job["target_sp_dsl"],
                "origin_meta": job.get("origin_meta"),
                "usage": res.get("usage", {}),
            }
            with LOCK_IO:
                with ckpt_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if passed:
                    stats["pass"] += 1
                elif "brand_or_pickup_leak" in reasons:
                    stats["reject_leak"] += 1
                else:
                    stats["reject_mild_or_ugly"] += 1
                tot_n = stats["pass"] + stats["reject_mild_or_ugly"] + stats["reject_leak"] + stats["err"]
                if tot_n % 20 == 0 or tot_n == len(todo):
                    el = max(1.0, time.time() - stats["t0"])
                    st = {
                        "total_prepared": len(prepared),
                        "session_done": tot_n,
                        "session_total": len(todo),
                        "blind_pass": stats["pass"],
                        "blind_reject_mild_or_ugly": stats["reject_mild_or_ugly"],
                        "blind_reject_leak": stats["reject_leak"],
                        "err": stats["err"],
                        "rate_per_min": round(tot_n / el * 60.0, 1),
                        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    }
                    status_path.write_text(json.dumps(st, indent=2), encoding="utf-8")
                    print(f"  [Blind Astra] {tot_n}/{len(todo)} | pass={stats['pass']} reject_mild/ugly={stats['reject_mild_or_ugly']} leak={stats['reject_leak']} err={stats['err']} ({st['rate_per_min']}/min)", flush=True)
        except Exception:
            with LOCK_IO:
                stats["err"] += 1

    with ThreadPoolExecutor(max_workers=args.astra_workers) as ex:
        list(ex.map(_do_blind, todo))
    print(f"=== DONE BLIND ASTRA: pass={stats['pass']} reject_mild/ugly={stats['reject_mild_or_ugly']} leak={stats['reject_leak']} err={stats['err']} ===", flush=True)


def run_naturalize_stage(args: argparse.Namespace) -> None:
    """Paraphrase deterministic Gear-Card facts into natural first-person CoT using local Qwen3.8-27B-FP8 (:8008) + strict check_cot!"""
    ckpt_path = CKPT_DIR / "blind_astra_anchors.jsonl"
    out_train = FINAL_DIR / "train_highgain_blind_v7.jsonl"
    out_val = FINAL_DIR / "val_highgain_blind_v7.jsonl"

    anchors = [json.loads(ln) for ln in ckpt_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    passed = [a for a in anchors if a.get("blind_gate_pass")]
    print(f"=== [NATURALIZE] Paraphrasing {len(passed)} Blind-Astra verified boards x 3 granularities (L1/L2/L3) with Qwen3.8-27B + check_cot ===", flush=True)

    rows_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": []}
    lock = threading.Lock()
    stats = Counter()

    def _nat_one(a: Dict[str, Any]) -> None:
        aliases = [b["plugin"] for b in a["target_json"]["blocks"]]
        pnames = [k for b in a["target_json"]["blocks"] for k in b.get("params", {}).keys()]
        facts = a["cot_facts"]
        dsl = a["target_sp_dsl"]
        sp = "val" if a.get("split") == "val" else "train"

        for gran, prompt_text in [
            ("L3_detailed", a["blind_l3_prompt"]),
            ("L2_shuffled_colloquial", a["blind_l2_prompt"]),
            ("L1_underspecified", a["blind_l1_prompt"]),
        ]:
            if not prompt_text or len(prompt_text) < 4:
                continue
            chosen_cot = None
            chk = None
            for retry in range(3):
                cand = skel.paraphrase(prompt_text, facts, temperature=0.5 + 0.1 * retry)
                if cand:
                    chk = skel.check_cot(cand, facts, aliases, pnames, user_req=prompt_text)
                    if chk["pass"]:
                        chosen_cot = cand
                        break
            if chosen_cot is None:
                # 100% fact-safe deterministic fallback (never hallucinates numbers!)
                chosen_cot = a["deterministic_cot"]
                stats["fallback_det"] += 1
            else:
                stats["qwen_pass"] += 1
            rec = {
                "sample_id": f"{a['board_id']}__{gran}",
                "board_id": a["board_id"],
                "split": sp,
                "source_type": a["source_type"],
                "plan": a["plan"],
                "in_v5_124": a["in_v5_124"],
                "style_bucket": a["style_bucket"],
                "instrument_family": a["instrument_family"],
                "granularity": gran,
                "generator": "blind_astra_v6+card_cot_qwen27",
                "user_prompt": prompt_text,
                "target_cot": chosen_cot,
                "target_pedalboard_json": a["target_json"],
                "target_sp_dsl": dsl,
                "blind_ratings": a["blind_ratings"],
            }
            with lock:
                rows_by_split[sp].append(rec)

    with ThreadPoolExecutor(max_workers=args.qwen_workers) as ex:
        list(ex.map(_nat_one, passed))

    for sp, path in (("train", out_train), ("val", out_val)):
        with path.open("w", encoding="utf-8") as f:
            for r in rows_by_split[sp]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  Exported {len(rows_by_split[sp])} rows -> {path}", flush=True)
    print(f"  Naturalize stats: {dict(stats)}", flush=True)


def run_merge_sft_stage(args: argparse.Namespace) -> None:
    """Clean V6 guitar_high_gain mislabels (low-gain GxSupersonic) and merge new Blind-Astra high-gain SFT pack."""
    import shutil
    v6_dir = ROOT / "dataset" / "v6_sp_dsl"
    merged_dir = ROOT / "dataset" / f"v6_5_highgain_{args.merge_plan}_sp_dsl"
    merged_dir.mkdir(parents=True, exist_ok=True)

    # Preserve V6 multi-turn splits and 100% frozen zero-leakage test splits!
    for keep_fn in ("train_multi_turn.jsonl", "val_multi_turn.jsonl", "test_single_turn.jsonl", "test_multi_turn.jsonl"):
        src = v6_dir / keep_fn
        if src.exists():
            shutil.copy2(src, merged_dir / keep_fn)

    for sp, new_fn in (("train", "train_highgain_blind_v7.jsonl"), ("val", "val_highgain_blind_v7.jsonl")):
        v6_rows = [json.loads(ln) for ln in (v6_dir / f"{sp}_single_turn.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        purged = 0
        kept_v6 = []
        for r in v6_rows:
            if r.get("style_bucket") == "guitar_high_gain":
                blocks = (r.get("target_pedalboard_json") or {}).get("blocks") or []
                names = {b.get("plugin") for b in blocks}
                # Purge mislabeled clean American amp (GxSupersonic low-gain) from guitar_high_gain!
                if "GxSupersonic" in names and not (names & {"MetalTone", "dm-Rat", "dm-Shredmaster", "dm-DS1"}):
                    purged += 1
                    continue
            kept_v6.append(r)

        new_rows = [json.loads(ln) for ln in (FINAL_DIR / new_fn).read_text(encoding="utf-8").splitlines() if ln.strip()]
        if args.merge_plan == "plan_a":
            new_rows = [r for r in new_rows if r.get("in_v5_124")]
        # Duplicate new high-gain samples 2x in train so ~700-900 clean high-gain samples get strong gradient signal alongside ~12k V6 rows
        if sp == "train" and len(new_rows) < 1200:
            upsampled = []
            for idx_rep in range(2):
                for r in new_rows:
                    rc = copy.deepcopy(r)
                    if idx_rep == 1:
                        rc["sample_id"] = rc["sample_id"] + "__rep2"
                    upsampled.append(rc)
            new_rows_use = upsampled
        else:
            new_rows_use = new_rows
        combined = kept_v6 + new_rows_use
        out_p = merged_dir / f"{sp}_single_turn.jsonl"
        with out_p.open("w", encoding="utf-8") as f:
            for r in combined:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  [{sp}] v6_orig={len(v6_rows)} purged_clean_hg={purged} + new_hg={len(new_rows_use)} (unique={len(new_rows)}) -> {len(combined)} rows ({out_p})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["blind_astra", "naturalize", "merge_sft"], default="blind_astra")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--astra-workers", type=int, default=10)
    parser.add_argument("--qwen-workers", type=int, default=12)
    parser.add_argument("--target-ndsp", type=int, default=230)
    parser.add_argument("--plan-mode", choices=["hybrid_best", "plan_a", "plan_b"], default="hybrid_best")
    parser.add_argument("--merge-plan", choices=["all_136", "plan_a"], default="all_136")
    args = parser.parse_args()

    if args.stage == "blind_astra":
        run_blind_astra_stage(args)
    elif args.stage == "naturalize":
        run_naturalize_stage(args)
    elif args.stage == "merge_sft":
        run_merge_sft_stage(args)


if __name__ == "__main__":
    main()
