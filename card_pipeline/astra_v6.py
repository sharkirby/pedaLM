"""Astra v6 annotation pipeline (blind, audio-only).

Changes vs V5 (stage3_distill_factory.py):
  * Astra NEVER sees board JSON, plugin names, parameter values or json_diff (V5 gave it the exact diff
    -> post-hoc rationalisation). It only hears audio and returns perceptual text + structured ratings.
  * CoT is no longer written by Astra. CoT comes from card facts (cot_skeleton.py) + local paraphrase.
  * Every Astra output is validated against measurement (lexicon.check_delta / schema / leak checks)
    before it can enter a dataset.

  python astra_v6.py prepare --task blind_caption --split train --n 200
  python astra_v6.py prepare --task blind_delta   --split train --n 200
  python astra_v6.py run      --task blind_delta  [--live] [--limit 20] [--workers 6]   # dry-run unless --live AND ASTRA_API_KEY
  python astra_v6.py validate --task blind_delta
"""
import argparse
import base64
import json
import os
import random
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from common import OUT, RAW_V5, SR, DI_DIR, eng, engine, load_jsonl, dump_jsonl
from lexicon import parse_text_attrs, check_delta, desc_attrs, ATTR_JND

ASTRA_URL = os.environ.get("ASTRA_API_URL", "https://api.openai.com/v1/responses")
ASTRA_MODEL = os.environ.get("ASTRA_MODEL", "gpt-6.3-astra")
A_DIR = OUT / "astra_v6"
RATING_KEYS = ["brightness", "warmth", "low_weight", "low_tightness", "mid_bite", "gain", "compression", "space", "echo", "modulation", "width", "attack_clarity"]
DELTA_KEYS = ["brightness", "low_weight", "mid_bite", "gain", "compression", "space", "width", "modulation"]

PROMPT_CAPTION = """You will hear ONE processed electric guitar or electric bass clip (instrument: {inst_zh}). You get NO information about the effects used; judge ONLY by listening.
Return STRICT JSON (no markdown):
{{"user_prompt_L3": "<80-140 Chinese chars: how a musician would request exactly this tone; describe what you HEAR (timbre, gain, dynamics, space, modulation). No brand names, no pickup types, no plugin/effect product names, no numbers>",
 "short_prompts": {{"L1": "<4-10 Chinese chars>", "L2": "<12-26 Chinese chars, colloquial>"}},
 "ratings": {{{rating_fields}}},
 "heard_effects": ["subset of: clean, overdrive, distortion, fuzz, compression, eq, wah/filter, chorus, flanger, phaser, tremolo, vibrato, pitch, delay, reverb"],
 "confidence": <0-1>}}
Ratings are 1-7 absolute scales relative to typical {inst_en} tones (4 = typical)."""

PROMPT_DELTA = """You will hear TWO versions of the same {inst_en} phrase: version A (after ONE beep) then version B (after TWO beeps). You get NO information about what was changed; judge ONLY by listening.
Return STRICT JSON (no markdown):
{{"audible": <true/false>,
 "change_description": "<one Chinese sentence: what changed from A to B, perceptually>",
 "user_followup": "<8-28 Chinese chars: a natural colloquial request a musician would type while hearing A, so that the engineer produces B. Only ask for changes you actually hear. No brands, pickups, plugin names, numbers>",
 "alt_followups": ["<paraphrase, same requested changes>", "<paraphrase, same requested changes>"],
 "attr_deltas": {{{delta_fields}}},
 "confidence": <0-1>}}
attr_deltas: integer -3..+3 = change from A to B (0 = no audible change in that attribute)."""


def _inst(rec):
    return "bass" if "bass" in rec.get("instrument_family", "").lower() else "guitar"


def _di(inst: str, style: str = ""):
    fn = "Composite_probe_bass.wav" if inst == "bass" else ("Composite_probe_gibson.wav" if style in ("guitar_high_gain", "guitar_fuzz") else "Composite_probe_strat.wav")
    return eng.load_di_wav(str(DI_DIR / fn), max_sec=3.0, tail_sec=1.0)


def _beeps(n: int) -> np.ndarray:
    t = np.arange(int(0.09 * SR)) / SR
    b = (0.25 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    gap = np.zeros(int(0.08 * SR), np.float32)
    return np.concatenate(sum([[b, gap] for _ in range(n)], []) + [np.zeros(int(0.25 * SR), np.float32)])


def _norm(y: np.ndarray, target_rms_db: float = -20.0) -> np.ndarray:
    rms = float(np.sqrt(np.mean(y ** 2)) + 1e-9)
    y = y * (10 ** (target_rms_db / 20) / rms)
    pk = float(np.max(np.abs(y)) + 1e-9)
    return (y / pk * 0.95) if pk > 0.95 else y


def _write_mp3(lr: np.ndarray, path: Path):
    import soundfile as sf
    path.parent.mkdir(parents=True, exist_ok=True)
    wav = path.with_suffix(".wav")
    sf.write(str(wav), lr.T, SR, subtype="PCM_16")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-b:a", "160k", str(path)], check=True)
    wav.unlink(missing_ok=True)


def _render(board, inst, style):
    x, _, act = _di(inst, style)
    y = engine().run_serial_chain(board["blocks"], x)
    return y, eng.compute_guitar_psychoacoustics(y, SR, act)


def prepare(task: str, split: str, n: int, seed: int):
    rng = random.Random(seed)
    rows = []
    if task == "blind_caption":
        recs = load_jsonl(RAW_V5 / f"{split}_single_turn.jsonl")
        by_board = {}
        for r in recs:
            by_board.setdefault(r["board_id"], r)
        pick = rng.sample(list(by_board.values()), min(n, len(by_board)))
        for r in pick:
            inst = _inst(r)
            y, d = _render(r["target_pedalboard_json"], inst, r.get("style_bucket", ""))
            mp3 = A_DIR / "audio" / f"{r['board_id']}.mp3"
            _write_mp3(np.vstack([_norm(y[0]), _norm(y[1])]), mp3)
            prompt = PROMPT_CAPTION.format(inst_zh="电贝斯" if inst == "bass" else "电吉他", inst_en=inst,
                                           rating_fields=", ".join(f'"{k}": <1-7>' for k in RATING_KEYS))
            rows.append({"id": r["board_id"], "task": task, "split": split, "inst": inst, "audio": str(mp3), "prompt": prompt, "measured": d})
    elif task == "blind_delta":
        recs = load_jsonl(RAW_V5 / f"{split}_multi_turn.jsonl")
        for r in rng.sample(recs, min(n, len(recs))):
            inst = _inst(r)
            ya, da = _render(r["prev_pedalboard_json"], inst, r.get("style_bucket", ""))
            yb, db = _render(r["updated_pedalboard_json"], inst, r.get("style_bucket", ""))
            g = 10 ** ((-20 - da["rms_db"]) / 20)  # same gain for A and B: loudness differences stay audible but bounded
            gb = 10 ** ((-20 - db["rms_db"]) / 20)
            g2 = np.sqrt(g * gb)
            sil = np.zeros(int(0.6 * SR), np.float32)
            chans = [np.concatenate([_beeps(1), np.clip(ya[c] * g2, -0.95, 0.95), sil, _beeps(2), np.clip(yb[c] * g2, -0.95, 0.95)]) for c in (0, 1)]
            mp3 = A_DIR / "audio" / f"{r['pair_id']}_AB.mp3"
            _write_mp3(np.vstack(chans), mp3)
            prompt = PROMPT_DELTA.format(inst_en=inst, delta_fields=", ".join(f'"{k}": <-3..3>' for k in DELTA_KEYS))
            rows.append({"id": r["pair_id"], "task": task, "split": split, "inst": inst, "audio": str(mp3), "prompt": prompt,
                         "measured_before": da, "measured_after": db, "v5_followup": r["user_followup"]})
    dump_jsonl(rows, A_DIR / f"{task}_{split}_requests.jsonl")
    print(f"prepared {len(rows)} {task} requests -> {A_DIR / f'{task}_{split}_requests.jsonl'}")


def _parse_json(text: str) -> Optional[Dict[str, Any]]:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def call_astra(prompt: str, mp3: Path, cache_key: str, key: str, max_tokens: int = 1200) -> Dict[str, Any]:
    b64 = base64.b64encode(mp3.read_bytes()).decode("ascii")
    payload = {"model": ASTRA_MODEL, "prompt_cache_key": cache_key, "max_output_tokens": max_tokens,
               "input": [{"role": "user", "content": [{"type": "input_text", "text": prompt},
                                                     {"type": "input_audio", "audio_url": f"data:audio/mpeg;base64,{b64}"}]}]}
    for attempt in range(8):
        req = urllib.request.Request(ASTRA_URL, data=json.dumps(payload).encode("utf-8"),
                                     headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "curl/8.0"})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                data = json.loads(r.read().decode("utf-8"))
            text = "\n".join(c["text"] for it in data.get("output", []) if it.get("type") == "message" for c in it.get("content", []) if "text" in c)
            parsed = _parse_json(text)
            if parsed is None and attempt < 7:
                payload["prompt_cache_key"] = f"{cache_key}_j{attempt}"
                continue
            return {"parsed": parsed, "raw": text[:4000], "usage": data.get("usage", {}), "attempts": attempt + 1}
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < 7:
                time.sleep(min(25.0, 2.0 * 1.5 ** attempt)); continue
            return {"parsed": None, "error": f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:200]}"}
        except Exception as e:
            if attempt < 7:
                time.sleep(2.0 * (attempt + 1)); continue
            return {"parsed": None, "error": str(e)[:200]}
    return {"parsed": None, "error": "exhausted"}


def run(task: str, split: str, live: bool, limit: int, workers: int):
    reqs = load_jsonl(A_DIR / f"{task}_{split}_requests.jsonl")[: limit or None]
    key = os.environ.get("ASTRA_API_KEY", "")
    out_p = A_DIR / f"{task}_{split}_responses.jsonl"
    if not (live and key):
        dry = [{"id": r["id"], "prompt_chars": len(r["prompt"]), "audio": r["audio"], "audio_kb": round(Path(r["audio"]).stat().st_size / 1024, 1),
                "prompt_preview": r["prompt"][:300]} for r in reqs]
        dump_jsonl(dry, A_DIR / f"{task}_{split}_dryrun.jsonl")
        print(f"DRY-RUN ({'no --live' if not live else 'ASTRA_API_KEY not set'}): {len(dry)} requests, "
              f"avg audio {np.mean([d['audio_kb'] for d in dry]):.0f} KB -> {A_DIR / f'{task}_{split}_dryrun.jsonl'}")
        return
    done = {r["id"] for r in load_jsonl(out_p)} if out_p.exists() else set()
    todo = [r for r in reqs if r["id"] not in done]
    lock = threading.Lock()

    def one(r):
        res = call_astra(r["prompt"], Path(r["audio"]), f"v6_{task}_{r['id']}", key)
        with lock, open(out_p, "a", encoding="utf-8") as f:
            f.write(json.dumps({"id": r["id"], **res}, ensure_ascii=False) + "\n")
        return res.get("parsed") is not None

    with ThreadPoolExecutor(workers) as ex:
        ok = sum(ex.map(one, todo))
    print(f"live: {ok}/{len(todo)} parsed -> {out_p}")


LEAK = re.compile(r"(fender|strat|gibson|les ?paul|芬达|吉布森|单线圈|双线圈|拾音器|Gx[A-Z]|dm-|TAP |C\* |Dragonfly|Invada|Zam)", re.I)


def validate(task: str, split: str):
    reqs = {r["id"]: r for r in load_jsonl(A_DIR / f"{task}_{split}_requests.jsonl")}
    resp = load_jsonl(A_DIR / f"{task}_{split}_responses.jsonl")
    acc, rej = [], []
    for x in resp:
        r, p = reqs.get(x["id"]), x.get("parsed")
        reasons = []
        if not p:
            reasons.append("unparsed")
        elif task == "blind_caption":
            if not (80 <= len(p.get("user_prompt_L3", "")) <= 160):
                reasons.append("L3_length")
            if set(p.get("ratings", {})) != set(RATING_KEYS):
                reasons.append("ratings_schema")
            if LEAK.search(json.dumps(p, ensure_ascii=False)):
                reasons.append("leak")
        else:
            if not p.get("audible", True):
                reasons.append("judged_inaudible")
            fu = p.get("user_followup", "")
            if not (6 <= len(fu) <= 32) or LEAK.search(json.dumps(p, ensure_ascii=False)):
                reasons.append("followup_format_or_leak")
            dirs = {k: int(np.sign(v)) for k, v in (p.get("attr_deltas") or {}).items() if k in ATTR_JND and v}
            chk_r = check_delta(dirs, r["measured_before"], r["measured_after"])
            chk_t = check_delta(parse_text_attrs(fu), r["measured_before"], r["measured_after"])
            for a in [fu] + list(p.get("alt_followups") or []):
                if set(parse_text_attrs(a)) - set(parse_text_attrs(fu)) - set(dirs):
                    reasons.append("alt_requests_extra_attrs"); break
            if not chk_r["consistent"]:
                reasons.append("ratings_vs_measurement")
            if not chk_t["consistent"]:
                reasons.append("followup_vs_measurement")
            x["checks"] = {"ratings": chk_r, "followup": chk_t}
        (rej if reasons else acc).append({**x, "reasons": reasons})
    dump_jsonl(acc, A_DIR / f"{task}_{split}_accepted.jsonl")
    dump_jsonl(rej, A_DIR / f"{task}_{split}_rejected.jsonl")
    from collections import Counter
    print(f"accepted {len(acc)} / rejected {len(rej)}; reasons: {Counter(r for x in rej for r in x['reasons']).most_common()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "run", "validate"])
    ap.add_argument("--task", choices=["blind_caption", "blind_delta"], required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare(a.task, a.split, a.n, a.seed)
    elif a.cmd == "run":
        run(a.task, a.split, a.live, a.limit, a.workers)
    else:
        validate(a.task, a.split)


if __name__ == "__main__":
    main()
