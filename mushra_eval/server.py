#!/usr/bin/env python3
"""PedaLM ISMIR MUSHRA-Style Double-Blind Listening Test Server.

Features:
- True double-blind per-session randomized slot mapping (A..F). Browser never sees
  model IDs, roles, duplicate tags, or original filenames.
- SQLite (WAL mode) + append-only JSONL backup for concurrent safe persistence.
- Session resume across browser refresh / WeChat reconnects.
- Automatic post-screening analytics (Dry/No-Edit Anchor checks, Test-Retest Q12 vs Q13,
  listening duration, speaker check) + live Researcher Admin Dashboard & CSV/JSON export.
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import random
import secrets
import sqlite3
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
BUNDLE_DIR = Path(os.environ.get("MUSHRA_BUNDLE_DIR", str(BASE_DIR / "bundle")))
AUDIO_DIR = BUNDLE_DIR / "audio"
MANIFEST_PATH = BUNDLE_DIR / "manifest.json"
DATA_DIR = Path(os.environ.get("MUSHRA_DATA_DIR", str(BASE_DIR / "data")))
STATIC_DIR = BASE_DIR / "static"

DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_DIR / "responses.db"
JSONL_PATH = DATA_DIR / "responses.jsonl"
ADMIN_KEY_PATH = DATA_DIR / "admin_key.txt"

SLOT_LETTERS = ["A", "B", "C", "D", "E", "F", "G", "H"]


def _load_or_create_admin_key() -> str:
    env_k = os.environ.get("MUSHRA_ADMIN_KEY", "").strip()
    if env_k:
        return env_k
    if ADMIN_KEY_PATH.exists():
        k = ADMIN_KEY_PATH.read_text(encoding="utf-8").strip()
        if k:
            return k
    k = secrets.token_urlsafe(18)
    ADMIN_KEY_PATH.write_text(k + "\n", encoding="utf-8")
    return k


ADMIN_KEY = _load_or_create_admin_key()
MANIFEST: Dict[str, Any] = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
Q_MAP: Dict[str, Dict[str, Any]] = {q["qid"]: q for q in MANIFEST["questions"]}


def _db() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def _init_db() -> None:
    with _db() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                created_at REAL NOT NULL,
                completed_at REAL,
                nickname TEXT,
                role_bg TEXT,
                years_playing TEXT,
                audio_gear TEXT,
                gear_type TEXT,
                rig_familiarity INTEGER,
                user_agent TEXT,
                client_ip TEXT,
                slot_map_json TEXT NOT NULL,
                excluded INTEGER DEFAULT 0,
                exclude_note TEXT DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS responses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                qid TEXT NOT NULL,
                submitted_at REAL NOT NULL,
                elapsed_ms INTEGER,
                switch_count INTEGER,
                loop_used INTEGER,
                ratings_json TEXT NOT NULL,
                listen_sec_json TEXT NOT NULL,
                comment TEXT DEFAULT '',
                UNIQUE(session_id, qid)
            );
            """
        )


_init_db()

app = FastAPI(title="PedaLM ISMIR MUSHRA Listening Study", docs_url=None, redoc_url=None)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class StartSessionReq(BaseModel):
    nickname: str = Field(default="", max_length=80)
    role_bg: str = Field(default="guitarist", max_length=64)
    years_playing: str = Field(default="2-5", max_length=32)
    gear_type: str = Field(default="headphones", max_length=32)
    audio_gear: str = Field(default="", max_length=120)
    rig_familiarity: int = Field(default=3, ge=1, le=5)


class SubmitTrialReq(BaseModel):
    qid: str
    elapsed_ms: int = Field(default=0, ge=0)
    switch_count: int = Field(default=0, ge=0)
    loop_used: bool = False
    ratings: Dict[str, Dict[str, float]]
    listen_sec: Dict[str, float] = Field(default_factory=dict)
    comment: str = Field(default="", max_length=500)


class ExcludeReq(BaseModel):
    session_id: str
    excluded: bool
    note: str = ""


def _build_slot_map(seed: int) -> Dict[str, Dict[str, str]]:
    """Map qid -> {slot_letter: sys_id} with per-session independent random shuffle."""
    rng = random.Random(seed)
    out: Dict[str, Dict[str, str]] = {}
    for q in MANIFEST["questions"]:
        sys_ids = [s["sys_id"] for s in q["stimuli"]]
        rng.shuffle(sys_ids)
        out[q["qid"]] = {SLOT_LETTERS[i]: sid for i, sid in enumerate(sys_ids)}
    return out


def _sanitize_questions(slot_map: Dict[str, Dict[str, str]]) -> List[Dict[str, Any]]:
    """Strip ALL ground-truth identifiers, roles, and duplicate flags before sending to client."""
    sanitized: List[Dict[str, Any]] = []
    # Count visible main questions per block for clean progress labels
    for idx, q in enumerate(MANIFEST["questions"]):
        slots = sorted(slot_map[q["qid"]].keys())
        sanitized.append(
            {
                "index": idx,
                "qid": q["qid"],
                "block": q["block"],
                "is_warmup": bool(q["is_warmup"]),
                "instrument": q["instrument"],
                "prompt_zh": q["prompt_zh"],
                "prompt_en": q.get("prompt_en"),
                "context_label": q["context_label"],
                "dimensions": q["dimensions"],
                "slots": slots,
            }
        )
    return sanitized


def _verify_admin(key: str) -> None:
    if not secrets.compare_digest(key or "", ADMIN_KEY):
        raise HTTPException(status_code=403, detail="Invalid admin key")


@app.get("/", response_class=HTMLResponse)
async def index_page() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/admin", response_class=HTMLResponse)
async def admin_page(key: str = Query(default="")) -> HTMLResponse:
    _verify_admin(key)
    return HTMLResponse((STATIC_DIR / "admin.html").read_text(encoding="utf-8"))


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    return {"ok": True, "study_id": MANIFEST["study_id"], "n_pages": len(MANIFEST["questions"])}


@app.get("/api/study/meta")
async def study_meta() -> Dict[str, Any]:
    return {
        "study_id": MANIFEST["study_id"],
        "title": MANIFEST["title"],
        "subtitle": MANIFEST["subtitle"],
        "blocks": MANIFEST["blocks"],
        "n_pages": len(MANIFEST["questions"]),
        "n_warmup": sum(1 for q in MANIFEST["questions"] if q["is_warmup"]),
        "n_scored": sum(1 for q in MANIFEST["questions"] if not q["is_warmup"]),
        "calibration_audio_url": "/api/calibration-audio",
    }


@app.get("/api/calibration-audio")
async def calibration_audio() -> FileResponse:
    wav_path = AUDIO_DIR / MANIFEST["calibration_audio"]
    if not wav_path.exists():
        raise HTTPException(status_code=404, detail="Calibration audio missing")
    return FileResponse(
        str(wav_path),
        media_type="audio/wav",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.post("/api/session/start")
async def start_session(req: StartSessionReq, request: Request) -> Dict[str, Any]:
    sid = secrets.token_hex(12)
    seed = secrets.randbits(63)
    slot_map = _build_slot_map(seed)
    now = time.time()
    ua = request.headers.get("user-agent", "")[:250]
    ip = request.headers.get("cf-connecting-ip") or (request.client.host if request.client else "")

    with _db() as conn:
        conn.execute(
            """
            INSERT INTO sessions (
                session_id, created_at, nickname, role_bg, years_playing,
                audio_gear, gear_type, rig_familiarity, user_agent, client_ip, slot_map_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sid,
                now,
                req.nickname.strip(),
                req.role_bg.strip(),
                req.years_playing.strip(),
                req.audio_gear.strip(),
                req.gear_type.strip(),
                int(req.rig_familiarity),
                ua,
                ip,
                json.dumps(slot_map),
            ),
        )

    return {
        "session_id": sid,
        "completed_qids": [],
        "questions": _sanitize_questions(slot_map),
        "blocks": MANIFEST["blocks"],
    }


@app.get("/api/session/{session_id}")
async def get_session(session_id: str) -> Dict[str, Any]:
    with _db() as conn:
        row = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Session not found")
        resp_rows = conn.execute(
            "SELECT qid, ratings_json FROM responses WHERE session_id = ?", (session_id,)
        ).fetchall()

    slot_map = json.loads(row["slot_map_json"])
    completed_qids = [r["qid"] for r in resp_rows]
    saved_ratings = {r["qid"]: json.loads(r["ratings_json"]) for r in resp_rows}
    return {
        "session_id": session_id,
        "nickname": row["nickname"],
        "completed_at": row["completed_at"],
        "completed_qids": completed_qids,
        "saved_ratings": saved_ratings,
        "questions": _sanitize_questions(slot_map),
        "blocks": MANIFEST["blocks"],
    }


@app.get("/api/audio/{session_id}/{qid}/{slot}")
async def get_blind_audio(session_id: str, qid: str, slot: str) -> FileResponse:
    if qid not in Q_MAP:
        raise HTTPException(status_code=404, detail="Unknown question")
    q = Q_MAP[qid]

    with _db() as conn:
        row = conn.execute("SELECT slot_map_json FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Unknown session")

    if slot == "ctx":
        fname = q["context_audio"]
    else:
        slot_map = json.loads(row["slot_map_json"])
        sys_id = slot_map.get(qid, {}).get(slot)
        if not sys_id:
            raise HTTPException(status_code=404, detail="Unknown slot")
        stim = next((s for s in q["stimuli"] if s["sys_id"] == sys_id), None)
        if not stim:
            raise HTTPException(status_code=404, detail="Stimulus missing")
        fname = stim["file"]

    wav_path = AUDIO_DIR / fname
    if not wav_path.exists():
        raise HTTPException(status_code=404, detail="Audio file missing")
    return FileResponse(
        str(wav_path),
        media_type="audio/wav",
        headers={
            "Cache-Control": "private, max-age=3600",
            "Content-Disposition": f'inline; filename="{qid}_{slot}.wav"',
        },
    )


@app.post("/api/session/{session_id}/submit")
async def submit_trial(session_id: str, req: SubmitTrialReq) -> Dict[str, Any]:
    if req.qid not in Q_MAP:
        raise HTTPException(status_code=400, detail="Unknown qid")
    q = Q_MAP[req.qid]
    valid_dims = {d["key"] for d in q["dimensions"]}

    with _db() as conn:
        srow = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        if not srow:
            raise HTTPException(status_code=404, detail="Session not found")
        slot_map = json.loads(srow["slot_map_json"])
        valid_slots = set(slot_map[req.qid].keys())

        # Validate every slot & dimension score in [0, 100]
        clean_ratings: Dict[str, Dict[str, float]] = {}
        for sl in sorted(valid_slots):
            if sl not in req.ratings:
                raise HTTPException(status_code=400, detail=f"Missing rating for slot {sl}")
            clean_ratings[sl] = {}
            for dk in valid_dims:
                if dk not in req.ratings[sl]:
                    raise HTTPException(status_code=400, detail=f"Missing dim {dk} for slot {sl}")
                v = float(req.ratings[sl][dk])
                if not (0.0 <= v <= 100.0):
                    raise HTTPException(status_code=400, detail="Score out of 0..100")
                clean_ratings[sl][dk] = round(v, 1)

        now = time.time()
        conn.execute(
            """
            INSERT INTO responses (
                session_id, qid, submitted_at, elapsed_ms, switch_count,
                loop_used, ratings_json, listen_sec_json, comment
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id, qid) DO UPDATE SET
                submitted_at=excluded.submitted_at,
                elapsed_ms=excluded.elapsed_ms,
                switch_count=excluded.switch_count,
                loop_used=excluded.loop_used,
                ratings_json=excluded.ratings_json,
                listen_sec_json=excluded.listen_sec_json,
                comment=excluded.comment
            """,
            (
                session_id,
                req.qid,
                now,
                int(req.elapsed_ms),
                int(req.switch_count),
                1 if req.loop_used else 0,
                json.dumps(clean_ratings, ensure_ascii=False),
                json.dumps(req.listen_sec, ensure_ascii=False),
                req.comment.strip(),
            ),
        )

        done_qids = {
            r["qid"]
            for r in conn.execute("SELECT qid FROM responses WHERE session_id = ?", (session_id,)).fetchall()
        }
        all_qids = {x["qid"] for x in MANIFEST["questions"]}
        is_complete = all_qids.issubset(done_qids)
        if is_complete and not srow["completed_at"]:
            conn.execute("UPDATE sessions SET completed_at = ? WHERE session_id = ?", (now, session_id))

    # Append-only JSONL durability backup
    rec = {
        "ts": now,
        "session_id": session_id,
        "qid": req.qid,
        "slot_to_sys": slot_map[req.qid],
        "ratings": clean_ratings,
        "listen_sec": req.listen_sec,
        "elapsed_ms": req.elapsed_ms,
        "switch_count": req.switch_count,
        "loop_used": req.loop_used,
        "comment": req.comment.strip(),
    }
    with JSONL_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "ok": True,
        "qid": req.qid,
        "completed_count": len(done_qids),
        "total_count": len(all_qids),
        "is_complete": is_complete,
        "completion_code": f"PLM-{session_id[:6].upper()}" if is_complete else None,
    }


def _bootstrap_ci95(vals: List[float], n_boot: int = 800, seed: int = 42) -> List[float]:
    if not vals:
        return [0.0, 0.0]
    if len(vals) == 1:
        return [round(vals[0], 2), round(vals[0], 2)]
    rng = random.Random(seed)
    n = len(vals)
    means = []
    for _ in range(n_boot):
        s = sum(vals[rng.randrange(n)] for _ in range(n))
        means.append(s / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[min(n_boot - 1, int(0.975 * n_boot))]
    return [round(lo, 2), round(hi, 2)]


def _quantiles(vals: List[float]) -> Dict[str, float]:
    if not vals:
        return {"mean": 0.0, "median": 0.0, "q25": 0.0, "q75": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}
    s = sorted(vals)
    n = len(s)

    def _pct(p: float) -> float:
        idx = p * (n - 1)
        lo = int(math.floor(idx))
        hi = int(math.ceil(idx))
        if lo == hi:
            return s[lo]
        return s[lo] * (hi - idx) + s[hi] * (idx - lo)

    ci = _bootstrap_ci95(s)
    return {
        "mean": round(sum(s) / n, 2),
        "median": round(_pct(0.5), 2),
        "q25": round(_pct(0.25), 2),
        "q75": round(_pct(0.75), 2),
        "ci_lo": ci[0],
        "ci_hi": ci[1],
    }


def _compute_analytics() -> Dict[str, Any]:
    with _db() as conn:
        sessions = [dict(r) for r in conn.execute("SELECT * FROM sessions ORDER BY created_at DESC").fetchall()]
        responses = [dict(r) for r in conn.execute("SELECT * FROM responses").fetchall()]

    resp_by_sess: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for r in responses:
        r["ratings"] = json.loads(r["ratings_json"])
        r["listen_sec"] = json.loads(r["listen_sec_json"])
        resp_by_sess[r["session_id"]][r["qid"]] = r

    scored_qids = [q["qid"] for q in MANIFEST["questions"] if not q["is_warmup"]]
    dup_pairs = [(q["qid"], q["is_duplicate_of"]) for q in MANIFEST["questions"] if q.get("is_duplicate_of")]

    participant_reports = []
    # block -> sys_id -> dim_key -> list of scores
    all_scores: Dict[str, Dict[str, Dict[str, List[float]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    screened_scores: Dict[str, Dict[str, Dict[str, List[float]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    for s in sessions:
        sid = s["session_id"]
        slot_map = json.loads(s["slot_map_json"])
        rmap = resp_by_sess.get(sid, {})
        n_done = len(rmap)
        is_complete = bool(s["completed_at"]) or all(q in rmap for q in scored_qids)
        total_elapsed_s = round(sum((r.get("elapsed_ms") or 0) for r in rmap.values()) / 1000.0, 1)

        # Post-screening rules
        flags: List[str] = []
        if s.get("gear_type") == "phone_speaker":
            flags.append("phone_speaker")

        # Anchor violation check (scored non-dup questions only): anchor >= 55 on >20% trials OR anchor == top score on >20%
        anchor_high = 0
        anchor_top = 0
        anchor_total = 0
        for qid in scored_qids:
            q = Q_MAP[qid]
            if q.get("is_duplicate_of") or qid not in rmap:
                continue
            r = rmap[qid]
            inv = {sys_id: sl for sl, sys_id in slot_map[qid].items()}
            anchor_sys = next((st["sys_id"] for st in q["stimuli"] if st["role"] == "anchor"), None)
            if not anchor_sys or anchor_sys not in inv:
                continue
            anchor_total += 1
            a_sl = inv[anchor_sys]
            # Primary prompt/edit dimension (first dimension)
            d0 = q["dimensions"][0]["key"]
            a_val = float(r["ratings"][a_sl][d0])
            max_other = max(float(r["ratings"][sl][d0]) for sl in slot_map[qid] if sl != a_sl)
            if a_val >= 55.0:
                anchor_high += 1
            if a_val > max_other:
                anchor_top += 1

        if anchor_total >= 4 and (anchor_high / anchor_total) > 0.25:
            flags.append(f"anchor_high({anchor_high}/{anchor_total})")
        if anchor_total >= 4 and (anchor_top / anchor_total) > 0.20:
            flags.append(f"anchor_beat_best({anchor_top}/{anchor_total})")

        # Test-retest reliability (Q13 vs Q12)
        retest_mae = None
        for dup_qid, orig_qid in dup_pairs:
            if dup_qid in rmap and orig_qid in rmap:
                diffs = []
                q = Q_MAP[orig_qid]
                inv_orig = {sys_id: sl for sl, sys_id in slot_map[orig_qid].items()}
                inv_dup = {sys_id: sl for sl, sys_id in slot_map[dup_qid].items()}
                for st in q["stimuli"]:
                    sys_id = st["sys_id"]
                    for d in q["dimensions"]:
                        dk = d["key"]
                        v1 = float(rmap[orig_qid]["ratings"][inv_orig[sys_id]][dk])
                        v2 = float(rmap[dup_qid]["ratings"][inv_dup[sys_id]][dk])
                        diffs.append(abs(v1 - v2))
                if diffs:
                    retest_mae = round(sum(diffs) / len(diffs), 1)
                    if retest_mae > 25.0:
                        flags.append(f"retest_mae_high({retest_mae})")

        if is_complete and total_elapsed_s < 240.0:
            flags.append(f"too_fast({total_elapsed_s}s)")
        if s.get("excluded"):
            flags.append("manual_excluded")

        passed = is_complete and (len(flags) == 0)

        participant_reports.append(
            {
                "session_id": sid,
                "code": f"PLM-{sid[:6].upper()}",
                "created_at": s["created_at"],
                "completed_at": s["completed_at"],
                "nickname": s["nickname"] or "匿名",
                "role_bg": s["role_bg"],
                "years_playing": s["years_playing"],
                "gear_type": s["gear_type"],
                "audio_gear": s["audio_gear"],
                "rig_familiarity": s["rig_familiarity"],
                "n_done": n_done,
                "n_total": len(MANIFEST["questions"]),
                "is_complete": is_complete,
                "total_elapsed_s": total_elapsed_s,
                "anchor_high": f"{anchor_high}/{anchor_total}",
                "retest_mae": retest_mae,
                "flags": flags,
                "excluded": bool(s.get("excluded")),
                "passed_screening": passed,
            }
        )

        if is_complete:
            for qid in scored_qids:
                q = Q_MAP[qid]
                if q.get("is_duplicate_of") or qid not in rmap:
                    continue
                blk = q["block"]
                r = rmap[qid]
                for sl, sys_id in slot_map[qid].items():
                    for d in q["dimensions"]:
                        dk = d["key"]
                        val = float(r["ratings"][sl][dk])
                        all_scores[blk][sys_id][dk].append(val)
                        if passed:
                            screened_scores[blk][sys_id][dk].append(val)

    def _summarize(bucket: Dict[str, Dict[str, Dict[str, List[float]]]]) -> Dict[str, Any]:
        res: Dict[str, Any] = {}
        for blk, smap in bucket.items():
            res[blk] = {}
            for sys_id, dmap in smap.items():
                res[blk][sys_id] = {
                    dk: {"n": len(vals), **_quantiles(vals)} for dk, vals in dmap.items()
                }
        return res

    return {
        "study_id": MANIFEST["study_id"],
        "counts": {
            "total_sessions": len(sessions),
            "completed": sum(1 for p in participant_reports if p["is_complete"]),
            "passed_screening": sum(1 for p in participant_reports if p["passed_screening"]),
            "flagged_or_excluded": sum(1 for p in participant_reports if p["is_complete"] and not p["passed_screening"]),
        },
        "participants": participant_reports,
        "summary_screened": _summarize(screened_scores),
        "summary_all_completed": _summarize(all_scores),
    }


@app.get("/api/admin/stats")
async def admin_stats(key: str = Query(default="")) -> Dict[str, Any]:
    _verify_admin(key)
    return _compute_analytics()


@app.post("/api/admin/exclude")
async def admin_exclude(req: ExcludeReq, key: str = Query(default="")) -> Dict[str, Any]:
    _verify_admin(key)
    with _db() as conn:
        conn.execute(
            "UPDATE sessions SET excluded = ?, exclude_note = ? WHERE session_id = ?",
            (1 if req.excluded else 0, req.note.strip(), req.session_id),
        )
    return {"ok": True}


@app.get("/api/admin/export.json")
async def admin_export_json(key: str = Query(default="")) -> JSONResponse:
    _verify_admin(key)
    with _db() as conn:
        sessions = [dict(r) for r in conn.execute("SELECT * FROM sessions ORDER BY created_at ASC").fetchall()]
        responses = [dict(r) for r in conn.execute("SELECT * FROM responses ORDER BY id ASC").fetchall()]
    for s in sessions:
        s["slot_map"] = json.loads(s.pop("slot_map_json"))
    for r in responses:
        r["ratings"] = json.loads(r.pop("ratings_json"))
        r["listen_sec"] = json.loads(r.pop("listen_sec_json"))
    return JSONResponse(
        {
            "manifest": MANIFEST,
            "analytics": _compute_analytics(),
            "sessions": sessions,
            "responses": responses,
        }
    )


@app.get("/api/admin/export.csv")
async def admin_export_csv(key: str = Query(default="")) -> StreamingResponse:
    _verify_admin(key)
    analytics = _compute_analytics()
    passed_map = {p["session_id"]: p["passed_screening"] for p in analytics["participants"]}

    with _db() as conn:
        sessions = {r["session_id"]: dict(r) for r in conn.execute("SELECT * FROM sessions").fetchall()}
        responses = [dict(r) for r in conn.execute("SELECT * FROM responses ORDER BY id ASC").fetchall()]

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "session_id",
            "nickname",
            "role_bg",
            "years_playing",
            "gear_type",
            "audio_gear",
            "rig_familiarity",
            "passed_screening",
            "qid",
            "block",
            "is_warmup",
            "is_duplicate_of",
            "source_id",
            "slot",
            "sys_id",
            "role",
            "dim_key",
            "score",
            "listen_sec",
            "elapsed_ms",
            "switch_count",
            "loop_used",
            "comment",
        ]
    )
    for r in responses:
        sid = r["session_id"]
        s = sessions.get(sid)
        if not s:
            continue
        qid = r["qid"]
        q = Q_MAP[qid]
        slot_map = json.loads(s["slot_map_json"])[qid]
        role_by_sys = {st["sys_id"]: st["role"] for st in q["stimuli"]}
        ratings = json.loads(r["ratings_json"])
        lsec = json.loads(r["listen_sec_json"])
        for sl, sys_id in sorted(slot_map.items()):
            for dk, sc in ratings.get(sl, {}).items():
                writer.writerow(
                    [
                        sid,
                        s["nickname"],
                        s["role_bg"],
                        s["years_playing"],
                        s["gear_type"],
                        s["audio_gear"],
                        s["rig_familiarity"],
                        1 if passed_map.get(sid) else 0,
                        qid,
                        q["block"],
                        1 if q["is_warmup"] else 0,
                        q.get("is_duplicate_of") or "",
                        q["source_id"],
                        sl,
                        sys_id,
                        role_by_sys.get(sys_id, ""),
                        dk,
                        sc,
                        round(float(lsec.get(sl, 0.0)), 2),
                        r["elapsed_ms"],
                        r["switch_count"],
                        r["loop_used"],
                        r["comment"],
                    ]
                )

    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="pedalm_ismir_mushra_responses.csv"'},
    )


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("MUSHRA_HOST", "0.0.0.0")
    port = int(os.environ.get("MUSHRA_PORT", "8788"))
    print(f"[PedaLM MUSHRA] Listening on http://{host}:{port}")
    print(f"[PedaLM MUSHRA] Admin URL: http://127.0.0.1:{port}/admin?key={ADMIN_KEY}")
    uvicorn.run(app, host=host, port=port, log_level="info")
