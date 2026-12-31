#!/usr/bin/env python3
"""HTTP Inference & Live-Refinement Server for RigBot Ear Tone Match.

Exposes 4 clean JSON endpoints (consumed by RigBot C++ VST3/Standalone over `http://127.0.0.1:8778`):
  - `GET  /api/ear/health`     : readiness, active checkpoint tag (GRPO or SFT), separator status
  - `POST /api/ear/separate`   : Full-song BS-RoFormer-SW separation + STFT spatial panning + cleanest window picker
  - `POST /api/ear/match_init` : Direct isolated/dry guitar OR selected separated segment -> PedaLM-Ear-0.6B + Trie SP-DSL
  - `POST /api/ear/opt_step`   : Live user-playing refinement step (scores live wet vs target via frozen GuitarFXEncoderV2,
                                 auto-stops if similarity >= threshold, else runs fast parallel CMA-ES on user's actual DI!)
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import re
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import LogitsProcessorList

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "audio_match", ROOT / "lv2_env"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_features as af  # type: ignore
import lv2_engine_linux as eng  # type: ignore
import sp_dsl  # type: ignore
from sp_dsl_trie import SPDSLTrieIndex  # type: ignore
from train_fx_encoder import GuitarFXEncoderV2  # type: ignore
from train_pedalm_ear import load_pedalm_ear_checkpoint  # type: ignore
from optimize_chain import optimize_board_parallel  # type: ignore
from multi_guitar_frontend import extract_multi_guitar_tracks, pick_best_tone_window  # type: ignore

PROFILES_PATH = ROOT / "card_pipeline/out/cards_v3_3_140/profiles_psycho.jsonl"
DEFAULT_FX_CKPT = ROOT / "checkpoints/guitar_fx_encoder_v2/guitar_fx_encoder_v2_best.pt"
GRPO_CKPT = ROOT / "checkpoints/pedalm_ear_0.6b_grpo_v1/best"
SFT_CKPT = ROOT / "checkpoints/pedalm_ear_0.6b_v1/best"
SESSION_ROOT = Path("/tmp/rigbot_ear_sessions")
SESSION_ROOT.mkdir(parents=True, exist_ok=True)


def wav_lr_to_base64(audio_lr: np.ndarray, sr: int = af.SR) -> str:
    buf = io.BytesIO()
    arr = af.ensure_stereo_2xN(audio_lr, target_len=None)
    sf.write(buf, arr.T, sr, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def decode_audio_base64_to_48k_stereo(b64_str: str, filename: str = "input.wav") -> np.ndarray:
    raw = base64.b64decode(b64_str)
    suffix = Path(filename).suffix.lower() or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
        tf.write(raw)
        tmp_path = Path(tf.name)
    try:
        try:
            x, sr = sf.read(str(tmp_path), always_2d=True, dtype="float32")
            lr = x[:, :2].T if x.shape[1] >= 2 else np.vstack([x[:, 0], x[:, 0]])
        except Exception:
            y, sr = librosa.load(str(tmp_path), sr=af.SR, mono=False)
            lr = np.vstack([y, y]) if y.ndim == 1 else y[:2]
            sr = af.SR
        if sr != af.SR:
            lr = np.vstack([
                librosa.resample(lr[0], orig_sr=sr, target_sr=af.SR),
                librosa.resample(lr[1], orig_sr=sr, target_sr=af.SR),
            ]).astype(np.float32)
        return np.ascontiguousarray(lr, dtype=np.float32)
    finally:
        tmp_path.unlink(missing_ok=True)


def extract_dsl_and_think(raw: str) -> Tuple[str, str]:
    think_m = re.search(r"<think>(.*?)</think>", raw or "", flags=re.S | re.I)
    think = think_m.group(1).strip() if think_m else ""
    dsl = sp_dsl.extract_sp_dsl_code(raw or "") or ""
    return think, dsl.strip()


def format_board_dsl(board: Dict[str, Any]) -> str:
    lines = []
    for b in board.get("blocks") or []:
        nm = str(b.get("plugin", "")).strip()
        ps = b.get("params") or {}
        if ps:
            args = ", ".join(
                f"{k}={f'{float(v):.3f}'.rstrip('0').rstrip('.') if isinstance(v, float) else v}"
                for k, v in ps.items()
            )
            lines.append(f"{nm}({args})")
        else:
            lines.append(f"{nm}()")
    return "\n".join(lines)


class EarMatchService:
    def __init__(self, ckpt_dir: Path, fx_ckpt: Path, device_str: str = "auto"):
        if device_str == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device_str)
        self.ckpt_dir = ckpt_dir
        self.model_tag = ckpt_dir.parent.name + "/" + ckpt_dir.name
        self.gpu_lock = threading.Lock()
        self.sessions: Dict[str, Dict[str, Any]] = {}

        print(f"[EarServer] Loading PedaLM-Ear-0.6B ({self.model_tag}) on {self.device}...", flush=True)
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.model, self.tokenizer = load_pedalm_ear_checkpoint(ckpt_dir, device=self.device, torch_dtype=dtype)

        print(f"[EarServer] Loading frozen GuitarFXEncoderV2 from {fx_ckpt}...", flush=True)
        self.fx_encoder = GuitarFXEncoderV2().to(self.device).eval()
        ck = torch.load(fx_ckpt, map_location="cpu", weights_only=False)
        self.fx_encoder.load_state_dict(ck["state_dict"], strict=True)

        profs = [json.loads(l) for l in PROFILES_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.cat_by_name = {str(p["name"]): p for p in profs}
        self.trie = SPDSLTrieIndex.from_catalog(self.tokenizer, profs, constrain_params=True)
        self.engine = eng.LV2LinuxEngine(sample_rate=af.SR, force_rebuild=False)

        # Load fallback probe DIs for "Refine with Built-in Sample" mode
        di_dir = ROOT / "dataset/audio_match_v1/di_bank_split"
        self.builtin_probes: Dict[str, np.ndarray] = {}
        for k, rel in [
            ("guitar", "guitar_probe/probe_strat.wav"),
            ("gibson", "guitar_probe/probe_gibson.wav"),
            ("bass", "bass_probe/probe_bass.wav"),
        ]:
            p = di_dir / rel
            if p.exists():
                x, _ = sf.read(str(p), always_2d=True, dtype="float32")
                self.builtin_probes[k] = af.ensure_stereo_2xN(x, target_len=af.TOT_SAMPLES)

        print(f"[EarServer] READY! ({self.model_tag} on {self.device})", flush=True)

    def _compute_similarity(self, cand_lr: np.ndarray, target_lr: np.ndarray) -> Tuple[float, Dict[str, float]]:
        """Riff-invariant perceptual tone similarity in [0, 1].
        Dominated by frozen contrastive GuitarFXEncoderV2 (content/riff-invariant across pickups & notes)
        plus dynamics (crest factor) and gentle broadband LTAS shaping."""
        cand_n = af.loudness_norm_body_stereo(cand_lr, sr=af.SR)
        tgt_n = af.loudness_norm_body_stereo(target_lr, sr=af.SR)
        with self.gpu_lock, torch.no_grad():
            mc = torch.from_numpy(af.audio_to_stereo_logmel(cand_n, as_fp16=False)).unsqueeze(0).to(self.device)
            mt = torch.from_numpy(af.audio_to_stereo_logmel(tgt_n, as_fp16=False)).unsqueeze(0).to(self.device)
            zc = self.fx_encoder(mc)["emb"]
            zt = self.fx_encoder(mt)["emb"]
            fx_cos = float((zc * zt).sum(dim=-1).item())
        _, ac = af.content_invariant_acoustic_loss(cand_n, tgt_n, sr=af.SR)
        fx_unit = max(0.0, min(1.0, fx_cos))
        crest_sim = math.exp(-0.22 * float(ac["crest_err_db"]))
        ltas_sim = math.exp(-0.08 * float(ac["ltas_mae_db"]))
        sim = max(0.0, min(1.0, 0.80 * fx_unit + 0.12 * crest_sim + 0.08 * ltas_sim))
        return round(sim, 4), {
            "fx_cos": round(fx_cos, 4),
            "ltas_mae_db": round(float(ac["ltas_mae_db"]), 2),
            "crest_err_db": round(float(ac["crest_err_db"]), 2),
        }

    def separate_song(self, audio_b64: str, filename: str) -> Dict[str, Any]:
        t0 = time.time()
        sid = uuid.uuid4().hex[:12]
        sdir = SESSION_ROOT / sid
        sdir.mkdir(parents=True, exist_ok=True)

        lr = decode_audio_base64_to_48k_stereo(audio_b64, filename=filename)
        # Cap full-song separation to 45s to keep interactive latency snappy
        max_n = int(45.0 * af.SR)
        if lr.shape[1] > max_n:
            lr = lr[:, :max_n]
        in_wav = sdir / "uploaded_mix.wav"
        sf.write(str(in_wav), lr.T, af.SR, subtype="FLOAT")

        rep = extract_multi_guitar_tracks(in_wav, sdir / "frontend", already_separated=False)

        role_titles = {
            "full_stereo": "Full Guitar Stem",
            "center_lead": "Center / Lead Guitar",
            "left_rhythm": "Left-Panned Guitar",
            "right_rhythm": "Right-Panned Guitar",
        }
        segments = []
        seg_wavs: Dict[str, np.ndarray] = {}
        for role in ("full_stereo", "center_lead", "left_rhythm", "right_rhythm"):
            tr = rep["tracks"].get(role)
            if not tr or not tr.get("active"):
                continue
            wp = Path(tr["wav_path"])
            if not wp.exists():
                continue
            x, _ = sf.read(str(wp), always_2d=True, dtype="float32")
            seg_lr = af.ensure_stereo_2xN(x, target_len=af.TOT_SAMPLES)
            seg_wavs[role] = seg_lr
            prof = tr["profile"]
            crest = float(prof["crest_db"])
            gain_lbl = "High-Gain" if crest < 8.5 else ("Crunch" if crest < 11.2 else "Clean")
            segments.append({
                "id": role,
                "label": f"{role_titles.get(role, role)} ({gain_lbl} @ {tr['best_window_start_s']:.1f}s)",
                "role": role,
                "gain_tag": gain_lbl,
                "window_start_s": tr["best_window_start_s"],
                "duration_s": round(af.TOT_SEC, 2),
                "energy_share": tr["global_energy_share"],
                "crest_db": prof["crest_db"],
                "centroid_hz": prof["centroid_hz"],
                "preview_wav_b64": wav_lr_to_base64(seg_lr, sr=af.SR),
            })

        self.sessions[sid] = {
            "created": time.time(),
            "mode": "full_song",
            "segments": seg_wavs,
            "target_lr": seg_wavs.get("full_stereo"),
            "instrument": "electric guitar",
        }
        return {
            "ok": True,
            "session_id": sid,
            "multi_guitar_detected": bool(rep["multi_guitar_detected"]),
            "segments": segments,
            "elapsed_s": round(time.time() - t0, 2),
        }

    def match_init(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.time()
        sid = str(payload.get("session_id") or "").strip()
        seg_id = str(payload.get("segment_id") or "full_stereo").strip()
        inst = str(payload.get("instrument") or "electric guitar").strip()

        if sid and sid in self.sessions and seg_id in (self.sessions[sid].get("segments") or {}):
            target_lr = self.sessions[sid]["segments"][seg_id]
            self.sessions[sid]["target_lr"] = target_lr
            self.sessions[sid]["instrument"] = inst
        elif payload.get("audio_b64"):
            raw_lr = decode_audio_base64_to_48k_stereo(str(payload["audio_b64"]), str(payload.get("filename") or "guitar.wav"))
            win = pick_best_tone_window(raw_lr, raw_lr, sr=af.SR)
            target_lr = af.loudness_norm_body_stereo(win["clip"], sr=af.SR)
            sid = uuid.uuid4().hex[:12]
            self.sessions[sid] = {
                "created": time.time(),
                "mode": "isolated_guitar",
                "segments": {"direct": target_lr},
                "target_lr": target_lr,
                "instrument": inst,
            }
        else:
            return {"ok": False, "error": "Missing session_id/segment_id or audio_b64"}

        mel_np = af.audio_to_stereo_logmel(target_lr, sr=af.SR, as_fp16=False)
        mel_t = torch.from_numpy(mel_np).unsqueeze(0).to(self.device)

        with self.gpu_lock:
            proc = self.trie.make_processor(prompt_len=0)
            raw_out = self.model.generate_dsl(
                mel_t,
                self.tokenizer,
                instrument=inst,
                logits_processor=LogitsProcessorList([proc]),
                max_new_tokens=448,
                temperature=0.0,
            )[0]

        think, dsl = extract_dsl_and_think(raw_out)
        board, _ = sp_dsl.extract_board_from_text(raw_out)
        prof = af.extract_acoustic_profile(target_lr, sr=af.SR)
        self.sessions[sid]["init_dsl"] = dsl

        # Estimate initial similarity using built-in probe so UI has an immediate baseline
        probe_key = "bass" if "bass" in inst.lower() else ("gibson" if prof["crest_db"] < 9.0 else "guitar")
        init_sim = 0.0
        if board is not None and probe_key in self.builtin_probes:
            try:
                blks = board.get("blocks") or []
                wet = self.engine.run_serial_chain(blks, self.builtin_probes[probe_key])
                init_sim, _ = self._compute_similarity(wet, target_lr)
            except Exception:
                pass

        return {
            "ok": bool(dsl),
            "session_id": sid,
            "model_tag": self.model_tag,
            "think": think,
            "dsl": dsl,
            "raw_text": raw_out,
            "init_sim_est": init_sim,
            "target_crest_db": prof["crest_db"],
            "target_centroid_hz": prof["centroid_hz"],
            "latency_ms": round((time.time() - t0) * 1000.0, 1),
        }

    def opt_step(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.time()
        sid = str(payload.get("session_id") or "").strip()
        if not sid or sid not in self.sessions or self.sessions[sid].get("target_lr") is None:
            return {"ok": False, "error": "Unknown or expired session_id"}

        sess = self.sessions[sid]
        target_lr = sess["target_lr"]
        inst = str(payload.get("instrument") or sess.get("instrument") or "electric guitar")
        current_dsl = str(payload.get("current_dsl") or "").strip()
        threshold = float(payload.get("target_threshold", 0.90))
        max_evals = int(payload.get("max_evals", 36))
        use_builtin = bool(payload.get("use_builtin_probe", False))

        board, err = sp_dsl.parse_sp_dsl(current_dsl)
        if board is None:
            board, err = sp_dsl.extract_board_from_text(current_dsl)
        if board is None:
            return {"ok": False, "error": f"Invalid current_dsl: {err}"}
        blks = board.get("blocks") or [n for n in (board.get("nodes") or []) if n.get("kind", "fx") == "fx"]
        if not blks:
            return {"ok": False, "error": "Empty pedalboard chain"}
        board = {"topology": "serial", "blocks": [{"plugin": b["plugin"], "params": dict(b.get("params") or {})} for b in blks]}

        # 1. Resolve user DI (prefer user's actual live guitar input!)
        if not use_builtin and payload.get("user_dry_wav_b64"):
            raw_dry = decode_audio_base64_to_48k_stereo(str(payload["user_dry_wav_b64"]), "user_dry.wav")
            # Calibrate active RMS to -26 dBFS matching PedaLM LV2 standard
            dry_lr = af.ensure_stereo_2xN(raw_dry, target_len=af.TOT_SAMPLES)
            mono = 0.5 * (dry_lr[0, :af.ACT_SAMPLES] + dry_lr[1, :af.ACT_SAMPLES])
            rms = float(np.sqrt(np.mean(mono ** 2)) + 1e-12)
            if rms > 1e-5:
                gain = min((10.0 ** (-26.0 / 20.0)) / rms, 30.0)
                dry_lr = np.clip(dry_lr * gain, -0.95, 0.95).astype(np.float32)
            opt_dis = [dry_lr]
        else:
            if "bass" in inst.lower():
                opt_dis = [self.builtin_probes["bass"]]
            else:
                opt_dis = [self.builtin_probes["guitar"], self.builtin_probes.get("gibson", self.builtin_probes["guitar"])]
            dry_lr = opt_dis[0]

        # 2. Measure current live similarity (prefer user's actual live wet output if provided!)
        if not use_builtin and payload.get("user_wet_wav_b64"):
            live_wet = af.ensure_stereo_2xN(
                decode_audio_base64_to_48k_stereo(str(payload["user_wet_wav_b64"]), "user_wet.wav"),
                target_len=af.TOT_SAMPLES,
            )
            cur_sim, cur_metrics = self._compute_similarity(live_wet, target_lr)
        else:
            cur_wet = self.engine.run_serial_chain(board["blocks"], dry_lr)
            cur_sim, cur_metrics = self._compute_similarity(cur_wet, target_lr)

        if cur_sim >= threshold:
            return {
                "ok": True,
                "reached_threshold": True,
                "current_sim": cur_sim,
                "new_sim": cur_sim,
                "dsl": current_dsl,
                "changed_params": [],
                "metrics": cur_metrics,
                "elapsed_s": round(time.time() - t0, 2),
            }

        # 3. Run fast parallel CMA-ES refinement directly on the user's guitar DI!
        with self.gpu_lock:
            opt_res = optimize_board_parallel(
                board,
                opt_dis,
                target_lr,
                mode="unpaired",
                fx_encoder=self.fx_encoder,
                cat_by_name=self.cat_by_name,
                device=str(self.device),
                max_evals=max_evals,
                workers=8,
                sigma0=0.11,
                hierarchical=False,
            )
        new_board = opt_res["board"]
        new_wet = self.engine.run_serial_chain(new_board["blocks"], dry_lr)
        new_sim, new_metrics = self._compute_similarity(new_wet, target_lr)

        # Only accept if it doesn't regress similarity
        if new_sim + 0.005 < cur_sim:
            new_board = board
            new_sim = cur_sim
            new_metrics = cur_metrics

        new_dsl = format_board_dsl(new_board)

        # Diff changed parameters for smooth live knob animation in RigBot
        changed_params = []
        for bi, (ob, nb) in enumerate(zip(board["blocks"], new_board["blocks"])):
            op = ob.get("params") or {}
            np_ = nb.get("params") or {}
            try:
                meta = self.engine.resolve(nb["plugin"])
                port_bounds = {p["symbol"]: (float(p["min"]), float(p["max"])) for p in meta["ports"] if p["kind"] == eng.PORT_CTRL_IN and p["min"] is not None and p["max"] is not None and p["max"] > p["min"]}
            except Exception:
                port_bounds = {}
            for sym, val in np_.items():
                old_v = op.get(sym)
                if old_v is None or abs(float(val) - float(old_v)) > 1e-3:
                    lo, hi = port_bounds.get(sym, (0.0, 1.0))
                    raw01 = max(0.0, min(1.0, (float(val) - lo) / max(hi - lo, 1e-8)))
                    changed_params.append({
                        "block_index": bi,
                        "plugin": nb["plugin"],
                        "symbol": sym,
                        "value": round(float(val), 4),
                        "raw_value": round(raw01, 4),
                    })

        return {
            "ok": True,
            "reached_threshold": bool(new_sim >= threshold),
            "current_sim": cur_sim,
            "new_sim": new_sim,
            "dsl": new_dsl,
            "changed_params": changed_params,
            "metrics": new_metrics,
            "evals": opt_res["evals"],
            "elapsed_s": round(time.time() - t0, 2),
        }


def make_handler(service: EarMatchService):
    class EarHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            print(f"[EarHTTP] {self.address_string()} - {fmt % args}", flush=True)

        def _send_json(self, code: int, obj: Dict[str, Any]):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path.rstrip("/") == "/api/ear/health":
                self._send_json(200, {
                    "ok": True,
                    "ready": True,
                    "model_tag": service.model_tag,
                    "device": str(service.device),
                    "has_separator": True,
                })
            else:
                self._send_json(404, {"ok": False, "error": "Not found"})

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(body.decode("utf-8"))
            except Exception as e:
                self._send_json(400, {"ok": False, "error": f"Bad JSON: {e}"})
                return

            path = self.path.rstrip("/")
            try:
                if path == "/api/ear/separate":
                    res = service.separate_song(
                        str(payload.get("audio_b64") or ""),
                        str(payload.get("filename") or "song.wav"),
                    )
                    self._send_json(200 if res.get("ok") else 400, res)
                elif path == "/api/ear/match_init":
                    res = service.match_init(payload)
                    self._send_json(200 if res.get("ok") else 400, res)
                elif path == "/api/ear/opt_step":
                    res = service.opt_step(payload)
                    self._send_json(200 if res.get("ok") else 400, res)
                else:
                    self._send_json(404, {"ok": False, "error": f"Unknown endpoint {path}"})
            except Exception as e:
                import traceback
                traceback.print_exc()
                self._send_json(500, {"ok": False, "error": str(e)})

    return EarHandler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8778)
    ap.add_argument("--ckpt-dir", default="")
    ap.add_argument("--fx-ckpt", default=str(DEFAULT_FX_CKPT))
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    if args.ckpt_dir:
        ckpt = Path(args.ckpt_dir)
    elif (GRPO_CKPT / "audio_frontend.pt").exists():
        ckpt = GRPO_CKPT
    else:
        ckpt = SFT_CKPT

    svc = EarMatchService(ckpt, Path(args.fx_ckpt), device_str=args.device)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(svc))
    print(f"[EarServer] Listening on http://{args.host}:{args.port} ...", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
