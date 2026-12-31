#!/usr/bin/env python3
"""Local Windows Neural DSP 48 kHz Real-Audio Render Bridge Server (STRICTLY EVAL-ONLY!).

Keeps the 8 locally installed Neural DSP VST3 suites (113 sliced commercial hardware
devices) warm in memory via `LocalNDSPRenderVerifier`, listening strictly on
`127.0.0.1:18765`. Tunneled to `nitze_684` via SSH reverse port forwarding:
    ssh -N -T -R 18765:127.0.0.1:18765 -p 30719 root@192.168.50.223

LEGAL / RESEARCH INTEGRITY BOUNDARY:
  - This bridge is 100% EVALUATION-ONLY (zero contact with SFT data synthesis or GRPO RL).
  - Never reads or extracts Neural DSP factory/artist `.xml` presets.
  - All audio returned is 48 kHz stereo PCM_16 rendered on our own studio guitar DIs.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import threading
import time
import traceback
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "evaluation", REPO_ROOT / "card_pipeline", REPO_ROOT / "lv2_env"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import sp_dsl  # type: ignore
from eval_ndsp113_render_local import DI_FILE_MAP, LocalNDSPRenderVerifier  # type: ignore


def _audio_to_wav_b64(audio_lr: np.ndarray, sr: int) -> str:
    buf = io.BytesIO()
    sf.write(buf, np.clip(audio_lr.T, -0.99, 0.99), sr, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


class BridgeState:
    def __init__(self, di_dir: Path, suite_e_json: Optional[Path] = None):
        self.t0 = time.time()
        self.lock = threading.Lock()
        self.di_dir = di_dir
        self.verifier = LocalNDSPRenderVerifier(di_dir, use_real_hw_names=True)
        self.default_cases_e: List[Dict[str, Any]] = []
        if suite_e_json and suite_e_json.exists():
            self.default_cases_e = json.loads(suite_e_json.read_text(encoding="utf-8")).get("suite_e_cases", [])
        # Pre-warm calibrated DI buffers
        for dk in DI_FILE_MAP:
            try:
                self.verifier.get_di(dk)
            except Exception as e:
                print(f"[Bridge] Warning: failed to preload DI {dk}: {e}", flush=True)
        self.req_count = 0

    def render_one(
        self,
        board: Dict[str, Any],
        di_key: str = "rock_strat",
        return_wav_b64: bool = True,
        norm_rms_db: float = -18.0,
    ) -> Dict[str, Any]:
        with self.lock:
            self.req_count += 1
            if di_key not in DI_FILE_MAP:
                return {"ok": False, "err": f"unknown_di_key:{di_key}"}
            if not board or not board.get("blocks"):
                return {"ok": False, "err": "empty_board"}
            plgs = [str(b.get("plugin", "")).strip() for b in board["blocks"]]
            unknown = [p for p in plgs if p not in self.verifier.all_names]
            if unknown:
                return {"ok": False, "err": f"unknown_plugins:{unknown}"}
            bad_p = 0
            tot_p = 0
            bad_list: List[str] = []
            suites: List[str] = []
            for b in board["blocks"]:
                pn = str(b["plugin"]).strip()
                bn = self.verifier._spec_of(pn)["bundle"]
                if bn not in suites:
                    suites.append(bn)
                vp = self.verifier.valid_params(pn)
                for k in (b.get("params") or {}).keys():
                    tot_p += 1
                    if k not in vp:
                        bad_p += 1
                        bad_list.append(f"{pn}.{k}")
            rr = self.verifier.render_board(board, di_key=di_key)
            if not rr.get("ok"):
                return {
                    "ok": False,
                    "err": rr.get("err", "audio_qc_fail"),
                    "bad_params": bad_p,
                    "tot_params": tot_p,
                    "bad_param_names": bad_list,
                    "suites": suites,
                    "metrics": _json_safe(rr.get("metrics")),
                }
            out: Dict[str, Any] = {
                "ok": True,
                "err": None,
                "bad_params": bad_p,
                "tot_params": tot_p,
                "bad_param_names": bad_list,
                "suites": suites,
                "is_franken": len(suites) >= 2,
                "sr": int(rr["sr"]),
                "metrics": _json_safe(rr["metrics"]),
            }
            if return_wav_b64:
                norm = self.verifier.calib.loudness_norm_body_stereo(
                    rr["audio"], sr=rr["sr"], act_sec=rr["act_sec"], target_rms_db=float(norm_rms_db)
                )
                out["wav_b64"] = _audio_to_wav_b64(norm, int(rr["sr"]))
            return out

    def eval_mc48_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            self.req_count += 1
            tag = str(payload.get("tag", "model"))
            outs = payload.get("outputs") or {}
            return_wavs = bool(payload.get("return_wavs", True))
            cases_e = payload.get("suite_e_cases") or self.default_cases_e
            mres: Dict[str, Any] = {}
            wavs_b64: Dict[str, str] = {}

            for mode_k in ("MC48_free", "MC48_trie"):
                if mode_k not in outs:
                    continue
                preds = outs[mode_k]
                n = len(preds)
                n_parse = n_alias = n_audio = n_franken = 0
                bad_p = tot_p = 0
                used_plgs: Counter = Counter()
                used_bundles: Counter = Counter()
                samples = []
                prefix = f"{tag}__{mode_k}"

                for item in preds:
                    cid = item["id"]
                    di_key = item["di"]
                    txt = item.get("raw_text") or ""
                    board, _ = sp_dsl.extract_board_from_text(txt, allow_json_fallback=False)
                    p_ok = bool(board and board.get("blocks"))
                    a_ok = au_ok = is_franken = False
                    wav_name = None

                    if p_ok:
                        n_parse += 1
                        plgs = [str(b["plugin"]).strip() for b in board["blocks"]]
                        a_ok = all(p in self.verifier.all_names for p in plgs)
                        if a_ok:
                            n_alias += 1
                            b_set = []
                            for b in board["blocks"]:
                                pn = b["plugin"]
                                used_plgs[pn] += 1
                                bn = self.verifier._spec_of(pn)["bundle"]
                                used_bundles[bn] += 1
                                if bn not in b_set:
                                    b_set.append(bn)
                                vp = self.verifier.valid_params(pn)
                                for k in (b.get("params") or {}).keys():
                                    tot_p += 1
                                    if k not in vp:
                                        bad_p += 1
                            is_franken = len(b_set) >= 2
                            if is_franken:
                                n_franken += 1
                            rr = self.verifier.render_board(board, di_key=di_key)
                            au_ok = bool(rr.get("ok"))
                            if not au_ok and rr.get("err"):
                                print(f"  [Bridge WARN] {cid} err={rr.get('err')}", flush=True)
                            if au_ok:
                                n_audio += 1
                                wav_name = f"{prefix}__{cid}.wav"
                                if return_wavs:
                                    norm = self.verifier.calib.loudness_norm_body_stereo(
                                        rr["audio"], sr=rr["sr"], act_sec=rr["act_sec"], target_rms_db=-18.0
                                    )
                                    wavs_b64[wav_name] = _audio_to_wav_b64(norm, int(rr["sr"]))

                    samples.append({
                        "id": cid,
                        "di": di_key,
                        "q": item.get("q"),
                        "clap_en": item.get("clap_en"),
                        "parse_ok": p_ok,
                        "alias_ok": a_ok,
                        "audio_ok": au_ok,
                        "wav": wav_name,
                    })

                mres[mode_k] = {
                    "n": n,
                    "parse_pct": round(100.0 * n_parse / max(1, n), 1),
                    "alias_ok_pct": round(100.0 * n_alias / max(1, n), 1),
                    "exec_pct": round(100.0 * n_audio / max(1, n), 1),
                    "bad_param_pct": round(100.0 * bad_p / max(1, tot_p), 2),
                    "franken_pct": round(100.0 * n_franken / max(1, n_alias), 1),
                    "uniq_ndsp": len(used_plgs),
                    "suites_used": len(used_bundles),
                    "top8": used_plgs.most_common(8),
                    "samples": samples,
                }

            for mode_k in ("E28_free", "E28_trie"):
                if mode_k in outs and cases_e:
                    mres[mode_k] = self.verifier.eval_edit_list(cases_e, outs[mode_k])

            return _json_safe({"ok": True, "tag": tag, "results": mres, "wavs_b64": wavs_b64})

    def render_batch(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        items = payload.get("items") or []
        return_wav = bool(payload.get("return_wav_b64", True))
        norm_rms_db = float(payload.get("norm_rms_db", -18.0))
        results = []
        for it in items:
            cid = it.get("id", "")
            di_key = it.get("di_key") or it.get("di") or "rock_strat"
            board = it.get("board")
            if board is None and it.get("raw_text"):
                rt = it["raw_text"]
                if isinstance(rt, dict):
                    rt = rt.get("raw_text") or rt.get("text") or ""
                board, _ = sp_dsl.extract_board_from_text(str(rt), allow_json_fallback=False)
            r = self.render_one(board, di_key=di_key, return_wav_b64=return_wav, norm_rms_db=norm_rms_db)
            r["id"] = cid
            r["di_key"] = di_key
            results.append(r)
        return {"ok": True, "n": len(results), "results": results}


def make_handler(state: BridgeState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("X-PedaLM-Purpose", "eval-only-zero-training-contact")
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[NDSP-Bridge {time.strftime('%H:%M:%S')}] " + (fmt % args), flush=True)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {
                    "ok": True,
                    "purpose": "EVAL_ONLY_ZERO_TRAINING_CONTACT",
                    "n_devices": len(state.verifier.all_names),
                    "di_keys": sorted(DI_FILE_MAP.keys()),
                    "has_suite_e": len(state.default_cases_e),
                    "cached_boards": len(state.verifier._board_cache),
                    "req_count": state.req_count,
                    "uptime_s": round(time.time() - state.t0, 1),
                })
                return
            self._send_json(404, {"ok": False, "err": f"unknown path {self.path}"})

        def do_POST(self) -> None:
            try:
                clen = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(clen) if clen > 0 else b"{}"
                payload = json.loads(body.decode("utf-8"))
            except Exception as e:
                self._send_json(400, {"ok": False, "err": f"bad_json:{e}"})
                return

            t0 = time.time()
            try:
                if self.path == "/render":
                    board = payload.get("board")
                    if board is None and payload.get("raw_text"):
                        board, _ = sp_dsl.extract_board_from_text(payload["raw_text"], allow_json_fallback=False)
                    res = state.render_one(
                        board,
                        di_key=str(payload.get("di_key") or payload.get("di") or "rock_strat"),
                        return_wav_b64=bool(payload.get("return_wav_b64", True)),
                        norm_rms_db=float(payload.get("norm_rms_db", -18.0)),
                    )
                    res["elapsed_s"] = round(time.time() - t0, 3)
                    self._send_json(200, res)
                    return

                if self.path == "/render_batch":
                    res = state.render_batch(payload)
                    res["elapsed_s"] = round(time.time() - t0, 2)
                    self._send_json(200, res)
                    return

                if self.path == "/eval_mc48":
                    res = state.eval_mc48_payload(payload)
                    res["elapsed_s"] = round(time.time() - t0, 2)
                    self._send_json(200, res)
                    return

                self._send_json(404, {"ok": False, "err": f"unknown path {self.path}"})
            except Exception as e:
                traceback.print_exc()
                self._send_json(500, {"ok": False, "err": str(e)})

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18765)
    ap.add_argument("--di-dir", type=Path, required=True)
    ap.add_argument("--suite-e-json", type=Path, default=None)
    args = ap.parse_args()

    print(f"[NDSP-Bridge] Initializing LocalNDSPRenderVerifier (EVAL-ONLY, di_dir={args.di_dir})...", flush=True)
    state = BridgeState(args.di_dir, suite_e_json=args.suite_e_json)
    # IMPORTANT: Single-threaded HTTPServer so ALL JUCE/VST3 load_plugin & render calls execute
    # strictly on the Windows Main Thread (avoiding COM/STA/JUCE thread-affinity failures!).
    srv = HTTPServer((args.host, args.port), make_handler(state))
    print(
        f"[NDSP-Bridge] READY on http://{args.host}:{args.port} "
        f"(devices={len(state.verifier.all_names)}, suite_e={len(state.default_cases_e)})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("[NDSP-Bridge] Shutting down.", flush=True)
        srv.server_close()


if __name__ == "__main__":
    main()
