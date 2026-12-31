#!/usr/bin/env python3
"""End-to-end HTTP smoke test for ear_match_server.py covering all 4 endpoints:
  1. GET  /api/ear/health
  2. POST /api/ear/separate   (3-guitar full mix -> multi-guitar segment detection)
  3. POST /api/ear/match_init (both separated segment AND direct isolated/dry guitar WAV)
  4. POST /api/ear/opt_step   (both real live user DI+Wet capture AND builtin probe fallback)
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def http_json(url: str, payload=None, timeout: int = 180):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="")
    ap.add_argument("--spawn-device", default="", help="If set (e.g. cpu/cuda), spawn ear_match_server.py for the test")
    ap.add_argument("--port", type=int, default=8779)
    ap.add_argument("--ckpt-dir", default="/data/local/guitar_oia_train/checkpoints/pedalm_ear_0.6b_v1/best")
    args = ap.parse_args()

    proc = None
    if args.spawn_device:
        base = f"http://127.0.0.1:{args.port}"
        env = dict(os.environ)
        if args.spawn_device == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
        srv_cmd = [
            sys.executable,
            "-u",
            "/data/local/guitar_oia_train/audio_match/ear_match_server.py",
            "--host", "127.0.0.1",
            "--port", str(args.port),
            "--device", args.spawn_device,
            "--ckpt-dir", args.ckpt_dir,
        ]
        log_f = open("/tmp/ear_e2e_srv.log", "w", encoding="utf-8")
        proc = subprocess.Popen(srv_cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
        ready = False
        for _ in range(45):
            time.sleep(1.0)
            if proc.poll() is not None:
                break
            try:
                c, h = http_json(f"{base}/api/ear/health", timeout=3)
                if c == 200 and h.get("ready"):
                    ready = True
                    break
            except Exception:
                pass
        if not ready:
            if proc.poll() is None:
                proc.terminate()
            log_f.close()
            print("Server failed to become ready. Log:\n" + Path("/tmp/ear_e2e_srv.log").read_text(errors="replace"))
            sys.exit(1)
    else:
        base = (args.base_url or "http://127.0.0.1:8778").rstrip("/")

    try:
        run_tests(base)
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()


def run_tests(base: str):

    # 1. Health
    code, h = http_json(f"{base}/api/ear/health")
    assert code == 200 and h.get("ok") and h.get("ready"), f"Health failed: {h}"
    print(f"[1/4] /api/ear/health OK: {h}")

    # 2. Separate real 3-guitar full mix (with drums + bass backing)
    mix_path = Path("/data/local/guitar_oia_train/checkpoints/pedalm_ear_0.6b_v1/multi_guitar_stress_v2/multi_guitar_full_mix.wav")
    assert mix_path.exists(), f"Missing test mix: {mix_path}"
    mix_b64 = base64.b64encode(mix_path.read_bytes()).decode("ascii")
    t0 = time.time()
    code, sep = http_json(f"{base}/api/ear/separate", {"audio_b64": mix_b64, "filename": mix_path.name})
    assert code == 200 and sep.get("ok"), f"Separate failed: {sep}"
    segs = sep.get("segments") or []
    assert len(segs) >= 2 and sep.get("multi_guitar_detected"), f"Expected multi-guitar segments: {sep.keys()}"
    print(
        f"[2/4] /api/ear/separate OK ({time.time()-t0:.1f}s): sid={sep['session_id']} "
        f"multi={sep['multi_guitar_detected']} segs={[s['id'] + ':' + s['gain_tag'] for s in segs]} "
        f"preview_bytes={len(segs[0]['preview_wav_b64'])}"
    )

    # 3a. Match init from separated segment (left_rhythm if available else first)
    chosen = next((s["id"] for s in segs if s["id"] == "left_rhythm"), segs[0]["id"])
    t0 = time.time()
    code, mi = http_json(
        f"{base}/api/ear/match_init",
        {"session_id": sep["session_id"], "segment_id": chosen, "instrument": "electric guitar"},
    )
    assert code == 200 and mi.get("ok") and mi.get("dsl"), f"Match init (seg) failed: {mi}"
    print(
        f"[3a/4] /api/ear/match_init (segment={chosen}) OK ({time.time()-t0:.1f}s): "
        f"model={mi['model_tag']} init_sim={mi['init_sim_est']:.3f}\n"
        f"       DSL:\n" + "\n".join("         " + ln for ln in mi["dsl"].splitlines())
    )

    # 3b. Match init directly from isolated guitar WAV (skip separation!)
    iso_wav = Path("/data/local/guitar_oia_train/dataset/audio_match_v1/dataset_v1/test_seen140_wavs/aida19_st_AidaMarshallJVM_03/target_unseen_clean.wav")
    assert iso_wav.exists(), f"Missing isolated test WAV: {iso_wav}"
    iso_b64 = base64.b64encode(iso_wav.read_bytes()).decode("ascii")
    t0 = time.time()
    code, mi2 = http_json(
        f"{base}/api/ear/match_init",
        {"audio_b64": iso_b64, "filename": iso_wav.name, "instrument": "electric guitar"},
    )
    assert code == 200 and mi2.get("ok") and mi2.get("dsl"), f"Match init (direct) failed: {mi2}"
    print(
        f"[3b/4] /api/ear/match_init (direct isolated={iso_wav.name}) OK ({time.time()-t0:.1f}s): "
        f"sid={mi2['session_id']} init_sim={mi2['init_sim_est']:.3f}\n"
        f"       DSL:\n" + "\n".join("         " + ln for ln in mi2["dsl"].splitlines())
    )

    # 4a. Live refinement step with simulated live user dry DI + wet capture
    user_di = Path("/data/local/guitar_oia_train/dataset/audio_match_v1/di_bank_split/guitar_probe/probe_strat.wav")
    di_b64 = base64.b64encode(user_di.read_bytes()).decode("ascii")
    t0 = time.time()
    code, opt1 = http_json(
        f"{base}/api/ear/opt_step",
        {
            "session_id": mi2["session_id"],
            "current_dsl": mi2["dsl"],
            "instrument": "electric guitar",
            "target_threshold": 0.96,
            "max_evals": 24,
            "use_builtin_probe": False,
            "user_dry_wav_b64": di_b64,
        },
    )
    assert code == 200 and opt1.get("ok"), f"opt_step (live DI) failed: {opt1}"
    print(
        f"[4a/4] /api/ear/opt_step (live user DI) OK ({time.time()-t0:.1f}s): "
        f"sim {opt1['current_sim']:.4f} -> {opt1['new_sim']:.4f} "
        f"changed={len(opt1['changed_params'])} reached={opt1['reached_threshold']} metrics={opt1['metrics']}"
    )

    # 4b. Verify auto-stop threshold logic (threshold below current sim -> immediate stop with 0 opt work)
    t0 = time.time()
    code, opt2 = http_json(
        f"{base}/api/ear/opt_step",
        {
            "session_id": mi2["session_id"],
            "current_dsl": opt1["dsl"],
            "instrument": "electric guitar",
            "target_threshold": max(0.50, opt1["new_sim"] - 0.05),
            "max_evals": 24,
            "use_builtin_probe": True,
        },
    )
    assert code == 200 and opt2.get("ok") and opt2.get("reached_threshold") is True, f"opt_step auto-stop failed: {opt2}"
    print(
        f"[4b/4] /api/ear/opt_step (auto-stop threshold) OK ({time.time()-t0:.2f}s): "
        f"sim={opt2['current_sim']:.4f} reached_threshold={opt2['reached_threshold']}"
    )
    print("\nALL 4 EAR MATCH HTTP ENDPOINTS PASSED E2E!")


if __name__ == "__main__":
    main()
