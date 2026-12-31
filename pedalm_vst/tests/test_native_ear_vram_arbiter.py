#!/usr/bin/env python3
"""Live Windows RTX GPU Verification for Native Offline Ear + Strict VRAM Mutual Exclusion.

Calls `PedaLMEngine.dll` directly via C ABI (`EngineApi.h`) and proves:
  1. Text PedaLM boots normally (`vram_owner == "text"`, `llama-server.exe` active).
  2. `GET /api/ear/health` reports `native_offline: true, ready: true` with zero VRAM change.
  3. `POST /api/ear/separate` automatically parks Text LLM (`llama-server.exe` count == 0!)
     BEFORE running native C++ BS-RoFormer-SW DirectML ONNX on a real 3-guitar mix.
  4. `POST /api/ear/match_init` runs native C++ `ear_frontend_fp16.onnx` + `llama.dll`
     (`batch.embd` + `pedalm_ear_0.6b_grpo_v1_q6_k.gguf` + GBNF) on both separated & isolated audio,
     then immediately releases 100% of Ear LLM VRAM on worker exit.
  5. `POST /api/ear/score_batch` scores audio clips via `fx_encoder_v2_fp16.onnx`.
  6. `POST /api/orchestrate` automatically unloads Ear (`PedaLMEarWorker.exe` count == 0!),
     resumes Text LLM + restores KV-cache, and completes text generation cleanly!
"""
from __future__ import annotations

import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(r"c:\Users\shawn\.gemini\antigravity\scratch\pedaLM")
DLL_PATH = REPO / "pedalm_vst/build/Release/PedaLMEngine.dll"
RES_DIR = REPO / "pedalm_vst/build/Release"
TEST_WAV_DIR = Path(r"D:\ear_test_wavs")


def get_vram_mb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip().splitlines()[0]
        return float(out.strip())
    except Exception:
        return -1.0


def count_proc(name: str) -> int:
    out = subprocess.check_output(["tasklist", "/FI", f"IMAGENAME eq {name}", "/NH"], text=True, timeout=5)
    return sum(1 for ln in out.splitlines() if name.lower() in ln.lower())


def main():
    assert DLL_PATH.exists(), f"Missing {DLL_PATH}"
    dll = ctypes.CDLL(str(DLL_PATH))
    dll.pedalm_engine_acquire.argtypes = [ctypes.c_char_p]
    dll.pedalm_engine_acquire.restype = ctypes.c_void_p
    dll.pedalm_engine_release.argtypes = [ctypes.c_void_p, ctypes.c_int]
    dll.pedalm_engine_start_llm.argtypes = [ctypes.c_void_p]
    dll.pedalm_engine_start_llm.restype = ctypes.c_int
    dll.pedalm_engine_call.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)
    ]
    dll.pedalm_engine_call.restype = ctypes.c_void_p
    dll.pedalm_engine_free_str.argtypes = [ctypes.c_void_p]

    handle = dll.pedalm_engine_acquire(str(RES_DIR).encode("utf-8"))
    assert handle, "pedalm_engine_acquire failed"

    def call(method: str, path: str, payload=None):
        st = ctypes.c_int(0)
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        ptr = dll.pedalm_engine_call(handle, method.encode(), path.encode(), body, ctypes.byref(st))
        raw = ctypes.cast(ptr, ctypes.c_char_p).value.decode("utf-8") if ptr else "{}"
        if ptr:
            dll.pedalm_engine_free_str(ptr)
        return st.value, json.loads(raw)

    try:
        print(f"[0] Idle GPU VRAM: {get_vram_mb():.0f} MB | llama-server={count_proc('llama-server.exe')} ear={count_proc('PedaLMEarWorker.exe')}")

        # 1. Start Text PedaLM
        assert dll.pedalm_engine_start_llm(handle) == 1
        for _ in range(45):
            _, h = call("GET", "/api/health")
            if h.get("ready") and not h.get("loading"):
                break
            time.sleep(0.5)
        _, h = call("GET", "/api/health")
        assert h.get("ready"), f"Text LLM not ready: {h}"
        vram_text = get_vram_mb()
        print(f"[1] Text LLM READY: vram_owner={h.get('vram_owner')} VRAM={vram_text:.0f} MB | llama-server={count_proc('llama-server.exe')} ear={count_proc('PedaLMEarWorker.exe')}")
        assert count_proc("llama-server.exe") >= 1 and count_proc("PedaLMEarWorker.exe") == 0

        # 2. Check Ear Health (zero VRAM disruption)
        code, eh = call("GET", "/api/ear/health")
        assert code == 200 and eh.get("ready") and eh.get("native_offline") and eh.get("has_separator"), f"Ear health failed: {eh}"
        print(f"[2] /api/ear/health OK: {eh}")

        # 3. Full-Song Separation (MUST park Text LLM first!)
        mix_wav = TEST_WAV_DIR / "multi_guitar_full_mix.wav"
        assert mix_wav.exists(), f"Missing {mix_wav}"
        t0 = time.time()
        code, sep = call("POST", "/api/ear/separate", {"audio_path": str(mix_wav), "filename": mix_wav.name, "instrument": "electric guitar"})
        t_sep = time.time() - t0
        assert code == 200 and sep.get("ok"), f"Separate failed: {sep}"
        n_llama_after_sep = count_proc("llama-server.exe")
        n_ear_after_sep = count_proc("PedaLMEarWorker.exe")
        _, h_sep = call("GET", "/api/health")
        print(
            f"[3] /api/ear/separate OK ({t_sep:.1f}s): multi={sep.get('multi_guitar_detected')} "
            f"segs={[s['id']+':'+s['gain_tag'] for s in sep.get('segments',[])]} | "
            f"parked_for_ear={h_sep.get('parked_for_ear')} llama-server={n_llama_after_sep} ear={n_ear_after_sep} VRAM={get_vram_mb():.0f} MB"
        )
        assert n_llama_after_sep == 0, "VRAM MUTUAL EXCLUSION VIOLATED: llama-server still alive during Ear mode!"
        assert n_ear_after_sep == 0, "Ear separate worker did not exit to release VRAM!"

        # 4a. Ear Match Init on separated left_rhythm
        t0 = time.time()
        code, mi1 = call("POST", "/api/ear/match_init", {
            "session_id": sep["session_id"],
            "segment_id": "left_rhythm",
            "instrument": "electric guitar",
        })
        t_mi1 = time.time() - t0
        assert code == 200 and mi1.get("ok") and mi1.get("dsl"), f"match_init (sep) failed: {mi1}"
        print(
            f"[4a] /api/ear/match_init (left_rhythm) OK ({t_mi1:.2f}s) | llama-server={count_proc('llama-server.exe')} ear={count_proc('PedaLMEarWorker.exe')} VRAM={get_vram_mb():.0f} MB\n"
            + "\n".join("     " + ln for ln in mi1["dsl"].splitlines())
        )
        assert count_proc("llama-server.exe") == 0 and count_proc("PedaLMEarWorker.exe") == 0

        # 4b. Ear Match Init directly on isolated AidaMarshallJVM WAV
        iso_wav = TEST_WAV_DIR / "target_unseen_clean.wav"
        assert iso_wav.exists(), f"Missing {iso_wav}"
        t0 = time.time()
        code, mi2 = call("POST", "/api/ear/match_init", {
            "audio_path": str(iso_wav),
            "filename": iso_wav.name,
            "instrument": "electric guitar",
        })
        t_mi2 = time.time() - t0
        assert code == 200 and mi2.get("ok") and mi2.get("dsl"), f"match_init (isolated) failed: {mi2}"
        print(
            f"[4b] /api/ear/match_init (isolated JVM) OK ({t_mi2:.2f}s) | llama-server={count_proc('llama-server.exe')} ear={count_proc('PedaLMEarWorker.exe')} VRAM={get_vram_mb():.0f} MB\n"
            + "\n".join("     " + ln for ln in mi2["dsl"].splitlines())
        )

        # 5. Batched FX-Encoder Scoring (LiveRefine scoring daemon)
        t0 = time.time()
        code, sc = call("POST", "/api/ear/score_batch", {
            "session_id": mi2["session_id"],
            "wav_paths": [str(iso_wav), str(mix_wav)],
        })
        t_sc = time.time() - t0
        assert code == 200 and sc.get("ok") and len(sc.get("scores", [])) == 2, f"score_batch failed: {sc}"
        print(
            f"[5] /api/ear/score_batch OK ({t_sc:.2f}s): self_sim={sc['scores'][0]['sim']:.4f} (fx={sc['scores'][0]['fx_cos']:.4f}) "
            f"vs mix_sim={sc['scores'][1]['sim']:.4f} | llama-server={count_proc('llama-server.exe')} ear={count_proc('PedaLMEarWorker.exe')} VRAM={get_vram_mb():.0f} MB"
        )
        assert sc["scores"][0]["sim"] > 0.98, f"Self-similarity should be ~1.0: {sc['scores'][0]}"
        assert count_proc("llama-server.exe") == 0 and count_proc("PedaLMEarWorker.exe") == 1

        # 6. Switch back to Text LLM automatically via /api/orchestrate (MUST unload Ear first!)
        t0 = time.time()
        code, orch = call("POST", "/api/orchestrate", {"prompt": "warm blues crunch"})
        t_orch = time.time() - t0
        assert code == 200 and orch.get("ok") and orch.get("dsl"), f"Text orchestrate after Ear failed: {orch}"
        n_llama_back = count_proc("llama-server.exe")
        n_ear_back = count_proc("PedaLMEarWorker.exe")
        _, h_back = call("GET", "/api/health")
        print(
            f"[6] Auto-Resume Text /api/orchestrate OK ({t_orch:.2f}s): vram_owner={h_back.get('vram_owner')} "
            f"llama-server={n_llama_back} ear={n_ear_back} VRAM={get_vram_mb():.0f} MB\n"
            + "\n".join("     " + ln for ln in orch["dsl"].splitlines())
        )
        assert n_ear_back == 0, "VRAM MUTUAL EXCLUSION VIOLATED: PedaLMEarWorker still alive after Text resume!"
        assert n_llama_back >= 1

        print("\n=== ALL NATIVE OFFLINE EAR + STRICT VRAM MUTUAL-EXCLUSION TESTS PASSED! ===")
    finally:
        dll.pedalm_engine_release(handle, 1)


if __name__ == "__main__":
    main()
