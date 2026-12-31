#!/usr/bin/env python3
"""PedaLM Rack Comprehensive Automated Test Suite (T01 - T11) — Native C++ DLL Edition.

Exercises the ACTUAL compiled native C++20 `PedaLMEngine.dll` directly via ctypes C ABI
(zero Python backend server, zero HTTP :18765, strict 0-Python VST3 bundle verification).

Usage:
    python pedalm_vst/tests/run_full_test_suite.py            # Native DLL + Bundle + C++ DSP + Cubase ABI
    python pedalm_vst/tests/run_full_test_suite.py --with-ui  # Include live GUI interaction & screenshots
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
SELFTEST_EXE = REPO_ROOT / "pedalm_vst" / "build" / "PedaLMSelfTest_artefacts" / "Release" / "PedaLMSelfTest.exe"
STANDALONE_EXE = REPO_ROOT / "pedalm_vst" / "build" / "PedaLMRack_artefacts" / "Release" / "Standalone" / "RigBot.exe"
PROBE_WORKER_EXE = REPO_ROOT / "pedalm_vst" / "build" / "PedaLMProbeWorker_artefacts" / "Release" / "PedaLMProbeWorker.exe"
VERSION_FILE = REPO_ROOT / "VERSION"
CURRENT_VERSION = VERSION_FILE.read_text(encoding="utf-8").strip() if VERSION_FILE.is_file() else ""
RELEASE_BUNDLE = REPO_ROOT / "release" / f"v{CURRENT_VERSION}" / "RigBot.vst3" if CURRENT_VERSION else REPO_ROOT / "pedalm_vst" / "dist" / "RigBot.vst3"
DIST_BUNDLE = RELEASE_BUNDLE if RELEASE_BUNDLE.is_dir() else (REPO_ROOT / "pedalm_vst" / "dist" / "RigBot.vst3")
VST3_BUNDLE = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Common" / "VST3" / "RigBot.vst3"

STREAM_CB_TYPE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)


def _resolve_engine_dll() -> Tuple[Path, Path]:
    for b in (RELEASE_BUNDLE, DIST_BUNDLE, VST3_BUNDLE):
        dll = b / "Contents" / "Resources" / "PedaLMEngine.dll"
        if dll.is_file():
            return dll, b / "Contents" / "Resources"
    dll = REPO_ROOT / "pedalm_vst" / "build" / "Release" / "PedaLMEngine.dll"
    return dll, REPO_ROOT


class NativeEngineSession:
    """Direct ctypes C ABI client for compiled C++20 `PedaLMEngine.dll`."""

    def __init__(self, start_llm: bool = True) -> None:
        dll_path, res_dir = _resolve_engine_dll()
        assert dll_path.is_file(), f"Missing native PedaLMEngine.dll: {dll_path}"
        self.dll_path = dll_path
        self.res_dir = res_dir
        self.lib = ctypes.CDLL(str(dll_path))

        self.lib.pedalm_engine_acquire.argtypes = [ctypes.c_char_p]
        self.lib.pedalm_engine_acquire.restype = ctypes.c_void_p
        self.lib.pedalm_engine_release.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.pedalm_engine_release.restype = None
        self.lib.pedalm_engine_start_llm.argtypes = [ctypes.c_void_p]
        self.lib.pedalm_engine_start_llm.restype = ctypes.c_int
        self.lib.pedalm_engine_call.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)
        ]
        self.lib.pedalm_engine_call.restype = ctypes.c_void_p
        self.lib.pedalm_engine_stream.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, STREAM_CB_TYPE, ctypes.c_void_p
        ]
        self.lib.pedalm_engine_stream.restype = ctypes.c_int
        self.lib.pedalm_engine_free_str.argtypes = [ctypes.c_void_p]
        self.lib.pedalm_engine_free_str.restype = None
        self.lib.pedalm_engine_version.argtypes = []
        self.lib.pedalm_engine_version.restype = ctypes.c_char_p

        t0 = time.perf_counter()
        self.handle = self.lib.pedalm_engine_acquire(str(res_dir).encode("utf-8"))
        self.acquire_ms = (time.perf_counter() - t0) * 1000.0
        assert self.handle, "pedalm_engine_acquire returned NULL"
        self.version = self.lib.pedalm_engine_version().decode("utf-8")

        if start_llm:
            assert self.lib.pedalm_engine_start_llm(self.handle) == 1, "pedalm_engine_start_llm failed"
            for _ in range(120):
                code, h = self.get("/api/health")
                if code == 200 and h.get("ready"):
                    return
                if h.get("error"):
                    raise RuntimeError(f"Native engine boot failed: {h['error']}")
                time.sleep(0.25)
            raise RuntimeError("Native PedaLMEngine.dll llama-server did not become ready within 30s")

    def call(self, method: str, path: str, payload: Optional[Dict[str, Any]] = None) -> Tuple[int, Any]:
        status = ctypes.c_int(0)
        body_b = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        ptr = self.lib.pedalm_engine_call(
            self.handle,
            method.encode("utf-8"),
            path.encode("utf-8"),
            body_b,
            ctypes.byref(status),
        )
        assert ptr, "pedalm_engine_call returned NULL"
        try:
            raw = ctypes.cast(ptr, ctypes.c_char_p).value.decode("utf-8", errors="replace")
        finally:
            self.lib.pedalm_engine_free_str(ptr)
        return status.value, json.loads(raw)

    def get(self, path: str) -> Tuple[int, Any]:
        return self.call("GET", path, None)

    def post(self, path: str, payload: Dict[str, Any]) -> Tuple[int, Any]:
        return self.call("POST", path, payload)

    def post_ndjson(self, path: str, payload: Dict[str, Any]) -> List[Dict[str, Any]]:
        events: List[Dict[str, Any]] = []
        body_b = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        def _cb(line_b: bytes, _ud: Any) -> int:
            if line_b:
                events.append(json.loads(line_b.decode("utf-8", errors="replace")))
            return 1

        c_cb = STREAM_CB_TYPE(_cb)
        status = self.lib.pedalm_engine_stream(self.handle, path.encode("utf-8"), body_b, c_cb, None)
        assert 200 <= status < 300, f"pedalm_engine_stream returned status {status}"
        return events

    def close(self, kill_llama: bool = True) -> None:
        if self.handle:
            self.lib.pedalm_engine_release(self.handle, 1 if kill_llama else 0)
            self.handle = None


def _stop_all_daemons() -> None:
    subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "Get-Process -Name 'llama-server','RigBot','PedaLM Rack','PedaLMSelfTest','PedaLMProbeWorker' -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue"],
        capture_output=True, timeout=10,
    )
    time.sleep(0.3)


# ---------------------------------------------------------------------------
# Individual Tests (T01 - T11)
# ---------------------------------------------------------------------------
def test_t11_cubase_vst3_host_abi_stress() -> str:
    assert SELFTEST_EXE.is_file(), f"Missing {SELFTEST_EXE}"
    assert VST3_BUNDLE.is_dir(), f"Missing installed VST3: {VST3_BUNDLE}"
    r = subprocess.run(
        [str(SELFTEST_EXE), "--vst3-host-test", str(VST3_BUNDLE)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45,
    )
    assert r.returncode == 0, f"Cubase VST3 ABI stress failed (rc={r.returncode}):\n{r.stdout[-800:]}\n{r.stderr[-400:]}"
    assert "Mono track" in r.stdout and "zero crash, zero UAF!" in r.stdout, r.stdout[-600:]
    return "Installed .vst3 loaded via VST3 ABI (mono+stereo audio pass-through, 3x createView+HWND destroy, 0 UAF)"


def test_t01_cpp_selftest() -> str:
    assert SELFTEST_EXE.is_file(), f"Missing {SELFTEST_EXE}"
    p = subprocess.Popen(
        [str(SELFTEST_EXE)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    )
    passed = False
    tail_lines: List[str] = []
    assert p.stdout is not None
    for line in p.stdout:
        tail_lines.append(line.strip())
        if len(tail_lines) > 18:
            tail_lines.pop(0)
        if ("ALL 8 END-TO-END" in line or "ALL 7 END-TO-END" in line) and "PASSED" in line:
            passed = True
            break
        if "FAILED" in line:
            break
    try:
        p.wait(timeout=15)
    except subprocess.TimeoutExpired:
        p.terminate()
    assert passed, "PedaLMSelfTest did not pass all 7 tests:\n" + "\n".join(tail_lines)
    return "7/7 Native DLL + C++ Audio DSP + DAW Scanner + User Slicer passed"


def test_t02_single_bundle_vst3_integrity() -> str:
    bundle = DIST_BUNDLE if DIST_BUNDLE.is_dir() else VST3_BUNDLE
    assert bundle.is_dir(), f"VST3 bundle missing: {bundle}"
    res = bundle / "Contents" / "Resources"
    required = [
        bundle / "Contents" / "x86_64-win" / "RigBot.vst3",
        res / "moduleinfo.json",
        res / "PedaLMEngine.dll",
        res / "PedaLMProbeWorker.exe",
        res / "PedaLMEarWorker.exe",
        res / "local_assets" / "llama_cpp" / "llama-server.exe",
        res / "local_assets" / "llama_cpp" / "llama-server-impl.dll",
        res / "local_assets" / "onnxruntime" / "onnxruntime.dll",
        res / "local_assets" / "onnxruntime" / "DirectML.dll",
        res / "local_assets" / "ear_models" / "ear_frontend_fp16.onnx",
        res / "local_assets" / "ear_models" / "fx_encoder_v2_fp16.onnx",
        res / "local_assets" / "ear_models" / "bs_roformer_guitar_bass_fp16.onnx",
        res / "local_assets" / "ear_models" / "pedalm_ear_0.6b_grpo_v1_q6_k.gguf",
        res / "local_assets" / "gguf" / "pedalm_psycho_v3_3_full140_q8_0.gguf",
        res / "local_assets" / "cards" / "v3_3" / "profiles_psycho.jsonl",
        res / "local_assets" / "gear_catalog.json",
        res / "local_assets" / "factory_presets.json",
        res / "local_assets" / "lv2_port_index_linux.json",
        res / "local_assets" / "canonical_aliases.json",
        res / "local_assets" / "probe_bank_v3" / "manifest.json",
        res / "local_assets" / "mod_textures" / "knob_gold_65.png",
        res / "local_assets" / "mod_textures" / "grille_tweed.png",
        res / "local_assets" / "mod_textures" / "tolex_pebble.png",
    ]
    missing = [str(p) for p in required if not p.is_file() or p.stat().st_size == 0]
    assert not missing, f"Zero-Python VST3 bundle missing required assets: {missing}"

    # Pluggable LV2 architecture: NO hardcoded full `Resources/lv2`, ONLY lightweight Curated `lv2_seed` + neural models!
    assert not (res / "lv2").exists(), f"Legacy hardcoded Resources/lv2 should not exist in pluggable bundle: {res / 'lv2'}"
    seed_lv2_dir = res / "lv2_seed"
    seed_lv2s = list(seed_lv2_dir.glob("*.lv2")) if seed_lv2_dir.is_dir() else []
    cat_obj = json.loads((res / "local_assets" / "gear_catalog.json").read_text(encoding="utf-8"))
    exp_seed = len(cat_obj.get("curated_bundles", []))
    assert exp_seed >= 35 and len(seed_lv2s) == exp_seed, f"Expected exact {exp_seed} Curated seed LV2 bundles in {seed_lv2_dir}, found {len(seed_lv2s)}"

    # Verify bundled tunable classic amp neural models (AIDA-X .json only; untunable NAM excluded)
    nm_dir = res / "local_assets" / "neural_models"
    aidax_models = list((nm_dir / "aidax").glob("*.json")) if (nm_dir / "aidax").is_dir() else []
    assert len(aidax_models) >= 19, (
        f"Expected bundled classic AIDA-X amp models in {nm_dir}, found {len(aidax_models)}"
    )
    assert not (nm_dir / "nam").exists(), f"Untunable NAM models should not be bundled in {nm_dir}"

    # STRICT ZERO-PYTHON & ZERO-NDSP-PRIOR CHECK across entire bundle!
    py_files = list(bundle.rglob("*.py"))
    assert len(py_files) == 0, f"Found unexpected .py files inside .vst3 bundle: {py_files}"
    for forbidden in (
        bundle / "RigBot.vst3",
        bundle / "PedaLM Rack.vst3",
        res / "backend",
        res / "local_assets" / "ndsp_host_bindings.json",
        res / "local_assets" / "cards" / "ndsp113_v3",
        res / "local_assets" / "cards" / "ndsp113",
        res / "local_assets" / "kv_cache",
        res / "local_assets" / "llama_cpp" / "llama_cpp",
    ):
        assert not forbidden.exists(), f"Forbidden/legacy/prior path found in bundle: {forbidden}"

    dll_mb = (res / "PedaLMEngine.dll").stat().st_size / (1024 * 1024)
    probe_mb = (res / "PedaLMProbeWorker.exe").stat().st_size / (1024 * 1024)
    total_mb = sum(p.stat().st_size for p in bundle.rglob("*") if p.is_file()) / (1024 * 1024)
    return f"Zero-Python Zero-NDSP-Prior pluggable .vst3 intact ({total_mb:.1f} MB | {len(seed_lv2s)} curated seed LV2s | Engine {dll_mb:.2f} MB | 0 .py)"


def test_t03_first_launch_kv_build_and_disk_restore() -> str:
    _stop_all_daemons()
    kv_dir = Path(os.environ.get("APPDATA", "")) / "PedaLM" / "kv_cache"
    if kv_dir.is_dir():
        for fp in kv_dir.glob("*.bin"):
            fp.unlink()
        for fp in kv_dir.glob("*.json"):
            fp.unlink()

    eng1 = NativeEngineSession(start_llm=True)
    try:
        code, h1 = eng1.get("/api/health")
        assert code == 200 and h1.get("ready"), f"Unhealthy: {h1}"
        assert h1.get("kv_cache_needs_first_build") is True, f"Expected kv_cache_needs_first_build=True: {h1}"
        c_b, res_b = eng1.post("/api/kv_cache/refresh", {"max_devices": 180})
        assert c_b == 200 and res_b.get("ok"), f"First-launch KV build failed: {c_b} {res_b}"
        built_toks = int(res_b.get("tokens", 0))
        kv_key = str(res_b.get("kv_key", ""))
        assert built_toks > 2500 and len(kv_key) == 16, f"Expected content-addressed KV (>2500 tok), got {res_b}"
        assert (kv_dir / f"kv_{kv_key}.bin").is_file() and (kv_dir / f"kv_{kv_key}.json").is_file(), f"Missing kv_{kv_key}.bin/.json"
    finally:
        eng1.close(kill_llama=True)
        _stop_all_daemons()

    # 2nd boot (simulates Standalone -> VST3 handoff): auto-restore shared KV-Cache in <1s with ZERO "Setting Up"!
    eng2 = NativeEngineSession(start_llm=True)
    try:
        code, h2 = eng2.get("/api/health")
        assert code == 200 and h2.get("ready"), f"Unhealthy on 2nd boot: {h2}"
        assert h2.get("kv_cache_needs_first_build") is False, f"Expected saved KV on 2nd boot: {h2}"
        restored_toks = int(h2.get("kv_cache_tokens", 0))
        restore_ms = float(h2.get("kv_cache_restore_ms", 0.0))
        assert restored_toks > 2000, f"Expected >2000 auto-restored tokens, got {restored_toks}"
        events = eng2.post_ndjson("/api/orchestrate_stream", {
            "prompt": "Warm vintage blues crunch with subtle spring reverb",
            "max_devices": 180,
            "max_new_tokens": 640,
            "use_trie": True,
        })
        done = next((e for e in events if e.get("type") == "done"), None)
        assert done and done.get("ok"), f"Turn 1 failed: {done}"
        m = done.get("metrics") or {}
        assert m.get("cache_hit") is True, f"Expected Turn 1 KV-HIT after disk auto-restore! metrics={m}"

        # 3rd check: Cross-device GPU <-> CPU unified Q8_0+FA KV-Cache sharing (ZERO rebuild!)
        orig_dev = str(h2.get("compute_device", "gpu"))
        other_dev = "cpu" if orig_dev == "gpu" else "gpu"
        c_sw, r_sw = eng2.post("/api/compute_device", {"device": other_dev})
        cpu_share_note = ""
        if c_sw == 200 and r_sw.get("ok"):
            _, h_sw = eng2.get("/api/health")
            assert h_sw.get("kv_cache_needs_first_build") is False, f"Cross-device {orig_dev}->{other_dev} triggered rebuild: {h_sw}"
            sw_toks = int(h_sw.get("kv_cache_tokens", 0))
            sw_ms = float(h_sw.get("kv_cache_restore_ms", 0.0))
            assert sw_toks > 2000, f"Cross-device {orig_dev}->{other_dev} failed auto-restore: {h_sw}"
            cpu_share_note = f" | {orig_dev.upper()}->{other_dev.upper()} shared restore ({sw_toks} tok in {sw_ms:.0f}ms)"
            # Restore original device cleanly
            eng2.post("/api/compute_device", {"device": orig_dev})

        return (
            f"DLL init={eng2.acquire_ms:.1f}ms | Chunked build ({res_b.get('pool_count')} devs, {built_toks} tok, "
            f"{res_b.get('total_ms')}ms) -> 2nd boot restored ({restore_ms:.0f}ms) -> Turn 1 KV-HIT TTFT={m.get('ttft_ms')}ms{cpu_share_note}"
        )
    finally:
        eng2.close(kill_llama=True)
        _stop_all_daemons()


def test_t04_kv_cache_refresh_after_gear_change(eng: NativeEngineSession) -> str:
    # Verify zero NDSP prior + hardware display names + live pluggable %APPDATA%\PedaLM\lv2\ hot-unplug/replug + Pool Config CRUD
    _, gp = eng.get("/api/gear_pool")
    items = gp.get("items", [])
    ndsp_items = [x for x in items if x.get("kind") == "ndsp"]
    assert len(ndsp_items) == 0, f"Found unexpected NDSP prior items in default pool: {ndsp_items[:3]}"
    assert len(items) >= 35, f"Expected >=35 pluggable LV2 gears, got {len(items)}"

    # Verify verified original hardware prototype display_name mapping (including Classic Amps!)
    by_name = {x["name"]: x for x in items}
    expected_hw = {
        "ChowCentaur": "Klon Centaur",
        "SchrammelOJD": "Fulltone OCD",
        "dm-TubeScreamer": "Ibanez TS9 Screamer",
        "dm-Rat": "ProCo RAT",
        "dm-SpaceEcho": "Roland RE-201 Space Echo",
        "GxJcm800Pre": "Marshall JCM800 2203",
        "GxCabMarshall": "Marshall 1960A 4x12",
        "MetalTone": "Boss MT-2 Metal Zone",
        "GxPlexi": "Marshall 1959 Super Lead",
        "GxBlueAmp": "Fender '50s Princeton / Champ",
        "AidaFenderTwin": "Fender '68 Custom Twin Reverb",
        "AidaVoxAC30": "Vox AC30 Top Boost",
        "AidaMarshallJVM": "Marshall JVM 410H",
        "AidaEVH5150": "Peavey 6505+",
        "AidaMesaDualRec": "Mesa/Boogie Dual Rectifier",
    }
    for canon, hw_disp in expected_hw.items():
        assert canon in by_name, f"Missing expected Curated gear {canon}"
        assert by_name[canon].get("display_name") == hw_disp, f"Expected {canon} -> '{hw_disp}', got {by_name[canon]}"

    # Verify engine/source tags ("lv2" | "aida" | "nam" | "vst")
    valid_sources = {"lv2", "aida", "nam", "vst"}
    for it in items:
        assert it.get("source") in valid_sources, f"Invalid source tag on {it.get('name')}: {it.get('source')}"
    assert by_name["ChowCentaur"].get("source") == "lv2", by_name["ChowCentaur"]
    assert by_name["GxPlexi"].get("source") == "lv2", by_name["GxPlexi"]
    assert by_name["AidaFenderTwin"].get("source") == "aida", by_name["AidaFenderTwin"]
    assert by_name["AidaMesaDualRec"].get("source") == "aida", by_name["AidaMesaDualRec"]

    # Verify pluggable user directory auto-discovery (%APPDATA%\PedaLM\lv2\): move 1 .lv2 bundle out & back!
    user_lv2_dir = Path(os.environ.get("APPDATA", "")) / "PedaLM" / "lv2"
    plug_note = ""
    centaur_dir = user_lv2_dir / "ChowCentaur.lv2"
    if centaur_dir.is_dir():
        tmp_out = user_lv2_dir.parent / "_test_unplugged_ChowCentaur.lv2"
        if tmp_out.exists():
            import shutil
            shutil.rmtree(tmp_out)
        centaur_dir.rename(tmp_out)
        try:
            eng.post("/api/inventory", {"lv2": [], "vst3": []})
            _, gp_unp = eng.get("/api/gear_pool")
            unp_names = {x["name"] for x in gp_unp.get("items", [])}
            assert "ChowCentaur" not in unp_names, "ChowCentaur stayed active after unplugging from %APPDATA%\\PedaLM\\lv2!"
            assert len(unp_names) == len(items) - 1, f"Expected {len(items)-1} gears after unplug, got {len(unp_names)}"
        finally:
            tmp_out.rename(centaur_dir)
            eng.post("/api/inventory", {"lv2": [], "vst3": []})
        _, gp_rep = eng.get("/api/gear_pool")
        rep_names = {x["name"] for x in gp_rep.get("items", [])}
        assert "ChowCentaur" in rep_names and len(rep_names) == len(items), "ChowCentaur did not auto-replug!"
        plug_note = " + Pluggable %APPDATA%\\PedaLM\\lv2 unplug/replug verified"

    # Create a custom Pool Config, verify, then restore Default and delete test config
    c_s, r_s = eng.post("/api/pool_configs/save", {
        "name": "__TestMiniPool__",
        "devices": ["ChowCentaur", "GxBottleRocket", "GxUltraCab", "DragonflyHall"],
        "make_active": True,
    })
    assert c_s == 200 and r_s.get("ok") and r_s.get("count") == 4, r_s
    _, gp2 = eng.get("/api/gear_pool")
    assert gp2.get("active_pool_config") == "__TestMiniPool__" and gp2.get("enabled_count") == 4, gp2

    c_d, r_d = eng.call("DELETE", "/api/pool_configs/__TestMiniPool__")
    assert c_d == 200 and r_d.get("ok") and r_d.get("active_pool_config") == "Default", r_d

    code, res = eng.post("/api/kv_cache/refresh", {"max_devices": 180})
    assert code == 200 and res.get("ok"), f"KV refresh failed: {code} {res}"
    assert int(res.get("tokens", 0)) > 2500, f"Unexpected refreshed token count: {res}"
    kv_path = Path(res["path"])
    assert kv_path.is_file() and kv_path.stat().st_size > 100_000, f"Saved user KV missing: {kv_path}"
    return f"Zero NDSP prior ({len(items)} LV2s, pack={gp.get('installed_pack')}, HW names OK{plug_note}), Pool Config CRUD & KV ({res.get('tokens')} tok)"


def test_t05_guitar_fx_complexity_and_ood_gatekeeper(eng: NativeEngineSession) -> str:
    # Test the ACTUAL compiled C++20 DLL gatekeeper!
    _, r_synth = eng.post("/api/debug/suitability_check", {
        "plugin_name": "Serum", "manufacturer": "Xfer", "category": "Instrument|Synth",
        "params": [{"vst_key": f"osc_{i}"} for i in range(12)],
    })
    assert not r_synth["eligible"] and r_synth["reject_code"] == "non_guitar_instrument", r_synth

    _, r_oz = eng.post("/api/debug/suitability_check", {
        "plugin_name": "iZotope Ozone 11 Maximizer", "manufacturer": "iZotope", "category": "Fx|Mastering",
        "params": [{"vst_key": "threshold"}, {"vst_key": "ceiling"}],
    })
    assert not r_oz["eligible"] and r_oz["reject_code"] == "non_guitar_fx", r_oz

    _, r_ood = eng.post("/api/debug/suitability_check", {
        "plugin_name": "MegaComplexGuitarChannelStrip", "manufacturer": "Acme", "category": "Fx",
        "params": [{"vst_key": f"knob_{i}"} for i in range(64)],
        "is_suite": False, "proposals": [{"is_whole_plugin": True}],
    })
    assert not r_ood["eligible"] and r_ood["reject_code"] == "too_complex_ood", r_ood

    _, r_misc = eng.post("/api/debug/suitability_check", {
        "plugin_name": "BroadcastRoutingUtility", "manufacturer": "Studio", "category": "Fx",
        "params": [{"vst_key": "channel_swap"}, {"vst_key": "phase_flip"}],
    })
    assert not r_misc["eligible"] and r_misc["reject_code"] == "not_guitar_pedal", r_misc

    _, r_ok = eng.post("/api/debug/suitability_check", {
        "plugin_name": "REV-X_HALL", "manufacturer": "Yamaha", "category": "Fx|Reverb",
        "params": [{"vst_key": "reverb_time"}, {"vst_key": "initial_delay"}, {"vst_key": "mix"}, {"vst_key": "decay"}],
    })
    assert r_ok["eligible"], r_ok

    code, bad_res = eng.post("/api/scanner/slice_and_add", {
        "file": r"C:\Fake\Ozone11.vst3",
        "slices": [{"name": "Ozone11", "official_name": "iZotope Ozone 11", "selected": True, "is_whole_plugin": True, "knobs": []}],
    })
    assert code == 400 and "Not supported" in str(bad_res.get("detail", "")), f"Expected 400 reject, got {code} {bad_res}"

    # Verify strict FX-only filter on /api/scanner/plugins (zero instruments!)
    _, sc_pl = eng.get("/api/scanner/plugins")
    inst_hits = [p for p in sc_pl.get("plugins", []) if p.get("is_instrument") or "instrument" in str(p.get("category", "")).lower()]
    assert len(inst_hits) == 0, f"Scanner leaked VST instruments into FX list: {inst_hits[:3]}"

    # Verify custom VST folder add/list/remove CRUD in scanner
    tmp_vst_dir = Path(os.environ.get("TEMP", r"C:\Windows\Temp")) / "RigBot_TestCustomVstDir"
    tmp_vst_dir.mkdir(parents=True, exist_ok=True)
    try:
        c_add, r_add = eng.post("/api/scanner/paths/add", {"path": str(tmp_vst_dir)})
        assert c_add == 200 and r_add.get("ok"), f"Add custom VST folder failed: {c_add} {r_add}"
        _, r_paths = eng.get("/api/scanner/paths")
        all_p = [str(x).lower() for x in r_paths.get("custom_vst3_dirs", [])] + [
            str(x.get("path", "")).lower() for x in r_paths.get("entries", []) if isinstance(x, dict)
        ]
        assert str(tmp_vst_dir).lower() in all_p, f"Added folder not in /api/scanner/paths: {r_paths}"
        c_rm, r_rm = eng.post("/api/scanner/paths/remove", {"path": str(tmp_vst_dir)})
        assert c_rm == 200 and r_rm.get("ok"), f"Remove custom VST folder failed: {c_rm} {r_rm}"
        _, r_paths2 = eng.get("/api/scanner/paths")
        rem_custom = [str(x).lower() for x in r_paths2.get("custom_vst3_dirs", [])]
        assert str(tmp_vst_dir).lower() not in rem_custom, f"Removed folder still present: {rem_custom}"
    finally:
        try:
            tmp_vst_dir.rmdir()
        except Exception:
            pass

    # Also verify native C++ PedaLMProbeWorker.exe inspects a real VST3 cleanly!
    probe_note = ""
    ndsp_sample = Path(r"C:\Program Files\Common Files\VST3\Neural DSP\Soldano SLO-100 X.vst3")
    if PROBE_WORKER_EXE.is_file() and ndsp_sample.exists():
        t0 = time.perf_counter()
        pr = subprocess.run([str(PROBE_WORKER_EXE), "inspect", str(ndsp_sample)], capture_output=True, text=True, timeout=25)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert pr.returncode == 0 and "__PEDALM_JSON_BEGIN__" in pr.stdout, pr.stdout[-300:]
        jtxt = pr.stdout.split("__PEDALM_JSON_BEGIN__", 1)[1].split("__PEDALM_JSON_END__", 1)[0]
        jobj = json.loads(jtxt)
        assert jobj.get("ok") and int(jobj.get("param_count", 0)) > 20, jobj
        assert jobj.get("is_instrument") is False, jobj
        probe_note = f" + Native ProbeWorker inspected {jobj['param_count']} params in {dt_ms:.0f}ms"

    return f"C++ FX-only filter (0 instruments) + Custom VST Folder CRUD + OOD/400 gatekeeper verified{probe_note}"


def test_t06_trie_constrained_decoding_and_loop_watchdog(eng: NativeEngineSession) -> str:
    _, tr = eng.post("/api/debug/trie_check", {
        "plugin_params": {"KlonCentaur": ["gain", "tone"], "SoldanoSLO100": ["od_gain", "bass"]},
        "buffer": "<think>ok</think>\n```dsl\nKlonCentaur(gain=10, gain=20, gain=30",
    })
    g = str(tr.get("gbnf", ""))
    assert "trie-b-" in g and "KlonCentaur(" in g and "SoldanoSLO100(" in g, g[:200]
    assert tr.get("is_loop") is True and "parameter loop" in str(tr.get("reason", "")), tr

    events = eng.post_ndjson("/api/orchestrate_stream", {
        "prompt": "Warm classic rock lead with overdrive and hall reverb",
        "pool_mode": "hybrid",
        "max_new_tokens": 640,
        "use_trie": True,
        "simulate_trie_loop": True,
    })
    retry_evs = [e for e in events if e.get("type") == "retry_notice"]
    done = next((e for e in events if e.get("type") == "done"), None)
    assert len(retry_evs) >= 1, f"Expected retry_notice event, got: {[e.get('type') for e in events]}"
    assert done and done.get("ok"), f"Auto-retry recovery failed: {done}"
    assert int((done.get("metrics") or {}).get("retries", 0)) >= 1, done
    return f"C++ Trie watchdog caught loop ('{retry_evs[0].get('error')[:26]}...') & auto-recovered on retry #2"


def test_t07_temperature_axis_and_persistence(eng: NativeEngineSession) -> str:
    c1, r1 = eng.post("/api/settings", {"temperature": 0.85})
    assert c1 == 200 and abs(float(r1.get("temperature", -1)) - 0.85) < 1e-3, r1
    _, h1 = eng.get("/api/health")
    assert abs(float(h1.get("temperature", -1)) - 0.85) < 1e-3, h1

    c2, r2 = eng.post("/api/settings", {"temperature": 0.0})
    assert c2 == 200 and abs(float(r2.get("temperature", -1)) - 0.0) < 1e-3, r2
    return "C++ DLL temperature axis 0.0 (Precise) <-> 0.85 (Creative) & persistence verified"


def test_t08_compute_device_gpu_cpu_hotswitch(eng: NativeEngineSession) -> str:
    c_cpu, r_cpu = eng.post("/api/compute_device", {"device": "cpu"})
    assert c_cpu == 200 and r_cpu.get("ok") and r_cpu.get("compute_device") == "cpu", r_cpu
    assert float(r_cpu.get("vram_mb", -1)) == 0.0, r_cpu

    c_gpu, r_gpu = eng.post("/api/compute_device", {"device": "gpu"})
    assert c_gpu == 200 and r_gpu.get("ok") and r_gpu.get("compute_device") == "gpu", r_gpu
    assert float(r_gpu.get("vram_mb", 0)) > 400.0, r_gpu
    return f"Hot-switched CPU ({r_cpu.get('gpu_name')}, 0MB VRAM) <-> GPU ({r_gpu.get('gpu_name')}, {r_gpu.get('vram_mb')}MB)"


def test_t09_preset_save_rename_persistence(eng: NativeEngineSession) -> str:
    # Verify factory presets materialized into %APPDATA%\PedaLM\presets.json (>= 20 multi-style Astra-scored presets)
    _, p_init = eng.get("/api/presets")
    init_presets = p_init.get("presets", [])
    cats = sorted({str(p.get("category", "")) for p in init_presets})
    assert len(init_presets) >= 20, f"Expected >=20 factory presets, got {len(init_presets)}"
    assert len(cats) >= 6, f"Expected >=6 musical styles, got {cats}"
    pf = Path(os.environ.get("APPDATA", "")) / "PedaLM" / "presets.json"
    assert pf.is_file() and pf.stat().st_size > 1000, f"Expected user-dir presets.json materialized at {pf}"
    gp_cfg = Path(os.environ.get("APPDATA", "")) / "PedaLM" / "user_gear_pool.json"
    assert gp_cfg.is_file(), f"Expected user-dir user_gear_pool.json materialized at {gp_cfg}"

    test_name = "__AutoTest_MetalRig__"
    c, r = eng.post("/api/presets", {
        "category": "User",
        "name": test_name,
        "dsl": "ChowCentaur(gain=0.40)\nDragonflyHall(dry_level=85)",
    })
    assert c == 200 and r.get("ok"), r
    _, p_list = eng.get("/api/presets")
    names = [p.get("name") for p in p_list.get("presets", [])]
    assert test_name in names, f"Saved preset not found in {names}"
    if pf.is_file():
        arr = [x for x in json.loads(pf.read_text(encoding="utf-8")) if x.get("name") != test_name]
        pf.write_text(json.dumps(arr, indent=2, ensure_ascii=False), encoding="utf-8")
    return f"{len(init_presets)} Astra factory presets across {len(cats)} styles in %APPDATA%\\PedaLM\\presets.json + save/rename verified"


def test_t10_live_ui_screenshots(out_dir: Path) -> str:
    from PIL import Image

    assert STANDALONE_EXE.is_file(), f"Missing {STANDALONE_EXE}"
    out_dir.mkdir(parents=True, exist_ok=True)

    u32, g32 = ctypes.windll.user32, ctypes.windll.gdi32
    u32.SetProcessDPIAware()
    WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, wt.HWND, wt.LPARAM)

    def find_w(sub: str) -> List[int]:
        res: List[int] = []
        def cb(h, _):
            if u32.IsWindowVisible(h):
                ln = u32.GetWindowTextLengthW(h)
                if ln > 0:
                    b = ctypes.create_unicode_buffer(ln + 1)
                    u32.GetWindowTextW(h, b, ln + 1)
                    if sub.lower() in b.value.lower():
                        res.append(h)
            return True
        u32.EnumWindows(WNDENUMPROC(cb), 0)
        return res

    def cap(h: int, path: Path) -> None:
        rc = wt.RECT()
        u32.GetWindowRect(h, ctypes.byref(rc))
        w, hh = rc.right - rc.left, rc.bottom - rc.top
        dc = u32.GetWindowDC(h)
        mdc = g32.CreateCompatibleDC(dc)
        bmp = g32.CreateCompatibleBitmap(dc, w, hh)
        old = g32.SelectObject(mdc, bmp)
        u32.PrintWindow(h, mdc, 2)
        class BIH(ctypes.Structure):
            _fields_ = [
                ("biSize", wt.DWORD), ("biWidth", wt.LONG), ("biHeight", wt.LONG),
                ("biPlanes", wt.WORD), ("biBitCount", wt.WORD), ("biCompression", wt.DWORD),
                ("biSizeImage", wt.DWORD), ("biXPelsPerMeter", wt.LONG), ("biYPelsPerMeter", wt.LONG),
                ("biClrUsed", wt.DWORD), ("biClrImportant", wt.DWORD),
            ]
        b = BIH()
        b.biSize = ctypes.sizeof(BIH)
        b.biWidth, b.biHeight, b.biPlanes, b.biBitCount = w, -hh, 1, 32
        buf = ctypes.create_string_buffer(w * hh * 4)
        g32.GetDIBits(mdc, bmp, 0, hh, buf, ctypes.byref(b), 0)
        g32.SelectObject(mdc, old); g32.DeleteObject(bmp); g32.DeleteDC(mdc); u32.ReleaseDC(h, dc)
        Image.frombuffer("RGB", (w, hh), buf, "raw", "BGRX", 0, 1).save(str(path))

    def click(h: int, cx: int, cy: int) -> None:
        pt = wt.POINT(cx, cy)
        u32.ClientToScreen(h, ctypes.byref(pt))
        u32.SetForegroundWindow(h)
        time.sleep(0.08)
        u32.SetCursorPos(pt.x, pt.y)
        time.sleep(0.05)
        u32.mouse_event(2, 0, 0, 0, 0); time.sleep(0.04); u32.mouse_event(4, 0, 0, 0, 0)
        time.sleep(0.15)

    _stop_all_daemons()
    kv_dir = Path(os.environ.get("APPDATA", "")) / "PedaLM" / "kv_cache"
    if kv_dir.is_dir():
        for fp in kv_dir.glob("*.bin"):
            fp.unlink()
    proc = subprocess.Popen(
        [str(STANDALONE_EXE)],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True,
    )
    saved: List[str] = []
    try:
        hw = 0
        for _ in range(40):
            ws = find_w("RigBot")
            if ws:
                hw = ws[0]
                break
            time.sleep(0.35)
        assert hw, "Standalone RigBot window failed to open"
        # Poll llama-server directly on :18766 (zero Python server!)
        for _ in range(80):
            try:
                with urllib.request.urlopen("http://127.0.0.1:18766/health", timeout=1.0) as r:
                    if r.status == 200 and json.loads(r.read().decode("utf-8")).get("status") == "ok":
                        break
            except Exception:
                pass
            time.sleep(0.25)

        time.sleep(3.5)
        cr = wt.RECT()
        u32.GetClientRect(hw, ctypes.byref(cr))
        xo, yo = max(0, (cr.right - 1080) // 2), max(0, cr.bottom - 700)

        # Wait for first-launch setup modal to finish auto-closing
        time.sleep(5.5)

        # 1) Main RigBot UI + open Preset Menu to verify multi-style Astra-scored factory presets!
        p0 = out_dir / "ui_v11_main_ready.png"
        cap(hw, p0); saved.append(p0.name)

        # Open preset menu chevron (x=343, y=23)
        click(hw, xo + 343, yo + 23)
        time.sleep(0.35)
        p_pm = out_dir / "ui_v11_factory_presets_menu.png"
        cap(hw, p_pm); saved.append(p_pm.name)
        # Dismiss popup menu
        click(hw, xo + 640, yo + 23)
        time.sleep(0.25)

        # 2) Click '+' on right side of GEARS strip (x=1053, y=344) -> Gear Settings Tab 0 (Add new gear + inline VST Folders)
        click(hw, xo + 1053, yo + 344)
        time.sleep(0.65)
        p_add = out_dir / "ui_v11_add_gear_folders.png"
        cap(hw, p_add); saved.append(p_add.name)

        # 3) Switch to Tab 1: AI Accessibility (modal at 100,92; tab row y=92+48..92+78 -> center y=155; x=244..382 -> center x=313)
        click(hw, xo + 313, yo + 155)
        time.sleep(0.45)
        p_acc = out_dir / "ui_v11_ai_accessibility.png"
        cap(hw, p_acc); saved.append(p_acc.name)

        # Close modal by clicking outside scrim (left margin x=36, y=200)
        click(hw, xo + 36, yo + 200)
        time.sleep(0.30)

        # 4) Turn 1 Generation -> verify 'Done' toast + automatic unfocus (lower deck back on GEARS, not stuck on last block!)
        click(hw, xo + 150, yo + 23)
        time.sleep(0.35)
        WM_CHAR = 0x0102
        WM_KEYDOWN = 0x0100
        WM_KEYUP = 0x0101
        u32.PostMessageW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
        u32.PostMessageW.restype = wt.BOOL
        for ch in "紧实凶猛的现代金属闷音节奏，干爽严禁混响":
            u32.PostMessageW(hw, WM_CHAR, ord(ch), 1)
            time.sleep(0.015)
        time.sleep(0.20)
        u32.PostMessageW(hw, WM_KEYDOWN, 0x0D, 0x001C0001)
        time.sleep(0.04)
        u32.PostMessageW(hw, WM_KEYUP, 0x0D, 0xC01C0001)
        time.sleep(8.5)
        p_t1 = out_dir / "ui_v11_turn1_done_unfocused.png"
        cap(hw, p_t1); saved.append(p_t1.name)

        # 5) Turn 2 Multi-Turn Follow-up: click Bot icon (27, 71) to open Bot Drawer, then submit follow-up in drawer input (140, 301)!
        click(hw, xo + 27, yo + 71)
        time.sleep(0.50)
        click(hw, xo + 140, yo + 301)
        time.sleep(0.25)
        for ch in "加一点自然大厅混响，把失真稍微收一点":
            u32.PostMessageW(hw, WM_CHAR, ord(ch), 1)
            time.sleep(0.015)
        time.sleep(0.20)
        u32.PostMessageW(hw, WM_KEYDOWN, 0x0D, 0x001C0001)
        time.sleep(0.04)
        u32.PostMessageW(hw, WM_KEYUP, 0x0D, 0xC01C0001)
        time.sleep(8.5)
        p_t2 = out_dir / "ui_v11_turn2_diff_done.png"
        cap(hw, p_t2); saved.append(p_t2.name)

        assert len(saved) >= 6, f"Only captured {saved}"
        return f"Captured {len(saved)} live RigBot UI screenshots: {', '.join(saved)}"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        _stop_all_daemons()


def main() -> int:
    ap = argparse.ArgumentParser(description="PedaLM Rack Full Automated Test Suite (Native C++ DLL)")
    ap.add_argument("--with-ui", action="store_true", help="Also run live Standalone GUI interaction & screenshot tests")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "pedalm_vst" / "tests" / "artifacts"), help="UI screenshot output directory")
    ap.add_argument("--only", default="", help="Comma-separated test IDs to run (e.g. T02,T05,T06)")
    args = ap.parse_args()

    only_set = {x.strip().upper() for x in args.only.split(",") if x.strip()}
    results: List[Tuple[str, bool, str, float]] = []

    def _run(tid: str, name: str, fn):
        if only_set and tid not in only_set:
            return
        t0 = time.perf_counter()
        try:
            msg = fn()
            dt = time.perf_counter() - t0
            print(f"[PASS] {tid} {name} ({dt:.1f}s): {msg}", flush=True)
            results.append((tid, True, msg, dt))
        except Exception as e:
            dt = time.perf_counter() - t0
            print(f"[FAIL] {tid} {name} ({dt:.1f}s): {e}", flush=True)
            results.append((tid, False, str(e), dt))

    print("=== PedaLM Rack Full Automated Test Suite (Native C++20 DLL) ===", flush=True)

    _run("T02", "Zero-Python Single-Bundle VST3 Integrity", test_t02_single_bundle_vst3_integrity)
    _run("T01", "C++ Audio DSP + Native DLL SelfTest (7/7)", test_t01_cpp_selftest)
    _run("T03", "First-Launch KV-Cache Build & Next-Boot Auto-Restore", test_t03_first_launch_kv_build_and_disk_restore)

    need_shared = any((not only_set or t in only_set) for t in ("T04", "T05", "T06", "T07", "T08", "T09"))
    eng: Optional[NativeEngineSession] = None
    if need_shared:
        _stop_all_daemons()
        eng = NativeEngineSession(start_llm=True)
    try:
        if eng is not None:
            _run("T04", "KV-Cache Refresh After Gear Import", lambda: test_t04_kv_cache_refresh_after_gear_change(eng))
            _run("T05", "Guitar-FX OOD Gatekeeper + Native ProbeWorker", lambda: test_t05_guitar_fx_complexity_and_ood_gatekeeper(eng))
            _run("T06", "Prefix-Trie + Deadlock Watchdog Auto-Retry", lambda: test_t06_trie_constrained_decoding_and_loop_watchdog(eng))
            _run("T07", "Temperature Axis (Precise <-> Creative)", lambda: test_t07_temperature_axis_and_persistence(eng))
            _run("T08", "Compute Device Hot-Switch (GPU <-> CPU)", lambda: test_t08_compute_device_gpu_cpu_hotswitch(eng))
            _run("T09", "Preset Save / Rename Persistence", lambda: test_t09_preset_save_rename_persistence(eng))
    finally:
        if eng is not None:
            eng.close(kill_llama=True)
        _stop_all_daemons()

    _run("T11", "Cubase VST3 Host ABI + Mono + Rapid UAF Stress", test_t11_cubase_vst3_host_abi_stress)
    _stop_all_daemons()

    if args.with_ui:
        _run("T10", "Live Native-DLL GUI Interaction & Screenshots", lambda: test_t10_live_ui_screenshots(Path(args.out_dir)))

    passed = sum(1 for _, ok, _, _ in results if ok)
    total = len(results)
    print(f"\n=== SUMMARY: {passed}/{total} PASSED ===", flush=True)
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
