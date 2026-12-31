#!/usr/bin/env python3
"""End-to-End Integration & Zero-Shot 158-Device Pool Test for PedaLM v3.3 in Native C++ RigBot.

Exercises the ACTUAL compiled `PedaLMEngine.dll` + `local_assets/cards/v3_3/profiles_psycho.jsonl`
+ `local_assets/gguf/pedalm_psycho_v3_3_full140_q8_0.gguf` across:
  - 6 Zero-Shot tests targeting the 18 brand-new Windows RigBot gears (NEVER in Full-140 training!)
  - 4 In-Domain Full-140 (AIDA-19 + LV2 + Dry-Strict + Single-Block) tests
  - 2 Surgical Multi-Turn Edits (single-axis brighten + atomic remove reverb)
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
STREAM_CB_TYPE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)


def _stop_llama() -> None:
    subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "Get-Process -Name 'llama-server' -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue"],
        capture_output=True, timeout=10,
    )
    time.sleep(0.3)


class DirectEngine:
    def __init__(self, dll_path: Path, res_dir: Path, gguf_override: Optional[Path] = None) -> None:
        if gguf_override is not None:
            os.environ["PEDALM_GGUF_PATH"] = str(gguf_override)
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

        self.handle = self.lib.pedalm_engine_acquire(str(res_dir).encode("utf-8"))
        assert self.handle, "pedalm_engine_acquire failed"
        assert self.lib.pedalm_engine_start_llm(self.handle) == 1, "pedalm_engine_start_llm failed"
        for _ in range(160):
            code, h = self.call("GET", "/api/health")
            if code == 200 and h.get("ready"):
                return
            if h.get("error"):
                raise RuntimeError(f"Engine boot error: {h['error']}")
            time.sleep(0.25)
        raise RuntimeError("Engine LLM boot timed out (40s)")

    def call(self, method: str, path: str, payload: Optional[Dict[str, Any]] = None) -> Tuple[int, Any]:
        st = ctypes.c_int(0)
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        ptr = self.lib.pedalm_engine_call(self.handle, method.encode(), path.encode(), body, ctypes.byref(st))
        assert ptr, f"NULL return from {method} {path}"
        try:
            raw = ctypes.cast(ptr, ctypes.c_char_p).value.decode("utf-8", errors="replace")
        finally:
            self.lib.pedalm_engine_free_str(ptr)
        return st.value, json.loads(raw)

    def stream(self, path: str, payload: Dict[str, Any]) -> List[Dict[str, Any]]:
        evs: List[Dict[str, Any]] = []
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        def _cb(line_b: bytes, _ud: Any) -> int:
            if line_b:
                evs.append(json.loads(line_b.decode("utf-8", errors="replace")))
            return 1

        c_cb = STREAM_CB_TYPE(_cb)
        st = self.lib.pedalm_engine_stream(self.handle, path.encode(), body, c_cb, None)
        assert 200 <= st < 300, f"stream status={st}"
        return evs

    def close(self) -> None:
        if self.handle:
            self.lib.pedalm_engine_release(self.handle, 1)
            self.handle = None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", type=Path, required=True)
    ap.add_argument("--dll", type=Path, default=REPO_ROOT / "pedalm_vst/build/Release/PedaLMEngine.dll")
    ap.add_argument("--res-dir", type=Path, default=REPO_ROOT)
    ap.add_argument("--use-trie", action="store_true", help="Enable GBNF/Trie constraint")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    _stop_llama()
    eng = DirectEngine(args.dll, args.res_dir, gguf_override=args.gguf)
    try:
        _, h = eng.call("GET", "/api/health")
        print(f"[Engine Ready] backend={h.get('backend')} | device={h.get('compute_device')} | model={args.gguf.name}", flush=True)

        # Verify pool & fixed prototypes
        _, gp = eng.call("GET", "/api/gear_pool")
        items = gp.get("items", [])
        by_name = {x["name"]: x for x in items}
        enabled = [x["name"] for x in items if x.get("enabled", True)]
        print(f"[Gear Pool] total_items={len(items)} | enabled={len(enabled)}", flush=True)
        for check_nm, exp_sub in [
            ("GxStudioPre", "Alembic"),
            ("GxEpic", "Epiphone"),
            ("GxBlueAmp", "Princeton"),
            ("GxUVox720k", "Univox"),
        ]:
            if check_nm in by_name:
                dn = str(by_name[check_nm].get("display_name", ""))
                print(f"  HW Check {check_nm}: '{dn}' (ok={exp_sub.lower() in dn.lower()})", flush=True)

        # Build / warm KV-Cache for ALL available devices (up to 180)
        c_kv, r_kv = eng.call("POST", "/api/kv_cache/refresh", {"max_devices": 180})
        print(f"[KV Cache] status={c_kv} | ok={r_kv.get('ok')} | pool_count={r_kv.get('pool_count')} | tokens={r_kv.get('tokens')} | ms={r_kv.get('total_ms')}", flush=True)

        cases = [
            # 6 Zero-Shot Unseen New RigBot Gears (from the +18 gears NOT in Full-140 training!)
            ("zs01_revv_g4", "给我做一个带 Revv G4 的现代高增益金属节奏音色，干爽贴脸不要混响", ["AidaRevvG4"], True, False),
            ("zs02_friedman", "用 Friedman Small Box 做一个紧实有力的现代英伦硬摇滚节奏音色，配一点房间混响", ["AidaFriedmanSmallBox"], False, False),
            ("zs03_wah", "用 Dunlop CryBaby 哇音单块配清音管箱做 70s 放克节奏，不要混响", ["GxSwitchlessWah"], True, False),
            ("zs04_leslie_spring", "用 Leslie 旋转喇叭和弹簧混响配清音箱头做 60s 复古迷幻风琴感音色", ["SetBfreeWhirl", "SpringReverb"], False, False),
            ("zs05_univibe_sb", "只要一个 Uni-Vibe 迷幻相位调制单块，不要加箱头箱体和其他块", ["GxVibe"], False, True),
            ("zs06_oc2_bass", "用 Boss OC-2 低八度单块和法兹单块配贝斯箱头做一个厚重合成器质感贝斯音色", ["GxOC2"], False, False),
            # 4 In-Domain Full-140 Tones
            ("id01_modern_metal", "紧实凶猛的现代金属闷音，干爽贴脸不要混响", [], True, False),
            ("id02_80s_chorus_clean", "给我做一个带 Fender Twin 的清澈梦幻 80s 合唱清音，配宽广板式混响", ["AidaFenderTwin"], False, False),
            ("id03_marshall_crunch", "给我做一个带 Marshall 的经典英伦布鲁斯微破音色，不要延迟和混响", ["AidaMarshallJMP", "GxPlexi", "GxJcm800Pre", "AidaMarshallJCM900", "AidaMarshallJVM"], True, False),
            ("id04_single_od", "只要一个清亮的过载单块，不要加箱头箱体", [], False, True),
        ]

        results = []
        board_for_mt = None
        for cid, prompt, expect_any, dry_strict, exact_one in cases:
            avail_exp = [e for e in expect_any if e in by_name]
            t0 = time.perf_counter()
            evs = eng.stream("/api/orchestrate_stream", {
                "prompt": prompt,
                "max_devices": 180,
                "max_new_tokens": 900,
                "use_trie": bool(args.use_trie),
            })
            dt_ms = (time.perf_counter() - t0) * 1000.0
            done = next((e for e in evs if e.get("type") == "done"), None)
            ok = bool(done and done.get("ok"))
            board = (done or {}).get("pedalboard") or (done or {}).get("board") or {}
            blocks = board.get("blocks") or []
            dsl = (done or {}).get("dsl") or ""
            plgs = [b.get("plugin") for b in blocks] if blocks else re.findall(r"^([A-Za-z0-9_.-]+)\(", dsl, re.M)
            m = (done or {}).get("metrics") or {}

            hit_ok = True
            if avail_exp:
                if cid == "zs04_leslie_spring":
                    hit_ok = any(e in plgs for e in avail_exp)
                else:
                    hit_ok = any(e in plgs for e in avail_exp)
            dry_ok = True
            if dry_strict:
                dry_ok = not any("reverb" in str(by_name.get(p, {}).get("slot", "")).lower() for p in plgs)
            one_ok = (len(plgs) == 1) if exact_one else (len(plgs) >= 1)
            row = {
                "id": cid,
                "ok": ok,
                "hit_ok": hit_ok,
                "dry_ok": dry_ok,
                "one_ok": one_ok,
                "pass": ok and hit_ok and dry_ok and one_ok,
                "plugins": plgs,
                "ttft_ms": m.get("ttft_ms"),
                "gen_tps": m.get("gen_tps"),
                "cache_hit": m.get("cache_hit"),
                "wall_ms": round(dt_ms, 1),
                "dsl": dsl,
            }
            results.append(row)
            if cid == "id02_80s_chorus_clean" and ok and dsl:
                board_for_mt = (board if blocks else {"dsl": dsl, "plugins": plgs})
            print(
                f"  [{cid:22s}] pass={str(row['pass']):5s} | plgs={plgs} | "
                f"hit={hit_ok} dry={dry_ok} 1blk={one_ok} | TTFT={row['ttft_ms']}ms | kv={row['cache_hit']}",
                flush=True,
            )

        # 2 Surgical Multi-Turn Edits starting from id02_80s_chorus_clean
        mt_results = []
        if board_for_mt is not None:
            prev_dsl_mt = next((r["dsl"] for r in results if r["id"] == "id02_80s_chorus_clean"), "")
            prev_plgs_mt = next((r["plugins"] for r in results if r["id"] == "id02_80s_chorus_clean"), [])
            for mid, mq in [
                ("mt01_brighter", "再亮一点，高频穿透力更强，其他块尽量别动"),
                ("mt02_remove_reverb", "把混响去掉，其他块和参数保持原样"),
            ]:
                t0 = time.perf_counter()
                mt_prompt = f"当前效果器链：\n```dsl\n{prev_dsl_mt}\n```\n\n修改需求：{mq}"
                evs = eng.stream("/api/orchestrate_stream", {
                    "prompt": mt_prompt,
                    "current_dsl": prev_dsl_mt,
                    "max_devices": 180,
                    "max_new_tokens": 768,
                    "use_trie": bool(args.use_trie),
                })
                dt_ms = (time.perf_counter() - t0) * 1000.0
                done = next((e for e in evs if e.get("type") == "done"), None)
                ok = bool(done and done.get("ok"))
                ndsl = (done or {}).get("dsl") or ""
                nb = (done or {}).get("pedalboard") or (done or {}).get("board") or {}
                nplgs = [b.get("plugin") for b in (nb.get("blocks") or [])] if nb.get("blocks") else re.findall(r"^([A-Za-z0-9_.-]+)\(", ndsl, re.M)
                if mid == "mt02_remove_reverb":
                    check_ok = ok and bool(nplgs) and not any("reverb" in str(by_name.get(p, {}).get("slot", "")).lower() for p in nplgs)
                else:
                    check_ok = ok and bool(ndsl) and (ndsl.strip() != prev_dsl_mt.strip())
                mt_row = {
                    "id": mid,
                    "ok": ok,
                    "pass": check_ok,
                    "prev_plugins": prev_plgs_mt,
                    "new_plugins": nplgs,
                    "wall_ms": round(dt_ms, 1),
                    "dsl": ndsl,
                }
                mt_results.append(mt_row)
                print(f"  [{mid:22s}] pass={str(check_ok):5s} | {mt_row['prev_plugins']} -> {nplgs} ({dt_ms:.0f}ms)", flush=True)

        n_pass = sum(1 for r in results if r["pass"]) + sum(1 for r in mt_results if r["pass"])
        n_tot = len(results) + len(mt_results)
        summary = {
            "gguf": str(args.gguf),
            "use_trie": bool(args.use_trie),
            "pool_total": len(items),
            "pool_enabled": len(enabled),
            "kv_tokens": r_kv.get("tokens"),
            "pass_count": n_pass,
            "total_count": n_tot,
            "st_results": results,
            "mt_results": mt_results,
        }
        print(f"\n=== RIGBOT 158-POOL TEST SUMMARY: {n_pass}/{n_tot} PASSED (trie={args.use_trie}) ===", flush=True)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    finally:
        eng.close()
        _stop_llama()


if __name__ == "__main__":
    main()
