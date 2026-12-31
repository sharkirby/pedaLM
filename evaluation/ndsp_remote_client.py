#!/usr/bin/env python3
"""Remote Client for the Local Windows Neural DSP 48 kHz Render Bridge (EVAL-ONLY!).

Runs on `nitze_684` (connecting to `http://127.0.0.1:18765` forwarded over SSH `-R`)
so all NDSP unseen-hardware evaluations (`MC48`, `E28`, `Original NDSP-GT-64`) execute
end-to-end on `nitze_684` without manual `scp` round-trips!
"""
from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_BRIDGE_URL = os.environ.get("NDSP_BRIDGE_URL", "http://127.0.0.1:18765")


def _http_json(
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: float = 600.0,
    retries: int = 8,
    backoff_s: float = 5.0,
) -> Dict[str, Any]:
    # Always bypass HTTP proxies for loopback bridge traffic!
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    last_err: Optional[Exception] = None
    for attempt in range(1, max(1, retries) + 1):
        try:
            if data is None:
                req = urllib.request.Request(url, method="GET")
            else:
                req = urllib.request.Request(
                    url,
                    data=data,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
            with opener.open(req, timeout=timeout) as resp:
                raw = resp.read()
                return json.loads(raw.decode("utf-8"))
        except (
            http.client.IncompleteRead,
            http.client.RemoteDisconnected,
            http.client.HTTPException,
            urllib.error.URLError,
            ConnectionResetError,
            ConnectionRefusedError,
            BrokenPipeError,
            TimeoutError,
            OSError,
            json.JSONDecodeError,
        ) as e:
            last_err = e
            if attempt >= retries:
                raise
            wait = backoff_s * min(attempt, 3)
            print(
                f"[ndsp_remote_client] Attempt {attempt}/{retries} failed ({type(e).__name__}: {e}); "
                f"retrying in {wait:.0f}s...",
                flush=True,
            )
            time.sleep(wait)
    raise RuntimeError(f"Unreachable retry exit: {last_err}")


class NDSPRemoteClient:
    def __init__(self, base_url: str = DEFAULT_BRIDGE_URL):
        self.base_url = base_url.rstrip("/")

    def health(self, timeout: float = 15.0) -> Dict[str, Any]:
        return _http_json(f"{self.base_url}/health", None, timeout=timeout)

    def render_board(
        self,
        board: Optional[Dict[str, Any]] = None,
        *,
        raw_text: Optional[str] = None,
        di_key: str = "rock_strat",
        return_wav_b64: bool = True,
        save_wav_path: Optional[Path] = None,
        timeout: float = 120.0,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"di_key": di_key, "return_wav_b64": return_wav_b64 or (save_wav_path is not None)}
        if board is not None:
            payload["board"] = board
        if raw_text is not None:
            payload["raw_text"] = raw_text
        res = _http_json(f"{self.base_url}/render", payload, timeout=timeout)
        if save_wav_path is not None and res.get("ok") and res.get("wav_b64"):
            save_wav_path.parent.mkdir(parents=True, exist_ok=True)
            save_wav_path.write_bytes(base64.b64decode(res["wav_b64"]))
        return res

    def render_batch(
        self,
        items: List[Dict[str, Any]],
        *,
        save_wav_dir: Optional[Path] = None,
        prefix: str = "",
        chunk_size: int = 16,
        timeout: float = 600.0,
    ) -> List[Dict[str, Any]]:
        all_res: List[Dict[str, Any]] = []
        if save_wav_dir is not None:
            save_wav_dir.mkdir(parents=True, exist_ok=True)
        eff_chunk = max(1, min(int(chunk_size), 4))
        for i in range(0, len(items), eff_chunk):
            chunk = items[i : i + eff_chunk]
            resp = _http_json(
                f"{self.base_url}/render_batch",
                {"items": chunk, "return_wav_b64": save_wav_dir is not None},
                timeout=timeout,
            )
            for r in resp.get("results", []):
                if save_wav_dir is not None and r.get("ok") and r.get("wav_b64"):
                    fname = f"{prefix}__{r['id']}.wav" if prefix else f"{r['id']}.wav"
                    (save_wav_dir / fname).write_bytes(base64.b64decode(r["wav_b64"]))
                    r["wav"] = fname
                r.pop("wav_b64", None)
                all_res.append(r)
        return all_res

    def eval_mc48_file(
        self,
        infer_json: Path,
        out_dir: Path,
        suite_e_json: Optional[Path] = None,
        timeout: float = 900.0,
    ) -> Dict[str, Any]:
        d = json.loads(infer_json.read_text(encoding="utf-8"))
        tag = d["tag"]
        outs = d["outputs"]
        # Step 1: Run full MC48 + E28 render & scoring on Bridge without giant 110 MB WAV blob!
        payload: Dict[str, Any] = {
            "tag": tag,
            "outputs": outs,
            "return_wavs": False,
        }
        if suite_e_json and suite_e_json.exists():
            payload["suite_e_cases"] = json.loads(suite_e_json.read_text(encoding="utf-8")).get("suite_e_cases", [])
        resp = _http_json(f"{self.base_url}/eval_mc48", payload, timeout=timeout)
        if not resp.get("ok"):
            raise RuntimeError(f"Bridge eval_mc48 failed: {resp}")

        # Step 2: Fetch each audio_ok MC48 WAV via small RAM-cached chunks (chunk_size=4, ~4.5 MB/req)
        wav_dir = out_dir / "rendered_wavs"
        wav_dir.mkdir(parents=True, exist_ok=True)
        for mode_k in ("MC48_free", "MC48_trie"):
            if mode_k not in outs or mode_k not in (resp.get("results") or {}):
                continue
            by_id = {it["id"]: it for it in outs[mode_k]}
            fetch_items = []
            for s in resp["results"][mode_k].get("samples") or []:
                if not (s.get("audio_ok") and s.get("wav")):
                    continue
                if (wav_dir / s["wav"]).exists() and (wav_dir / s["wav"]).stat().st_size > 1000:
                    continue
                it = by_id.get(s["id"])
                if it:
                    fetch_items.append({"id": s["id"], "di_key": it["di"], "raw_text": it.get("raw_text") or ""})
            if fetch_items:
                self.render_batch(
                    fetch_items,
                    save_wav_dir=wav_dir,
                    prefix=f"{tag}__{mode_k}",
                    chunk_size=4,
                    timeout=300.0,
                )

        rep_path = out_dir / "mc48_local_render_report.json"
        out_dir.mkdir(parents=True, exist_ok=True)
        report = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.exists() else {"models": {}}
        report["models"][tag] = resp["results"]
        rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return resp["results"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Remote client for Windows NDSP Render Bridge (EVAL-ONLY)")
    ap.add_argument("--url", default=DEFAULT_BRIDGE_URL)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("health")

    p_smoke = sub.add_parser("smoke")
    p_smoke.add_argument("--out-wav", type=Path, default=Path("/tmp/ndsp_bridge_smoke.wav"))

    p_mc = sub.add_parser("eval-mc48")
    p_mc.add_argument("--infer-json", type=Path, nargs="+", required=True)
    p_mc.add_argument("--out-dir", type=Path, required=True)
    p_mc.add_argument("--suite-e-json", type=Path, default=None)

    args = ap.parse_args()
    cli = NDSPRemoteClient(args.url)

    if args.cmd == "health":
        print(json.dumps(cli.health(), indent=2, ensure_ascii=False))
        return

    if args.cmd == "smoke":
        t0 = time.time()
        board = {
            "blocks": [
                {"plugin": "KlonCentaur", "params": {"gain": 0.35, "treble": 0.55, "output": 0.55}},
                {"plugin": "SoldanoSLO100", "params": {"gain": 0.62, "bass": 0.48, "middle": 0.56, "treble": 0.58, "master": 0.50}},
                {"plugin": "CabPeavey5150V30", "params": {}},
            ]
        }
        r = cli.render_board(board, di_key="rock_strat", save_wav_path=args.out_wav)
        r_disp = {k: v for k, v in r.items() if k != "wav_b64"}
        r_disp["wav_bytes"] = args.out_wav.stat().st_size if args.out_wav.exists() else 0
        r_disp["client_total_s"] = round(time.time() - t0, 2)
        print(json.dumps(r_disp, indent=2, ensure_ascii=False))
        return

    if args.cmd == "eval-mc48":
        for jp in args.infer_json:
            t0 = time.time()
            mres = cli.eval_mc48_file(jp, args.out_dir, suite_e_json=args.suite_e_json)
            tag = json.loads(jp.read_text(encoding="utf-8"))["tag"]
            print(f"\n=== BRIDGE MC48+E28 RENDER: {tag} ({time.time()-t0:.1f}s) ===", flush=True)
            for mk, r in mres.items():
                if mk.startswith("MC48_"):
                    print(
                        f"  [{tag:22s} | {mk:10s}] Exec={r['exec_pct']:5.1f}% | BadP={r['bad_param_pct']:5.2f}% | "
                        f"uniq={r['uniq_ndsp']}/113 ({r['suites_used']}/8 suites)",
                        flush=True,
                    )
                else:
                    print(
                        f"  [{tag:22s} | {mk:10s}] PASS={r['sym_pass_pct']:5.1f}% | QC={r['audio_ok_pct']:5.1f}% | "
                        f"unt={r['untouched_pct']:5.1f}% | BadP={r['bad_param_pct']:4.2f}% | phys={r['phys_audio_dir_pct']}% | {r['by_cat']}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
