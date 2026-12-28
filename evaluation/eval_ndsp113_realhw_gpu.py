#!/usr/bin/env python3
"""Controlled A/B Experiment (Real Modeled Hardware Names) + Frontier LLM Baselines (Astra 6.3 & DeepSeek V4.1).

Uses the EXACT SAME 113 empirically probed Neural DSP `Card-Psycho v2.5` profiles as
`eval_ndsp113_zeroshot_gpu.py`, changing ONLY the device identifiers from suite-prefixed
`Ndsp<Artist>*` to their authentic modeled physical hardware names (`ndsp_real_hw_names.py`,
e.g. `Peavey5150Block`, `SoldanoSLO100`, `MarshallJCM800`, `MesaJP2CLead`, `FenderVibroverb64`,
`MatchlessDC30`, `KlonCentaur`, `DRV1981Rat`, `WamplerEgoComp`, `SlideRIGDualComp`, etc.).

Evaluates 5 models on the EXACT SAME 16 Suite-S scratch prompts + 28 Suite-E surgical edits:
  1. PedaLM `V13_GRPO` (0.6B)      — Free & Dynamic-Trie
  2. PedaLM `V14_GRPO_v2` (0.6B)   — Free & Dynamic-Trie
  3. PedaLM `V14.1_VarBind` (0.6B) — Free & Dynamic-Trie
  4. `Astra_6.3` (`gpt-6.3-astra`) — Frontier text baseline on exact same 113-card prompt
  5. `DeepSeek_V4.1` (`deepseek-v4.1-flash`) — Frontier text baseline on exact same 113-card prompt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_ndsp113_zeroshot_gpu import (  # type: ignore
    CARD_DIR_NDSP113,
    _board_to_dsl_text,
    build_ndsp113_catalog_prompt,
    build_suite_e_ndsp113_edits,
    build_suite_s_ndsp113_scratch,
    load_ndsp113_profiles,
)
from ndsp_real_hw_names import NDSP_TO_REAL_HW  # type: ignore
from shared_prefix_qwen3 import StaticPrefixGenerator  # type: ignore
from sp_dsl_trie import SPDSLTrieIndex  # type: ignore

API_SYNTAX_ADDON = (
    "\n\nSP-DSL 语法格式要求：请先简短思考，再将最终效果器链放在 ```dsl ... ``` 代码块内，"
    "每行一个按信号流从前到后串联的效果器块，格式为 `设备名(旋钮1=数值, 旋钮2=数值)`"
    "（无改动或用默认参数可写 `设备名()`），设备名与旋钮名必须严格与目录一致，"
    "严禁使用 JSON、注释或箭头连接符。示例：\n"
    "```dsl\nWamplerEgoComp(comp=55, blend=60)\nFenderVibroverb64(volume=35, treble=58)\nCabVibroverb115()\n```"
)

PROXY_URL = "http://127.0.0.1:7890"


def _rename_text_ndsp_to_hw(text: str) -> str:
    # Sort longest keys first so no prefix collisions occur
    out = text
    for old in sorted(NDSP_TO_REAL_HW.keys(), key=len, reverse=True):
        if old in out:
            out = out.replace(old, NDSP_TO_REAL_HW[old])
    return out


def build_realhw_profiles_and_suites(card_dir: Path = CARD_DIR_NDSP113) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    raw_profs = load_ndsp113_profiles(card_dir)
    hw_profs: Dict[str, Dict[str, Any]] = {}
    for ndsp_nm, prof in raw_profs.items():
        hw_nm = NDSP_TO_REAL_HW[ndsp_nm]
        pc = dict(prof)
        pc["name"] = hw_nm
        pc["orig_ndsp_name"] = ndsp_nm
        hw_profs[hw_nm] = pc

    cases_s = build_suite_s_ndsp113_scratch()
    cases_e_raw = build_suite_e_ndsp113_edits()
    cases_e: List[Dict[str, Any]] = []
    for c in cases_e_raw:
        cc = dict(c)
        cc["q"] = _rename_text_ndsp_to_hw(c["q"])
        cc["prev"] = [(NDSP_TO_REAL_HW[nm], dict(ps)) for nm, ps in c["prev"]]
        new_checks = []
        for chk in c["checks"]:
            kind = chk[0]
            if kind in ("knob_dir", "knob_dir_any"):
                new_checks.append((kind, NDSP_TO_REAL_HW[chk[1]], *chk[2:]))
            elif kind == "no_plugin":
                new_checks.append((kind, NDSP_TO_REAL_HW[chk[1]]))
            elif kind == "has_any_plugin":
                new_checks.append((kind, [NDSP_TO_REAL_HW[p] for p in chk[1]]))
            else:
                new_checks.append(chk)
        cc["checks"] = new_checks
        cases_e.append(cc)
    return hw_profs, cases_s, cases_e


def call_openai_compat_api(
    conn: Dict[str, str],
    model_name: str,
    sys_prompt: str,
    user_content: str,
    max_tokens: int = 8192,
) -> Dict[str, Any]:
    url = conn["url"].rstrip("/") + "/v1/chat/completions"
    key = conn["key"]
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": PROXY_URL, "https": PROXY_URL})
    )
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    t0 = time.time()
    last_err = ""
    for attempt in range(6):
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "User-Agent": "curl/8.0",
            },
        )
        try:
            with opener.open(req, timeout=240) as r:
                data = json.loads(r.read().decode("utf-8"))
            ch = data["choices"][0]
            msg = ch["message"]
            finish_reason = ch.get("finish_reason")
            content = (msg.get("content") or "").strip()
            reasoning = (msg.get("reasoning_content") or "").strip()
            if reasoning and content == reasoning:
                # Truncated inside reasoning_content: keep as unclosed <think> rather than duplicating
                full_text = f"<think>\n{reasoning}"
            elif reasoning and content:
                # If model put ```dsl...``` before a trailing <think>...</think>, keep the dsl after </think>
                import re as _re
                c_no_think = _re.sub(r"<think>.*?</think>", "", content, flags=_re.S).strip()
                if "```" in c_no_think or "(" in c_no_think:
                    full_text = f"<think>\n{reasoning}\n</think>\n{c_no_think}"
                else:
                    full_text = f"<think>\n{reasoning}\n</think>\n{content}"
            elif reasoning:
                full_text = f"<think>\n{reasoning}"
            else:
                full_text = content
            return {
                "ok": True,
                "raw_text": full_text,
                "finish_reason": finish_reason,
                "usage": data.get("usage") or {},
                "elapsed_s": round(time.time() - t0, 2),
            }
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:260]
            last_err = f"HTTP {e.code}: {body}"
            if e.code in (429, 500, 502, 503, 504) and attempt < 5:
                time.sleep(min(20.0, 2.5 * (1.5 ** attempt)))
                continue
            break
        except Exception as e:
            last_err = repr(e)
            if attempt < 5:
                time.sleep(min(15.0, 2.0 * (attempt + 1)))
                continue
            break
    return {"ok": False, "raw_text": "", "error": last_err, "usage": {}, "elapsed_s": round(time.time() - t0, 2)}


def run_api_baseline(
    tag: str,
    conn_file: Path,
    model_name: str,
    sp_l0: str,
    cases_s: List[Dict[str, Any]],
    cases_e: List[Dict[str, Any]],
    out_dir: Path,
    workers: int = 6,
) -> Dict[str, Any]:
    ckpt_p = out_dir / f"ckpt_{tag}.json"
    if ckpt_p.exists():
        print(f"  [Cached API] {tag} loaded from {ckpt_p}", flush=True)
        return json.loads(ckpt_p.read_text(encoding="utf-8"))["outputs"]

    conn = json.loads(conn_file.read_text(encoding="utf-8"))
    api_sys = sp_l0 + API_SYNTAX_ADDON
    t0 = time.time()
    print(f"\n================ API BASELINE: {tag} ({model_name}, workers={workers}) ================", flush=True)

    # Warmup 1 call first so server-side prompt caching activates before fanning out!
    s0 = cases_s[0]
    w0 = call_openai_compat_api(conn, model_name, api_sys, s0["q"])
    print(f"  [{tag}] warmup {s0['id']} ok={w0['ok']} ({w0['elapsed_s']}s) usage={w0.get('usage')}", flush=True)

    def _run_s(c: Dict[str, Any]) -> Dict[str, Any]:
        r = call_openai_compat_api(conn, model_name, api_sys, c["q"])
        return {"id": c["id"], "raw_text": r["raw_text"], "ok": r["ok"], "elapsed_s": r["elapsed_s"], "usage": r.get("usage")}

    def _run_e(c: Dict[str, Any]) -> Dict[str, Any]:
        u_msg = f"当前 LV2 音色链：\n```dsl\n{_board_to_dsl_text(c['prev'])}\n```\n\n修改需求：{c['q']}"
        r = call_openai_compat_api(conn, model_name, api_sys, u_msg)
        return {"id": c["id"], "raw_text": r["raw_text"], "ok": r["ok"], "elapsed_s": r["elapsed_s"], "usage": r.get("usage")}

    preds_s = [{"id": s0["id"], "raw_text": w0["raw_text"], "ok": w0["ok"], "elapsed_s": w0["elapsed_s"], "usage": w0.get("usage")}]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        preds_s.extend(list(ex.map(_run_s, cases_s[1:])))
    print(f"  [{tag}] finished S_scratch (ok={sum(x['ok'] for x in preds_s)}/{len(preds_s)})", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        preds_e = list(ex.map(_run_e, cases_e))
    print(f"  [{tag}] finished E_edit_L0 (ok={sum(x['ok'] for x in preds_e)}/{len(preds_e)}) in {time.time()-t0:.1f}s", flush=True)

    tot_in = sum((x.get("usage") or {}).get("prompt_tokens", 0) for x in preds_s + preds_e)
    tot_out = sum((x.get("usage") or {}).get("completion_tokens", 0) for x in preds_s + preds_e)
    print(f"  [{tag}] total tokens: prompt={tot_in}, completion={tot_out}", flush=True)

    mout = {
        "S_scratch_free": [{"id": x["id"], "raw_text": x["raw_text"]} for x in preds_s],
        "E_edit_L0_free": [{"id": x["id"], "raw_text": x["raw_text"]} for x in preds_e],
    }
    ckpt_p.write_text(
        json.dumps({"tag": tag, "model": model_name, "tokens": {"prompt": tot_in, "completion": tot_out}, "outputs": mout}, ensure_ascii=False),
        encoding="utf-8",
    )
    return mout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--card-dir", type=Path, default=CARD_DIR_NDSP113)
    ap.add_argument("--use-thd24-tier", action="store_true")
    ap.add_argument("--compact-cabs", action="store_true")
    ap.add_argument("--max-k", type=int, default=8)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "checkpoints/eval_ndsp113_realhw")
    ap.add_argument("--only", default=None, help="Comma-separated tags: V14_GRPO_v2,V14.1_VarBind,V14.2_Unified_SFT,V14.2_Unified_GRPO,Astra_6.3,DeepSeek_V4.1,merge")
    ap.add_argument("--extra-model", action="append", default=[], help="Extra local model(s) as TAG=PATH (repeatable)")
    ap.add_argument("--api-workers", type=int, default=6)
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    hw_profs, cases_s, cases_e = build_realhw_profiles_and_suites(args.card_dir)
    sp_l0, pp_all = build_ndsp113_catalog_prompt(
        hw_profs,
        include_l0=True,
        max_k=args.max_k,
        use_thd24_tier=args.use_thd24_tier,
        compact_cabs=args.compact_cabs,
    )
    print(f"Loaded {len(hw_profs)} Real-HW-Named Neural DSP profiles from {args.card_dir} (use_thd24_tier={args.use_thd24_tier}, compact_cabs={args.compact_cabs}, max_k={args.max_k})!", flush=True)
    for ln in sp_l0.splitlines():
        if ln.startswith("- AMP/箱头:"):
            print("  TopIndex:", ln, flush=True)
            break

    only_set = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None

    local_models = [
        ("V13_GRPO", str(ROOT / "checkpoints/qwen3_0.6b_grpo_v13_ood_acoustic")),
        ("V14_GRPO_v2", str(ROOT / "checkpoints/qwen3_0.6b_grpo_v14_p2a_v2")),
        ("V14.1_VarBind", str(ROOT / "checkpoints/qwen3_0.6b_v14_1_varbind")),
        ("V14.2_SFT", str(ROOT / "checkpoints/qwen3_0.6b_sft_v14_2")),
        ("V14.2_GRPO", str(ROOT / "checkpoints/qwen3_0.6b_grpo_v14_2_zero_trie")),
        ("V14.2_Unified_SFT", str(ROOT / "checkpoints/qwen3_0.6b_sft_v14_2_unified")),
        ("V14.2_Unified_GRPO", str(ROOT / "checkpoints/qwen3_0.6b_grpo_v14_2_unified")),
    ]
    for spec in args.extra_model:
        if "=" in spec:
            et, ep = spec.split("=", 1)
            local_models.append((et.strip(), ep.strip()))
    api_models = [
        ("Astra_6.3", ROOT / ".astra_channel_conn.json", "gpt-6.3-astra"),
        ("DeepSeek_V4.1", ROOT / ".deepseek_channel_conn.json", "deepseek-v4.1-flash"),
    ]

    prefix_tokens: Dict[str, int] = {}
    model_outputs: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}

    for mtag, mpath in local_models:
        ckpt_p = args.out_dir / f"ckpt_{mtag}.json"
        if only_set is not None and mtag not in only_set:
            if ckpt_p.exists():
                d_ck = json.loads(ckpt_p.read_text(encoding="utf-8"))
                model_outputs[mtag] = d_ck["outputs"]
                prefix_tokens.update(d_ck.get("prefix_tokens") or {})
            continue
        if ckpt_p.exists():
            d_ck = json.loads(ckpt_p.read_text(encoding="utf-8"))
            model_outputs[mtag] = d_ck["outputs"]
            prefix_tokens.update(d_ck.get("prefix_tokens") or {})
            print(f"  [Cached GPU] {mtag} loaded from {ckpt_p}", flush=True)
            continue

        tm = time.time()
        print(f"\n================ REAL-HW GPU INFERENCE: {mtag} on {args.device} ================", flush=True)
        tok = AutoTokenizer.from_pretrained(mpath)
        prefix_tokens["L0_True"] = len(tok.encode(sp_l0))
        print(f"  Real-HW 113-NDSP Prefix Tokens: L0=True -> {prefix_tokens['L0_True']}", flush=True)

        mdl = AutoModelForCausalLM.from_pretrained(mpath, dtype=torch.bfloat16, attn_implementation="sdpa").to(args.device).eval()
        vocab_cache = SPDSLTrieIndex.build_vocab_cache(tok)
        t_tr = time.time()
        trie_hw = SPDSLTrieIndex(tok, plugin_params_override=pp_all, constrain_params=True, vocab_cache=vocab_cache)
        print(f"  Built Real-HW 113-NDSP Dynamic-Trie in {1000*(time.time()-t_tr):.1f} ms", flush=True)

        runner = StaticPrefixGenerator(mdl, tok, sp_l0)
        mout: Dict[str, List[Dict[str, Any]]] = {}
        for mode_k, use_trie in [("S_scratch_free", False), ("S_scratch_trie", True)]:
            preds = []
            for c in cases_s:
                txt, _, _, _ = runner.generate_greedy(
                    [{"role": "user", "content": c["q"]}],
                    max_new_tokens=560,
                    trie_index=(trie_hw if use_trie else None),
                )
                preds.append({"id": c["id"], "raw_text": txt})
            mout[mode_k] = preds
            print(f"  [{mtag}] finished {mode_k} (n={len(preds)})", flush=True)

        for mode_k, use_trie in [("E_edit_L0_free", False), ("E_edit_L0_trie", True)]:
            preds = []
            for c in cases_e:
                u_msg = f"当前 LV2 音色链：\n```dsl\n{_board_to_dsl_text(c['prev'])}\n```\n\n修改需求：{c['q']}"
                txt, _, _, _ = runner.generate_greedy(
                    [{"role": "user", "content": u_msg}],
                    max_new_tokens=480,
                    trie_index=(trie_hw if use_trie else None),
                )
                preds.append({"id": c["id"], "raw_text": txt})
            mout[mode_k] = preds
            print(f"  [{mtag}] finished {mode_k} (n={len(preds)})", flush=True)

        ckpt_p.write_text(
            json.dumps({"tag": mtag, "prefix_tokens": prefix_tokens, "outputs": mout}, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"  [Saved checkpoint] {ckpt_p} ({time.time()-tm:.1f}s)", flush=True)
        del runner, mdl
        torch.cuda.empty_cache()
        model_outputs[mtag] = mout

    for tag, cfile, mname in api_models:
        ckpt_p = args.out_dir / f"ckpt_{tag}.json"
        if only_set is not None and tag not in only_set:
            if ckpt_p.exists():
                model_outputs[tag] = json.loads(ckpt_p.read_text(encoding="utf-8"))["outputs"]
            continue
        model_outputs[tag] = run_api_baseline(tag, cfile, mname, sp_l0, cases_s, cases_e, args.out_dir, workers=args.api_workers)

    if only_set is None or "merge" in only_set:
        out_json = args.out_dir / "ndsp113_realhw_infer_outputs.json"
        out_json.write_text(
            json.dumps(
                {
                    "elapsed_s": round(time.time() - t0, 1),
                    "naming_scheme": "real_hardware_names",
                    "prefix_tokens": prefix_tokens,
                    "suite_s_cases": cases_s,
                    "suite_e_cases": cases_e,
                    "models": model_outputs,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nMERGED ALL {len(model_outputs)} MODELS -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
