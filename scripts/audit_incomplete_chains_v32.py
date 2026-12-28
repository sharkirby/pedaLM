#!/usr/bin/env python3
"""Step 3A: Rigorous Deterministic + DeepSeek-V4.1 Intent-Consistency Audit on ALL Clean-109 ST Chains.

Audits EVERY Clean-109 Single-Turn row in:
  - `dataset/v8_multiturn_sp_dsl/train_single_turn.jsonl`
  - `dataset/packed_qwen06b_v13_acoustic_sp/train.jsonl` (`single_turn_acoustic` + `cat_canonical`)

Two-Stage Audit:
  1. Hard Deterministic Hygiene Gate (0% tolerance for broken DSP / explicit constraint violation):
       - Dead/bypassed blocks (`SchrammelOJD` lv2_enabled=0, `CsChorus1/TripleChorus` zero mod, `CsPhaser1` out_mix=0)
       - Multi-amp chains (`>=2` amps) or consecutive duplicate plugins (`GxPlexi -> GxPlexi`)
       - Guitar prompt using Bass-exclusive amp/cab (`GxSVT/GxVBassPreAmp/GxCabBass15/GxAlembic`)
       - Explicit negative-constraint violation (e.g. `不要混响/干爽贴脸` containing reverb; `别加压缩` containing comp; etc.)
       - Uncabbed raw guitar tube amp (`slot=='amp'`, no built-in cab, no `cab` block, electric guitar) -> ALWAYS MISMATCH!
  2. Batched Semantic Intent Auditor (`deepseek-v4.1-flash`, 12 parallel threads):
       - Audits EVERY incomplete chain (missing amp and/or cab) PLUS any suspect/flagged chain!
       - Classifies strictly into:
           * `KEEP_VALID`: chain genuinely fulfills the user's natural-language prompt as-is (do NOT touch!)
           * `REPAIR_MISMATCH`: prompt is a valid musical tone request, but the chain contradicts/fails it -> queue for Astra 6.3 2-turn closed-loop repair!
           * `DROP_NONSENSE`: prompt itself is self-contradictory or garbled -> drop permanently!
       - Outputs `audit_report_v32.json`, `clean_kept_v8_v13.jsonl`, and `repair_queue_v32.jsonl`.
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import sp_dsl  # type: ignore

DS_CONN_PATH = ROOT / ".astra_channel_conn.json"
DS_MODEL = "gpt-6.3-astra"
PROXY_URL = "http://127.0.0.1:7890"
OUT_DIR = ROOT / "dataset/audit_v32"
BASS_EXCL = {"GxSVT", "GxVBassPreAmp", "GxCabBass15", "GxAlembic"}
HIDDEN_BYPASS = {"lv2_enabled", "bypass", "enabled", "enable", "active"}

NEG_RULES = [
    ("no_reverb", re.compile(r"(?:不要|别加|别用|禁[用止]?|严禁|不带|零|去[掉除]?|别挂|千万别加[^，。；]*?)混响|干爽贴脸|纯干声"), "reverb"),
    ("no_delay",  re.compile(r"(?:不要|别加|别用|禁[用止]?|严禁|不带|零|去[掉除]?|别挂|千万别加[^，。；]*?)(?:延迟|回声)"), "delay"),
    ("no_comp",   re.compile(r"(?:不要|别加|别用|禁[用止]?|严禁|不带|去[掉除]?)(?:独立)?压缩"), "comp"),
    ("no_chorus", re.compile(r"(?:不要|别加|别用|禁[用止]?|严禁|不带|千万别加[^，。；]*?)合唱"), "chorus"),
    ("no_fuzz",   re.compile(r"(?:不要|别加|别用|禁[用止]?|严禁|不带|千万别加[^，。；]*?)法兹"), "fuzz"),
    ("no_drive",  re.compile(r"(?:不要|别加|别用|禁[用止]?|严禁|不带)(?:任何)?(?:过载|失真)"), "drive"),
]


def _extract_think(txt: str) -> str:
    m = re.search(r"<think>(.*?)</think>", txt or "", flags=re.S)
    return m.group(1).strip() if m else ""


def _clean_board(board: Dict[str, Any], c109: Dict[str, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not board or not board.get("blocks") or board.get("topology") == "sp_tree":
        return None
    out_blks = []
    for blk in board["blocks"]:
        nm = str(blk.get("plugin") or "").strip()
        if nm not in c109:
            return None
        prof = c109[nm]
        req_en = (prof.get("requires_enable") or {}).get("symbol")
        kmap = {k["symbol"]: k for k in prof["knobs"]}
        clean_ps: Dict[str, float] = {}
        for k, v in (blk.get("params") or {}).items():
            if k not in kmap or not isinstance(v, (int, float)):
                continue
            ko = kmap[k]
            if ko.get("hidden_bypass") or (k.lower() in HIDDEN_BYPASS and k != req_en):
                continue
            fv = float(v)
            lo, hi, df = float(ko["min"]), float(ko["max"]), float(ko["default"])
            if k != req_en and abs(fv - df) <= 0.015 * max(abs(hi - lo), 1e-6):
                continue
            clean_ps[k] = round(fv, 4)
        out_blks.append({"plugin": nm, "params": clean_ps})
    return {"topology": "serial", "blocks": out_blks}


def _hard_hygiene_flags(q: str, board: Dict[str, Any], orig_board: Dict[str, Any], c109: Dict[str, Dict[str, Any]], inst_hint: str) -> List[str]:
    flags: List[str] = []
    blks = board["blocks"]
    orig_blks = orig_board.get("blocks") or blks
    nms = [b["plugin"] for b in blks]
    slots = [c109[n]["slot"] for n in nms]
    slot_set = set(slots)

    # Dead bypassed blocks (check original params before default stripping!)
    for b in orig_blks:
        nm = b["plugin"]
        ps = b.get("params") or {}
        if nm == "SchrammelOJD" and float(ps.get("lv2_enabled", 0.0)) < 0.5:
            flags.append("dead_ojd")
        if nm in ("CsChorus1", "TripleChorus") and not any(abs(float(ps.get(k, 0.0))) > 1e-4 for k in ("mod_amp_1", "mod_amp_2", "delay")):
            flags.append("dead_chorus")
        if nm == "CsPhaser1" and abs(float(ps.get("out_mix", 0.0))) < 1e-4:
            flags.append("dead_phaser")

    for i in range(len(nms) - 1):
        if nms[i] == nms[i + 1]:
            flags.append("dup_consecutive")
            break
    if slots.count("amp") >= 2:
        flags.append("multi_amp")

    is_bass_q = bool(re.search(r"贝斯|bass", q, re.I))
    is_gt_q = (bool(re.search(r"吉他|guitar", q, re.I)) or inst_hint == "electric guitar") and not is_bass_q
    if is_gt_q and any(n in BASS_EXCL for n in nms):
        flags.append("guitar_uses_bass_amp")

    for rname, pat, kind in NEG_RULES:
        if pat.search(q):
            hit = False
            if kind == "reverb":
                hit = "reverb" in slot_set
            elif kind == "delay":
                hit = "delay" in slot_set
            elif kind == "comp":
                hit = "comp" in slot_set
            elif kind == "chorus":
                hit = any("chorus" in n.lower() for n in nms)
            elif kind == "fuzz":
                hit = any(t in n.lower() for n in nms for t in ("fuzz", "muff", "fz1", "sunface", "axisface", "tonemachine", "tonebender"))
            elif kind == "drive":
                hit = "drive" in slot_set
            if hit:
                flags.append(f"neg_{rname}")

    has_amp = "amp" in slot_set
    has_cab = "cab" in slot_set or any("自带箱体" in str(t) for n in nms for t in (c109[n].get("topology_hints") or []))
    if not is_bass_q:
        if has_amp and not has_cab:
            flags.append("incomp_uncabbed_guitar_amp")
        elif (not has_amp) and has_cab:
            flags.append("incomp_guitar_cab_only")
        elif (not has_amp) and (not has_cab):
            flags.append("incomp_guitar_neither")
    else:
        if (not has_amp) and (not has_cab):
            flags.append("incomp_bass_neither")
    return sorted(set(flags))


def _call_ds_batch(conn: Dict[str, str], batch: List[Dict[str, Any]]) -> Dict[str, Dict[str, str]]:
    """Audit a batch of 25 suspect/incomplete (prompt, chain) pairs via DeepSeek-V4.1 (ultra-compact JSON)."""
    items_txt = []
    for it in batch:
        items_txt.append(f"{it['uid']} | Q:{it['prompt'][:120]} | C:{it['chain_desc']} | F:{','.join(it['flags'])}")
    prompt = (
        "你是严格电吉他/贝斯音色质检专家。逐条判定【Q意图】与【C效果器链】是否匹配。\n"
        "- `K` (KEEP_VALID): 链条完全满足意图且声学合理（如贝斯DI不需箱体、单块请求只给单块、失真前级进箱体且无约束违背）。\n"
        "- `R` (REPAIR_MISMATCH): 意图清晰但链条货不对板/硬伤（吉他完整音色缺箱头或箱体、未接箱体的生箱头、违背负向约束、死块、重复箱头、漏点名效果器）。\n"
        "- `D` (DROP_NONSENSE): Q本身自相矛盾或胡言乱语。\n"
        "- `b`: 1=电贝斯意图, 0=电吉他意图。\n\n"
        + "\n".join(items_txt) + "\n\n"
        "仅输出紧凑JSON数组：[{\"id\":\"...\",\"v\":\"K|R|D\",\"b\":0,\"r\":\"6字内\"}]"
    )

    url = conn["url"].rstrip("/") + "/v1/chat/completions"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": PROXY_URL, "https": PROXY_URL}))
    payload = {
        "model": DS_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1,
        "max_tokens": 2600,
    }
    vmap = {"K": "KEEP_VALID", "R": "REPAIR_MISMATCH", "D": "DROP_NONSENSE", "KEEP_VALID": "KEEP_VALID", "REPAIR_MISMATCH": "REPAIR_MISMATCH", "DROP_NONSENSE": "DROP_NONSENSE"}
    for attempt in range(6):
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {conn['key']}", "Content-Type": "application/json", "User-Agent": "curl/8.0"},
        )
        try:
            with opener.open(req, timeout=90) as r:
                data = json.loads(r.read().decode("utf-8"))
            txt = (data["choices"][0]["message"].get("content") or "").strip()
            m = re.search(r"\[.*\]", txt, flags=re.S)
            if not m:
                raise ValueError(f"No JSON array: {txt[:120]}")
            arr = json.loads(m.group(0))
            out: Dict[str, Dict[str, str]] = {}
            for obj in arr:
                uid = str(obj.get("id") or "")
                vd = vmap.get(str(obj.get("v") or obj.get("verdict") or "R").upper(), "REPAIR_MISMATCH")
                inst = "electric bass" if (obj.get("b") == 1 or "bass" in str(obj.get("instrument") or "").lower()) else "electric guitar"
                out[uid] = {"verdict": vd, "instrument": inst, "reason": str(obj.get("r") or obj.get("reason") or "")[:30]}
            if out:
                return out
        except Exception:
            time.sleep(min(12.0, 1.5 * (attempt + 1)))
    return {it["uid"]: {"verdict": "REPAIR_MISMATCH", "instrument": it["inst_hint"], "reason": "api_fallback"} for it in batch}


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    unseen = set(json.loads((ROOT / "dataset/unseen_benchmarks/unseen_lv2_holdout_meta.json").read_text())["unseen_lv2_plugins"])
    c121 = {json.loads(l)["name"]: json.loads(l) for l in (ROOT / "card_pipeline/out/cards_v3_2/profiles_psycho.jsonl").open(encoding="utf-8") if l.strip()}
    c109 = {nm: p for nm, p in c121.items() if nm not in unseen}

    # 1. Load ALL Clean-109 ST rows from v8 train_single_turn + v13_acoustic_tournament
    all_items: List[Dict[str, Any]] = []
    seen_key: Set[Tuple[str, str]] = set()

    for line in (ROOT / "dataset/v8_multiturn_sp_dsl/train_single_turn.jsonl").open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        orig_b = r.get("target_pedalboard_json") or {}
        b = _clean_board(orig_b, c109)
        q = str(r.get("user_prompt") or "").strip()
        if not b or not q:
            continue
        k = (str(r.get("board_id") or ""), q)
        if k in seen_key:
            continue
        seen_key.add(k)
        inst = str(r.get("instrument_family") or "electric guitar")
        flags = _hard_hygiene_flags(q, b, orig_b, c109, inst)
        all_items.append({
            "uid": f"v8_{len(all_items):05d}",
            "orig_id": str(r.get("sample_id") or ""),
            "board_id": str(r.get("board_id") or ""),
            "source": "v8_community",
            "prompt": q,
            "board": b,
            "cot": str(r.get("target_cot") or ""),
            "inst_hint": inst,
            "flags": flags,
        })

    # Load v13_acoustic_tournament Clean-109 ST rows
    v13_seen_q: Set[str] = set()
    for line in (ROOT / "dataset/packed_qwen06b_v13_acoustic_sp/train.jsonl").open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("task_type") != "single_turn_acoustic" or r.get("catalog_id") != "cat_canonical":
            continue
        msgs = r.get("messages") or []
        u_msg = next((m["content"] for m in msgs if m.get("role") == "user"), "")
        q = str(u_msg).strip()
        if not q or q in v13_seen_q:
            continue
        comp = str(r.get("completion") or "")
        m = re.search(r"```dsl\s*(.*?)```", comp, flags=re.S)
        if not m:
            continue
        try:
            orig_b = sp_dsl.dsl_to_board(m.group(1).strip())
        except Exception:
            continue
        b = _clean_board(orig_b, c109)
        if not b:
            continue
        v13_seen_q.add(q)
        inst = "electric bass" if re.search(r"贝斯|bass", q, re.I) else "electric guitar"
        flags = _hard_hygiene_flags(q, b, orig_b, c109, inst)
        all_items.append({
            "uid": f"v13_{len(all_items):05d}",
            "orig_id": str(r.get("id") or ""),
            "board_id": "",
            "source": "v13_astra_tournament",
            "prompt": q,
            "board": b,
            "cot": _extract_think(comp),
            "inst_hint": inst,
            "flags": flags,
        })

    clean_direct = [x for x in all_items if not x["flags"]]
    flagged = [x for x in all_items if x["flags"]]
    print(
        f"[Audit v3.2] Loaded Clean-109 ST total={len(all_items)} | directly_clean={len(clean_direct)} | flagged_for_llm_audit={len(flagged)}",
        flush=True,
    )
    print("  Flag breakdown:", Counter(f for x in flagged for f in x["flags"]))

    # 2. Run DeepSeek-V4.1 semantic audit in batches of 12 on ALL flagged items (resumable cache!)
    cache_p = OUT_DIR / "ds_audit_cache.jsonl"
    cache: Dict[str, Dict[str, str]] = {}
    if cache_p.exists():
        for l in cache_p.open(encoding="utf-8"):
            if l.strip():
                obj = json.loads(l)
                cache[obj["uid"]] = obj

    todo = []
    for x in flagged:
        if x["uid"] in cache:
            continue
        cdesc = " -> ".join(
            f"{b['plugin']}({c109[b['plugin']]['slot']}:{(c109[b['plugin']].get('psycho_v3') or {}).get('compact_str','')})"
            for b in x["board"]["blocks"]
        )
        todo.append({"uid": x["uid"], "prompt": x["prompt"], "chain_desc": cdesc, "flags": x["flags"], "inst_hint": x["inst_hint"]})

    print(f"  DeepSeek semantic audit todo={len(todo)} (cached={len(cache)}) ...", flush=True)
    if todo:
        conn = json.loads(DS_CONN_PATH.read_text(encoding="utf-8"))
        batches = [todo[i : i + 15] for i in range(0, len(todo), 15)]
        done = 0
        with cache_p.open("a", encoding="utf-8") as cf, ThreadPoolExecutor(max_workers=16) as ex:
            futs = [ex.submit(_call_ds_batch, conn, b) for b in batches]
            for fut in as_completed(futs):
                res = fut.result()
                for uid, info in res.items():
                    row = {"uid": uid, **info}
                    cache[uid] = row
                    cf.write(json.dumps(row, ensure_ascii=False) + "\n")
                cf.flush()
                done += len(res)
                if done % 150 < 15 or done >= len(todo):
                    print(f"    audited {min(done, len(todo))}/{len(todo)} ({time.time()-t0:.1f}s)", flush=True)

    # 3. Split into clean_kept, repair_queue, dropped_nonsense
    kept: List[Dict[str, Any]] = []
    repair: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []
    verdict_counts = Counter()

    # Deterministic NEVER-KEEP hard defects (even if LLM says KEEP_VALID, never keep dead blocks, multi-amp, neg violations, or uncabbed raw guitar tube amp!)
    HARD_REJECT = {
        "dead_ojd", "dead_chorus", "dead_phaser", "dup_consecutive", "multi_amp",
        "guitar_uses_bass_amp", "incomp_uncabbed_guitar_amp",
        "neg_no_reverb", "neg_no_delay", "neg_no_comp", "neg_no_chorus", "neg_no_fuzz", "neg_no_drive",
    }

    for x in clean_direct:
        x2 = dict(x)
        x2["instrument"] = "electric bass" if re.search(r"贝斯|bass", x["prompt"], re.I) else "electric guitar"
        x2["audit_verdict"] = "CLEAN_DIRECT"
        kept.append(x2)
        verdict_counts[(x["source"], "CLEAN_DIRECT")] += 1

    for x in flagged:
        au = cache.get(x["uid"]) or {"verdict": "REPAIR_MISMATCH", "instrument": x["inst_hint"], "reason": "missing"}
        vd = au["verdict"]
        inst = au["instrument"]
        # Enforce hard DSP hygiene override (except uncabbed_guitar_amp when true instrument is actually electric bass!)
        eff_flags = set(x["flags"])
        if inst == "electric bass":
            eff_flags.discard("incomp_uncabbed_guitar_amp")
            eff_flags.discard("guitar_uses_bass_amp")
        if vd == "KEEP_VALID" and (eff_flags & HARD_REJECT):
            vd = "REPAIR_MISMATCH"
        x2 = dict(x)
        x2["instrument"] = inst
        x2["audit_verdict"] = vd
        x2["audit_reason"] = au.get("reason", "")
        verdict_counts[(x["source"], vd)] += 1
        if vd == "KEEP_VALID":
            kept.append(x2)
        elif vd == "REPAIR_MISMATCH":
            repair.append(x2)
        else:
            dropped.append(x2)

    (OUT_DIR / "clean_kept_v8_v13.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in kept) + "\n", encoding="utf-8")
    (OUT_DIR / "repair_queue_v32.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in repair) + "\n", encoding="utf-8")
    (OUT_DIR / "dropped_nonsense_v32.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in dropped) + "\n", encoding="utf-8")
    summary = {
        "total_clean109_st": len(all_items),
        "kept_total": len(kept),
        "repair_queue_total": len(repair),
        "repair_unique_prompts": len({x["prompt"] for x in repair}),
        "dropped_nonsense_total": len(dropped),
        "verdict_breakdown": {f"{k[0]}:{k[1]}": v for k, v in sorted(verdict_counts.items())},
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "audit_report_v32.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== AUDIT v3.2 COMPLETE ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
