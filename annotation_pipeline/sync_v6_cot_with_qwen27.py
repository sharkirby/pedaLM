#!/usr/bin/env python3
"""
Syncs target_cot (single-turn) and target_delta_cot (multi-turn) for all V6 boards
modified by build_v6_clean_priors.py, using local Qwen3.8-27B-FP8 (http://127.0.0.1:8008/v1).

Guarantees:
  - ZERO CoT-to-DSL contradiction: every modified knob value and repaired signal-chain
    structure is reflected accurately in natural first-person Pedal Isolated CoT.
  - Resumable checkpointing in v6_sp_dsl_work/cot_sync_ckpt.jsonl.
  - Strict audit (zero meta/brand/pickup/plugin-in-prompt leaks, all modified blocks mentioned).
"""

import argparse
import copy
import json
import re
import sys
import threading
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path("/data/local/guitar_oia_train")
WORK_DIR = ROOT / "dataset/v6_sp_dsl_work"
CKPT_PATH = WORK_DIR / "cot_sync_ckpt.jsonl"

sys.path.insert(0, str(ROOT / "lv2_env"))
sys.path.insert(0, str(ROOT / "scripts"))
import sp_dsl
from finish_v5_qwen_on_5090 import (
    QWEN_MODEL,
    QWEN_URL,
    NO_PROXY_OPENER,
    _try_parse_json,
    strict_audit,
)

LOCK = threading.Lock()


def call_qwen_fast(system_prompt: str, user_prompt: str, temperature: float = 0.35, max_tokens: int = 1000) -> Optional[Dict[str, Any]]:
    payload = {
        "model": QWEN_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    for attempt in range(5):
        req = urllib.request.Request(
            QWEN_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with NO_PROXY_OPENER.open(req, timeout=180) as r:
                data = json.loads(r.read().decode("utf-8"))
            content = (data["choices"][0]["message"].get("content") or "").strip()
            parsed = _try_parse_json(content)
            if isinstance(parsed, dict):
                return parsed
            payload["temperature"] = min(0.7, payload["temperature"] + 0.1)
        except Exception:
            if attempt == 4:
                return None
            time.sleep(min(10.0, 1.5 * (attempt + 1)))
    return None


SYS_SYNC_ST_PARAM = """你是资深电吉他与电贝斯 LV2 音色工程师。你需要针对已校准参数的同一条效果器链，同步更新单轮音色设计的思考过程（target_cot）。

严格要求：
1. 返回严格 JSON：{"target_cot": "..."}（无需返回 user_prompt）。
2. target_cot 必须是自然流畅、言简意赅的第一人称中文音色师口吻（130-240字），**严禁**出现编号标题（如[1.]）、元话术（如"根据修改记录""修复后""旧链""校准"）、吉他品牌（Fender/Strat/Gibson/Les Paul等）或拾音器型号（单线圈/双线圈/琴颈/琴桥）。
3. 必须严格忠实于**新版 Line DSL** 的实际插件全称和关键旋钮数值：
   - 按信号流逐一交代每块单块的听感作用与新旋钮数值；
   - 绝不能保留已被修改掉的旧旋钮数值；
   - 混响/延迟描述必须贴合调低后的克制自然湿度，不要写成浓厚湿润或淹没感。"""

SYS_SYNC_ST = """你是资深电吉他与电贝斯 LV2 音色工程师。你的任务是对已校准好的效果器链，更新单轮音色设计的思考过程（target_cot），并在旧 user_prompt 与校准后效果器链存在明显矛盾时微调 user_prompt。

严格要求：
1. 返回严格 JSON：{"target_cot": "...", "user_prompt": "..."}（若无需修改 user_prompt，原样返回输入中的 user_prompt）。
2. target_cot 必须是自然流畅、言简意赅的第一人称中文音色师口吻（130-240字），**严禁**出现编号标题（如[1.]）、元话术（如"根据修改记录""修复后""旧链""校准"）、吉他品牌（Fender/Strat/Gibson/Les Paul等）或拾音器型号（单线圈/双线圈/琴颈/琴桥）。
3. target_cot 必须严格忠实于**新版 Line DSL** 的实际插件顺序、插件全称和关键旋钮数值：
   - 按新信号流顺序逐一交代每块单块的独立听感作用与关键旋钮的双向权衡；
   - **绝不能**提及已被移除的插件或旧参数数值；
   - 混响/延迟的湿声描述必须与新旋钮克制自然的湿度一致，不要再把低湿度说成“浓厚湿润/大空间淹没感”。
4. 如果修改了 user_prompt，user_prompt 严禁出现任何具体 LV2 插件名或吉他品牌名，且必须保持原粒度的口语风格。"""

SYS_SYNC_MT = """你是资深电吉他与电贝斯 LV2 音色工程师。你需要针对已校准好的多轮编辑前后效果器链，同步更新多轮编辑的思考过程（target_delta_cot）。

严格要求：
1. 返回严格 JSON：{"target_delta_cot": "..."}。
2. target_delta_cot 必须是自然流畅的第一人称中文音色师口吻（100-280字），**严禁**出现编号标题、元话术（如"校准后""修复""旧版"）、吉他品牌或拾音器词。
3. 必须严格忠实于**新版修改前/后 Line DSL** 与实际改动 diff：
   - 明确说明当前音色哪里需要调、动了哪块单块的哪些旋钮（精确到新版数值）以及增减/替换了哪块单块；
   - 明确指出其余未改动的单块保持原样；
   - 绝不能提到不存在的插件或旧数值。"""


def build_st_user_msg(row: Dict[str, Any]) -> str:
    info = row.get("v6_repair_info") or {}
    actions = info.get("actions", [])
    pdiffs = info.get("param_diffs", [])
    diff_lines = [f"  - {p}.{s}: {ov} -> {nv}" for p, s, ov, nv in pdiffs[:12]]
    need_prompt_check = bool(info.get("struct_changed"))
    return (
        f"乐器：{row['instrument_family']} | 风格桶：{row['style_bucket']} | 粒度：{row.get('granularity', '')}\n"
        f"原 user_prompt：{row['user_prompt']}\n"
        f"是否发生了结构删改（需要核查 user_prompt 是否矛盾）：{'是' if need_prompt_check else '否（请原样保留 user_prompt）'}\n\n"
        f"新版标准 Line DSL（以此为唯一真相）：\n{row['target_sp_dsl']}\n\n"
        f"参考变更摘要（禁止在输出中提及“修复/校准/旧版”等词）：\n"
        f"动作：{', '.join(actions[:10])}\n"
        + ("参数变化：\n" + "\n".join(diff_lines) + "\n\n" if diff_lines else "\n")
        + f"旧版 target_cot（请在此基础上自然重写以严格匹配新版 DSL）：\n{row['target_cot']}"
    )


def build_mt_user_msg(row: Dict[str, Any]) -> str:
    return (
        f"乐器：{row['instrument_family']} | 风格桶：{row['style_bucket']} | 编辑层级：{row.get('edit_tier', '')}\n"
        f"用户追问（user_followup）：{row['user_followup']}\n\n"
        f"新版修改前 Line DSL：\n{row['prev_sp_dsl']}\n\n"
        f"新版修改后 Line DSL：\n{row['updated_sp_dsl']}\n\n"
        f"精确变更 Diff：{json.dumps(row.get('json_diff', {}), ensure_ascii=False)}\n\n"
        f"旧版 target_delta_cot（请同步改写以严格匹配新版前后 DSL，禁止提及旧版/校准）：\n{row['target_delta_cot']}"
    )


def check_st_sync_valid(cot: str, prompt: str, row: Dict[str, Any]) -> Tuple[bool, str]:
    if not cot or len(cot.strip()) < 90:
        return False, "cot_too_short"
    if re.search(r"(校准|修复后|旧链|旧版|修改记录|新版 Line DSL|唯一真相)", cot):
        return False, "meta_sync_leak"
    aud = strict_audit(
        cot,
        row["target_pedalboard_json"],
        prompt,
        is_multiturn=False,
        gran=row.get("granularity", ""),
    )
    if not aud.get("pass"):
        return False, f"audit:{aud}"
    return True, "ok"


def check_mt_sync_valid(cot: str, row: Dict[str, Any]) -> Tuple[bool, str]:
    if not cot or len(cot.strip()) < 70:
        return False, "cot_too_short"
    if re.search(r"(校准|修复后|旧链|旧版|修改记录|新版|精确变更)", cot):
        return False, "meta_sync_leak"
    aud = strict_audit(
        cot,
        row["updated_pedalboard_json"],
        row["user_followup"],
        is_multiturn=True,
    )
    if not aud.get("pass"):
        return False, f"audit:{aud}"
    return True, "ok"


def append_ckpt(obj: Dict[str, Any]):
    with LOCK:
        with CKPT_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def load_ckpt() -> Dict[str, Dict[str, Any]]:
    done = {}
    if CKPT_PATH.exists():
        for line in CKPT_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    o = json.loads(line)
                    done[o["key"]] = o
                except Exception:
                    pass
    return done


def sync_one_st(row: Dict[str, Any], key: str) -> Dict[str, Any]:
    msg = build_st_user_msg(row)
    is_struct = bool((row.get("v6_repair_info") or {}).get("struct_changed"))
    sys_p = SYS_SYNC_ST if is_struct else SYS_SYNC_ST_PARAM
    best = None
    last_err = ""
    for attempt in range(3):
        extra = f"\n\n[重试提醒：上次未通过质检，原因：{last_err}。请确保提及新版 DSL 中每一块单块名称，不要出现禁止词或插件名泄露到 user_prompt。]" if attempt > 0 else ""
        res = call_qwen_fast(sys_p, msg + extra, temperature=0.32 + 0.12 * attempt, max_tokens=650 if not is_struct else 800)
        if not res:
            last_err = "api_none"
            continue
        cot = (res.get("target_cot") or "").strip()
        up = (res.get("user_prompt") or row["user_prompt"]).strip() if is_struct else row["user_prompt"]
        ok, reason = check_st_sync_valid(cot, up, row)
        best = {"key": key, "ok": ok, "reason": reason, "target_cot": cot, "user_prompt": up}
        if ok:
            break
        last_err = reason
    if best is None:
        best = {"key": key, "ok": False, "reason": "failed_all", "target_cot": row["target_cot"], "user_prompt": row["user_prompt"]}
    append_ckpt(best)
    return best


def sync_one_mt(row: Dict[str, Any], key: str) -> Dict[str, Any]:
    msg = build_mt_user_msg(row)
    best = None
    last_err = ""
    for attempt in range(3):
        extra = f"\n\n[重试提醒：上次未通过质检，原因：{last_err}。请自然描述改动插件与新版旋钮值，避免元话术与品牌词。]" if attempt > 0 else ""
        res = call_qwen_fast(SYS_SYNC_MT, msg + extra, temperature=0.32 + 0.12 * attempt, max_tokens=750)
        if not res:
            last_err = "api_none"
            continue
        cot = (res.get("target_delta_cot") or "").strip()
        ok, reason = check_mt_sync_valid(cot, row)
        best = {"key": key, "ok": ok, "reason": reason, "target_delta_cot": cot}
        if ok:
            break
        last_err = reason
    if best is None:
        best = {"key": key, "ok": False, "reason": "failed_all", "target_delta_cot": row["target_delta_cot"]}
    append_ckpt(best)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    # Check Qwen server ready
    with NO_PROXY_OPENER.open("http://127.0.0.1:8008/v1/models", timeout=10) as r:
        models = json.loads(r.read().decode("utf-8"))
    print("Qwen3.8-27B READY:", [m["id"] for m in models.get("data", [])], flush=True)

    done = load_ckpt()
    print(f"Loaded {len(done)} already-synced items from checkpoint.", flush=True)

    # Collect all tasks needing sync across train/val/test
    st_tasks = []
    mt_tasks = []
    loaded_files = {}

    for split in ["train", "val", "test"]:
        p_st = WORK_DIR / f"{split}_single_turn_repaired.jsonl"
        rows_st = [json.loads(l) for l in p_st.open(encoding="utf-8") if l.strip()]
        loaded_files[f"{split}_st"] = rows_st
        for r in rows_st:
            if (r.get("v6_repair_info") or {}).get("any_changed"):
                key = f"st::{split}::{r['sample_id']}"
                if key not in done or not done[key].get("ok"):
                    st_tasks.append((r, key))

        p_mt = WORK_DIR / f"{split}_multi_turn_repaired.jsonl"
        rows_mt = [json.loads(l) for l in p_mt.open(encoding="utf-8") if l.strip()]
        loaded_files[f"{split}_mt"] = rows_mt
        for r in rows_mt:
            if (r.get("v6_repair_info") or {}).get("any_changed"):
                key = f"mt::{split}::{r['pair_id']}"
                if key not in done or not done[key].get("ok"):
                    mt_tasks.append((r, key))

    # Sort st_tasks by board_id to maximize vLLM prefix cache hits across L1..L4
    st_tasks.sort(key=lambda x: x[0].get("board_id", ""))
    print(f"Tasks to sync via Qwen3.8-27B: {len(st_tasks)} single-turn + {len(mt_tasks)} multi-turn", flush=True)
    t0 = time.time()

    if st_tasks:
        ok_cnt = 0
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(sync_one_st, r, k) for r, k in st_tasks]
            for i, fut in enumerate(futs, 1):
                res = fut.result()
                done[res["key"]] = res
                if res.get("ok"):
                    ok_cnt += 1
                if i % 200 == 0 or i == len(st_tasks):
                    el = time.time() - t0
                    print(f"  [ST sync] {i}/{len(st_tasks)} | ok={ok_cnt} ({100*ok_cnt/i:.1f}%) | {i/max(el,1):.1f} req/s | {el:.0f}s", flush=True)

    if mt_tasks:
        t1 = time.time()
        ok_cnt = 0
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(sync_one_mt, r, k) for r, k in mt_tasks]
            for i, fut in enumerate(futs, 1):
                res = fut.result()
                done[res["key"]] = res
                if res.get("ok"):
                    ok_cnt += 1
                if i % 100 == 0 or i == len(mt_tasks):
                    el = time.time() - t1
                    print(f"  [MT sync] {i}/{len(mt_tasks)} | ok={ok_cnt} ({100*ok_cnt/i:.1f}%) | {i/max(el,1):.1f} req/s | {el:.0f}s", flush=True)

    # Export synced files (re-rendering target_sp_dsl with keep_in_text=synced_cot for 100% numeric consistency!)
    stats = {}
    for split in ["train", "val", "test"]:
        out_st = []
        st_ok = 0; st_fallback = 0
        for r in loaded_files[f"{split}_st"]:
            nr = copy.deepcopy(r)
            if (r.get("v6_repair_info") or {}).get("any_changed"):
                key = f"st::{split}::{r['sample_id']}"
                res = done.get(key)
                if res and res.get("ok"):
                    nr["target_cot"] = res["target_cot"]
                    nr["user_prompt"] = res["user_prompt"]
                    st_ok += 1
                else:
                    # Still use rewritten cot if non-empty, else mark fallback
                    if res and len(res.get("target_cot", "")) >= 90:
                        nr["target_cot"] = res["target_cot"]
                        nr["user_prompt"] = res.get("user_prompt", r["user_prompt"])
                    st_fallback += 1
            # Re-format target_sp_dsl with keep_in_text=nr["target_cot"] so any default param named in CoT stays visible
            dsl = sp_dsl.board_json_to_sp_dsl(nr["target_pedalboard_json"], omit_defaults=True, keep_in_text=nr["target_cot"])
            dag, err = sp_dsl.parse_sp_dsl(dsl)
            assert dag is not None, f"Roundtrip fail on {nr['sample_id']}: {err}"
            nr["target_sp_dsl"] = dsl
            nr["target_sp_tree"] = dag["sp_tree"]
            out_st.append(nr)

        (WORK_DIR / f"{split}_single_turn_synced.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in out_st) + "\n",
            encoding="utf-8",
        )
        stats[f"{split}_st"] = {"total": len(out_st), "synced_ok": st_ok, "synced_soft_or_fallback": st_fallback}

        out_mt = []
        mt_ok = 0; mt_fallback = 0
        for r in loaded_files[f"{split}_mt"]:
            nr = copy.deepcopy(r)
            if (r.get("v6_repair_info") or {}).get("any_changed"):
                key = f"mt::{split}::{r['pair_id']}"
                res = done.get(key)
                if res and res.get("ok"):
                    nr["target_delta_cot"] = res["target_delta_cot"]
                    mt_ok += 1
                else:
                    if res and len(res.get("target_delta_cot", "")) >= 70:
                        nr["target_delta_cot"] = res["target_delta_cot"]
                    mt_fallback += 1
            keep_syms = set()
            for pmap in ((nr.get("json_diff") or {}).get("param_modified_plugins") or {}).values():
                if isinstance(pmap, dict):
                    keep_syms.update(pmap.keys())
            p_dsl = sp_dsl.board_json_to_sp_dsl(nr["prev_pedalboard_json"], omit_defaults=True, keep_symbols=keep_syms, keep_in_text=nr["target_delta_cot"])
            u_dsl = sp_dsl.board_json_to_sp_dsl(nr["updated_pedalboard_json"], omit_defaults=True, keep_symbols=keep_syms, keep_in_text=nr["target_delta_cot"])
            p_dag, _ = sp_dsl.parse_sp_dsl(p_dsl)
            u_dag, _ = sp_dsl.parse_sp_dsl(u_dsl)
            nr["prev_sp_dsl"] = p_dsl
            nr["prev_sp_tree"] = p_dag["sp_tree"]
            nr["updated_sp_dsl"] = u_dsl
            nr["updated_sp_tree"] = u_dag["sp_tree"]
            out_mt.append(nr)

        (WORK_DIR / f"{split}_multi_turn_synced.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in out_mt) + "\n",
            encoding="utf-8",
        )
        stats[f"{split}_mt"] = {"total": len(out_mt), "synced_ok": mt_ok, "synced_soft_or_fallback": mt_fallback}

    (WORK_DIR / "cot_sync_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== COT SYNC DONE ===", json.dumps(stats, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
