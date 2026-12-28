#!/usr/bin/env python3
"""Ultra-Fast vLLM Offline Batched Generator for All 4 Arms of V13 Acoustic Tournament (8,800 chains in ~6-8 min on 1x RTX 5090).

Zero dependency on `rdflib` / LV2 C engine (runs cleanly inside `vllm_venv`).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "card_pipeline"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
_main_sp = "/data/local/guitar_oia_train/venv/lib/python3.11/site-packages"
if Path(_main_sp).exists() and _main_sp not in sys.path:
    sys.path.append(_main_sp)

import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

import sp_dsl  # type: ignore
from gear_rag import SlotStratifiedGearRAG  # type: ignore
from hammer_alias import HammerAliasMap  # type: ignore

PROMPTS_PATH = ROOT / "dataset/v13_studio_data/prompts_2200.jsonl"
OUT_DIR = ROOT / "dataset/v13_acoustic_tournament"
V12_CKPT = ROOT / "checkpoints/qwen3_0.6b_grpo_v12_full121_auraloss"
V10_CKPT = ROOT / "checkpoints/qwen3_0.6b_grpo_v10_card_auraloss"
V11_CKPT = ROOT / "checkpoints/qwen3_0.6b_grpo_v11_hammer_auraloss"
V12_SYS_PATH = ROOT / "card_pipeline/out/cards_v25/v12_canonical_system_prompt.txt"
CARD_V2_DIR = ROOT / "card_pipeline/out/cards_v2"

GUITAR_CABS = ["GxCabMesa", "GxCabMarshall", "GxCabHighGain", "GxCabAC30", "GxCabTwin", "GxCabBassman", "GxUltraCab"]
BASS_CABS = ["GxCabBass15", "GxCabBassman", "GxCabMesa", "GxUltraCab"]

SLOT_SUB_POOLS = {
    "chorus": ["TapChorusFlanger", "CsChorus1", "TripleChorus"],
    "phaser": ["CapsPhaserII", "CsPhaser1", "InvadaPhaserStereo"],
    "tremolo": ["TapTremolo", "PingPongPan"],
    "wah": ["AutoWah", "GxQuack", "CapsAutoFilter"],
    "octaver": ["dm-Octaver", "Drop", "Capo", "SuperWhammy", "Harmonizer2"],
    "fuzz": [
        "OpenBigMuff", "GxVintageFuzz", "GxSunFace", "GxAxisFace", "GxKnightFuzz",
        "GxToneBender", "GxToneMachine", "GxVoodooFuzz", "GxHyperion", "GxSuperFuzz",
        "GxFz1s", "GxFz1b", "GxVoxTonebender", "dm-Fuzz",
    ],
    "gate": ["abGate", "CollisionDrive"],
    "comp": ["InvadaCompMono", "ZamComp"],
}

SYSTEM_PROMPT_CARD_TEMPLATE = """你是专业电吉他与电贝斯 LV2 音色工程师。根据乐手需求与下方【当前可用硬件声学卡】，设计或迭代修改 MOD Desktop LV2 效果器信号流（支持串联与串并联分叉 SP-Tree）。
先在 <think>...</think> 内用自然简洁的第一人称音色师思路分析听感目标、对照声学卡选型与关键旋钮方向/范围权衡，随后输出严格合法的 Line DSL 代码块（```dsl ... ```）。

核心规范：
1. 严格依据声学卡中的设备名、旋钮名、数值范围与实测听感方向（特别留意“反:越小越...”与“需...”激活前提，如压缩器须同时调低 threshold 并设 ratio>1，默认旁通设备须开启使能开关）；严禁编造卡片外不存在的旋钮名。
2. 串联按信号顺序每行一个效果器：<插件名>(参数名=数值, ...)，未列出参数取默认值；多轮修改时只改动需求涉及的单块与旋钮，其余单块及其参数原样保留。
3. 乐手要求增加缺失功能（如“加个压缩”、“压缩感再强点”而当前链无压缩器、“加个混响/合唱/延迟/噪声门”）时，直接从声学卡中插入对应单块并给出有效工作点，不要误调无关箱头旋钮。
4. 需要并联分叉时使用 split 块（A(w=0.7): ... / B(w=0.3): ...）。

当前可用硬件声学卡：
<cards>
{card_bank}
</cards>"""


def load_done_map(path: Path) -> Dict[str, Dict[str, Any]]:
    done: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return done
    for ln in path.open(encoding="utf-8"):
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
            if obj.get("pid"):
                done[obj["pid"]] = obj
        except Exception:
            pass
    return done


def append_jsonl(path: Path, obj: Dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()


def extract_think(raw: str) -> str:
    m = re.search(r"<think>(.*?)</think>", raw, flags=re.S)
    return m.group(1).strip() if m else ""


def extract_plugins(board: Optional[Dict[str, Any]]) -> List[str]:
    if not board:
        return []
    return [str(b.get("plugin", "")).strip() for b in (board.get("blocks") or []) if b.get("plugin")]


def _unalias_tree_recursive(node: Any, alias_to_dev: Dict[str, str], a2d_lower: Dict[str, str]) -> Any:
    if isinstance(node, dict):
        out = {}
        for k, v in node.items():
            if k == "plugin" and isinstance(v, str):
                s = v.strip()
                out[k] = alias_to_dev.get(s) or a2d_lower.get(s.lower()) or s
            else:
                out[k] = _unalias_tree_recursive(v, alias_to_dev, a2d_lower)
        return out
    if isinstance(node, list):
        return [_unalias_tree_recursive(x, alias_to_dev, a2d_lower) for x in node]
    return node


def unalias_board_full(raw_b: Dict[str, Any], hmap: HammerAliasMap) -> Optional[Dict[str, Any]]:
    un_b = hmap.unalias_board(raw_b)
    if un_b is None:
        return None
    a2d_lower = {k.lower(): v for k, v in hmap.alias_to_dev.items()}
    if "sp_tree" in un_b and un_b["sp_tree"] is not None:
        un_b["sp_tree"] = _unalias_tree_recursive(un_b["sp_tree"], hmap.alias_to_dev, a2d_lower)
    return un_b


def unalias_text(text: str, hmap: HammerAliasMap) -> str:
    if not text or hmap.mode == "real":
        return text
    out = text
    for al in sorted(hmap.alias_to_dev.keys(), key=len, reverse=True):
        real = hmap.alias_to_dev[al]
        out = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(al)}(?![A-Za-z0-9_])", real, out)
    return out


def build_thd_stratified_blind_pool(
    rag: SlotStratifiedGearRAG,
    row: Dict[str, Any],
    forced_cab: str,
    exclude_amps: Sequence[str],
    rng: random.Random,
) -> List[str]:
    inst = str(row.get("instrument", "guitar")).lower()
    is_bass = inst == "bass"
    req_slots = list(row.get("req_slots") or [])
    forbid_slots = set(row.get("forbid_slots") or [])

    all_amps = [n for n in rag.by_slot["amp"] if (rag.is_bass_dev.get(n, False) == is_bass)] or list(rag.by_slot["amp"])
    cand_amps = [a for a in all_amps if a not in exclude_amps] or all_amps
    cand_amps.sort(key=lambda n: float(rag.by_name[n]["default_psycho"].get("saturation_thd", 0.0)))
    mid_a = max(1, len(cand_amps) // 2)
    picked_amps = [rng.choice(cand_amps[:mid_a])]
    hi_cands = [a for a in (cand_amps[mid_a:] or cand_amps) if a not in picked_amps]
    if hi_cands:
        picked_amps.append(rng.choice(hi_cands))

    all_drives = [n for n in rag.by_slot["drive"] if (not rag.is_bass_dev.get(n, False) or is_bass)]
    all_drives.sort(key=lambda n: float(rag.by_name[n]["default_psycho"].get("saturation_thd", 0.0)))
    mid_d = max(1, len(all_drives) // 2)
    picked_drives: List[str] = []
    if "fuzz" in req_slots:
        fz = [n for n in SLOT_SUB_POOLS["fuzz"] if n in rag.by_name]
        if fz:
            picked_drives.append(rng.choice(fz))
    if not picked_drives:
        picked_drives.append(rng.choice(all_drives[:mid_d]))
    if "heavy_drive" not in forbid_slots:
        hi_d = [d for d in all_drives[mid_d:] if d not in picked_drives]
        if hi_d:
            picked_drives.append(rng.choice(hi_d))
    else:
        lo_d = [d for d in all_drives[:mid_d] if d not in picked_drives]
        if lo_d:
            picked_drives.append(rng.choice(lo_d))

    picked_fx: List[str] = []
    for rsl in req_slots:
        if len(picked_fx) >= 4:
            break
        if rsl in SLOT_SUB_POOLS:
            cands = [n for n in SLOT_SUB_POOLS[rsl] if n in rag.by_name and n not in picked_fx and n not in picked_drives]
            if cands:
                picked_fx.append(rng.choice(cands))
        elif rsl in rag.by_slot:
            cands = [n for n in rag.by_slot[rsl] if (not rag.is_bass_dev.get(n, False) or is_bass) and n not in picked_fx]
            if cands:
                picked_fx.append(rng.choice(cands))

    fill_order = ["comp", "gate", "eq_filter", "delay", "reverb", "mod_pitch"]
    rng.shuffle(fill_order)
    for sl in fill_order:
        if len(picked_fx) >= 4:
            break
        if sl in forbid_slots:
            continue
        if sl == "mod_pitch" and "chorus" in forbid_slots:
            cands = [n for n in rag.by_slot.get(sl, []) if n not in SLOT_SUB_POOLS["chorus"] and n not in picked_fx]
        else:
            cands = [n for n in rag.by_slot.get(sl, []) if (not rag.is_bass_dev.get(n, False) or is_bass) and n not in picked_fx]
        if cands:
            picked_fx.append(rng.choice(cands))

    cards = [forced_cab] + picked_amps + picked_drives + picked_fx
    seen = set()
    uniq = []
    for c in cards:
        if c not in seen and c in rag.by_name:
            seen.add(c)
            uniq.append(c)
    rng.shuffle(uniq)
    return uniq[:9]


def _destroy_llm(llm: LLM) -> None:
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    time.sleep(2.0)


def _vllm_chat_generate(
    llm: LLM,
    tok,
    sys_prompts: List[str],
    user_prompts: List[str],
    max_tokens: int = 860,
    temperature: float = 0.0,
) -> List[str]:
    prompts_txt = [
        tok.apply_chat_template(
            [{"role": "system", "content": sp}, {"role": "user", "content": up}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for sp, up in zip(sys_prompts, user_prompts)
    ]
    sp_obj = SamplingParams(
        temperature=temperature,
        top_p=0.92 if temperature > 0 else 1.0,
        max_tokens=max_tokens,
    )
    outs = llm.generate(prompts_txt, sp_obj, use_tqdm=False)
    return [o.outputs[0].text.strip() for o in outs]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=2200)
    ap.add_argument("--chunk-size", type=int, default=256)
    ap.add_argument("--gpu-util", type=float, default=0.80)
    ap.add_argument("--only-arm", default="all", choices=["all", "v12", "v10", "v11"])
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prompts = [json.loads(ln) for ln in PROMPTS_PATH.open(encoding="utf-8") if ln.strip()][: args.limit]
    rag = SlotStratifiedGearRAG(CARD_V2_DIR)
    slot_map = {p["name"]: p["slot"] for p in rag.profiles}
    v12_sys = V12_SYS_PATH.read_text(encoding="utf-8")

    # ================= Arm 1: V12 Full-121 (Prefix Cached!) =================
    p_v12 = OUT_DIR / "arm_v12_full121.jsonl"
    done_v12 = load_done_map(p_v12)
    todo_v12 = [r for r in prompts if r["pid"] not in done_v12]
    if args.only_arm in ("all", "v12") and todo_v12:
        t0 = time.time()
        print(f"[vLLM Arm 1/4] V12 Full-121 todo={len(todo_v12)} (enable_prefix_caching=True, max_len=20480)...", flush=True)
        tok12 = AutoTokenizer.from_pretrained(str(V12_CKPT), trust_remote_code=True)
        llm12 = LLM(
            model=str(V12_CKPT),
            dtype="bfloat16",
            trust_remote_code=True,
            max_model_len=20480,
            max_num_seqs=64,
            enable_prefix_caching=True,
            gpu_memory_utilization=args.gpu_util,
        )
        _ = _vllm_chat_generate(llm12, tok12, [v12_sys], [todo_v12[0]["prompt"]], max_tokens=16, temperature=0.0)
        for s in range(0, len(todo_v12), args.chunk_size):
            chunk = todo_v12[s : s + args.chunk_size]
            outs = _vllm_chat_generate(llm12, tok12, [v12_sys] * len(chunk), [r["prompt"] for r in chunk], max_tokens=860, temperature=0.0)
            retry_idx = [i for i, raw in enumerate(outs) if not (sp_dsl.extract_board_from_text(raw, allow_json_fallback=False)[0] or {}).get("blocks")]
            if retry_idx:
                r_outs = _vllm_chat_generate(llm12, tok12, [v12_sys] * len(retry_idx), [chunk[i]["prompt"] for i in retry_idx], max_tokens=960, temperature=0.55)
                for i, raw2 in zip(retry_idx, r_outs):
                    outs[i] = raw2
            ok_c = 0
            for r, raw in zip(chunk, outs):
                b, _ = sp_dsl.extract_board_from_text(raw, allow_json_fallback=False)
                ok_p = bool(b and b.get("blocks"))
                if ok_p:
                    ok_c += 1
                plgs = extract_plugins(b)
                rec = {
                    "pid": r["pid"], "arm": "v12_full121",
                    "ok_parse": ok_p,
                    "dsl": sp_dsl.board_json_to_sp_dsl(b) if ok_p else "",
                    "think": extract_think(raw),
                    "plugins": plgs,
                    "cabs": [x for x in plgs if slot_map.get(x) == "cab"],
                    "amps": [x for x in plgs if slot_map.get(x) == "amp"],
                }
                append_jsonl(p_v12, rec)
                done_v12[r["pid"]] = rec
            el = max(time.time() - t0, 1e-3)
            dn = min(s + args.chunk_size, len(todo_v12))
            print(f"    [vLLM V12] {dn}/{len(todo_v12)} | parse_ok={ok_c}/{len(chunk)} | {dn/(el/60):.1f}/min | {el:.1f}s", flush=True)
        _destroy_llm(llm12)

    # ================= Arm 2: V10 GearRAG =================
    p_v10 = OUT_DIR / "arm_v10_gearrag.jsonl"
    done_v10 = load_done_map(p_v10)
    todo_v10 = [r for r in prompts if r["pid"] not in done_v10]
    if args.only_arm in ("all", "v10") and todo_v10:
        t0 = time.time()
        print(f"[vLLM Arm 2/4] V10 GearRAG todo={len(todo_v10)}...", flush=True)
        tok10 = AutoTokenizer.from_pretrained(str(V10_CKPT), trust_remote_code=True)
        llm10 = LLM(
            model=str(V10_CKPT),
            dtype="bfloat16",
            trust_remote_code=True,
            max_model_len=6144,
            max_num_seqs=128,
            enable_prefix_caching=True,
            gpu_memory_utilization=args.gpu_util,
        )
        for s in range(0, len(todo_v10), args.chunk_size):
            chunk = todo_v10[s : s + args.chunk_size]
            sys_list = [
                SYSTEM_PROMPT_CARD_TEMPLATE.format(
                    card_bank=rag.format_card_bank(
                        rag.retrieve_scratch(r["prompt"], instrument=r["instrument"], k=9, include_l0=True),
                        include_l0=True,
                        max_knobs=6,
                    )
                )
                for r in chunk
            ]
            outs = _vllm_chat_generate(llm10, tok10, sys_list, [r["prompt"] for r in chunk], max_tokens=720, temperature=0.0)
            retry_idx = [i for i, raw in enumerate(outs) if not (sp_dsl.extract_board_from_text(raw, allow_json_fallback=False)[0] or {}).get("blocks")]
            if retry_idx:
                r_outs = _vllm_chat_generate(llm10, tok10, [sys_list[i] for i in retry_idx], [chunk[i]["prompt"] for i in retry_idx], max_tokens=820, temperature=0.55)
                for i, raw2 in zip(retry_idx, r_outs):
                    outs[i] = raw2
            ok_c = 0
            for r, raw in zip(chunk, outs):
                b, _ = sp_dsl.extract_board_from_text(raw, allow_json_fallback=False)
                ok_p = bool(b and b.get("blocks"))
                if ok_p:
                    ok_c += 1
                plgs = extract_plugins(b)
                rec = {
                    "pid": r["pid"], "arm": "v10_gearrag",
                    "ok_parse": ok_p,
                    "dsl": sp_dsl.board_json_to_sp_dsl(b) if ok_p else "",
                    "think": extract_think(raw),
                    "plugins": plgs,
                    "cabs": [x for x in plgs if slot_map.get(x) == "cab"],
                    "amps": [x for x in plgs if slot_map.get(x) == "amp"],
                }
                append_jsonl(p_v10, rec)
                done_v10[r["pid"]] = rec
            el = max(time.time() - t0, 1e-3)
            dn = min(s + args.chunk_size, len(todo_v10))
            print(f"    [vLLM V10] {dn}/{len(todo_v10)} | parse_ok={ok_c}/{len(chunk)} | {dn/(el/60):.1f}/min | {el:.1f}s", flush=True)
        _destroy_llm(llm10)

    # ================= Arms 3 & 4: V11 Brand-Blind Hammer Exploration =================
    p_h1 = OUT_DIR / "arm_blind_ham_1.jsonl"
    p_h2 = OUT_DIR / "arm_blind_ham_2.jsonl"
    done_h1 = load_done_map(p_h1)
    done_h2 = load_done_map(p_h2)
    need_h1 = [r for r in prompts if r["pid"] not in done_h1]
    need_h2 = [r for r in prompts if r["pid"] not in done_h2]
    if args.only_arm in ("all", "v11") and (need_h1 or need_h2):
        tok11 = AutoTokenizer.from_pretrained(str(V11_CKPT), trust_remote_code=True)
        llm11 = LLM(
            model=str(V11_CKPT),
            dtype="bfloat16",
            trust_remote_code=True,
            max_model_len=6144,
            max_num_seqs=128,
            enable_prefix_caching=True,
            gpu_memory_utilization=args.gpu_util,
        )
        for arm_idx, (arm_name, out_p, done_map, todo_list, temp_init) in enumerate([
            ("blind_ham_1", p_h1, done_h1, need_h1, 0.0),
            ("blind_ham_2", p_h2, done_h2, need_h2, 0.55),
        ]):
            if not todo_list:
                continue
            t0 = time.time()
            print(f"[vLLM Arm {3+arm_idx}/4] {arm_name} todo={len(todo_list)} (temp={temp_init}, include_l0=False)...", flush=True)
            for s in range(0, len(todo_list), args.chunk_size):
                chunk = todo_list[s : s + args.chunk_size]
                sys_list, hmaps, pool_cabs = [], [], []
                for r in chunk:
                    pid_num = int(re.sub(r"\D", "", r["pid"]) or "0")
                    rng = random.Random(20261223 + pid_num * 131 + arm_idx * 997)
                    cab_list = BASS_CABS if r["instrument"] == "bass" else GUITAR_CABS
                    used_cabs = set((done_v12.get(r["pid"]) or {}).get("cabs") or [])
                    used_amps = list((done_v12.get(r["pid"]) or {}).get("amps") or [])
                    if arm_idx == 1:
                        used_cabs.update((done_h1.get(r["pid"]) or {}).get("cabs") or [])
                        used_amps.extend((done_h1.get(r["pid"]) or {}).get("amps") or [])
                    avail_cabs = [c for c in cab_list if c not in used_cabs] or list(cab_list)
                    forced_cab = avail_cabs[(pid_num + arm_idx * 3 + rng.randrange(len(avail_cabs))) % len(avail_cabs)]
                    cards = build_thd_stratified_blind_pool(rag, r, forced_cab, used_amps, rng)
                    hmap = HammerAliasMap.sample(cards, rag.by_name, rng, mode="anon_dev", namespace="test")
                    bank = hmap.format_card_bank(rag, cards, include_l0=False, max_knobs=6)
                    sys_list.append(SYSTEM_PROMPT_CARD_TEMPLATE.format(card_bank=bank))
                    hmaps.append(hmap)
                    pool_cabs.append(forced_cab)

                outs = _vllm_chat_generate(llm11, tok11, sys_list, [r["prompt"] for r in chunk], max_tokens=720, temperature=temp_init)

                def _parse_un(raw_s: str, hm: HammerAliasMap):
                    rb, _ = sp_dsl.extract_board_from_text(raw_s, allow_json_fallback=False)
                    if not rb or not rb.get("blocks"):
                        return None
                    return unalias_board_full(rb, hm)

                parsed_bs = [_parse_un(raw, hm) for raw, hm in zip(outs, hmaps)]
                retry_idx = [i for i, b in enumerate(parsed_bs) if b is None]
                if retry_idx:
                    r_outs = _vllm_chat_generate(llm11, tok11, [sys_list[i] for i in retry_idx], [chunk[i]["prompt"] for i in retry_idx], max_tokens=820, temperature=0.65)
                    for i, raw2 in zip(retry_idx, r_outs):
                        outs[i] = raw2
                        parsed_bs[i] = _parse_un(raw2, hmaps[i])

                ok_c = 0
                for r, raw, un_b, hm, fcab in zip(chunk, outs, parsed_bs, hmaps, pool_cabs):
                    ok_p = bool(un_b and un_b.get("blocks"))
                    if ok_p:
                        ok_c += 1
                    plgs = extract_plugins(un_b)
                    rec = {
                        "pid": r["pid"], "arm": arm_name,
                        "ok_parse": ok_p,
                        "dsl": sp_dsl.board_json_to_sp_dsl(un_b) if ok_p else "",
                        "think": unalias_text(extract_think(raw), hm),
                        "plugins": plgs,
                        "cabs": [x for x in plgs if slot_map.get(x) == "cab"],
                        "amps": [x for x in plgs if slot_map.get(x) == "amp"],
                        "pool_cab": fcab,
                    }
                    append_jsonl(out_p, rec)
                    done_map[r["pid"]] = rec
                el = max(time.time() - t0, 1e-3)
                dn = min(s + args.chunk_size, len(todo_list))
                print(f"    [vLLM {arm_name}] {dn}/{len(todo_list)} | parse_ok={ok_c}/{len(chunk)} | {dn/(el/60):.1f}/min | {el:.1f}s", flush=True)
        _destroy_llm(llm11)

    print("=== ALL 4 ARMS GENERATION COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
