#!/usr/bin/env python3
"""P1-A: 100% Unseen Wide-Distribution Random OOD Single-Turn Query Generator ($0 via local Qwen3.8-27B-FP8).

Synthesizes 3,500+ novel, wide-distribution single-turn tone queries strictly disjoint from:
  - V8/V12 SFT (`train_single_turn`, `val_single_turn`, `test_single_turn`)
  - V13 Acoustic Tournament SFT/DPO pool (`prompts_2200.jsonl`)

Covers an orthogonal Cartesian grid:
  {guitar, bass}
  × {28+ sub-genres / moods: Shoegaze, Djent, Post-Rock, City Pop, Math Rock, Slap Funk,
     Doom/Sludge Fuzz, Neo-Soul, Lo-Fi Bedroom, Jazz Archtop, Surf Spring, Synth-Lead,
     Midwest Emo, Dream Pop, Texas Blues, Classic Crunch, Thrash Metal, Melodic Death,
     Country Twang, Reggae Dub, Stoner Rock, Motown Bass, Prog Metal Bass, Fusion Lead,
     Psychedelic Rock, Indie Jangle, Punk Garage, Ambient Swell}
  × {dynamic feel} × {wet/dry space} × {explicit positive & negative constraints}
  × {terse colloquial / metaphorical / studio-detailed / bilingual English-Chinese styles}.

Outputs `/data/local/guitar_oia_train/dataset/v13_ood_rl/ood_st_queries_3500.jsonl`.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Set

ROOT = Path("/data/local/guitar_oia_train")
OUT_DIR = ROOT / "dataset/v13_ood_rl"
V8_DIR = ROOT / "dataset/v8_multiturn_sp_dsl"
V13_P2200 = ROOT / "dataset/v13_studio_data/prompts_2200.jsonl"

VLLM_URL = "http://127.0.0.1:8008/v1/chat/completions"
VLLM_MODEL = "Qwen3.8-27B-FP8"

GUITAR_GENRES = [
    ("modern_djent", "现代 Djent / 降弦金属核", "chug"),
    ("thrash_80s", "80 年代激流金属", "chug"),
    ("melodeath_lead", "旋律死亡/现代金属主音 Solo", "solo"),
    ("doom_stoner", "厄运金属 / Stoner Rock 厚重法兹", "rock"),
    ("shoegaze", "Shoegaze 自赏音墙", "jazz"),
    ("dream_pop", "Dream Pop 梦幻流行", "jazz"),
    ("post_rock", "后摇滚渐强铺底", "jazz"),
    ("city_pop", "日系 City Pop 都市清音", "funk"),
    ("math_rock", "数学摇滚清晰切分点弦", "funk"),
    ("midwest_emo", "中西部 Emo 清亮微破琶音", "funk"),
    ("neo_soul", "Neo-Soul 丝滑暖甜清音", "jazz"),
    ("jazz_archtop", "传统空心爵士和弦", "jazz"),
    ("fusion_lead", "融合爵士顺滑过载主音", "solo"),
    ("funk_comp", "放克高压缩切音节奏", "funk"),
    ("texas_blues", "德州布鲁斯动态微破", "rock"),
    ("classic_crunch", "经典英伦 Crunch 硬摇滚", "rock"),
    ("jrock_od", "日系 J-Rock 清晰干脆过载", "solo"),
    ("surf_spring", "60 年代冲浪摇滚弹性混响", "funk"),
    ("country_twang", "乡村吉他明亮拨弦脆响", "funk"),
    ("indie_jangle", "独立摇滚清脆钟鸣感", "funk"),
    ("garage_punk", "车库朋克粗糙直给脏过载", "rock"),
    ("psychedelic_fuzz", "迷幻摇滚狂野法兹", "rock"),
    ("lofi_bedroom", "Lo-Fi 卧室复古磁带感清音", "jazz"),
    ("ambient_swell", "氛围环境长尾音铺底", "jazz"),
    ("reggae_dub", "雷鬼 Dub 弹性短回声切音", "funk"),
    ("synth_octaver", "合成器感八度/移调实验主音", "solo"),
    ("hard_rock_70s", "70 年代经典硬摇滚管箱主音", "solo"),
    ("blues_rock_solo", "布鲁斯摇滚颗粒感推弦独奏", "solo"),
]

BASS_GENRES = [
    ("modern_finger_bass", "现代指弹全能电贝斯", "fbass"),
    ("slap_funk_bass", "放克拍弦 Slap 电贝斯", "sbass"),
    ("motown_vintage_bass", "复古 Motown 暖厚闷音贝斯", "fbass"),
    ("rock_pick_grit_bass", "摇滚拨片管箱微脏咆哮贝斯", "fbass"),
    ("metal_tight_bass", "现代金属紧致低频切割贝斯", "fbass"),
    ("jazz_warm_bass", "温暖圆润爵士指弹贝斯", "fbass"),
    ("dub_sub_bass", "雷鬼 Dub 超厚下潜低音贝斯", "fbass"),
    ("synth_fuzz_bass", "法兹/八度合成器感实验贝斯", "fbass"),
    ("postpunk_chorus_bass", "后朋克带合唱流动感拨片贝斯", "fbass"),
    ("neo_soul_pocket_bass", "Neo-Soul 紧贴律动软压缩贝斯", "fbass"),
]

DYNAMICS = [
    "动态压实稳重、延音持久",
    "保留强烈拨弦起音瞬态、轻重力度分明",
    "紧致贴脸、起音利落收尾干脆",
    "圆润柔滑、音头不扎耳",
    "粗糙直接、带生猛颗粒爆发力",
    "弹性跳跃、颗粒清晰分明",
]

SPACES = [
    ("dry_strict", "极干贴脸，绝对不要任何混响或延迟", [], ["reverb", "delay"]),
    ("no_reverb", "干爽直接，不要混响", [], ["reverb"]),
    ("short_room", "带一点点自然小房间感，不要拖泥带水", ["reverb"], []),
    ("plate_mod", "配克制板式混响", ["reverb"], []),
    ("delay_lead", "配立体声/模拟延迟托住延音，不要太湿", ["delay"], []),
    ("chorus_clean", "加清晰水波感立体声合唱", ["chorus"], []),
    ("chorus_reverb", "合唱配自然板式/房间混响，声场开阔", ["chorus", "reverb"], []),
    ("phaser_vibe", "带柔和移相起伏律动", ["phaser"], []),
    ("ambient_wash", "宽阔长尾氛围混响加柔和延迟/调制", ["reverb", "delay"], []),
    ("tremolo_retro", "加复古颤音波动感，不要合唱", ["tremolo"], ["chorus"]),
    ("wah_funk", "加动态自动哇音滤波，不要混响", ["wah"], ["reverb"]),
    ("comp_punch", "明显动态压缩稳住起音，不要混响", ["comp"], ["reverb"]),
    ("gate_tight", "前级加紧致噪声门利落截断尾音，绝对不要混响和延迟", ["gate"], ["reverb", "delay"]),
    ("no_chorus_dry", "不要合唱和移相，保持干爽立体声聚焦", [], ["chorus"]),
    ("mono_focused", "居中贴脸单声道质感，不要宽声场混响", [], ["reverb"]),
]

STYLES_VOICE = [
    "口语简短（12-26字，像真乐手随口发消息）",
    "偏画面/比喻感描述（22-45字，描述听觉氛围和质感）",
    "专业棚录工程师口径（35-65字，涵盖低中高频、动态与空间）",
    "中英夹杂吉他手习惯用语（18-40字，如 crunch / chug / sparkle / punchy / dry）",
    "自然英文吉他手表达（15-35 English words, idiomatic tone request）",
]


def _norm(s: str) -> str:
    return re.sub(r"[\s\W_]+", "", (s or "").lower())


def load_forbidden_prompts() -> Set[str]:
    forb: Set[str] = set()
    for p in (
        V13_P2200,
        V8_DIR / "train_single_turn.jsonl",
        V8_DIR / "val_single_turn.jsonl",
        V8_DIR / "test_single_turn.jsonl",
    ):
        if not p.exists():
            continue
        for ln in p.open(encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            txt = str(r.get("prompt") or r.get("user_prompt") or "")
            if txt:
                forb.add(_norm(txt))
    return forb


def call_vllm_batch_gen(spec_batch: List[Dict[str, Any]]) -> List[str]:
    lines = []
    for idx, sp in enumerate(spec_batch, 1):
        neg_s = "、".join(sp["forbid_slots"]) if sp["forbid_slots"] else "无"
        req_s = "、".join(sp["req_slots"]) if sp["req_slots"] else "自由发挥"
        lines.append(
            f"{idx}. 乐器:{sp['inst_zh']} | 风格:{sp['genre_zh']} | 动态:{sp['dyn']} | "
            f"空间/效果:{sp['space_zh']} | 必须体现:{req_s} | 负向禁用:{neg_s} | 表达风格:{sp['voice']}"
        )
    sys_p = (
        "你是电吉他与电贝斯音色需求数据集构造专家。请严格按每条规格生成 1 条极其自然、高度多样、像真实乐手发给音色师的调音需求。"
        "要求：\n"
        "1. 绝不提及任何具体 LV2 插件代码名（如 GxCabMesa / GxUltraCab / ZamComp 等），只描述声音听感、音乐风格、动态、频段和通用效果器类型（如合唱/延迟/混响/法兹/压缩/噪声门/颤音/哇音）。\n"
        "2. 严格保留每条规格里的正向效果需求和负向禁用约束（如不要混响/不要延迟/不要合唱）。\n"
        "3. 每条表达句式与措辞必须差异明显，杜绝模板套话。\n"
        '仅输出严格 JSON 数组（长度与输入条数完全一致）：["需求1", "需求2", ...]'
    )
    payload = {
        "model": VLLM_MODEL,
        "messages": [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": "\n".join(lines)},
        ],
        "temperature": 0.92,
        "top_p": 0.95,
        "max_tokens": 1800,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                VLLM_URL,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=90) as r:
                data = json.loads(r.read().decode("utf-8"))
            txt = (data["choices"][0]["message"].get("content") or "").strip()
            m = re.search(r"\[.*\]", txt, flags=re.S)
            if m:
                arr = json.loads(m.group(0))
                if isinstance(arr, list) and len(arr) == len(spec_batch):
                    return [str(x).strip() for x in arr]
        except Exception:
            time.sleep(1.5)
    return []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-target", type=int, default=3500)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / f"ood_st_queries_{args.n_target}.jsonl"
    forb = load_forbidden_prompts()
    print(f"[OOD Query Gen] Loaded {len(forb)} forbidden SFT/test normalized prompts.", flush=True)

    rng = random.Random(args.seed)
    # Build oversampled spec grid (1.15x target to allow dedup filtering)
    n_plan = int(args.n_target * 1.15)
    specs: List[Dict[str, Any]] = []
    for i in range(n_plan):
        is_bass = (i % 5 == 0)  # 20% bass, 80% guitar
        if is_bass:
            gid, gzh, di = rng.choice(BASS_GENRES)
            inst, inst_zh = "bass", "电贝斯"
        else:
            gid, gzh, di = rng.choice(GUITAR_GENRES)
            inst, inst_zh = "guitar", "电吉他"
        dyn = rng.choice(DYNAMICS)
        # Filter nonsensical space combos (e.g. heavy djent + shoegaze wash, or bass + big ambient wash too often)
        sp_pool = list(SPACES)
        if "metal" in gid or "djent" in gid or "thrash" in gid:
            sp_pool = [x for x in SPACES if x[0] not in ("ambient_wash", "tremolo_retro", "wah_funk")]
        elif is_bass:
            sp_pool = [x for x in SPACES if x[0] not in ("ambient_wash", "plate_mod", "tremolo_retro")]
        sid, szh, req_sl, forb_sl = rng.choice(sp_pool)
        req_sl = list(req_sl)
        forb_sl = list(forb_sl)
        if "fuzz" in gid or "stoner" in gid or "doom" in gid:
            if "fuzz" not in req_sl:
                req_sl.append("fuzz")
        if "octaver" in gid:
            if "octaver" not in req_sl:
                req_sl.append("octaver")
        if "chorus" in gid and "chorus" not in forb_sl and "chorus" not in req_sl:
            req_sl.append("chorus")
        if "slap" in gid or "funk" in gid:
            if "comp" not in req_sl:
                req_sl.append("comp")
        voice = rng.choices(STYLES_VOICE, weights=[0.30, 0.22, 0.22, 0.14, 0.12], k=1)[0]
        specs.append({
            "instrument": inst, "inst_zh": inst_zh,
            "genre_id": gid, "genre_zh": gzh, "di_key": di,
            "dyn": dyn, "space_id": sid, "space_zh": szh,
            "req_slots": req_sl, "forbid_slots": forb_sl, "voice": voice,
        })

    batches = [specs[s : s + args.batch_size] for s in range(0, len(specs), args.batch_size)]
    t0 = time.time()
    kept: List[Dict[str, Any]] = []
    seen = set(forb)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(call_vllm_batch_gen, b): b for b in batches}
        done_b = 0
        for fut in as_completed(futs):
            done_b += 1
            b = futs[fut]
            texts = fut.result()
            for sp, txt in zip(b, texts):
                if len(txt) < 8 or len(txt) > 220:
                    continue
                # Reject if leaked any LV2 plugin symbol name
                if re.search(r"\b(Gx[A-Z][a-zA-Z0-9]+|ZamComp|InvadaComp|Dragonfly|TapChorus|CsChorus|CollisionDrive|dm-Tube|OpenBigMuff)\b", txt):
                    continue
                nk = _norm(txt)
                if nk in seen:
                    continue
                seen.add(nk)
                kept.append({
                    "oid": f"ood_st_{len(kept):05d}",
                    "instrument": sp["instrument"],
                    "genre_id": sp["genre_id"],
                    "di_key": sp["di_key"],
                    "space_id": sp["space_id"],
                    "req_slots": sp["req_slots"],
                    "forbid_slots": sp["forbid_slots"],
                    "prompt": txt,
                })
            if done_b % 25 == 0 or done_b == len(batches):
                print(f"  [OOD Gen] batches={done_b}/{len(batches)} | kept={len(kept)}/{args.n_target} | {time.time()-t0:.1f}s", flush=True)
            if len(kept) >= args.n_target:
                break

    kept = kept[: args.n_target]
    with out_p.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    man = {
        "total": len(kept),
        "elapsed_s": round(time.time() - t0, 1),
        "by_instrument": dict(Counter(r["instrument"] for r in kept)),
        "by_genre": dict(Counter(r["genre_id"] for r in kept).most_common(40)),
        "with_forbid_slots": sum(1 for r in kept if r["forbid_slots"]),
        "with_req_slots": sum(1 for r in kept if r["req_slots"]),
        "zero_overlap_vs_sft_and_test": True,
    }
    (OUT_DIR / "ood_st_manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(man, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
