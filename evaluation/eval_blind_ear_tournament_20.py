#!/usr/bin/env python3
"""20-Prompt Pure Blind-Ear Acoustic Natural Selection Pilot (`Same-Prompt Tournament-4pack`).

Tests whether a model can discover `P(gear, params | prompt)` purely from real LV2 audio
without human/text brand priors ("拍脑袋先验"):

  Part 1 — Unbiased 4-Way Full-Chain Blind-Ear Tournament (20 prompts × 4 arms = 80 LV2 chains):
    - Arm 1 (`v12_full121`):   Current V12 GRPO Full-121 policy (baseline habit)
    - Arm 2 (`v10_gearrag`):   Current V10 GRPO GearRAG policy (current ModelScope live)
    - Arm 3 (`blind_ham_1`):   V11 Hammer-Blind (`anon_dev`, `include_l0=False` — ZERO brand names!)
                               with uniformly sampled anti-monopoly cab+amp sub-pool
    - Arm 4 (`blind_ham_2`):   V11 Hammer-Blind (`anon_dev`, `include_l0=False` — ZERO brand names!)
                               with a disjoint cab+amp sub-pool
    All 4 clips are rendered on genre-matched Active-RMS calibrated musical DIs, loudness-matched
    to -18 dBFS, randomly permuted, packed into ONE 12.4s MP3, and scored blindly by Astra
    (reasoning=low, ZERO plugin names / ZERO DSL shown). Plus 6 reversed-order self-consistency checks.

  Part 2 — Controlled Pure-Cab Blind-Ear Arena (6 prompts × 4 cabs, bidirectional LR+RL = 12 calls):
    Holds the front-end amp/drive/FX strictly identical and swaps ONLY the cab (at neutral defaults,
    loudness-matched to -18 dBFS) to measure the pure acoustic cab preference in real LV2 DSP!
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_level_calib as calib  # type: ignore
import lv2_engine_linux as eng  # type: ignore
import sp_dsl  # type: ignore
from build_v10_card_sft import SYSTEM_PROMPT_CARD_TEMPLATE  # type: ignore
from build_v11_hammer_sft import format_hammer_system_prompt  # type: ignore
from eval_astra_mt20_fair_and_judge import CONN_PATH as ASTRA_CONN_PATH, write_mp3_stereo  # type: ignore
from eval_micro_astra_calib import _clip_28s_norm, call_micro_astra  # type: ignore
from gear_rag import SlotStratifiedGearRAG  # type: ignore
from hammer_alias import HammerAliasMap  # type: ignore

DI_DIR = ROOT / "di_bank"
OUT_DIR = ROOT / "checkpoints/eval_v13_pilot_tournament"
MP3_DIR = OUT_DIR / "mp3"

V12_CKPT = ROOT / "checkpoints/qwen3_0.6b_grpo_v12_full121_auraloss"
V10_CKPT = ROOT / "checkpoints/qwen3_0.6b_grpo_v10_card_auraloss"
V11_CKPT = ROOT / "checkpoints/qwen3_0.6b_grpo_v11_hammer_auraloss"
V12_SYS_PATH = ROOT / "card_pipeline/out/cards_v25/v12_canonical_system_prompt.txt"
CARD_V2_DIR = ROOT / "card_pipeline/out/cards_v2"

DI_SPEC = {
    "chug": ("Gibson_chug.wav", 4.5, -26.0),
    "rock": ("Rock_strat.wav", 4.5, -26.0),
    "funk": ("Funk_strat.wav", 4.5, -26.0),
    "jazz": ("Gibson_jazz.wav", 4.5, -30.0),
    "solo": ("Gibson_rock_solo.wav", 4.5, -26.0),
    "fbass": ("fingering_bass.wav", 4.5, -26.0),
    "sbass": ("Funky_slap_bass.wav", 4.5, -26.0),
}

PILOT_20: List[Dict[str, str]] = [
    # Metal / High-Gain (4)
    {"id": "m01", "genre": "metal", "inst": "guitar", "di": "chug", "prompt": "紧实凶猛的现代金属闷音，干爽贴脸不要混响"},
    {"id": "m02", "genre": "metal", "inst": "guitar", "di": "chug", "prompt": "极度紧致的 Djent 降弦切音，低频利落不糊，中频有攻击性"},
    {"id": "m03", "genre": "metal", "inst": "guitar", "di": "chug", "prompt": "经典 80 年代激流金属节奏音色，颗粒感粗粝凶猛、干净收尾"},
    {"id": "m04", "genre": "metal", "inst": "guitar", "di": "solo", "prompt": "饱满厚重的现代金属主音 Solo，高增益延音长，带轻微延迟空间感"},
    # Clean / Chorus / Ambient (4)
    {"id": "c01", "genre": "clean_chorus", "inst": "guitar", "di": "funk", "prompt": "80年代复古合唱清音，带一点点延迟和板式混响"},
    {"id": "c02", "genre": "clean_chorus", "inst": "guitar", "di": "funk", "prompt": "做个清澈开阔的合唱清音电吉他"},
    {"id": "c03", "genre": "clean_chorus", "inst": "guitar", "di": "jazz", "prompt": "温暖圆润的爵士清音和弦，高频柔顺不刺耳，带一点点自然房间感"},
    {"id": "c04", "genre": "clean_chorus", "inst": "guitar", "di": "jazz", "prompt": "空灵梦幻的 Shoegaze 清音铺底，宽阔立体声混响加柔和调制"},
    # Funk / Blues / Crunch (4)
    {"id": "f01", "genre": "funk_blues", "inst": "guitar", "di": "funk", "prompt": "紧实有弹性的放克切音清音，带明显压缩感，高频明亮通透"},
    {"id": "f02", "genre": "funk_blues", "inst": "guitar", "di": "rock", "prompt": "德州布鲁斯微破音色，重拨有颗粒咬劲、轻拨依然清脆通透"},
    {"id": "f03", "genre": "funk_blues", "inst": "guitar", "di": "rock", "prompt": "英伦经典 Crunch 过载摇滚节奏，中频结实有冲击力，干爽不拖沓"},
    {"id": "f04", "genre": "funk_blues", "inst": "guitar", "di": "solo", "prompt": "日系 J-Rock 清晰明亮的过载主音，颗粒干脆、带克制短延迟"},
    # Rock / Fuzz / Vintage Lead (4)
    {"id": "r01", "genre": "rock_fuzz", "inst": "guitar", "di": "rock", "prompt": "复古法兹迷幻摇滚音色，毛刺感厚重狂野，低频饱满"},
    {"id": "r02", "genre": "rock_fuzz", "inst": "guitar", "di": "solo", "prompt": "70年代英伦经典硬摇滚主音，管箱自然饱和过载，高频穿透力强"},
    {"id": "r03", "genre": "rock_fuzz", "inst": "guitar", "di": "rock", "prompt": "美式车库摇滚脏过载，中频突出、动态直接粗糙、不要混响"},
    {"id": "r04", "genre": "rock_fuzz", "inst": "guitar", "di": "solo", "prompt": "温暖丝滑的融合爵士过载主音，延音顺滑不毛躁，带轻微板式混响"},
    # Bass (4)
    {"id": "b01", "genre": "bass", "inst": "bass", "di": "fbass", "prompt": "扎实厚重的现代指弹电贝斯，低频紧实有压缩，中频清晰不浑浊"},
    {"id": "b02", "genre": "bass", "inst": "bass", "di": "sbass", "prompt": "明亮清脆的放克拍弦 Slap 贝斯，起音弹跳感强、动态压实"},
    {"id": "b03", "genre": "bass", "inst": "bass", "di": "fbass", "prompt": "带一点管箱饱和脏感的摇滚贝斯，低频下潜稳、中频有咆哮咬劲"},
    {"id": "b04", "genre": "bass", "inst": "bass", "di": "fbass", "prompt": "温暖复古的 Motown 指弹贝斯，高频圆润柔和，低频肥厚贴耳"},
]

GUITAR_CABS = ["GxCabMesa", "GxCabMarshall", "GxCabHighGain", "GxCabAC30", "GxCabTwin", "GxCabBassman", "GxUltraCab"]
BASS_CABS = ["GxCabBass15", "GxCabBassman", "GxCabMesa", "GxUltraCab"]

# Controlled Pure-Cab Arena (hold front-end strictly fixed, swap ONLY cab at neutral default!)
PURE_CAB_TESTS: List[Dict[str, Any]] = [
    {
        "id": "cab01_metal_chug",
        "inst": "电吉他",
        "di": "chug",
        "prompt": "紧实凶猛的现代金属闷音，干爽贴脸不要混响",
        "pre": "CollisionDrive(DRIVE=0.72, LEVEL=2.0, BRIGHT=0.6, GATE=-65)\nGxMetalAmp(DRIVE=12.0, TONE=0.58, PREGAIN=3.0)",
        "post": "",
        "cabs": ["GxUltraCab", "GxCabMesa", "GxCabMarshall", "GxCabHighGain"],
    },
    {
        "id": "cab02_djent_epic",
        "inst": "电吉他",
        "di": "chug",
        "prompt": "极度紧致的 Djent 降弦切音，低频利落不糊，中频有攻击性",
        "pre": "dm-TubeScreamer(drive=0.18, tone=0.72, level=0.85)\nGxEpic(DRIVE=0.72, BASS=0.42, MIDDLE=0.58, TREBLE=0.62)",
        "post": "",
        "cabs": ["GxUltraCab", "GxCabMesa", "GxCabMarshall", "GxCabHighGain"],
    },
    {
        "id": "cab03_rock_plexi",
        "inst": "电吉他",
        "di": "rock",
        "prompt": "英伦经典 Crunch 过载摇滚节奏，中频结实有冲击力，干爽不拖沓",
        "pre": "GxPlexi(VOLUME=0.48, MASTER=0.55, TREBLE=0.58, MID=0.62, BASS=0.45)",
        "post": "",
        "cabs": ["GxUltraCab", "GxCabMesa", "GxCabMarshall", "GxCabAC30"],
    },
    {
        "id": "cab04_80s_chorus",
        "inst": "电吉他",
        "di": "funk",
        "prompt": "80年代复古合唱清音，带一点点延迟和板式混响",
        "pre": "ZamComp(thr=-14, rat=2.2, mak=2.0)\nGxBlueAmp(VOLUME=0.32, TONE=0.54)",
        "post": "TapChorusFlanger(WetLevel=-10, DryLevel=-3, Depth=78, Delay=14)\nDragonflyPlate(dry_level=88, early_level=14, decay=0.45)",
        "cabs": ["GxUltraCab", "GxCabAC30", "GxCabTwin", "GxCabBassman"],
    },
    {
        "id": "cab05_warm_jazz",
        "inst": "电吉他",
        "di": "jazz",
        "prompt": "温暖圆润的爵士清音和弦，高频柔顺不刺耳，带一点点自然房间感",
        "pre": "GxSupersonic(GAIN=0.1, BASS=0.52, TREBLE=0.42, VOLUME=0.35)",
        "post": "DragonflyRoom(dry_level=90, early_level=12, late_level=10, decay=0.5)",
        "cabs": ["GxUltraCab", "GxCabTwin", "GxCabBassman", "GxCabAC30"],
    },
    {
        "id": "cab06_finger_bass",
        "inst": "电贝斯",
        "di": "fbass",
        "prompt": "扎实厚重的现代指弹电贝斯，低频紧实有压缩，中频清晰不浑浊",
        "pre": "ZamComp(thr=-16, rat=3.0, mak=2.5)\nGxSVT(DRIVE=0.25, BASS=0.52, MIDDLE=0.58, TREBLE=0.5)",
        "post": "",
        "cabs": ["GxUltraCab", "GxCabBass15", "GxCabBassman", "GxCabMesa"],
    },
]


def load_calibrated_dis() -> Dict[str, Tuple[np.ndarray, int, float]]:
    out = {}
    for k, (fn, max_sec, target_rms) in DI_SPEC.items():
        y_lr, sr, act_sec = eng.load_di_wav(str(DI_DIR / fn), max_sec=max_sec, tail_sec=1.5)
        y_cal = calib.calibrate_di_active_rms(y_lr, sr=sr, act_sec=act_sec, target_act_rms_db=target_rms)
        out[k] = (y_cal, sr, act_sec)
    return out


def render_board_clip(
    host: eng.LV2LinuxEngine,
    board: Dict[str, Any],
    di_tuple: Tuple[np.ndarray, int, float],
) -> Tuple[bool, Optional[np.ndarray], str]:
    y_di, sr, act_sec = di_tuple
    try:
        resolved_blocks, resolved_dag, _vs, reason = calib._resolve_board_on_host(host, board)
        if resolved_blocks is None:
            return False, None, f"resolve_fail:{reason}"
        y_out = host.run_dag(resolved_dag, y_di) if resolved_dag is not None else host.run_serial_chain(resolved_blocks, y_di)
        y_out = np.asarray(y_out, dtype=np.float32)
        if y_out.size == 0 or not np.all(np.isfinite(y_out)):
            return False, None, "nan_or_empty"
        rms = float(np.sqrt(np.mean(y_out.astype(np.float64) ** 2)) + 1e-12)
        if rms < 1e-6:
            return False, None, "silent"
        clip = _clip_28s_norm(y_out, sr=sr, act_sec=act_sec)
        return True, clip, "ok"
    except Exception as e:
        return False, None, f"exc:{e}"


def extract_plugins(board: Optional[Dict[str, Any]]) -> List[str]:
    if not board:
        return []
    return [str(b.get("plugin", "")).strip() for b in (board.get("blocks") or []) if b.get("plugin")]


def build_unbiased_blind_pool(
    rag: SlotStratifiedGearRAG,
    prompt: str,
    inst: str,
    forced_cab: str,
    exclude_amps: List[str],
    rng: random.Random,
) -> List[str]:
    """Build a 9-card pool with ONE uniformly assigned cab + diverse amps/FX (later anonymized by Hammer)."""
    is_bass = inst == "bass"
    all_amps = [n for n in rag.by_slot["amp"] if (rag.is_bass_dev.get(n, False) == is_bass)]
    if not all_amps:
        all_amps = list(rag.by_slot["amp"])
    cand_amps = [a for a in all_amps if a not in exclude_amps] or all_amps
    # Pick 2 diverse amps uniformly (ZERO brand rules!)
    picked_amps = rng.sample(cand_amps, k=min(2, len(cand_amps)))

    # Pick 2 drives uniformly from instrument-appropriate drives
    drives = [n for n in rag.by_slot["drive"] if (not rag.is_bass_dev.get(n, False) or is_bass)]
    picked_drives = rng.sample(drives, k=min(2, len(drives)))

    # Pick 4 FX slots covering comp/gate/mod/delay/reverb (without banning anything based on brand!)
    pl = prompt.lower()
    fx_slots = []
    if any(w in pl for w in ("合唱", "chorus", "调制", "迷幻", "shoegaze")):
        fx_slots.append("mod_pitch")
    if any(w in pl for w in ("延迟", "delay", "echo")):
        fx_slots.append("delay")
    if not any(w in pl for w in ("不要混响", "无混响", "干爽贴脸")) and any(w in pl for w in ("混响", "reverb", "空间", "房间", "板式", "空灵", "shoegaze")):
        fx_slots.append("reverb")
    if any(w in pl for w in ("压缩", "紧实", "放克", "slap", "贝斯", "闷音", "djent")):
        fx_slots.append("comp")
    if any(w in pl for w in ("金属", "djent", "闷音", "激流")):
        fx_slots.append("gate")
    for fill in ("comp", "eq_filter", "delay", "reverb", "mod_pitch", "gate"):
        if len(fx_slots) >= 4:
            break
        if fill not in fx_slots:
            if fill == "reverb" and any(w in pl for w in ("不要混响", "无混响")):
                continue
            fx_slots.append(fill)

    picked_fx = []
    for sl in fx_slots[:4]:
        pool = [n for n in rag.by_slot.get(sl, []) if (not rag.is_bass_dev.get(n, False) or is_bass)]
        if pool:
            picked_fx.append(rng.choice(pool))

    cards = [forced_cab] + picked_amps + picked_drives + picked_fx
    # Deduplicate & pad to 9
    seen = set()
    uniq = []
    for c in cards:
        if c not in seen and c in rag.by_name:
            seen.add(c)
            uniq.append(c)
    rng.shuffle(uniq)
    return uniq[:9]


def gen_one(model, tok, sys_p: str, user_p: str, temp: float = 0.0, max_new: int = 520) -> str:
    txt = tok.apply_chat_template(
        [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inp = tok(txt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        if temp > 0:
            out = model.generate(**inp, max_new_tokens=max_new, do_sample=True, temperature=temp, top_p=0.92)
        else:
            out = model.generate(**inp, max_new_tokens=max_new, do_sample=False)
    return tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)


def run_tournament_4pack(
    conn: Dict[str, str],
    inst_zh: str,
    prompt: str,
    clips: List[np.ndarray],
    mp3_path: Path,
    cache_key: str,
) -> Dict[str, Any]:
    gap = np.zeros((2, int(0.4 * 48000)), dtype=np.float32)
    segs = []
    for i, c in enumerate(clips):
        if i > 0:
            segs.append(gap)
        segs.append(c)
    write_mp3_stereo(np.concatenate(segs, axis=1), 48000, mp3_path)

    judge_p = (
        f"你是严苛的电吉他/贝斯棚录母带裁判。音频包含同一目标下的 4 个匿名候选音色（每段2.8秒，间隔0.4秒静音，已-18dBFS等响度对齐，完全无插件名线索）。\n"
        f"乐器:{inst_zh}｜统一目标:{prompt}\n"
        f"请逐一仔细聆听 Seg1(0.0-2.8s)、Seg2(3.2-6.0s)、Seg3(6.4-9.2s)、Seg4(9.6-12.4s)，严格按真实听感拉开分差打分（1.0-10.0，精准到0.5；尖刺毛躁/闷糊/无失真或过载错位/缺失需求效果器/违背负向约束打<=6.5；棚录级贴题好听打>=8.5），并给出从最好到最差的排名 rank（1-4整数列表，严禁并列）。\n"
        f'仅输出紧凑JSON:{{"c1":{{"s":8.0,"tag":"<=12字真实听感","bug":"无或<=8字"}},"c2":{{...}},"c3":{{...}},"c4":{{...}},"rank":[1,2,3,4]}}'
    )
    return call_micro_astra(conn, judge_p, mp3_path, cache_key, max_out=640)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MP3_DIR.mkdir(parents=True, exist_ok=True)

    conn = json.loads(ASTRA_CONN_PATH.read_text(encoding="utf-8"))
    host = eng.LV2LinuxEngine(force_rebuild=False)
    dis = load_calibrated_dis()
    rag = SlotStratifiedGearRAG(CARD_V2_DIR)
    v12_sys = V12_SYS_PATH.read_text(encoding="utf-8")
    slot_map = {p["name"]: p["slot"] for p in rag.profiles}

    # Storage: results[i]["arms"][arm_name] = {...}
    records: List[Dict[str, Any]] = [
        {"id": p["id"], "genre": p["genre"], "inst": p["inst"], "di": p["di"], "prompt": p["prompt"], "arms": {}}
        for p in PILOT_20
    ]

    # ---------- 1. Generate Arm 1: V12 Full-121 ----------
    print("[1/5] Generating Arm 1 (V12 Full-121 GRPO)...", flush=True)
    tok12 = AutoTokenizer.from_pretrained(str(V12_CKPT), trust_remote_code=True)
    mod12 = AutoModelForCausalLM.from_pretrained(str(V12_CKPT), dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True).eval()
    for rec in records:
        last_err = "no_dsl"
        for attempt, temp in enumerate((0.0, 0.55, 0.75)):
            raw = gen_one(mod12, tok12, v12_sys, rec["prompt"], temp=temp, max_new=960)
            b, perr = sp_dsl.extract_board_from_text(raw, allow_json_fallback=False)
            if not b or not b.get("blocks"):
                last_err = f"parse:{perr}"
                continue
            ok, clip, err = render_board_clip(host, b, dis[rec["di"]])
            if ok and clip is not None:
                plgs = extract_plugins(b)
                rec["arms"]["v12_full121"] = {
                    "dsl": sp_dsl.board_json_to_sp_dsl(b), "plugins": plgs,
                    "cabs": [x for x in plgs if slot_map.get(x) == "cab"],
                    "amps": [x for x in plgs if slot_map.get(x) == "amp"],
                    "clip": clip,
                }
                break
            last_err = err
        assert "v12_full121" in rec["arms"], f"V12 failed on {rec['id']}: {last_err}"
    del mod12
    torch.cuda.empty_cache()

    # ---------- 2. Generate Arm 2: V10 GearRAG ----------
    print("[2/5] Generating Arm 2 (V10 GearRAG GRPO)...", flush=True)
    tok10 = AutoTokenizer.from_pretrained(str(V10_CKPT), trust_remote_code=True)
    mod10 = AutoModelForCausalLM.from_pretrained(str(V10_CKPT), dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True).eval()
    for rec in records:
        c_nms = rag.retrieve_scratch(rec["prompt"], instrument=rec["inst"], k=9, include_l0=True)
        sys10 = SYSTEM_PROMPT_CARD_TEMPLATE.format(card_bank=rag.format_card_bank(c_nms, include_l0=True, max_knobs=6))
        last_err = "no_dsl"
        for attempt, temp in enumerate((0.0, 0.55, 0.75)):
            raw = gen_one(mod10, tok10, sys10, rec["prompt"], temp=temp, max_new=800)
            b, perr = sp_dsl.extract_board_from_text(raw, allow_json_fallback=False)
            if not b or not b.get("blocks"):
                last_err = f"parse:{perr}"
                continue
            ok, clip, err = render_board_clip(host, b, dis[rec["di"]])
            if ok and clip is not None:
                plgs = extract_plugins(b)
                rec["arms"]["v10_gearrag"] = {
                    "dsl": sp_dsl.board_json_to_sp_dsl(b), "plugins": plgs,
                    "cabs": [x for x in plgs if slot_map.get(x) == "cab"],
                    "amps": [x for x in plgs if slot_map.get(x) == "amp"],
                    "clip": clip,
                }
                break
            last_err = err
        assert "v10_gearrag" in rec["arms"], f"V10 failed on {rec['id']}: {last_err}"
    del mod10
    torch.cuda.empty_cache()

    # ---------- 3. Generate Arms 3 & 4: Pure Brand-Blind Acoustic Exploration (V11 Hammer anon_dev, include_l0=False) ----------
    print("[3/5] Generating Arms 3 & 4 (V11 Brand-Blind Hammer Exploration, ZERO brand names)...", flush=True)
    tok11 = AutoTokenizer.from_pretrained(str(V11_CKPT), trust_remote_code=True)
    mod11 = AutoModelForCausalLM.from_pretrained(str(V11_CKPT), dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True).eval()
    rng = random.Random(20261223)

    for idx, rec in enumerate(records):
        used_cabs = set(rec["arms"]["v12_full121"]["cabs"])
        used_amps = list(rec["arms"]["v12_full121"]["amps"])
        cab_list = BASS_CABS if rec["inst"] == "bass" else GUITAR_CABS

        for arm_idx, arm_name in enumerate(("blind_ham_1", "blind_ham_2")):
            avail = [c for c in cab_list if c not in used_cabs] or list(cab_list)
            forced_cab = rng.choice(avail)
            used_cabs.add(forced_cab)

            success = False
            last_err = "no_dsl"
            for retry in range(5):
                r_local = random.Random(7000 + idx * 97 + arm_idx * 31 + retry * 7)
                cards = build_unbiased_blind_pool(rag, rec["prompt"], rec["inst"], forced_cab, used_amps, r_local)
                hmap = HammerAliasMap.sample(cards, rag.by_name, r_local, mode="anon_dev", namespace="test")
                sys11 = format_hammer_system_prompt(rag, cards, hmap, include_l0=False, max_knobs=6)
                raw = gen_one(mod11, tok11, sys11, rec["prompt"], temp=(0.0 if retry == 0 else 0.6), max_new=800)
                raw_b, perr = sp_dsl.extract_board_from_text(raw, allow_json_fallback=False)
                if not raw_b or not raw_b.get("blocks"):
                    last_err = f"parse:{perr}"
                    continue
                un_b = hmap.unalias_board(raw_b)
                if not un_b or not un_b.get("blocks"):
                    last_err = "unalias_fail"
                    continue
                ok, clip, err = render_board_clip(host, un_b, dis[rec["di"]])
                if ok and clip is not None:
                    plgs = extract_plugins(un_b)
                    rec["arms"][arm_name] = {
                        "dsl": sp_dsl.board_json_to_sp_dsl(un_b), "plugins": plgs,
                        "cabs": [x for x in plgs if slot_map.get(x) == "cab"],
                        "amps": [x for x in plgs if slot_map.get(x) == "amp"],
                        "pool_cab": forced_cab,
                        "clip": clip,
                    }
                    used_amps.extend(rec["arms"][arm_name]["amps"])
                    success = True
                    break
                last_err = err
            assert success, f"{arm_name} failed on {rec['id']}: {last_err}"
    del mod11
    torch.cuda.empty_cache()
    print(f"    Generated & rendered all 80 chains in {time.time()-t0:.1f}s!", flush=True)

    # ---------- 4. Run Part 1 Blind-Ear Same-Prompt Tournament-4pack (20 + 6 reverse consistency = 26 calls) ----------
    print("[4/5] Running Part 1 Blind-Ear Tournament-4pack (20 prompts + 6 reverse-order checks)...", flush=True)
    arm_keys = ["v12_full121", "v10_gearrag", "blind_ham_1", "blind_ham_2"]
    consistency_ids = {"m01", "c01", "c02", "f01", "r01", "b01"}
    jobs = []
    for idx, rec in enumerate(records):
        perm = list(arm_keys)
        random.Random(12345 + idx).shuffle(perm)
        jobs.append((rec, perm, "fwd"))
        if rec["id"] in consistency_ids:
            jobs.append((rec, list(reversed(perm)), "rev"))

    def _run_p1(job):
        rec, perm, direction = job
        clips = [rec["arms"][k]["clip"] for k in perm]
        inst_zh = "电贝斯" if rec["inst"] == "bass" else "电吉他"
        mp3_p = MP3_DIR / f"p1_{rec['id']}_{direction}.mp3"
        res = run_tournament_4pack(conn, inst_zh, rec["prompt"], clips, mp3_p, f"p1t_{rec['id']}_{direction}")
        return rec["id"], direction, perm, res

    t_j = time.time()
    with ThreadPoolExecutor(max_workers=8) as pool:
        p1_results = list(pool.map(_run_p1, jobs))
    print(f"    Part 1 Astra done in {time.time()-t_j:.1f}s!", flush=True)

    # ---------- 5. Run Part 2 Controlled Pure-Cab Blind-Ear Arena (6 × 2 directions = 12 calls) ----------
    print("[5/5] Running Part 2 Controlled Pure-Cab Blind-Ear Arena (6 prompts × LR+RL = 12 calls)...", flush=True)
    p2_jobs = []
    for idx, ct in enumerate(PURE_CAB_TESTS):
        cab_clips = {}
        for cab_nm in ct["cabs"]:
            lines = [x for x in (ct["pre"], f"{cab_nm}()", ct["post"]) if x.strip()]
            dsl_txt = "```dsl\n" + "\n".join(lines) + "\n```"
            b, err = sp_dsl.extract_board_from_text(dsl_txt, allow_json_fallback=False)
            assert b is not None, f"Parse fail on {ct['id']} {cab_nm}: {err}"
            ok, clip, rerr = render_board_clip(host, b, dis[ct["di"]])
            assert ok and clip is not None, f"Render fail on {ct['id']} {cab_nm}: {rerr}"
            cab_clips[cab_nm] = clip
        perm = list(ct["cabs"])
        random.Random(9900 + idx).shuffle(perm)
        p2_jobs.append((ct, cab_clips, perm, "fwd"))
        p2_jobs.append((ct, cab_clips, list(reversed(perm)), "rev"))

    def _run_p2(job):
        ct, cab_clips, perm, direction = job
        clips = [cab_clips[c] for c in perm]
        mp3_p = MP3_DIR / f"p2_{ct['id']}_{direction}.mp3"
        res = run_tournament_4pack(conn, ct["inst"], ct["prompt"], clips, mp3_p, f"p2cab_{ct['id']}_{direction}")
        return ct["id"], direction, perm, res

    t_j2 = time.time()
    with ThreadPoolExecutor(max_workers=8) as pool:
        p2_results = list(pool.map(_run_p2, p2_jobs))
    print(f"    Part 2 Astra done in {time.time()-t_j2:.1f}s!", flush=True)

    # ---------- Aggregate & Report ----------
    rec_by_id = {r["id"]: r for r in records}
    arm_scores = defaultdict(list)
    arm_wins = Counter()
    arm_top2 = Counter()
    cab_scores_by_genre = defaultdict(lambda: defaultdict(list))
    cab_wins_by_genre = defaultdict(Counter)
    cab_appear_by_genre = defaultdict(Counter)
    total_in = total_out = n_calls = 0

    p1_parsed_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for rid, direction, perm, res in p1_results:
        if not res["ok"]:
            continue
        n_calls += 1
        total_in += int(res["usage"].get("input_tokens", 0))
        total_out += int(res["usage"].get("output_tokens", 0))
        parsed = res["parsed"] or {}
        per_arm = {}
        for pos, ak in enumerate(perm, 1):
            c = parsed.get(f"c{pos}") or {}
            per_arm[ak] = {"s": float(c.get("s", 7.0)), "tag": str(c.get("tag", "")), "bug": str(c.get("bug", ""))}
        rank_raw = parsed.get("rank") or []
        winner_arm = perm[int(rank_raw[0]) - 1] if (rank_raw and 1 <= int(rank_raw[0]) <= 4) else max(per_arm, key=lambda k: per_arm[k]["s"])
        p1_parsed_map[(rid, direction)] = {"per_arm": per_arm, "winner": winner_arm, "perm": perm}

    # Self-consistency on 6 reversed prompts
    cons_winner = 0
    cons_pw_ok = cons_pw_tot = 0
    for rid in sorted(consistency_ids):
        f_d = p1_parsed_map.get((rid, "fwd"))
        r_d = p1_parsed_map.get((rid, "rev"))
        if f_d and r_d:
            if f_d["winner"] == r_d["winner"]:
                cons_winner += 1
            for i in range(4):
                for j in range(i + 1, 4):
                    a1, a2 = arm_keys[i], arm_keys[j]
                    d1 = f_d["per_arm"][a1]["s"] - f_d["per_arm"][a2]["s"]
                    d2 = r_d["per_arm"][a1]["s"] - r_d["per_arm"][a2]["s"]
                    if abs(d1) >= 0.5 and abs(d2) >= 0.5:
                        cons_pw_tot += 1
                        if (d1 > 0 and d2 > 0) or (d1 < 0 and d2 < 0):
                            cons_pw_ok += 1

    # Primary Part 1 stats (averaging fwd+rev when both exist, else fwd)
    p1_details = []
    for rec in records:
        rid = rec["id"]
        f_d = p1_parsed_map[(rid, "fwd")]
        r_d = p1_parsed_map.get((rid, "rev"))
        scores_eff = {}
        for ak in arm_keys:
            s = f_d["per_arm"][ak]["s"]
            if r_d:
                s = 0.5 * (s + r_d["per_arm"][ak]["s"])
            scores_eff[ak] = round(s, 2)
            arm_scores[ak].append(s)
        ranked = sorted(arm_keys, key=lambda k: (-scores_eff[k], 0 if k == f_d["winner"] else 1))
        win_ak = ranked[0]
        arm_wins[win_ak] += 1
        arm_top2[ranked[0]] += 1
        arm_top2[ranked[1]] += 1

        # Record cab performance by genre
        for ak in arm_keys:
            cabs = rec["arms"][ak]["cabs"] or ["(NoCab)"]
            for cnm in set(cabs):
                cab_scores_by_genre[rec["genre"]][cnm].append(scores_eff[ak])
                cab_appear_by_genre[rec["genre"]][cnm] += 1
                if ak == win_ak:
                    cab_wins_by_genre[rec["genre"]][cnm] += 1

        p1_details.append({
            "id": rid, "genre": rec["genre"], "prompt": rec["prompt"],
            "winner": win_ak, "win_score": scores_eff[win_ak], "v12_score": scores_eff["v12_full121"],
            "margin_over_v12": round(scores_eff[win_ak] - scores_eff["v12_full121"], 2),
            "arms": {
                ak: {
                    "score": scores_eff[ak],
                    "tag": f_d["per_arm"][ak]["tag"],
                    "bug": f_d["per_arm"][ak]["bug"],
                    "cabs": rec["arms"][ak]["cabs"],
                    "amps": rec["arms"][ak]["amps"],
                    "dsl": rec["arms"][ak]["dsl"].replace("\n", " -> "),
                }
                for ak in arm_keys
            },
        })

    # Part 2 Controlled Pure-Cab Arena stats (bidirectional mean!)
    p2_by_id = defaultdict(dict)
    for cid, direction, perm, res in p2_results:
        if not res["ok"]:
            continue
        n_calls += 1
        total_in += int(res["usage"].get("input_tokens", 0))
        total_out += int(res["usage"].get("output_tokens", 0))
        parsed = res["parsed"] or {}
        per_cab = {}
        for pos, cnm in enumerate(perm, 1):
            c = parsed.get(f"c{pos}") or {}
            per_cab[cnm] = {"s": float(c.get("s", 7.0)), "tag": str(c.get("tag", "")), "bug": str(c.get("bug", ""))}
        p2_by_id[cid][direction] = per_cab

    p2_summary = []
    for ct in PURE_CAB_TESTS:
        cid = ct["id"]
        fd = p2_by_id[cid].get("fwd", {})
        rd = p2_by_id[cid].get("rev", {})
        cab_rows = []
        for cnm in ct["cabs"]:
            sf = fd.get(cnm, {}).get("s", 7.0)
            sr_ = rd.get(cnm, {}).get("s", 7.0)
            cab_rows.append({
                "cab": cnm,
                "mean_s": round(0.5 * (sf + sr_), 2),
                "fwd_s": sf,
                "rev_s": sr_,
                "tag": fd.get(cnm, {}).get("tag", ""),
                "bug": fd.get(cnm, {}).get("bug", ""),
            })
        cab_rows.sort(key=lambda x: -x["mean_s"])
        p2_summary.append({"id": cid, "prompt": ct["prompt"], "ranking": cab_rows})

    report = {
        "elapsed_s": round(time.time() - t0, 1),
        "total_astra_calls": n_calls,
        "avg_in_tokens_per_call": round(total_in / max(1, n_calls), 1),
        "avg_out_tokens_per_call": round(total_out / max(1, n_calls), 1),
        "avg_out_tokens_per_candidate": round(total_out / max(1, n_calls * 4), 1),
        "part1_consistency": {
            "exact_winner_match": f"{cons_winner}/6",
            "pairwise_agree": f"{cons_pw_ok}/{cons_pw_tot} ({100.0*cons_pw_ok/max(1,cons_pw_tot):.1f}%)",
        },
        "part1_arm_summary": {
            ak: {
                "mean_score": round(float(np.mean(arm_scores[ak])), 2),
                "wins": int(arm_wins[ak]),
                "top2": int(arm_top2[ak]),
            }
            for ak in arm_keys
        },
        "part1_best_of_4_mean": round(float(np.mean([d["win_score"] for d in p1_details])), 2),
        "part1_v12_mean": round(float(np.mean(arm_scores["v12_full121"])), 2),
        "part1_cab_by_genre": {
            g: {
                c: {
                    "n": int(cab_appear_by_genre[g][c]),
                    "wins": int(cab_wins_by_genre[g][c]),
                    "mean_s": round(float(np.mean(sc)), 2),
                }
                for c, sc in sorted(mp.items(), key=lambda kv: -float(np.mean(kv[1])))
            }
            for g, mp in cab_scores_by_genre.items()
        },
        "part2_controlled_pure_cab": p2_summary,
        "part1_details": p1_details,
    }
    out_p = OUT_DIR / "blind_ear_tournament_20_report.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n================ PART 1: 20-PROMPT BLIND-EAR TOURNAMENT SUMMARY ================")
    print(f"Elapsed: {report['elapsed_s']}s | Calls: {n_calls} | Avg Out Toks/Candidate: {report['avg_out_tokens_per_candidate']}")
    print(f"Reverse-Order Consistency: winner={report['part1_consistency']['exact_winner_match']} | pairwise={report['part1_consistency']['pairwise_agree']}")
    for ak in arm_keys:
        s = report["part1_arm_summary"][ak]
        print(f"  {ak:14s}: mean={s['mean_score']:.2f} | wins={s['wins']:2d}/20 | top2={s['top2']:2d}/20")
    print(f"  --> Best-of-4 Acoustic Winner Mean = {report['part1_best_of_4_mean']:.2f} vs V12 alone = {report['part1_v12_mean']:.2f} (+{report['part1_best_of_4_mean']-report['part1_v12_mean']:.2f})")

    print("\n================ PART 1: EMERGENT CAB SCORES BY GENRE (BLIND EAR) ================")
    for g, mp in report["part1_cab_by_genre"].items():
        items = ", ".join(f"{c}: {v['mean_s']:.2f} (n={v['n']},w={v['wins']})" for c, v in mp.items())
        print(f"  [{g:12s}] {items}")

    print("\n================ PART 2: CONTROLLED PURE-CAB BLIND-EAR ARENA (LR+RL MEAN) ================")
    for row in p2_summary:
        rk = " > ".join(f"{x['cab']}({x['mean_s']:.2f}[{x['fwd_s']}/{x['rev_s']}])" for x in row["ranking"])
        print(f"  [{row['id']:16s}] {rk}")

    print("\n================ KEY CASE HIGHLIGHTS ================")
    for d in p1_details:
        if d["id"] in ("m01", "m02", "c01", "c02", "f01", "b01"):
            w = d["winner"]
            print(f"  [{d['id']}] {d['prompt']}")
            print(f"    WIN ({w:12s} {d['arms'][w]['score']:.2f}): {d['arms'][w]['dsl']} | {d['arms'][w]['tag']}")
            print(f"    V12 ({'v12_full121':12s} {d['arms']['v12_full121']['score']:.2f}): {d['arms']['v12_full121']['dsl']} | bug:{d['arms']['v12_full121']['bug']}")


if __name__ == "__main__":
    main()
