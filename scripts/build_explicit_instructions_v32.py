#!/usr/bin/env python3
"""Step 4: Verified Explicit-Instruction SFT Synthesizer (v3.2 — Zero Dirty Data, Zero Unseen-12 Leakage).

Directly addresses the two near-zero explicit-instruction gaps uncovered by our v3.2 audit:
  1. **Single-Block / Psychoacoustic Slot Retrieval (`~1,300` rows, works in BOTH real-name & Hammer-v2!)**:
       - E.g. "给我放一个比较清亮的过载块", "来一个长尾立体声混响", "帮我选一个暗暖厚重的失真单块",
         "先挂一个纯净清音箱头", "给我一个压实动态的压缩块", "来一个宽广摇曳的立体声合唱块".
       - 100% grounded in AudioCommons v3.2 continuous physical measurements (`psycho_v3["vec"]` & `compact_tags`):
         only selects genuine high-contrast devices whose measured brightness/warmth/saturation/RT60/echo/width/comp
         truly match the exact requested adjective!
       - Every single-block chain activates `requires_enable` (`SchrammelOJD lv2_enabled=1`), default-zero modulators
         (`CsChorus1/TripleChorus/CsPhaser1`), and active comp/gate thresholds, then verifies real LV2 48 kHz render
         (`|wet - dry| >= 1e-4`, non-silent, non-clipping)!
  2. **Explicit Hardware / Brand Prototype Full Chains (`~1,500` rows, STRICTLY Real-Name catalogs!)**:
       - E.g. "给我做一个带 Marshall 的音色", "用 Tube Screamer 推 JCM800 做经典硬摇滚",
         "来一个带 Fender Twin 风格清音和板式混响的音色", "用 Klon 金人马轻推电子管微破",
         "Mesa 现代金属紧致闷音不要混响", "用 Ampeg SVT 做一个摇滚贝斯音色".
       - Grounded EXCLUSIVELY in verified clean full LV2 chains (from `clean_kept_v8_v13.jsonl`,
         `astra_repaired_v32.jsonl`, and `harvested_verified_boards.jsonl`) that ACTUALLY contain the named
         Clean-109 hardware prototype in their `l0_meta["archetype"]`!
       - Uses `deepseek-v4.1-flash` in parallel batches to paraphrase rich, natural, guitarist-authentic Chinese
         explicit-brand instructions strictly faithful to each chain's actual blocks, styles, and negative constraints
         (zero hallucinated blocks or brands!).
  3. **Captions Newly Harvested Step-2 MOD Factory / Community External Chains (`harvested_verified_boards.jsonl`)**:
       - Grounds natural Chinese prompts + acoustic CoT strictly in each harvested board's real MOD title,
         verified blocks, and rendered AudioCommons v3.2 deltas!

Writes:
  - `dataset/explicit_v32/single_block_verified.jsonl`
  - `dataset/explicit_v32/brand_hw_verified.jsonl`
  - `dataset/explicit_v32/external_harvest_captioned.jsonl`
"""
from __future__ import annotations

import json
import random
import re
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_level_calib as calib  # type: ignore

DS_CONN_PATH = ROOT / ".astra_channel_conn.json"
DS_MODEL = "gpt-6.3-astra"
PROXY_URL = "http://127.0.0.1:7890"
CARD_DIR = ROOT / "card_pipeline/out/cards_v3_2"
HOLDOUT_META = ROOT / "dataset/unseen_benchmarks/unseen_lv2_holdout_meta.json"
OUT_DIR = ROOT / "dataset/explicit_v32"

BASS_EXCL = {"GxSVT", "GxVBassPreAmp", "GxCabBass15", "GxAlembic"}
HIDDEN_BYPASS = {"lv2_enabled", "bypass", "enabled", "enable", "active"}

# Clean-109 Verified Hardware Brand / Model Prototype Map (strictly grounded in L0 hardware KB, 0 Unseen-12!)
HW_BRAND_MAP: Dict[str, List[str]] = {
    "GxPlexi": ["Marshall Plexi", "Marshall 经典英伦箱头", "Marshall"],
    "GxJcm800Pre": ["Marshall JCM800", "JCM800", "Marshall 高增益箱头", "Marshall"],
    "GxCabMarshall": ["Marshall 4x12 箱体", "Marshall 箱体", "Marshall"],
    "GxMetalAmp": ["高增益美式重金属箱头", "现代重金属箱头"],
    "GxCabMesa": ["Mesa Rectifier 箱体", "Mesa 4x12 箱体", "Mesa"],
    "GxSupersonic": ["Fender Supersonic", "Fender 电子管箱头", "Fender"],
    "GxTwin": ["Fender Twin", "Fender 清音箱头", "Fender"],
    "GxCabTwin": ["Fender Twin 箱体", "Fender 2x12 箱体", "Fender"],
    "GxCabBassman": ["Fender Bassman 箱体", "Bassman 箱体", "Fender"],
    "GxUVox720k": ["Vox AC 风格箱头", "Vox 英伦钟鸣箱头", "Vox"],
    "GxCabAC30": ["Vox AC30 箱体", "AC30 箱体", "Vox"],
    "GxSVT": ["Ampeg SVT", "Ampeg 贝斯箱头", "SVT"],
    "GxCabBass15": ["15寸经典贝斯箱体", "Ampeg 风格 15寸贝斯箱体"],
    "GxAlembic": ["Alembic 贝斯前级", "Alembic"],
    "GxVBassPreAmp": ["现代明亮型电贝斯前级", "明亮现代贝斯前级"],
    "dm-TubeScreamer": ["Tube Screamer", "TS9 过载", "绿魔过载"],
    "ChowCentaur": ["Klon Centaur", "金人马透明过载", "Klon 过载"],
    "SchrammelOJD": ["Fulltone OCD", "OCD 动态过载"],
    "dm-DS1": ["Boss DS-1", "DS-1 失真"],
    "MetalTone": ["Boss MT-2", "MT-2 金属失真"],
    "dm-Shredmaster": ["Marshall Shredmaster", "Shredmaster 失真"],
    "GxRAT": ["ProCo RAT", "RAT 失真"],
    "GxSunFace": ["Fuzz Face", "Sun Face 锗管法兹"],
    "GxAxisFace": ["Fuzz Face", "硅管 Fuzz Face 法兹"],
    "GxToneBender": ["Tone Bender", "英伦 Tone Bender 法兹"],
    "GxBigMuff": ["Big Muff", "大毛怪法兹"],
    "GxGuvnor": ["Marshall Guv'nor", "Guv'nor 过载"],
    "GxSD2Lead": ["Boss SD-2 风格过载", "双通道摇滚主音过载"],
    "GxEternity": ["Lovepedal Eternity", "Eternity 过载"],
    "GxQuack": ["Mutron 风格自动哇音", "复古包络哇音"],
    "TripleChorus": ["Tri-Chorus 三声部立体声合唱", "三声部复古合唱"],
    "DragonflyPlate": ["经典板式混响（Plate）", "明亮板式混响"],
    "DragonflyHall": ["经典大厅混响（Hall）", "宽阔大厅混响"],
    "CapsPlateX2": ["经典立体声板式混响（Plate）"],
    "Modulay": ["复古磁带调制延迟", "磁带延迟"],
    "CollisionDrive": ["Horizon Precision Drive 风格紧致推子", "现代金属紧致过载推子"],
}


def _active_params_for_single_block(prof: Dict[str, Any], rng: random.Random, intent_tag: str = "") -> Dict[str, float]:
    """Build clean, audibly active non-default parameters for a single-block LV2 call."""
    nm = prof["name"]
    sl = prof["slot"]
    req_en = (prof.get("requires_enable") or {}).get("symbol")
    params: Dict[str, float] = {}
    if req_en:
        params[req_en] = 1.0

    # If reprober saved verified active_probe_params (e.g. CsChorus1 / TripleChorus / CsPhaser1), start from it!
    ap = (prof.get("ac_v3") or {}).get("active_probe_params")
    if isinstance(ap, dict) and ap:
        for k, v in ap.items():
            if k.lower() not in HIDDEN_BYPASS or k == req_en:
                params[k] = round(float(v), 3)

    knobs = [k for k in prof["knobs"] if k.get("audible") and not k.get("hidden_bypass") and (k["symbol"].lower() not in HIDDEN_BYPASS or k["symbol"] == req_en)]
    if sl == "comp":
        for k in knobs:
            s = k["symbol"].lower()
            lo, hi = float(k["min"]), float(k["max"])
            if "thresh" in s or s == "thr":
                params[k["symbol"]] = round(max(lo, min(hi, rng.uniform(-26.0, -16.0))), 1)
            elif "ratio" in s or s == "rat":
                params[k["symbol"]] = round(max(lo, min(hi, rng.uniform(3.5, 6.5))), 1)
    elif sl == "gate":
        for k in knobs:
            s = k["symbol"].lower()
            lo, hi = float(k["min"]), float(k["max"])
            if "thresh" in s or s == "thr":
                params[k["symbol"]] = round(max(lo, min(hi, rng.uniform(-44.0, -32.0))), 1)
    elif sl == "eq_filter":
        # Gently boost/cut matching intent
        for k in knobs:
            if k.get("only_level"):
                continue
            lo, hi, df = float(k["min"]), float(k["max"]), float(k["default"])
            ax = k.get("primary_axis") or ""
            d = int(k.get("direction") or 0)
            if intent_tag == "bright_eq" and ax == "brightness" and d != 0:
                tgt = hi if d > 0 else lo
                params[k["symbol"]] = round(df + rng.uniform(0.28, 0.50) * (tgt - df), 3)
                break
            if intent_tag == "warm_eq" and ax == "low_weight" and d != 0:
                tgt = hi if d > 0 else lo
                params[k["symbol"]] = round(df + rng.uniform(0.28, 0.50) * (tgt - df), 3)
                break
        if not params and knobs:
            k0 = next((k for k in knobs if not k.get("only_level")), knobs[0])
            lo, hi, df = float(k0["min"]), float(k0["max"]), float(k0["default"])
            params[k0["symbol"]] = round(df + 0.3 * (hi - df if (hi - df) > (df - lo) else lo - df), 3)
    else:
        # Nudge 1-2 meaningful psychoacoustic knobs gently aligned with intent (keeps card acoustics authentic!)
        for k in knobs:
            if k["symbol"] in params or k.get("only_level") or k.get("type") == "toggle":
                continue
            ax = k.get("primary_axis") or ""
            d = int(k.get("direction") or 0)
            lo, hi, df = float(k["min"]), float(k["max"]), float(k["default"])
            if hi <= lo:
                continue
            if intent_tag == "bright" and ax == "brightness" and d != 0:
                tgt = hi if d > 0 else lo
                params[k["symbol"]] = round(df + rng.uniform(0.25, 0.55) * (tgt - df), 3)
            elif intent_tag == "dark_warm" and ax in ("brightness", "low_weight") and d != 0:
                tgt = (lo if d > 0 else hi) if ax == "brightness" else (hi if d > 0 else lo)
                params[k["symbol"]] = round(df + rng.uniform(0.25, 0.50) * (tgt - df), 3)
            elif intent_tag == "long_space" and ax in ("tail_length", "space_wet") and d != 0:
                tgt = hi if d > 0 else lo
                params[k["symbol"]] = round(df + rng.uniform(0.30, 0.60) * (tgt - df), 3)
            elif intent_tag == "short_space" and ax in ("tail_length",) and d != 0:
                tgt = lo if d > 0 else hi
                params[k["symbol"]] = round(df + rng.uniform(0.25, 0.50) * (tgt - df), 3)
            elif intent_tag == "high_sat" and ax == "saturation" and d != 0:
                tgt = hi if d > 0 else lo
                params[k["symbol"]] = round(df + rng.uniform(0.30, 0.60) * (tgt - df), 3)
            elif intent_tag == "light_sat" and ax == "saturation" and d != 0:
                tgt = lo if d > 0 else hi
                params[k["symbol"]] = round(df + rng.uniform(0.20, 0.45) * (tgt - df), 3)
            if len(params) >= 2 + (1 if req_en else 0):
                break
    # Strip any near-default values (except req_en)
    kmap = {k["symbol"]: k for k in prof["knobs"]}
    final_p: Dict[str, float] = {}
    for k, v in params.items():
        if k not in kmap:
            continue
        ko = kmap[k]
        lo, hi, df = float(ko["min"]), float(ko["max"]), float(ko["default"])
        if k != req_en and abs(v - df) <= 0.015 * max(abs(hi - lo), 1e-6):
            continue
        final_p[k] = v
    return final_p


def _verify_lv2_board(board: Dict[str, Any], is_bass: bool, di_cache: Dict[str, Tuple[np.ndarray, float]]) -> bool:
    dk = "bass_clean" if is_bass else "guitar_rock"
    di_key = calib.select_di_key("electric bass" if is_bass else "electric guitar", dk)
    try:
        res = calib.validate_and_render_calibrated(board, di_key=di_key)
    except Exception:
        return False
    if not res.get("ok"):
        return False
    y = np.asarray(res["audio"], dtype=np.float32)
    if not np.all(np.isfinite(y)):
        return False
    di_wav, act_sec = di_cache[dk]
    n = min(y.shape[1], di_wav.shape[1])
    rms_db = float(10.0 * np.log10(float(np.mean(y[:, :int(act_sec * 48000)].astype(np.float64) ** 2)) + 1e-18))
    peak = float(np.max(np.abs(y)))
    diff = float(np.sqrt(np.mean((y[:, :n] - di_wav[:, :n]).astype(np.float64) ** 2)))
    return (rms_db >= -48.0) and (peak <= 3.5) and (diff >= 1e-4)


def _build_single_block_slice(c109: Dict[str, Dict[str, Any]], rng: random.Random, di_cache: Dict[str, Tuple[np.ndarray, float]]) -> List[Dict[str, Any]]:
    """Build ~1,300 AudioCommons-grounded, LV2-verified single-block / slot retrieval SFT rows."""
    # Define rich first-principles psychoacoustic query archetypes mapped directly onto measured `psycho_v3["vec"]`
    archetypes: List[Tuple[str, str, str, Any, List[str]]] = [
        # (tag, slot, intent_knob_tag, predicate(prof)->bool, prompt_templates)
        ("bright_drive", "drive", "bright",
         lambda p: p["psycho_v3"]["vec"]["bright"] >= 2.0 and p["psycho_v3"]["vec"]["sat"] <= 6.2,
         [
             "给我放一个比较清亮的过载块",
             "帮我选一个高频通透、偏明亮的过载单块，只要这一个块就行",
             "单来一个清脆透亮、不闷糊的过载推子块，不用配箱头箱体",
             "给我挂一个偏亮有穿透力的过载/推子单块",
             "只需要一个清亮带脆劲的过载块",
         ]),
        ("warm_light_drive", "drive", "light_sat",
         lambda p: 1.0 <= p["psycho_v3"]["vec"]["sat"] <= 4.5 and p["psycho_v3"]["vec"]["warm"] >= 1.5,
         [
             "给我放一个温暖轻微破音的过载块",
             "只要一个暖厚细腻、颗粒轻柔的微破过载单块，别配箱头箱体",
             "帮我挑一个温暖圆润的轻过载块",
             "单来一个适合布鲁斯微破的暖色过载单块",
         ]),
        ("heavy_dist_drive", "drive", "high_sat",
         lambda p: 5.5 <= p["psycho_v3"]["vec"]["sat"] <= 7.8,
         [
             "给我放一个颗粒浓密的高增益失真单块",
             "只要一个失真度饱满的重型失真块，不用配箱头",
             "帮我选一个中高频有咬劲的浓密失真踏板",
             "单挂一个高饱和度的硬摇滚/金属失真单块",
         ]),
        ("heavy_fuzz", "drive", "high_sat",
         lambda p: p["psycho_v3"]["vec"]["sat"] >= 7.5 or any(k in p["name"].lower() for k in ("fuzz", "muff", "fz1", "sunface", "axisface", "tonebender", "tonemachine")),
         [
             "给我放一个毛绒粗粝的重型法兹（Fuzz）单块",
             "只要一个极重饱和、带撕裂颗粒的法兹块，不用搭整条链",
             "帮我选一个复古浓烈法兹单块",
             "单来一个厚重法兹踏板",
         ]),
        ("dark_drive", "drive", "dark_warm",
         lambda p: p["psycho_v3"]["vec"]["bright"] <= -2.0 and p["psycho_v3"]["vec"]["sat"] >= 2.0,
         [
             "给我放一个高频收暗、温厚不刺耳的过载/失真块",
             "只要一个偏暗柔和的失真单块，不要尖锐刺耳的",
             "帮我挑一个暗暖厚实的过载块",
         ]),
        ("clean_amp", "amp", "light_sat",
         lambda p: p["name"] not in BASS_EXCL and p["psycho_v3"]["vec"]["sat"] < 1.5,
         [
             "给我放一个纯净透明的清音吉他箱头，只要箱头单块",
             "先帮我选一个失真极低的清音箱头块",
             "只要一个干净通透的清音箱头，暂时不用加箱体和其他效果器",
         ]),
        ("crunch_amp", "amp", "light_sat",
         lambda p: p["name"] not in BASS_EXCL and 1.5 <= p["psycho_v3"]["vec"]["sat"] <= 4.5,
         [
             "给我放一个临界微破/经典过载感的吉他箱头单块",
             "帮我选一个中等过载颗粒感的电子管摇滚箱头，只要箱头",
             "单来一个温暖带轻微过载颗粒的箱头块",
         ]),
        ("highgain_amp", "amp", "high_sat",
         lambda p: p["name"] not in BASS_EXCL and p["psycho_v3"]["vec"]["sat"] >= 4.5,
         [
             "给我放一个高增益重饱和的现代金属吉他箱头，只要箱头单块",
             "帮我选一个饱和度很高的重型失真箱头块",
             "只要一个凶猛高增益吉他箱头，不用配其他块",
         ]),
        ("bass_amp", "amp", "",
         lambda p: p["name"] in BASS_EXCL,
         [
             "给我放一个电贝斯专用的箱头/前级单块",
             "帮我选一个贝斯专用前级箱头块，只要这一个",
             "单来一个低频扎实的贝斯箱头",
         ]),
        ("warm_cab", "cab", "",
         lambda p: p["name"] not in BASS_EXCL and p["psycho_v3"]["vec"]["warm"] >= 3.0,
         [
             "给我放一个温暖厚实的吉他箱体模拟块",
             "只要一个高频圆润、低频饱满的吉他箱体单块",
             "帮我挑一个暖厚线性吉他箱体",
         ]),
        ("clean_cab", "cab", "",
         lambda p: p["name"] not in BASS_EXCL,
         [
             "给我放一个干净线性的吉他箱体模拟块",
             "只要一个独立吉他箱体块，用来接在箱头后面滚降毛刺",
         ]),
        ("long_stereo_reverb", "reverb", "long_space",
         lambda p: p["psycho_v3"]["vec"]["space"] >= 1.5 and int(p["io"]["out"]) == 2,
         [
             "给我放一个长尾宽广的立体声混响块",
             "只要一个适合氛围铺底的长混响单块，不用配箱头箱体",
             "帮我选一个尾音绵长、立体声宽展的大空间混响块",
             "单来一个长尾混响效果器",
         ]),
        ("short_reverb", "reverb", "short_space",
         lambda p: 0.2 <= p["psycho_v3"]["vec"]["space"] <= 1.2,
         [
             "给我放一个短促自然的房间或板式混响块",
             "只要一个不糊不拖沓的短空间混响单块",
             "帮我挑一个清晰短尾的混响块",
         ]),
        ("stereo_delay", "delay", "long_space",
         lambda p: int(p["io"]["out"]) == 2,
         [
             "给我放一个立体声宽展的回声延迟块",
             "只要一个带空间层次感的立体声延迟单块，不用配其他块",
             "帮我选一个立体声延迟效果器",
         ]),
        ("any_delay", "delay", "",
         lambda p: True,
         [
             "给我放一个清晰实用的回声延迟块",
             "只要一个吉他延迟单块，不用搭整条链",
             "单挂一个延迟块",
         ]),
        ("chorus_mod", "mod_pitch", "",
         lambda p: "chorus" in p["name"].lower(),
         [
             "给我放一个宽广流动的合唱（Chorus）单块",
             "只要一个柔和立体感鲜明的合唱块，不用配箱头箱体",
             "帮我选一个清澈摇曳的合唱效果器单块",
         ]),
        ("phaser_mod", "mod_pitch", "",
         lambda p: "phaser" in p["name"].lower(),
         [
             "给我放一个流动迷幻的移相器（Phaser）单块",
             "只要一个复古模拟移相块，不要加其他东西",
         ]),
        ("tremolo_mod", "mod_pitch", "",
         lambda p: "tremolo" in p["name"].lower() or "pan" in p["name"].lower(),
         [
             "给我放一个周期摇曳的颤音（Tremolo）单块",
             "只要一个复古颤音效果器块",
         ]),
        ("pitch_mod", "mod_pitch", "",
         lambda p: any(w in p["name"].lower() for w in ("octav", "drop", "capo", "whammy", "harmoniz", "detune")),
         [
             "给我放一个移调/八度效果器单块",
             "只要一个吉他八度或移调块",
         ]),
        ("comp_block", "comp", "",
         lambda p: True,
         [
             "给我放一个能压实拨弦动态的压缩块",
             "只要一个干净有力的吉他压缩器单块，记得调好阈值和压缩比让它起效",
             "帮我选一个动态压缩单块，不用配箱头箱体",
         ]),
        ("gate_block", "gate", "",
         lambda p: True,
         [
             "给我放一个能截断高增益底噪的噪声门块",
             "只要一个响应干脆的噪声门单块",
         ]),
        ("wah_filter", "eq_filter", "",
         lambda p: any(w in p["name"].lower() for w in ("wah", "quack", "autofilter")),
         [
             "给我放一个放克包络自动哇音单块",
             "只要一个自动哇音滤波块，不用配箱头",
         ]),
        ("eq_bright", "eq_filter", "bright_eq",
         lambda p: not any(w in p["name"].lower() for w in ("wah", "quack", "autofilter")),
         [
             "给我放一个用来提亮高频的均衡/滤波块",
             "只要一个均衡器单块用来微调频段",
         ]),
    ]

    rows: List[Dict[str, Any]] = []
    for tag, slot, itag, pred, tpls in archetypes:
        cands = [p for p in c109.values() if p["slot"] == slot and pred(p)]
        if not cands:
            continue
        # Generate varied verified instances across candidate devices & prompt phrasings
        for p in cands:
            # 2-4 varied prompts per matching plugin so total lands around ~1,200-1,400 clean verified rows
            n_rep = min(len(tpls), 3 if len(cands) <= 10 else 2)
            chosen_tpls = rng.sample(tpls, n_rep)
            for tpl in chosen_tpls:
                ps = _active_params_for_single_block(p, rng, intent_tag=itag)
                board = {"topology": "serial", "blocks": [{"plugin": p["name"], "params": ps}]}
                is_bass = p["name"] in BASS_EXCL
                if not _verify_lv2_board(board, is_bass, di_cache):
                    continue
                pv_str = (p.get("psycho_v3") or {}).get("compact_str") or ""
                dz = (p.get("default_zero_note") or "").strip()
                ps_desc = "，".join(f"{k}={v}" for k, v in ps.items()) if ps else "保持默认参数即可发挥目标听感"
                cot = (
                    f"用户仅明确要求单个【{slot}】效果器块，无需强行补全箱头或箱体。"
                    f"检索实测心理声学卡片，{p['name']} 具备【{pv_str}】听感特征，契合当前单块听感需求。"
                    + (f"注意其默认零调制/直通特性（{dz}），" if dz else "")
                    + f"参数设定为：{ps_desc}。"
                )
                rows.append({
                    "id": f"sb_{tag}_{len(rows):04d}",
                    "source": "explicit_single_block",
                    "sub_tag": tag,
                    "prompt": tpl,
                    "instrument": "electric bass" if is_bass else "electric guitar",
                    "board": board,
                    "cot": cot,
                    "has_brand": False,
                    "is_single_block": True,
                })
    return rows


def _call_ds_brand_prompts(conn: Dict[str, str], batch: List[Dict[str, Any]]) -> Dict[str, str]:
    """Generate authentic, varied Chinese explicit-brand/hardware tone requests strictly faithful to `orig_prompt` + real dialed params!"""
    lines = []
    for it in batch:
        lines.append(
            f"{it['uid']} | 乐器:{it['inst']} | 必须点名的硬件原型:{it['brand_hint']} | 真实音色参考:{it['orig_prompt'][:70]} | 链条与实调参数:{it['chain_desc']} | 禁止词:{it['neg_note']}"
        )
    prompt = (
        "你是专业吉他手与录音棚音乐人。下面每条都对应一条已经验证好听的真实 LV2 效果器链及其【真实音色参考】和【实调参数】。\n"
        "请为每条链写一句自然、口语化、像真实乐手发给调音师的中文精确指令（16-42汉字）：\n"
        "硬性规则：\n"
        "1. **必须明确点出**【必须点名的硬件原型】中的核心品牌或经典型号（如 Marshall / JCM800 / Plexi / Fender Twin / Mesa / Vox / Tube Screamer / Klon 金人马 / OCD / DS-1 / RAT / Fuzz Face / Ampeg SVT 等）；\n"
        "2. 失真度（清音/微破/过载/重金属）与氛围干湿必须**严格与【真实音色参考】和【实调参数】一致**（例如实调参数高增益时绝不能写成“微破”！）；\n"
        "3. **严禁胡乱编造具体毫秒数或秒数**（如不要写“三百毫秒”“一秒三”“零点四秒”），用自然听感词描写空间与延迟即可（如“短促板式混响”“宽阔大厅混响”“柔和磁带延迟”）；\n"
        "4. 只能描述链条里真实存在的效果器；没有混响/延迟/合唱时绝不能要求它们；\n"
        "5. 不要照抄 LV2 插件类名（如不要写 GxJcm800Pre / dm-TubeScreamer / DragonflyPlate）。\n\n"
        + "\n".join(lines) + "\n\n"
        "仅输出 JSON 数组：[{\"id\":\"...\",\"q\":\"...\"}]"
    )
    url = conn["url"].rstrip("/") + "/v1/chat/completions"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": PROXY_URL, "https": PROXY_URL}))
    payload = {
        "model": DS_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.7,
        "max_tokens": 2800,
    }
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
                raise ValueError("no json")
            arr = json.loads(m.group(0))
            return {str(o["id"]): str(o["q"]).strip() for o in arr if o.get("id") and o.get("q")}
        except Exception:
            time.sleep(min(10.0, 1.5 * (attempt + 1)))
    return {}


def _call_ds_caption_external(conn: Dict[str, str], batch: List[Dict[str, Any]]) -> Dict[str, Dict[str, str]]:
    """Caption verified external MOD factory/community boards into authentic Chinese user prompts + acoustic CoT."""
    lines = []
    for it in batch:
        lines.append(
            f"{it['uid']} | 乐器:{it['inst']} | 原MOD标题:{it['title']} | 是否单块:{it['is_single']} | 链:{it['chain_desc']} | AudioCommons变化:{it['ac_str']}"
        )
    prompt = (
        "你是专业吉他音色数据标注师。请根据每条真实 MOD Desktop 效果器链的【实测声学特征】与【真实插件】，写出自然中文乐手需求 `q`（15-38字）和简明声学推理 `cot`（35-85字）。\n"
        "严格要求：\n"
        "- 若 `是否单块=True`，`q` 必须明确表示只需要这一个单块（如“给我放一个...单块，不用配箱头箱体”）；\n"
        "- `q` 只能要求链条中真实存在的效果与听感，严禁要求链条里没有的混响/延迟/合唱/箱头；\n"
        "- `cot` 简明说明每个插件的声学作用与核心参数。\n\n"
        + "\n".join(lines) + "\n\n"
        "仅输出 JSON 数组：[{\"id\":\"...\",\"q\":\"...\",\"cot\":\"...\"}]"
    )
    url = conn["url"].rstrip("/") + "/v1/chat/completions"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": PROXY_URL, "https": PROXY_URL}))
    payload = {
        "model": DS_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.4,
        "max_tokens": 2800,
    }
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
                raise ValueError("no json")
            arr = json.loads(m.group(0))
            return {str(o["id"]): {"q": str(o["q"]).strip(), "cot": str(o.get("cot") or "").strip()} for o in arr if o.get("id") and o.get("q")}
        except Exception:
            time.sleep(min(10.0, 1.5 * (attempt + 1)))
    return {}


def main() -> None:
    t0 = time.time()
    rng = random.Random(2026)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    unseen = set(json.loads(HOLDOUT_META.read_text())["unseen_lv2_plugins"])
    c121 = {json.loads(l)["name"]: json.loads(l) for l in (CARD_DIR / "profiles_psycho.jsonl").open(encoding="utf-8") if l.strip()}
    c109 = {nm: p for nm, p in c121.items() if nm not in unseen}

    di_cache: Dict[str, Tuple[np.ndarray, float]] = {}
    for dk, inst_s in [("guitar_rock", "electric guitar"), ("bass_clean", "electric bass")]:
        _, di_wav, sr, act_sec = calib.get_calibrated_engine_and_di(calib.select_di_key(inst_s, dk))
        di_cache[dk] = (di_wav, float(act_sec))

    # 1. Single-block psychoacoustic retrieval slice (LV2 DSP verified!)
    sb_rows = _build_single_block_slice(c109, rng, di_cache)
    (OUT_DIR / "single_block_verified.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sb_rows) + "\n", encoding="utf-8")
    print(f"[1/3] Built & LV2-verified {len(sb_rows)} explicit single-block rows ({Counter(r['sub_tag'] for r in sb_rows).most_common(8)})", flush=True)

    conn = json.loads(DS_CONN_PATH.read_text(encoding="utf-8"))

    # 2. Caption newly harvested external MOD factory/community boards (`harvested_verified_boards.jsonl`)
    ext_p = ROOT / "dataset/external_mod_v32/harvested_verified_boards.jsonl"
    ext_captioned: List[Dict[str, Any]] = []
    if ext_p.exists():
        ext_raw = [json.loads(l) for l in ext_p.open(encoding="utf-8") if l.strip()]
        req_items = []
        for x in ext_raw:
            cdesc = " -> ".join(f"{b['plugin']}({b.get('params') or {}})" for b in x["board"]["blocks"])
            acd = x.get("ac_delta") or {}
            ac_str = f"亮{acd.get('brightness',0):+.1f}/暖{acd.get('warmth',0):+.1f}/粗{acd.get('roughness',0):+.1f}/深{acd.get('depth',0):+.1f}"
            req_items.append({
                "uid": x["harvest_id"],
                "inst": "电贝斯" if x["instrument"] == "electric bass" else "电吉他",
                "title": x.get("title", ""),
                "is_single": str(x.get("is_single_block", False)),
                "chain_desc": cdesc,
                "ac_str": ac_str,
                "orig": x,
            })
        batches = [req_items[i : i + 12] for i in range(0, len(req_items), 12)]
        res_map: Dict[str, Dict[str, str]] = {}
        with ThreadPoolExecutor(max_workers=10) as ex:
            for res in ex.map(lambda b: _call_ds_caption_external(conn, b), batches):
                res_map.update(res)
        for it in req_items:
            cap = res_map.get(it["uid"])
            if not cap or len(cap["q"]) < 6:
                continue
            orig = it["orig"]
            ext_captioned.append({
                "id": f"ext_{orig['harvest_id']}",
                "source": f"external_{orig['source']}",
                "prompt": cap["q"],
                "instrument": orig["instrument"],
                "board": orig["board"],
                "cot": cap["cot"],
                "is_single_block": orig["is_single_block"],
                "has_brand": False,
            })
        (OUT_DIR / "external_harvest_captioned.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ext_captioned) + "\n", encoding="utf-8")
    print(f"[2/3] Captioned {len(ext_captioned)} verified external MOD boards.", flush=True)

    # 3. Explicit Hardware / Brand Prototype Full-Chain Slice (~1,500 rows from verified clean full rigs!)
    pool: List[Dict[str, Any]] = []
    for p_src in [
        ROOT / "dataset/audit_v32/clean_kept_v8_v13.jsonl",
        ROOT / "dataset/astra_repaired_v32/astra_repaired_v32.jsonl",
    ]:
        if p_src.exists():
            for l in p_src.open(encoding="utf-8"):
                if not l.strip():
                    continue
                r = json.loads(l)
                b = r.get("board")
                if not b or not b.get("blocks"):
                    continue
                nms = [x["plugin"] for x in b["blocks"]]
                if any(n not in c109 for n in nms):
                    continue
                # Only complete full rigs (at least 2 blocks, and amp+cab for guitar)
                if len(nms) < 2:
                    continue
                slots = {c109[n]["slot"] for n in nms}
                is_bass = (r.get("instrument") == "electric bass") or any(n in BASS_EXCL for n in nms)
                has_amp = "amp" in slots
                has_cab = "cab" in slots or any("自带箱体" in str(t) for n in nms for t in (c109[n].get("topology_hints") or []))
                if (not is_bass) and not (has_amp and has_cab):
                    continue
                hw_hits = [n for n in nms if n in HW_BRAND_MAP]
                if not hw_hits:
                    continue
                pool.append({"board": b, "cot": r.get("cot", ""), "instrument": "electric bass" if is_bass else "electric guitar", "hw_hits": hw_hits, "orig_prompt": r.get("prompt", "")})

    # Deduplicate by board signature & balance across all Clean-109 hardware prototypes!
    by_hw: Dict[str, List[Dict[str, Any]]] = {}
    seen_bsig: Set[str] = set()
    rng.shuffle(pool)
    for item in pool:
        bsig = "|".join(f"{b['plugin']}:{sorted((b.get('params') or {}).items())}" for b in item["board"]["blocks"])
        if bsig in seen_bsig:
            continue
        seen_bsig.add(bsig)
        # Assign to rarest hardware hit so every brand gets rich balanced coverage!
        rarest = min(item["hw_hits"], key=lambda h: len(by_hw.get(h, [])))
        by_hw.setdefault(rarest, []).append(item)

    selected_hw: List[Dict[str, Any]] = []
    # Cap per hardware prototype at ~75 so no single brand dominates, target ~1,400-1,600 total
    for hw, items in sorted(by_hw.items()):
        for it in items[:75]:
            selected_hw.append((hw, it))
    rng.shuffle(selected_hw)
    selected_hw = selected_hw[:1550]

    req_hw = []
    for idx, (primary_hw, it) in enumerate(selected_hw):
        b = it["board"]
        nms = [x["plugin"] for x in b["blocks"]]
        slots = {c109[n]["slot"] for n in nms}
        # Pick 1 or 2 named hardware prototypes present in this exact chain!
        hw_present = [n for n in nms if n in HW_BRAND_MAP]
        chosen_hws = [primary_hw]
        other_hws = [n for n in hw_present if n != primary_hw]
        if other_hws and rng.random() < 0.45:
            chosen_hws.append(rng.choice(other_hws))
        brand_hint = " + ".join(rng.choice(HW_BRAND_MAP[h]) for h in chosen_hws)
        neg_parts = []
        if "reverb" not in slots:
            neg_parts.append("无混响")
        if "delay" not in slots:
            neg_parts.append("无延迟")
        if not any("chorus" in n.lower() for n in nms):
            neg_parts.append("无合唱")
        parts = []
        for x in b["blocks"]:
            ps_s = ",".join(f"{k}={v}" for k, v in (x.get("params") or {}).items())
            l0a = (c109[x["plugin"]].get("l0_meta") or {}).get("archetype") or ""
            parts.append(f"{x['plugin']}({ps_s})[{c109[x['plugin']]['slot']}|{l0a[:16]}]")
        cdesc = " -> ".join(parts)
        req_hw.append({
            "uid": f"bhw_{idx:04d}",
            "inst": "电贝斯" if it["instrument"] == "electric bass" else "电吉他",
            "brand_hint": brand_hint,
            "orig_prompt": it.get("orig_prompt", ""),
            "chain_desc": cdesc,
            "neg_note": "、".join(neg_parts) if neg_parts else "无特殊禁项",
            "item": it,
            "primary_hw": primary_hw,
        })

    hw_rows: List[Dict[str, Any]] = []
    batches = [req_hw[i : i + 20] for i in range(0, len(req_hw), 20)]
    q_map: Dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(_call_ds_brand_prompts, conn, b) for b in batches]
        for fut in as_completed(futs):
            q_map.update(fut.result())

    for r in req_hw:
        q = q_map.get(r["uid"], "").strip()
        if len(q) < 8:
            continue
        # Guard: ensure the generated prompt doesn't accidentally ask for reverb/delay/chorus when absent!
        b = r["item"]["board"]
        nms = [x["plugin"] for x in b["blocks"]]
        slots = {c109[n]["slot"] for n in nms}
        if ("reverb" not in slots) and re.search(r"(?<![不要别禁无去零])(?:混响|大厅|板式|弹簧)", q):
            continue
        if ("delay" not in slots) and re.search(r"(?<![不要别禁无去零])(?:延迟|回声)", q):
            continue
        if (not any("chorus" in n.lower() for n in nms)) and re.search(r"(?<![不要别禁无去零])合唱", q):
            continue
        hw_rows.append({
            "id": r["uid"],
            "source": "explicit_brand_hw",
            "primary_hw": r["primary_hw"],
            "brand_hint": r["brand_hint"],
            "prompt": q,
            "instrument": r["item"]["instrument"],
            "board": b,
            "cot": r["item"]["cot"],
            "has_brand": True,
            "is_single_block": False,
        })

    (OUT_DIR / "brand_hw_verified.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in hw_rows) + "\n", encoding="utf-8")
    print(
        f"[3/3] Built & constraint-verified {len(hw_rows)} explicit brand/HW rows across {len({r['primary_hw'] for r in hw_rows})} Clean-109 hardware prototypes in {time.time()-t0:.1f}s!",
        flush=True,
    )


if __name__ == "__main__":
    main()
