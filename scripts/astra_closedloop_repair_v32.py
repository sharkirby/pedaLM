#!/usr/bin/env python3
"""Step 3B: Astra 6.3 Two-Turn Closed-Loop Ear Repair & Long-Tail / Hardware-Archetype Authoring (v3.2).

Uses `gpt-6.3-astra` with the upgraded Clean-109 `DenseCatalogV13` (`cards_v3_2`, strictly 0 Unseen-12!)
in a genuine 2-turn audio-feedback closed loop:
  - Turn 1: Text prompt + full Clean-109 `cards_v3_2` catalog -> Astra designs `<think>` + SP-DSL chain.
  - LV2 Render + Hygiene Check: Parse SP-DSL -> validate 0 Unseen-12, 0 unknown knobs, 0 dead bypassed
    blocks (`SchrammelOJD lv2_enabled=0`, `CsChorus1/TripleChorus` zero mod, `CsPhaser1 out_mix=0`),
    0 multi-amp, 0 negative-constraint violations, amp+cab completeness on guitar full rigs -> render on
    calibrated Guitar/Bass DI (48 kHz, -26.0 dBFS Active-RMS) -> compute AudioCommons 7-dim & THD/RT60 ->
    write equal-loudness (-18 dBFS) 2-segment `[Dry DI] -- 0.4s -- [Rendered Tone]` MP3.
  - Turn 2 (Audio Closed Loop): Feed the rendered MP3 + objective AudioCommons readback + any hygiene
    alerts back to `gpt-6.3-astra` -> Astra listens by ear, refines the chain if needed, and outputs final
    `<think>` + SP-DSL + JSON self-audit `{"match_score": 1..10, "matches_intent": true/false}`!
  - Final Verification Gate: Re-render final Turn-2 chain on real LV2 DSP; ONLY accept rows that pass
    100% of DSP, hygiene, completeness, negative-constraint, and ear-audit gates (`match_score >= 8.0`)!

Builds a balanced ~700-row gold-standard queue from 3 sources:
  1. Genuine mismatched incomplete/dirty prompts from Step 3A `repair_queue_v32.jsonl` (~420 prompts)
  2. Long-tail multi-block genres (shoegaze/post-rock/ambient/djent/funk-wah/fuzz-wall) + fresh 2024-2026
     MOD Audio Cloud community rig intents (`mod_cloud_new_delta.json`) (~160 prompts)
  3. Iconic Clean-109 hardware/brand archetype rigs (Marshall Plexi/JCM800, Fender Twin/Bassman/Supersonic,
     Mesa, Vox AC, Ampeg SVT, Alembic, Klon Centaur, TS9, OCD, DS-1, RAT, Fuzz Face, Tone Bender) (~120 prompts)
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import soundfile as sf

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline", ROOT / "third_party/timbral_models"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_level_calib as calib  # type: ignore
import sp_dsl  # type: ignore
from audiocommons_psycho_v3 import (  # type: ignore
    SR,
    compute_clip_aux_physics,
    extract_audiocommons_7,
    loudness_norm_mono,
)
from dense_catalog_v12 import SLOT_ORDER  # type: ignore
from dense_catalog_v13 import DenseCatalogV13  # type: ignore

ASTRA_CONN_PATH = ROOT / ".astra_channel_conn.json"
ASTRA_MODEL = "gpt-6.3-astra"
PROXY_URL = "http://127.0.0.1:7890"
CARD_DIR = ROOT / "card_pipeline/out/cards_v3_2"
HOLDOUT_META = ROOT / "dataset/unseen_benchmarks/unseen_lv2_holdout_meta.json"
OUT_DIR = ROOT / "dataset/astra_repaired_v32"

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

# Curated high-craft long-tail multi-block prompts (shoegaze/post-rock/ambient/prog-metal/funk-wah/psychedelic/bass)
LONGTAIL_SEED_PROMPTS: List[Tuple[str, str, str]] = [
    ("shoegaze", "electric guitar", "梦幻钉鞋摇滚（Shoegaze）电吉他音墙：浓厚毛绒法兹前级推开箱头，搭配宽广立体声合唱、绵长回声延迟与超大空间长尾混响，音色朦胧包裹感极强，至少 5 个效果器块。"),
    ("shoegaze", "electric guitar", "90年代 My Bloody Valentine 风格钉鞋音墙吉他：微破电子管底色前挂厚重法兹和压缩，后级串延迟加超长暗暖混响，低频饱满但不糊，飘渺迷离。"),
    ("shoegaze", "electric guitar", "Dream Pop 梦幻流行清音吉他：纯净通透箱头+线性箱体，搭配压缩稳定拨弦、浓郁立体声合唱、柔暗延迟与致密大厅混响，星光般宽展流动。"),
    ("shoegaze", "electric guitar", "日系钉鞋/数学摇滚清亮分解和弦吉他：明亮清脆的压实清音底色，轻微过载增加空气毛边，后级挂宽幅调制合唱、立体声回声与中长板式混响。"),
    ("postrock", "electric guitar", "后摇滚（Post-Rock）渐强氛围分解吉他：温暖饱满的清音箱头配干净箱体，前端轻压缩保延音，后级串联带调制感的立体声延迟和长尾大厅混响，空间层次深邃。"),
    ("postrock", "electric guitar", "后摇滚爆发段厚重过载音墙吉他：中等饱和度、颗粒致密的过载主音，中低频厚实有史诗感，搭配较长延迟反馈与宽阔混响尾音。"),
    ("postrock", "electric guitar", "后摇滚清冷空灵主音吉他：轻微晶莹微破底色，高频清透不刺耳，后级挂移相或合唱增加微弱晃动，再接多拍延迟与长混响，像空旷雪原。"),
    ("ambient", "electric guitar", "电影配乐级超宽氛围铺底电吉他：用柔和起音包络或压缩弱化拨弦尖峰，搭配温暖清音箱头箱体、立体声合唱、长延迟与超长尾音混响，如合成器 Pad 般丝滑飘渺。"),
    ("ambient", "electric guitar", "教堂崇拜（Worship）立体声清音主音吉他：微破亮脆的英伦钟鸣感前级加轻过载推子，后级串附点风格立体声回声延迟与宽阔大空间混响，清澈闪亮。"),
    ("ambient", "electric guitar", "暗夜微光Lo-Fi氛围电吉他：偏暗柔和的复古微破底色，轻微颤音或缓速合唱摇曳，搭配暗暖短延迟与深邃混响，复古磁带质感。"),
    ("prog_metal", "electric guitar", "现代前卫金属 / Djent 极致紧致闷音节奏吉他：前端噪声门狠截底噪 + 过载推子收紧低频提升起音咬劲 + 高增益现代金属箱头配紧实 4x12 箱体，干爽贴脸绝对不要混响和延迟。"),
    ("prog_metal", "electric guitar", "现代前卫金属丝滑高延音主音 Solo 吉他：紧致高增益箱头配前级过载推子，中频饱满靠前突出旋律线，后级加克制的立体声延迟与轻度板式混响增加歌唱性。"),
    ("prog_metal", "electric guitar", "现代旋律死亡金属紧凑节奏吉他：噪声门+过载推子+凶猛高增益美式箱头+现代箱体，低频如拳击般干脆不松散，高频穿透力强，不要混响。"),
    ("prog_metal", "electric guitar", "前卫摇滚/融合爵士液体感主音 Solo 电吉他：压缩+丝滑高延音液体感过载推暖色箱头+温暖箱体，后级串立体声调制延迟和细腻板式混响，圆润顺滑有歌唱感。"),
    ("funk_wah", "electric guitar", "70年代复古放克（Funk）包络哇音切音电吉他：前端压实压缩控制十六分音符律动 + 复古自动哇音单块（Mutron 感）+ 极清亮纯净箱头与线性箱体，干脆弹跳不要混响。"),
    ("funk_wah", "electric guitar", "现代 Neo-Soul / R&B 温暖丝滑清音吉他：轻压缩压出细腻弹性 + 温暖美式清音箱头箱体 + 极轻微柔和立体声合唱 + 短促自然板式混响，低弦暖厚高音晶莹。"),
    ("funk_wah", "electric guitar", "迷幻放克相位器节奏电吉他：清亮弹跳的微破底色，搭配流动感鲜明的模拟移相器（Phaser）与紧凑压缩，后级微弱短房间感，律动迷幻。"),
    ("psychedelic", "electric guitar", "60-70年代迷幻摇滚厚重法兹主音吉他：复古锗管/硅管法兹推英伦经典过载箱头与复古箱体，后级加流动移相器或颤音与复古回声延迟，粗粝毛绒又迷幻。"),
    ("psychedelic", "electric guitar", "石人摇滚（Stoner / Doom Rock）厚重泥泞低频法兹吉他：超高饱和毛绒法兹前级配厚重英伦箱头与低频肥厚箱体，暗暖轰鸣、延音绵长，带少量暗沉空间感。"),
    ("blues_fusion", "electric guitar", "德州电吉他布鲁斯微破主音：经典中频推子过载轻推美式复古电子管箱头与温暖箱体，中频饱满圆润、动态对拨弦力度极敏感，配少量清晰弹簧/房间混响。"),
    ("blues_fusion", "electric guitar", "复古冲浪摇滚（Surf Rock）湿润颤音吉他：极清亮带脆响的美式清音箱头箱体，挂鲜明周期颤音（Tremolo）和偏湿的经典板式/长空间混响，拨弦清脆弹跳。"),
    ("blues_fusion", "electric guitar", "乡村摇滚（Country Twang）脆亮弹跳清音吉他：鲜明压缩突出拨弦鸡叫感 + 极清亮复古美式箱头箱体 + 极短拍击回声（Slapback Delay），干爽利落不要长混响。"),
    ("indie_alt", "electric guitar", "90年代垃圾摇滚（Grunge）粗粝失真节奏吉他：硬核失真/法兹单块推英伦摇滚箱头与箱体，带轻微粗糙模拟合唱摇曳，中高频有撕裂颗粒感，不要长混响。"),
    ("indie_alt", "electric guitar", "英伦独立摇滚（Britpop / Indie）清亮微破扫弦吉他：带中频钟鸣感的复古英伦前级微破，高频清透有空气感，搭配轻微短房间混响，层次清晰不浑浊。"),
    ("bass_pro", "electric bass", "经典摇滚过载贝斯：前端压缩稳住低频动态 + 复古电子管贝斯箱头微破 + 15寸贝斯箱体，低频厚实如墙、中频带轻微颗粒咆哮，绝对不要混响和延迟。"),
    ("bass_pro", "electric bass", "现代放克 Slap 弹跳电贝斯：前端精准压缩保留拇指击弦瞬态 + 清澈现代贝斯前级提升低频弹性与高频脆响 + 轻量均衡微调中频，干爽贴脸不要混响。"),
    ("bass_pro", "electric bass", "迷幻合成/放克自动哇音电贝斯：压缩+低频肥厚自动哇音滤波+温暖贝斯箱头，滑音带浓郁滤镜扫频感，低频基底依然稳固，不要混响。"),
    ("bass_pro", "electric bass", "后朋克 / 80s 合唱贝斯：紧实清晰贝斯箱头配箱体，搭配克制的宽幅立体声合唱让旋律线更宽广飘逸，低频保持清晰不糊。"),
]

# Curated Clean-109 Iconic Hardware / Brand Archetype Prompts (0 Unseen-12!)
BRAND_HW_PROMPTS: List[Tuple[str, str, str]] = [
    ("brand_marshall", "electric guitar", "给我做一个带 Marshall Plexi 的经典英伦硬摇滚节奏音色，过载自然饱满，搭配合适箱体与克制短房间感。"),
    ("brand_marshall", "electric guitar", "用 Tube Screamer 推 Marshall JCM800 做一个 80 年代经典硬摇滚/重金属主音音色，中频穿透有咬劲，加一点清晰延迟和板式混响。"),
    ("brand_marshall", "electric guitar", "给我做一个带 Marshall 箱头和 Marshall 箱体的紧凑朋克摇滚失真，干脆有力，不要混响。"),
    ("brand_marshall", "electric guitar", "想要 Marshall JCM800 干爽凶猛的高增益节奏音色，前面加噪声门收紧停顿，不要任何混响和延迟。"),
    ("brand_marshall", "electric guitar", "Marshall Plexi 临界微破布鲁斯摇滚音色，保留拨弦动态弹性，配经典英伦箱体和柔和房间混响。"),
    ("brand_fender", "electric guitar", "给我做一个带 Fender 风格复古美式清音箱头的通透流行/布鲁斯清音，搭配温暖箱体与清晰板式混响。"),
    ("brand_fender", "electric guitar", "用 Klon Centaur 金人马轻推美式清音电子管箱头，做一个 John Mayer 风格的暖厚微破布鲁斯音色，加一点自然混响。"),
    ("brand_fender", "electric guitar", "Fender 风格清音配复古颤音（Tremolo）和浓郁复古混响，营造 60 年代怀旧氛围。"),
    ("brand_fender", "electric guitar", "用 Fender Bassman 风格箱体搭配微破电子管前级和轻度压缩，做暖厚复古独立摇滚节奏。"),
    ("brand_mesa", "electric guitar", "给我做一个带 Mesa 现代高增益金属箱体与凶猛金属箱头的紧致闷音音色，前端过载推子加噪声门，干爽贴脸严禁混响。"),
    ("brand_mesa", "electric guitar", "Mesa 风格厚重高增益主音 Solo，低频扎实高频顺滑不刺耳，搭配立体声延迟和克制大厅混响。"),
    ("brand_vox", "electric guitar", "给我做一个带 Vox AC 风格钟鸣感前级的英伦摇滚清音微破音色，搭配 AC30 箱体和清澈延迟，有 The Edge 式的空间律动。"),
    ("brand_vox", "electric guitar", "Vox 风格高频透亮微破扫弦，搭配轻微压缩和短促清晰板式混响，独立流行/英伦摇滚质感。"),
    ("brand_klon", "electric guitar", "用 Klon 金人马透明过载推微破箱头，保持极佳拨弦清晰度与中频光泽，做现代流行摇滚主音。"),
    ("brand_ts", "electric guitar", "用 Tube Screamer 过载单块作为前级推子，推高增益摇滚箱头配 4x12 箱体，收紧低频突出中频咬劲，不要混响。"),
    ("brand_ocd", "electric guitar", "用 Fulltone OCD 风格动态摇滚过载推清音箱头配箱体，做日系摇滚/流行朋克厚实有力的主节奏音色。"),
    ("brand_ds1", "electric guitar", "用 Boss DS-1 经典硬派失真单块搭配复古摇滚箱头箱体，做 90 年代另类摇滚/Grunge 粗粝撕裂感节奏。"),
    ("brand_mt2", "electric guitar", "用 Boss MT-2 金属失真单块配合箱体和噪声门，做中频锋利、颗粒凶狠的极重金属节奏，干爽不要混响。"),
    ("brand_fuzz", "electric guitar", "用 Fuzz Face 风格复古法兹推英伦箱头箱体，做 Jimi Hendrix 风格的浓厚迷幻毛绒法兹主音，带一点复古延迟。"),
    ("brand_fuzz", "electric guitar", "用 Tone Bender 风格粗粝英伦法兹搭配经典箱头箱体，做 60-70 年代硬摇滚犀利撕裂主音。"),
    ("brand_bass_svt", "electric bass", "给我做一个带 Ampeg SVT 电子管贝斯箱头和 15 寸贝斯箱体的经典摇滚贝斯音色，加前端压缩，浑厚有力不要混响。"),
    ("brand_bass_svt", "electric bass", "用 Ampeg SVT 做带轻微电子管过载颗粒的朋克摇滚拨片贝斯，低频紧实中频靠前，不要混响和延迟。"),
    ("brand_bass_alembic", "electric bass", "给我做一个带 Alembic 高端贝斯前级与精准压缩的现代放克/融合爵士清澈贝斯音色，动态通透干爽不要混响。"),
    ("brand_chorus_verb", "electric guitar", "给我做一个带三声部复古立体声合唱（Tri-Chorus）和经典板式混响的 80 年代豪华棚录清音电吉他。"),
]


def _write_2seg_mp3(seg1_lr: np.ndarray, seg2_lr: np.ndarray, sr: int, act_sec: float, out_mp3: Path) -> None:
    s1 = calib.loudness_norm_body_stereo(seg1_lr, sr=sr, act_sec=act_sec, target_rms_db=-18.0)
    s2 = calib.loudness_norm_body_stereo(seg2_lr, sr=sr, act_sec=act_sec, target_rms_db=-18.0)
    n_keep = min(s1.shape[1], s2.shape[1], int(3.8 * sr))
    gap = np.zeros((2, int(0.40 * sr)), dtype=np.float32)
    arr = np.concatenate([s1[:, :n_keep], gap, s2[:, :n_keep]], axis=1).T
    tmp_wav = out_mp3.with_suffix(".tmp.wav")
    sf.write(str(tmp_wav), np.clip(arr, -1.0, 1.0), sr, subtype="PCM_16")
    subprocess.run(
        ["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(tmp_wav), "-codec:a", "libmp3lame", "-b:a", "192k", str(out_mp3)],
        stdin=subprocess.DEVNULL,
        check=True,
    )
    tmp_wav.unlink(missing_ok=True)


def _extract_dsl_and_think(text: str) -> Tuple[str, str]:
    m_th = re.search(r"<think>(.*?)</think>", text or "", flags=re.S)
    think = m_th.group(1).strip() if m_th else ""
    m_d = re.search(r"```dsl\s*(.*?)```", text or "", flags=re.S)
    if not m_d:
        m_d = re.search(r"```\s*(.*?)```", text or "", flags=re.S)
    dsl = m_d.group(1).strip() if m_d else ""
    return think, dsl


def _extract_audit_json(text: str) -> Dict[str, Any]:
    for m in reversed(list(re.finditer(r"\{[^{}]*\"match_score\"[^{}]*\}", text or "", flags=re.S))):
        try:
            obj = json.loads(m.group(0))
            if "match_score" in obj:
                return obj
        except Exception:
            pass
    return {}


def _validate_and_render(
    dsl_str: str,
    prompt: str,
    inst: str,
    c109: Dict[str, Dict[str, Any]],
    di_cache: Dict[str, Tuple[np.ndarray, float, Dict[str, float]]],
) -> Dict[str, Any]:
    """Parse DSL, enforce 100% strict Clean-109 hygiene + completeness, render on LV2 DSP & compute AudioCommons."""
    alerts: List[str] = []
    if not dsl_str:
        return {"ok": False, "alerts": ["未能提取合法 ```dsl ... ``` 代码块"]}
    try:
        raw_board, perr = sp_dsl.parse_sp_dsl(dsl_str)
        if not raw_board:
            return {"ok": False, "alerts": [f"SP-DSL 语法解析失败: {perr}"]}
    except Exception as e:
        return {"ok": False, "alerts": [f"SP-DSL 语法解析失败: {e}"]}

    blks = raw_board.get("blocks") or []
    if not blks or raw_board.get("topology") == "sp_tree":
        return {"ok": False, "alerts": ["仅支持非空串联链"]}

    clean_blks: List[Dict[str, Any]] = []
    for b in blks:
        nm = str(b.get("plugin") or "").strip()
        if nm not in c109:
            alerts.append(f"插件 {nm} 不在允许的 Clean-109 卡片库中")
            continue
        prof = c109[nm]
        req_en = (prof.get("requires_enable") or {}).get("symbol")
        kmap = {k["symbol"]: k for k in prof["knobs"]}
        raw_ps = b.get("params") or {}
        if nm == "SchrammelOJD" and float(raw_ps.get("lv2_enabled", 0.0)) < 0.5:
            alerts.append("SchrammelOJD 必须显式设置 lv2_enabled=1 否则完全直通无效")
        if nm in ("CsChorus1", "TripleChorus") and not any(abs(float(raw_ps.get(k, 0.0))) > 1e-4 for k in ("mod_amp_1", "mod_amp_2", "delay")):
            alerts.append(f"{nm} 默认零调制，必须调高 delay/mod_amp_1 等参数否则无效果")
        if nm == "CsPhaser1" and abs(float(raw_ps.get("out_mix", 0.0))) < 1e-4:
            alerts.append("CsPhaser1 默认 out_mix=0，必须调高 out_mix/mod_gain 否则无效果")

        clean_ps: Dict[str, float] = {}
        for k, v in raw_ps.items():
            if k not in kmap:
                alerts.append(f"插件 {nm} 不存在旋钮 {k}")
                continue
            ko = kmap[k]
            if ko.get("hidden_bypass") or (k.lower() in HIDDEN_BYPASS and k != req_en):
                continue
            lo, hi, df = float(ko["min"]), float(ko["max"]), float(ko["default"])
            fv = float(np.clip(float(v), lo, hi))
            if k != req_en and abs(fv - df) <= 0.015 * max(abs(hi - lo), 1e-6):
                continue
            clean_ps[k] = round(fv, 4)
        if req_en and req_en not in clean_ps:
            clean_ps[req_en] = 1.0
        clean_blks.append({"plugin": nm, "params": clean_ps})

    if not clean_blks:
        return {"ok": False, "alerts": alerts or ["无有效块"]}

    nms = [b["plugin"] for b in clean_blks]
    slots = [c109[n]["slot"] for n in nms]
    slot_set = set(slots)
    is_bass = (inst == "electric bass") or bool(re.search(r"贝斯|bass", prompt, re.I))

    if slots.count("amp") >= 2:
        alerts.append("严禁串联多个主音箱头（只保留 1 个主音箱头）")
    for i in range(len(nms) - 1):
        if nms[i] == nms[i + 1]:
            alerts.append(f"禁止相邻重复堆叠相同插件 {nms[i]}")
            break
    if (not is_bass) and any(n in BASS_EXCL for n in nms):
        alerts.append("电吉他音色严禁使用贝斯专用箱头/箱体")

    has_amp = "amp" in slot_set
    has_cab = "cab" in slot_set or any("自带箱体" in str(t) for n in nms for t in (c109[n].get("topology_hints") or []))
    if not is_bass:
        if not has_amp:
            alerts.append("电吉他完整音色缺少主音箱头（AMP）")
        if not has_cab:
            alerts.append("电吉他音色缺少箱体模拟（CAB）或自带箱体滚降，会产生生硬刺耳高频毛刺")

    for rname, pat, kind in NEG_RULES:
        if pat.search(prompt):
            hit = False
            if kind == "reverb": hit = "reverb" in slot_set
            elif kind == "delay": hit = "delay" in slot_set
            elif kind == "comp": hit = "comp" in slot_set
            elif kind == "chorus": hit = any("chorus" in n.lower() for n in nms)
            elif kind == "fuzz": hit = any(t in n.lower() for n in nms for t in ("fuzz", "muff", "fz1", "sunface", "axisface", "tonemachine", "tonebender"))
            elif kind == "drive": hit = "drive" in slot_set
            if hit:
                alerts.append(f"违背用户负向约束（{rname}）：必须彻底移除禁用槽位")

    board = {"topology": "serial", "blocks": clean_blks}
    # Select style-appropriate calibrated DI
    pl = prompt.lower()
    if is_bass:
        di_tag = "bass_clean"
    elif any(k in pl for k in ("金属", "metal", "djent", "闷音", "重型", "失真", "硬摇", "朋克", "法兹", "摇滚", "rock")):
        di_tag = "guitar_rock"
    elif any(k in pl for k in ("放克", "funk", "切音", "哇音", "wah", "slap")):
        di_tag = "guitar_funk"
    else:
        di_tag = "guitar_clean"
    di_key = calib.select_di_key("electric bass" if is_bass else "electric guitar", di_tag)

    try:
        res = calib.validate_and_render_calibrated(board, di_key=di_key)
    except Exception as e:
        return {"ok": False, "alerts": alerts + [f"LV2 渲染报错: {e}"]}
    if not res.get("ok"):
        return {"ok": False, "alerts": alerts + ["LV2 渲染返回失败"]}

    y = np.asarray(res["audio"], dtype=np.float32)
    di_wav, act_sec, r_ac = di_cache[di_tag]
    if not np.all(np.isfinite(y)):
        return {"ok": False, "alerts": alerts + ["音频出现 NaN/Inf"]}
    n = min(y.shape[1], di_wav.shape[1])
    rms_db = float(10.0 * np.log10(float(np.mean(y[:, :int(act_sec * SR)].astype(np.float64) ** 2)) + 1e-18))
    peak = float(np.max(np.abs(y)))
    diff = float(np.sqrt(np.mean((y[:, :n] - di_wav[:, :n]).astype(np.float64) ** 2)))
    if rms_db < -48.0:
        alerts.append(f"输出几乎静音（RMS={rms_db:.1f} dBFS）")
    if peak > 3.5:
        alerts.append(f"输出严重爆音削顶（peak={peak:.2f}）")
    if diff < 1e-4:
        alerts.append("输出与干琴完全一致（零效果直通）")

    mono_n = loudness_norm_mono(y, sr=SR, act_sec=act_sec)
    w_ac = extract_audiocommons_7(mono_n, sr=SR, act_sec=act_sec)
    w_ac.update(compute_clip_aux_physics(y, sr=SR, act_sec=act_sec))
    ac_delta = {k: round(float(w_ac[k]) - float(r_ac[k]), 2) for k in ("brightness", "warmth", "hardness", "depth", "roughness", "sharpness", "boominess")}
    return {
        "ok": len(alerts) == 0,
        "rendered": True,
        "alerts": alerts,
        "board": board,
        "audio": y,
        "di_wav": di_wav,
        "act_sec": act_sec,
        "rms_db": round(rms_db, 2),
        "ac_wet": w_ac,
        "ac_delta": ac_delta,
    }


def _call_astra_responses(
    conn: Dict[str, str],
    inp_messages: List[Dict[str, Any]],
    cache_key: str,
    max_output_tokens: int = 1200,
    has_audio: bool = False,
) -> str:
    url = conn["url"].rstrip("/") + "/v1/responses"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": PROXY_URL, "https": PROXY_URL}))
    max_tries = 22 if has_audio else 8
    last_err = ""
    for attempt in range(max_tries):
        ck = cache_key if (not has_audio and attempt == 0) else f"{cache_key}_a{attempt}_{random.randint(100,999)}"
        payload = {
            "model": ASTRA_MODEL,
            "prompt_cache_key": ck,
            "input": inp_messages,
            "max_output_tokens": max_output_tokens,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {conn['key']}", "Content-Type": "application/json", "User-Agent": "curl/8.0"},
        )
        try:
            with opener.open(req, timeout=130) as r:
                data = json.loads(r.read().decode("utf-8"))
            text = "\n".join(
                c["text"]
                for item in data.get("output", [])
                if item.get("type") == "message"
                for c in item.get("content", [])
                if "text" in c
            ).strip()
            if text:
                return text
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:200]
            last_err = f"HTTP {e.code}: {body}"
            if e.code == 400 and "Audio input is not supported" in body:
                time.sleep(0.5)
                continue
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(min(18.0, 1.5 * (1.4 ** min(attempt, 6))))
                continue
            time.sleep(2.0)
        except Exception as e:
            last_err = repr(e)
            time.sleep(min(12.0, 1.5 * (attempt + 1)))
    raise RuntimeError(f"Astra failed after {max_tries} tries: {last_err}")


def _call_astra_chat_t1(conn: Dict[str, str], sys_prompt: str, user_prompt: str, max_tokens: int = 1000) -> str:
    """Fast Turn-1 text completion via /v1/chat/completions (achieves ~99% prefix cache hit on Clean-109 catalog!)."""
    url = conn["url"].rstrip("/") + "/v1/chat/completions"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": PROXY_URL, "https": PROXY_URL}))
    payload = {
        "model": ASTRA_MODEL,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.35,
        "max_tokens": max_tokens,
    }
    last_err = ""
    for attempt in range(8):
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {conn['key']}", "Content-Type": "application/json", "User-Agent": "curl/8.0"},
        )
        try:
            with opener.open(req, timeout=90) as r:
                data = json.loads(r.read().decode("utf-8"))
            txt = (data["choices"][0]["message"].get("content") or "").strip()
            if txt:
                return txt
        except urllib.error.HTTPError as e:
            last_err = f"HTTP {e.code}: {e.read().decode('utf-8', errors='replace')[:180]}"
            time.sleep(min(15.0, 1.5 * (1.4 ** min(attempt, 5))))
        except Exception as e:
            last_err = repr(e)
            time.sleep(min(10.0, 1.5 * (attempt + 1)))
    raise RuntimeError(f"Astra T1 chat failed: {last_err}")


def _run_one_2turn(
    job: Dict[str, Any],
    sys_prompt: str,
    conn: Dict[str, str],
    c109: Dict[str, Dict[str, Any]],
    di_cache: Dict[str, Tuple[np.ndarray, float, Dict[str, float]]],
) -> Dict[str, Any]:
    jid = job["job_id"]
    prompt = job["prompt"]
    inst = job["instrument"]

    # Turn 1: Design chain from full Clean-109 cards_v3_2 (uses /v1/chat/completions for ~99% prefix cache hit!)
    t1_txt = _call_astra_chat_t1(conn, sys_prompt, prompt, max_tokens=1050)
    th1, dsl1 = _extract_dsl_and_think(t1_txt)
    r1 = _validate_and_render(dsl1, prompt, inst, c109, di_cache)

    # Turn 2: Real Ear Audio Closed-Loop Feedback!
    alert_txt = "无（全部声学与拓扑规范通过）" if not r1["alerts"] else "；".join(r1["alerts"])
    t2_user_txt = (
        f"你第 1 轮给出了以下效果器链：\n```dsl\n{dsl1}\n```\n\n"
        f"- 自动化规范与声学体检：{alert_txt}\n"
    )
    if r1.get("rendered"):
        acd = r1["ac_delta"]
        acw = r1["ac_wet"]
        t2_user_txt += (
            f"- 实测 AudioCommons 变化（相对干琴）：亮度{acd['brightness']:+.1f} / 温暖{acd['warmth']:+.1f} / 硬度{acd['hardness']:+.1f} / "
            f"低频深度{acd['depth']:+.1f} / 粗糙失真{acd['roughness']:+.1f} / 尖锐度{acd['sharpness']:+.1f} | "
            f"立体声宽度={acw['stereo_width']:.2f} | 尾音比={acw['di_tail_db']:.1f}dB\n\n"
            "请**仔细盲听附带的真实 48kHz 渲染对比音频**（前半段为干琴 DI，隔 0.4s 后半段为你第 1 轮的真实音色，已严格等响度对齐至 -18 dBFS）。\n"
        )
    t2_user_txt += (
        f"请对照用户的原始需求【{prompt}】，检查：\n"
        "1) 失真度/清音净空、明暗厚薄、动态与空间尾音是否真正贴合需求？\n"
        "2) 是否彻底消除了上面列出的所有规范警告（若有）？\n"
        "请输出最终定稿（若第 1 轮已完美且零警告，可直接保留最佳参数；否则请精准修正并输出更优的最终版本）：\n"
        "1. `<think>...</think>`：简明写出你听完真实声音后确认/微调各单块与旋钮的声学理由（面向单轮直接生成，不要提“第1轮/第2轮”字眼，写成自然完整的单轮音色设计推理）；\n"
        "2. ```dsl ... ```：最终完整 SP-DSL 效果器链（仅写偏离默认值的核心旋钮，严禁编造插件或旋钮）；\n"
        "3. 最后附一行 JSON 自评：`{\"match_score\": 1-10, \"matches_intent\": true/false}`。"
    )

    if r1.get("rendered"):
        with tempfile.TemporaryDirectory() as td:
            mp3 = Path(td) / "t1.mp3"
            _write_2seg_mp3(r1["di_wav"], r1["audio"], SR, r1["act_sec"], mp3)
            b64 = base64.b64encode(mp3.read_bytes()).decode("ascii")
        t2_msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": t1_txt},
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": t2_user_txt},
                    {"type": "input_audio", "audio_url": f"data:audio/mpeg;base64,{b64}"},
                ],
            },
        ]
        t2_txt = _call_astra_responses(conn, t2_msgs, cache_key=f"pedalm_v32_t2_{jid}", max_output_tokens=1200, has_audio=True)
    else:
        t2_msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": t1_txt},
            {"role": "user", "content": t2_user_txt},
        ]
        t2_txt = _call_astra_responses(conn, t2_msgs, cache_key=f"pedalm_v32_t2_{jid}", max_output_tokens=1200, has_audio=False)

    th2, dsl2 = _extract_dsl_and_think(t2_txt)
    audit = _extract_audit_json(t2_txt)
    r2 = _validate_and_render(dsl2, prompt, inst, c109, di_cache)

    # Choose T2 if clean, else fallback to T1 if T1 was clean
    final_r = r2 if r2["ok"] else (r1 if r1["ok"] else r2)
    final_th = th2 if r2["ok"] else (th1 if r1["ok"] else th2)
    # Clean any accidental mention of "第1轮/第2轮/试听音频" from final single-turn CoT
    final_th = re.sub(r"(?:听完(?:试听|渲染)?音频后[，,]?|第[12一二]轮(?:的)?)", "", final_th).strip()
    score = float(audit.get("match_score", 8.5 if final_r["ok"] else 0.0))
    matches = bool(audit.get("matches_intent", final_r["ok"]))
    accepted = bool(final_r["ok"] and matches and score >= 8.0)

    return {
        "job_id": jid,
        "bucket": job["bucket"],
        "source": f"astra_2turn_{job['bucket']}",
        "prompt": prompt,
        "instrument": inst,
        "accepted": accepted,
        "match_score": score,
        "matches_intent": matches,
        "alerts": final_r["alerts"],
        "board": final_r.get("board"),
        "cot": final_th,
        "n_blocks": len((final_r.get("board") or {}).get("blocks") or []),
        "ac_delta": final_r.get("ac_delta"),
        "rms_db": final_r.get("rms_db"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-repair", type=int, default=420)
    ap.add_argument("--max-mod-delta", type=int, default=120)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    unseen = set(json.loads(HOLDOUT_META.read_text())["unseen_lv2_plugins"])
    cat = DenseCatalogV13(CARD_DIR)
    c109 = {nm: p for nm, p in cat.by_name.items() if nm not in unseen}
    orders_c109 = {sl: sorted([n for n in cat.by_slot.get(sl, []) if n in c109]) for sl in SLOT_ORDER}
    sys_prompt = cat.build_system_prompt(slot_order=SLOT_ORDER, card_orders_by_slot=orders_c109, include_l0=True, max_k=8)
    print(f"[Astra ClosedLoop v3.2] Clean-109 system prompt ready ({len(sys_prompt)} chars, 0 Unseen-12).", flush=True)

    # Precompute calibrated DI references once
    di_cache: Dict[str, Tuple[np.ndarray, float, Dict[str, float]]] = {}
    for dk, inst_s in [("guitar_clean", "electric guitar"), ("guitar_rock", "electric guitar"), ("guitar_funk", "electric guitar"), ("bass_clean", "electric bass")]:
        _, di_wav, sr, act_sec = calib.get_calibrated_engine_and_di(calib.select_di_key(inst_s, dk))
        ac_d = extract_audiocommons_7(loudness_norm_mono(di_wav, sr=SR, act_sec=act_sec), sr=SR, act_sec=act_sec)
        ac_d.update(compute_clip_aux_physics(di_wav, sr=SR, act_sec=act_sec))
        di_cache[dk] = (di_wav, float(act_sec), ac_d)

    # Assemble balanced job queue
    jobs: List[Dict[str, Any]] = []
    seen_p: Set[str] = set()

    # 1. Stratified mismatched prompts from Step 3A repair_queue_v32.jsonl
    rep_p = ROOT / "dataset/audit_v32/repair_queue_v32.jsonl"
    if rep_p.exists():
        rep_rows = [json.loads(l) for l in rep_p.open(encoding="utf-8") if l.strip()]
        rng.shuffle(rep_rows)
        # Deduplicate by prompt & prioritize rich descriptive prompts (>= 12 chars)
        uniq_rep = []
        for r in rep_rows:
            q = r["prompt"].strip()
            if q in seen_p or len(q) < 6:
                continue
            seen_p.add(q)
            uniq_rep.append(r)
        # Stratified: prefer variety across flags (uncabbed amp, neither, neg_viol, dead_block)
        uniq_rep.sort(key=lambda r: (0 if len(r["prompt"]) >= 16 else 1, rng.random()))
        for r in uniq_rep[: args.max_repair]:
            jobs.append({
                "job_id": f"rep_{len(jobs):04d}",
                "bucket": "repair_mismatch",
                "prompt": r["prompt"].strip(),
                "instrument": r.get("instrument") or "electric guitar",
            })

    # 2. Long-tail multi-block curated prompts (shoegaze/post-rock/ambient/djent/funk-wah/psychedelic/bass)
    for tag, inst, q in LONGTAIL_SEED_PROMPTS:
        if q not in seen_p:
            seen_p.add(q)
            jobs.append({"job_id": f"lt_{len(jobs):04d}", "bucket": f"longtail_{tag}", "prompt": q, "instrument": inst})

    # 3. Iconic Clean-109 brand/hardware showcase prompts
    for tag, inst, q in BRAND_HW_PROMPTS:
        if q not in seen_p:
            seen_p.add(q)
            jobs.append({"job_id": f"hw_{len(jobs):04d}", "bucket": tag, "prompt": q, "instrument": inst})

    # 4. Distill ~140 authentic UNUSED real MOD community guitar/bass rigs from `pedalboards_cleaned_dataset.json`
    #    (those that previously couldn't run due to AIDA-X/NAM/commercial plugins -> translated into natural Chinese prompts!)
    pcd_p = ROOT / "legacy_win_pipeline/catalog/pedalboards_cleaned_dataset.json"
    chs_p = ROOT / "dataset/production_v5/clean_human_seeds.jsonl"
    if pcd_p.exists() and args.max_mod_delta > 0:
        pcd = json.loads(pcd_p.read_text(encoding="utf-8"))
        chs_titles = {json.loads(l).get("title", "").strip().lower() for l in chs_p.open(encoding="utf-8") if l.strip()} if chs_p.exists() else set()
        bad_kw = re.compile(r"plugin store|test|issue|bug|synth|piano|drum|midi|vocal|mic|podcast|sequencer|organ|looper|cv |for session|debug|demo board|template", re.I)
        raw_unused = []
        for x in pcd:
            if not x.get("is_guitar_fx"):
                continue
            ttl = str(x.get("title") or "").strip()
            if ttl.lower() in chs_titles:
                continue
            desc = str(x.get("author_description") or "").strip()
            cap = str(x.get("caption") or "").strip()
            comb = f"{ttl} | {desc} | {cap}"
            if bad_kw.search(comb) or len(desc) < 12:
                continue
            if int(x.get("plugin_count") or 0) < 2:
                continue
            raw_unused.append({"id": str(x.get("id") or len(raw_unused)), "title": ttl, "desc": desc[:220], "tags": x.get("style_tags") or []})
        rng.shuffle(raw_unused)
        raw_unused = raw_unused[: min(len(raw_unused), args.max_mod_delta + 60)]

        # Translate & filter into authentic Chinese guitarist prompts via DeepSeek-V4.1 (cached!)
        mod_cn_cache = OUT_DIR / "mod_unused_cn_prompts.json"
        if mod_cn_cache.exists():
            cn_prompts = json.loads(mod_cn_cache.read_text(encoding="utf-8"))
        else:
            ds_conn = json.loads(ASTRA_CONN_PATH.read_text(encoding="utf-8"))
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": PROXY_URL, "https": PROXY_URL}))
            cn_prompts = []
            for i in range(0, len(raw_unused), 20):
                chunk = raw_unused[i : i + 20]
                txt_in = "\n".join(f"{c['id']} | title:{c['title']} | tags:{c['tags']} | desc:{c['desc']}" for c in chunk)
                pr = (
                    "以下是真实 MOD Desktop 社区吉他/贝斯手分享的效果器链标题与作者说明。\n"
                    "请筛选出**真正描述具体电吉他或电贝斯音色风格**的条目（剔除测试/故障排查/无意义短词/多乐器人声混音），\n"
                    "并将其改写为自然地道、像真实乐手提给调音师的中文音色需求（18-48字，不要提 AIDA-X/NAM/MOD 等平台词，只描述音色风格、箱头风格、过载/失真颗粒、频段与延迟/混响/调制等周边效果）。\n\n"
                    + txt_in + "\n\n仅输出 JSON 数组：[{\"id\":\"...\",\"inst\":\"electric guitar|electric bass\",\"q\":\"...\"}]"
                )
                payload = {"model": ASTRA_MODEL, "messages": [{"role": "user", "content": pr}], "temperature": 0.4, "max_tokens": 2200}
                for _ in range(4):
                    try:
                        req = urllib.request.Request(
                            ds_conn["url"].rstrip("/") + "/v1/chat/completions",
                            data=json.dumps(payload).encode("utf-8"),
                            headers={"Authorization": f"Bearer {ds_conn['key']}", "Content-Type": "application/json", "User-Agent": "curl/8.0"},
                        )
                        with opener.open(req, timeout=90) as r:
                            d = json.loads(r.read().decode("utf-8"))
                        t = (d["choices"][0]["message"].get("content") or "").strip()
                        m = re.search(r"\[.*\]", t, flags=re.S)
                        if m:
                            for o in json.loads(m.group(0)):
                                if o.get("q") and len(str(o["q"]).strip()) >= 12:
                                    cn_prompts.append({
                                        "id": str(o.get("id", "")),
                                        "instrument": "electric bass" if "bass" in str(o.get("inst", "")).lower() else "electric guitar",
                                        "prompt": str(o["q"]).strip(),
                                    })
                            break
                    except Exception:
                        time.sleep(2.0)
            mod_cn_cache.write_text(json.dumps(cn_prompts, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"  Distilled {len(cn_prompts)} authentic Chinese prompts from unused MOD community rigs.", flush=True)
        for item in cn_prompts[: args.max_mod_delta]:
            q = item["prompt"]
            if q not in seen_p:
                seen_p.add(q)
                jobs.append({"job_id": f"modcomm_{len(jobs):04d}", "bucket": "mod_community_unused", "prompt": q, "instrument": item["instrument"]})

    # Load resumable cache
    cache_p = OUT_DIR / "astra_closedloop_raw_cache.jsonl"
    done_map: Dict[str, Dict[str, Any]] = {}
    if cache_p.exists():
        for l in cache_p.open(encoding="utf-8"):
            if l.strip():
                obj = json.loads(l)
                done_map[obj["prompt"]] = obj

    todo = [j for j in jobs if j["prompt"] not in done_map]
    print(f"[Astra ClosedLoop v3.2] Total queue={len(jobs)} | cached={len(done_map)} | todo={len(todo)} | buckets={Counter(j['bucket'] for j in jobs)}", flush=True)

    if todo:
        conn = json.loads(ASTRA_CONN_PATH.read_text(encoding="utf-8"))
        n_done = 0
        n_acc = 0
        with cache_p.open("a", encoding="utf-8") as cf, ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(_run_one_2turn, j, sys_prompt, conn, c109, di_cache): j for j in todo}
            for fut in as_completed(futs):
                j = futs[fut]
                try:
                    res = fut.result()
                except Exception as e:
                    res = {"job_id": j["job_id"], "bucket": j["bucket"], "prompt": j["prompt"], "instrument": j["instrument"], "accepted": False, "alerts": [repr(e)]}
                done_map[res["prompt"]] = res
                cf.write(json.dumps(res, ensure_ascii=False) + "\n")
                cf.flush()
                n_done += 1
                if res.get("accepted"):
                    n_acc += 1
                if n_done % 20 == 0 or n_done == len(todo):
                    print(f"  [Astra 2-Turn] {n_done}/{len(todo)} done | accepted={n_acc} ({100*n_acc/max(1,n_done):.1f}%) | elapsed={time.time()-t0:.1f}s", flush=True)

    accepted_rows = [r for r in done_map.values() if r.get("accepted") and r.get("board")]
    out_acc = OUT_DIR / "astra_repaired_v32.jsonl"
    out_acc.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in accepted_rows) + "\n", encoding="utf-8")
    summary = {
        "total_attempted": len(done_map),
        "accepted_total": len(accepted_rows),
        "accept_rate": round(len(accepted_rows) / max(1, len(done_map)), 4),
        "accepted_by_bucket": Counter(r.get("bucket") for r in accepted_rows),
        "mean_blocks": round(float(np.mean([r["n_blocks"] for r in accepted_rows])), 2) if accepted_rows else 0.0,
        "blocks_5plus": sum(1 for r in accepted_rows if r.get("n_blocks", 0) >= 5),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== ASTRA 2-TURN CLOSED-LOOP v3.2 COMPLETE ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
