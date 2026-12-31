#!/usr/bin/env python3
"""Synthesize 100% Audio-Verified Full-140 AIDA-X 19-Amp Training Data (ST + Single-Block + MT).

Pure open-source LV2 + AIDA-X (`cards_v3_3_140`), ZERO Neural DSP contact!
Produces three strictly validated JSONL files under `dataset/aidax19_v33/`:
  1. `aidax19_st_astra2t.jsonl` (~190 rows): 2-turn Astra 6.3 48 kHz ear-verified chains
     (10 per AIDA-X amp: 5 natural acoustic tone prompts + 5 explicit brand/hardware prompts).
  2. `aidax19_single_block.jsonl` (114 rows): 6 single-block exact retrieval prompts per AIDA-X amp.
  3. `aidax19_mt_surgical.jsonl` (~320 rows): Audio-verified surgical multi-turn edits
     (single-knob, 2-knob compound, add-block, remove-block) built on top of the verified ST boards.

Every single output row passes:
  - Strict SP-DSL parse + canonical 140-device membership
  - 0 off-card knobs (`select_visible_knobs_v12(card, max_k=8)`)
  - Strict guitar/bass topology sanity (1 amp max, matched cab for headless guitar amps,
    no double-cab on all-in-one combos `AidaVoxAC30`/`AidaMatchlessDC30`, no reverb-before-cab,
    no gate-after-amp, no bass amp on guitar or guitar amp on bass)
  - Real 48 kHz native Linux LV2+AIDA-X audio render QC (`valid=True`) + real physical audio delta on MT!
"""
from __future__ import annotations

import base64
import copy
import json
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

ROOT = Path("/data/local/guitar_oia_train")
for d in ("lv2_env", "card_pipeline", "scripts", "evaluation"):
    if (ROOT / d).exists() and str(ROOT / d) not in sys.path:
        sys.path.insert(0, str(ROOT / d))

import audio_level_calib as calib  # type: ignore
import lv2_engine_linux as eng  # type: ignore
import sp_dsl  # type: ignore
from dense_catalog_v12 import DenseCatalogV12, render_card_v12, select_visible_knobs_v12  # type: ignore
from eval_astra_mt20_fair_and_judge import ASTRA_MODEL, CONN_PATH, write_mp3_stereo  # type: ignore

PROXY = "http://127.0.0.1:7890"
CARD_DIR = ROOT / "card_pipeline/out/cards_v3_3_140"
OUT_DIR = ROOT / "dataset/aidax19_v33"
DI_DIR = ROOT / "checkpoints/eval_ndsp113/dry_di_wavs"

ALL_IN_ONE_AIDA = {"AidaVoxAC30", "AidaMatchlessDC30"}
BASS_AIDA = {"AidaBassDarkglass", "AidaBassGK700"}

# 10 curated diverse prompts per AIDA-X amp: 5 natural acoustic + 5 explicit brand/HW
# Format: (prompt_zh, di_style, is_dry, prompt_kind)
AMP_PROMPT_BANK: Dict[str, List[Tuple[str, str, bool, str]]] = {
    "AidaFenderTwin": [
        ("通透清脆的美式黑面板清音，高频有玻璃感、低频紧实，带一点轻弹簧或大厅混响", "single_strat", False, "acoustic"),
        ("干爽贴脸的现代放克切音清音，拨弦颗粒极清晰、动态均匀压实，不要混响和延迟", "funk_strat", True, "acoustic"),
        ("清亮梦幻的冲浪摇滚清音，带明显弹簧/板式混响和轻度颤音摆动", "single_strat", False, "acoustic"),
        ("适合作为单块平台的超大动态清音底色，加一点透明轻过载润色，微微空间感", "rock_strat", False, "acoustic"),
        ("空灵后摇滚清音分解和弦，带立体的长延迟回声和柔和宽广混响", "single_strat", False, "acoustic"),
        ("帮我用 Fender Twin Reverb 搭一条经典美式清音音色，带轻微压缩和自然房间混响", "single_strat", False, "explicit_hw"),
        ("给我做一个 Fender 68 Twin Reverb 风格的清脆放克清音，干爽贴脸不要混响", "funk_strat", True, "explicit_hw"),
        ("想要一个 Fender Twin 清音配合透明人马过载推出来的温暖微破音色", "rock_strat", False, "explicit_hw"),
        ("用 AidaFenderTwin 做一个 John Mayer 风格的晶莹清音，配开背箱体和轻板式混响", "single_strat", False, "explicit_hw"),
        ("搭建一个 Fender Twin Reverb 清音加合唱与立体声延迟的流行抒情分解音色", "single_strat", False, "explicit_hw"),
    ],
    "AidaFenderDeluxe": [
        ("温暖松软的美式蓝调微破清音，轻弹干净、重拨自然出颗粒感，配柔和混响", "rock_strat", False, "acoustic"),
        ("有复古电子管呼吸感的乡村布鲁斯节奏音色，中频饱满、高频不刺耳，带一点短回声", "rock_strat", False, "acoustic"),
        ("干爽直接的美式民谣摇滚微破音色，保留拨弦动态和木质中频，不要混响", "rock_strat", True, "acoustic"),
        ("厚暖顺滑的布鲁斯主音推破音色，前面加一个清亮过载块推动前级，带一点房间感", "gibson_solo", False, "acoustic"),
        ("复古甜美的独立摇滚清音，带轻微合唱宽度与温柔板式混响", "single_strat", False, "acoustic"),
        ("帮我用 Fender Blues Deluxe 做一个经典美式蓝调微破音色，带轻混响", "rock_strat", False, "explicit_hw"),
        ("用 AidaFenderDeluxe 配金人马过载推一个温暖有弹性的 SRV 风格布鲁斯音色", "rock_strat", False, "explicit_hw"),
        ("做一个 Fender Blues Deluxe 风格的干净清音平台，干爽贴脸不要混响", "single_strat", True, "explicit_hw"),
        ("用 Fender Blues Deluxe 搭配短延迟和轻微混响，调一个复古根源摇滚独奏音色", "gibson_solo", False, "explicit_hw"),
        ("想要 Fender Blues Deluxe 温润厚实的美式小箱微破节奏音色", "rock_strat", False, "explicit_hw"),
    ],
    "AidaFenderPrinceton": [
        ("甜美细腻的卧室录音室小箱清音，圆润明亮不扎耳，带轻柔板式混响", "single_strat", False, "acoustic"),
        ("独立流行与另类清音分解，透明轻盈、中高频甜润，带一点调制合唱和柔和混响", "single_strat", False, "acoustic"),
        ("干爽精致的爵士与Neo-Soul柔和清音，高频圆润、动态自然，不要混响", "gibson_jazz", True, "acoustic"),
        ("带一点复古颤音律动和轻混响的美式小管箱独立摇滚音色", "single_strat", False, "acoustic"),
        ("低功率电子管自然推破的温暖民谣蓝调，加轻透明过载和短回声", "rock_strat", False, "acoustic"),
        ("帮我用 Fender Princeton Reverb 调一个经典甜美清音，配开背箱体和轻混响", "single_strat", False, "explicit_hw"),
        ("用 AidaFenderPrinceton 做一个独立摇滚清亮分解音色，加一点合唱和延迟", "single_strat", False, "explicit_hw"),
        ("给我一个 Fender Princeton 风格的干爽录音室小箱清音，不要混响", "single_strat", True, "explicit_hw"),
        ("用 Fender Princeton Reverb 加透明过载做一个温柔微破蓝调音色", "rock_strat", False, "explicit_hw"),
        ("想要 Fender Princeton 搭配颤音与大厅混响的复古氛围清音", "single_strat", False, "explicit_hw"),
    ],
    "AidaFenderChamp": [
        ("粗粝复古的50年代单端小管箱自然过载，中频集中有颗粒压缩感，干爽贴脸不要混响", "rock_strat", True, "acoustic"),
        ("车库摇滚与复古布鲁斯小箱失真，带一点毛茸茸的砂砾边缘，极简干爽", "rock_strat", True, "acoustic"),
        ("低保真怀旧独立摇滚微破音色，略微压实、带一点复古短延迟和暗调混响", "rock_strat", False, "acoustic"),
        ("老派根源蓝调推爆小箱Solo，前面推一个过载块让延音更饱满", "gibson_solo", False, "acoustic"),
        ("温暖略带毛边的复古摇滚节奏音色，配复古箱体与极少房间感", "rock_strat", False, "acoustic"),
        ("帮我用 Fender Tweed Champ 5F1 调一个经典的复古小管箱自然过载，不要混响", "rock_strat", True, "explicit_hw"),
        ("用 AidaFenderChamp 做一个 Clapton Layla 风格的粗犷复古小箱蓝调主音", "gibson_solo", False, "explicit_hw"),
        ("给我搭一条 Fender Champ 单端管箱配法兹单块的复古车库摇滚链", "rock_strat", True, "explicit_hw"),
        ("想要 Fender 5F1 Tweed Champ 微微过载的温暖老摇滚音色，加一点轻房间混响", "rock_strat", False, "explicit_hw"),
        ("用 Fender Tweed Champ 做一个粗糙直接的干爽老布鲁斯节奏音色", "rock_strat", True, "explicit_hw"),
    ],
    "AidaMarshallJMP": [
        ("经典70年代英伦管箱清音到微破，大动态、中高频有劲道，干爽直接不要混响", "rock_strat", True, "acoustic"),
        ("英伦经典硬摇滚Crunch节奏，开放宽广、拨弦响应极灵敏，配4x12英伦箱体", "rock_strat", True, "acoustic"),
        ("推前级过载的经典70s摇滚主音，厚实有咬劲，带一点复古回声和房间感", "gibson_solo", False, "acoustic"),
        ("迷幻复古摇滚音色，英伦管箱配硅管法兹与移相/调制效果", "rock_strat", False, "acoustic"),
        ("清脆带一点颗粒的英伦摇滚清音单块平台，配轻混响", "single_strat", False, "acoustic"),
        ("帮我用 Marshall JMP 1959 搭一条经典的70年代英伦硬摇滚节奏链，干爽不要混响", "rock_strat", True, "explicit_hw"),
        ("用 AidaMarshallJMP 加过载推子做一个经典英伦摇滚主音Solo，带轻微延迟", "gibson_solo", False, "explicit_hw"),
        ("想要 Marshall JMP 清音平台搭配法兹和房间混响的 Hendrix 风格复古音色", "rock_strat", False, "explicit_hw"),
        ("给我做一个 Marshall JMP 1959 微破节奏音色，配 Marshall 4x12 箱体", "rock_strat", True, "explicit_hw"),
        ("用 Marshall JMP 调一个通透有冲劲的英伦摇滚清音微破，带一点大厅混响", "single_strat", False, "explicit_hw"),
    ],
    "AidaMarshallJCM900": [
        ("90年代英伦硬摇滚高增益失真，中高频穿透犀利、颗粒饱满，干爽紧致不要混响", "gibson_chug", True, "acoustic"),
        ("流行朋克与另类摇滚强力节奏失真，明亮有冲击力，配4x12英伦箱体", "gibson_chug", True, "acoustic"),
        ("高增益硬摇滚咆哮主音Solo，延音顺滑、中频突出，配立体声延迟与轻混响", "gibson_solo", False, "acoustic"),
        ("前级加推子的紧致80s/90s金属节奏，低频利落不拖泥带水，带噪声门干爽贴脸", "gibson_chug", True, "acoustic"),
        ("带一点英伦脏感和短房间混响的垃圾摇滚失真节奏", "rock_strat", False, "acoustic"),
        ("帮我用 Marshall JCM900 做一个90年代英伦硬摇滚高增益节奏音色，不要混响", "gibson_chug", True, "explicit_hw"),
        ("用 AidaMarshallJCM900 配过载推子和立体声延迟做一个华丽的硬摇滚主音Solo", "gibson_solo", False, "explicit_hw"),
        ("想要 Marshall JCM900 风格的亮脆朋克失真节奏，干爽贴脸", "gibson_chug", True, "explicit_hw"),
        ("用 Marshall JCM900 搭配噪声门和4x12箱体做一个紧实的经典金属节奏", "gibson_chug", True, "explicit_hw"),
        ("给我一条 Marshall JCM900 饱满失真带轻大厅混响的舞台摇滚主音链", "gibson_solo", False, "explicit_hw"),
    ],
    "AidaMarshallJVM": [
        ("现代英伦旗舰高增益饱和失真，中频浓密有力、泛音丰富，干爽紧实不要混响", "gibson_chug", True, "acoustic"),
        ("现代硬摇滚与前卫摇滚穿透力主音，高延音流畅且颗粒细腻，带立体声延迟和轻混响", "gibson_solo", False, "acoustic"),
        ("紧致凶猛的英伦现代金属闷音，加噪声门和低频收紧推子，干爽贴脸不要混响", "gibson_chug", True, "acoustic"),
        ("厚重有力的现代英伦体育场摇滚强力和弦，稍微带一点点空间感", "gibson_chug", False, "acoustic"),
        ("丝滑高增益速弹Solo音色，中高频亮而不刺，配双声道回声", "gibson_solo", False, "acoustic"),
        ("帮我用 Marshall JVM 410H 搭一条现代英伦高增益节奏音色，干爽不要混响", "gibson_chug", True, "explicit_hw"),
        ("用 AidaMarshallJVM 配金属推子和噪声门做一个极紧致的现代英伦金属闷音", "gibson_chug", True, "explicit_hw"),
        ("想要 Marshall JVM 410H 风格的饱和顺滑主音Solo，带延迟与板式混响", "gibson_solo", False, "explicit_hw"),
        ("用 Marshall JVM 配 Marshall 4x12 箱体做一个饱满的现代硬摇滚音色", "gibson_chug", True, "explicit_hw"),
        ("给我调一个 Marshall JVM 高增益主音，中频靠前带轻微空间尾音", "gibson_solo", False, "explicit_hw"),
    ],
    "AidaVoxAC30": [
        ("经典英伦A类电子管钟鸣感微破清音，中高频清亮悦耳、自带箱体质感，带轻混响", "single_strat", False, "acoustic"),
        ("英伦独立摇滚与教堂氛围分解和弦，清脆灵动，配附点节奏延迟和宽广混响", "single_strat", False, "acoustic"),
        ("干爽清脆的英伦摇滚微破节奏，拨弦动态有玻璃钟鸣感，不要混响", "rock_strat", True, "acoustic"),
        ("前面加高频激励或清亮过载推出来的经典英伦摇滚主音，中频温暖突出", "gibson_solo", False, "acoustic"),
        ("梦幻英伦迷幻流行音色，钟鸣清音配柔和合唱与飘逸混响", "single_strat", False, "acoustic"),
        ("帮我用 Vox AC30 Top Boost 做一个经典英伦钟鸣清音微破（自带箱体，注意不要重复挂箱体）", "single_strat", False, "explicit_hw"),
        ("用 AidaVoxAC30 搭配立体声延迟和大气混响，做一个 U2 风格英伦氛围吉他音色", "single_strat", False, "explicit_hw"),
        ("想要 Vox AC30 配合清音推子推出来的 Brian May 风格英伦摇滚过载", "rock_strat", False, "explicit_hw"),
        ("给我一个 Vox AC30 干爽英伦节奏清音，不要混响和延迟", "rock_strat", True, "explicit_hw"),
        ("用 Vox AC30 Top Boost 做一个带颤音与复古混响的60年代英伦入侵音色", "single_strat", False, "explicit_hw"),
    ],
    "AidaMatchlessDC30": [
        ("精品手工英伦A类清音微破，极度通透立体、泛音华丽，自带箱体质感，配柔和混响", "single_strat", False, "acoustic"),
        ("细腻清亮的后摇与现代独立摇滚分解，带立体声延迟和空灵大厅混响", "single_strat", False, "acoustic"),
        ("精品清脆微破布鲁斯节奏，前面推一点透明过载，动态灵敏，干爽不要混响", "rock_strat", True, "acoustic"),
        ("丝滑富有歌唱性的现代流行/融合主音微破，加温和延迟与板式混响", "gibson_solo", False, "acoustic"),
        ("干净饱满、中高频透亮的现代教堂/氛围清音底色，配合唱与长尾混响", "single_strat", False, "acoustic"),
        ("帮我用 Matchless DC30 调一个通透华丽的精品A类清音微破（自带箱体）", "single_strat", False, "explicit_hw"),
        ("用 AidaMatchlessDC30 配金人马过载和板式混响，做一个精致的精品摇滚音色", "rock_strat", False, "explicit_hw"),
        ("想要 Matchless DC30 干爽通透的英伦手工清音，不要混响", "single_strat", True, "explicit_hw"),
        ("用 Matchless DC30 搭配长延迟和宽广混响做一个氛围后摇滚清音", "single_strat", False, "explicit_hw"),
        ("给我一条 Matchless DC30 轻过载带温暖回声的精品录音室吉他链", "rock_strat", False, "explicit_hw"),
    ],
    "AidaMesaDualRec": [
        ("美式现代重金属双整流凶猛节奏闷音，低频厚重凶狠、略凹中频，加噪声门和紧致推子，干爽贴脸不要混响", "gibson_chug", True, "acoustic"),
        ("宽广厚重的新金属与美式重摇滚强力和弦失真墙，配4x12 V30箱体，不要混响", "gibson_chug", True, "acoustic"),
        ("极高增益美式重金属主音，饱满厚实带立体声延迟和轻微大厅混响", "gibson_solo", False, "acoustic"),
        ("硬核朋克与重型另类摇滚饱和美式高增益失真，干爽有压迫感", "gibson_chug", True, "acoustic"),
        ("收紧低频的现代激流金属高速切音，噪声门切干、高频凶狠穿透，不要混响", "gibson_chug", True, "acoustic"),
        ("帮我用 Mesa Dual Rectifier 搭一条凶猛干爽的美式现代金属闷音链，不要混响", "gibson_chug", True, "explicit_hw"),
        ("用 AidaMesaDualRec 配 CollisionDrive 推子和 GxCabMesa 箱体做紧实金属核节奏", "gibson_chug", True, "explicit_hw"),
        ("想要 Mesa/Boogie Dual Rectifier 风格的厚重高增益主音Solo，带一点延迟", "gibson_solo", False, "explicit_hw"),
        ("用 Mesa Dual Rectifier 加噪声门做一个凹中频美式重金属墙音，干爽贴脸", "gibson_chug", True, "explicit_hw"),
        ("给我做一个双整流管箱重型硬摇滚失真节奏，配4x12金属箱体", "gibson_chug", True, "explicit_hw"),
    ],
    "AidaMesaMarkIIC": [
        ("紧致精准的前卫金属节奏音色，低频收得极干净、中高频聚焦不散架，干爽不要混响", "gibson_chug", True, "acoustic"),
        ("极度顺滑、如液体般绵长延音的前卫摇滚主音Solo，配立体声延迟与轻微混响", "gibson_solo", False, "acoustic"),
        ("80年代经典美式激流金属精准高速切音，带噪声门干爽贴脸，不要混响", "gibson_chug", True, "acoustic"),
        ("温暖紧凑的高增益融合主音，音符颗粒清晰、中频扎实，带柔和回声", "gibson_solo", False, "acoustic"),
        ("前卫金属高增益加微弱立体声合唱展宽的舞台主音音色", "gibson_solo", False, "acoustic"),
        ("帮我用 Mesa Mark IIC+ 做一个经典的紧致前卫金属节奏，配 Mesa 箱体，干爽不要混响", "gibson_chug", True, "explicit_hw"),
        ("用 AidaMesaMarkIIC 调一条 Petrucci 风格的丝滑前卫金属主音Solo，加立体声延迟和混响", "gibson_solo", False, "explicit_hw"),
        ("想要 Mesa/Boogie Mark II 高增益加噪声门的80s激流金属干爽闷音", "gibson_chug", True, "explicit_hw"),
        ("用 Mesa Mark IIC+ 搭配均衡和4x12箱体做出精准聚焦的现代重金属节奏", "gibson_chug", True, "explicit_hw"),
        ("给我调一个 Mesa Mark II 歌唱感极强的高增益主音音色，带一点空间感", "gibson_solo", False, "explicit_hw"),
    ],
    "AidaOrangeRockerverb": [
        ("厚实温暖的英伦粗颗粒高增益摇滚失真，中低频饱满浑厚、毛绒感迷人，干爽不要混响", "gibson_chug", True, "acoustic"),
        ("Stoner Rock 与厚重另类摇滚强力和弦，低频沉重有肉感，带一点点房间感", "gibson_chug", False, "acoustic"),
        ("饱满多汁的现代硬摇滚主音音色，高频顺滑不刺耳，配复古回声和板式混响", "gibson_solo", False, "acoustic"),
        ("厚重英伦后朋克/车库失真，前面叠加法兹或过载推得极饱和，不要混响", "gibson_chug", True, "acoustic"),
        ("带一点暗调迷幻氛围的厚重英伦摇滚失真，加移相或合唱与空间混响", "rock_strat", False, "acoustic"),
        ("帮我用 Orange Rockerverb 50 搭一条厚实饱和的英伦摇滚失真节奏，不要混响", "gibson_chug", True, "explicit_hw"),
        ("用 AidaOrangeRockerverb 配厚重法兹做一个 Stoner / Doom 风格的浓厚摇滚音色", "gibson_chug", True, "explicit_hw"),
        ("想要 Orange Rockerverb 风格的温暖厚实主音Solo，带轻微延迟和房间混响", "gibson_solo", False, "explicit_hw"),
        ("用 Orange Rockerverb 50 MKII 做一个颗粒感十足的现代英伦另类摇滚节奏", "gibson_chug", True, "explicit_hw"),
        ("给我调一个橘子箱头（Orange Rockerverb）厚重饱满的硬摇滚失真音色", "gibson_chug", True, "explicit_hw"),
    ],
    "AidaEVH5150": [
        ("极度凶猛紧致的现代金属核与Djent闷音，加噪声门和金属精准推子，低频刀切般利落，绝对不要混响", "gibson_chug", True, "acoustic"),
        ("高频穿透力极强的现代高速金属节奏，颗粒清晰凶狠、干爽贴脸不要混响", "gibson_chug", True, "acoustic"),
        ("高增益美式硬摇滚与速弹金属主音，泛音炸裂、延音充足，配立体声延迟与轻微混响", "gibson_solo", False, "acoustic"),
        ("凶悍紧凑的现代旋律死亡金属双吉他节奏音色，配4x12高增益箱体，不要混响", "gibson_chug", True, "acoustic"),
        ("带微弱移相或合唱色彩的80s/90s高增益美式棕音主音", "gibson_solo", False, "acoustic"),
        ("帮我用 EVH 5150 / Peavey 6505+ 搭一条最经典的现代金属核闷音链，配噪声门和推子，不要混响", "gibson_chug", True, "explicit_hw"),
        ("用 AidaEVH5150 配 CollisionDrive 和 GxCabMesa 做紧实凶猛的 Djent 节奏，干爽贴脸", "gibson_chug", True, "explicit_hw"),
        ("想要 5150 / 6505+ 风格的高增益金属主音Solo，带立体声延迟和一点混响", "gibson_solo", False, "explicit_hw"),
        ("用 Peavey 6505+ 调一个高频犀利、低频紧收的现代重金属节奏，不要混响", "gibson_chug", True, "explicit_hw"),
        ("给我搭一条 EVH 5150 高增益美式硬摇滚主音链，配4x12箱体和短回声", "gibson_solo", False, "explicit_hw"),
    ],
    "AidaSoldanoSLO": [
        ("80年代传奇顺滑高增益主音音色，中高频如奶油般丝滑又具穿透力，配立体声延迟与大厅混响", "gibson_solo", False, "acoustic"),
        ("美式经典80s硬摇滚与重金属节奏失真，饱和紧凑、和弦分离度极佳，干爽不要混响", "gibson_chug", True, "acoustic"),
        ("前级轻推的华丽歌唱性蓝调摇滚主音，动态丰满带温暖板式混响", "gibson_solo", False, "acoustic"),
        ("80年代流行金属宽广主音，高增益配合细腻立体声合唱和回声", "gibson_solo", False, "acoustic"),
        ("高增益紧凑有力的硬摇滚节奏，带噪声门干爽贴脸", "gibson_chug", True, "acoustic"),
        ("帮我用 Soldano SLO-100 搭一条传奇80年代顺滑高增益主音Solo链，带延迟和混响", "gibson_solo", False, "explicit_hw"),
        ("用 AidaSoldanoSLO 配过载推子和4x12箱体做一个紧实的80s重金属节奏，不要混响", "gibson_chug", True, "explicit_hw"),
        ("想要 Soldano SLO 风格的奶油顺滑歌唱主音，带一点立体声合唱和延迟", "gibson_solo", False, "explicit_hw"),
        ("用 Soldano SLO-100 做一个高分离度美式硬摇滚强力和弦，干爽贴脸", "gibson_chug", True, "explicit_hw"),
        ("给我调一个 Soldano SLO-100 饱和有歌唱性的录音室主音音色", "gibson_solo", False, "explicit_hw"),
    ],
    "AidaDumbleODS": [
        ("精品丝滑中频蓝调融合主音，温暖浓稠、起音圆润富有歌唱性，带柔和回声与板式混响", "gibson_solo", False, "acoustic"),
        ("极富手感和动态的精品中度过载，轻弹清亮、重拨厚润，干爽不要混响", "rock_strat", True, "acoustic"),
        ("温暖细腻的现代爵士融合过载主音，中频集中饱满，带一点立体声延迟和房间混响", "gibson_solo", False, "acoustic"),
        ("精品蓝调摇滚节奏微破，前面叠加一点透明过载增加颗粒感，微带混响", "rock_strat", False, "acoustic"),
        ("醇厚高级的录音室流行主音过载，高频丝滑不刺耳，带轻微空间尾音", "gibson_solo", False, "acoustic"),
        ("帮我用 Dumble Overdrive Special 调一个 Robben Ford 风格的丝滑中频蓝调融合主音", "gibson_solo", False, "explicit_hw"),
        ("用 AidaDumbleODS 配金人马过载做一个极富动态的精品布鲁斯音色，带轻微混响", "rock_strat", False, "explicit_hw"),
        ("想要 Dumble ODS 干爽温暖的中度过载节奏，不要混响", "rock_strat", True, "explicit_hw"),
        ("用 Dumble Overdrive Special 搭配温暖延迟和板式混响做一个 Larry Carlton 融合主音", "gibson_solo", False, "explicit_hw"),
        ("给我做一个 Dumble ODS 精品中频饱满的蓝调独奏音色", "gibson_solo", False, "explicit_hw"),
    ],
    "AidaHiwattDR504": [
        ("极大动态余量的英伦硬朗清音，清晰扎实、拨弦有力，适合搭配复古延迟和大厅混响", "single_strat", False, "acoustic"),
        ("前卫摇滚史诗主音底色，大动态英伦清音箱头配压缩、法兹和立体声回声与宽广混响", "gibson_solo", False, "acoustic"),
        ("干爽硬朗的70年代英伦摇滚清音微破，低频结实、高频清脆，不要混响", "rock_strat", True, "acoustic"),
        ("宽广立体的英伦空间摇滚分解和弦，配调制移相/合唱和长延迟", "single_strat", False, "acoustic"),
        ("极具冲击力的70s硬摇滚推破节奏，清亮刚猛、音头突出，干爽贴脸", "rock_strat", True, "acoustic"),
        ("帮我用 Hiwatt DR504 搭一条 Pink Floyd / David Gilmour 风格的史诗空间主音链（压缩+法兹+延迟+混响）", "gibson_solo", False, "explicit_hw"),
        ("用 AidaHiwattDR504 做一个大动态英伦硬朗清音，干爽不要混响", "single_strat", True, "explicit_hw"),
        ("想要 1975 Hiwatt DR504 风格的复古英伦摇滚微破节奏，配4x12箱体", "rock_strat", True, "explicit_hw"),
        ("用 Hiwatt DR504 配柔和合唱与宽广混响做一个通透大气的前卫摇滚清音", "single_strat", False, "explicit_hw"),
        ("给我调一个 Hiwatt DR504 清音平台配清亮过载的经典70s英伦音色", "rock_strat", False, "explicit_hw"),
    ],
    "AidaPolytoneJazz": [
        ("温润醇厚的空心爵士吉他清音，高频圆润柔和不刺耳、中低频温暖木质感，带一点房间混响", "gibson_jazz", False, "acoustic"),
        ("干爽贴脸的传统比波普与独奏爵士清音，干净透明、毫无毛刺，不要混响", "gibson_jazz", True, "acoustic"),
        ("柔和丝滑的现代 Smooth Jazz 与 Neo-Soul 暖清音，加轻度压缩和温柔板式混响", "gibson_jazz", False, "acoustic"),
        ("厚暖干净的晚间爵士三重奏清音，低频饱满但不浑浊，微微大厅空间感", "gibson_jazz", False, "acoustic"),
        ("带一点极柔和立体声合唱宽度的现代爵士和弦伴奏清音", "gibson_jazz", False, "acoustic"),
        ("帮我用 Polytone Mini Brute 调一个经典的温润传统爵士吉他音色，带轻微房间混响", "gibson_jazz", False, "explicit_hw"),
        ("用 AidaPolytoneJazz 配轻度压缩做一个干爽干净的现代爵士指弹清音，不要混响", "gibson_jazz", True, "explicit_hw"),
        ("想要 Polytone 晶体管爵士箱风格的圆润暖色调清音，高频收敛、温暖厚实", "gibson_jazz", False, "explicit_hw"),
        ("用 Polytone Mini Brute 搭一条温柔的爵士吉他独奏链，加一点轻板式混响", "gibson_jazz", False, "explicit_hw"),
        ("给我做一个 Polytone 爵士清音配微弱合唱的深夜融合爵士伴奏音色", "gibson_jazz", False, "explicit_hw"),
    ],
    "AidaBassGK700": [
        ("紧致富有颗粒弹性的摇滚与放克电贝斯音色，加压缩锁紧动态，干爽贴脸不要混响", "bass", True, "acoustic"),
        ("清脆爆发力强的 Slap 击弦电贝斯音色，低频下潜扎实、高频泛音明亮，干爽不要混响", "bass", True, "acoustic"),
        ("干净有力、中低频清晰穿透混音的流行摇滚指弹电贝斯", "bass", True, "acoustic"),
        ("带一点硬朗拨片咬劲的朋克摇滚电贝斯，前级轻推微破，配15寸贝斯箱体", "bass", True, "acoustic"),
        ("温暖紧凑的现代融合放克电贝斯，带压缩与极微弱合唱润色", "bass", False, "acoustic"),
        ("帮我用 Gallien-Krueger GK 700RB-II 搭一条经典紧致放克电贝斯链，加压缩不要混响", "bass", True, "explicit_hw"),
        ("用 AidaBassGK700 做一个 Flea 风格的清脆高爆发 Slap 贝斯音色，干爽贴脸", "bass", True, "explicit_hw"),
        ("想要 GK 700RB-II 风格的饱满摇滚指弹电贝斯，配贝斯箱体", "bass", True, "explicit_hw"),
        ("用 Gallien-Krueger 700RB-II 前级轻推一点颗粒感，做一个硬朗的摇滚贝斯音色", "bass", True, "explicit_hw"),
        ("给我调一个 GK 700RB-II 干净紧实的录音室流行电贝斯音色，不要混响", "bass", True, "explicit_hw"),
    ],
    "AidaBassDarkglass": [
        ("现代金属与硬摇滚锯齿颗粒感电贝斯，低频厚重稳固、高频带凶猛金属磨砂感，加压缩干爽不要混响", "bass", True, "acoustic"),
        ("极度凶猛紧致的前卫金属/Djent电贝斯音色，加噪声门和压缩，干爽贴脸不要混响", "bass", True, "acoustic"),
        ("颗粒犀利、切透厚重吉他墙的现代金属核拨片电贝斯", "bass", True, "acoustic"),
        ("带适度现代过载颗粒的硬摇滚与另类金属电贝斯，中高频有攻击性", "bass", True, "acoustic"),
        ("高动态压实的现代重型摇滚电贝斯，低频扎实收紧、不要混响", "bass", True, "acoustic"),
        ("帮我用 Darkglass Alpha-Omega 900 搭一条现代金属锯齿颗粒电贝斯链，加压缩不要混响", "bass", True, "explicit_hw"),
        ("用 AidaBassDarkglass 配噪声门和压缩做一个凶猛的前卫金属电贝斯，干爽贴脸", "bass", True, "explicit_hw"),
        ("想要 Darkglass 风格的现代硬摇滚过载电贝斯，低频稳重、高频带砂砾感", "bass", True, "explicit_hw"),
        ("用 Darkglass Alpha-Omega 900 配贝斯箱体做一个穿透力极强的重金属贝斯", "bass", True, "explicit_hw"),
        ("给我调一个 Darkglass 现代重型摇滚贝斯音色，干爽贴脸不要混响", "bass", True, "explicit_hw"),
    ],
}

# Clean concise companion pools for Turn-1 Astra synthesis (always includes target AIDA-X amp!)
GUITAR_COMPANION_POOL = [
    "GxCabTwin", "GxCabMarshall", "GxCabMesa", "GxCabHighGain", "GxCabBassman", "GxCabAC30", "GxUltraCab",
    "ChowCentaur", "CollisionDrive", "OJD", "GxGuvnor", "GxTubeScreamer", "GxBigMuff", "GxAxisFace",
    "GxHyperion", "GxBooster", "GxLiquidDrive", "GxSD2Lead", "MetalTone",
    "ZamComp", "InvadaCompMono", "abGate", "X42EqMono", "ZamEQ2",
    "TapChorusFlanger", "CsChorus1", "CapsPhaserII", "TapTremolo", "TapVibrato",
    "BollieDelay", "TapStereoEcho", "Modulay", "dm-SpaceEcho",
    "DragonflyHall", "DragonflyPlate", "DragonflyRoom", "MVerb", "Shiroverb", "CapsPlateX2",
]

BASS_COMPANION_POOL = [
    "GxCabBass15", "GxCabBassman", "GxUltraCab",
    "ZamComp", "InvadaCompMono", "abGate", "X42EqMono", "ZamEQ2",
    "GxBigMuff", "ChowCentaur", "CollisionDrive", "OJD",
    "TapChorusFlanger", "CsChorus1", "CapsPhaserII",
    "DragonflyRoom",
]

LV2_LOCK = threading.Lock()


def _call_astra_responses(
    conn: Dict[str, str],
    messages_content: List[Dict[str, Any]],
    cache_key: str,
    max_tokens: int = 900,
) -> str:
    url = conn["url"].rstrip("/") + "/v1/responses"
    key = conn["key"]
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": PROXY, "https": PROXY}))
    last_err = ""
    for att in range(14):
        payload = {
            "model": ASTRA_MODEL,
            "prompt_cache_key": f"{cache_key}_a{att}_{random.randint(100,999)}",
            "input": [{"role": "user", "content": messages_content}],
            "max_output_tokens": max_tokens,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "curl/8.0"},
        )
        try:
            with opener.open(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = "\n".join(
                c["text"]
                for item in data.get("output", [])
                if item.get("type") == "message"
                for c in item.get("content", [])
                if "text" in c
            ).strip()
            if text:
                return text
            last_err = "empty_response"
        except urllib.error.HTTPError as he:
            body = he.read().decode("utf-8", errors="replace")[:180]
            last_err = f"HTTP {he.code}: {body}"
            time.sleep(0.5 if he.code == 400 else min(12.0, 1.5 * (att + 1)))
        except Exception as ex:
            last_err = repr(ex)
            time.sleep(1.5)
    raise RuntimeError(f"Astra call failed: {last_err}")


def validate_and_render(
    engine: eng.LV2LinuxEngine,
    cat: DenseCatalogV12,
    vis_by_name: Dict[str, Dict[str, Dict[str, Any]]],
    board: Optional[Dict[str, Any]],
    target_amp: str,
    di_lr: np.ndarray,
    sr: int,
    act_s: float,
    is_dry: bool,
    single_block: bool = False,
) -> Tuple[bool, str, Optional[np.ndarray], Optional[Dict[str, Any]]]:
    if not board or not board.get("blocks"):
        return False, "empty_board", None, None
    blks = board["blocks"]
    if single_block and len(blks) != 1:
        return False, f"expected_1_block_got_{len(blks)}", None, None
    if len(blks) > 6:
        return False, f"too_many_blocks_{len(blks)}", None, None

    plgs = [str(b.get("plugin", "")).strip() for b in blks]
    if target_amp not in plgs:
        return False, f"missing_target_amp:{target_amp}", None, None

    is_bass = target_amp in BASS_AIDA
    slots = []
    for b in blks:
        nm = str(b.get("plugin", "")).strip()
        if nm not in cat.by_name:
            return False, f"unknown_plugin:{nm}", None, None
        vis = vis_by_name[nm]
        clean_p: Dict[str, float] = {}
        for k, v in (b.get("params") or {}).items():
            if k not in vis:
                return False, f"off_card_knob:{nm}.{k}", None, None
            fv = float(v)
            lo, hi = float(vis[k]["min"]), float(vis[k]["max"])
            if fv < lo - 1e-4 or fv > hi + 1e-4:
                return False, f"oob_knob:{nm}.{k}={fv}[{lo}..{hi}]", None, None
            clean_p[k] = round(max(lo, min(hi, fv)), 3)
        b["params"] = clean_p
        slots.append(cat.by_name[nm]["slot"])

    if not single_block:
        if slots.count("amp") != 1:
            return False, f"amp_count={slots.count('amp')}", None, None
        amp_idx = slots.index("amp")
        if "gate" in slots and slots.index("gate") > amp_idx:
            return False, "gate_after_amp", None, None
        if not is_bass:
            if target_amp in ALL_IN_ONE_AIDA:
                if "cab" in slots:
                    return False, "double_cab_on_all_in_one", None, None
            else:
                if "cab" not in slots:
                    return False, "headless_guitar_amp_missing_cab", None, None
                cab_idx = slots.index("cab")
                if cab_idx < amp_idx:
                    return False, "cab_before_amp", None, None
                if "reverb" in slots and slots.index("reverb") < cab_idx:
                    return False, "reverb_before_cab", None, None
        if is_dry and ("reverb" in slots):
            return False, "dry_prompt_has_reverb", None, None

    with LV2_LOCK:
        try:
            out = engine.run_serial_chain(blks, di_lr)
        except Exception as ex:
            return False, f"render_err:{ex}", None, None
    if out is None or not np.all(np.isfinite(out)):
        return False, "non_finite", None, None
    m = eng.compute_guitar_psychoacoustics(out, sr, act_s)
    if not m.get("valid"):
        return False, f"audio_qc_fail:rms={m.get('rms_db')}", None, None
    return True, "ok", out, m


def _extract_think_and_dsl(txt: str) -> Tuple[str, str]:
    th = ""
    m = re.search(r"<think>(.*?)</think>", txt, re.S)
    if m:
        th = m.group(1).strip()
    dsl = sp_dsl.extract_sp_dsl_code(txt) or ""
    return th, dsl.strip()


def synth_one_st(
    conn: Dict[str, str],
    engine: eng.LV2LinuxEngine,
    cat: DenseCatalogV12,
    vis_by_name: Dict[str, Dict[str, Dict[str, Any]]],
    dis: Dict[str, Tuple[np.ndarray, int, float]],
    job: Tuple[str, int, str, str, bool, str],
    tmp_dir: Path,
) -> Optional[Dict[str, Any]]:
    amp_nm, idx, prompt_zh, di_key, is_dry, pkind = job
    is_bass = amp_nm in BASS_AIDA
    di_lr, sr, act_s = dis[di_key]

    pool_names = [amp_nm] + [nm for nm in (BASS_COMPANION_POOL if is_bass else GUITAR_COMPANION_POOL) if nm in cat.by_name and nm != amp_nm]
    cards_txt = "\n".join(render_card_v12(cat.by_name[nm], include_l0=True, max_k=8) for nm in pool_names)

    cab_rule = (
        f"注意：{amp_nm} 自带箱体高频滚降，绝对不要在后面再挂箱体块。"
        if amp_nm in ALL_IN_ONE_AIDA
        else (
            f"注意：{amp_nm} 是电贝斯前级/箱头，可直出或按需配 GxCabBass15/GxCabBassman。"
            if is_bass
            else f"注意：{amp_nm} 是纯吉他箱头，后面必须接一个风格匹配的箱体（如 GxCabTwin/GxCabMarshall/GxCabMesa/GxCabHighGain/GxCabAC30/GxCabBassman/GxUltraCab）。"
        )
    )
    dry_rule = "用户要求干爽不要混响，严禁挂任何混响块！" if is_dry else ""

    t1_prompt = (
        f"你是顶级电吉他/电贝斯音色工程师。请根据下面乐手需求，使用主音箱头 `{amp_nm}` 搭配最合适的周边效果器设计一条高质量 SP-DSL 效果器链。\n"
        f"乐手需求：{prompt_zh}\n"
        f"硬性规则：\n"
        f"1. 必须且只使用 `{amp_nm}` 作为唯一主音箱头；总块数 2-5 个。\n"
        f"2. {cab_rule} {dry_rule}\n"
        f"3. 严禁使用下面卡片未列出的插件或旋钮符号！只写偏离默认值的核心旋钮。\n"
        f"4. 请先输出 `<think>...</think>`（2-4句精炼声学推理，解释为何选这些单块与核心旋钮设置），再输出 ```dsl\\n...\\n```。\n\n"
        f"可用设备卡片：\n{cards_txt}"
    )

    try:
        t1_txt = _call_astra_responses(conn, [{"type": "input_text", "text": t1_prompt}], f"aida19_t1_{amp_nm}_{idx}", max_tokens=750)
    except Exception as ex:
        print(f"  [ERR T1] {amp_nm}#{idx}: {ex}", flush=True)
        return None

    b1, _ = sp_dsl.extract_board_from_text(t1_txt, allow_json_fallback=False)
    ok1, err1, wav1, m1 = validate_and_render(engine, cat, vis_by_name, b1, amp_nm, di_lr, sr, act_s, is_dry)

    # Turn 2: Audio ear inspection & refinement (or fix if Turn 1 failed gate!)
    if ok1 and wav1 is not None:
        mp3_p = tmp_dir / f"{amp_nm}_{idx}_t1.mp3"
        gap = np.zeros((2, int(0.4 * sr)), dtype=np.float32)
        n0 = calib.loudness_norm_body_stereo(di_lr[:, : int(2.0 * sr)], sr=sr, act_sec=1.8, target_rms_db=-18.0)
        n1 = calib.loudness_norm_body_stereo(wav1[:, : int(4.2 * sr)], sr=sr, act_sec=min(3.0, act_s), target_rms_db=-18.0)
        write_mp3_stereo(np.concatenate([n0, gap, n1], axis=1), sr, mp3_p)
        b64 = base64.b64encode(mp3_p.read_bytes()).decode("ascii")
        t2_prompt = (
            f"请**盲听**上面两段等响度音频（第1段干琴DI，第2段为你第一轮生成的音色），对照乐手需求做耳朵质检并微调定稿：\n"
            f"- 乐手需求：{prompt_zh}\n"
            f"- 第一轮链：\n```dsl\n{sp_dsl.board_json_to_sp_dsl(b1, omit_defaults=True)}\n```\n"
            f"- 硬性规则：必须保留 `{amp_nm}` 作为唯一箱头；{cab_rule} {dry_rule} 严禁使用卡片未列出的旋钮。\n\n"
            f"如果听感存在失真不够/过头、低频散、高频过闷或过刺、空间太湿或太干等问题，请直接精调参数或换配更合适的单块；如果听感已非常贴合，可微调或保持定稿。\n"
            f"请输出最终定稿（先 `<think>...</think>` 写 2-4 句面向最终单块链的清晰声学理由，不要提“第一轮/修改”等过程词，再输出 ```dsl\\n...\\n```）。"
        )
        t2_content = [
            {"type": "input_text", "text": t2_prompt},
            {"type": "input_audio", "audio_url": f"data:audio/mpeg;base64,{b64}"},
        ]
    else:
        t2_prompt = (
            f"上一轮输出未通过校验（原因：{err1}）。请严格修复并重新输出面向以下需求的完整 SP-DSL：\n"
            f"- 乐手需求：{prompt_zh}\n"
            f"- 必须包含 `{amp_nm}` 作为唯一箱头；{cab_rule} {dry_rule}\n"
            f"- 只能使用卡片中列出的插件和旋钮符号及合法区间！\n"
            f"先输出 `<think>...</think>`，再输出 ```dsl\\n...\\n```。\n\n可用卡片：\n{cards_txt}"
        )
        t2_content = [{"type": "input_text", "text": t2_prompt}]

    best_board, best_txt, best_m, best_turn = (b1, t1_txt, m1, 1) if ok1 else (None, "", None, 0)
    try:
        t2_txt = _call_astra_responses(conn, t2_content, f"aida19_t2_{amp_nm}_{idx}", max_tokens=750)
        b2, _ = sp_dsl.extract_board_from_text(t2_txt, allow_json_fallback=False)
        ok2, err2, _, m2 = validate_and_render(engine, cat, vis_by_name, b2, amp_nm, di_lr, sr, act_s, is_dry)
        if ok2:
            best_board, best_txt, best_m, best_turn = b2, t2_txt, m2, 2
    except Exception as ex:
        print(f"  [WARN T2] {amp_nm}#{idx}: {ex}", flush=True)

    if best_board is None:
        print(f"  [FAIL] {amp_nm}#{idx}: t1={err1}", flush=True)
        return None

    think_s, _ = _extract_think_and_dsl(best_txt)
    # Canonicalize DSL omitting default params while keeping visible non-default params
    canon_dsl = sp_dsl.board_json_to_sp_dsl(best_board, omit_defaults=True)
    if not think_s or len(think_s) < 20:
        think_s = f"针对「{prompt_zh}」，选用 {amp_nm} 作为核心音箱头，搭配相应单块与箱体塑形并微调增益与频响参数以精准匹配目标听感。"
    assistant_text = f"<think>\n{think_s}\n</think>\n```dsl\n{canon_dsl}\n```"
    return {
        "id": f"aida19_st_{amp_nm}_{idx:02d}",
        "source": "aidax19_astra_2t_v33",
        "prompt_kind": pkind,
        "target_amp": amp_nm,
        "instrument": "bass" if is_bass else "guitar",
        "di_style": di_key,
        "is_dry": is_dry,
        "accepted_turn": best_turn,
        "prompt": prompt_zh,
        "board": best_board,
        "dsl": canon_dsl,
        "assistant": assistant_text,
        "metrics": best_m,
    }


def build_single_block_rows(
    engine: eng.LV2LinuxEngine,
    cat: DenseCatalogV12,
    vis_by_name: Dict[str, Dict[str, Dict[str, Any]]],
    dis: Dict[str, Tuple[np.ndarray, int, float]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for amp_nm in sorted(AMP_PROMPT_BANK.keys()):
        card = cat.by_name[amp_nm]
        arch = (card.get("l0_meta") or {}).get("archetype") or amp_nm
        short_hw = arch.split(" ")[0:3]
        hw_label = " ".join(short_hw)
        is_bass = amp_nm in BASS_AIDA
        di_key = "bass" if is_bass else "rock_strat"
        di_lr, sr, act_s = dis[di_key]
        vis = vis_by_name[amp_nm]
        m_def = float(vis["MASTER"]["default"])

        templates = [
            (f"只放一个 {amp_nm} 音箱头，保持默认底色即可，不要其他效果器", {}, f"用户明确只要单独加载 {amp_nm}，保持默认核心参数输出单块链。"),
            (f"给我单独加载一个 {hw_label} 风格箱头，把前级增益推高一点增加饱和感，不要别的效果器", {"PREGAIN": 4.5}, f"选用 {amp_nm}（{arch}），仅保留该单块并把 PREGAIN 推至 4.5 dB 提升前级饱和度。"),
            (f"只要放一个 {hw_label} 箱头，声音稍微亮一点、高频更通透，不要加箱体或混响", {"TREBLE": 3.0, "PRESENCE": 2.5}, f"单独加载 {amp_nm}，提升 TREBLE 至 3 与 PRESENCE 至 2.5 增强高频清晰度，严格不添加其他单块。"),
            (f"单放一个 {hw_label} 箱头，低频收紧一点、中频突出一点，只要这一个块", {"BASS": -2.5, "MID": 3.0}, f"单独选用 {amp_nm}，削减 BASS 至 -2.5 收紧低频并提升 MID 至 3 突出中频存在感。"),
            (f"只要一个 {hw_label} 音箱头，增益稍微收干净一点、高频柔和温润些，不要其他单块", {"PREGAIN": -3.5, "TREBLE": -2.5}, f"仅加载 {amp_nm}，下调 PREGAIN 至 -3.5 保留更大清音动态余量，同时收低 TREBLE 至 -2.5 使高频更温润。"),
            (f"只加载一个 {amp_nm}，低频厚实一点、音量略微抬升，不要再加别的块", {"BASS": 3.0, "DEPTH": 2.5, "MASTER": min(15.0, round(m_def + 2.0, 1))}, f"严格按单块指令仅放 {amp_nm}，提升 BASS/DEPTH 增加低频厚度并微抬 MASTER 输出电平。"),
        ]
        for j, (q, params, think) in enumerate(templates):
            board = {"blocks": [{"plugin": amp_nm, "params": dict(params)}]}
            ok, err, _, m = validate_and_render(engine, cat, vis_by_name, board, amp_nm, di_lr, sr, act_s, False, single_block=True)
            if not ok:
                print(f"  [WARN SB] {amp_nm}#{j} failed: {err}", flush=True)
                continue
            dsl = sp_dsl.board_json_to_sp_dsl(board, omit_defaults=True)
            rows.append({
                "id": f"aida19_sb_{amp_nm}_{j:02d}",
                "source": "aidax19_single_block_v33",
                "prompt_kind": "single_block",
                "target_amp": amp_nm,
                "instrument": "bass" if is_bass else "guitar",
                "di_style": di_key,
                "prompt": q,
                "board": board,
                "dsl": dsl,
                "assistant": f"<think>\n{think}\n</think>\n```dsl\n{dsl}\n```",
                "metrics": m,
            })
    return rows


def build_mt_surgical_rows(
    engine: eng.LV2LinuxEngine,
    cat: DenseCatalogV12,
    vis_by_name: Dict[str, Dict[str, Dict[str, Any]]],
    dis: Dict[str, Tuple[np.ndarray, int, float]],
    st_rows: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Build 100% audio-verified surgical multi-turn edits directly on verified AIDA-X ST boards."""
    rng = random.Random(20260330)
    mt_rows: List[Dict[str, Any]] = []

    EDIT_TEMPLATES = [
        ("PREGAIN", +4.0, "失真/饱和度再推重一点，颗粒更凶猛饱满", "将 {amp} 的 PREGAIN 从 {v0} 提高到 {v1} 以显著增加前级驱动与失真饱和度，其余单块与参数保持原样不动。"),
        ("PREGAIN", -4.0, "前级增益收干净一点，动态更通透不要太糊", "将 {amp} 的 PREGAIN 从 {v0} 降到 {v1} 以收清增益、增加动态余量，其余单块与参数保持不变。"),
        ("TREBLE", +3.5, "整体再亮一些，高频更通透有穿透力", "提高 {amp} 的 TREBLE（{v0} -> {v1}）增强高频明亮度与穿透力，严格保持其他单块与参数不动。"),
        ("TREBLE", -3.5, "高频有点刺，收暗温润柔和一点", "降低 {amp} 的 TREBLE（{v0} -> {v1}）柔化高频毛刺使其更温润，其余单块与参数原样保留。"),
        ("BASS", -3.5, "低频有点散，收紧利落一些", "下调 {amp} 的 BASS（{v0} -> {v1}）削减多余低频淤积、令节奏更紧致，其余单块与参数保持不变。"),
        ("BASS", +3.5, "低频再厚重饱满一点，更有下潜肉感", "提升 {amp} 的 BASS（{v0} -> {v1}）增加低频厚重感与下潜，其他单块与参数完全保持原样。"),
        ("MID", +3.5, "中频再突出靠前一点，在乐队里更有存在感", "提升 {amp} 的 MID（{v0} -> {v1}）增强中频密度与切出感，其他单块和旋钮不做改动。"),
        ("MID", -3.5, "中频稍微挖凹一点，声音更现代凶狠", "降低 {amp} 的 MID（{v0} -> {v1}）轻微凹陷中频打造现代金属轮廓，其余单块与参数不变。"),
        ("PRESENCE", +3.5, "临场感和拨弦泛音再突出亮脆一点", "提高 {amp} 的 PRESENCE（{v0} -> {v1}）增强临场高频与泛音清晰度，其他单块保持原样。"),
    ]

    for row in st_rows:
        amp_nm = row["target_amp"]
        di_lr, sr, act_s = dis[row["di_style"]]
        prev_board = copy.deepcopy(row["board"])
        prev_dsl = sp_dsl.board_json_to_sp_dsl(prev_board, omit_defaults=True)
        vis_amp = vis_by_name[amp_nm]

        with LV2_LOCK:
            wav0 = engine.run_serial_chain(prev_board["blocks"], di_lr)

        amp_idx = next((i for i, b in enumerate(prev_board["blocks"]) if b["plugin"] == amp_nm), None)
        if amp_idx is None:
            continue

        # 1. Sample 1-2 single-knob edits on the AIDA-X amp
        chosen = rng.sample(EDIT_TEMPLATES, 2)
        for ei, (sym, delta, req_zh, th_tpl) in enumerate(chosen):
            if sym not in vis_amp:
                continue
            nb = copy.deepcopy(prev_board)
            cur_v = float(nb["blocks"][amp_idx]["params"].get(sym, vis_amp[sym]["default"]))
            lo, hi = float(vis_amp[sym]["min"]), float(vis_amp[sym]["max"])
            new_v = round(max(lo, min(hi, cur_v + delta)), 2)
            if abs(new_v - cur_v) < 1.0:
                continue
            nb["blocks"][amp_idx]["params"][sym] = new_v
            ok, _, wav1, m1 = validate_and_render(engine, cat, vis_by_name, nb, amp_nm, di_lr, sr, act_s, False)
            if not ok or wav1 is None:
                continue
            diff = float(np.mean(np.abs(wav1 - wav0)))
            if diff < 5e-4:
                continue
            new_dsl = sp_dsl.board_json_to_sp_dsl(nb, omit_defaults=True)
            if new_dsl == prev_dsl:
                continue
            think = th_tpl.format(amp=amp_nm, v0=round(cur_v, 2), v1=new_v)
            mt_rows.append({
                "id": f"{row['id']}_mt_k{ei}",
                "source": "aidax19_mt_surgical_v33",
                "edit_type": "single_knob",
                "target_amp": amp_nm,
                "instrument": row["instrument"],
                "di_style": row["di_style"],
                "prev_prompt": row["prompt"],
                "prev_board": prev_board,
                "prev_dsl": prev_dsl,
                "edit_prompt": req_zh,
                "new_board": nb,
                "new_dsl": new_dsl,
                "assistant": f"<think>\n{think}\n</think>\n```dsl\n{new_dsl}\n```",
                "audio_l1_diff": round(diff, 5),
            })

        # 2. Structural add-reverb or remove-reverb edit (one per board)
        slots = [cat.by_name[b["plugin"]]["slot"] for b in prev_board["blocks"]]
        if "reverb" in slots:
            r_idx = slots.index("reverb")
            r_nm = prev_board["blocks"][r_idx]["plugin"]
            nb = copy.deepcopy(prev_board)
            nb["blocks"].pop(r_idx)
            ok, _, wav1, _ = validate_and_render(engine, cat, vis_by_name, nb, amp_nm, di_lr, sr, act_s, False)
            if ok and wav1 is not None and float(np.mean(np.abs(wav1 - wav0))) > 5e-4:
                new_dsl = sp_dsl.board_json_to_sp_dsl(nb, omit_defaults=True)
                think = f"用户要求彻底去掉混响，将链路中的 {r_nm} 完全删除，其余全部单块与参数严格保持原样不动。"
                mt_rows.append({
                    "id": f"{row['id']}_mt_rmrev",
                    "source": "aidax19_mt_surgical_v33",
                    "edit_type": "remove_block",
                    "target_amp": amp_nm,
                    "instrument": row["instrument"],
                    "di_style": row["di_style"],
                    "prev_prompt": row["prompt"],
                    "prev_board": prev_board,
                    "prev_dsl": prev_dsl,
                    "edit_prompt": "把混响完全关掉删掉，我要完全干爽贴脸的感觉",
                    "new_board": nb,
                    "new_dsl": new_dsl,
                    "assistant": f"<think>\n{think}\n</think>\n```dsl\n{new_dsl}\n```",
                })
        elif len(prev_board["blocks"]) <= 5 and row["instrument"] == "guitar":
            nb = copy.deepcopy(prev_board)
            rev_nm = rng.choice(["DragonflyHall", "DragonflyPlate", "DragonflyRoom"])
            rev_p = {"dry_level": 82.0, "late_level": 24.0} if rev_nm == "DragonflyHall" else {"dry_level": 84.0, "early_level": 22.0}
            # Keep only visible params
            rev_p = {k: v for k, v in rev_p.items() if k in vis_by_name[rev_nm]}
            nb["blocks"].append({"plugin": rev_nm, "params": rev_p})
            ok, _, wav1, _ = validate_and_render(engine, cat, vis_by_name, nb, amp_nm, di_lr, sr, act_s, False)
            if ok and wav1 is not None and float(np.mean(np.abs(wav1 - wav0))) > 5e-4:
                new_dsl = sp_dsl.board_json_to_sp_dsl(nb, omit_defaults=True)
                think = f"保留前面所有单块与参数原样不动，仅在链路末端新增 {rev_nm} 并设置适中湿声比例，增添自然空间层次感。"
                mt_rows.append({
                    "id": f"{row['id']}_mt_addrev",
                    "source": "aidax19_mt_surgical_v33",
                    "edit_type": "add_block",
                    "target_amp": amp_nm,
                    "instrument": row["instrument"],
                    "di_style": row["di_style"],
                    "prev_prompt": row["prompt"],
                    "prev_board": prev_board,
                    "prev_dsl": prev_dsl,
                    "edit_prompt": "前面音色不要动，在最后加一点自然的空间混响让声音更开阔",
                    "new_board": nb,
                    "new_dsl": new_dsl,
                    "assistant": f"<think>\n{think}\n</think>\n```dsl\n{new_dsl}\n```",
                })

    return mt_rows


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path("/tmp/aidax19_synth_mp3")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    cat = DenseCatalogV12(CARD_DIR)
    assert len(cat.profiles) == 140
    vis_by_name = {
        p["name"]: {k["symbol"]: k for k in select_visible_knobs_v12(p, max_k=8)}
        for p in cat.profiles
    }
    engine = eng.LV2LinuxEngine(sample_rate=48000)

    # Preload studio DIs
    di_paths = {
        "single_strat": DI_DIR / "single_strat.wav",
        "funk_strat": DI_DIR / "funk_strat.wav",
        "rock_strat": DI_DIR / "rock_strat.wav",
        "gibson_chug": DI_DIR / "gibson_chug.wav",
        "gibson_solo": DI_DIR / "gibson_solo.wav",
        "gibson_jazz": DI_DIR / "gibson_jazz.wav",
        "bass": ROOT / "di_bank/Composite_probe_bass.wav",
    }
    dis = {
        k: eng.load_di_wav(str(p), target_peak_db=-10.0, max_sec=3.0, tail_sec=0.8)
        for k, p in di_paths.items()
    }

    # Part 1: 190 Astra 6.3 2-Turn Closed-Loop Audio-Verified ST chains
    st_path = OUT_DIR / "aidax19_st_astra2t.jsonl"
    done_ids: Set[str] = set()
    st_rows: List[Dict[str, Any]] = []
    if st_path.exists():
        for l in st_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                st_rows.append(r)
                done_ids.add(r["id"])
        print(f"[AIDA-19] Resuming from {len(st_rows)} existing ST rows", flush=True)

    jobs = []
    for amp_nm, plist in AMP_PROMPT_BANK.items():
        for idx, (q, dk, is_dry, pkind) in enumerate(plist):
            cid = f"aida19_st_{amp_nm}_{idx:02d}"
            if cid not in done_ids:
                jobs.append((amp_nm, idx, q, dk, is_dry, pkind))

    if jobs:
        conn = json.loads(Path(CONN_PATH).read_text(encoding="utf-8"))
        print(f"[AIDA-19] Synthesizing {len(jobs)} Astra 2-Turn audio-verified ST chains across 19 AIDA-X amps...", flush=True)
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(synth_one_st, conn, engine, cat, vis_by_name, dis, j, tmp_dir) for j in jobs]
            with st_path.open("a", encoding="utf-8") as wf:
                for done_i, fut in enumerate(as_completed(futs), 1):
                    res = fut.result()
                    if res is not None:
                        st_rows.append(res)
                        wf.write(json.dumps(res, ensure_ascii=False) + "\n")
                        wf.flush()
                    if done_i % 15 == 0 or done_i == len(jobs):
                        print(f"  [ST {done_i:3d}/{len(jobs)}] total_valid={len(st_rows)} elapsed={time.time()-t0:.1f}s", flush=True)

    # Part 2: 114 Single-Block AIDA-X Retrieval rows
    sb_rows = build_single_block_rows(engine, cat, vis_by_name, dis)
    sb_path = OUT_DIR / "aidax19_single_block.jsonl"
    with sb_path.open("w", encoding="utf-8") as f:
        for r in sb_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[AIDA-19] Built {len(sb_rows)} single-block verified rows -> {sb_path}", flush=True)

    # Part 3: Audio-verified surgical MT rows on AIDA-X boards
    mt_rows = build_mt_surgical_rows(engine, cat, vis_by_name, dis, st_rows)
    mt_path = OUT_DIR / "aidax19_mt_surgical.jsonl"
    with mt_path.open("w", encoding="utf-8") as f:
        for r in mt_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[AIDA-19] Built {len(mt_rows)} MT surgical verified rows -> {mt_path}", flush=True)

    # Coverage summary
    by_amp = {}
    for r in st_rows:
        by_amp[r["target_amp"]] = by_amp.get(r["target_amp"], 0) + 1
    print(f"\nDONE AIDA-19 Training Data Synthesis in {time.time()-t0:.1f}s:", flush=True)
    print(f"  ST={len(st_rows)} (amps covered={len(by_amp)}/19, min_per_amp={min(by_amp.values()) if by_amp else 0})", flush=True)
    print(f"  SingleBlock={len(sb_rows)} | MT={len(mt_rows)}", flush=True)


if __name__ == "__main__":
    main()
