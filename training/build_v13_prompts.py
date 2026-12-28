#!/usr/bin/env python3
"""Build Zero-Leakage V13 Studio-Taste Single-Turn Prompt Bank (2,200 diverse prompts).

Combines:
  - 1,000 stratified real prompts from `train_single_turn.jsonl` (zero overlap with val/test boards or texts).
  - 1,200 targeted studio-grade prompts covering all weak spots uncovered by blind-ear audits:
      * Modern Metal / Djent dry in-your-face palm-mute (CollisionDrive/GxMetalAmp/GxCabMesa/abGate)
      * Explicit multi-FX compound requests (Chorus + Delay + Reverb, Funk Comp + Wah/Chorus, Ambient Shimmer)
      * Authentic Dedicated Electric Bass styles (Clean, Slap, Pick Overdrive, Fuzz/Octaver -> GxCabBass15/SVT/VBass/Alembic)
      * Warm Thick Fuzz (Big Muff / Sun Face / Vintage Fuzz) & J-Rock / British Classic Rock / Blues Clean
      * Strict Negative-Exclusion prompts (no reverb / no delay / no chorus / dry / clean)

Every prompt is annotated with deterministic `req_slots` and `forbid_slots` for the V13 LV2 Hard Gate!
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

ROOT = Path("/data/local/guitar_oia_train")
V8_DIR = ROOT / "dataset/v8_multiturn_sp_dsl"
V10_PROBE = ROOT / "dataset/packed_qwen06b_v10_card_sp/test_v10_bugfix_probe.jsonl"
OUT_PATH = ROOT / "dataset/v13_studio_data/prompts_2200.jsonl"


def extract_prompt_constraints(prompt: str, instrument: str) -> Dict[str, Any]:
    """Deterministically extract explicit positive slot requirements and negative exclusions from Chinese/EN prompt."""
    p = prompt.strip()
    pl = p.lower()
    req: Set[str] = set()
    forbid: Set[str] = set()

    # Negative exclusions first (avoid false-positive reqs!)
    neg_rev_re = r"(不要|别加|别带|无|禁用|去掉|切忌|不需要|不加|不含|拒绝)[^，。；\n]{0,8}(混响|reverb|空间感|空间效果|回响|残响)"
    neg_del_re = r"(不要|别加|别带|无|禁用|去掉|切忌|不需要|不加|不含|拒绝)[^，。；\n]{0,8}(延迟|回声|delay|echo|空间效果)"
    neg_cho_re = r"(不要|别加|别带|无|禁用|去掉|切忌|不需要|不加|不含|拒绝)[^，。；\n]{0,8}(合唱|chorus|调制|移相|phaser)"
    neg_wah_re = r"(不要|别加|别带|无|禁用|去掉|切忌|不需要|不加|不含|拒绝)[^，。；\n]{0,8}(哇音|wah|八度|octav)"
    neg_dist_re = r"(不要|别加|别带|无|零|禁止)[^，。；\n]{0,6}(失真|过载|法兹|破音|fuzz|distortion)"

    if re.search(neg_rev_re, pl) or any(w in p for w in ("纯干爽", "纯干声", "干爽贴脸", "完全干爽", "无混响", "零混响", "没有混响", "别加任何空间")):
        forbid.add("reverb")
    if re.search(neg_del_re, pl) or any(w in p for w in ("无延迟", "不要延迟", "没有延迟", "别加任何空间")):
        forbid.add("delay")
    if re.search(neg_cho_re, pl) or any(w in p for w in ("无合唱", "不要合唱", "没有合唱")):
        forbid.add("chorus")
    if re.search(neg_wah_re, pl):
        forbid.add("wah")
    if re.search(neg_dist_re, pl):
        forbid.add("heavy_drive")

    # Strip negated clauses before checking positive requirements
    p_pos = re.sub(r"(不要|别加|别带|切忌|不需要|不加|不含|无|没有|拒绝)[^，。；\n]{0,14}", "", pl)

    if any(w in p_pos for w in ("合唱", "chorus", "tri-chorus", "ce-1", "jc-120")):
        if "chorus" not in forbid:
            req.add("chorus")
    if any(w in p_pos for w in ("移相", "相位", "phaser")):
        req.add("phaser")
    if any(w in p_pos for w in ("颤音", "tremolo")):
        req.add("tremolo")
    if any(w in p_pos for w in ("哇音", "autowah", "auto-wah", "wah")):
        if "wah" not in forbid:
            req.add("wah")
    if any(w in p_pos for w in ("八度", "octaver", "octave")):
        req.add("octaver")
    if any(w in p_pos for w in ("延迟", "回声", "delay", "echo", "slapback", "乒乓", "space echo", "磁带延迟")):
        if "delay" not in forbid:
            req.add("delay")
    if any(w in p_pos for w in ("混响", "reverb", "板式", "大厅", "房间混响", "shimmer", "闪光混响", "教堂")):
        if "reverb" not in forbid:
            req.add("reverb")
    if any(w in p_pos for w in ("压缩", "comp", "压实动态", "slap", "拍弦", "放克切音")):
        req.add("comp")
    if any(w in p_pos for w in ("法兹", "fuzz", "big muff", "muff", "毛绒失真")):
        req.add("fuzz")
    if any(w in p_pos for w in ("噪声门", "降噪门", "gate", "闷音", "djent")):
        req.add("gate")

    return {
        "instrument": "bass" if "bass" in instrument.lower() else "guitar",
        "req_slots": sorted(req),
        "forbid_slots": sorted(forbid),
    }


def _gen_targeted_prompts(rng: random.Random) -> List[Dict[str, Any]]:
    """Generate 1,200 high-value diverse studio-grade prompts across 8 targeted categories."""
    out: List[Dict[str, Any]] = []

    def _add(cat: str, inst: str, style: str, text: str):
        c = extract_prompt_constraints(text, inst)
        out.append({
            "source": f"targeted_{cat}",
            "style_bucket": style,
            "instrument_family": "electric bass" if inst == "bass" else "electric guitar",
            "prompt": text,
            **c,
        })

    # 1. Modern Metal / Djent / Tight Palm-Mute Dry (160)
    m_open = ["紧实凶猛的现代金属闷音", "Djent 风格极紧低频节奏金属", "美式 Rectifier 风格厚重重金属节奏", "现代核类低频刀切感金属闷音",
              "高速 Thrash 金属锐利切割节奏", "现代前卫金属清晰分离度高增益", "硬核朋克凶悍贴脸高增益节奏", "现代金属主音歌唱感高增益"]
    m_mid = ["低频切得干脆利落绝不浑浊", "中频有侵略性咬劲、拨弦颗粒分明", "前级加推子和噪声门压住底噪", "高频穿透但不刺耳毛刺",
             "重拨闷音爆发力极强、收尾干脆", "和弦分解在高增益下依然清晰不糊", "带强劲的 4x12 封闭箱体冲击力"]
    m_end = ["，干爽贴脸不要混响", "，保持完全干爽，不要混响也不要延迟", "，绝不加任何空间效果", "，只挂极微弱房间临场感不要大混响",
             "，不要混响，加噪声门收紧停顿", "，加一点点克制短延迟托住主音延音但不要混响"]
    for i in range(160):
        t = f"{rng.choice(m_open)}，{rng.choice(m_mid)}{rng.choice(m_end)}"
        _add("modern_metal", "guitar", "guitar_high_gain", t)

    # 2. Explicit Chorus Clean & Multi-FX Compound (160)
    c_open = ["80年代复古合唱清音电吉他", "清澈开阔的 City-Pop 合唱清音", "温暖晶莹的爵士融合合唱清音", "Dream-Pop 梦幻浓厚三声部合唱清音",
              "经典 JC-120 风格立体声合唱清音", "流行抒情清亮通透带合唱电吉他", "放克流行清脆带细腻合唱的分解和弦", "复古英伦 Indie 清音合唱"]
    c_mid = ["拨弦清脆有颗粒感、低频干净不糊", "中低频温润饱满、高频圆润不刺耳", "加温和压缩让分解和弦颗粒均匀有延音", "保留自然轻重动态，合唱声场宽阔立体"]
    c_fx = ["，带一点点立体声延迟和板式混响", "，搭配温暖磁带延迟和自然房间混响", "，配轻度压缩与清透大厅混响",
            "，只要细腻合唱和轻微板式混响，不要延迟", "，带明显合唱流动感，不要混响保持贴脸清晰", "，加模拟延迟和绵密板式混响"]
    for i in range(160):
        t = f"{rng.choice(c_open)}，{rng.choice(c_mid)}{rng.choice(c_fx)}"
        _add("chorus_clean", "guitar", "guitar_ambient_mod", t)

    # 3. Ambient / Post-Rock / Shoegaze / Shimmer (140)
    a_open = ["幽深空灵的后摇氛围清音", "Shoegaze 梦幻洗墙空间电吉他", "带 Shimmer 闪光泛音的宽广教堂氛围清音", "复古迷幻移相扫动空间清音",
              "电影配乐感飘渺磁带延迟清音", "Pink Floyd 式开阔立体声主音清音", "缓慢呼吸感的相位与颗粒延迟氛围音色"]
    a_mid = ["低中频圆润温暖、高频柔和丝滑", "拨弦保留清晰轮廓的同时尾音层层晕染", "用压缩托住绵长延音，避免拨弦突兀", "带缓慢起伏的调制流动感"]
    a_end = ["，加宽阔大厅混响与同步延迟", "，搭配 Shimmer 混响与温暖调制延迟", "，带明显移相扫动与长尾混响", "，配颗粒延迟与绵密混响尾音", "，带经典合唱、立体声回声和宽大混响"]
    for i in range(140):
        t = f"{rng.choice(a_open)}，{rng.choice(a_mid)}{rng.choice(a_end)}"
        _add("ambient_postrock", "guitar", "guitar_ambient_mod", t)

    # 4. Blues / Funk / American Clean & Edge-of-Breakup (160)
    b_open = ["John Mayer 风格温暖通透美式清音", "SRV 风格粗犷动态布鲁斯临界破音", "Cory Wong 风格极致紧致放克切音", "Nile Rodgers 式玻璃感清脆放克清音",
              "经典 Fender Twin 2x12 晶莹美式清音", "温暖爵士木质感圆润清音和弦", "复古布鲁斯箱头推过载独奏", "放克灵魂乐包络自动哇音律动"]
    b_mid = ["轻拨清澈干净、重拨冒出温暖电子管颗粒", "压缩收得紧致利落、扫弦切音弹性十足", "低频紧实不浑浊、高频明亮清脆有玻璃感", "中频饱满木质感强、动态响应极灵敏"]
    b_end = ["，加一点点清透板式混响", "，搭配自然短房间混响，别太湿", "，加明显自动哇音与紧致压缩，不要混响", "，带极轻微暖房间混响和压缩",
             "，保持干爽靠前不要混响", "，带复古电子管颤音与温暖板式混响", "，加一点点短促 Slapback 回声"]
    for i in range(160):
        t = f"{rng.choice(b_open)}，{rng.choice(b_mid)}{rng.choice(b_end)}"
        _add("blues_funk_clean", "guitar", "guitar_clean", t)

    # 5. British Classic Rock & J-Rock Crunchy Overdrive (160)
    r_open = ["日系摇滚 J-Rock 爽脆 Crunchy 过载", "英伦经典 Plexi 1959 复古摇滚过载", "Marshall JCM800 80年代硬摇滚节奏", "Vox AC30 英伦独立摇滚钟鸣过载",
              "流行朋克紧致有力的主节奏过载", "经典摇滚主音顺滑长延音过载", "美式车库摇滚粗粝砂砾感中度过载", "动态极佳的 OCD/TS9 推箱头摇滚过载"]
    r_mid = ["中频突出有咬劲、重拨砂砾感足且轻拨留得住轮廓", "低频收紧不散、高频亮而不刺", "拨弦瞬态利落、扫弦分离度极佳", "电子管饱和圆润饱满、延音自然歌唱"]
    r_end = ["，干爽靠前不要混响", "，只加极克制短房间混响别盖住琴声", "，配一点点短延迟托住主音，不要大混响", "，不要合唱也不要延迟，突出原汁原味箱头质感", "，带轻微板式混响增加现场临场感"]
    for i in range(160):
        t = f"{rng.choice(r_open)}，{rng.choice(r_mid)}{rng.choice(r_end)}"
        _add("british_jrock", "guitar", "guitar_overdrive_rock", t)

    # 6. Warm Thick Fuzz / Stoner / Psych (120)
    f_open = ["温暖厚实的 Big Muff 墙式法兹节奏", "复古锗管 Fuzz Face 暖绒毛主音", "Stoner Rock 沉重厚实低中频法兹", "迷幻摇滚厚法兹配磁带回声",
              "Indie 摇滚圆润厚实不刺耳的法兹主音", "经典英伦 Tone Bender 颗粒感法兹过载"]
    f_mid = ["低中频饱满扎实、绝不单薄刺耳或发尖", "高频适度滚降收敛，保持厚重毛绒延音", "保留一定拨弦起音轮廓，压缩感不过重", "失真壁厚实连贯、单音延奏富有歌唱性"]
    f_end = ["，保持干爽居中不要混响", "，搭配层层叠叠的磁带回声与克制板式混响", "，不要合唱和移相，突出厚实法兹本体", "，不要哇音和八度，配轻微房间混响", "，加一点点深沉延迟增强迷幻空间"]
    for i in range(120):
        t = f"{rng.choice(f_open)}，{rng.choice(f_mid)}{rng.choice(f_end)}"
        _add("thick_fuzz", "guitar", "guitar_fuzz", t)

    # 7. Dedicated Electric Bass (ALL 4 Styles, 180)
    bs_templates = [
        ("bass_clean", "温暖厚实的复古清音电贝斯，低频圆润扎实有下潜，中频自然清晰，轻度压缩稳住动态，保持干爽居中不要混响"),
        ("bass_clean", "现代流行棚录清音电贝斯，指弹颗粒分明、拨弦弹性好、高频通透不闷，配 15 寸贝斯箱体与温和压缩，不要混响"),
        ("bass_clean", "Alembic 电子管前级风格高端清音贝斯，低频深沉饱满、音符分离度极佳、动态顺滑，保持干爽不要任何空间效果"),
        ("bass_clean", "雷鬼/Dub 风格超厚实低频贝斯，高频大幅收敛柔和、低频圆滚有弹性、温和压缩收住尾音，不要失真"),
        ("bass_clean", "放克拍弦 Slap 电贝斯，压缩收得紧致有弹跳感，中频微带鼻音咬劲，勾弦清脆有金属颗粒感，不要混响"),
        ("bass_clean", "Marcus Miller 风格亮脆 Slap 电贝斯，低频扎实弹韧、高频清脆爆发力强，加压缩器控制动态，保持干爽贴脸"),
        ("bass_grit_fx", "Ampeg SVT 经典摇滚拨片过载电贝斯，低频厚实有分量、中频透出温热粗粝咆哮感、高频收敛不刺耳，干爽居中不要混响"),
        ("bass_grit_fx", "朋克/硬摇滚凶猛拨片失真贝斯，起音冲劲十足、中频砂砾咬劲突出、同时守住扎实低频支撑，加压缩且不要混响"),
        ("bass_grit_fx", "现代金属紧实过载电贝斯，清晰拨片金属撞击感与饱和低中频咆哮兼备，加噪声门和压缩收紧停顿，不要混响"),
        ("bass_grit_fx", "厚重毛绒法兹电贝斯，保留饱满低频下潜同时裹上浓厚失真颗粒，高频柔和不刺耳，干爽有力不要混响"),
        ("bass_grit_fx", "Muse 风格合成器感厚重八度法兹电贝斯，加模拟降八度与厚实失真，低频震撼凝聚，不要混响"),
        ("bass_grit_fx", "80年代后朋克合唱电贝斯，清晰拨片起音搭配立体声合唱流动感，低频依然稳固紧实，不要大混响"),
        ("bass_grit_fx", "放克灵魂乐自动哇音电贝斯，弹跳感十足的包络滤波配上紧致压缩与温润低频，不要混响"),
    ]
    bs_mods = ["", "，低频再饱满一点", "，起音更干脆有冲劲", "，中频更靠前突出", "，整体更暖厚顺滑", "，动态控制更稳更均匀"]
    for i in range(180):
        st_b, base_t = bs_templates[i % len(bs_templates)]
        mod = bs_mods[(i // len(bs_templates)) % len(bs_mods)]
        _add("bass_studio", "bass", st_b, base_t + mod)

    # 8. Strict Negative-Exclusion & Short Colloquial L1/L2 (120)
    short_specs = [
        ("guitar", "guitar_clean", "来个暖厚清音，不要混响"),
        ("guitar", "guitar_clean", "来个晶莹剔透的合唱清音"),
        ("guitar", "guitar_clean", "清脆放克切音，要压缩，不要混响"),
        ("guitar", "guitar_overdrive_rock", "要干爽靠前的英式摇滚过载，别加任何空间效果"),
        ("guitar", "guitar_overdrive_rock", "日系摇滚清脆过载，只要箱头和推子，不要混响和延迟"),
        ("guitar", "guitar_high_gain", "紧实凶猛的现代金属闷音，干爽贴脸不要混响"),
        ("guitar", "guitar_high_gain", "高增益主音，带一点点延迟托延音，不要合唱和移相"),
        ("guitar", "guitar_fuzz", "厚实温暖的大法兹，不要哇音也不要合唱"),
        ("guitar", "guitar_ambient_mod", "空灵清音，必须带合唱、延迟和宽广混响"),
        ("guitar", "guitar_ambient_mod", "复古颤音加板式混响的布鲁斯清音，不要失真"),
        ("bass", "bass_clean", "来个干净厚实的清音贝斯，不要混响"),
        ("bass", "bass_grit_fx", "带点温热电子管过载颗粒的摇滚贝斯，不要任何空间效果"),
    ]
    short_var = ["", "，手感要自然", "，拨弦细节要清楚", "，低频紧实不糊", "，高频不刺耳", "，声音靠前有质感", "，音色立体饱满", "，动态起伏保留好", "，适合节奏演奏", "，适合主音独奏"]
    for i in range(120):
        inst, st_b, base_t = short_specs[i % len(short_specs)]
        _add("neg_and_colloquial", inst, st_b, base_t + short_var[(i // len(short_specs)) % len(short_var)])

    rng.shuffle(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train-real", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--out", default=str(OUT_PATH))
    args = ap.parse_args()

    rng = random.Random(args.seed)

    # Collect ALL forbidden board IDs and exact val/test prompt texts (zero leakage!)
    forbidden_bids: Set[str] = set()
    forbidden_texts: Set[str] = set()
    for fn in ("val_single_turn.jsonl", "test_single_turn.jsonl", "val_multi_turn.jsonl", "test_multi_turn.jsonl",
               "test_if_mt_v8_probe.jsonl", "test_kturn_v8_probe.jsonl"):
        p = V8_DIR / fn
        if not p.exists():
            continue
        for line in p.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            for k in ("board_id", "source_board_id"):
                if r.get(k):
                    forbidden_bids.add(str(r[k]))
            if r.get("user_prompt"):
                forbidden_texts.add(r["user_prompt"].strip())
    if V10_PROBE.exists():
        for line in V10_PROBE.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if r.get("source_board_id"):
                    forbidden_bids.add(str(r["source_board_id"]))

    # Stratified sample 1,000 clean real prompts from train_single_turn.jsonl
    by_bucket: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    seen_texts = set(forbidden_texts)
    for line in (V8_DIR / "train_single_turn.jsonl").open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        bid = str(r.get("board_id") or "")
        txt = str(r.get("user_prompt") or "").strip()
        if not txt or bid in forbidden_bids or txt in seen_texts:
            continue
        seen_texts.add(txt)
        by_bucket[r.get("style_bucket", "other")].append(r)

    for k in by_bucket:
        rng.shuffle(by_bucket[k])

    real_rows: List[Dict[str, Any]] = []
    buckets = sorted(by_bucket.keys())
    bi = 0
    while len(real_rows) < args.n_train_real and any(by_bucket[b] for b in buckets):
        b = buckets[bi % len(buckets)]
        if by_bucket[b]:
            r = by_bucket[b].pop()
            inst = r.get("instrument_family", "electric guitar")
            txt = r["user_prompt"].strip()
            c = extract_prompt_constraints(txt, inst)
            real_rows.append({
                "source": "train_real_v8",
                "orig_sample_id": r.get("sample_id", ""),
                "style_bucket": r.get("style_bucket", "other"),
                "instrument_family": inst,
                "prompt": txt,
                **c,
            })
        bi += 1

    targeted = [x for x in _gen_targeted_prompts(rng) if x["prompt"].strip() not in seen_texts]
    all_prompts = real_rows + targeted
    rng.shuffle(all_prompts)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        for idx, row in enumerate(all_prompts):
            row["pid"] = f"v13p_{idx:05d}"
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats = {
        "total_prompts": len(all_prompts),
        "n_real": len(real_rows),
        "n_targeted": len(targeted),
        "by_instrument": dict(Counter(r["instrument"] for r in all_prompts)),
        "by_source": dict(Counter(r["source"] for r in all_prompts)),
        "req_slot_counts": dict(Counter(s for r in all_prompts for s in r["req_slots"])),
        "forbid_slot_counts": dict(Counter(s for r in all_prompts for s in r["forbid_slots"])),
        "zero_leakage_forbidden_bids": len(forbidden_bids),
    }
    (out_p.parent / "prompts_manifest.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
