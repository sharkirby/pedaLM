#!/usr/bin/env python3
"""Build Full 4-Layer `Card-Psycho v2.5` profiles for ALL 113 commercial Neural DSP modules.

Upgrades the bare 2-layer NDSP-113 profiles (`cards_ndsp113/profiles_psycho.jsonl`) into
100% Clean-121 `cards_v25` schema parity:
  1. Injects `_thd24` and `_thd36` (empirical THD% at -24 dBFS & -36 dBFS nominal guitar input)
     into `default_psycho` so `TopIndex` amp gain tiering cleanly separates Clean / Crunch / High-Gain!
  2. Synthesizes strictly DSP-telemetry-grounded Layer-0 structured metadata (`l0_meta`:
     `archetype`, `styles`, `artists` + compact `l0_desc`) AND brand-scrubbed Layer-1 subjective
     psychoacoustic listening prose (`l1_audio_prose`, `l1_best_role`) via `gpt-6.3-astra`
     (through local Clash proxy `http://127.0.0.1:7890`) in parallel batches with resumable cache.
  3. Preserves `cards_ndsp113/` untouched and writes the full 4-layer catalog into
     `/data/local/guitar_oia_train/card_pipeline/out/cards_ndsp113_v25/profiles_psycho.jsonl`.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "card_pipeline", ROOT / "scripts"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dense_catalog_v12 import render_card_v12  # type: ignore
from ndsp_real_hw_names import NDSP_TO_REAL_HW  # type: ignore

CONN_PATH = ROOT / ".astra_channel_conn.json"
PROXY_URL = "http://127.0.0.1:7890"
MODEL_NAME = "gpt-6.3-astra"

IN_DIR = ROOT / "card_pipeline/out/cards_ndsp113"
OUT_DIR = ROOT / "card_pipeline/out/cards_ndsp113_v25"

# Scrub any brand / hardware / artist names from L1 subjective psychoacoustic prose
_L1_BRAND_SCRUB_RE = re.compile(
    r"\b(?:Fender|Marshall|Vox|AC30|Plexi|JCM\s*800|Mesa|Boogie|Rectifier|JP-?2C|Lone\s*Star|"
    r"Soldano|SLO-?100|Peavey|5150|Invective|Dumble|Two-?Rock|Matchless|DC-?30|Bogner|Shiva|"
    r"Victory|Kraken|V30|Vibroverb|Twin|Ampeg|SVT|Ibanez|Tube\s*Screamer|TS-?9|TS-?808|TS-?10|"
    r"Maxon|Klon|Centaur|Timmy|Big\s*Muff|ProCo|RAT|1981|DRV|Boss|DS-?1|SD-?1|HM-?2|MT-?2|"
    r"Fulltone|OCD|Wampler|Ego|Keeley|Katana|EHX|Q-?Tron|Mu-?Tron|Dunlop|Cry\s*Baby|JP95|"
    r"Way\s*Huge|Aqua-?Puss|Diamond|Jan\s*Ray|Vemuram|Browne|Protein|Strymon|Flint|Horizon|"
    r"Precision\s*Drive|Roland|RE-?201|Dimension\s*D|TC\s*Electronic|2290|1210|SCF|Neve|"
    r"Origin\s*Effects|SlideRIG|Neural\s*DSP|Archetype|Cory\s*Wong|John\s*Mayer|Mateus\s*Asato|"
    r"Misha\s*Mansoor|Nolly|Getgood|John\s*Petrucci|Rabea\s*Massaad|Ndsp[A-Za-z0-9_]+)\b",
    re.I,
)

SLOT_ZH = {
    "amp": "箱头/前级",
    "cab": "箱体模拟",
    "drive": "过载/失真/法兹",
    "comp": "动态压缩器",
    "gate": "噪声门",
    "eq_filter": "均衡/滤波器",
    "reverb": "混响",
    "delay": "延迟/回声",
    "mod_pitch": "调制/移调/合成效果器",
}


def _build_device_prompt(prof: Dict[str, Any], tel: Dict[str, Any]) -> str:
    slot = prof["slot"]
    slot_zh = SLOT_ZH.get(slot, slot)
    ch = "立体声" if int(prof["io"]["out"]) > 1 else "单声道"
    dp = prof.get("default_psycho") or {}
    tags = "、".join(prof.get("character_tags") or [])
    resp = tel.get("resp_db") or {}
    resp_str = ", ".join(f"{k}:{v:+.1f}dB" for k, v in resp.items()) if resp else "无"
    knobs_str = ", ".join(
        f"{k['symbol']}({k.get('axis_label') or ''}{'↑' if k.get('direction',0)>0 else ('↓反' if k.get('direction',0)<0 else '↕')})"
        for k in prof.get("knobs", [])
        if k.get("audible")
    )[:260]

    is_utility = slot in ("gate",) or prof["name"] in ("NdspTranspose", "NdspDoubler", "NdspGraphicEQ9", "NdspParametricEQ4")
    artist_rule = (
        "对于纯工具型设备（噪声门、通用均衡、移调、双轨加倍器），`artists` 可写空字符串 `\"\"`。"
        if is_utility
        else "填写 2–4 个在真实录音室中标志性使用该类硬件原型的经典吉他手/乐队路线（英文名+简洁中文定位，例如 `John Mayer/SRV/Stevie Ray Vaughan 复古美式清音布鲁斯路线` 或 `Periphery/Bulb/Killswitch Engage 现代Djent紧致金属路线`），禁止胡编不存在的乐手。"
    )

    return f"""你是顶级吉他录音棚音色工程师，正在为一款商业吉他效果器模块编制《Card-Psycho v2.5 硬件心理声学卡片》，使其格式与风格完全对齐我们的标准卡片规范。

## 待建卡硬件的真实规格与实测声学遥测（48 kHz 实测）
- 硬件原型名：{tel.get('real_hw_name')}（官方名：{tel.get('official_name')}）
- 硬件电路原型：{tel.get('hardware_model')}
- 原始简介：{tel.get('l0_desc')}
- 槽位与声道：{slot_zh}（{tel.get('fx_subgroup') or slot}） | {ch}
- 实测三电平谐波失真 THD：-36dBFS={tel.get('thd_36')}% | -24dBFS(标准拨弦)={tel.get('thd_24')}% | -12dBFS(重拨峰值)={tel.get('thd_12')}% | 偶/奇次谐波比={tel.get('even_odd')}
- 实测 6 频段频响偏移：{resp_str}
- 实测动态与空间：增益={tel.get('gain_db'):+.1f}dB | 压缩斜率={tel.get('comp_slope')} | 压缩量={tel.get('dyn_gr_db'):.1f}dB | 尾音电平={tel.get('tail_db'):.1f}dB | RT60={tel.get('rt60_s')}s | 回声延迟={tel.get('echo_ms')}ms | 调幅={tel.get('am_depth_db')}dB | 调频={tel.get('fm_cents')}cents | 声场宽度={tel.get('width')}
- 实测电吉他 DI 听感特征：质心={tel.get('di_centroid_hz')}Hz | 波峰因数={tel.get('di_crest_db')}dB | 客观标签=[{tags}]
- 实测核心可听旋钮：{knobs_str}

## 参考样例（严格对齐以下紧凑格式与文风）
样例1（重型金属箱头）：
{{"archetype": "高增益美式重金属箱头（自带箱体滚降）", "styles": "重金属/激流金属/死亡金属/现代高增益节奏与Solo", "artists": "Metallica/Pantera/Megadeth 重金属路线", "l1_audio_prose": "低频肥厚绵实，中频带沙哑咬劲，高频收圆，尾音挂着细密的毛边", "l1_best_role": "现代重型高增益节奏与Solo"}}
样例2（复古美式清音箱头）：
{{"archetype": "Fender Blues Junior 风格美式电子管小箱头", "styles": "布鲁斯/清音微破/放克/爵士/独立摇滚", "artists": "John Mayer/SRV/BB King 暖清音微破路线", "l1_audio_prose": "低弦厚暖带绵密的颗粒感，中频圆润，拨弦尖峰收敛，尾音压得很实", "l1_best_role": "清音微破底色或暖厚布鲁斯节奏"}}
样例3（板式混响）：
{{"archetype": "明亮致密经典金属板式混响", "styles": "流行/放克/布鲁斯/摇滚全能清晰不浑浊混响", "artists": "John Mayer/现代棚录清晰板式路线", "l1_audio_prose": "拨弦清脆有弹性，低音厚润，琴声两侧漾开一层短促柔和的回响", "l1_best_role": "全能棚录清晰空间铺底"}}

## 输出要求（仅输出一个合法 JSON 对象，5 个字段）
1. `archetype`（10–26汉字，可含经典真实硬件型号如 Peavey 5150 / Soldano SLO-100 / Fender Vibroverb / Klon Centaur / Matchless DC30 / Mesa JP-2C / Marshall JCM800）：精准一句话说明硬件原型与定位，不要写“Archetype XXX 插件自带”之类的软件套话！
2. `styles`（12–30汉字，用 `/` 分隔 3–6 个最契合的音乐风格/演奏场景，例如 `现代Djent/前卫金属/高增益闷音/主音Solo` 或 `放克切音/流行清音/Neo-Soul/布鲁斯微破`）。
3. `artists`：{artist_rule}
4. `l1_audio_prose`（22–40汉字，**严格依据上方实测声学数据**描写纯听感质地：高频明暗/玻璃感/毛刺、中频凸起或凹陷、低频紧实或肥暖、失真颗粒/线性度、动态压实或开放、空间/延迟/调制的真实尾音与宽度）。**严格禁令**：`l1_audio_prose` 中严禁出现任何品牌名、型号名、插件名或人名！
5. `l1_best_role`（8–16汉字）：纯听感角度说明最佳音色角色（严禁品牌名）。

仅输出 JSON："""


def _call_astra_json(conn: Dict[str, str], prompt: str) -> Dict[str, str]:
    url = conn["url"].rstrip("/") + "/v1/chat/completions"
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": PROXY_URL, "https": PROXY_URL})
    )
    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_tokens": 360,
    }
    last_err = ""
    for attempt in range(6):
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {conn['key']}",
                "Content-Type": "application/json",
                "User-Agent": "curl/8.0",
            },
        )
        try:
            with opener.open(req, timeout=90) as r:
                data = json.loads(r.read().decode("utf-8"))
            txt = (data["choices"][0]["message"].get("content") or "").strip()
            m = re.search(r"\{.*\}", txt, flags=re.S)
            if not m:
                raise ValueError(f"No JSON found in: {txt[:160]}")
            obj = json.loads(m.group(0))
            arch = str(obj.get("archetype") or "").strip()
            styles = str(obj.get("styles") or "").strip()
            artists = str(obj.get("artists") or "").strip()
            prose = _L1_BRAND_SCRUB_RE.sub("该设备", str(obj.get("l1_audio_prose") or "").strip())
            role = _L1_BRAND_SCRUB_RE.sub("该设备", str(obj.get("l1_best_role") or "").strip())
            prose = re.sub(r"\s+", "", prose)
            role = re.sub(r"\s+", "", role)
            if len(arch) >= 4 and len(styles) >= 4 and len(prose) >= 12:
                return {
                    "archetype": arch[:48],
                    "styles": styles[:52],
                    "artists": artists[:64],
                    "l1_audio_prose": prose[:68],
                    "l1_best_role": role[:30],
                }
            raise ValueError(f"Short fields: {obj}")
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:200]
            last_err = f"HTTP {e.code}: {body}"
            if e.code in (429, 500, 502, 503, 504) and attempt < 5:
                time.sleep(min(15.0, 2.0 * (1.5 ** attempt)))
                continue
            time.sleep(1.5)
        except Exception as e:
            last_err = repr(e)
            if attempt < 5:
                time.sleep(min(10.0, 1.5 * (attempt + 1)))
                continue
    raise RuntimeError(f"Astra JSON synthesis failed after retries: {last_err}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", type=Path, default=IN_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    profs = [
        json.loads(l)
        for l in (args.in_dir / "profiles_psycho.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    tel_map: Dict[str, Dict[str, Any]] = json.loads(
        (args.in_dir / "ndsp113_dsp_telemetry.json").read_text(encoding="utf-8")
    )
    assert len(profs) == 113 and len(tel_map) == 113, f"Expected 113 profiles & telemetry, got {len(profs)} / {len(tel_map)}"

    cache_path = args.out_dir / "astra_v25_cache.jsonl"
    cache: Dict[str, Dict[str, str]] = {}
    if cache_path.exists():
        for l in cache_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                row = json.loads(l)
                cache[row["name"]] = row

    todo = [p for p in profs if p["name"] not in cache]
    print(f"[NDSP-113 Full v2.5] total={len(profs)}, cached={len(cache)}, todo={len(todo)}", flush=True)

    if todo:
        conn = json.loads(CONN_PATH.read_text(encoding="utf-8"))

        def _work(p: Dict[str, Any]) -> Dict[str, Any]:
            nm = p["name"]
            res = _call_astra_json(conn, _build_device_prompt(p, tel_map[nm]))
            return {"name": nm, **res}

        done = 0
        with cache_path.open("a", encoding="utf-8") as cf:
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = {ex.submit(_work, p): p["name"] for p in todo}
                for fut in as_completed(futs):
                    nm = futs[fut]
                    row = fut.result()
                    cache[nm] = row
                    cf.write(json.dumps(row, ensure_ascii=False) + "\n")
                    cf.flush()
                    done += 1
                    if done % 15 == 0 or done == len(todo):
                        print(f"  synthesized {done}/{len(todo)} ({time.time()-t0:.1f}s) last={nm} -> {row['archetype']}", flush=True)

    # Assemble complete 4-layer Card-Psycho v2.5 JSONL
    out_rows: List[Dict[str, Any]] = []
    for p in profs:
        nm = p["name"]
        tel = tel_map[nm]
        syn = cache[nm]
        pc = dict(p)
        pc["card_version"] = "card-psycho-v2.5"
        dp = dict(pc.get("default_psycho") or {})
        dp["_thd36"] = float(tel["thd_36"])
        dp["_thd24"] = float(tel["thd_24"])
        dp["_thd12"] = float(tel["thd_12"])
        pc["default_psycho"] = dp

        l0m = {
            "archetype": syn["archetype"],
            "styles": syn["styles"],
            "artists": syn["artists"],
        }
        pc["l0_meta"] = l0m
        desc_parts = [l0m["archetype"], f"适:{l0m['styles']}"]
        if l0m["artists"]:
            desc_parts.append(f"似:{l0m['artists']}")
        pc["l0_desc"] = "|".join(desc_parts)
        pc["l1_audio_prose"] = syn["l1_audio_prose"]
        pc["l1_best_role"] = syn["l1_best_role"]
        pc["l1_source"] = "astra_dsp_telemetry_grounded"
        out_rows.append(pc)

    out_jsonl = args.out_dir / "profiles_psycho.jsonl"
    out_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n",
        encoding="utf-8",
    )
    print(f"\n[DONE] Wrote {len(out_rows)} full 4-layer Card-Psycho v2.5 NDSP profiles -> {out_jsonl} ({time.time()-t0:.1f}s)", flush=True)

    # Spot-check 6 key Real-HW rendered cards
    spot = ["NdspNolly5150", "NdspMmRhythm", "NdspJmVibroverb", "NdspJmCentaur", "NdspMaMatchless", "NdspSlo100"]
    by_nm = {r["name"]: r for r in out_rows}
    print("\n=== Spot-Check Rendered `render_card_v12` (Real-HW names) ===")
    for orig in spot:
        p = dict(by_nm[orig])
        p["name"] = NDSP_TO_REAL_HW[orig]
        print(render_card_v12(p, include_l0=True, max_k=8))
        print()


if __name__ == "__main__":
    main()
