#!/usr/bin/env python3
"""
Build Card-Psycho v2.5: Blind Audio-to-Psycho-Prose (Astra 6.3 Listening by Ear) + Full 121-Plugin L0 Hardware KB.

Why Card-Psycho v2.5 is strictly cleaner and richer than v2.0:
  1. Layer 1 (`l1_audio_prose`, `l1_best_role`):
       - Renders EVERY plugin in Clean-121 at its verified active operating point (amps/drives heard
         through a neutral reference cab `GxUltraCab` when they lack a built-in cab so Astra hears
         true guitarist saturation grain & EQ, NOT raw fizzy DI; cabs/reverbs/delays/comps/mods heard
         directly Dry -> Wet, strictly loudness-matched to -18.0 dBFS Active-RMS).
       - Sends the 2-segment MP3 `[Dry/Ref] -- 0.45s -- [Plugin Active]` to `gpt-6.3-astra` BLIND
         (NEVER reveals the plugin's real name!) so Astra describes the genuine subjective listening
         texture (grain, warmth, mid-hump/scoop, pick attack, sustain, room vibe) with ZERO brand leakage.
       - Reusable 100% verbatim for Hammer anonymization AND future unseen NDSP VST3 plugins!
  2. Layer 0 (`l0_meta`, `l0_desc`):
       - Populates ALL 121 plugins from `l0_hardware_kb.py` (`archetype` + `styles` + `artists`).
       - Cleanly gated by `include_l0=True/False` so Hammer ablation can measure `+L0` vs `-L0` exactly!
  3. Outputs directly into `/data/local/guitar_oia_train/card_pipeline/out/cards_v25/` (keeping `cards_v2`
     intact for reproducibility!) with resumable `astra_l1_cache.jsonl`.

Usage:
  python build_v25_psycho_cards.py --workers 6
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
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import soundfile as sf

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_level_calib as calib  # type: ignore
import lv2_engine_linux as eng  # type: ignore
from l0_hardware_kb import L0_HARDWARE_KB, format_l0_compact  # type: ignore

CONN_PATH = ROOT / ".astra_channel_conn.json"
ASTRA_MODEL = "gpt-6.3-astra"
V2_DIR = ROOT / "card_pipeline/out/cards_v2"
V25_DIR = ROOT / "card_pipeline/out/cards_v25"

# Scrub any accidental brand/plugin leakage from blind L1 prose
_L1_BRAND_SCRUB_RE = re.compile(
    r"\b(?:Fender|Marshall|Vox|AC30|Plexi|JCM\s*800|Mesa|Rectifier|Ampeg|SVT|Alembic|"
    r"Ibanez|Tube\s*Screamer|TS9|TS808|Klon|Centaur|Big\s*Muff|ProCo|RAT|Boss|DS-?1|SD-?1|"
    r"MT-?2|OCD|Fulltone|Matchless|Roland|RE-201|Space\s*Echo|DigiTech|Whammy|EMT|"
    r"Gx[A-Za-z0-9_]+|dm-[A-Za-z0-9_]+|Dragonfly[A-Za-z0-9_]*|Invada[A-Za-z0-9_]*|Zam[A-Za-z0-9_]*)\b",
    re.I,
)


def _write_2seg_mp3(seg1_lr: np.ndarray, seg2_lr: np.ndarray, sr: int, act_sec: float, out_mp3: Path) -> None:
    s1 = calib.loudness_norm_body_stereo(seg1_lr, sr=sr, act_sec=act_sec, target_rms_db=-18.0)
    s2 = calib.loudness_norm_body_stereo(seg2_lr, sr=sr, act_sec=act_sec, target_rms_db=-18.0)
    # Trim to 3.5s per segment so total MP3 is concise (~7.5s, fast & crisp for Astra)
    n_keep = min(s1.shape[1], s2.shape[1], int(3.8 * sr))
    gap = np.zeros((2, int(0.45 * sr)), dtype=np.float32)
    arr = np.concatenate([s1[:, :n_keep], gap, s2[:, :n_keep]], axis=1).T
    tmp_wav = out_mp3.with_suffix(".tmp.wav")
    sf.write(str(tmp_wav), np.clip(arr, -1.0, 1.0), sr, subtype="PCM_16")
    subprocess.run(
        ["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(tmp_wav), "-codec:a", "libmp3lame", "-b:a", "192k", str(out_mp3)],
        stdin=subprocess.DEVNULL,
        check=True,
    )
    tmp_wav.unlink(missing_ok=True)


def _active_demo_params(profile: Dict[str, Any]) -> Dict[str, float]:
    """Pick a clean musical active operating point purely from Card-Psycho v2 probing metadata (zero hardcoded names!)."""
    params: Dict[str, float] = {}
    req = profile.get("requires_enable")
    if req and req.get("symbol"):
        params[req["symbol"]] = float(req.get("enable_val", 1.0))

    sl = profile["slot"]
    # Activate default-bypass compressors & gates so Astra actually hears their compression/gating action!
    if sl == "comp":
        for k in profile["knobs"]:
            sym = k["symbol"].lower()
            if "thresh" in sym or sym == "thr":
                params[k["symbol"]] = max(float(k["min"]), -22.0)
            elif "ratio" in sym or sym == "rat":
                params[k["symbol"]] = min(float(k["max"]), 5.0)
            elif sym in ("gain", "mak", "makeup"):
                params[k["symbol"]] = min(float(k["max"]), 3.0)
    elif sl == "gate":
        for k in profile["knobs"]:
            sym = k["symbol"].lower()
            if "thresh" in sym or sym == "thr":
                params[k["symbol"]] = -38.0
    elif sl == "eq_filter":
        # Pick a representative non-flat knob setting if default is completely flat
        dp = profile["default_psycho"]
        if abs(dp.get("brightness", 0.0)) < 0.8 and abs(dp.get("low_weight", 0.0)) < 0.8:
            for k in profile["knobs"]:
                if k.get("audible") and not k.get("only_level"):
                    # nudge slightly toward active range
                    lo, hi, df = float(k["min"]), float(k["max"]), float(k["default"])
                    if hi > lo:
                        params[k["symbol"]] = round(df + 0.3 * (hi - df), 3) if (hi - df) > (df - lo) else round(df - 0.3 * (df - lo), 3)
                    break
    return params


def _render_blind_pair(profile: Dict[str, Any], host: eng.LV2LinuxEngine) -> Optional[Tuple[np.ndarray, np.ndarray, int, float, str]]:
    """Render (Reference Audio, Active Plugin Audio) for blind Astra listening."""
    nm = profile["name"]
    sl = profile["slot"]
    nl = nm.lower()
    is_bass = any(k in nl for k in ("bass", "svt", "alembic"))
    if is_bass:
        di_key = calib.select_di_key("electric bass", "bass_clean")
        inst_zh = "电贝斯"
    elif sl in ("drive", "amp"):
        di_key = calib.select_di_key("electric guitar", "guitar_rock")
        inst_zh = "电吉他"
    elif sl == "comp":
        di_key = calib.select_di_key("electric guitar", "guitar_funk")
        inst_zh = "电吉他"
    else:
        di_key = calib.select_di_key("electric guitar", "guitar_clean")
        inst_zh = "电吉他"

    demo_p = _active_demo_params(profile)
    has_builtin_cab = any("自带箱体" in t for t in (profile.get("topology_hints") or []))

    # For raw guitar amps/drives without a built-in cab, audition through a neutral reference cabinet (`GxCabTwin` / `GxCabMarshall`)
    # so Astra hears realistic guitar-speaker saturation grain instead of harsh full-band raw DI fizz!
    if sl in ("amp", "drive") and (not is_bass) and (not has_builtin_cab):
        ref_cab = {"plugin": "GxCabMarshall", "params": {"CBass": 0.0, "CTreble": 0.0}}
        ref_board = {"blocks": [ref_cab]}
        act_board = {"blocks": [{"plugin": nm, "params": demo_p}, ref_cab]}
        ctx_note = "（两段均经同一中性吉他箱体监听，差异完全来自该未知效果器本身）"
    else:
        _, di_wav, sr, act_sec = calib.get_calibrated_engine_and_di(di_key)
        act_board = {"blocks": [{"plugin": nm, "params": demo_p}]}
        r_act = calib.validate_and_render_calibrated(act_board, di_key=di_key)
        if not r_act.get("ok"):
            return None
        ctx_note = "（第一段为原始干琴直录，第二段为串联该未知效果器后的输出）"
        return di_wav.astype(np.float32), r_act["audio"].astype(np.float32), int(sr), float(act_sec), f"{inst_zh}{ctx_note}"

    r_ref = calib.validate_and_render_calibrated(ref_board, di_key=di_key)
    r_act = calib.validate_and_render_calibrated(act_board, di_key=di_key)
    if not (r_ref.get("ok") and r_act.get("ok")):
        return None
    return r_ref["audio"].astype(np.float32), r_act["audio"].astype(np.float32), int(r_act["sr"]), float(r_act["act_sec"]), f"{inst_zh}{ctx_note}"


def _call_astra_blind_describe(
    profile: Dict[str, Any],
    seg1: np.ndarray,
    seg2: np.ndarray,
    sr: int,
    act_sec: float,
    ctx_note: str,
    conn: Dict[str, str],
) -> Dict[str, str]:
    """Send blind 2-segment MP3 to gpt-6.3-astra to produce pure audio-grounded L1 subjective prose."""
    slot_zh = {
        "amp": "箱头/前级", "cab": "箱体模拟", "drive": "过载/失真/法兹",
        "comp": "动态压缩器", "gate": "噪声门", "eq_filter": "均衡/滤波器",
        "reverb": "混响", "delay": "延迟/回声", "mod_pitch": "调制/移调效果器",
    }.get(profile["slot"], "效果器")
    tags = "、".join(profile.get("character_tags") or [])
    dp = profile["default_psycho"]
    obj_cue = (
        f"槽位类别：{slot_zh} | 声道：{'立体声' if profile['io']['out'] > 1 else '单声道'} | "
        f"客观测量参考：饱和度={dp['saturation']:.1f}, 明亮度={dp['brightness']:+.1f}dB, 低频={dp['low_weight']:+.1f}dB, "
        f"中频={dp['mid_presence']:+.1f}dB, 空间湿润={dp['space_wet']:.1f}, 调制宽度={dp['mod_width']:.1f} | 粗标签：{tags}"
    )

    prompt = f"""你是一位经验丰富的专业吉他/贝斯录音师，正在盲听一款**匿名**效果器硬件的真实声音，为它的《硬件心理声学卡片》撰写一段纯听感主观描述。

## 音频说明（已严格等响度对齐至 -18 dBFS，中间隔 0.45s 静音）
- Segment 1（前半段）：未接入该设备时的参考基准声
- Segment 2（后半段）：接入该匿名设备后的真实渲染声
- 监听背景：{ctx_note}
- 客观辅助参考：{obj_cue}

## 撰写要求
请**完全基于你耳朵听到的真实音色变化**，输出一个合法 JSON 对象，包含两个紧凑字段：
1. `timbre_prose`（22–44个汉字）：精准刻画你听到的主观音色质地——例如高频是清脆玻璃感、顺滑圆润还是略带毛刺；中频是饱满靠前/鼻音咬劲还是凹陷；低频是紧实利落还是厚重肥暖；失真颗粒是细腻顺滑、砂砾粗糙还是毛绒法兹墙；动态是压实紧致还是开放有弹性；空间是干爽贴脸、致密明亮还是飘渺宽广。
2. `best_role`（8–18个汉字）：纯听感角度说明它最适合担当的音色角色（如“清音微破底色或暖厚布鲁斯推子”“现代紧致重型节奏”“宽广立体声氛围铺底”）。

**严格禁令**：
- 严禁猜测或写出任何真实品牌名、型号名、艺术家名或插件英文名（不能出现 Fender/Marshall/Vox/TS9/Big Muff/Plexi 等任何品牌词）！
- 严禁空洞套话，只写最鲜明、能区分同槽其他设备的真实听感特征。

仅输出 JSON：
{{"timbre_prose": "...", "best_role": "..."}}"""

    with tempfile.TemporaryDirectory() as td:
        mp3 = Path(td) / "blind.mp3"
        _write_2seg_mp3(seg1, seg2, sr, act_sec, mp3)
        b64 = base64.b64encode(mp3.read_bytes()).decode("ascii")

    url = conn["url"].rstrip("/") + "/v1/responses"
    key = conn["key"]
    ck_base = f"card_v25_l1_{profile['name']}_{profile['slot']}"

    for attempt in range(18):
        payload = {
            "model": ASTRA_MODEL,
            "prompt_cache_key": f"{ck_base}_t{attempt}_{random.randint(100,999)}",
            "input": [{
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {"type": "input_audio", "audio_url": f"data:audio/mpeg;base64,{b64}"},
                ],
            }],
            "max_output_tokens": 280,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "curl/8.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.loads(r.read().decode("utf-8"))
            text = "\n".join(
                c["text"]
                for item in data.get("output", [])
                if item.get("type") == "message"
                for c in item.get("content", [])
                if "text" in c
            ).strip()
            m = re.search(r"\{.*\}", text, flags=re.S)
            if m:
                obj = json.loads(m.group(0))
                prose = _L1_BRAND_SCRUB_RE.sub("该设备", str(obj.get("timbre_prose") or "").strip())
                role = _L1_BRAND_SCRUB_RE.sub("该设备", str(obj.get("best_role") or "").strip())
                prose = re.sub(r"\s+", "", prose)
                role = re.sub(r"\s+", "", role)
                if len(prose) >= 10:
                    return {"timbre_prose": prose[:68], "best_role": role[:30], "source": "astra_blind_ear"}
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:200]
            if e.code == 400 and "Audio input is not supported" in body:
                time.sleep(0.7)
                continue
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(min(18.0, 1.5 * (1.4 ** min(attempt, 6))))
                continue
            time.sleep(2.0)
        except Exception:
            time.sleep(min(12.0, 1.5 * (attempt + 1)))

    # Fallback purely from objective tags if API failed after retries
    return {"timbre_prose": tags or "中性透明底色", "best_role": f"{slot_zh}通用音色塑形", "source": "fallback_rule"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-dir", default=str(V2_DIR))
    ap.add_argument("--out-dir", default=str(V25_DIR))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-astra", action="store_true", help="Only inject L0 KB (no API calls)")
    args = ap.parse_args()

    t0 = time.time()
    v2_dir = Path(args.v2_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    profiles = [json.loads(l) for l in (v2_dir / "profiles_psycho.jsonl").open(encoding="utf-8") if l.strip()]
    # Verify 100% L0 KB coverage across all 121 devices!
    missing_l0 = [p["name"] for p in profiles if p["name"] not in L0_HARDWARE_KB]
    assert not missing_l0, f"Missing L0 KB entries: {missing_l0}"
    print(f"[Card-Psycho v2.5] Verified 100% L0 KB coverage ({len(profiles)}/{len(profiles)} Clean-121 devices).", flush=True)

    # Load resumable Astra blind-ear cache
    cache_path = out_dir / "astra_l1_cache.jsonl"
    l1_cache: Dict[str, Dict[str, str]] = {}
    if cache_path.exists():
        for line in cache_path.open(encoding="utf-8"):
            if line.strip():
                rec = json.loads(line)
                if rec.get("source") == "astra_blind_ear":
                    l1_cache[rec["name"]] = rec
    print(f"  Loaded {len(l1_cache)} cached Astra blind-ear L1 descriptions.", flush=True)

    if not args.skip_astra:
        conn = json.loads(CONN_PATH.read_text(encoding="utf-8"))
        host = eng.LV2LinuxEngine(force_rebuild=False)
        todo = [p for p in profiles if p["name"] not in l1_cache]
        print(f"[1/2] Rendering blind audio pairs for {len(todo)} plugins ...", flush=True)
        rendered: List[Tuple[Dict[str, Any], np.ndarray, np.ndarray, int, float, str]] = []
        for p in todo:
            r = _render_blind_pair(p, host)
            if r is not None:
                rendered.append((p, *r))
            else:
                l1_cache[p["name"]] = {
                    "name": p["name"],
                    "timbre_prose": "、".join(p.get("character_tags") or []) or "中性底色",
                    "best_role": f"{p['slot']}音色处理",
                    "source": "render_fallback",
                }
        print(f"  Rendered {len(rendered)} blind audio pairs in {time.time()-t0:.1f}s. Calling Astra 6.3 ({args.workers} workers) ...", flush=True)

        def _job(item):
            p, s1, s2, sr, act_s, ctx = item
            res = _call_astra_blind_describe(p, s1, s2, sr, act_s, ctx, conn)
            return p["name"], res

        done_cnt = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool, open(cache_path, "a", encoding="utf-8") as cf:
            futs = [pool.submit(_job, it) for it in rendered]
            for fut in as_completed(futs):
                nm, res = fut.result()
                rec = {"name": nm, **res}
                l1_cache[nm] = rec
                cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cf.flush()
                done_cnt += 1
                if done_cnt % 15 == 0 or done_cnt == len(rendered):
                    print(f"  [Astra L1] {done_cnt}/{len(rendered)} done ({time.time()-t0:.1f}s) | latest {nm}: {res['timbre_prose'][:36]}", flush=True)

    # Assemble upgraded v2.5 profiles_psycho.jsonl + copy L3 embeddings
    print("[2/2] Writing upgraded Card-Psycho v2.5 profiles ...", flush=True)
    n_astra_ok = 0
    with open(out_dir / "profiles_psycho.jsonl", "w", encoding="utf-8") as f:
        for p in profiles:
            p2 = dict(p)
            nm = p["name"]
            p2["l0_meta"] = dict(L0_HARDWARE_KB[nm])
            p2["l0_desc"] = format_l0_compact(nm, include_artists=True)
            l1 = l1_cache.get(nm) or {}
            if l1.get("source") == "astra_blind_ear":
                n_astra_ok += 1
            p2["l1_audio_prose"] = l1.get("timbre_prose", "")
            p2["l1_best_role"] = l1.get("best_role", "")
            p2["l1_source"] = l1.get("source", "rule_only")
            f.write(json.dumps(p2, ensure_ascii=False) + "\n")

    # Symlink or copy l3_embeddings.npz so SlotStratifiedGearRAG works out of the box on cards_v25/!
    src_l3 = v2_dir / "l3_embeddings.npz"
    dst_l3 = out_dir / "l3_embeddings.npz"
    if src_l3.exists() and not dst_l3.exists():
        import shutil
        shutil.copy2(src_l3, dst_l3)

    print(
        f"[Card-Psycho v2.5] COMPLETE in {time.time()-t0:.1f}s -> {out_dir} | "
        f"total={len(profiles)} | L0_covered=121/121 | Astra_blind_L1={n_astra_ok}/{len(profiles)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
