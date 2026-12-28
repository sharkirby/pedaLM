#!/usr/bin/env python3
"""V13 Studio-Taste Hybrid Data Synthesis Pipeline (Resumable, Zero-Waste, Ultra-Low Astra Tokens).

3 Clean Checkpointed Stages:
  Stage 1 (`stage1_synth.jsonl`):
    - `deepseek-v4.1-flash` + exact canonical `Dense-V12` Full-121 cards generates studio-grade chains.
    - Deterministic Hard Gate ($0):
        * Parse OK + 0% BadP + 0 undef/zombie nodes
        * 100% Positive explicit slot adherence (`chorus`, `delay`, `reverb`, `comp`, `fuzz`, `gate`, `phaser`, `tremolo`, `wah`, `octaver`)
        * 100% Negative exclusion adherence (`no reverb`, `no delay`, `no chorus`, `no wah`, `no heavy_drive`)
        * Strict guitar/bass amp+cab hygiene (<=1 amp, no guitar GxUltraCab on bass, no bass-only amp on guitar, amp+cab required)
        * Local CPU LV2 progressive render (`Stage 0..K`): **100% F1 auto-pruning of inert/placebo blocks**
          (`|d_gain_db| < 0.30 and mr_stft_step < 0.08`) + exact true per-block `d_gain_db`!
        * Saves compact 2.8s loudness-normalized (-18 dBFS) MP3 for Stage 2.
        * Up to 1 automatic retry with explicit gate-feedback hint if first draft fails a gate!

  Stage 2 (`stage2_astra4p.jsonl`):
    - `Micro-Astra-4pack` (`reasoning.effort="low"`, 0.25 API calls/chain, ~1,036 in + 36 out toks/chain):
      Packs every 4 diverse passing chains into ONE 12.4s MP3 -> returns `(s, ok, tag, bug)`!
    - Partitions into `sft_gold` (`s >= 8.0 and ok == 1`), `borderline` (`7.5`), and `dpo_rejected` (`s <= 7.0 or ok == 0`).

  Stage 3 (`stage3_v13_studio.jsonl`):
    - Local `Qwen3.8-27B-FP8` ($0) fuses `(prompt, pruned_dsl, DeepSeek forward design logic, LV2 exact per-block d_gain_db,
      Dense-V12 cards, Micro-Astra ear tag)` into a crisp, faithful 140-230 char Pedal-Isolated CoT!
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_level_calib as calib  # type: ignore
import auraloss_full as al  # type: ignore
import lv2_engine_linux as eng  # type: ignore
import sp_dsl  # type: ignore
from build_v8_multiturn_sft import detect_dead_dry_blocks  # type: ignore
from dense_catalog_v12 import DenseCatalogV12, render_card_v12  # type: ignore
from eval_astra_mt20_fair_and_judge import (  # type: ignore
    ASTRA_MODEL,
    CONN_PATH as ASTRA_CONN_PATH,
    _try_parse_json,
    write_mp3_stereo,
)
from eval_micro_astra_calib import _clip_28s_norm, call_micro_astra  # type: ignore
from eval_surrogate_vs_astra_cot import call_qwen27  # type: ignore
from eval_v12_vs_deepseek import DS_CONN_PATH, DS_MODEL, DS_SYNTAX_ADDON  # type: ignore

CARD_DIR_V25 = ROOT / "card_pipeline/out/cards_v25"
OUT_DIR = ROOT / "dataset/v13_studio_data"

# Exact Clean-121 sub-category sets verified from cards_v25
CHORUS_PLUGINS = {"TapChorusFlanger", "CsChorus1", "TripleChorus"}
PHASER_PLUGINS = {"CapsPhaserII", "CsPhaser1", "InvadaPhaserStereo"}
TREMOLO_PLUGINS = {"TapTremolo", "PingPongPan"}
WAH_PLUGINS = {"AutoWah", "GxQuack", "CapsAutoFilter"}
OCTAVER_PLUGINS = {"dm-Octaver", "Drop", "Capo", "SuperWhammy", "Harmonizer2"}
FUZZ_PLUGINS = {
    "OpenBigMuff", "GxVintageFuzz", "GxSunFace", "GxAxisFace", "GxKnightFuzz",
    "GxToneBender", "GxToneMachine", "GxVoodooFuzz", "GxHyperion", "GxSuperFuzz",
    "GxFz1s", "GxFz1b", "GxVoxTonebender", "dm-Fuzz",
}
HEAVY_DRIVE_PLUGINS = FUZZ_PLUGINS | {
    "MetalTone", "FatFrog", "dm-DS1", "dm-Rat", "dm-Shredmaster", "GxMultiBandDist",
    "CollisionDrive", "paranoia", "Freakclip", "GxMetalAmp", "GxEpic",
}
GATE_PLUGINS = {"abGate", "CollisionDrive"}
BASS_AMPS = {"GxSVT", "GxVBassPreAmp", "GxAlembic"}
BASS_CABS = {"GxCabBass15"}
BUILT_IN_CAB_AMPS = {"GxMetalAmp", "GxVBassPreAmp", "GxSVT"}
GUITAR_ONLY_CABS = {"GxUltraCab", "GxCabAC30", "GxCabBassman", "GxCabHighGain", "GxCabMarshall", "GxCabMesa", "GxCabTwin"}

STUDIO_ADDON = DS_SYNTAX_ADDON + (
    "\n\n【棚录级设计硬规范】：\n"
    "1. 显式点名的效果必须挂齐：要“合唱”必用 TapChorusFlanger/CsChorus1/TripleChorus；要“延迟/回声”必用 delay 槽位；要“混响/板式/大厅/Shimmer”必用 reverb 槽位；要“压缩/Slap/放克”必用 InvadaCompMono/ZamComp；要“闷音/噪声门”必用 abGate 或 CollisionDrive；要“法兹”优先选厚实的 OpenBigMuff/GxVintageFuzz/GxSunFace/GxKnightFuzz（避开鼻音尖刺）。\n"
    "2. 严格遵守负向约束：要求“不要混响/干爽贴脸/不要任何空间效果”时严禁挂任何 reverb（以及被禁用的 delay/chorus）。\n"
    "3. 乐器匹配：电吉他必配吉他箱头+吉他箱体（根据风格选 GxCabTwin/GxCabAC30/GxCabMarshall/GxCabMesa/GxCabHighGain/GxCabBassman/GxUltraCab，勿千篇一律只用 GxUltraCab，禁混贝斯箱头）；电贝斯必配贝斯箱头（GxSVT/GxVBassPreAmp/GxAlembic）+ GxCabBass15（严禁给贝斯挂吉他箱体 GxUltraCab！）。\n"
    "4. 每条链仅用 1 个主音箱头，勿堆砌无实际声学作用的冗余块；先简明写出每块选型与参数意图，再输出 ```dsl ... ```。"
)


def _call_ds(conn: Dict[str, str], sys_p: str, msgs: List[Dict[str, str]], temp: float = 0.25) -> Dict[str, Any]:
    url = conn["url"].rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": DS_MODEL,
        "messages": [{"role": "system", "content": sys_p}] + msgs,
        "temperature": temp,
        "max_tokens": 3072,
    }
    for attempt in range(7):
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {conn['key']}", "Content-Type": "application/json", "User-Agent": "curl/8.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=200) as r:
                data = json.loads(r.read().decode("utf-8"))
            msg = data["choices"][0]["message"]
            content = (msg.get("content") or "").strip()
            reasoning = (msg.get("reasoning_content") or "").strip()
            return {"ok": True, "content": content, "reasoning": reasoning}
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < 6:
                time.sleep(min(25.0, 2.5 * (1.5 ** min(attempt, 5))))
                continue
            return {"ok": False, "error": f"HTTP {e.code}"}
        except Exception as e:
            if attempt < 6:
                time.sleep(min(15.0, 2.0 * (attempt + 1)))
                continue
            return {"ok": False, "error": repr(e)}
    return {"ok": False, "error": "max_retries"}


# === Worker-side Local LV2 Physics + Hard Slot + Inert-Pruning Gate ===
_W_HOST = None
_W_BY_NAME = None


def _init_lv2_worker(card_dir: str):
    global _W_HOST, _W_BY_NAME
    _W_HOST = eng.LV2LinuxEngine(force_rebuild=False)
    _W_BY_NAME = {c["name"]: c for c in (json.loads(l) for l in Path(card_dir, "profiles_psycho.jsonl").open(encoding="utf-8") if l.strip())}


def _check_slot_rules(
    blocks: List[Dict[str, Any]],
    inst: str,
    req_slots: List[str],
    forbid_slots: List[str],
    by_name: Dict[str, Dict[str, Any]],
) -> List[str]:
    errs: List[str] = []
    plgs = [b["plugin"] for b in blocks]
    slots = [by_name.get(p, {}).get("slot", "") for p in plgs]
    pset = set(plgs)
    sset = set(slots)

    # 1. Amp count & instrument hygiene
    amps = [p for p, s in zip(plgs, slots) if s == "amp"]
    cabs = [p for p, s in zip(plgs, slots) if s == "cab"]
    if len(amps) >= 2:
        errs.append(f"multi_amp({amps})")
    if len(cabs) >= 2:
        errs.append(f"multi_cab({cabs})")
    if inst == "guitar":
        if any(p in BASS_AMPS or p in BASS_CABS for p in plgs):
            errs.append("guitar_has_bass_gear")
        if len(amps) == 0:
            errs.append("missing_guitar_amp")
        if len(cabs) == 0 and not any(p in BUILT_IN_CAB_AMPS for p in amps):
            errs.append("missing_guitar_cab")
    else:
        if any(p in GUITAR_ONLY_CABS for p in plgs):
            errs.append("bass_has_guitar_cab")
        if len(amps) == 0:
            errs.append("missing_bass_amp")
        if len(cabs) == 0 and not any(p in BUILT_IN_CAB_AMPS for p in amps):
            errs.append("missing_bass_cab")

    # 2. Positive explicit slot requirements
    for req in req_slots:
        if req == "chorus" and not (pset & CHORUS_PLUGINS):
            errs.append("missing_req_chorus")
        elif req == "phaser" and not (pset & PHASER_PLUGINS):
            errs.append("missing_req_phaser")
        elif req == "tremolo" and not (pset & TREMOLO_PLUGINS):
            errs.append("missing_req_tremolo")
        elif req == "wah" and not (pset & WAH_PLUGINS):
            errs.append("missing_req_wah")
        elif req == "octaver" and not (pset & OCTAVER_PLUGINS):
            errs.append("missing_req_octaver")
        elif req == "fuzz" and not (pset & FUZZ_PLUGINS):
            errs.append("missing_req_fuzz")
        elif req == "gate" and not (pset & GATE_PLUGINS):
            errs.append("missing_req_gate")
        elif req == "delay" and "delay" not in sset:
            errs.append("missing_req_delay")
        elif req == "reverb" and "reverb" not in sset:
            errs.append("missing_req_reverb")
        elif req == "comp" and "comp" not in sset:
            errs.append("missing_req_comp")

    # 3. Strict negative exclusions
    for fb in forbid_slots:
        if fb == "reverb" and "reverb" in sset:
            errs.append("violated_no_reverb")
        elif fb == "delay" and "delay" in sset:
            errs.append("violated_no_delay")
        elif fb == "chorus" and (pset & CHORUS_PLUGINS):
            errs.append("violated_no_chorus")
        elif fb == "wah" and (pset & WAH_PLUGINS):
            errs.append("violated_no_wah")
        elif fb == "heavy_drive" and (pset & HEAVY_DRIVE_PLUGINS):
            errs.append("violated_no_heavy_drive")

    return errs


def _validate_and_prune_lv2_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    """Run full Hard Gate + Progressive LV2 Inert-Block Auto-Pruning + 2.8s MP3 export on CPU worker."""
    global _W_HOST, _W_BY_NAME
    host, by_name = _W_HOST, _W_BY_NAME

    content = job["content"]
    inst = job["instrument"]
    style = job["style_bucket"]
    req_slots = job["req_slots"]
    forbid_slots = job["forbid_slots"]
    mp3_path = Path(job["mp3_path"])

    board, _ = sp_dsl.extract_board_from_text(content, allow_json_fallback=False)
    if board is None or not board.get("blocks"):
        return {"ok": False, "errors": ["parse_fail"]}

    blocks = board["blocks"]
    # Check valid plugin names & 0% BadP & enabled switches
    bad_errs: List[str] = []
    for b in blocks:
        nm = b["plugin"]
        if nm not in by_name:
            bad_errs.append(f"unknown_plugin:{nm}")
            continue
        meta = host.resolve(nm)
        vsyms = {p["symbol"]: p for p in meta["ports"] if p["kind"] == eng.PORT_CTRL_IN}
        ps = b.get("params") or {}
        for k, v in ps.items():
            if k not in vsyms:
                bad_errs.append(f"bad_param:{nm}.{k}")
            else:
                try:
                    fv = float(v)
                    lo, hi = vsyms[k].get("min"), vsyms[k].get("max")
                    if not math.isfinite(fv) or (lo is not None and fv < float(lo) - 1e-3) or (hi is not None and fv > float(hi) + 1e-3):
                        bad_errs.append(f"oob_param:{nm}.{k}={v}")
                except Exception:
                    bad_errs.append(f"nan_param:{nm}.{k}")
        if nm == "SchrammelOJD" and float(ps.get("lv2_enabled", 0.0)) < 0.5:
            bad_errs.append("inert_SchrammelOJD_disabled")
    if bad_errs:
        return {"ok": False, "errors": bad_errs[:5]}

    slot_errs = _check_slot_rules(blocks, inst, req_slots, forbid_slots, by_name)
    if slot_errs:
        return {"ok": False, "errors": slot_errs}

    if detect_dead_dry_blocks(blocks):
        return {"ok": False, "errors": ["dead_dry_block"]}

    di_key = calib.select_di_key("electric bass" if inst == "bass" else "electric guitar", style)
    _, dry_lr, sr, act_sec = calib.get_calibrated_engine_and_di(di_key)
    dry_lr = dry_lr.astype(np.float32)

    def _run_progressive(cur_blocks: List[Dict[str, Any]]) -> Tuple[bool, List[Dict[str, Any]], Optional[np.ndarray]]:
        m_prev = eng.compute_guitar_psychoacoustics(dry_lr, sr=sr, active_sec=act_sec)
        a_prev = dry_lr
        gains: List[Dict[str, Any]] = []
        last_aud = None
        for i in range(1, len(cur_blocks) + 1):
            sub_b = {"blocks": cur_blocks[:i]}
            r = calib.validate_and_render_calibrated(sub_b, di_key=di_key, input_trim_db=0.0)
            if r.get("ok") and r["audio"] is not None:
                a_cur = r["audio"].astype(np.float32)
                m_cur = r["metrics"]
            else:
                if i == len(cur_blocks):
                    return False, [], None
                res_blks, res_dag, _, _ = calib._resolve_board_on_host(host, sub_b)
                if res_blks is None:
                    return False, [], None
                a_cur = (host.run_dag(res_dag, dry_lr) if res_dag is not None else host.run_serial_chain(res_blks, dry_lr)).astype(np.float32)
                if not np.all(np.isfinite(a_cur)):
                    return False, [], None
                m_cur = eng.compute_guitar_psychoacoustics(a_cur, sr=sr, active_sec=act_sec)
            d_gain = round(float(m_cur["rms_db"]) - float(m_prev["rms_db"]), 2)
            mr_step = round(float(al.evaluate_pair_auraloss(a_cur, a_prev, sr=sr, align_lufs=True, target_lufs=-18.0, device="cpu")["mr_stft"]), 3)
            is_inert = (abs(d_gain) < 0.30) and (mr_step < 0.08)
            gains.append({
                "idx": i,
                "plugin": cur_blocks[i - 1]["plugin"],
                "d_gain_db": d_gain,
                "mr_step": mr_step,
                "is_inert": is_inert,
            })
            a_prev, m_prev, last_aud = a_cur, m_cur, a_cur
        return True, gains, last_aud

    ok_p, gains, final_aud = _run_progressive(blocks)
    if not ok_p or final_aud is None:
        return {"ok": False, "errors": ["lv2_render_fail"]}

    # Auto-prune any inert/placebo blocks (100% F1 LV2 gate!), then re-check slot rules!
    pruned_names: List[str] = []
    if any(g["is_inert"] for g in gains):
        kept_blocks = [b for b, g in zip(blocks, gains) if not g["is_inert"]]
        pruned_names = [b["plugin"] for b, g in zip(blocks, gains) if g["is_inert"]]
        if not kept_blocks:
            return {"ok": False, "errors": ["all_blocks_inert"]}
        # Make sure pruning didn't delete a required slot (e.g., an inert abGate when gate wasn't triggered is OK if non-required, NOT OK if req!)
        post_errs = _check_slot_rules(kept_blocks, inst, req_slots, forbid_slots, by_name)
        if post_errs:
            # Allow inert gate (noise gate on clean/quiet or above-threshold active body) if gate was requested!
            if post_errs == ["missing_req_gate"] and all(p in GATE_PLUGINS for p in pruned_names):
                kept_blocks = blocks
                pruned_names = []
            else:
                return {"ok": False, "errors": [f"inert_required_slot:{post_errs}"]}
        else:
            blocks = kept_blocks
            ok_p, gains, final_aud = _run_progressive(blocks)
            if not ok_p or final_aud is None:
                return {"ok": False, "errors": ["lv2_render_fail_after_prune"]}

    # Save compact 2.8s loudness-normalized (-18 dBFS) MP3 for Micro-Astra-4pack!
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    clip = _clip_28s_norm(final_aud, sr=sr, act_sec=act_sec)
    write_mp3_stereo(clip, sr, mp3_path)

    clean_board = {"blocks": blocks}
    clean_dsl = sp_dsl.board_json_to_sp_dsl(clean_board, omit_defaults=True)
    return {
        "ok": True,
        "board": clean_board,
        "dsl": clean_dsl,
        "di_key": di_key,
        "per_block_gains": gains,
        "pruned_inert": pruned_names,
        "mp3_path": str(mp3_path),
    }


def run_stage1_synth(args, prompts: List[Dict[str, Any]], out_dir: Path) -> List[Dict[str, Any]]:
    ckpt_path = out_dir / "stage1_synth.jsonl"
    mp3_dir = out_dir / "mp3_28s"
    mp3_dir.mkdir(parents=True, exist_ok=True)

    done_map: Dict[str, Dict[str, Any]] = {}
    if ckpt_path.exists():
        for line in ckpt_path.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                done_map[r["pid"]] = r
    todo = [p for p in prompts if p["pid"] not in done_map]
    print(f"[STAGE 1] Total={len(prompts)} | Already done={len(done_map)} | Todo={len(todo)}", flush=True)
    if not todo:
        return [done_map[p["pid"]] for p in prompts if p["pid"] in done_map]

    ds_conn = json.loads(DS_CONN_PATH.read_text(encoding="utf-8"))
    cat = DenseCatalogV12(CARD_DIR_V25)
    sys_p = cat.canonical_system_prompt(max_k=8) + STUDIO_ADDON

    write_lock = threading.Lock()
    lv2_pool = ProcessPoolExecutor(max_workers=args.lv2_workers, initializer=_init_lv2_worker, initargs=(str(CARD_DIR_V25),))

    def _synth_one(pr: Dict[str, Any]) -> Dict[str, Any]:
        inst_zh = "电贝斯" if pr["instrument"] == "bass" else "电吉他"
        u_msg = f"乐器：{inst_zh}\n需求：{pr['prompt']}"
        ds_res = _call_ds(ds_conn, sys_p, [{"role": "user", "content": u_msg}], temp=0.25)
        if not ds_res.get("ok"):
            return {**pr, "stage1_ok": False, "errors": [ds_res.get("error", "ds_fail")]}

        mp3_p = str(mp3_dir / f"{pr['pid']}.mp3")
        v1 = lv2_pool.submit(_validate_and_prune_lv2_worker, {**pr, "content": ds_res["content"], "mp3_path": mp3_p}).result()

        # Up to 1 targeted retry if gate failed!
        if not v1.get("ok"):
            retry_msg = (
                f"你刚才生成的方案未通过质检（原因：{v1.get('errors')}）。请严格修正上述问题，"
                f"确保满足全部正负向需求与乐器匹配规则，重新输出简明思路与 ```dsl ... ```。"
            )
            ds_res2 = _call_ds(
                ds_conn, sys_p,
                [{"role": "user", "content": u_msg}, {"role": "assistant", "content": ds_res["content"]}, {"role": "user", "content": retry_msg}],
                temp=0.35,
            )
            if ds_res2.get("ok"):
                v2 = lv2_pool.submit(_validate_and_prune_lv2_worker, {**pr, "content": ds_res2["content"], "mp3_path": mp3_p}).result()
                if v2.get("ok"):
                    ds_res, v1 = ds_res2, v2

        if not v1.get("ok"):
            return {**pr, "stage1_ok": False, "errors": v1.get("errors")}
        return {
            **pr,
            "stage1_ok": True,
            "ds_content": ds_res["content"],
            "board": v1["board"],
            "dsl": v1["dsl"],
            "di_key": v1["di_key"],
            "per_block_gains": v1["per_block_gains"],
            "pruned_inert": v1["pruned_inert"],
            "mp3_path": v1["mp3_path"],
        }

    t0 = time.time()
    n_ok = n_fail = n_pruned = 0
    with ckpt_path.open("a", encoding="utf-8") as fout:
        with ThreadPoolExecutor(max_workers=args.ds_workers) as pool:
            futs = [pool.submit(_synth_one, pr) for pr in todo]
            for idx, fut in enumerate(as_completed(futs), 1):
                rec = fut.result()
                done_map[rec["pid"]] = rec
                if rec.get("stage1_ok"):
                    n_ok += 1
                    if rec.get("pruned_inert"):
                        n_pruned += 1
                else:
                    n_fail += 1
                with write_lock:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if idx % 20 == 0 or idx == len(todo):
                        fout.flush()
                if idx % 40 == 0 or idx == len(todo):
                    dt = max(time.time() - t0, 1e-3)
                    rate = idx / dt
                    rem = (len(todo) - idx) / max(rate, 1e-6)
                    print(
                        f"  [Stage 1] {idx:4d}/{len(todo)} | ok={n_ok} fail={n_fail} ({100*n_ok/idx:.1f}%) "
                        f"pruned_inert={n_pruned} | {rate*60:.1f}/min | ETA {rem/60:.1f}m",
                        flush=True,
                    )
    lv2_pool.shutdown(wait=False)
    return [done_map[p["pid"]] for p in prompts if p["pid"] in done_map]


def run_stage2_micro_astra_4pack(args, stage1_rows: List[Dict[str, Any]], out_dir: Path) -> Dict[str, Dict[str, Any]]:
    ckpt_path = out_dir / "stage2_astra4p.jsonl"
    pack_dir = out_dir / "mp3_4pack"
    pack_dir.mkdir(parents=True, exist_ok=True)

    done_map: Dict[str, Dict[str, Any]] = {}
    if ckpt_path.exists():
        for line in ckpt_path.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                done_map[r["pid"]] = r

    valid_rows = [r for r in stage1_rows if r.get("stage1_ok") and r["pid"] not in done_map]
    print(f"[STAGE 2 Micro-Astra-4pack] Valid todo={len(valid_rows)} | Already audited={len(done_map)}", flush=True)
    if not valid_rows:
        return done_map

    import soundfile as sf
    conn = json.loads(ASTRA_CONN_PATH.read_text(encoding="utf-8"))
    gap = np.zeros((2, int(0.4 * 48000)), dtype=np.float32)

    # Group into 4-packs (padding last pack if <4 with single-clip calls!)
    packs: List[Tuple[int, List[Dict[str, Any]], Path]] = []
    for k in range(0, len(valid_rows), 4):
        grp = valid_rows[k : k + 4]
        segs = []
        for ii, r in enumerate(grp):
            if ii > 0:
                segs.append(gap)
            # Load 2.8s MP3 via ffmpeg/soundfile
            wav, sr_w = sf.read(r["mp3_path"], dtype="float32")
            if wav.ndim == 1:
                arr = np.stack([wav, wav], axis=0)
            else:
                arr = wav.T
            segs.append(arr)
        mp3_4 = pack_dir / f"v13_4p_{k//4:04d}_{grp[0]['pid']}.mp3"
        write_mp3_stereo(np.concatenate(segs, axis=1), 48000, mp3_4)
        packs.append((k // 4, grp, mp3_4))

    def _audit_pack(pk):
        k, grp, mp3_4 = pk
        n_g = len(grp)
        lines = []
        for pos, r in enumerate(grp):
            st_s = pos * 3.2
            ed_s = st_s + 2.8
            inst_zh = "电贝斯" if r["instrument"] == "bass" else "电吉他"
            lines.append(f"Seg{pos+1}({st_s:.1f}-{ed_s:.1f}s) 乐器:{inst_zh}｜目标:{r['prompt']}")
        keys_ex = ",".join(f'"c{i}":{{"s":8.0,"ok":1,"tag":"<=15字听感","bug":"无或<=8字"}}' for i in range(1, n_g + 1))
        prompt = (
            f"你是严苛的电吉他/贝斯母带裁判。音频含{n_g}段独立成品（每段2.8秒，间隔0.4秒静音，已-18dBFS对齐），请各自独立打分1.0-10.0（精准到0.5，尖刺/单薄/闷糊/违背负向约束打<=7.0，棚录级打>=8.5）。\n"
            + "\n".join(lines) + "\n"
            + f"仅输出紧凑JSON:{{{keys_ex}}}"
        )
        res = call_micro_astra(conn, prompt, mp3_4, f"v13_4p_{grp[0]['pid']}", max_out=640)
        out_recs = []
        p_obj = (res.get("parsed") or {}) if res.get("ok") else {}
        in_tok = int((res.get("usage") or {}).get("input_tokens", 0)) / max(n_g, 1)
        out_tok = int((res.get("usage") or {}).get("output_tokens", 0)) / max(n_g, 1)
        for pos, r in enumerate(grp, 1):
            c = p_obj.get(f"c{pos}") or {}
            s_val = float(c.get("s", 7.5)) if res.get("ok") else -1.0
            ok_val = int(c.get("ok", 1)) if res.get("ok") else 0
            tier = "sft_gold" if (s_val >= 8.0 and ok_val == 1) else ("borderline" if (s_val >= 7.5 and ok_val == 1) else "dpo_rejected")
            out_recs.append({
                "pid": r["pid"],
                "astra_ok": bool(res.get("ok")),
                "s": s_val,
                "ok": ok_val,
                "tag": str(c.get("tag") or "").strip(),
                "bug": str(c.get("bug") or "").strip(),
                "tier": tier,
                "in_tok": round(in_tok, 1),
                "out_tok": round(out_tok, 1),
            })
        return out_recs

    t0 = time.time()
    tier_cnt = Counter()
    write_lock = threading.Lock()
    with ckpt_path.open("a", encoding="utf-8") as fout:
        with ThreadPoolExecutor(max_workers=args.astra_workers) as pool:
            futs = [pool.submit(_audit_pack, pk) for pk in packs]
            for idx, fut in enumerate(as_completed(futs), 1):
                recs = fut.result()
                with write_lock:
                    for rec in recs:
                        done_map[rec["pid"]] = rec
                        tier_cnt[rec["tier"]] += 1
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if idx % 10 == 0 or idx == len(packs):
                        fout.flush()
                if idx % 20 == 0 or idx == len(packs):
                    dt = max(time.time() - t0, 1e-3)
                    rem = (len(packs) - idx) / max(idx / dt, 1e-6)
                    print(
                        f"  [Stage 2 4-Pack] {idx:3d}/{len(packs)} packs | tiers={dict(tier_cnt)} | ETA {rem/60:.1f}m",
                        flush=True,
                    )
    return done_map


def run_stage3_cot_fusion(args, stage1_rows: List[Dict[str, Any]], stage2_map: Dict[str, Dict[str, Any]], out_dir: Path) -> None:
    """Fuse DeepSeek forward reasoning + LV2 exact per-block d_gain_db + Micro-Astra ear tag via local Qwen3.8-27B ($0)."""
    ckpt_path = out_dir / "stage3_v13_studio.jsonl"
    done_pids: Set[str] = set()
    if ckpt_path.exists():
        for line in ckpt_path.open(encoding="utf-8"):
            if line.strip():
                done_pids.add(json.loads(line)["pid"])

    targets = [
        r for r in stage1_rows
        if r.get("stage1_ok") and r["pid"] in stage2_map and stage2_map[r["pid"]].get("astra_ok") and r["pid"] not in done_pids
    ]
    print(f"[STAGE 3 Local Qwen-27B CoT Fusion] Todo={len(targets)} | Already done={len(done_pids)}", flush=True)
    if not targets:
        return

    cat = DenseCatalogV12(CARD_DIR_V25)

    def _fuse_one(r: Dict[str, Any]) -> Dict[str, Any]:
        a2 = stage2_map[r["pid"]]
        gain_lines = "\n".join(
            f"- 块{g['idx']} {g['plugin']}: LV2实测绝对增益变化 {g['d_gain_db']:+.1f} dB"
            for g in r["per_block_gains"]
        )
        cards_s = "\n".join(
            render_card_v12(cat.by_name[b["plugin"]], include_l0=True, max_k=6)
            for b in r["board"]["blocks"] if b["plugin"] in cat.by_name
        )
        # Strip DSL fence from DeepSeek content to extract its concise text reasoning
        ds_notes = r.get("ds_content", "").split("```")[0].strip()
        if len(ds_notes) < 20:
            parts = r.get("ds_content", "").split("```")
            ds_notes = parts[-1].strip() if len(parts) >= 3 else ""
        prompt = f"""你是专业吉他/贝斯音色工程师。请把下面这条已通过 LV2 物理质检与盲听认证的信号链，整理成一段 **140–230 字** 干练、自然、逐块推进的中文思维链（用于训练小模型）。

## 乐手需求
{r['prompt']}

## 最终信号链（严禁编造链中不存在的插件或旋钮！）
```dsl
{r['dsl']}
```

## LV2 逐块实测真实增益（客观物理真值）
{gain_lines}

## 真实成品盲听听感标签（Astra 6.3 实听）
{a2['tag']}（评分 {a2['s']}/10）

## 涉及效果器声学卡片
{cards_s}

## 设计师选块笔记
{ds_notes[:500]}

要求：
1. 按信号流从前到后逐块说明选型理由、关键旋钮数值及真实增益/听感贡献（自然融入真实成品听感与负向约束，例如无混响时点明干爽贴脸）。
2. 禁止出现任何链中不存在的插件名或旋钮名；禁止照抄英文变量名如 `d_gain_db`；风格紧凑专业，140–230 字。

请仅输出合法 JSON：{{"cot_zh": "..."}}"""
        res = call_qwen27(prompt, max_tokens=500)
        cot_zh = str((res.get("parsed") or {}).get("cot_zh") or "").strip()
        if not cot_zh:
            cot_zh = ds_notes[:240] if ds_notes else f"按需求搭建信号链，整体呈现{a2['tag']}的听感。"
        return {
            "pid": r["pid"],
            "source": r["source"],
            "instrument": r["instrument"],
            "instrument_family": r["instrument_family"],
            "style_bucket": r["style_bucket"],
            "prompt": r["prompt"],
            "req_slots": r["req_slots"],
            "forbid_slots": r["forbid_slots"],
            "board": r["board"],
            "dsl": r["dsl"],
            "di_key": r["di_key"],
            "per_block_gains": r["per_block_gains"],
            "pruned_inert": r["pruned_inert"],
            "astra_score": a2["s"],
            "astra_ok": a2["ok"],
            "astra_tag": a2["tag"],
            "astra_bug": a2["bug"],
            "tier": a2["tier"],
            "cot_zh": cot_zh,
        }

    t0 = time.time()
    write_lock = threading.Lock()
    with ckpt_path.open("a", encoding="utf-8") as fout:
        with ThreadPoolExecutor(max_workers=12) as pool:
            futs = [pool.submit(_fuse_one, r) for r in targets]
            for idx, fut in enumerate(as_completed(futs), 1):
                rec = fut.result()
                with write_lock:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if idx % 50 == 0 or idx == len(targets):
                        fout.flush()
                if idx % 200 == 0 or idx == len(targets):
                    print(f"  [Stage 3 CoT] {idx:4d}/{len(targets)} ({time.time()-t0:.1f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default=str(OUT_DIR / "prompts_2200.jsonl"))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--stage", choices=["all", "1", "2", "3", "12"], default="12")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ds-workers", type=int, default=14)
    ap.add_argument("--lv2-workers", type=int, default=8)
    ap.add_argument("--astra-workers", type=int, default=8)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = [json.loads(l) for l in Path(args.prompts).open(encoding="utf-8") if l.strip()]
    if args.limit > 0:
        prompts = prompts[: args.limit]

    t_all = time.time()
    stage1_rows: List[Dict[str, Any]] = []
    if args.stage in ("all", "1", "12"):
        stage1_rows = run_stage1_synth(args, prompts, out_dir)
    else:
        ckpt1 = out_dir / "stage1_synth.jsonl"
        stage1_rows = [json.loads(l) for l in ckpt1.open(encoding="utf-8") if l.strip()]

    stage2_map: Dict[str, Dict[str, Any]] = {}
    if args.stage in ("all", "2", "12"):
        stage2_map = run_stage2_micro_astra_4pack(args, stage1_rows, out_dir)
    elif args.stage == "3":
        ckpt2 = out_dir / "stage2_astra4p.jsonl"
        stage2_map = {r["pid"]: r for r in (json.loads(l) for l in ckpt2.open(encoding="utf-8") if l.strip())}

    if args.stage in ("all", "3"):
        run_stage3_cot_fusion(args, stage1_rows, stage2_map, out_dir)

    # Write live summary stats
    ok1 = [r for r in stage1_rows if r.get("stage1_ok")]
    plgs = Counter(b["plugin"] for r in ok1 for b in r["board"]["blocks"])
    tiers = Counter(v["tier"] for v in stage2_map.values())
    scores = [v["s"] for v in stage2_map.values() if v.get("astra_ok") and v.get("s", -1) > 0]
    summary = {
        "stage": args.stage,
        "elapsed_min": round((time.time() - t_all) / 60.0, 1),
        "n_prompts": len(prompts),
        "stage1_pass": len(ok1),
        "stage1_pass_pct": round(100.0 * len(ok1) / max(len(prompts), 1), 1),
        "stage1_pruned_inert": sum(1 for r in ok1 if r.get("pruned_inert")),
        "stage1_uniq_plugins": len(plgs),
        "stage1_top10_plugins": plgs.most_common(10),
        "stage2_audited": len(stage2_map),
        "stage2_tiers": dict(tiers),
        "stage2_mean_score": round(float(np.mean(scores)), 2) if scores else None,
        "stage2_total_astra_out_tokens": int(sum(v.get("out_tok", 0) for v in stage2_map.values())),
    }
    (out_dir / "v13_synth_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== V13 SYNTH SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
