#!/usr/bin/env python3
"""V14.2 Zero-Trie Online Multi-Turn LLM-as-User + Perceptual-Jacobian Manifold GRPO.

Key Innovations & Clean Ablation Switches:
  1. 100% ZERO-TRIE Rollouts (`trie_index=None`) with explicit verbatim-copy, anti-loop,
     anti-duplicate-block, anti-multi-amp, and CoT-to-DSL name-consistency rewards!
  2. Multi-Format Realistic Hammer (`style="realistic_v142"`, variable catalog sizes 64..121,
     ZERO `Orbit_*` / `_A1` / `*Amp` suffix bias) + Mixed-Sibling Polarity (`↑` vs `↓反`).
  3. True Online 2-Turn Multi-Turn Interactive GRPO (`K=2`) driven by:
       - Perceptual-Manifold Isotropic Target Sampling (`--target-sampler manifold`, swappable to
         `euclidean_random` for clean 1-flag ablation!)
       - Off-GPU Acoustic-Grounded LLM-as-User (`deepseek-v4.1-flash` via Clash proxy `127.0.0.1:7890`,
         swappable to `--user-sim template` for clean 1-flag ablation!)
       - Real calibrated LV2 Auraloss (`MR-STFT + Mel-AW`) + psychoacoustic direction rewards!

Runs cleanly on 1x RTX 5090 (32 GB, e.g. `cuda:0`) with CPU-swapped frozen reference weights.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import re
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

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
import auraloss_full as al  # type: ignore
import lv2_engine_linux as eng  # type: ignore
import sp_dsl  # type: ignore
from build_v8_multiturn_sft import detect_dead_dry_blocks  # type: ignore
from build_v14_1_varbind_sft import AXIS_SPECS, RANGES, SLOT_DESC  # type: ignore
from build_v14_p2a_dataset import _fmt_num  # type: ignore
from dense_catalog_v12 import SLOT_CN, SLOT_ORDER, render_qwen3_system_prefix  # type: ignore
from dense_catalog_v13 import DenseCatalogV13, SYSTEM_PROMPT_V13_TEMPLATE  # type: ignore
from hammer_alias import HammerAliasMap, _REALISTIC_TRAIN_KNOB_POOLS, _sample_realistic_dev_alias, prompt_mentions_real_brand  # type: ignore
from llm_user_sim import PERSONAS, _LEAK_RE, compute_acoustic_gap  # type: ignore
from ood_procedural_mt import CHORUS_SET, sample_ood_starting_board  # type: ignore
from perceptual_jacobian_sampler import OUT_JAC_PATH, sample_perceptual_manifold_edit  # type: ignore
from shared_prefix_qwen3 import SharedPrefixQwen3ForCausalLM, StaticPrefixGenerator  # type: ignore
from synth_v13_acoustic_tournament import DI_DIR, DI_SPEC, SLOT_SUB_POOLS, pick_di_key  # type: ignore
from train_grpo_v8_multiturn import _detect_think_loop  # type: ignore
from train_grpo_v13_acoustic import _compute_logprobs_chunked, _pack_rl_sample, _seq_token_logprobs  # type: ignore
from train_grpo_v14_p2a import _score_cfr_rollout  # type: ignore
from train_sft_v12_full121 import _collate_suffixes  # type: ignore

CARD_DIR = ROOT / "card_pipeline/out/cards_v25"
OOD_ST_PATH = ROOT / "dataset/v13_ood_rl/ood_st_queries_3500.jsonl"
FALLBACK_ST_PATH = ROOT / "dataset/v13_studio_data/prompts_2200.jsonl"
JAC_BANK_PATH = ROOT / "dataset/v14_2_jacobian_bank_v2/manifold_llm_user_bank.jsonl"
EUC_BANK_PATH = ROOT / "dataset/v14_2_jacobian_bank_v2/euclidean_control_bank.jsonl"
DS_CONN_PATH = ROOT / ".deepseek_channel_conn.json"
PROXY_URL = os.environ.get("PEDALM_PROXY_URL", "http://127.0.0.1:7890")
BASS_ONLY_AMPS = {"GxSVT", "GxVBassPreAmp", "GxCabBass15", "GxAlembic"}

_W_HOST = None
_W_DIS: Dict[str, Tuple[np.ndarray, int, float]] = {}


def _init_worker() -> None:
    global _W_HOST, _W_DIS
    _W_HOST = eng.LV2LinuxEngine(force_rebuild=False)
    _W_DIS = {}
    for k, (fn, max_sec, target_rms) in DI_SPEC.items():
        y_lr, sr, act_sec = eng.load_di_wav(str(DI_DIR / fn), max_sec=max_sec, tail_sec=1.5)
        y_cal = calib.calibrate_di_active_rms(y_lr, sr=sr, act_sec=act_sec, target_act_rms_db=target_rms)
        _W_DIS[k] = (y_cal, int(sr), float(act_sec))
    # Also ensure short keys from jacobian bank exist
    for k, fn, trms in [("rock", "Rock_strat.wav", -26.0), ("funk", "Funk_strat.wav", -26.0), ("chug", "Gibson_chug.wav", -26.0), ("jazz", "Gibson_jazz.wav", -30.5), ("bass", "fingering_bass.wav", -26.0)]:
        if k not in _W_DIS:
            y_lr, sr, act_sec = eng.load_di_wav(str(DI_DIR / fn), max_sec=3.0, tail_sec=1.3)
            y_cal = calib.calibrate_di_active_rms(y_lr, sr=sr, act_sec=act_sec, target_act_rms_db=trms)
            _W_DIS[k] = (y_cal, int(sr), float(act_sec))


def detect_dsl_or_think_loop(text: str) -> bool:
    """Catch BOTH think loops (including amp2, amp3 enumeration!) AND greedy DSL line/plugin repetition loops!"""
    if _detect_think_loop(text):
        return True
    if re.search(r"([A-Za-z_]+)\d+\s*,\s*\1\d+\s*,\s*\1\d+", text):
        return True
    dsl = sp_dsl.extract_sp_dsl_code(text) or ""
    lines = [l.strip() for l in dsl.splitlines() if l.strip()]
    if len(lines) >= 7:
        return True
    if len(lines) >= 2 and len(set(lines)) < len(lines):
        return True
    plugs = [re.match(r"^([A-Za-z0-9_\-]+)\s*\(", l).group(1) for l in lines if re.match(r"^([A-Za-z0-9_\-]+)\s*\(", l)]
    if len(plugs) >= 2 and len(set(plugs)) < len(plugs):
        return True
    return False


def _eval_zero_trie_rollout(task: Dict[str, Any]) -> Dict[str, Any]:
    """Strict Zero-Trie LV2 Rollout Evaluator (ST & Multi-Turn Auraloss + Untouched + Anti-Loop)."""
    text = task["text"]
    di_key = task["di_key"]
    inst = task["inst"]
    mode = task["mode"]  # "st" | "mt_target"
    hmap_dict = task.get("hmap_dict")
    slot_map = task["slot_map"]
    allowed_catalog = set(task.get("allowed_catalog") or slot_map.keys())

    y_di, sr, act_sec = _W_DIS[di_key]
    has_loop = detect_dsl_or_think_loop(text)
    has_orbit = "Orbit_" in text
    raw_b, perr = sp_dsl.extract_board_from_text(text, allow_json_fallback=False)
    if not raw_b or not raw_b.get("blocks"):
        return {"ok": False, "err": f"parse:{perr}", "alias_ok": False, "alias_frac": 0.0, "has_loop": has_loop, "has_orbit": has_orbit, "bad_param": True}

    blocks_raw = raw_b["blocks"]
    raw_plgs = [str(b.get("plugin", "")).strip() for b in blocks_raw]
    dup_block = len(raw_plgs) != len(set(raw_plgs))
    n_blks = len(blocks_raw)

    # Check exact CoT-to-DSL verbatim consistency (stops CoT drift before ```dsl!)
    cot_txt = text.split("```")[0]
    cot_names_ok = all(pn in cot_txt for pn in raw_plgs if pn)

    # Check STRICT 100% verbatim catalog legality (ZERO partial-match leniency!)
    alias_ok = True
    bad_knob = False
    if hmap_dict is not None:
        a2d = hmap_dict["alias_to_dev"]
        a2k = hmap_dict.get("alias_to_knob") or {}
        n_valid = sum(1 for p in raw_plgs if p in a2d)
        alias_frac = n_valid / max(1, n_blks)
        if n_valid < n_blks:
            return {
                "ok": False, "err": "unknown_alias", "alias_ok": False, "alias_frac": alias_frac,
                "dup_block": dup_block, "has_loop": has_loop, "has_orbit": has_orbit, "bad_param": True, "cot_names_ok": cot_names_ok,
            }
        for blk in blocks_raw:
            real_nm = a2d[str(blk["plugin"]).strip()]
            blk["plugin"] = real_nm
            if hmap_dict["mode"] == "anon_full":
                akm = a2k.get(real_nm) or {}
                ps = blk.get("params") or {}
                new_ps = {}
                for k, v in ps.items():
                    if k not in akm:
                        bad_knob = True
                        new_ps[k] = v
                    else:
                        new_ps[akm[k]] = v
                blk["params"] = new_ps
    else:
        n_valid = sum(1 for p in raw_plgs if p in allowed_catalog)
        alias_frac = n_valid / max(1, n_blks)
        if n_valid < n_blks:
            return {
                "ok": False, "err": "unknown_canon", "alias_ok": False, "alias_frac": alias_frac,
                "dup_block": dup_block, "has_loop": has_loop, "bad_param": True, "cot_names_ok": cot_names_ok,
            }

    plgs = [str(b["plugin"]).strip() for b in blocks_raw]
    dead_fx = bool(detect_dead_dry_blocks(blocks_raw))
    rb, rd, valid_score, rsn = calib._resolve_board_on_host(_W_HOST, raw_b)
    if rb is None:
        return {"ok": False, "err": f"resolve:{rsn}", "alias_ok": True, "alias_frac": 1.0, "has_loop": has_loop, "bad_param": True}
    bad_param = bad_knob or (valid_score < 0.99)

    try:
        y_out = _W_HOST.run_dag(rd, y_di) if rd is not None else _W_HOST.run_serial_chain(rb, y_di)
        y_out = np.asarray(y_out, dtype=np.float32)
        if y_out.size == 0 or not np.all(np.isfinite(y_out)) or float(np.sqrt(np.mean(y_out.astype(np.float64) ** 2))) < 1e-6:
            return {"ok": False, "err": "silent_or_nan", "alias_ok": True, "alias_frac": 1.0, "has_loop": has_loop, "bad_param": bad_param}
    except Exception as e:
        return {"ok": False, "err": f"lv2:{e}", "alias_ok": True, "alias_frac": 1.0, "has_loop": has_loop, "bad_param": bad_param}

    metrics = eng.compute_guitar_psychoacoustics(y_out, sr=sr, active_sec=act_sec)
    amps = [p for p in plgs if slot_map.get(p) == "amp"]
    cabs = [p for p in plgs if slot_map.get(p) == "cab"]
    builtin_cab_set = set(task.get("builtin_cab_amps") or [])
    need_cab_missing = bool(amps) and (not cabs) and (not any(a in builtin_cab_set for a in amps))
    out: Dict[str, Any] = {
        "ok": True, "alias_ok": True, "alias_frac": 1.0, "bad_param": bad_param,
        "dead_fx": dead_fx, "dup_block": dup_block, "has_loop": has_loop, "has_orbit": has_orbit,
        "multi_amp": len(amps) >= 2, "has_amp": len(amps) >= 1, "has_cab": len(cabs) >= 1,
        "need_cab_missing": need_cab_missing, "amps": amps,
        "g_bass_amp": (inst == "guitar") and any(p in BASS_ONLY_AMPS for p in plgs),
        "cot_names_ok": cot_names_ok, "plugins": plgs, "board_real": raw_b, "metrics": metrics,
    }

    if mode == "st":
        forbid = set(task.get("forbid_slots") or [])
        req = list(task.get("req_slots") or [])
        plg_slots = {slot_map.get(p, "") for p in plgs}
        neg_viol = (
            ("reverb" in forbid and ("reverb" in plg_slots or float(metrics.get("tail_vs_body_db", -40.0)) > -25.0))
            or ("delay" in forbid and "delay" in plg_slots)
            or ("chorus" in forbid and any(p in CHORUS_SET for p in plgs))
        )
        req_miss = 0
        for rsl in req:
            if rsl in SLOT_SUB_POOLS:
                if not any(p in SLOT_SUB_POOLS[rsl] for p in plgs):
                    req_miss += 1
            elif rsl not in plg_slots:
                req_miss += 1
        # Real physical Clean-vs-HighGain acoustic match gate (kills SoldanoSLO100 / high-gain collapse on clean prompts!)
        prompt_str = str(task.get("prompt") or "")
        thd_map = task.get("amp_thd_map") or {}
        amp_thd = max((float(thd_map.get(a, 0.0)) for a in amps), default=0.0)
        crest_db = float(metrics.get("crest_db", 12.0))
        want_clean = (
            any(w in prompt_str for w in ("清音", "干净", "爵士", "放克", "后摇", "氛围", "净空", "洁净", "clean", "jazz", "funk"))
            and not any(w in prompt_str for w in ("重金属", "金属", "凶猛", "高增益", "法兹", "重失真", "重型", "metal", "djent", "fuzz"))
        )
        want_higain = any(w in prompt_str for w in ("重金属", "金属", "凶猛", "高增益", "法兹", "重失真", "重型", "闷音", "metal", "djent", "fuzz"))
        acoustic_mismatch = False
        if want_clean and (amp_thd > 0.16 or crest_db < 9.5):
            acoustic_mismatch = True
        elif want_higain and (amp_thd < 0.04 and "drive" not in plg_slots and crest_db > 13.5):
            acoustic_mismatch = True
        out["neg_viol"] = neg_viol
        out["req_miss"] = req_miss
        out["acoustic_mismatch"] = acoustic_mismatch
        out["amps"] = amps
    else:
        # Multi-Turn Target Auraloss + Untouched Preservation (supports 1-block AND 2-block compound targets!)
        prev_b = task["prev_board"]
        tgt_b = task["target_board"]
        rb_t, rd_t, _, _ = calib._resolve_board_on_host(_W_HOST, tgt_b)
        rb_p, rd_p, _, _ = calib._resolve_board_on_host(_W_HOST, prev_b)
        y_tgt = np.asarray(_W_HOST.run_dag(rd_t, y_di) if rd_t is not None else _W_HOST.run_serial_chain(rb_t, y_di), dtype=np.float32)
        y_prev = np.asarray(_W_HOST.run_dag(rd_p, y_di) if rd_p is not None else _W_HOST.run_serial_chain(rb_p, y_di), dtype=np.float32)

        am_cur = al.evaluate_pair_auraloss(y_out, y_tgt, sr=sr, align_lufs=True, target_lufs=-18.0, device="cpu")
        am_prev = al.evaluate_pair_auraloss(y_prev, y_tgt, sr=sr, align_lufs=True, target_lufs=-18.0, device="cpu")
        dist_cur = 0.5 * float(am_cur["mr_stft"]) + 0.5 * float(am_cur["mel_aw"])
        dist_prev = 0.5 * float(am_prev["mr_stft"]) + 0.5 * float(am_prev["mel_aw"])
        auraloss_progress = dist_prev - dist_cur

        tgt_plgs = set(task.get("target_plugins") or ([task["target_plugin"]] if task.get("target_plugin") else []))
        prev_map = {str(b["plugin"]).strip(): (b.get("params") or {}) for b in prev_b["blocks"]}
        cur_map = {str(b["plugin"]).strip(): (b.get("params") or {}) for b in blocks_raw}
        other_plgs = [p for p in prev_map if p not in tgt_plgs]
        n_unt_ok = 0
        for op in other_plgs:
            if op in cur_map and all(abs(float(cur_map[op].get(k, -999)) - float(v)) <= 0.05 for k, v in prev_map[op].items()):
                n_unt_ok += 1
        unt_frac = (n_unt_ok / len(other_plgs)) if other_plgs else 1.0
        extra_added = len([p for p in cur_map if p not in prev_map])

        m_tgt = eng.compute_guitar_psychoacoustics(y_tgt, sr=sr, active_sec=act_sec)
        m_prev = eng.compute_guitar_psychoacoustics(y_prev, sr=sr, active_sec=act_sec)
        gap_cur = compute_acoustic_gap(metrics, m_tgt, phi_cur=min(1.0, dist_cur / 4.0), prev_metrics=m_prev, phi_prev=min(1.0, dist_prev / 4.0))

        # Fraction of intended target blocks actually edited (enforces BOTH blocks in compound 2-way!)
        n_tgt_hit = sum(1 for tp in tgt_plgs if tp in cur_map and cur_map[tp] != prev_map.get(tp))
        tgt_hit_frac = n_tgt_hit / max(1, len(tgt_plgs))
        out.update({
            "dist_prev": round(dist_prev, 3),
            "dist_cur": round(dist_cur, 3),
            "auraloss_progress": round(auraloss_progress, 3),
            "unt_frac": round(unt_frac, 3),
            "extra_added": extra_added,
            "changed_tgt": n_tgt_hit > 0,
            "tgt_hit_frac": round(tgt_hit_frac, 3),
            "gap_cur": gap_cur,
            "m_tgt": m_tgt,
        })
    return out


def _safe_map_lv2(pool: ProcessPoolExecutor, tasks: List[Dict[str, Any]]) -> Tuple[ProcessPoolExecutor, List[Dict[str, Any]]]:
    if not tasks:
        return pool, []
    try:
        return pool, list(pool.map(_eval_zero_trie_rollout, tasks))
    except BrokenProcessPool:
        try:
            pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        outs: List[Dict[str, Any]] = []
        for t in tasks:
            sp = ProcessPoolExecutor(max_workers=1, initializer=_init_worker)
            try:
                outs.append(sp.submit(_eval_zero_trie_rollout, t).result(timeout=45))
            except Exception as e:
                outs.append({"ok": False, "err": f"segfault:{type(e).__name__}", "alias_ok": False, "alias_frac": 0.0, "has_loop": False, "bad_param": True})
            finally:
                try:
                    sp.shutdown(wait=False, cancel_futures=True)
                except Exception:
                    pass
        return ProcessPoolExecutor(max_workers=8, initializer=_init_worker), outs


def _score_st_rollout(ev: Dict[str, Any], overused_amps: Optional[Set[str]] = None) -> float:
    if ev.get("has_orbit"):
        return -2.2
    if ev.get("has_loop") or ev.get("dup_block"):
        return -2.0
    if not ev.get("alias_ok"):
        return -1.7 + 0.5 * float(ev.get("alias_frac", 0.0))
    if not ev.get("ok"):
        return -1.4
    r = 1.15
    if ev.get("acoustic_mismatch"):
        r -= 1.15
    if ev.get("need_cab_missing"):
        r -= 0.95
    if ev.get("bad_param"):
        r -= 0.75
    if ev.get("dead_fx"):
        r -= 0.7
    if ev.get("multi_amp"):
        r -= 1.05
    if ev.get("g_bass_amp"):
        r -= 0.8
    if not ev.get("has_amp"):
        r -= 0.6
    if ev.get("neg_viol"):
        r -= 1.0
    r -= 0.45 * int(ev.get("req_miss", 0))
    if overused_amps and any(a in overused_amps for a in (ev.get("amps") or [])):
        r -= 0.35
    if ev.get("cot_names_ok"):
        r += 0.15
    return r


def _score_mt_rollout(ev: Dict[str, Any]) -> float:
    if ev.get("has_loop") or ev.get("dup_block"):
        return -2.0
    if not ev.get("alias_ok"):
        return -1.7 + 0.5 * float(ev.get("alias_frac", 0.0))
    if not ev.get("ok"):
        return -1.4
    prog = float(ev.get("auraloss_progress", 0.0))
    dist_cur = float(ev.get("dist_cur", 3.0))
    r = max(-1.2, min(1.6, 1.35 * prog))
    if dist_cur <= 0.65:
        r += 0.65
    elif dist_cur <= 1.05:
        r += 0.25
    r += 0.45 * (float(ev.get("unt_frac", 1.0)) - 0.5)
    # Explicitly reward editing ALL intended blocks in compound 2-way tasks!
    tgt_hit_frac = float(ev.get("tgt_hit_frac", 1.0 if ev.get("changed_tgt") else 0.0))
    r += 0.55 * (tgt_hit_frac - 0.5)
    if ev.get("extra_added", 0) > 0:
        r -= 0.5 * int(ev["extra_added"])
    if ev.get("bad_param"):
        r -= 0.6
    if ev.get("dead_fx"):
        r -= 0.5
    return r


def _is_clean_user_uttr(q: str) -> bool:
    q = (q or "").strip()
    if not q or len(q) < 7 or len(q) > 68:
        return False
    if q[-1] in ("，", ",", "：", ":", "、"):
        return False
    bad_meta = (
        "我需要", "需要一个", "我只需", "用户要求", "请输出", "不要数字", "不用数字",
        "不用数值", "不要数值", "英文", "术语", "微调指令", "中文指令", "乐手指令",
        "汉语指令", "根据要求", "吉他手请求", "14-", "14–", "14到", "12-", "12–",
        "避免", "口吻", "单句", "一句", "字数", "插件名", "旋钮", "符号", "串联",
        "涵盖", "控制字数", "不涉及", "中文表达", "调音指令",
    )
    return not any(m in q for m in bad_meta)


def _template_turn1_from_ep(ep: Dict[str, Any]) -> str:
    """Deterministic, acoustically-faithful template Turn-1 instruction (for fair Template vs LLM-User ablation)."""
    g = ep.get("gap") or {}
    cues: List[str] = []
    if float(g.get("low_gap_db", 0.0)) >= 1.2:
        cues.append("低频降一点收紧")
    elif float(g.get("low_gap_db", 0.0)) <= -1.2:
        cues.append("低频加重一点更厚实")
    if float(g.get("high_gap_db", 0.0)) >= 1.2 or float(g.get("centroid_gap_hz", 0.0)) >= 180:
        cues.append("高频压暗柔和一点")
    elif float(g.get("high_gap_db", 0.0)) <= -1.2 or float(g.get("centroid_gap_hz", 0.0)) <= -180:
        cues.append("高频再提亮通透一点")
    if float(g.get("crest_gap_db", 0.0)) >= 1.0:
        cues.append("饱和或压缩感再加强一点")
    elif float(g.get("crest_gap_db", 0.0)) <= -1.0:
        cues.append("失真或压缩收轻更干净一点")
    mp = ep.get("m_prev") or {}
    mt = ep.get("m_tgt") or {}
    if "tail_vs_body_db" in mp and "tail_vs_body_db" in mt:
        tg = float(mp["tail_vs_body_db"]) - float(mt["tail_vs_body_db"])
        if tg >= 2.0:
            cues.append("空间尾音收干爽一点")
        elif tg <= -2.0:
            cues.append("空间尾音调湿润绵延一点")
    if not cues:
        cues.append(f"微调当前{SLOT_CN.get(ep.get('target_slot', ''), '模块')}的参数让音色更贴合")
    return "，同时".join(cues[:2]) + "，其余单块保持不动。"


def _online_turn2_user_feedback(
    conn: Optional[Dict[str, str]],
    ev1: Dict[str, Any],
    inst: str,
    user_sim: str,
) -> str:
    """Generate Turn-2 interactive guitarist feedback from real LV2 gap(B_1 vs B*)."""
    g = ev1["gap_cur"]
    cues = []
    if g["low_gap_db"] >= 1.1:
        cues.append("低频还是有点轰/太厚，再收紧点")
    elif g["low_gap_db"] <= -1.1:
        cues.append("低频还是偏单薄，再厚实一点")
    if g["mid_gap_db"] >= 1.1:
        cues.append("中频略顶，稍微收柔和些")
    elif g["mid_gap_db"] <= -1.1:
        cues.append("中频不够突出，再靠前饱满点")
    if g["high_gap_db"] >= 1.1 or g["centroid_gap_hz"] >= 170:
        cues.append("高频有点太亮/刺耳了，往暗暖收一点")
    elif g["high_gap_db"] <= -1.1 or g["centroid_gap_hz"] <= -170:
        cues.append("高频还是偏闷不够透，再提亮一些")
    if g["crest_gap_db"] >= 0.9:
        cues.append("失真或压实感还差一点火候，再加强些")
    elif g["crest_gap_db"] <= -0.9:
        cues.append("刚才推得有点过猛太糊了，往回收干净一些")
    if not cues:
        cues.append("方向接近了但还差一点到位，顺着刚才的方向再微调精细一点")

    if user_sim == "template" or conn is None:
        return "，".join(cues[:2]) + "，其他单块别动。"

    inst_zh = "电贝斯" if inst == "bass" else "电吉他"
    prompt = (
        f"你是正在棚里试音的{inst_zh}乐手。刚才音色师改了一轮，你听完发现还有这些残留差距：\n- "
        + "\n- ".join(cues[:2])
        + "\n请用一句自然口语化的中文给出下一轮微调反馈（12–28字，绝不出现英文设备名/旋钮名/数字）："
    )
    url = conn["url"].rstrip("/") + "/v1/chat/completions"
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({"http": PROXY_URL, "https": PROXY_URL}))
        if PROXY_URL
        else urllib.request.build_opener()
    )
    payload = {"model": "deepseek-v4.1-flash", "messages": [{"role": "user", "content": prompt}], "temperature": 0.7, "max_tokens": 256}
    try:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {conn['key']}", "Content-Type": "application/json", "User-Agent": "curl/8.0"},
        )
        with opener.open(req, timeout=25) as r:
            data = json.loads(r.read().decode("utf-8"))
        txt = (data["choices"][0]["message"].get("content") or "").strip().strip("「」\"'“”").splitlines()[0]
        txt = _LEAK_RE.sub("", txt).strip()
        if _is_clean_user_uttr(txt):
            return txt
    except Exception:
        pass
    return "，".join(cues[:2]) + "，其他别动。"


def _build_online_cfr_v142_step(rng: random.Random) -> Tuple[str, List[Dict[str, Any]]]:
    """Mixed-sibling polarity GRPO step using `realistic_v142` multi-format hardware names (ZERO `_A1`!)."""
    local_used: Set[str] = set()
    entries = []
    for sl in ("comp", "drive", "amp", "eq_filter", "mod_pitch", "delay", "reverb"):
        dev = _sample_realistic_dev_alias(rng, local_used)
        kp = list(rng.choice(_REALISTIC_TRAIN_KNOB_POOLS))
        rng.shuffle(kp)
        axs = rng.sample(AXIS_SPECS, 3)
        knobs = []
        for ki in range(3):
            ax_s, ax_zh, up_q, dn_q = axs[ki]
            mn, mx, df = rng.choice(RANGES)
            knobs.append({"sym": kp[ki], "ax": ax_s, "up_q": up_q, "dn_q": dn_q, "mn": mn, "mx": mx, "df": df, "is_neg": (ki % 2 == 1)})
        rng.shuffle(knobs)
        entries.append((sl, dev, knobs))

    idx_lines = [f"- {SLOT_CN[sl]}: {dev}" for sl, dev, _ in entries]
    card_lines = []
    for sl, dev, knobs in entries:
        card_lines.append(f"## {SLOT_CN[sl]}")
        kparts = [f"{k['sym']}={_fmt_num(k['df'])}[{_fmt_num(k['mn'])}..{_fmt_num(k['mx'])}]{k['ax']}{'↓反' if k['is_neg'] else '↑'}" for k in knobs]
        card_lines.append(f"[{dev}|S] 实测可控{SLOT_DESC.get(sl, ('效果器',))[0]}\n  " + "; ".join(kparts))
    sys_p = SYSTEM_PROMPT_V13_TEMPLATE.format(top_index="\n".join(idx_lines), card_bank="\n".join(card_lines))

    tasks = []
    for sl, dev, knobs in rng.sample(entries, 4):
        tk = rng.choice(knobs)
        keep_k = next(k for k in knobs if k["sym"] != tk["sym"])
        want_up = rng.random() < 0.5
        move_up = (not want_up) if tk["is_neg"] else want_up
        q = rng.choice(tk["up_q"] if want_up else tk["dn_q"])
        iv = round(tk["mn"] + rng.uniform(0.35, 0.65) * (tk["mx"] - tk["mn"]), 2)
        vk = round(keep_k["mn"] + rng.uniform(0.35, 0.65) * (keep_k["mx"] - keep_k["mn"]), 2)
        args_s = f"{keep_k['sym']}={_fmt_num(vk)}, {tk['sym']}={_fmt_num(iv)}" if rng.random() < 0.5 else f"{tk['sym']}={_fmt_num(iv)}, {keep_k['sym']}={_fmt_num(vk)}"
        u_msg = f"当前 LV2 音色链：\n```dsl\n{dev}({args_s})\n```\n\n修改需求：只调 {dev} 的 {tk['sym']}，{q}"
        tasks.append({
            "u_msg": u_msg, "dev": dev, "k_tgt": tk["sym"], "k_keep": keep_k["sym"],
            "iv": iv, "v_keep": vk, "mn": tk["mn"], "mx": tk["mx"], "move_up": move_up, "is_neg": tk["is_neg"],
        })
    return sys_p, tasks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-steps", type=int, default=60)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--ppo-mb-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.0e-6)
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--target-sampler", choices=("manifold", "euclidean_random"), default="manifold")
    ap.add_argument("--user-sim", choices=("llm", "template"), default="llm")
    ap.add_argument("--no-hammer-cfr", action="store_true", help="Ablation switch: disable Hammer & Counterfactual steps")
    ap.add_argument("--seed", type=int, default=20261226)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cat = DenseCatalogV13(CARD_DIR)
    slot_map = {p["name"]: p["slot"] for p in cat.profiles}
    amp_thd_map = {p["name"]: float((p.get("default_psycho") or {}).get("saturation_thd", 0.0)) for p in cat.profiles if p["slot"] == "amp"}
    builtin_cab_amps = [p["name"] for p in cat.profiles if p["slot"] == "amp" and any("自带箱体" in str(t) for t in (p.get("topology_hints") or []))]
    canon_sys = cat.canonical_system_prompt(max_k=8)
    jac_devices = json.loads(OUT_JAC_PATH.read_text(encoding="utf-8"))["devices"]

    # Load Turn-1 pre-verbalized Perceptual-Jacobian bank (or Euclidean bank for ablation!)
    bank_p = JAC_BANK_PATH if args.target_sampler == "manifold" else EUC_BANK_PATH
    mt_bank = [
        r for r in (json.loads(l) for l in bank_p.read_text(encoding="utf-8").splitlines() if l.strip())
        if _is_clean_user_uttr(str(r.get("user_query") or ""))
    ] if bank_p.exists() else []
    rng.shuffle(mt_bank)
    ds_conn = json.loads(DS_CONN_PATH.read_text(encoding="utf-8")) if (args.user_sim == "llm" and DS_CONN_PATH.exists()) else None

    st_src = OOD_ST_PATH if OOD_ST_PATH.exists() else FALLBACK_ST_PATH
    st_pool = [json.loads(ln) for ln in st_src.open(encoding="utf-8") if ln.strip()]
    st_nonbrand = [r for r in st_pool if not prompt_mentions_real_brand(r.get("prompt", ""))]
    rng.shuffle(st_pool); rng.shuffle(st_nonbrand)

    tok = AutoTokenizer.from_pretrained(args.init_model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)

    print(
        f"[V14.2 Zero-Trie GRPO] steps={args.max_steps} | sampler={args.target_sampler} | user_sim={args.user_sim} | "
        f"no_hammer_cfr={args.no_hammer_cfr} | mt_bank={len(mt_bank)} | device={args.device}",
        flush=True,
    )

    policy_base = AutoModelForCausalLM.from_pretrained(args.init_model, dtype=torch.bfloat16, trust_remote_code=True).to(device)
    policy_base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    policy_wrap = SharedPrefixQwen3ForCausalLM(policy_base)
    ref_state_cpu = {k: v.detach().cpu().clone() for k, v in policy_base.state_dict().items()}

    opt = torch.optim.AdamW(policy_base.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    lv2_pool = ProcessPoolExecutor(max_workers=8, initializer=_init_worker)
    log_rows: List[Dict[str, Any]] = []
    st_ptr = nb_ptr = mt_ptr = 0

    if args.no_hammer_cfr:
        cycle = ["mt_canon", "mt_canon", "canon_st", "mt_canon", "mt_canon"]
    else:
        # 40% Online 2-Turn Perceptual-Jacobian + LLM-User (20% canon, 20% realistic_v142 Hammer),
        # 35% Realistic-Hammer Zero-Trie Variable-Length ST, 15% Realistic Mixed-Sibling CFR, 10% Canon ST
        cycle = [
            "mt_ham", "hdev_var", "mt_canon", "hfull_var", "cfr_v142",
            "mt_ham", "hdev_var", "mt_canon", "hfull_var", "canon_st",
        ]

    try:
        for step in range(1, args.max_steps + 1):
            t_step = time.time()
            regime = cycle[(step - 1) % len(cycle)]
            policy_base.gradient_checkpointing_disable()
            policy_base.eval()
            policy_base.config.use_cache = True

            samples: List[Dict[str, Any]] = []
            sm: Dict[str, Any] = {"step": step, "regime": regime}

            if regime == "cfr_v142":
                step_sys, cfr_tasks = _build_online_cfr_v142_step(rng)
                step_prefix_txt = render_qwen3_system_prefix(tok, step_sys)
                step_prefix_ids = torch.tensor([tok(step_prefix_txt, add_special_tokens=False)["input_ids"]], dtype=torch.long, device=device)
                sp_gen = StaticPrefixGenerator(policy_base, tok, step_sys, offload_base_cache=False)
                all_r, n_ok, n_tot = [], 0, 0
                for ct in cfr_tasks:
                    msgs = [{"role": "user", "content": ct["u_msg"]}]
                    p_suf = sp_gen._suffix_ids(msgs)[0].tolist()
                    texts, _, rlists = sp_gen.generate_group_sampled(msgs, num_samples=args.group_size, max_new_tokens=360, temperature=0.75, top_p=0.92)
                    rews = [_score_cfr_rollout(tx, ct) for tx in texts]
                    all_r.extend(rews); n_ok += sum(1 for x in rews if x > 0.5); n_tot += len(rews)
                    mu, sd = float(np.mean(rews)), float(np.std(rews))
                    for i in range(args.group_size):
                        adv = max(-2.5, min(2.5, (rews[i] - mu) / (sd + 0.20)))
                        if abs(adv) > 1e-3 and rlists[i]:
                            s_ids, s_lbl = _pack_rl_sample(p_suf, rlists[i])
                            samples.append({"suf_ids": s_ids, "suf_lbl": s_lbl, "adv": float(adv)})
                del sp_gen; torch.cuda.empty_cache()
                sm["cfr_r"] = round(float(np.mean(all_r)), 3); sm["cfr_acc"] = f"{n_ok}/{n_tot}"

            elif regime in ("mt_canon", "mt_ham"):
                # True Online 2-Turn Interactive Multi-Turn GRPO (K=2) with Perceptual-Jacobian GT & Off-GPU LLM-User!
                if regime == "mt_ham":
                    hmode = "anon_dev"
                    step_sys, hmap = cat.sample_shuffled_catalog(rng, mode=hmode, namespace="train", max_k=8, style="realistic_v142")
                    hmap_dict = {"mode": hmode, "alias_to_dev": hmap.alias_to_dev, "alias_to_knob": hmap.alias_to_knob}
                else:
                    step_sys, hmap, hmap_dict = canon_sys, None, None

                step_prefix_txt = render_qwen3_system_prefix(tok, step_sys)
                step_prefix_ids = torch.tensor([tok(step_prefix_txt, add_special_tokens=False)["input_ids"]], dtype=torch.long, device=device)
                sp_gen = StaticPrefixGenerator(policy_base, tok, step_sys, offload_base_cache=True)

                # Pick 2 episodes from bank (works symmetrically for BOTH manifold & euclidean_random!)
                eps = []
                for _ in range(2):
                    if mt_bank:
                        ep = copy.deepcopy(mt_bank[mt_ptr % len(mt_bank)])
                        mt_ptr += 1
                    else:
                        b0, inst = sample_ood_starting_board(cat.by_name, cat.by_slot, rng)
                        ed = sample_perceptual_manifold_edit(b0, cat.by_name, jac_devices, rng, mode=args.target_sampler)
                        if not ed:
                            continue
                        ep = {"instrument": inst, "di_key": "bass" if inst == "bass" else "rock", **ed, "user_query": ""}
                    if args.user_sim == "template" or not ep.get("user_query"):
                        ep["user_query"] = _template_turn1_from_ep(ep)
                    eps.append(ep)

                # --- TURN 1 ROLLOUTS (100% ZERO-TRIE!) ---
                t1_groups = []
                t1_tasks = []
                for ep in eps:
                    p_dsl = sp_dsl.board_json_to_sp_dsl(ep["prev_board"], omit_defaults=True)
                    if hmap is not None:
                        p_dsl = hmap.alias_dsl_text(p_dsl)
                    u1 = f"当前 LV2 音色链：\n```dsl\n{p_dsl}\n```\n\n修改需求：{ep['user_query']}"
                    msgs1 = [{"role": "user", "content": u1}]
                    p_suf1 = sp_gen._suffix_ids(msgs1)[0].tolist()
                    texts1, _, rlists1 = sp_gen.generate_group_sampled(msgs1, num_samples=args.group_size, max_new_tokens=480, temperature=0.75, top_p=0.92)
                    t1_groups.append({"ep": ep, "u1": u1, "p_suf1": p_suf1, "texts1": texts1, "rlists1": rlists1})
                    ep_tgt_plgs = [eb["plugin"] for eb in (ep.get("edited_blocks") or [])] or [ep["target_plugin"]]
                    for tx in texts1:
                        t1_tasks.append({
                            "text": tx, "di_key": ep["di_key"], "inst": ep["instrument"], "mode": "mt_target",
                            "hmap_dict": hmap_dict, "slot_map": slot_map,
                            "prev_board": ep["prev_board"], "target_board": ep["target_board"],
                            "target_plugin": ep["target_plugin"], "target_plugins": ep_tgt_plgs,
                        })

                lv2_pool, t1_evs = _safe_map_lv2(lv2_pool, t1_tasks)
                t1_rews = [_score_mt_rollout(e) for e in t1_evs]

                # --- TURN 2 INTERACTIVE CLOSED LOOP (for valid non-converged Turn-1 candidates!) ---
                t2_meta = []
                fb_jobs = []
                for gi, g in enumerate(t1_groups):
                    ep = g["ep"]
                    for si in range(args.group_size):
                        ev1 = t1_evs[gi * args.group_size + si]
                        if ev1.get("ok") and float(ev1.get("dist_cur", 9.0)) > 0.75:
                            fb_jobs.append((gi, si, ev1, ep["instrument"]))

                fb_map: Dict[Tuple[int, int], str] = {}
                if fb_jobs:
                    with ThreadPoolExecutor(max_workers=8) as ex_fb:
                        futs = {ex_fb.submit(_online_turn2_user_feedback, ds_conn, ev1, inst, args.user_sim): (gi, si) for gi, si, ev1, inst in fb_jobs}
                        for fut, key in futs.items():
                            fb_map[key] = fut.result()

                t2_tasks = []
                for gi, g in enumerate(t1_groups):
                    ep = g["ep"]
                    for si in range(args.group_size):
                        if (gi, si) not in fb_map:
                            continue
                        u2 = fb_map[(gi, si)]
                        msgs2 = [
                            {"role": "user", "content": g["u1"]},
                            {"role": "assistant", "content": g["texts1"][si]},
                            {"role": "user", "content": u2},
                        ]
                        p_suf2 = sp_gen._suffix_ids(msgs2)[0].tolist()
                        texts2, _, rlists2 = sp_gen.generate_group_sampled(msgs2, num_samples=2, max_new_tokens=420, temperature=0.72, top_p=0.92)
                        ev1 = t1_evs[gi * args.group_size + si]
                        ep_tgt_plgs = [eb["plugin"] for eb in (ep.get("edited_blocks") or [])] or [ep["target_plugin"]]
                        for k2 in range(len(texts2)):
                            t2_meta.append({"gi": gi, "si": si, "p_suf2": p_suf2, "rlist2": rlists2[k2]})
                            t2_tasks.append({
                                "text": texts2[k2], "di_key": ep["di_key"], "inst": ep["instrument"], "mode": "mt_target",
                                "hmap_dict": hmap_dict, "slot_map": slot_map,
                                "prev_board": ev1["board_real"], "target_board": ep["target_board"],
                                "target_plugin": ep["target_plugin"], "target_plugins": ep_tgt_plgs,
                            })

                del sp_gen; torch.cuda.empty_cache()

                lv2_pool, t2_evs = _safe_map_lv2(lv2_pool, t2_tasks) if t2_tasks else (lv2_pool, [])
                t2_rews = [_score_mt_rollout(e) for e in t2_evs]

                # Combine Turn-1 discounted return-to-go G_1 = r_1 + 0.75 * mean(r_2) + Turn-2 advantages!
                t2_by_parent: Dict[Tuple[int, int], List[float]] = {}
                for m2, r2 in zip(t2_meta, t2_rews):
                    t2_by_parent.setdefault((m2["gi"], m2["si"]), []).append(r2)

                for gi, g in enumerate(t1_groups):
                    g_rets = []
                    for si in range(args.group_size):
                        r1 = t1_rews[gi * args.group_size + si]
                        r2s = t2_by_parent.get((gi, si))
                        g_rets.append(r1 + (0.75 * float(np.mean(r2s)) if r2s else 0.0))
                    mu, sd = float(np.mean(g_rets)), float(np.std(g_rets))
                    for si in range(args.group_size):
                        adv = max(-2.5, min(2.5, (g_rets[si] - mu) / (sd + 0.20)))
                        if abs(adv) > 1e-3 and g["rlists1"][si]:
                            s_ids, s_lbl = _pack_rl_sample(g["p_suf1"], g["rlists1"][si])
                            samples.append({"suf_ids": s_ids, "suf_lbl": s_lbl, "adv": float(adv)})

                # Add Turn-2 direct advantages (grouped per parent)
                for pkey, idxs in ((pk, [i for i, m2 in enumerate(t2_meta) if (m2["gi"], m2["si"]) == pk]) for pk in t2_by_parent):
                    rs = [t2_rews[i] for i in idxs]
                    mu, sd = float(np.mean(rs)), float(np.std(rs))
                    for i in idxs:
                        adv = max(-2.5, min(2.5, (t2_rews[i] - mu) / (sd + 0.20)))
                        if abs(adv) > 1e-3 and t2_meta[i]["rlist2"]:
                            s_ids, s_lbl = _pack_rl_sample(t2_meta[i]["p_suf2"], t2_meta[i]["rlist2"])
                            samples.append({"suf_ids": s_ids, "suf_lbl": s_lbl, "adv": float(adv)})

                sm["mt_t1_r"] = round(float(np.mean(t1_rews)), 3) if t1_rews else 0.0
                sm["mt_t2_r"] = round(float(np.mean(t2_rews)), 3) if t2_rews else 0.0
                sm["mt_alias_ok"] = f"{sum(1 for e in t1_evs if e.get('alias_ok'))}/{len(t1_evs)}"
                sm["mt_loop"] = sum(1 for e in t1_evs + t2_evs if e.get("has_loop"))
                sm["mt_prog"] = round(float(np.mean([e.get("auraloss_progress", 0.0) for e in t1_evs if e.get("ok")] or [0.0])), 3)

            else:
                # Zero-Trie ST GRPO (Realistic-Hammer Variable-Length 72..121 OR Canonical Anchor!)
                if regime == "canon_st":
                    step_sys, hmap, hmap_dict, allowed_cat = canon_sys, None, None, set(cat.canonical_names)
                    st_batch = [st_pool[(st_ptr + i) % len(st_pool)] for i in range(3)]
                    st_ptr += 3
                else:
                    hmode = "anon_dev"
                    k_size = rng.choice([76, 96, 121])
                    if k_size == 121:
                        step_sys, hmap = cat.sample_shuffled_catalog(rng, mode=hmode, namespace="train", max_k=8, style="realistic_v142")
                        allowed_cat = set(cat.canonical_names)
                    else:
                        step_sys, hmap, chosen = cat.sample_sub_catalog(rng, k_target=k_size, mode=hmode, namespace="train", max_k=8, style="realistic_v142")
                        allowed_cat = set(chosen)
                    hmap_dict = {"mode": hmode, "alias_to_dev": hmap.alias_to_dev, "alias_to_knob": hmap.alias_to_knob}
                    st_batch = [st_nonbrand[(nb_ptr + i) % len(st_nonbrand)] for i in range(3)]
                    nb_ptr += 3

                step_prefix_txt = render_qwen3_system_prefix(tok, step_sys)
                step_prefix_ids = torch.tensor([tok(step_prefix_txt, add_special_tokens=False)["input_ids"]], dtype=torch.long, device=device)
                sp_gen = StaticPrefixGenerator(policy_base, tok, step_sys, offload_base_cache=True)

                st_groups, lv2_tasks = [], []
                for r in st_batch:
                    msgs = [{"role": "user", "content": r["prompt"]}]
                    p_suf = sp_gen._suffix_ids(msgs)[0].tolist()
                    texts, _, rlists = sp_gen.generate_group_sampled(msgs, num_samples=args.group_size, max_new_tokens=560, temperature=0.88, top_p=0.94)
                    st_groups.append({"p_suf": p_suf, "rlists": rlists})
                    dk = r.get("di_key") if r.get("di_key") in DI_SPEC else pick_di_key(r)
                    inst = r.get("instrument", "guitar")
                    for tx in texts:
                        lv2_tasks.append({
                            "text": tx, "di_key": dk, "inst": inst, "mode": "st", "prompt": r.get("prompt", ""),
                            "hmap_dict": hmap_dict, "slot_map": slot_map, "amp_thd_map": amp_thd_map,
                            "builtin_cab_amps": builtin_cab_amps,
                            "allowed_catalog": list(allowed_cat),
                            "forbid_slots": r.get("forbid_slots") or [], "req_slots": r.get("req_slots") or [],
                        })
                del sp_gen; torch.cuda.empty_cache()

                lv2_pool, evs = _safe_map_lv2(lv2_pool, lv2_tasks)
                # Cross-prompt amp collapse detector: if any single amp appears in >= 60% of valid rollouts across 3 distinct prompts!
                amp_freq: Dict[str, int] = {}
                n_val_st = 0
                for e in evs:
                    if e.get("ok"):
                        n_val_st += 1
                        for a in set(e.get("amps") or []):
                            amp_freq[a] = amp_freq.get(a, 0) + 1
                overused_amps = {a for a, c in amp_freq.items() if n_val_st >= 6 and c >= max(5, int(0.55 * n_val_st))}
                rews = [_score_st_rollout(e, overused_amps=overused_amps) for e in evs]
                for gi, g in enumerate(st_groups):
                    gr = rews[gi * args.group_size : (gi + 1) * args.group_size]
                    mu, sd = float(np.mean(gr)), float(np.std(gr))
                    for si in range(args.group_size):
                        adv = max(-2.5, min(2.5, (gr[si] - mu) / (sd + 0.20)))
                        if abs(adv) > 1e-3 and g["rlists"][si]:
                            s_ids, s_lbl = _pack_rl_sample(g["p_suf"], g["rlists"][si])
                            samples.append({"suf_ids": s_ids, "suf_lbl": s_lbl, "adv": float(adv)})

                sm["st_r"] = round(float(np.mean(rews)), 3)
                sm["st_alias_ok"] = f"{sum(1 for e in evs if e.get('alias_ok'))}/{len(evs)}"
                sm["st_qc_ok"] = f"{sum(1 for e in evs if e.get('ok'))}/{len(evs)}"
                sm["st_loop"] = sum(1 for e in evs if e.get("has_loop") or e.get("dup_block"))

            # --- SHARED-PREFIX GRPO UPDATE ---
            if not samples:
                print(f"[step {step:02d}/{args.max_steps}] {sm} (no active adv, skip)", flush=True)
                continue

            # 1. Old & Ref policy logprobs (CPU weight swap -> peak VRAM < 18 GB!)
            policy_base.config.use_cache = False
            policy_base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            old_lps = _compute_logprobs_chunked(policy_wrap, step_prefix_ids, samples, pad_id, device, mb_size=args.ppo_mb_size)
            cur_state_cpu = {k: v.detach().cpu() for k, v in policy_base.state_dict().items()}
            policy_base.load_state_dict(ref_state_cpu, strict=True)
            ref_lps = _compute_logprobs_chunked(policy_wrap, step_prefix_ids, samples, pad_id, device, mb_size=args.ppo_mb_size)
            policy_base.load_state_dict(cur_state_cpu, strict=True)
            del cur_state_cpu
            torch.cuda.empty_cache()

            for i in range(len(samples)):
                samples[i]["old_lp"] = old_lps[i]
                samples[i]["ref_lp"] = ref_lps[i]

            # 2. Shared-prefix GRPO gradient step (DAPO Clip-Higher: eps_low=0.20, eps_high=0.28)
            policy_wrap.train()
            opt.zero_grad(set_to_none=True)
            n_mbs = math.ceil(len(samples) / args.ppo_mb_size)
            tot_loss = tot_kl = 0.0
            for start in range(0, len(samples), args.ppo_mb_size):
                chunk = samples[start : start + args.ppo_mb_size]
                s_ids, s_lbl = _collate_suffixes([(x["suf_ids"], x["suf_lbl"]) for x in chunk], pad_id, 1600)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    cur_lp, valid = _seq_token_logprobs(policy_wrap, step_prefix_ids, s_ids.to(device), s_lbl.to(device))
                    mb_loss = torch.tensor(0.0, device=device)
                    mb_kl = 0.0
                    for i, x in enumerate(chunk):
                        L = len(x["old_lp"])
                        m_i = valid[i, :L]
                        n_v = m_i.float().sum().clamp(min=1.0)
                        c_i = cur_lp[i, :L]
                        o_i = x["old_lp"].to(device)
                        r_i = x["ref_lp"].to(device)
                        ratio = torch.exp((c_i - o_i).clamp(-10.0, 10.0))
                        adv = float(x["adv"])
                        surr1 = ratio * adv
                        surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + 0.28) * adv
                        pg_loss = -(torch.minimum(surr1, surr2) * m_i.float()).sum() / n_v
                        log_r = (r_i - c_i).clamp(-10.0, 10.0)
                        kl_tok = torch.exp(log_r) - log_r - 1.0
                        kl_i = (kl_tok * m_i.float()).sum() / n_v
                        mb_loss = mb_loss + (pg_loss + args.beta * kl_i) / len(chunk)
                        mb_kl += float(kl_i.detach().item()) / len(chunk)
                    (mb_loss / n_mbs).backward()
                    tot_loss += float(mb_loss.detach().item()) / n_mbs
                    tot_kl += mb_kl / n_mbs
            torch.nn.utils.clip_grad_norm_(policy_base.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()

            sm["loss"] = round(tot_loss, 4)
            sm["kl"] = round(tot_kl, 4)
            sm["n_s"] = len(samples)
            sm["sec"] = round(time.time() - t_step, 1)
            log_rows.append(sm)
            print(f"[step {step:02d}/{args.max_steps}] {sm}", flush=True)

            if step in (30, args.max_steps):
                save_d = out_dir if step == args.max_steps else (out_dir / f"ckpt_step{step}")
                save_d.mkdir(parents=True, exist_ok=True)
                policy_base.save_pretrained(save_d)
                tok.save_pretrained(save_d)
                print(f"  [Saved] -> {save_d}", flush=True)

    finally:
        lv2_pool.shutdown(wait=False)
        (out_dir / "train_log.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in log_rows) + "\n", encoding="utf-8")
        print(f"DONE V14.2 Zero-Trie GRPO in {(time.time()-t0)/60:.1f} min -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
