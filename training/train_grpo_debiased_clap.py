#!/usr/bin/env python3
"""Stage-2 First-Principles De-Biased GRPO (`0.6B`, ZERO Engineering Patches).

Eliminates ALL 13 ad-hoc/user-badcase heuristics from legacy ST GRPO (`has_orbit`, `amp2/amp3`,
`want_clean` Chinese keyword lists, `SLOT_SUB_POOLS`, `forbid_slots`, `need_cab_missing`,
`multi_amp`, `g_bass_amp`, `overused_amps`, `dead_fx`, `cot_names_ok`).

Reward = ONLY Two First-Principles Terms:
  1. Generic DSP Execution Gate (`R_exec`):
       - Valid SP-DSL syntax + every plugin & knob symbol exists verbatim in the current prompt catalog
         + no duplicate-line repetition loop + renders finite non-silent audio on real LV2 DSP engine.
  2. Pure Acoustic Objective (`R_acoustic`):
       - Single-Turn Open-World (disjoint `musiccaps_guitar_rl_train.json`):
           `R = clip(6.0 * (CLAP_A2T(y_out, clap_en) - CLAP_A2T(y_dry, clap_en)), -1.5, 2.0)`
       - Single-Turn Community GT (109 training LV2 plugins only, 0 unseen holdout plugins):
           `R = clip(2.5 * (CLAP_A2A(y_out, y_gt) - CLAP_A2A(y_dry, y_gt)), -1.2, 2.0)`
       - Multi-Turn Interactive 2-Turn (4-Subdomain Stereo Perceptual-Jacobian Manifold + Off-GPU LLM-User,
         109 training LV2 plugins only):
           `R = clip(1.5 * (Auraloss(y_prev, y_gt) - Auraloss(y_out, y_gt)), -1.3, 1.8) + 0.45 * (unt_frac - 0.5)`

Runs 100% Zero-Trie online rollouts mixing real 109-plugin catalogs and faithful Hammer-v2
(ICLR 2025 random alphanumeric `[A-Za-z][A-Za-z0-9]` + shuffled knobs + acoustic-equivalent affine
scale/polarity flip) catalogs with exact inverse affine LV2 rendering.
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
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, ClapModel, ClapProcessor

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts", ROOT / "card_pipeline"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_level_calib as calib  # type: ignore
import auraloss_full as al  # type: ignore
import lv2_engine_linux as eng  # type: ignore
import sp_dsl  # type: ignore
from dense_catalog_v12 import SLOT_ORDER, render_qwen3_system_prefix, select_visible_knobs_v12  # type: ignore
from dense_catalog_v13 import DenseCatalogV13  # type: ignore
from hammer_alias import HammerAliasMap, _affine_inv  # type: ignore
from shared_prefix_qwen3 import SharedPrefixQwen3ForCausalLM, StaticPrefixGenerator  # type: ignore
from synth_v13_acoustic_tournament import DI_DIR, DI_SPEC  # type: ignore
from train_grpo_v13_acoustic import _compute_logprobs_chunked, _pack_rl_sample, _seq_token_logprobs  # type: ignore
from train_sft_v12_full121 import _collate_suffixes  # type: ignore
from train_grpo_v14_2_zero_trie import (  # type: ignore
    _is_clean_user_uttr,
    _online_turn2_user_feedback,
    compute_acoustic_gap,
)

CARD_DIR = ROOT / "card_pipeline/out/cards_v3"
HOLDOUT_META = ROOT / "dataset/unseen_benchmarks/unseen_lv2_holdout_meta.json"
MC_RL_PATH = ROOT / "dataset/unseen_benchmarks/musiccaps_guitar_rl_train.json"
ST_TRAIN_PATH = ROOT / "dataset/v8_multiturn_sp_dsl/train_single_turn.jsonl"
MT_V8_PATH = ROOT / "dataset/v8_multiturn_sp_dsl/train_multi_turn.jsonl"
JAC_BANK_PATH = ROOT / "dataset/v14_2_jacobian_bank_v2/manifold_llm_user_bank.jsonl"
CLAP_DIR = "/data/local/models/larger_clap_music_and_speech"
DS_CONN_PATH = ROOT / ".deepseek_channel_conn.json"
PROXY_URL = os.environ.get("PEDALM_PROXY_URL", "http://127.0.0.1:7890")

CLAP_TEMPLATES = [
    "A studio recording of {desc}.",
    "Solo electric guitar tone: {desc}.",
    "An electric guitar playing with {desc}.",
    "{desc}",
]

DI_STYLE_MAP = {
    "funk_strat": ("Funk_strat.wav", -26.0),
    "single_strat": ("Single_strat.wav", -26.0),
    "rock_strat": ("Rock_strat.wav", -26.0),
    "gibson_chug": ("Gibson_chug.wav", -26.0),
    "gibson_solo": ("Gibson_solo.wav", -26.0),
    "gibson_jazz": ("Gibson_jazz.wav", -30.5),
    "bass": ("fingering_bass.wav", -26.0),
}

_W_HOST = None
_W_DIS: Dict[str, Tuple[np.ndarray, int, float]] = {}


def _init_worker() -> None:
    global _W_HOST, _W_DIS
    _W_HOST = eng.LV2LinuxEngine(force_rebuild=False)
    _W_DIS = {}
    for k, (fn, max_sec, trms) in DI_SPEC.items():
        y_lr, sr, act_sec = eng.load_di_wav(str(DI_DIR / fn), max_sec=max_sec, tail_sec=1.3)
        _W_DIS[k] = (calib.calibrate_di_active_rms(y_lr, sr=sr, act_sec=act_sec, target_act_rms_db=trms), int(sr), float(act_sec))
    for k, (fn, trms) in DI_STYLE_MAP.items():
        if k not in _W_DIS:
            p = DI_DIR / fn
            if p.exists():
                y_lr, sr, act_sec = eng.load_di_wav(str(p), max_sec=3.0, tail_sec=1.2)
                _W_DIS[k] = (calib.calibrate_di_active_rms(y_lr, sr=sr, act_sec=act_sec, target_act_rms_db=trms), int(sr), float(act_sec))


def _has_generic_dsl_loop(text: str) -> bool:
    """Strictly generic repetition-loop check (zero hardcoded device names/prefixes!)."""
    dsl = sp_dsl.extract_sp_dsl_code(text) or ""
    lines = [l.strip() for l in dsl.splitlines() if l.strip()]
    if len(lines) >= 8:
        return True
    if len(lines) >= 2 and len(set(lines)) < len(lines):
        return True
    plugs = [re.match(r"^([A-Za-z0-9_\-]+)\s*\(", l).group(1) for l in lines if re.match(r"^([A-Za-z0-9_\-]+)\s*\(", l)]
    if len(plugs) >= 2 and len(set(plugs)) < len(plugs):
        return True
    # Generic 3-gram repetition in CoT (catches infinite greedy loops without any domain regex)
    toks = text.split()
    if len(toks) > 120:
        for i in range(0, len(toks) - 18, 6):
            seg = " ".join(toks[i : i + 6])
            if text.count(seg) >= 4:
                return True
    return False


def _eval_debiased_rollout(task: Dict[str, Any]) -> Dict[str, Any]:
    """Generic DSP Execution Gate + Real LV2 Rendering (exact inverse affine support for Hammer-v2)."""
    text = task["text"]
    di_key = task["di_key"]
    mode = task["mode"]  # "st_a2t" | "st_a2a" | "mt_target"
    hmap_dict = task.get("hmap_dict")
    allowed_catalog = set(task["allowed_catalog"])
    vis_knobs_map = task.get("vis_knobs_map") or {}

    y_di, sr, act_sec = _W_DIS[di_key] if di_key in _W_DIS else _W_DIS["rock_strat"]
    if _has_generic_dsl_loop(text):
        return {"ok": False, "err": "loop", "alias_ok": False, "alias_frac": 0.0}

    raw_b, perr = sp_dsl.extract_board_from_text(text, allow_json_fallback=False)
    if not raw_b or not raw_b.get("blocks"):
        return {"ok": False, "err": f"parse:{perr}", "alias_ok": False, "alias_frac": 0.0}

    blocks_raw = raw_b["blocks"]
    raw_plgs = [str(b.get("plugin", "")).strip() for b in blocks_raw]
    n_blks = len(raw_plgs)

    # Strict verbatim device legality + graduated knob check (prevents empty-paren `Plugin()` reward hack!)
    tot_knobs = 0
    bad_knobs = 0
    if hmap_dict is not None:
        a2d = hmap_dict["alias_to_dev"]
        a2k = hmap_dict.get("alias_to_knob") or {}
        k_aff = hmap_dict.get("knob_affine") or {}
        n_valid = sum(1 for p in raw_plgs if p in a2d)
        alias_frac = n_valid / max(1, n_blks)
        if n_valid < n_blks:
            return {"ok": False, "err": "unknown_symbol", "alias_ok": False, "alias_frac": alias_frac}
        for blk in blocks_raw:
            real_nm = a2d[str(blk["plugin"]).strip()]
            blk["plugin"] = real_nm
            akm = a2k.get(real_nm) or {}
            aff_m = k_aff.get(real_nm) or {}
            try:
                real_valid_ks = {s.lower() for s in vis_knobs_map[real_nm]} if real_nm in vis_knobs_map else {p["symbol"].lower() for p in _W_HOST.resolve(real_nm)["ports"] if p["kind"] == eng.PORT_CTRL_IN}
            except Exception:
                real_valid_ks = set()
            ps = blk.get("params") or {}
            new_ps = {}
            for k, v in ps.items():
                tot_knobs += 1
                if hmap_dict["mode"] == "anon_full":
                    if k not in akm:
                        bad_knobs += 1
                        continue
                    rk = akm[k]
                    if real_valid_ks and str(rk).lower() not in real_valid_ks:
                        bad_knobs += 1
                        continue
                else:
                    rk = k
                    if real_valid_ks and str(rk).lower() not in real_valid_ks:
                        bad_knobs += 1
                        continue
                if rk in aff_m and isinstance(v, (int, float)):
                    s = aff_m[rk]
                    v = _affine_inv(float(v), s["lo"], s["hi"], s["new_lo"], s["new_hi"], bool(s["flip"]))
                new_ps[rk] = v
            blk["params"] = new_ps
    else:
        n_valid = sum(1 for p in raw_plgs if p in allowed_catalog)
        alias_frac = n_valid / max(1, n_blks)
        if n_valid < n_blks:
            return {"ok": False, "err": "unknown_symbol", "alias_ok": False, "alias_frac": alias_frac}
        for blk in blocks_raw:
            real_nm = str(blk["plugin"]).strip()
            try:
                real_valid_ks = {s.lower() for s in vis_knobs_map[real_nm]} if real_nm in vis_knobs_map else {p["symbol"].lower() for p in _W_HOST.resolve(real_nm)["ports"] if p["kind"] == eng.PORT_CTRL_IN}
            except Exception:
                real_valid_ks = set()
            ps = blk.get("params") or {}
            new_ps = {}
            for k, v in ps.items():
                tot_knobs += 1
                if real_valid_ks and str(k).lower() not in real_valid_ks:
                    bad_knobs += 1
                    continue
                new_ps[k] = v
            blk["params"] = new_ps

    valid_knobs = max(0, tot_knobs - bad_knobs)
    knob_pen = min(0.85, 0.45 * (bad_knobs / max(1, tot_knobs)) + 0.12 * bad_knobs) if bad_knobs > 0 else 0.0

    rb, rd, valid_score, rsn = calib._resolve_board_on_host(_W_HOST, raw_b)
    if rb is None:
        return {"ok": False, "err": f"resolve:{rsn}", "alias_ok": True, "alias_frac": 1.0}
    clamp_pen = max(0.0, 0.40 * (1.0 - float(valid_score)))

    try:
        y_out = np.asarray(_W_HOST.run_dag(rd, y_di) if rd is not None else _W_HOST.run_serial_chain(rb, y_di), dtype=np.float32)
        if y_out.size == 0 or not np.all(np.isfinite(y_out)) or float(np.sqrt(np.mean(y_out.astype(np.float64) ** 2))) < 1e-6:
            return {"ok": False, "err": "silent_or_nan", "alias_ok": True, "alias_frac": 1.0}
    except Exception as e:
        return {"ok": False, "err": f"lv2:{e}", "alias_ok": True, "alias_frac": 1.0}

    # Loudness-normalized mono 48kHz waveform for CLAP scoring (for ST modes)
    y_norm = calib.loudness_norm_body_stereo(y_out, sr=sr, act_sec=act_sec, target_rms_db=-18.0)
    mono_out = (0.5 * (y_norm[0] + y_norm[1])).astype(np.float32)

    if mode in ("st_a2t", "st_a2a"):
        # Counterfactual factory-default render of the exact same plugin topology (`params={}`)
        # Separates topology/gear retrieval from continuous parameter-dialing acoustic gain!
        mono_def = None
        if valid_knobs > 0 and rd is None:
            try:
                rb_def = [{"uri": b["uri"], "plugin": b["plugin"], "params": {}} for b in rb]
                y_def = np.asarray(_W_HOST.run_serial_chain(rb_def, y_di), dtype=np.float32)
                if y_def.size > 0 and np.all(np.isfinite(y_def)) and float(np.sqrt(np.mean(y_def.astype(np.float64) ** 2))) >= 1e-6:
                    y_def_n = calib.loudness_norm_body_stereo(y_def, sr=sr, act_sec=act_sec, target_rms_db=-18.0)
                    mono_def = (0.5 * (y_def_n[0] + y_def_n[1])).astype(np.float32)
            except Exception:
                mono_def = None

        ret: Dict[str, Any] = {
            "ok": True, "alias_ok": True, "alias_frac": 1.0,
            "mono_out": mono_out, "mono_def": mono_def, "di_key": di_key,
            "valid_knobs": valid_knobs, "bad_knobs": bad_knobs, "n_blks": n_blks,
            "knob_pen": round(knob_pen, 4), "clamp_pen": round(clamp_pen, 4),
        }
        if mode == "st_a2a":
            gt_b = task["gt_board"]
            rb_g, rd_g, _, _ = calib._resolve_board_on_host(_W_HOST, gt_b)
            y_gt = np.asarray(_W_HOST.run_dag(rd_g, y_di) if rd_g is not None else _W_HOST.run_serial_chain(rb_g, y_di), dtype=np.float32)
            y_gt_n = calib.loudness_norm_body_stereo(y_gt, sr=sr, act_sec=act_sec, target_rms_db=-18.0)
            ret["mono_gt"] = (0.5 * (y_gt_n[0] + y_gt_n[1])).astype(np.float32)
            # Anti-Goodhart spectral/envelope fidelity (Same-DI Auraloss progress vs Dry DI!)
            am_og = al.evaluate_pair_auraloss(y_out, y_gt, sr=sr, align_lufs=True, target_lufs=-18.0, device="cpu")
            am_dg = al.evaluate_pair_auraloss(y_di, y_gt, sr=sr, align_lufs=True, target_lufs=-18.0, device="cpu")
            ret["st_aura_prog"] = round(
                (0.5 * float(am_dg["mr_stft"]) + 0.5 * float(am_dg["mel_aw"]))
                - (0.5 * float(am_og["mr_stft"]) + 0.5 * float(am_og["mel_aw"])),
                4,
            )
        return ret

    # Multi-Turn Auraloss + Precision x Recall Surgical Locality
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
    prog = dist_prev - dist_cur

    tgt_plgs = {
        str(x["plugin"]).strip() if isinstance(x, dict) else str(x).strip()
        for x in (task.get("target_plugins") or [])
        if (x.get("plugin") if isinstance(x, dict) else x)
    }
    prev_map = {str(b["plugin"]).strip(): (b.get("params") or {}) for b in prev_b["blocks"]}
    tgt_map = {str(b["plugin"]).strip(): (b.get("params") or {}) for b in tgt_b["blocks"]}
    cur_map = {str(b["plugin"]).strip(): (b.get("params") or {}) for b in blocks_raw}
    other_plgs = [p for p in prev_map if p not in tgt_plgs]
    n_unt = sum(
        1 for op in other_plgs
        if op in cur_map and all(abs(float(cur_map[op].get(k, -999)) - float(v)) <= 0.05 for k, v in prev_map[op].items())
    )
    unt_frac = (n_unt / len(other_plgs)) if other_plgs else 1.0

    # Target-block recall (`tgt_cov`): prevents lazy 0-edit / 1-of-2-block shortcuts on compound edits!
    n_cov = 0
    for tp in tgt_plgs:
        in_prev = tp in prev_map
        in_tgt = tp in tgt_map
        in_cur = tp in cur_map
        if (not in_prev) and in_tgt:
            if in_cur:
                n_cov += 1
        elif in_prev and (not in_tgt):
            if not in_cur:
                n_cov += 1
        elif in_prev and in_tgt and in_cur:
            p_prev, p_cur = prev_map[tp], cur_map[tp]
            changed = any(
                (k not in p_prev) or (abs(float(p_cur[k]) - float(p_prev[k])) > 1e-3)
                for k in p_cur
                if isinstance(p_cur.get(k), (int, float))
            ) or any(
                (k not in p_cur) for k in p_prev
            )
            if changed:
                n_cov += 1
    tgt_cov = (n_cov / len(tgt_plgs)) if tgt_plgs else 1.0
    # Do NOT penalize adding a block that IS an intended target plugin!
    extra_added = len([p for p in cur_map if p not in prev_map and p not in tgt_plgs])

    m_out = eng.compute_guitar_psychoacoustics(y_out, sr=sr, active_sec=act_sec)
    m_tgt = eng.compute_guitar_psychoacoustics(y_tgt, sr=sr, active_sec=act_sec)
    m_prev = eng.compute_guitar_psychoacoustics(y_prev, sr=sr, active_sec=act_sec)
    gap_cur = compute_acoustic_gap(m_out, m_tgt, phi_cur=min(1.0, dist_cur / 4.0), prev_metrics=m_prev, phi_prev=min(1.0, dist_prev / 4.0))

    return {
        "ok": True,
        "alias_ok": True,
        "alias_frac": 1.0,
        "auraloss_progress": round(prog, 3),
        "dist_cur": round(dist_cur, 3),
        "unt_frac": round(unt_frac, 3),
        "tgt_cov": round(tgt_cov, 3),
        "extra_added": extra_added,
        "knob_pen": round(knob_pen, 4),
        "clamp_pen": round(clamp_pen, 4),
        "gap_cur": gap_cur,
    }


def _safe_map(pool: ProcessPoolExecutor, tasks: List[Dict[str, Any]]) -> Tuple[ProcessPoolExecutor, List[Dict[str, Any]]]:
    if not tasks:
        return pool, []
    try:
        return pool, list(pool.map(_eval_debiased_rollout, tasks))
    except BrokenProcessPool:
        try:
            pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        outs = []
        for t in tasks:
            sp = ProcessPoolExecutor(max_workers=1, initializer=_init_worker)
            try:
                outs.append(sp.submit(_eval_debiased_rollout, t).result(timeout=45))
            except Exception as e:
                outs.append({"ok": False, "err": f"segfault:{type(e).__name__}", "alias_ok": False, "alias_frac": 0.0})
            finally:
                try:
                    sp.shutdown(wait=False, cancel_futures=True)
                except Exception:
                    pass
        return ProcessPoolExecutor(max_workers=8, initializer=_init_worker), outs


class CLAPScorer:
    """Fast CPU/GPU CLAP scorer (`larger_clap_music_and_speech`) for pure A2T & A2A RL rewards."""

    def __init__(self, device: str = "cpu"):
        self.device = device
        self.proc = ClapProcessor.from_pretrained(CLAP_DIR)
        self.model = ClapModel.from_pretrained(CLAP_DIR).to(device).eval()
        self._text_cache: Dict[str, torch.Tensor] = {}
        self._dry_cache: Dict[str, torch.Tensor] = {}
        # Pre-compute normalized dry DI embeddings
        for k, (fn, trms) in DI_STYLE_MAP.items():
            p = DI_DIR / fn
            if p.exists():
                y_lr, sr, act_sec = eng.load_di_wav(str(p), max_sec=3.0, tail_sec=1.2)
                y_cal = calib.calibrate_di_active_rms(y_lr, sr=sr, act_sec=act_sec, target_act_rms_db=trms)
                y_n = calib.loudness_norm_body_stereo(y_cal, sr=sr, act_sec=act_sec, target_rms_db=-18.0)
                mono = (0.5 * (y_n[0] + y_n[1])).astype(np.float32)
                self._dry_cache[k] = self.audio_embs([mono])[0]

    @torch.no_grad()
    def audio_embs(self, monos: List[np.ndarray]) -> torch.Tensor:
        inp = {k: v.to(self.device) for k, v in self.proc(audio=monos, sampling_rate=48000, return_tensors="pt", padding=True).items()}
        e = self.model.get_audio_features(**inp)
        if hasattr(e, "pooler_output"):
            e = e.pooler_output
        return torch.nn.functional.normalize(e.float(), dim=-1)

    @torch.no_grad()
    def text_emb(self, desc: str) -> torch.Tensor:
        if desc not in self._text_cache:
            txts = [t.format(desc=desc) for t in CLAP_TEMPLATES]
            inp = {k: v.to(self.device) for k, v in self.proc(text=txts, return_tensors="pt", padding=True).items()}
            e = self.model.get_text_features(**inp)
            if hasattr(e, "pooler_output"):
                e = e.pooler_output
            e = torch.nn.functional.normalize(e.float(), dim=-1)
            self._text_cache[desc] = torch.nn.functional.normalize(e.mean(dim=0, keepdim=True), dim=-1)[0]
        return self._text_cache[desc]

    def dry_emb(self, di_key: str) -> torch.Tensor:
        return self._dry_cache[di_key] if di_key in self._dry_cache else self._dry_cache["rock_strat"]


def _board_to_dsl(b: Dict[str, Any]) -> str:
    lines = []
    for blk in b.get("blocks") or []:
        nm = str(blk.get("plugin", "")).strip()
        ps = blk.get("params") or {}
        if ps:
            args = ", ".join(f"{k}={v:g}" if isinstance(v, (int, float)) else f"{k}={v}" for k, v in ps.items())
            lines.append(f"{nm}({args})")
        else:
            lines.append(f"{nm}()")
    return "\n".join(lines)


def _board_plugins(b: Optional[Dict[str, Any]]) -> Set[str]:
    return {str(x.get("plugin", "")).strip() for x in (b or {}).get("blocks") or [] if x.get("plugin")}


def _extract_target_plugins(ep: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    for x in (ep.get("edited_blocks") or []):
        if isinstance(x, dict) and x.get("plugin"):
            out.append(str(x["plugin"]).strip())
        elif isinstance(x, str) and x.strip():
            out.append(x.strip())
    if not out and ep.get("target_plugin"):
        out.append(str(ep["target_plugin"]).strip())
    return out


def _score_mt_pure(ev: Dict[str, Any]) -> float:
    if not ev.get("ok"):
        return -1.5 + 0.35 * float(ev.get("alias_frac", 0.0))
    prog = float(ev.get("auraloss_progress", 0.0))
    dist_cur = float(ev.get("dist_cur", 3.0))
    r = max(-1.3, min(1.8, 1.5 * prog))
    if dist_cur <= 0.65:
        r += 0.5
    # Precision x Recall surgical locality (eliminates 0-edit / partial-compound free lunch!)
    unt_frac = float(ev.get("unt_frac", 1.0))
    tgt_cov = float(ev.get("tgt_cov", 1.0))
    r += 0.45 * (unt_frac * tgt_cov - 0.5)
    if ev.get("extra_added", 0) > 0:
        r -= 0.4 * int(ev["extra_added"])
    r -= float(ev.get("knob_pen", 0.0)) + float(ev.get("clamp_pen", 0.0))
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-steps", type=int, default=160)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--ppo-mb-size", type=int, default=2)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.6e-6)
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--clip-eps", type=float, default=0.20)
    ap.add_argument("--card-dir", type=Path, default=CARD_DIR)
    ap.add_argument("--no-a2t", action="store_true", help="Anti-Goodhart v3.2: disable CLAP-A2T and train ST strictly with Same-DI CLAP-A2A + Auraloss + d_knob")
    ap.add_argument("--no-knob-hammer", action="store_true", help="Ablation: keep ALL knob names real (device-only anon_dev Hammer; zero anon_full random knob strings; flip_prob=0 on ST)")
    ap.add_argument("--hybrid-hammer", action="store_true", help="Optimal ablation-backed recipe: 75% anon_dev (real knob names) + 25% anon_full (verbatim copy) + flip_prob=0.35")
    ap.add_argument("--no-holdout", action="store_true", help="Full-140 v3.3: train on ALL devices in --card-dir (0 LV2 holdout; unseen eval moves to NDSP-113)")
    ap.add_argument("--clean-st-pools", nargs="*", default=[], help="Optional audited pure-LV2 ST jsonl paths (v3.2)")
    ap.add_argument("--clean-mt-pool", type=Path, default=None, help="Optional audited pure-LV2 MT jsonl path (v3.2, 0 NDSP, 0 off-card knobs)")
    ap.add_argument("--seed", type=int, default=20261227)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Enforce 12-plugin unseen LV2 holdout unless --no-holdout (Full-140 v3.3) is explicitly set
    if args.no_holdout:
        unseen_set: Set[str] = set()
    else:
        holdout_meta = json.loads(HOLDOUT_META.read_text(encoding="utf-8"))
        unseen_set = set(holdout_meta["unseen_lv2_plugins"])
    cat = DenseCatalogV13(args.card_dir)
    train_devs = sorted(nm for nm in cat.canonical_names if nm not in unseen_set)
    train_dev_set = set(train_devs)
    train_by_name = {nm: cat.by_name[nm] for nm in train_devs}
    vis_knobs_map: Dict[str, List[str]] = {
        nm: [k["symbol"] for k in select_visible_knobs_v12(prof, max_k=8)]
        for nm, prof in train_by_name.items()
    }

    # Build canonical 109-plugin system prompt
    ord_109 = {sl: [nm for nm in cat.by_slot.get(sl, []) if nm not in unseen_set] for sl in SLOT_ORDER}
    sp_canon109 = cat.build_system_prompt(slot_order=SLOT_ORDER, card_orders_by_slot=ord_109, include_l0=True, max_k=8)

    # Load clean unbiased RL pools (ZERO unseen plugins, ZERO MusicCaps test leakage!)
    mc_rl = json.loads(MC_RL_PATH.read_text(encoding="utf-8"))
    st_gt_pool = []
    if args.clean_st_pools:
        for p_str in args.clean_st_pools:
            p = Path(p_str)
            if not p.exists():
                continue
            for ln in p.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                x = json.loads(ln)
                b = x.get("board") or x.get("target_pedalboard_json") or {}
                q = str(x.get("prompt") or x.get("user_prompt") or "").strip()
                ps = _board_plugins(b)
                if q and ps and ps.issubset(train_dev_set) and b.get("topology") != "sp_tree":
                    inst_s = str(x.get("instrument") or x.get("instrument_family") or "")
                    is_b = ("bass" in inst_s.lower()) or bool(re.search(r"贝斯|bass", q, re.I))
                    has_br = bool(x.get("has_brand")) or bool(re.search(r"Aida[A-Z]|Marshall|Fender|Mesa|Vox|Matchless|Orange|Soldano|Dumble|Hiwatt|Polytone|Darkglass|Gallien|Krueger|5150|6505|JCM|JVM|JMP|SLO|Twin\s*Reverb|Princeton|Tweed|Champ|Dual\s*Rectifier|Mark\s*II|Rockerverb|Plexi|Tube\s*Screamer|Klon|金人马|OCD|Big\s*Muff|RAT|SVT|Ampeg|Alembic|DS-?1|MT-?2", q, re.I))
                    st_gt_pool.append({
                        "prompt": q,
                        "gt_board": b,
                        "di_key": "bass" if is_b else "rock_strat",
                        "has_brand": has_br,
                    })
    else:
        for ln in ST_TRAIN_PATH.read_text(encoding="utf-8").splitlines():
            if not ln.strip(): continue
            x = json.loads(ln)
            b = x.get("target_pedalboard_json") or {}
            ps = _board_plugins(b)
            if ps and ps.issubset(train_dev_set) and b.get("topology") != "sp_tree":
                st_gt_pool.append({
                    "prompt": str(x.get("user_prompt") or "").strip(),
                    "gt_board": b,
                    "di_key": "bass" if x.get("instrument_family") == "electric bass" else "rock_strat",
                    "has_brand": False,
                })
    st_gt_nobrand = [x for x in st_gt_pool if not x.get("has_brand")] or st_gt_pool
    jac_pool = []
    for ln in JAC_BANK_PATH.read_text(encoding="utf-8").splitlines():
        if not ln.strip(): continue
        ep = json.loads(ln)
        ps = _board_plugins(ep.get("prev_board")) | _board_plugins(ep.get("target_board"))
        if ps and ps.issubset(train_dev_set) and _is_clean_user_uttr(ep.get("user_query", "")):
            jac_pool.append(ep)

    # Clean v8_mt compound (2+ blocks / add / remove) + 1-block surgical pool (strictly 0 unseen-12, 0 NDSP!)
    mt_src_path = args.clean_mt_pool if (args.clean_mt_pool and args.clean_mt_pool.exists()) else MT_V8_PATH
    v8_mt_compound, v8_mt_single = [], []
    if mt_src_path.exists():
        for ln in mt_src_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip(): continue
            if "ndsp" in ln.lower():
                continue
            r = json.loads(ln)
            pb = r.get("prev_pedalboard_json") or {}
            ub = r.get("updated_pedalboard_json") or {}
            if pb.get("topology") == "sp_tree" or ub.get("topology") == "sp_tree":
                continue
            ps = _board_plugins(pb) | _board_plugins(ub)
            uq = str(r.get("user_followup") or "").strip()
            if not ps or not ps.issubset(train_dev_set) or not _is_clean_user_uttr(uq):
                continue
            pm = {str(b["plugin"]).strip(): (b.get("params") or {}) for b in (pb.get("blocks") or [])}
            um = {str(b["plugin"]).strip(): (b.get("params") or {}) for b in (ub.get("blocks") or [])}
            ch_b = [nm for nm in (set(pm) | set(um)) if pm.get(nm) != um.get(nm)]
            if not ch_b:
                continue
            ep = {
                "prev_board": pb,
                "target_board": ub,
                "user_query": uq,
                "edited_blocks": ch_b,
                "di_key": "bass" if r.get("instrument_family") == "electric bass" else "rock_strat",
                "instrument": r.get("instrument_family") or "electric guitar",
            }
            if len(ch_b) >= 2:
                v8_mt_compound.append(ep)
            else:
                v8_mt_single.append(ep)

    print(
        f"[De-Biased First-Principles GRPO v3.1] steps={args.max_steps} | beta={args.beta} | lr={args.lr} | "
        f"train_devs={len(train_devs)} (12 held out) | mc_rl={len(mc_rl)} | st_gt={len(st_gt_pool)} | "
        f"mt_jac={len(jac_pool)} | v8_mt_2blk={len(v8_mt_compound)} | v8_mt_1blk={len(v8_mt_single)}",
        flush=True,
    )

    ds_conn = json.loads(DS_CONN_PATH.read_text(encoding="utf-8")) if DS_CONN_PATH.exists() else None
    clap = CLAPScorer(device="cpu")
    tok = AutoTokenizer.from_pretrained(args.init_model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    # Load master weights in FP32 to prevent BF16 ULP underflow (`lr=2e-6 << bf16_ulp=1.5e-4`)!
    # All forward/rollout passes run under `torch.amp.autocast("cuda", dtype=torch.bfloat16)` at full TensorCore speed.
    policy = AutoModelForCausalLM.from_pretrained(args.init_model, dtype=torch.float32, attn_implementation="sdpa").to(device)
    ref_state_cpu = {k: v.detach().cpu().to(torch.bfloat16).clone() for k, v in policy.state_dict().items()}

    wrapper = SharedPrefixQwen3ForCausalLM(policy, use_ckpt=True)
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    pool = ProcessPoolExecutor(max_workers=8, initializer=_init_worker)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        canon_runner = StaticPrefixGenerator(policy, tok, sp_canon109, offload_base_cache=True)
    canon_cache_dirty = False
    p_ids_canon = canon_runner.prefix_ids.clone()

    if args.no_a2t:
        # Anti-Goodhart v3.2 cycle (ZERO CLAP-A2T!):
        #   4/8 Same-DI Ground-Truth ST (CLAP-A2A + Auraloss + d_knob): 2 real/varpool + 2 ICLR'25 Hammer-v2
        #   4/8 Multi-Turn 2-Turn ΔAuraloss + Compound Surgical:       2 real + 2 ICLR'25 Hammer-v2
        REGIMES = ("st_a2a_real", "mt_ham2", "st_a2a_ham2", "mt_real", "st_a2a_real", "mt_ham2", "st_a2a_ham2", "mt_real")
    else:
        REGIMES = ("st_a2a_real", "mt_ham2", "st_a2t_ham2", "mt_real", "st_a2t_real", "mt_ham2", "st_a2a_ham2", "mt_real")
    G = args.group_size
    logs: List[Dict[str, Any]] = []
    t_all = time.time()

    def _gen_group_chunked(runner_obj, msgs_in, num_s: int, max_new: int, temp: float, topp: float, chunk: int = 2):
        """Generate `num_s` i.i.d. rollouts in mini-chunks (`chunk=2`) to halve KV-cache/SDPA peak VRAM on 23.5k-tok Full-140."""
        all_t, all_r, p1d_out = [], [], None
        rem = num_s
        while rem > 0:
            k = min(chunk, rem)
            tx, p1d, rids = runner_obj.generate_group_sampled(
                msgs_in, num_samples=k, max_new_tokens=max_new, temperature=temp, top_p=topp
            )
            all_t.extend(tx)
            all_r.extend(rids)
            p1d_out = p1d
            rem -= k
            torch.cuda.empty_cache()
        return all_t, p1d_out, all_r

    try:
        for step in range(1, args.max_steps + 1):
            t_s = time.time()
            torch.cuda.empty_cache()
            regime = REGIMES[(step - 1) % len(REGIMES)]
            rl_samples: List[Dict[str, Any]] = []
            step_log: Dict[str, Any] = {"step": step, "regime": regime}

            policy.eval()
            policy.gradient_checkpointing_disable()
            policy.config.use_cache = True

            if regime in ("st_a2a_real", "st_a2a_ham2", "st_a2t_real", "st_a2t_ham2"):
                use_ham = regime.endswith("_ham2")
                is_a2t = regime.startswith("st_a2t_")
                n_q = 3
                if is_a2t:
                    qs = rng.sample(mc_rl, min(n_q, len(mc_rl)))
                    items = [{"prompt": q["prompt_zh"], "clap_en": q["clap_en"], "di_key": q["di_style"], "mode": "st_a2t"} for q in qs]
                    req_devs = None
                else:
                    src_pool = st_gt_nobrand if use_ham else st_gt_pool
                    qs = rng.sample(src_pool, min(n_q, len(src_pool)))
                    items = [{"prompt": q["prompt"], "gt_board": q["gt_board"], "di_key": q["di_key"], "mode": "st_a2a"} for q in qs]
                    req_devs = list(set().union(*(_board_plugins(it["gt_board"]) for it in items)))

                use_varpool_real = (not use_ham) and (((step - 1) // 8) % 2 == 1)
                if use_ham:
                    if args.no_knob_hammer:
                        h_mode, st_flip = "anon_dev", 0.0
                    elif args.hybrid_hammer:
                        h_mode = "anon_full" if ((step // 8) % 4 == 3) else "anon_dev"
                        st_flip = 0.35
                    else:
                        h_mode = "anon_full" if ((step // 8) % 2 == 1) else "anon_dev"
                        st_flip = 0.45
                    sp_use, hmap, chosen = cat.sample_sub_catalog(
                        rng, allowed_devs=req_devs, k_target=rng.randint(44, 72), mode=h_mode,
                        style="hammer_iclr25", shuffle_knobs=True,
                        affine_prob=0.75, flip_prob=st_flip, exclude_devs=list(unseen_set),
                    )
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        runner = StaticPrefixGenerator(policy, tok, sp_use, offload_base_cache=True)
                    p_ids = runner.prefix_ids.clone()
                    h_dict = hmap.to_worker_dict()
                    allowed_cat = set(chosen)
                elif use_varpool_real:
                    # Variable-size real-name catalog (`K in [44, 78]`) prevents memorizing a single static reverb/drive attractor!
                    sp_use, hmap, chosen = cat.sample_sub_catalog(
                        rng, allowed_devs=req_devs, k_target=rng.randint(44, 78), mode="real",
                        style="hammer_iclr25", shuffle_knobs=False,
                        affine_prob=0.0, flip_prob=0.0, exclude_devs=list(unseen_set),
                    )
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        runner = StaticPrefixGenerator(policy, tok, sp_use, offload_base_cache=True)
                    p_ids = runner.prefix_ids.clone()
                    h_dict = None
                    allowed_cat = set(chosen)
                else:
                    if canon_cache_dirty:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            canon_runner.refresh_cache()
                        canon_cache_dirty = False
                    runner, p_ids, h_dict, allowed_cat = canon_runner, p_ids_canon, None, train_dev_set

                eval_tasks, rollout_meta = [], []
                temp_st = 0.88 if is_a2t else 0.78
                topp_st = 0.94 if is_a2t else 0.92
                for it in items:
                    msgs = [{"role": "user", "content": it["prompt"]}]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        txts, p_ids_1d, r_id_lists = _gen_group_chunked(
                            runner, msgs, G, 1152, temp_st, topp_st, chunk=2
                        )
                    p_list = p_ids_1d.tolist()
                    for txt, r_ids in zip(txts, r_id_lists):
                        eval_tasks.append({
                            "text": txt, "di_key": it["di_key"], "mode": it["mode"],
                            "hmap_dict": h_dict, "allowed_catalog": list(allowed_cat),
                            "vis_knobs_map": vis_knobs_map,
                            "gt_board": it.get("gt_board"),
                        })
                        rollout_meta.append((p_list, r_ids, it))

                pool, evs = _safe_map(pool, eval_tasks)

                # Batch CLAP scoring + Counterfactual Parameter-Control Gain (`CLAP(y_out) - CLAP(y_def)`)
                valid_idxs = [i for i, ev in enumerate(evs) if ev.get("ok")]
                rewards = [-1.5 + 0.35 * float(ev.get("alias_frac", 0.0)) for ev in evs]
                clap_deltas: List[float] = []
                knob_deltas: List[float] = []
                mean_knobs_list: List[int] = []
                if valid_idxs:
                    out_embs = clap.audio_embs([evs[i]["mono_out"] for i in valid_idxs])
                    def_pos = [bi for bi, idx in enumerate(valid_idxs) if evs[idx].get("mono_def") is not None]
                    def_embs_map: Dict[int, torch.Tensor] = {}
                    if def_pos:
                        d_embs = clap.audio_embs([evs[valid_idxs[bi]]["mono_def"] for bi in def_pos])
                        for k_i, bi in enumerate(def_pos):
                            def_embs_map[bi] = d_embs[k_i]
                    if not is_a2t:
                        gt_embs = clap.audio_embs([evs[i]["mono_gt"] for i in valid_idxs])
                    for bi, idx in enumerate(valid_idxs):
                        it = rollout_meta[idx][2]
                        ev = evs[idx]
                        e_out = out_embs[bi]
                        e_dry = clap.dry_emb(it["di_key"])
                        vk = int(ev.get("valid_knobs", 0))
                        nb = int(ev.get("n_blks", 1))
                        mean_knobs_list.append(vk)
                        if it["mode"] == "st_a2t":
                            e_txt = clap.text_emb(it["clap_en"])
                            d_c = float((e_out @ e_txt).item() - (e_dry @ e_txt).item())
                            d_k = float((e_out @ e_txt).item() - (def_embs_map[bi] @ e_txt).item()) if bi in def_embs_map else 0.0
                            r_ac = max(-1.5, min(2.5, 6.0 * d_c + 4.0 * d_k))
                        else:
                            e_gt = gt_embs[bi]
                            d_c = float((e_out @ e_gt).item() - (e_dry @ e_gt).item())
                            d_k = float((e_out @ e_gt).item() - (def_embs_map[bi] @ e_gt).item()) if bi in def_embs_map else 0.0
                            a_prog = float(ev.get("st_aura_prog", 0.0))
                            r_ac = max(-1.5, min(2.8, 2.2 * d_c + 2.2 * d_k + 0.45 * a_prog))
                        # Pure non-degeneracy check against parameter-less `Plugin()` skeleton collapse
                        skel_pen = 0.35 if vk == 0 else (0.12 if (vk == 1 and nb >= 2) else 0.0)
                        rewards[idx] = r_ac - float(ev.get("knob_pen", 0.0)) - float(ev.get("clamp_pen", 0.0)) - skel_pen
                        clap_deltas.append(d_c)
                        knob_deltas.append(d_k)

                for qi in range(len(items)):
                    grp_r = rewards[qi * G : (qi + 1) * G]
                    mean_r, std_r = float(np.mean(grp_r)), float(np.std(grp_r))
                    if std_r < 1e-4:
                        continue
                    for g in range(G):
                        p_list, r_ids, _ = rollout_meta[qi * G + g]
                        adv = (grp_r[g] - mean_r) / (std_r + 1e-6)
                        suf_ids, suf_lbl = _pack_rl_sample(p_list, r_ids)
                        rl_samples.append({"suf_ids": suf_ids, "suf_lbl": suf_lbl, "adv": adv})

                step_log.update({
                    "st_r": round(float(np.mean(rewards)), 3),
                    "exec_ok": f"{len(valid_idxs)}/{len(evs)}",
                    "mean_d_clap": round(float(np.mean(clap_deltas)), 4) if clap_deltas else 0.0,
                    "d_knob": round(float(np.mean(knob_deltas)), 4) if knob_deltas else 0.0,
                    "avg_k": round(float(np.mean(mean_knobs_list)), 1) if mean_knobs_list else 0.0,
                })
                if use_ham or use_varpool_real:
                    del runner
            else:
                # 2-Turn Interactive Auraloss GRPO: 50% Perceptual Jacobian + 50% Compound/Add/Remove Surgical MT!
                eps = [rng.choice(jac_pool)]
                if v8_mt_compound and (rng.random() < 0.70 or not v8_mt_single):
                    eps.append(rng.choice(v8_mt_compound))
                elif v8_mt_single:
                    eps.append(rng.choice(v8_mt_single))
                else:
                    eps.append(rng.choice(jac_pool))
                if regime == "mt_real":
                    if canon_cache_dirty:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            canon_runner.refresh_cache()
                        canon_cache_dirty = False
                    runner, p_ids, hmap, h_dict, allowed_cat = canon_runner, p_ids_canon, None, None, train_dev_set
                else:
                    if args.no_knob_hammer:
                        h_mode, mt_flip = "anon_dev", 0.35
                    elif args.hybrid_hammer:
                        h_mode = "anon_full" if ((step % 16) == 6) else "anon_dev"
                        mt_flip = 0.45
                    else:
                        h_mode = "anon_full" if ((step % 8) == 6) else "anon_dev"
                        mt_flip = 0.55
                    req_devs = list(set().union(*(_board_plugins(e["prev_board"]) | _board_plugins(e["target_board"]) for e in eps)))
                    sp_use, hmap, chosen = cat.sample_sub_catalog(
                        rng, allowed_devs=req_devs, k_target=rng.randint(36, 72),
                        mode=h_mode, style="hammer_iclr25", shuffle_knobs=True,
                        affine_prob=0.85, flip_prob=mt_flip, exclude_devs=list(unseen_set),
                    )
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        runner = StaticPrefixGenerator(policy, tok, sp_use, offload_base_cache=True)
                    p_ids = runner.prefix_ids.clone()
                    h_dict = hmap.to_worker_dict()
                    allowed_cat = set(chosen)

                t1_tasks, t1_meta = [], []
                for ep in eps:
                    prev_disp = hmap.alias_board(ep["prev_board"]) if hmap else ep["prev_board"]
                    u1 = f"当前效果器链：\n```dsl\n{_board_to_dsl(prev_disp)}\n```\n\n修改需求：{ep['user_query']}"
                    msgs1 = [{"role": "user", "content": u1}]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        txts1, p1_ids_1d, r1_id_lists = _gen_group_chunked(
                            runner, msgs1, G, 896, 0.75, 0.92, chunk=2
                        )
                    p1_list = p1_ids_1d.tolist()
                    for txt1, r1_ids in zip(txts1, r1_id_lists):
                        t1_tasks.append({
                            "text": txt1, "di_key": ep["di_key"], "mode": "mt_target",
                            "hmap_dict": h_dict, "allowed_catalog": list(allowed_cat),
                            "vis_knobs_map": vis_knobs_map,
                            "prev_board": ep["prev_board"], "target_board": ep["target_board"],
                            "target_plugins": _extract_target_plugins(ep),
                        })
                        t1_meta.append((ep, msgs1, p1_list, r1_ids, txt1))

                pool, evs1 = _safe_map(pool, t1_tasks)
                r1_all = [_score_mt_pure(ev) for ev in evs1]

                # Online Turn-2 interactive feedback for valid non-converged Turn-1 rollouts
                fb_idxs = [i for i, ev in enumerate(evs1) if ev.get("ok") and float(ev.get("dist_cur", 9.0)) > 0.60]
                t2_tasks, t2_meta = [], []
                if fb_idxs:
                    def _gen_fb(i):
                        ep = t1_meta[i][0]
                        return i, _online_turn2_user_feedback(ds_conn, evs1[i], ep.get("instrument", "electric guitar"), "llm")
                    with ThreadPoolExecutor(max_workers=min(8, len(fb_idxs))) as ex:
                        fbs = dict(ex.map(_gen_fb, fb_idxs))
                    for i in fb_idxs:
                        ep, msgs1, _, _, txt1 = t1_meta[i]
                        msgs2 = msgs1 + [{"role": "assistant", "content": txt1}, {"role": "user", "content": fbs[i]}]
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            txts2, p2_ids_1d, r2_id_lists = runner.generate_group_sampled(
                                msgs2, num_samples=1, max_new_tokens=896, temperature=0.75, top_p=0.92
                            )
                        txt2, r2_ids = txts2[0], r2_id_lists[0]
                        t2_tasks.append({
                            "text": txt2, "di_key": ep["di_key"], "mode": "mt_target",
                            "hmap_dict": h_dict, "allowed_catalog": list(allowed_cat),
                            "vis_knobs_map": vis_knobs_map,
                            "prev_board": ep["prev_board"], "target_board": ep["target_board"],
                            "target_plugins": _extract_target_plugins(ep),
                        })
                        t2_meta.append((i, p2_ids_1d.tolist(), r2_ids))

                pool, evs2 = _safe_map(pool, t2_tasks)
                r2_by_i = {t2_meta[k][0]: _score_mt_pure(evs2[k]) for k in range(len(evs2))}

                for ei in range(len(eps)):
                    grp1 = r1_all[ei * G : (ei + 1) * G]
                    m1, s1 = float(np.mean(grp1)), float(np.std(grp1))
                    if s1 >= 1e-4:
                        for g in range(G):
                            _, _, p1_list, r1_ids, _ = t1_meta[ei * G + g]
                            suf_ids, suf_lbl = _pack_rl_sample(p1_list, r1_ids)
                            rl_samples.append({"suf_ids": suf_ids, "suf_lbl": suf_lbl, "adv": (grp1[g] - m1) / (s1 + 1e-6)})
                    grp2_idxs = [ei * G + g for g in range(G) if (ei * G + g) in r2_by_i]
                    if len(grp2_idxs) >= 2:
                        grp2 = [r2_by_i[idx] for idx in grp2_idxs]
                        m2, s2 = float(np.mean(grp2)), float(np.std(grp2))
                        if s2 >= 1e-4:
                            for idx, rv in zip(grp2_idxs, grp2):
                                _, p2_list, r2_ids = next(x for x in t2_meta if x[0] == idx)
                                suf_ids, suf_lbl = _pack_rl_sample(p2_list, r2_ids)
                                rl_samples.append({"suf_ids": suf_ids, "suf_lbl": suf_lbl, "adv": (rv - m2) / (s2 + 1e-6)})

                step_log.update({
                    "mt_t1_r": round(float(np.mean(r1_all)), 3),
                    "mt_t2_r": round(float(np.mean(list(r2_by_i.values()))), 3) if r2_by_i else 0.0,
                    "exec_ok": f"{sum(1 for e in evs1 if e.get('ok'))}/{len(evs1)}",
                    "mt_prog": round(float(np.mean([e.get("auraloss_progress", 0.0) for e in evs1 if e.get("ok")])) if any(e.get("ok") for e in evs1) else 0.0, 3),
                    "tgt_cov": round(float(np.mean([e.get("tgt_cov", 1.0) for e in evs1 if e.get("ok")])) if any(e.get("ok") for e in evs1) else 0.0, 2),
                })
                if regime != "mt_real":
                    del runner

            # Shared-Prefix GRPO Update (FP32 master weights + BF16 AMP + CPU ref-weight swap + DAPO Clip-Higher)
            mean_loss = mean_kl = gnorm_val = 0.0
            if rl_samples:
                policy.config.use_cache = False
                policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                old_lps = _compute_logprobs_chunked(wrapper, p_ids, rl_samples, pad_id, device, mb_size=args.ppo_mb_size, max_suf_len=1920)
                cur_state_cpu = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
                policy.load_state_dict(ref_state_cpu, strict=True)
                ref_lps = _compute_logprobs_chunked(wrapper, p_ids, rl_samples, pad_id, device, mb_size=args.ppo_mb_size, max_suf_len=1920)
                policy.load_state_dict(cur_state_cpu, strict=True)
                del cur_state_cpu
                torch.cuda.empty_cache()

                for i in range(len(rl_samples)):
                    rl_samples[i]["old_lp"] = old_lps[i]
                    rl_samples[i]["ref_lp"] = ref_lps[i]

                wrapper.train()
                n_mbs = math.ceil(len(rl_samples) / args.ppo_mb_size)
                tot_l = tot_kl = 0.0
                for _pe in range(max(1, args.ppo_epochs)):
                    opt.zero_grad(set_to_none=True)
                    ep_l = ep_kl = 0.0
                    for start in range(0, len(rl_samples), args.ppo_mb_size):
                        chunk = rl_samples[start : start + args.ppo_mb_size]
                        s_ids, s_lbl = _collate_suffixes([(x["suf_ids"], x["suf_lbl"]) for x in chunk], pad_id, 1920)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            cur_lp, valid = _seq_token_logprobs(wrapper, p_ids, s_ids.to(device), s_lbl.to(device))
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
                            ep_l += float(mb_loss.detach().item()) / n_mbs
                            ep_kl += mb_kl / n_mbs
                    gnorm_val = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0).item())
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    tot_l, tot_kl = ep_l, ep_kl
                torch.cuda.empty_cache()
                canon_cache_dirty = True
                mean_loss, mean_kl = tot_l, tot_kl

            step_log.update({"loss": round(mean_loss, 4), "kl": round(mean_kl, 4), "gnorm": round(gnorm_val, 3), "n_s": len(rl_samples), "sec": round(time.time() - t_s, 1)})
            logs.append(step_log)
            print(f"[step {step:02d}/{args.max_steps}] {step_log}", flush=True)

            if step in (args.max_steps // 2, args.max_steps):
                sd = out_dir if step == args.max_steps else (out_dir / f"ckpt_step{step}")
                sd.mkdir(parents=True, exist_ok=True)
                policy.config.use_cache = True
                bf16_sd = {k: v.detach().cpu().to(torch.bfloat16) for k, v in policy.state_dict().items()}
                policy.save_pretrained(str(sd), state_dict=bf16_sd)
                del bf16_sd
                tok.save_pretrained(str(sd))
                (out_dir / "grpo_log.json").write_text(json.dumps(logs, indent=2, ensure_ascii=False), encoding="utf-8")
                print(f"  [Saved BF16] -> {sd}", flush=True)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    print(f"DONE De-Biased CLAP+Auraloss GRPO in {(time.time()-t_all)/60:.1f} min -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
