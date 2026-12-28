#!/usr/bin/env python3
"""Build V14.2 Perceptual-Jacobian LLM-as-User Bank + Clean Zero-Trie SFT Refresh Dataset.

Designed for 100% ZERO `Orbit_*` / `_A1` contamination and native Zero-Trie unseen-gear copying:
  1. Perceptual-Jacobian Manifold vs Euclidean-Random Empirical Benchmark & LLM-User Bank:
       - Synthesizes 480 Perceptual-Manifold GT edit episodes (`mode="manifold"`, 60% active cardinal
         knobs + 40% SVD coupled principal axes, iso-perceptual JND shell) + 200 Euclidean-Random
         control episodes (`mode="euclidean_random"`), logging exact real-LV2 Auraloss (`MR-STFT`,
         `Mel-AW`, `RMS-dB`) and sub-JND dead-zone rate!
       - Calls `deepseek-v4.1-flash` via local Clash proxy (`http://127.0.0.1:7890`, 14 threads, ~50s)
         with measured real LV2 acoustic deltas (ZERO plugin/knob leakage!) and 5 guitarist personas
         to synthesize genuine natural-language multi-turn queries.
  2. Clean Zero-Trie V14.2 Shared-Prefix SFT Refresh Pack (`~2,750` rows, ~10 min 1-epoch SFT on 1x 5090):
       - Block 1 (~900 rows): Pure-Acoustic ST winners under 60 diverse `realistic_v142` Hammer
         catalogs with VARIABLE catalog sizes (`64 / 96 / 121` cards, `anon_dev` + `anon_full`).
       - Block 2 (~760 rows): Perceptual-Jacobian LLM-as-User Multi-Turn SFT (50% Canonical + 50%
         `realistic_v142` Hammer) + surgical add/remove/compound Hammer MT edits.
       - Block 3 (~560 rows): Mixed-Sibling Quote-Before-Compute Polarity (`↑` vs `↓反`) SFT using
         `realistic_v142` multi-format hardware names & realistic unseen knob names (3-5 block chains
         + Full-121 hot-plug catalogs).
       - Block 4 (~520 rows): Canonical Clean-121 Anchor (ST + MT + BugFix).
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
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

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
from build_v10_card_sft import _board_plugins, _board_to_dsl, _generate_bugfix_samples, _valid_clean_board  # type: ignore
from build_v12_full121_sft import _alias_messages_and_completion, _dsl_fenced  # type: ignore
from build_v14_1_varbind_sft import AXIS_SPECS, RANGES, SLOT_DESC  # type: ignore
from build_v14_p2a_dataset import _fmt_num  # type: ignore
from dense_catalog_v12 import SLOT_CN, SLOT_ORDER, render_card_v12  # type: ignore
from dense_catalog_v13 import DenseCatalogV13, SYSTEM_PROMPT_V13_TEMPLATE  # type: ignore
import hammer_alias as ha  # type: ignore
from hammer_alias import HammerAliasMap, _REALISTIC_TRAIN_KNOB_POOLS, _sample_realistic_dev_alias, prompt_mentions_real_brand  # type: ignore
from llm_user_sim import PERSONAS, _LEAK_RE, compute_acoustic_gap  # type: ignore
from ood_procedural_mt import sample_ood_starting_board  # type: ignore
from perceptual_jacobian_sampler import OUT_JAC_PATH, compute_perceptual_feature_vec, sample_perceptual_manifold_edit  # type: ignore

CARD_DIR = ROOT / "card_pipeline/out/cards_v25"
TOURN_DIR = ROOT / "dataset/v13_acoustic_tournament"
V8_DIR = ROOT / "dataset/v8_multiturn_sp_dsl"
BANK_DIR = ROOT / "dataset/v14_2_jacobian_bank_v2"
OUT_SFT_DIR = ROOT / "dataset/packed_qwen06b_v14_2_unified_sp"
DS_CONN_PATH = ROOT / ".deepseek_channel_conn.json"
ASTRA_CONN_PATH = ROOT / ".astra_channel_conn.json"
PROXY_URL = "http://127.0.0.1:7890"

_W_HOST = None
_W_DIS: Dict[str, Tuple[np.ndarray, int, float]] = {}


def _init_lv2_worker() -> None:
    global _W_HOST, _W_DIS
    _W_HOST = eng.LV2LinuxEngine(force_rebuild=False)
    di_dir = ROOT / "di_bank"
    for k, (fn, mx, trms) in {
        "rock": ("Rock_strat.wav", 3.0, -26.0),
        "funk": ("Funk_strat.wav", 3.0, -26.0),
        "chug": ("Gibson_chug.wav", 3.0, -26.0),
        "jazz": ("Gibson_jazz.wav", 3.0, -30.5),
        "bass": ("fingering_bass.wav", 3.0, -26.0),
    }.items():
        y_lr, sr, act_sec = eng.load_di_wav(str(di_dir / fn), max_sec=mx, tail_sec=1.3)
        y_cal = calib.calibrate_di_active_rms(y_lr, sr=sr, act_sec=act_sec, target_act_rms_db=trms)
        _W_DIS[k] = (y_cal, int(sr), float(act_sec))


def _eval_pair_lv2(job: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Render (prev_board, target_board) through calibrated LV2 and compute exact perceptual deltas & Auraloss."""
    di_key = job["di_key"]
    y_di, sr, act_sec = _W_DIS[di_key]

    def _run(board: Dict[str, Any]) -> Optional[np.ndarray]:
        rb, rd, _, _ = calib._resolve_board_on_host(_W_HOST, board)
        if rb is None:
            return None
        try:
            y = _W_HOST.run_dag(rd, y_di) if rd is not None else _W_HOST.run_serial_chain(rb, y_di)
            y = np.asarray(y, dtype=np.float32)
            if y.size == 0 or not np.all(np.isfinite(y)):
                return None
            if float(np.sqrt(np.mean(y.astype(np.float64) ** 2))) < 1e-6:
                return None
            return y
        except Exception:
            return None

    y_prev = _run(job["prev_board"])
    y_tgt = _run(job["target_board"])
    if y_prev is None or y_tgt is None:
        return None

    f_prev = compute_perceptual_feature_vec(y_prev, sr, act_sec)
    f_tgt = compute_perceptual_feature_vec(y_tgt, sr, act_sec)
    rms_spec_db = float(np.linalg.norm(f_tgt - f_prev) / math.sqrt(len(f_prev)))

    m_prev = eng.compute_guitar_psychoacoustics(y_prev, sr=sr, active_sec=act_sec)
    m_tgt = eng.compute_guitar_psychoacoustics(y_tgt, sr=sr, active_sec=act_sec)
    am = al.evaluate_pair_auraloss(y_prev, y_tgt, sr=sr, align_lufs=True, target_lufs=-18.0, device="cpu")
    mr_stft = float(am["mr_stft"])
    mel_aw = float(am["mel_aw"])

    gap = compute_acoustic_gap(m_prev, m_tgt, phi_cur=min(1.0, mel_aw / 4.0))
    return {
        **job,
        "rms_spec_db": round(rms_spec_db, 3),
        "mr_stft": round(mr_stft, 3),
        "mel_aw": round(mel_aw, 3),
        "m_prev": {k: (round(float(v), 3) if isinstance(v, (int, float)) else [round(float(x), 5) for x in v]) for k, v in m_prev.items() if k in ("bands_6", "centroid_hz", "crest_db", "tail_vs_body_db", "stereo_width", "flatness")},
        "m_tgt": {k: (round(float(v), 3) if isinstance(v, (int, float)) else [round(float(x), 5) for x in v]) for k, v in m_tgt.items() if k in ("bands_6", "centroid_hz", "crest_db", "tail_vs_body_db", "stereo_width", "flatness")},
        "gap": gap,
    }


def _call_llm_user_verbalize(conn: Dict[str, str], model_name: str, ep: Dict[str, Any], persona: Tuple[str, str]) -> str:
    """Verbalize a natural guitarist multi-turn edit critique strictly grounded in BOTH real acoustic deltas
    AND the true semantic axes of every edited block (supports 1-way surgical AND 2-way compound edits!)."""
    g = ep["gap"]
    p_name, p_desc = persona
    inst_zh = "电贝斯" if ep["instrument"] == "bass" else "电吉他"
    slot_zh_map = {
        "amp": "箱头", "cab": "箱体", "drive": "过载/失真单块",
        "comp": "压缩单块", "eq_filter": "均衡器",
        "reverb": "混响", "delay": "延迟", "mod_pitch": "调制效果",
    }

    # Derive exact semantic intent phrases per edited block/knob (ZERO plugin or knob names!)
    ed_blocks = ep.get("edited_blocks") or []
    intent_cues: List[str] = []
    for eb in ed_blocks:
        sl_zh = slot_zh_map.get(eb.get("slot", ""), "模块")
        meta = eb.get("meta") or {}
        blk_phrases = []
        for k, m in meta.items():
            ax = str(m.get("axis") or "")
            dr = int(m.get("dir", 0))
            dv = float(m.get("v1", 0.0)) - float(m.get("v0", 0.0))
            if abs(dv) < 1e-5:
                continue
            eff_up = (dv > 0) if dr >= 0 else (dv < 0)
            ax_phrase = {
                ("饱和", True): "失真/饱和度再加大更有颗粒感",
                ("饱和", False): "失真/过载收一点更干净",
                ("亮度", True): "高频再提亮更通透有穿透力",
                ("亮度", False): "高频收暗暖柔一些不刺耳",
                ("低频", True): "低频更厚重饱满一些",
                ("低频", False): "低频降一点收紧不发闷",
                ("中频", True): "中频更突出靠前有咬劲",
                ("中频", False): "中频略挖凹柔和一点",
                ("压实", True): "动态压缩感再狠更紧实",
                ("压实", False): "压缩放松一些更开放有动态",
                ("湿润", True): "空间湿润度加大更明显",
                ("湿润", False): "空间收干爽贴脸一些",
                ("尾音", True): "尾音/回声再拉长更绵延",
                ("尾音", False): "尾音/回声收短利落些",
                ("尾亮", True): "尾音/泛音再明亮一些",
                ("尾亮", False): "尾音收暗暖一点",
                ("调制", True): "调制/声场宽度再开大更立体",
                ("调制", False): "调制/宽度收稳收敛些",
            }.get((ax, eff_up))
            if ax_phrase and ax_phrase not in blk_phrases:
                blk_phrases.append(ax_phrase)
        if blk_phrases:
            intent_cues.append(f"针对{sl_zh}：{'且'.join(blk_phrases[:2])}")

    # Supplement with measured real LV2 acoustic delta cues (especially for SVD coupled axes!)
    meas_cues: List[str] = []
    if g["low_gap_db"] >= 1.4:
        meas_cues.append(f"实测低频偏厚 +{g['low_gap_db']:.1f} dB，目标更紧实")
    elif g["low_gap_db"] <= -1.4:
        meas_cues.append(f"实测低频偏薄 {g['low_gap_db']:.1f} dB，目标更厚实")
    if g["high_gap_db"] >= 1.4 or g["centroid_gap_hz"] >= 200:
        meas_cues.append(f"实测高频偏亮/质心高 {g['centroid_gap_hz']:+.0f} Hz，目标更暖柔")
    elif g["high_gap_db"] <= -1.4 or g["centroid_gap_hz"] <= -200:
        meas_cues.append(f"实测高频偏闷/质心低 {g['centroid_gap_hz']:+.0f} Hz，目标更明亮通透")
    if g["crest_gap_db"] >= 1.2:
        meas_cues.append("实测动态偏散/饱和压缩偏轻，目标更紧致饱和")
    elif g["crest_gap_db"] <= -1.2:
        meas_cues.append("实测饱和/压缩偏重，目标更干净有呼吸感")
    t_gap = float(ep["m_prev"]["tail_vs_body_db"]) - float(ep["m_tgt"]["tail_vs_body_db"])
    if t_gap >= 2.2:
        meas_cues.append("实测空间尾音偏湿，目标更干爽")
    elif t_gap <= -2.2:
        meas_cues.append("实测空间偏干，目标尾音更湿润绵延")

    is_compound = len(intent_cues) >= 2 or len(ed_blocks) >= 2
    cues_txt = "\n- ".join((intent_cues + meas_cues[:2])[:4]) if intent_cues else "\n- ".join(meas_cues[:3] or ["整体音色微调到位"])
    comp_rule = (
        "注意：这次需要**同时提出上述两个方向的微调需求**（用“同时/并且/另外”自然串联在一句话里），绝不能漏掉其中一个！"
        if is_compound
        else "只自然表达上述核心调整方向，其余满意部分保持不动。"
    )

    prompt = (
        f"你正在扮演一位真实的{inst_zh}乐手（人设：{p_desc}），刚试听了当前效果器链的声音，想提一句自然的中文微调要求。\n"
        f"需要传达的真实听感调整目标如下：\n- {cues_txt}\n"
        f"{comp_rule}\n"
        f"硬性要求：\n"
        f"1. 只输出**一句**自然真实的中文乐手微调指令（14–42字），严禁出现任何 dB/Hz 数值、任何英文插件名、任何旋钮英文符号、严禁输出思考过程或解释！\n"
        f"直接输出这句中文指令（不要引号、不要前缀）："
    )

    url = conn["url"].rstrip("/") + "/v1/chat/completions"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": PROXY_URL, "https": PROXY_URL}))
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.65,
        "max_tokens": 256,
    }
    for attempt in range(5):
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {conn['key']}", "Content-Type": "application/json", "User-Agent": "curl/8.0"},
        )
        try:
            with opener.open(req, timeout=45) as r:
                data = json.loads(r.read().decode("utf-8"))
            txt = (data["choices"][0]["message"].get("content") or "").strip().strip("「」\"'“”")
            txt = txt.splitlines()[0].strip()
            txt = _LEAK_RE.sub("", txt).strip()
            if _is_clean_guitarist_query(txt) and "dB" not in txt and "Hz" not in txt:
                return txt
        except Exception:
            time.sleep(min(8.0, 1.2 * (attempt + 1)))
    if intent_cues:
        return "，同时".join(c.replace("针对", "") for c in intent_cues[:2]) + "，其余保持不动。"
    return "，".join(c.split("，目标")[-1] for c in meas_cues[:2]) + "，其余保持不动。"


def _build_jacobian_bank(cat: DenseCatalogV13, jac_devices: Dict[str, Dict[str, Any]], rng: random.Random, n_manifold: int = 480, n_euclid: int = 200) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    BANK_DIR.mkdir(parents=True, exist_ok=True)
    m_path = BANK_DIR / "manifold_llm_user_bank.jsonl"
    e_path = BANK_DIR / "euclidean_control_bank.jsonl"
    stats_path = BANK_DIR / "sampling_comparison_stats.json"

    if m_path.exists() and e_path.exists() and stats_path.exists():
        m_rows = [json.loads(l) for l in m_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(m_rows) >= n_manifold:
            dirty_idxs = [i for i, r in enumerate(m_rows) if not _is_clean_guitarist_query(str(r.get("user_query") or ""))]
            if dirty_idxs:
                conn_p = DS_CONN_PATH if DS_CONN_PATH.exists() else ASTRA_CONN_PATH
                model_nm = "deepseek-v4.1-flash" if conn_p == DS_CONN_PATH else "gpt-6.3-astra"
                conn = json.loads(conn_p.read_text(encoding="utf-8"))
                print(f"[Repair Cached Bank] Re-verbalizing {len(dirty_idxs)}/{len(m_rows)} dirty/truncated rows via {model_nm}...", flush=True)
                def _fix_one(idx: int) -> Tuple[int, str]:
                    ep = m_rows[idx]
                    pers = PERSONAS[idx % len(PERSONAS)]
                    return idx, _call_llm_user_verbalize(conn, model_nm, ep, pers)
                with ThreadPoolExecutor(max_workers=14) as ex:
                    for idx, new_q in ex.map(_fix_one, dirty_idxs):
                        m_rows[idx]["user_query"] = new_q
                m_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in m_rows) + "\n", encoding="utf-8")
                still_bad = sum(1 for r in m_rows if not _is_clean_guitarist_query(str(r.get("user_query") or "")))
                print(f"[Repair Cached Bank] Done! Remaining dirty rows: {still_bad}", flush=True)
            # Also ensure euclidean_control_bank.jsonl has clean LLM-User queries for fair Ablation B (Euclidean+LLM vs Manifold+LLM)!
            e_rows = [json.loads(l) for l in e_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            e_dirty = [i for i, r in enumerate(e_rows) if not _is_clean_guitarist_query(str(r.get("user_query") or ""))]
            if e_dirty:
                conn_p = DS_CONN_PATH if DS_CONN_PATH.exists() else ASTRA_CONN_PATH
                model_nm = "deepseek-v4.1-flash" if conn_p == DS_CONN_PATH else "gpt-6.3-astra"
                conn = json.loads(conn_p.read_text(encoding="utf-8"))
                print(f"[Ablation-B Parity] Verbalizing {len(e_dirty)}/{len(e_rows)} Euclidean-Random rows via {model_nm}...", flush=True)
                def _fix_e(idx: int) -> Tuple[int, str]:
                    ep = e_rows[idx]
                    pers = PERSONAS[idx % len(PERSONAS)]
                    return idx, _call_llm_user_verbalize(conn, model_nm, ep, pers)
                with ThreadPoolExecutor(max_workers=14) as ex:
                    for idx, new_q in ex.map(_fix_e, e_dirty):
                        e_rows[idx]["persona"] = PERSONAS[idx % len(PERSONAS)][0]
                        e_rows[idx]["user_query"] = new_q
                e_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in e_rows) + "\n", encoding="utf-8")
                e_still = sum(1 for r in e_rows if not _is_clean_guitarist_query(str(r.get("user_query") or "")))
                print(f"[Ablation-B Parity] Euclidean bank verbalized! Remaining dirty rows: {e_still}", flush=True)
            print(f"[Cached Jacobian Bank] Loaded {len(m_rows)} clean manifold LLM-User episodes from {m_path}", flush=True)
            return m_rows, json.loads(stats_path.read_text(encoding="utf-8"))

    t0 = time.time()
    print(f"[1/2] Synthesizing {n_manifold} Perceptual-Manifold + {n_euclid} Euclidean-Random LV2 edit pairs...", flush=True)

    def _make_jobs(n_want: int, mode: str) -> List[Dict[str, Any]]:
        jobs = []
        tries = 0
        while len(jobs) < n_want and tries < n_want * 5:
            tries += 1
            b0, inst = sample_ood_starting_board(cat.by_name, cat.by_slot, rng)
            ed = sample_perceptual_manifold_edit(b0, cat.by_name, jac_devices, rng, mode=mode)
            if not ed:
                continue
            dk = "bass" if inst == "bass" else rng.choice(["rock", "funk", "chug", "jazz"])
            jobs.append({
                "ep_id": f"{mode}_{len(jobs):04d}",
                "mode": mode,
                "instrument": inst,
                "di_key": dk,
                **ed,
            })
        return jobs

    # Oversample slightly for manifold so we keep >= n_manifold strictly audible episodes
    raw_m_jobs = _make_jobs(int(n_manifold * 1.25), "manifold")
    raw_e_jobs = _make_jobs(n_euclid, "euclidean_random")

    def _run_lv2_chunked(jobs: List[Dict[str, Any]], chunk_sz: int = 40) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        pool = ProcessPoolExecutor(max_workers=8, initializer=_init_lv2_worker)
        try:
            for s in range(0, len(jobs), chunk_sz):
                sub = jobs[s : s + chunk_sz]
                try:
                    res = list(pool.map(_eval_pair_lv2, sub))
                    out.extend(r for r in res if r is not None)
                except BrokenProcessPool:
                    try:
                        pool.shutdown(wait=False, cancel_futures=True)
                    except Exception:
                        pass
                    # Isolate each job in chunk cleanly
                    for jb in sub:
                        sp = ProcessPoolExecutor(max_workers=1, initializer=_init_lv2_worker)
                        try:
                            r = sp.submit(_eval_pair_lv2, jb).result(timeout=30)
                            if r is not None:
                                out.append(r)
                        except Exception:
                            pass
                        finally:
                            try:
                                sp.shutdown(wait=False, cancel_futures=True)
                            except Exception:
                                pass
                    pool = ProcessPoolExecutor(max_workers=8, initializer=_init_lv2_worker)
        finally:
            try:
                pool.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
        return out

    m_eval = _run_lv2_chunked(raw_m_jobs)
    e_eval = _run_lv2_chunked(raw_e_jobs)

    # Exact Paper-Ready Dead-Zone & Perceptual Contrast Comparison (Manifold vs Euclidean Random!)
    def _stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        dbs = np.array([r["rms_spec_db"] for r in rows])
        mrs = np.array([r["mr_stft"] for r in rows])
        mels = np.array([r["mel_aw"] for r in rows])
        return {
            "n": len(rows),
            "sub_jnd_dead_lt_1db_pct": round(float(100.0 * np.mean(dbs < 1.0)), 1),
            "sub_jnd_dead_lt_0_5db_pct": round(float(100.0 * np.mean(dbs < 0.5)), 1),
            "mean_rms_spec_db": round(float(np.mean(dbs)), 3),
            "p10_rms_spec_db": round(float(np.quantile(dbs, 0.10)), 3),
            "mean_mr_stft": round(float(np.mean(mrs)), 3),
            "mean_mel_aw": round(float(np.mean(mels)), 3),
        }

    comp_stats = {
        "manifold_raw": _stats(m_eval),
        "euclidean_random_raw": _stats(e_eval),
    }
    print(f"  [VERIFICATION] Manifold vs Euclidean-Random on Real Clean-121 Multi-Block LV2 Chains:", flush=True)
    print(f"    Euclidean-Random (n={comp_stats['euclidean_random_raw']['n']}): dead(<1.0dB)={comp_stats['euclidean_random_raw']['sub_jnd_dead_lt_1db_pct']}% | mean_dB={comp_stats['euclidean_random_raw']['mean_rms_spec_db']} | MR-STFT={comp_stats['euclidean_random_raw']['mean_mr_stft']} | Mel-AW={comp_stats['euclidean_random_raw']['mean_mel_aw']}", flush=True)
    print(f"    Perceptual-Manifold (n={comp_stats['manifold_raw']['n']}): dead(<1.0dB)={comp_stats['manifold_raw']['sub_jnd_dead_lt_1db_pct']}% | mean_dB={comp_stats['manifold_raw']['mean_rms_spec_db']} | MR-STFT={comp_stats['manifold_raw']['mean_mr_stft']} | Mel-AW={comp_stats['manifold_raw']['mean_mel_aw']}", flush=True)

    # Filter manifold episodes to clearly audible non-extreme shell (>= 1.0 dB & <= 8.5 dB)
    m_kept = [r for r in m_eval if 1.0 <= r["rms_spec_db"] <= 8.5][:n_manifold]
    if len(m_kept) < n_manifold:
        m_kept = sorted(m_eval, key=lambda r: abs(r["rms_spec_db"] - 2.5))[:n_manifold]

    # Verbalize natural guitarist queries via DeepSeek V4.1-Flash (off-GPU via Clash proxy!)
    conn_p = DS_CONN_PATH if DS_CONN_PATH.exists() else ASTRA_CONN_PATH
    model_nm = "deepseek-v4.1-flash" if conn_p == DS_CONN_PATH else "gpt-6.3-astra"
    conn = json.loads(conn_p.read_text(encoding="utf-8"))
    print(f"[2/2] Verbalizing {len(m_kept)} Perceptual-Manifold GT deltas via {model_nm} (14 threads)...", flush=True)

    def _verb_one(ep: Dict[str, Any]) -> Dict[str, Any]:
        pers = rng.choice(PERSONAS)
        q = _call_llm_user_verbalize(conn, model_nm, ep, pers)
        ep["persona"] = pers[0]
        ep["user_query"] = q
        return ep

    # Use deterministic per-episode persona assignment before parallelizing
    for i, ep in enumerate(m_kept):
        ep["_pers"] = PERSONAS[i % len(PERSONAS)]

    def _verb_det(ep: Dict[str, Any]) -> Dict[str, Any]:
        pers = ep.pop("_pers")
        ep["persona"] = pers[0]
        ep["user_query"] = _call_llm_user_verbalize(conn, model_nm, ep, pers)
        return ep

    done = 0
    with ThreadPoolExecutor(max_workers=14) as ex:
        futs = [ex.submit(_verb_det, ep) for ep in m_kept]
        m_final = []
        for fut in as_completed(futs):
            m_final.append(fut.result())
            done += 1
            if done % 100 == 0 or done == len(m_kept):
                print(f"    verbalized {done}/{len(m_kept)} ({time.time()-t0:.1f}s) sample='{m_final[-1]['user_query']}'", flush=True)

    m_final.sort(key=lambda r: r["ep_id"])
    m_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in m_final) + "\n", encoding="utf-8")
    e_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in e_eval) + "\n", encoding="utf-8")
    stats_path.write_text(json.dumps(comp_stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return m_final, comp_stats


def _is_valid_board(b: Optional[Dict[str, Any]], valid_names: Set[str]) -> bool:
    if not isinstance(b, dict):
        return False
    blks = b.get("blocks")
    if not blks or not isinstance(blks, list):
        return False
    return all(isinstance(x, dict) and str(x.get("plugin", "")).strip() in valid_names for x in blks)


def _is_clean_guitarist_query(q: str) -> bool:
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


def _make_jacobian_cot(ep: Dict[str, Any], by_name: Dict[str, Dict[str, Any]], hmap: Optional[HammerAliasMap]) -> str:
    """Build clean Quote-Before-Compute verbatim-name CoT supporting BOTH 1-block AND 2-block compound edits."""
    ed_blocks = ep.get("edited_blocks") or [{"plugin": ep["target_plugin"], "changed": ep["changed_knobs"]}]
    edited_real_set = {eb["plugin"] for eb in ed_blocks}
    block_clauses: List[str] = []

    for eb in ed_blocks:
        real_nm = eb["plugin"]
        disp_nm = hmap.dev_to_alias.get(real_nm, real_nm) if (hmap and hmap.mode != "real") else real_nm
        km = hmap.knob_to_alias.get(real_nm, {}) if (hmap and hmap.mode == "anon_full") else {}
        kinfo = {k["symbol"]: k for k in (by_name.get(real_nm) or {}).get("knobs", [])}
        parts = []
        for k, (v0, v1) in eb["changed"].items():
            dk = km.get(k, k)
            ki = kinfo.get(k) or {}
            ax = ki.get("axis_label") or "声学参数"
            d = ki.get("direction", 0)
            pol = "↓反(-1)" if d < 0 else ("↑(+1)" if d > 0 else "↕")
            act = "调大" if v1 > v0 else "调小"
            parts.append(f"{disp_nm}.{dk}（卡片标注 {ax}{pol}）从 {_fmt_num(v0)} {act}至 {_fmt_num(v1)}")
        if parts:
            block_clauses.append("且将".join(parts))

    others = [
        (hmap.dev_to_alias.get(b["plugin"], b["plugin"]) if (hmap and hmap.mode != "real") else b["plugin"])
        for b in ep["prev_board"]["blocks"]
        if b["plugin"] not in edited_real_set
    ]
    keep_str = f"未涉及的单块（{'、'.join(others)}）及其全部旋钮原样保持不动。" if others else "其余未涉及旋钮保持原样。"
    prefix = "逐项响应复合需求，对照目录声学卡片同时调整：" if len(ed_blocks) >= 2 else "对照目录声学卡片定位目标参数："
    return prefix + "；同时将".join(block_clauses) + "。" + keep_str


def _build_mixed_sibling_cfr_v142(rng: random.Random, cat: DenseCatalogV13, catalogs: Dict[str, str]) -> List[Dict[str, Any]]:
    """560 Mixed-Sibling Quote-Before-Compute Polarity rows using `realistic_v142` hardware names (ZERO `_A1`/`Orbit_*`!)."""
    rows: List[Dict[str, Any]] = []
    used_global: Set[str] = set()

    # 1) 16 compact multi-block (10-14 cards, 3-5 block chain) pairs -> 384 rows
    for ci in range(16):
        local_used: Set[str] = set()
        card_entries: List[Tuple[str, str, List[Dict[str, Any]]]] = []
        slots_pick = ["comp", "drive", "amp", "eq_filter", "mod_pitch", "delay", "reverb"]
        for sl in slots_pick:
            for _ in range(2 if sl in ("amp", "drive", "reverb") else 1):
                dev = _sample_realistic_dev_alias(rng, local_used)
                kpool = list(rng.choice(_REALISTIC_TRAIN_KNOB_POOLS))
                rng.shuffle(kpool)
                # 3-4 knobs per card with MIXED ↑ and ↓反 siblings on the SAME card!
                n_k = rng.choice([3, 4])
                ax_sample = rng.sample(AXIS_SPECS, n_k)
                knobs = []
                for ki in range(n_k):
                    ax_short, ax_zh, up_qs, dn_qs = ax_sample[ki]
                    mn, mx, df = rng.choice(RANGES)
                    is_neg = (ki % 2 == 1) if n_k >= 2 else (rng.random() < 0.5)
                    knobs.append({
                        "sym": kpool[ki], "ax": ax_short, "ax_zh": ax_zh,
                        "up_qs": up_qs, "dn_qs": dn_qs, "mn": mn, "mx": mx, "df": df, "is_neg": is_neg,
                    })
                rng.shuffle(knobs)
                card_entries.append((sl, dev, knobs))

        # Build paired A/B catalogs with flipped polarities on every knob!
        for flip_idx, suf in ((0, "A"), (1, "B")):
            cid = f"v142_cfr_cmp_{ci:02d}_{suf}"
            by_sl: Dict[str, List[str]] = {sl: [] for sl in SLOT_ORDER}
            card_lines: List[str] = []
            for sl, dev, knobs in card_entries:
                by_sl[sl].append(dev)
            idx_lines = [f"- {SLOT_CN[sl]}: {', '.join(by_sl[sl])}" for sl in SLOT_ORDER if by_sl[sl]]
            for sl in SLOT_ORDER:
                if not by_sl[sl]:
                    continue
                card_lines.append(f"## {SLOT_CN[sl]}")
                for sl2, dev, knobs in card_entries:
                    if sl2 != sl:
                        continue
                    kparts = []
                    for k in knobs:
                        neg = (not k["is_neg"]) if flip_idx == 1 else k["is_neg"]
                        pol = "↓反" if neg else "↑"
                        kparts.append(f"{k['sym']}={_fmt_num(k['df'])}[{_fmt_num(k['mn'])}..{_fmt_num(k['mx'])}]{k['ax']}{pol}")
                    card_lines.append(f"[{dev}|S] 实测可控{SLOT_DESC.get(sl, ('效果器',))[0]}\n  " + "; ".join(kparts))
            catalogs[cid] = SYSTEM_PROMPT_V13_TEMPLATE.format(top_index="\n".join(idx_lines), card_bank="\n".join(card_lines))

            # Sample 12 surgical 3-5 block edits per catalog (24 per pair x 16 = 384 rows!)
            for _ in range(12):
                chain_es = rng.sample(card_entries, rng.choice([3, 4, 5]))
                tgt_idx = rng.randrange(len(chain_es))
                t_sl, t_dev, t_knobs = chain_es[tgt_idx]
                tk = rng.choice(t_knobs)
                neg = (not tk["is_neg"]) if flip_idx == 1 else tk["is_neg"]
                want_up = rng.random() < 0.5
                move_up = (not want_up) if neg else want_up
                q_core = rng.choice(tk["up_qs"] if want_up else tk["dn_qs"])
                q = f"只调 {t_dev} 的 {tk['sym']} 旋钮，{q_core}" if rng.random() < 0.55 else f"把 {t_dev} 的{tk['ax_zh']}{q_core}"

                prev_lines, tgt_lines = [], []
                iv_t = nv_t = 0.0
                for ei, (_, dv, kbs) in enumerate(chain_es):
                    p_args, t_args = [], []
                    for kb in kbs[:3]:
                        v0 = round(kb["mn"] + rng.uniform(0.35, 0.65) * (kb["mx"] - kb["mn"]), 2)
                        p_args.append(f"{kb['sym']}={_fmt_num(v0)}")
                        if ei == tgt_idx and kb["sym"] == tk["sym"]:
                            step = rng.uniform(0.18, 0.30) * (kb["mx"] - kb["mn"])
                            v1 = round(min(kb["mx"], v0 + step) if move_up else max(kb["mn"], v0 - step), 2)
                            iv_t, nv_t = v0, v1
                            t_args.append(f"{kb['sym']}={_fmt_num(v1)}")
                        else:
                            t_args.append(f"{kb['sym']}={_fmt_num(v0)}")
                    if ei == tgt_idx and tk["sym"] not in [kb["sym"] for kb in kbs[:3]]:
                        v0 = round(tk["mn"] + rng.uniform(0.35, 0.65) * (tk["mx"] - tk["mn"]), 2)
                        step = rng.uniform(0.18, 0.30) * (tk["mx"] - tk["mn"])
                        v1 = round(min(tk["mx"], v0 + step) if move_up else max(tk["mn"], v0 - step), 2)
                        iv_t, nv_t = v0, v1
                        p_args.append(f"{tk['sym']}={_fmt_num(v0)}")
                        t_args.append(f"{tk['sym']}={_fmt_num(v1)}")
                    prev_lines.append(f"{dv}({', '.join(p_args)})")
                    tgt_lines.append(f"{dv}({', '.join(t_args)})")

                pol_str = "↓反(-1，越小越强)" if neg else "↑(+1，越大越强)"
                want_sgn = "+1(增强)" if want_up else "-1(减弱)"
                prod_sgn = "+1 => 调大" if move_up else "-1 => 调小"
                act_str = "调大" if move_up else "调小"
                cot = (
                    f"核对目标旋钮：{t_dev}.{tk['sym']} 当前={_fmt_num(iv_t)}，卡片标注={tk['ax']}{pol_str}。"
                    f"需求「{q_core}」意图={want_sgn}，符号相乘：意图 × 极性 = {prod_sgn}，故将 {t_dev}.{tk['sym']} 从 {_fmt_num(iv_t)} {act_str}至 {_fmt_num(nv_t)}；链中其余单块与全部旋钮原样不动。"
                )
                u_msg = f"当前 LV2 音色链：\n```dsl\n" + "\n".join(prev_lines) + f"\n```\n\n修改需求：{q}"
                comp = f"<think>\n{cot}\n</think>\n\n```dsl\n" + "\n".join(tgt_lines) + "\n```"
                rows.append({"catalog_id": cid, "messages": [{"role": "user", "content": u_msg}], "completion": comp, "source": "v142_cfr_mixed_sibling"})

            # Also add 4 Compound 2-Block Mixed-Polarity rows per catalog (128 total!) so CFR NEVER suppresses 2-way edits!
            for _ in range(4):
                chain_es = rng.sample(card_entries, rng.choice([3, 4, 5]))
                i1, i2 = rng.sample(range(len(chain_es)), 2)
                (_, dv1, kbs1), (_, dv2, kbs2) = chain_es[i1], chain_es[i2]
                tk1, tk2 = rng.choice(kbs1), rng.choice(kbs2)
                neg1 = (not tk1["is_neg"]) if flip_idx == 1 else tk1["is_neg"]
                neg2 = (not tk2["is_neg"]) if flip_idx == 1 else tk2["is_neg"]
                w1, w2 = (rng.random() < 0.5), (rng.random() < 0.5)
                m1 = (not w1) if neg1 else w1
                m2 = (not w2) if neg2 else w2
                q1 = rng.choice(tk1["up_qs"] if w1 else tk1["dn_qs"])
                q2 = rng.choice(tk2["up_qs"] if w2 else tk2["dn_qs"])
                q_both = f"把 {dv1} 的 {tk1['sym']} {q1}，同时把 {dv2} 的 {tk2['sym']} {q2}"

                prev_lines, tgt_lines = [], []
                iv1 = nv1 = iv2 = nv2 = 0.0
                for ei, (_, dv, kbs) in enumerate(chain_es):
                    p_args, t_args = [], []
                    show_ks = list(kbs[:3])
                    if ei == i1 and tk1 not in show_ks:
                        show_ks.append(tk1)
                    if ei == i2 and tk2 not in show_ks:
                        show_ks.append(tk2)
                    for kb in show_ks:
                        v0 = round(kb["mn"] + rng.uniform(0.35, 0.65) * (kb["mx"] - kb["mn"]), 2)
                        p_args.append(f"{kb['sym']}={_fmt_num(v0)}")
                        if ei == i1 and kb["sym"] == tk1["sym"]:
                            st = rng.uniform(0.18, 0.30) * (kb["mx"] - kb["mn"])
                            v1 = round(min(kb["mx"], v0 + st) if m1 else max(kb["mn"], v0 - st), 2)
                            iv1, nv1 = v0, v1
                            t_args.append(f"{kb['sym']}={_fmt_num(v1)}")
                        elif ei == i2 and kb["sym"] == tk2["sym"]:
                            st = rng.uniform(0.18, 0.30) * (kb["mx"] - kb["mn"])
                            v1 = round(min(kb["mx"], v0 + st) if m2 else max(kb["mn"], v0 - st), 2)
                            iv2, nv2 = v0, v1
                            t_args.append(f"{kb['sym']}={_fmt_num(v1)}")
                        else:
                            t_args.append(f"{kb['sym']}={_fmt_num(v0)}")
                    prev_lines.append(f"{dv}({', '.join(p_args)})")
                    tgt_lines.append(f"{dv}({', '.join(t_args)})")

                p1 = "↓反(-1)" if neg1 else "↑(+1)"
                p2 = "↓反(-1)" if neg2 else "↑(+1)"
                a1 = "调大" if m1 else "调小"
                a2 = "调大" if m2 else "调小"
                cot = (
                    f"复合双路微调，逐个核对极性：(1) {dv1}.{tk1['sym']} 标注={tk1['ax']}{p1}，意图={'+1' if w1 else '-1'} => {a1}至 {_fmt_num(nv1)}（原 {_fmt_num(iv1)}）；"
                    f"(2) {dv2}.{tk2['sym']} 标注={tk2['ax']}{p2}，意图={'+1' if w2 else '-1'} => {a2}至 {_fmt_num(nv2)}（原 {_fmt_num(iv2)}）。未涉及单块与兄弟旋钮原样不动。"
                )
                u_msg = f"当前 LV2 音色链：\n```dsl\n" + "\n".join(prev_lines) + f"\n```\n\n修改需求：{q_both}"
                comp = f"<think>\n{cot}\n</think>\n\n```dsl\n" + "\n".join(tgt_lines) + "\n```"
                rows.append({"catalog_id": cid, "messages": [{"role": "user", "content": u_msg}], "completion": comp, "source": "v142_cfr_compound_2way"})

    # 2) 6 Full-121 realistic_v142 Hammer catalogs with flipped polarities -> 180 rows
    tok_re = re.compile(r"([A-Za-z0-9_.\-]+)=([\-0-9.]+)\[([\-0-9.]+)\.\.([\-0-9.]+)\]([^\s;!(]+?)(↑|↓反)")
    knob_line_re = re.compile(r"^\[([^\]|]+)\|(?:M|S)\][^\n]*\n  ([^\n]+)$", re.M)
    ax_by_short = {s[0]: s for s in AXIS_SPECS}

    for ci in range(6):
        mode = "anon_full" if ci % 2 == 0 else "anon_dev"
        base_sys, _ = cat.sample_shuffled_catalog(rng, mode=mode, namespace="train", max_k=8, style="realistic_v142")
        cands = []
        for m in knob_line_re.finditer(base_sys):
            dev = m.group(1).strip()
            all_k = list(tok_re.finditer(m.group(2)))
            rng.shuffle(all_k)
            for km in all_k:
                ksym, dv_s, mn_s, mx_s, ax, pol = km.groups()
                if ax not in ax_by_short:
                    continue
                mn, mx = float(mn_s), float(mx_s)
                if mx - mn < 0.2:
                    continue
                sibs = [(sk.group(1), sk.group(2)) for sk in all_k if sk.group(1) != ksym][:2]
                cands.append((dev, ksym, km.group(0), mn, mx, ax, pol, sibs))
                break
        rng.shuffle(cands)
        picked = cands[:15]
        for flip_idx, suf in ((0, "A"), (1, "B")):
            cid = f"v142_cfr_full121_{ci:02d}_{suf}"
            sys_p = base_sys
            for idx, (dev, ksym, orig_tok, mn, mx, ax, orig_pol, sibs) in enumerate(picked):
                neg = ((idx + flip_idx) % 2 == 1)
                new_tok = (orig_tok[:-1] + "↓反" if orig_pol == "↑" else orig_tok) if neg else (orig_tok[:-2] + "↑" if orig_pol == "↓反" else orig_tok)
                sys_p = sys_p.replace(orig_tok, new_tok, 1)
            catalogs[cid] = sys_p
            for idx, (dev, ksym, orig_tok, mn, mx, ax, orig_pol, sibs) in enumerate(picked):
                neg = ((idx + flip_idx) % 2 == 1)
                want_up = rng.random() < 0.5
                move_up = (not want_up) if neg else want_up
                _, ax_zh, up_qs, dn_qs = ax_by_short[ax]
                q_core = rng.choice(up_qs if want_up else dn_qs)
                iv = round(mn + rng.uniform(0.35, 0.65) * (mx - mn), 2)
                step = rng.uniform(0.18, 0.30) * (mx - mn)
                nv = round(min(mx, iv + step) if move_up else max(mn, iv - step), 2)
                p_args = [f"{ksym}={_fmt_num(iv)}"] + [f"{s[0]}={s[1]}" for s in sibs]
                t_args = [f"{ksym}={_fmt_num(nv)}"] + [f"{s[0]}={s[1]}" for s in sibs]
                # Embed in a 3-block chain using 2 other devices from cands
                other_devs = [c[0] for c in cands[15:25] if c[0] != dev][:2]
                prev_dsl = "\n".join([f"{other_devs[0]}()", f"{dev}({', '.join(p_args)})", f"{other_devs[1]}()"])
                tgt_dsl = "\n".join([f"{other_devs[0]}()", f"{dev}({', '.join(t_args)})", f"{other_devs[1]}()"])
                pol_str = "↓反（反向）" if neg else "↑（正向）"
                act_str = "调大" if move_up else "调小"
                cot = (
                    f"核对目录卡片：{dev}.{ksym} 当前={_fmt_num(iv)}，标注={ax}{pol_str}。"
                    f"为响应「{q_core}」，将 {dev}.{ksym} 从 {_fmt_num(iv)} {act_str}至 {_fmt_num(nv)}；其余单块（{other_devs[0]}、{other_devs[1]}）与兄弟旋钮保持原样。"
                )
                u_msg = f"当前 LV2 音色链：\n```dsl\n{prev_dsl}\n```\n\n修改需求：只调 {dev} 的 {ksym}，{q_core}"
                comp = f"<think>\n{cot}\n</think>\n\n```dsl\n{tgt_dsl}\n```"
                rows.append({"catalog_id": cid, "messages": [{"role": "user", "content": u_msg}], "completion": comp, "source": "v142_cfr_full121"})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--n-manifold", type=int, default=480)
    ap.add_argument("--n-euclid", type=int, default=200)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    cat = DenseCatalogV13(CARD_DIR)
    jac_db = json.loads(OUT_JAC_PATH.read_text(encoding="utf-8"))
    jac_devices = jac_db["devices"]

    # Step 1: Build Perceptual-Jacobian LLM-as-User Multi-Turn Bank (+ Euclidean-Random verification!)
    jac_bank, comp_stats = _build_jacobian_bank(cat, jac_devices, rng, n_manifold=args.n_manifold, n_euclid=args.n_euclid)

    # Step 2: Assemble Clean Zero-Trie V14.2 Shared-Prefix SFT Refresh Pack
    OUT_SFT_DIR.mkdir(parents=True, exist_ok=True)
    catalogs: Dict[str, str] = {"cat_canonical": cat.canonical_system_prompt(max_k=8)}
    all_rows: List[Dict[str, Any]] = []

    valid_names = set(cat.by_name.keys())
    jac_bank = [ep for ep in jac_bank if _is_clean_guitarist_query(str(ep.get("user_query") or ""))]
    print(f"[SFT Build] Clean guitarist Jacobian episodes after meta-filter: {len(jac_bank)}", flush=True)
    # Load V13 Pure-Acoustic Tournament Winners
    s1_map = {r["pid"]: r for r in (json.loads(l) for l in (TOURN_DIR / "stage1_rendered.jsonl").open(encoding="utf-8") if l.strip())}
    st_winners = []
    for line in (TOURN_DIR / "stage2_tournament.jsonl").open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        s1 = s1_map.get(r["pid"])
        if not s1:
            continue
        warm = r.get("winner_arm")
        arm_d = (s1.get("arms") or {}).get(warm)
        if not arm_d or not arm_d.get("dsl"):
            continue
        b, _ = sp_dsl.extract_board_from_text("```dsl\n" + arm_d["dsl"] + "\n```", allow_json_fallback=False)
        if not _is_valid_board(b, valid_names):
            continue
        # Reject any dirty `Orbit_*` or `【查卡锚定】` remnants!
        think = str(arm_d.get("think") or "").strip()
        if "Orbit_" in think or "【查卡锚定】" in think:
            continue
        st_winners.append({
            "prompt": s1["prompt"],
            "think": think,
            "board": b,
            "dsl": sp_dsl.board_json_to_sp_dsl(b, omit_defaults=True),
            "has_ultracab": any(blk["plugin"] == "GxUltraCab" for blk in b["blocks"]),
        })
    rng.shuffle(st_winners)
    # Cap GxUltraCab <= 18%
    non_uc = [w for w in st_winners if not w["has_ultracab"]]
    uc = [w for w in st_winners if w["has_ultracab"]][: max(1, int(len(non_uc) * 0.20))]
    st_pool = non_uc + uc
    rng.shuffle(st_pool)
    print(f"[SFT Build] Loaded {len(st_pool)} clean Pure-Acoustic ST winners (GxUltraCab={len(uc)}/{len(st_pool)})", flush=True)

    # --- Block 1: 900 Diverse Realistic-Hammer (`realistic_v142`) ST rows with VARIABLE catalog length (64 / 96 / 121)! ---
    st_nonbrand = [w for w in st_pool if not prompt_mentions_real_brand(w["prompt"])]
    hammer_cats: List[Tuple[str, HammerAliasMap, Set[str]]] = []
    for hi in range(60):
        mode = "anon_full" if hi % 2 == 0 else "anon_dev"
        k_size = [64, 96, 121][hi % 3]
        cid = f"v142_ham_{hi:02d}_{mode}_k{k_size}"
        if k_size == 121:
            sp, hmap = cat.sample_shuffled_catalog(rng, mode=mode, namespace="train", max_k=8, style="realistic_v142")
            allowed = set(cat.canonical_names)
        else:
            sp, hmap, chosen = cat.sample_sub_catalog(rng, k_target=k_size, mode=mode, namespace="train", max_k=8, style="realistic_v142")
            allowed = set(chosen)
        catalogs[cid] = sp
        hammer_cats.append((cid, hmap, allowed))

    n_b1 = 0
    for idx, w in enumerate(st_nonbrand):
        if n_b1 >= 900:
            break
        plgs = set(_board_plugins(w["board"]))
        # Find a compatible catalog (prefer variable-size sub-catalogs when all board plugins fit!)
        cand_order = [hammer_cats[(idx + j) % len(hammer_cats)] for j in range(len(hammer_cats))]
        picked_cat = next((hc for hc in cand_order if plgs.issubset(hc[2])), None)
        if picked_cat is None:
            continue
        cid, hmap, _ = picked_cat
        aliased_cot = hmap.alias_cot_text(w["think"], involved_devs=list(plgs))
        aliased_dsl = hmap.alias_dsl_text(w["dsl"])
        # Ensure exact verbatim aliased names appear in CoT (zero arrow chains, natural prose!)
        a_names = [hmap.dev_to_alias[p] for p in _board_plugins(w["board"]) if p in hmap.dev_to_alias]
        if not all(an in aliased_cot for an in a_names):
            aliased_cot = f"结合声学卡片选定设备链（{'、'.join(a_names)}）。" + aliased_cot
        comp = f"<think>\n{aliased_cot}\n</think>\n\n```dsl\n{aliased_dsl}\n```"
        all_rows.append({
            "catalog_id": cid,
            "messages": [{"role": "user", "content": w["prompt"]}],
            "completion": comp,
            "source": "v142_hammer_st_realistic",
        })
        n_b1 += 1

    # --- Block 2: 760 Perceptual-Jacobian LLM-as-User MT rows (50% Canonical + 50% realistic_v142 Hammer) + surgical V8 MT Hammer ---
    n_b2_jac = 0
    for idx, ep in enumerate(jac_bank):
        use_ham = (idx % 2 == 1)
        prev_dsl = sp_dsl.board_json_to_sp_dsl(ep["prev_board"], omit_defaults=True)
        tgt_dsl = sp_dsl.board_json_to_sp_dsl(ep["target_board"], omit_defaults=True)
        if use_ham:
            # Pick a full-121 realistic_v142 catalog so every plugin is guaranteed present
            full_hcs = [hc for hc in hammer_cats if len(hc[2]) == 121]
            cid, hmap, _ = full_hcs[idx % len(full_hcs)]
            prev_dsl = hmap.alias_dsl_text(prev_dsl)
            tgt_dsl = hmap.alias_dsl_text(tgt_dsl)
        else:
            cid, hmap = "cat_canonical", None
        cot = _make_jacobian_cot(ep, cat.by_name, hmap)
        u_msg = f"当前 LV2 音色链：\n```dsl\n{prev_dsl}\n```\n\n修改需求：{ep['user_query']}"
        comp = f"<think>\n{cot}\n</think>\n\n```dsl\n{tgt_dsl}\n```"
        all_rows.append({
            "catalog_id": cid,
            "messages": [{"role": "user", "content": u_msg}],
            "completion": comp,
            "source": "v142_jacobian_llm_mt_" + ("ham" if use_ham else "canon"),
        })
        n_b2_jac += 1

    # Add 400 clean surgical compound/add/remove MT rows from V8 under realistic_v142 Hammer (prioritize compound_2way!)
    mt_v8 = [json.loads(l) for l in (V8_DIR / "train_multi_turn.jsonl").open(encoding="utf-8") if l.strip()]
    mt_v8_cmp = [r for r in mt_v8 if "compound" in str(r.get("edit_tier", "")).lower() or len(r.get("ops") or []) >= 2]
    mt_v8_oth = [r for r in mt_v8 if r not in mt_v8_cmp]
    rng.shuffle(mt_v8_cmp); rng.shuffle(mt_v8_oth)
    mt_v8_ordered = mt_v8_cmp[:260] + mt_v8_oth
    full_hcs = [hc for hc in hammer_cats if len(hc[2]) == 121]
    n_b2_v8 = 0
    for r in mt_v8_ordered:
        if n_b2_v8 >= 400:
            break
        pb, ub = r.get("prev_pedalboard_json"), r.get("updated_pedalboard_json")
        if not (_is_valid_board(pb, valid_names) and _is_valid_board(ub, valid_names)):
            continue
        fq = str(r.get("user_followup") or "").strip()
        if prompt_mentions_real_brand(fq):
            continue
        cid, hmap, _ = full_hcs[n_b2_v8 % len(full_hcs)]
        p_dsl = hmap.alias_dsl_text(sp_dsl.board_json_to_sp_dsl(pb, omit_defaults=True))
        u_dsl = hmap.alias_dsl_text(sp_dsl.board_json_to_sp_dsl(ub, omit_defaults=True))
        devs = list(set(_board_plugins(pb)) | set(_board_plugins(ub)))
        cot = hmap.alias_cot_text(str(r.get("target_delta_cot") or "").strip(), involved_devs=devs)
        if not cot or "Orbit_" in cot:
            continue
        u_msg = f"当前 LV2 音色链：\n```dsl\n{p_dsl}\n```\n\n修改需求：{fq}"
        comp = f"<think>\n{cot}\n</think>\n\n```dsl\n{u_dsl}\n```"
        all_rows.append({
            "catalog_id": cid,
            "messages": [{"role": "user", "content": u_msg}],
            "completion": comp,
            "source": "v142_v8_mt_hammer_realistic",
        })
        n_b2_v8 += 1

    # --- Block 3: 564 Mixed-Sibling Quote-Before-Compute Polarity (`↑`/`↓反`) with `realistic_v142` names ---
    cfr_rows = _build_mixed_sibling_cfr_v142(rng, cat, catalogs)
    all_rows.extend(cfr_rows)

    # --- Block 4: 520 Canonical Clean-121 Anchor (300 ST + 220 MT) ---
    n_b4_st = 0
    for w in st_pool[:300]:
        comp = f"<think>\n{w['think']}\n</think>\n\n```dsl\n{w['dsl']}\n```"
        all_rows.append({
            "catalog_id": "cat_canonical",
            "messages": [{"role": "user", "content": w["prompt"]}],
            "completion": comp,
            "source": "v142_canon_st_anchor",
        })
        n_b4_st += 1

    n_b4_mt = 0
    for r in mt_v8[400:]:
        if n_b4_mt >= 220:
            break
        pb, ub = r.get("prev_pedalboard_json"), r.get("updated_pedalboard_json")
        if not (_is_valid_board(pb, valid_names) and _is_valid_board(ub, valid_names)):
            continue
        cot = str(r.get("target_delta_cot") or "").strip()
        if not cot:
            continue
        u_msg = f"当前 LV2 音色链：\n```dsl\n{sp_dsl.board_json_to_sp_dsl(pb, omit_defaults=True)}\n```\n\n修改需求：{str(r.get('user_followup') or '').strip()}"
        comp = f"<think>\n{cot}\n</think>\n\n```dsl\n{sp_dsl.board_json_to_sp_dsl(ub, omit_defaults=True)}\n```"
        all_rows.append({
            "catalog_id": "cat_canonical",
            "messages": [{"role": "user", "content": u_msg}],
            "completion": comp,
            "source": "v142_canon_mt_anchor",
        })
        n_b4_mt += 1

    # Final sanity check: ZERO `Orbit_` leakage anywhere!
    for r in all_rows:
        assert "Orbit_" not in r["completion"], f"Orbit_ leaked in {r['source']}!"
    for cid, sp in catalogs.items():
        assert "Orbit_" not in sp, f"Orbit_ leaked in catalog {cid}!"

    rng.shuffle(all_rows)
    n_val = max(60, int(len(all_rows) * 0.03))
    val_rows, train_rows = all_rows[:n_val], all_rows[n_val:]

    catalogs_wrapped = {cid: {"system_prompt": sp} for cid, sp in catalogs.items()}
    (OUT_SFT_DIR / "catalogs.json").write_text(json.dumps(catalogs_wrapped, ensure_ascii=False), encoding="utf-8")
    (OUT_SFT_DIR / "train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    (OUT_SFT_DIR / "val.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n", encoding="utf-8")

    src_cnt = Counter(r["source"] for r in all_rows)
    print(f"\n[DONE V14.2 SFT Pack] {len(train_rows)} train + {len(val_rows)} val rows across {len(catalogs)} catalogs in {time.time()-t0:.1f}s -> {OUT_SFT_DIR}", flush=True)
    print("  Source breakdown:", dict(src_cnt), flush=True)


if __name__ == "__main__":
    main()
