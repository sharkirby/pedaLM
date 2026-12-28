#!/usr/bin/env python3
"""
Stratified 20-Sample Multi-Turn Zero-Shot Closed-Loop Benchmark for `gpt-6.3-astra`
with Calibrated LV2 Rendering (Active-RMS -26.0 dBFS + -18.0 dBFS) and `larger_clap_music_and_speech`.

Compares Astra 6.3 (R0 draft & Final up to 4 rounds) directly against PedaLM checkpoints
(`v7_5_grpo_b`, `v8_sft`, `v8_grpo`, `v8_1_grpo`) on the EXACT SAME 20 stratified MT test rows!
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "lv2_env", ROOT / "scripts"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_level_calib as calib  # type: ignore
import lv2_engine_linux as eng  # type: ignore
import lv2_rl_env as env  # type: ignore
import sp_dsl  # type: ignore
from eval_astra_zeroshot_baseline import (  # type: ignore
    ASTRA_MODEL,
    CONN_PATH,
    _fmt_num,
    call_astra_multimodal,
    encode_mp3,
    format_gt_free_meters,
    make_ab_strip_mp3,
    make_system_prompt,
)

CLAP_MODEL_DIR = "/data/local/models/larger_clap_music_and_speech"
CANON_PATH = ROOT / "lv2_env/canonical_aliases.json"
LV2_LOCK = threading.Lock()


def build_clean121_catalog_text() -> str:
    """Clean-121 canonical plugin catalog with exact port symbols, bounds, and defaults."""
    reg = json.loads(CANON_PATH.read_text(encoding="utf-8"))
    core_knobs = {k: set(v) for k, v in (reg.get("core_knobs") or {}).items()}
    host = eng.LV2LinuxEngine(force_rebuild=False)
    lines: List[str] = ["## Available Clean-121 MOD Desktop LV2 Plugins (Use EXACT canonical names & port symbols)"]
    for nm in sorted(reg["active_canonical_vocab"]):
        try:
            meta = host.resolve(nm)
        except Exception:
            continue
        fixed = set((meta.get("fixed_params") or {}).keys())
        allowed = core_knobs.get(nm)
        p_chunks = []
        for p in meta.get("ports", []):
            if p.get("kind") != eng.PORT_CTRL_IN:
                continue
            sym = p["symbol"]
            if sym in fixed or sym == "BYPASS":
                continue
            if allowed is not None and sym not in allowed:
                continue
            p_chunks.append(f"{sym}({_fmt_num(p.get('min'))}..{_fmt_num(p.get('max'))},def={_fmt_num(p.get('default'))})")
        lines.append(f"- {nm}: {', '.join(p_chunks) if p_chunks else '(no tunable params)'}")
    return "\n".join(lines)


def select_stratified_mt20(test_mt_path: Path) -> List[Dict[str, Any]]:
    """Deterministically selects 20 stratified MT test rows covering ALL 7 edit tiers & guitar/bass."""
    rows = [json.loads(l) for l in test_mt_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    quotas = {
        "tier1_param": 3,
        "tier1_fine_param": 3,
        "tier2_slot_swap": 3,
        "tier3_add_remove": 3,
        "tier4_compound_2way": 3,
        "tier4_compound_3way": 3,
        "tier5_compound_struct_param": 2,
    }
    by_tier: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_tier[r.get("edit_tier", "other")].append(r)
    for t in by_tier:
        by_tier[t].sort(key=lambda x: x["pair_id"])

    selected: List[Dict[str, Any]] = []
    used_src = set()
    for tier, q in quotas.items():
        cands = by_tier.get(tier, [])
        # Spread across both guitar and bass if available
        bass_c = [r for r in cands if "bass" in (r.get("instrument_family") or "").lower()]
        gtr_c = [r for r in cands if "bass" not in (r.get("instrument_family") or "").lower()]
        picked_t: List[Dict[str, Any]] = []
        # Pick 1 bass if available, rest guitar, preferring distinct source boards
        for pool in ([bass_c[:1]] if bass_c else []) + [gtr_c, bass_c[1:]]:
            for r in pool:
                if len(picked_t) >= q:
                    break
                bid = r.get("source_board_id", r["pair_id"])
                if bid in used_src and len(cands) > q:
                    continue
                used_src.add(bid)
                picked_t.append(r)
        for r in cands:
            if len(picked_t) >= q:
                break
            if r not in picked_t:
                picked_t.append(r)
        selected.extend(picked_t[:q])
    return selected[:20]


def _render_cal(board: Optional[Dict[str, Any]], di_key: str) -> Dict[str, Any]:
    with LV2_LOCK:
        if board is None:
            return {"ok": False, "valid_score": 0.0, "reason": "parse_failed", "audio": None, "metrics": None}
        return calib.validate_and_render_calibrated(board, di_key=di_key, input_trim_db=0.0)


def _eval_vs_gt_cal(res: Dict[str, Any], board: Optional[Dict[str, Any]], raw: Dict[str, Any], gt_res: Dict[str, Any], prev_res: Dict[str, Any]) -> Dict[str, Any]:
    if not res.get("ok") or board is None:
        return {"lv2_ok": False, "reason": res.get("reason", "fail")}
    sr, act_sec = res["sr"], res["act_sec"]
    d_cand = env.composite_sound_matching_distance(res["audio"], res["metrics"], gt_res["audio"], gt_res["metrics"], sr=sr, act_sec=act_sec)
    d_prev = env.composite_sound_matching_distance(prev_res["audio"], prev_res["metrics"], gt_res["audio"], gt_res["metrics"], sr=sr, act_sec=act_sec)
    da, dt = eng.split_active_tail_mr_stft(res["audio"], prev_res["audio"], sr, act_sec)
    dir_s, _ = env.verify_text_edit_direction(raw["user_followup"], prev_res["metrics"], res["metrics"], da, dt)

    prev_b = raw["prev_pedalboard_json"]["blocks"]
    gt_map = {b["plugin"]: b.get("params", {}) for b in raw["updated_pedalboard_json"]["blocks"]}
    exp_pres = [b["plugin"] for b in prev_b if b["plugin"] in gt_map and gt_map[b["plugin"]] == b.get("params", {})]
    pres = float(env.minimal_edit_preservation_score(prev_b, board["blocks"], exp_pres))
    return {
        "lv2_ok": True,
        "phi": round(float(d_cand["phi"]), 4),
        "phi_prev": round(float(d_prev["phi"]), 4),
        "closer_to_gt": bool(d_cand["phi"] < d_prev["phi"]),
        "direction_score": round(float(dir_s), 4),
        "preservation_pct": round(pres * 100.0, 2),
    }


def run_one_mt_astra(
    raw: Dict[str, Any],
    conn: Dict[str, Any],
    system_prompt: str,
    audio_dir: Path,
    strip_dir: Path,
    max_rounds: int = 4,
) -> Dict[str, Any]:
    sid = raw["pair_id"]
    di_key = calib.select_di_key(raw.get("instrument_family", "electric guitar"), raw.get("style_bucket", ""))
    prev_board = raw["prev_pedalboard_json"]
    gt_board = raw["updated_pedalboard_json"]
    prev_res = _render_cal(prev_board, di_key)
    gt_res = _render_cal(gt_board, di_key)
    sr = prev_res["sr"]
    prev_dsl = raw.get("prev_sp_dsl") or sp_dsl.board_json_to_sp_dsl(prev_board)
    inst_label = "Electric Bass" if "bass" in (raw.get("instrument_family") or "").lower() else "Electric Guitar"
    prompt_txt = raw["user_followup"].strip()

    # Save calibrated loudness-aligned (-18 dBFS) prev & gt wavs for exact CLAP scoring
    anchor_lr = prev_res["audio"]
    t0 = time.time()

    rounds_log: List[Dict[str, Any]] = []
    history_summaries: List[str] = []
    total_api_calls = 0
    cur_dsl = prev_dsl
    cur_res = prev_res
    cur_board = prev_board

    for r_idx in range(max_rounds):
        strip_mp3 = strip_dir / f"{sid}_in_r{r_idx}.mp3"
        if r_idx == 0:
            make_ab_strip_mp3(anchor_lr, None, sr, strip_mp3)
            prev_meters = format_gt_free_meters(prev_res["metrics"], prev_res["audio"], prev_res["valid_score"])
            user_msg = (
                f"## Task: Multi-Turn Tone Editing (Round 0 — Initial Edit)\n"
                f"- Instrument: {inst_label}\n"
                f"- Attached Audio: Current BEFORE tone rendered by the initial pedalboard.\n"
                f"- Current BEFORE Pedalboard (SP-DSL):\n```dsl\n{prev_dsl}\n```\n"
                f"- BEFORE Studio Meters: {prev_meters}\n"
                f"- Musician's Edit Request: {prompt_txt}\n\n"
                f"Listen closely to the BEFORE audio, keep untouched blocks stable where appropriate, "
                f"and output your Round 0 edited SP-DSL chain using ONLY Clean-121 canonical plugin names. "
                f"Set `\"satisfied\": false` so you can verify by ear in Round 1."
            )
        else:
            if cur_res and cur_res.get("ok"):
                make_ab_strip_mp3(anchor_lr, cur_res["audio"], sr, strip_mp3)
                meters_str = format_gt_free_meters(cur_res["metrics"], cur_res["audio"], cur_res["valid_score"])
                audio_desc = (
                    f"Two loudness-matched clips separated by 0.45s silence:\n"
                    f"  - Segment 1 (0.0s–4.0s): BEFORE tone (initial pedalboard)\n"
                    f"  - Segment 2 (4.45s–8.45s): YOUR Round {r_idx-1} rendered tone"
                )
            else:
                make_ab_strip_mp3(anchor_lr, None, sr, strip_mp3)
                meters_str = f"RENDER FAILED: {cur_res.get('reason') if cur_res else 'unknown'}"
                audio_desc = "Only the BEFORE clip (your previous chain failed LV2 rendering)."

            user_msg = (
                f"## Closed-Loop Audio-Feedback Tuning (Round {r_idx} of {max_rounds - 1})\n"
                f"- Task: Multi-Turn Editing ({inst_label})\n"
                f"- Musician's Request: {prompt_txt}\n"
                f"- Initial BEFORE Pedalboard:\n```dsl\n{prev_dsl}\n```\n"
                f"- Attached Audio: {audio_desc}\n"
                f"- Current Round {r_idx-1} Pedalboard (SP-DSL):\n```dsl\n{cur_dsl}\n```\n"
                f"- Current Round {r_idx-1} Objective Studio Meters: {meters_str}\n\n"
                f"## Previous Rounds History\n" + "\n".join(history_summaries) + "\n\n"
                f"Listen carefully to Segment 2 vs Segment 1 and the musician's request. "
                f"If Segment 2 ALREADY nails the request cleanly while preserving untouched blocks, set `\"satisfied\": true` and repeat the current DSL. "
                f"Otherwise set `\"satisfied\": false` and output an improved SP-DSL chain."
            )

        cand_dsl = ""
        board = None
        res: Dict[str, Any] = {"ok": False, "reason": "init"}
        parsed: Dict[str, Any] = {}
        satisfied = False
        api_elapsed = 0.0

        for sub_try in range(2):
            p_use = user_msg
            if sub_try == 1:
                p_use += (
                    f"\n\n## COMPILER / DSP ERROR\nPrevious DSL failed with `{res.get('reason')}`:\n"
                    f"```dsl\n{cand_dsl}\n```\nFix immediately using exact Clean-121 canonical names and valid bounds."
                )
            resp = call_astra_multimodal(
                conn, system_prompt=system_prompt, user_text=p_use, mp3_path=strip_mp3,
                cache_key=f"astra_mt20_{sid}_r{r_idx}_t{sub_try}",
            )
            total_api_calls += 1
            api_elapsed += resp["elapsed_s"]
            parsed = resp.get("parsed") or {}
            cand_dsl = str(parsed.get("dsl") or "").strip()
            satisfied = bool(parsed.get("satisfied", False)) and (r_idx >= 1)
            if satisfied and (not cand_dsl or cand_dsl == cur_dsl) and cur_res and cur_res.get("ok"):
                board, res, cand_dsl = cur_board, cur_res, cur_dsl
                break
            b_tmp, err = sp_dsl.parse_sp_dsl(sp_dsl.extract_sp_dsl_code(cand_dsl) or cand_dsl)
            if b_tmp is None:
                res = {"ok": False, "reason": f"parse:{err}"}
                continue
            board = b_tmp
            res = _render_cal(board, di_key)
            if res.get("ok"):
                break

        ev = _eval_vs_gt_cal(res, board, raw, gt_res, prev_res)
        rounds_log.append({
            "round": r_idx,
            "satisfied": satisfied,
            "api_elapsed_s": round(api_elapsed, 2),
            "dsl": cand_dsl,
            "diagnosis": str(parsed.get("audio_diagnosis") or "")[:240],
            "eval": ev,
        })
        history_summaries.append(f"- Round {r_idx}: ok={ev.get('lv2_ok')}, diag={str(parsed.get('audio_diagnosis') or '')[:120]}")
        if res.get("ok") and board is not None:
            cur_dsl, cur_res, cur_board = cand_dsl, res, board
        if satisfied:
            break

    return {
        "pair_id": sid,
        "edit_tier": raw.get("edit_tier", ""),
        "style_bucket": raw.get("style_bucket", ""),
        "instrument_family": raw.get("instrument_family", ""),
        "di_key": di_key,
        "n_rounds": len(rounds_log),
        "total_api_calls": total_api_calls,
        "total_elapsed_s": round(time.time() - t0, 2),
        "round0": rounds_log[0],
        "final": rounds_log[-1],
        "rounds": rounds_log,
    }


def score_clap_mt20(
    selected: List[Dict[str, Any]],
    astra_records: Dict[str, Dict[str, Any]],
    pedalm_preds_paths: Dict[str, Path],
    device: str = "cuda:1",
) -> Dict[str, Any]:
    """Scores exact same 20 MT samples with larger_clap_music_and_speech (-26/-18 dBFS calibrated)."""
    from transformers import ClapModel, ClapProcessor

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    proc = ClapProcessor.from_pretrained(CLAP_MODEL_DIR)
    clap = ClapModel.from_pretrained(CLAP_MODEL_DIR).to(dev).eval()

    def _to_mono_aligned(audio_lr: np.ndarray, sr: int, act_sec: float) -> np.ndarray:
        return calib.loudness_norm_body_mono(audio_lr, sr=sr, act_sec=act_sec, target_rms_db=-18.0)

    @torch.no_grad()
    def _embed_batch(wavs: List[np.ndarray]) -> np.ndarray:
        if not wavs:
            return np.zeros((0, 512), dtype=np.float32)
        embs = []
        for i in range(0, len(wavs), 16):
            inp = proc(audio=wavs[i : i + 16], sampling_rate=48000, return_tensors="pt", padding=True).to(dev)
            out = clap.get_audio_features(**inp)
            if not isinstance(out, torch.Tensor):
                out = out.pooler_output
            out = torch.nn.functional.normalize(out.float(), dim=-1)
            embs.append(out.cpu().numpy())
        return np.concatenate(embs, axis=0)

    # Pre-render prev & gt calibrated clips for all 20 samples
    ref_map: Dict[str, Tuple[np.ndarray, np.ndarray, str, Dict[str, Any], Dict[str, Any]]] = {}
    prev_wavs, gt_wavs, sids = [], [], []
    for raw in selected:
        sid = raw["pair_id"]
        dk = calib.select_di_key(raw.get("instrument_family", "electric guitar"), raw.get("style_bucket", ""))
        rp = calib.validate_and_render_calibrated(raw["prev_pedalboard_json"], di_key=dk, input_trim_db=0.0)
        rg = calib.validate_and_render_calibrated(raw["updated_pedalboard_json"], di_key=dk, input_trim_db=0.0)
        pw = _to_mono_aligned(rp["audio"], rp["sr"], rp["act_sec"])
        gw = _to_mono_aligned(rg["audio"], rg["sr"], rg["act_sec"])
        ref_map[sid] = (pw, gw, dk, rp, rg)
        prev_wavs.append(pw)
        gt_wavs.append(gw)
        sids.append(sid)

    e_prev = _embed_batch(prev_wavs)
    e_gt = _embed_batch(gt_wavs)
    prev_sim = {sid: float(np.dot(e_prev[i], e_gt[i])) for i, sid in enumerate(sids)}
    gt_emb_map = {sid: e_gt[i] for i, sid in enumerate(sids)}

    def _score_dsl_map(label: str, dsl_by_id: Dict[str, str], lat_s: Optional[float] = None) -> Dict[str, Any]:
        ok_sids, cand_wavs = [], []
        phis, closer_phi, dirs, press = [], [], [], []
        for raw in selected:
            sid = raw["pair_id"]
            dsl_txt = dsl_by_id.get(sid, "")
            b, _ = sp_dsl.extract_board_from_text(dsl_txt, allow_json_fallback=True)
            if b is None:
                b, _ = sp_dsl.parse_sp_dsl(dsl_txt)
            if b is None or not b.get("blocks"):
                continue
            _, _, dk, rp, rg = ref_map[sid]
            rc = calib.validate_and_render_calibrated(b, di_key=dk, input_trim_db=0.0)
            if not rc["ok"]:
                continue
            ev = _eval_vs_gt_cal(rc, b, raw, rg, rp)
            phis.append(ev["phi"])
            closer_phi.append(1.0 if ev["closer_to_gt"] else 0.0)
            dirs.append(ev["direction_score"])
            press.append(ev["preservation_pct"])
            ok_sids.append(sid)
            cand_wavs.append(_to_mono_aligned(rc["audio"], rc["sr"], rc["act_sec"]))

        e_cand = _embed_batch(cand_wavs)
        clap_sims, clap_closer = [], []
        for i, sid in enumerate(ok_sids):
            sim = float(np.dot(e_cand[i], gt_emb_map[sid]))
            clap_sims.append(sim)
            clap_closer.append(1.0 if sim > prev_sim[sid] else 0.0)

        return {
            "label": label,
            "n": len(selected),
            "lv2_ok_pct": round(len(ok_sids) / len(selected) * 100.0, 2),
            "mean_phi": round(float(np.mean(phis)), 4) if phis else None,
            "closer_to_gt_pct": round(float(np.mean(closer_phi)) * 100.0, 2) if closer_phi else 0.0,
            "mean_clap": round(float(np.mean(clap_sims)), 4) if clap_sims else None,
            "clap_closer_pct": round(float(np.mean(clap_closer)) * 100.0, 2) if clap_closer else 0.0,
            "phys_dir": round(float(np.mean(dirs)), 4) if dirs else None,
            "untouched_pres_pct": round(float(np.mean(press)), 2) if press else None,
            "avg_latency_s": lat_s,
        }

    table: Dict[str, Any] = {}
    # 1. Astra 6.3 R0 and Final
    r0_dsl = {sid: rec["round0"]["dsl"] for sid, rec in astra_records.items()}
    fin_dsl = {sid: rec["final"]["dsl"] for sid, rec in astra_records.items()}
    r0_lat = round(float(np.mean([rec["round0"]["api_elapsed_s"] for rec in astra_records.values()])), 1)
    fin_lat = round(float(np.mean([rec["total_elapsed_s"] for rec in astra_records.values()])), 1)
    table["astra_6_3_r0"] = _score_dsl_map("Astra 6.3 Zero-Shot (R0)", r0_dsl, lat_s=r0_lat)
    table["astra_6_3_final"] = _score_dsl_map("Astra 6.3 Closed-Loop (<=4R)", fin_dsl, lat_s=fin_lat)

    # 2. PedaLM models on the EXACT SAME 20 MT samples!
    sid_set = set(sids)
    for tag, ppath in pedalm_preds_paths.items():
        if not ppath.exists():
            continue
        m_dsl = {}
        for l in ppath.open(encoding="utf-8"):
            if not l.strip():
                continue
            r = json.loads(l)
            rid = r.get("id") or r.get("pair_id")
            if rid in sid_set:
                m_dsl[rid] = r.get("raw_output") or r.get("dsl") or ""
        if m_dsl:
            table[tag] = _score_dsl_map(tag, m_dsl, lat_s=0.6)

    return table


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-mt", default=str(ROOT / "dataset/v8_multiturn_sp_dsl/test_multi_turn.jsonl"))
    ap.add_argument("--out-dir", default=str(ROOT / "checkpoints/eval_astra_mt20_clap"))
    ap.add_argument("--max-rounds", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--clap-device", default="cuda:1")
    ap.add_argument("--rescore-only", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    audio_dir = out_dir / "audio"
    strip_dir = out_dir / "strips"
    audio_dir.mkdir(parents=True, exist_ok=True)
    strip_dir.mkdir(parents=True, exist_ok=True)

    selected = select_stratified_mt20(Path(args.test_mt))
    (out_dir / "mt20_ids.json").write_text(
        json.dumps([{"pair_id": r["pair_id"], "tier": r.get("edit_tier"), "style": r.get("style_bucket"), "inst": r.get("instrument_family")} for r in selected], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[Astra MT-20] Selected {len(selected)} stratified MT test samples: {Counter(r.get('edit_tier') for r in selected)}", flush=True)

    ckpt_path = out_dir / "astra_mt20_ckpt.jsonl"
    done: Dict[str, Dict[str, Any]] = {}
    if ckpt_path.exists():
        for l in ckpt_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                try:
                    o = json.loads(l)
                    done[o["pair_id"]] = o
                except Exception:
                    pass

    if not args.rescore_only:
        conn = json.loads(CONN_PATH.read_text(encoding="utf-8"))
        sys_prompt = make_system_prompt(build_clean121_catalog_text())
        pending = [r for r in selected if r["pair_id"] not in done]
        print(f"[Astra MT-20] Done={len(done)}, Pending={len(pending)}, max_rounds={args.max_rounds}, workers={args.workers}", flush=True)
        wlock = threading.Lock()
        if pending:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = {pool.submit(run_one_mt_astra, r, conn, sys_prompt, audio_dir, strip_dir, args.max_rounds): r["pair_id"] for r in pending}
                for fut in as_completed(futs):
                    sid = futs[fut]
                    try:
                        rec = fut.result()
                        with wlock:
                            done[sid] = rec
                            with ckpt_path.open("a", encoding="utf-8") as fh:
                                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        print(
                            f"  [{len(done)}/20] {sid} ({rec['edit_tier']}) | R={rec['n_rounds']} ({rec['total_elapsed_s']}s) "
                            f"| R0_phi={rec['round0']['eval'].get('phi')} -> Fin_phi={rec['final']['eval'].get('phi')} "
                            f"| closer={rec['final']['eval'].get('closer_to_gt')}",
                            flush=True,
                        )
                    except Exception as e:
                        print(f"  [ERROR] {sid}: {e}", flush=True)
                        traceback.print_exc()

    eval_dir = ROOT / "checkpoints/eval_v7_5_ab_compare"
    pedalm_preds = {
        "v7_5_grpo_b": eval_dir / "v7_5_grpo_b_preds.jsonl",
        "v8_sft":      eval_dir / "v8_sft_preds.jsonl",
        "v8_grpo":     eval_dir / "v8_grpo_preds.jsonl",
        "v8_1_grpo":   eval_dir / "v8_1_grpo_preds.jsonl",
    }
    table = score_clap_mt20(selected, done, pedalm_preds, device=args.clap_device)
    (out_dir / "astra_mt20_clap_summary.json").write_text(json.dumps(table, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Stratified 20-Sample Multi-Turn Benchmark: Astra 6.3 Closed-Loop vs PedaLM (Active-RMS -26/-18 dBFS + larger_clap_music_and_speech)",
        "",
        "| Model | LV2 QC | Mean Phi ↓ | Phi Closer ↑ | **Mean CLAP ↑** | **CLAP Closer ↑** | Phys Dir ↑ | Untouched Pres ↑ | Latency (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k, m in table.items():
        lines.append(
            f"| `{k}` | {m['lv2_ok_pct']}% | {m['mean_phi']} | {m['closer_to_gt_pct']}% | "
            f"**{m['mean_clap']}** | **{m['clap_closer_pct']}%** | {m['phys_dir']} | {m['untouched_pres_pct']}% | {m['avg_latency_s']} |"
        )
    md = "\n".join(lines) + "\n"
    (out_dir / "astra_mt20_clap_table.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
