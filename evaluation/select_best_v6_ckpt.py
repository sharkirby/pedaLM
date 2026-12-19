#!/usr/bin/env python3
"""
Input-Level-Calibrated Per-Epoch Checkpoint Selection for V6 Qwen3-0.6B SFT.

Uses Active-RMS -26.0 dBFS calibrated DI + -18.0 dBFS body loudness matching
(matching eval_clap_input_level_ablation.py & web_demo/server.py) to eliminate
input-gain confounding on both CLAP and LV2 metrics.

Evaluates all epoch checkpoints on a deterministic stratified val subset (ZERO test leakage!):
  - 10 Single-Turn (all 7 style buckets & L1..L4)
  - 10 Multi-Turn (tier1_fine_param, tier4_compound_2way/3way, tier5_compound_struct_param, tier2/3)

Metrics per checkpoint:
  - Single-Turn: cal0 LV2 Composite Phi, cal0 CLAP, Input-Trim-Aligned CLAP (TRIM_GRID_DB),
                 Plugin Set F1, Sequence Similarity, Normalized Param L1
  - Multi-Turn : cal0 LV2 Closer-to-GT%, cal0 CLAP & CLAP Closer%, Physical Direction,
                 Untouched Preservation%, Plugin F1, Param L1
"""

import argparse
import difflib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/data/local/guitar_oia_train")
sys.path.insert(0, str(ROOT / "lv2_env"))
sys.path.insert(0, str(ROOT / "scripts"))

import sp_dsl
import lv2_rl_env as env
import audio_level_calib as calib
from pack_sft_dataset import SYSTEM_PROMPT_SP

PORT_INDEX = json.loads((ROOT / "lv2_env/lv2_port_index_linux.json").read_text(encoding="utf-8"))
PLUGIN_RANGES: Dict[str, Dict[str, Tuple[float, float, float]]] = {}
for _u, _m in PORT_INDEX.items():
    if isinstance(_m, dict) and _m.get("name"):
        pm = {}
        for _p in _m.get("controls", _m.get("ports", [])):
            if "symbol" in _p and "min" in _p and "max" in _p:
                pm[_p["symbol"]] = (float(_p["min"]), float(_p["max"]), float(_p.get("default", 0.0)))
        PLUGIN_RANGES[_m["name"]] = pm


def select_stratified_val_subset(raw_dir: Path, n_st: int = 10, n_mt: int = 10) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    st_rows = [json.loads(l) for l in (raw_dir / "val_single_turn.jsonl").open(encoding="utf-8") if l.strip()]
    mt_rows = [json.loads(l) for l in (raw_dir / "val_multi_turn.jsonl").open(encoding="utf-8") if l.strip()]

    st_bucket_quota = {
        "guitar_clean": 2,
        "guitar_overdrive_rock": 2,
        "guitar_high_gain": 2,
        "guitar_ambient_mod": 1,
        "guitar_fuzz": 1,
        "bass_clean": 1,
        "bass_grit_fx": 1,
    }
    st_sorted = sorted(st_rows, key=lambda r: r["sample_id"])
    sel_st: List[Dict[str, Any]] = []
    used_boards = set()
    bc = Counter()
    gc = Counter()
    for pass_i in range(3):
        for r in st_sorted:
            if len(sel_st) >= n_st:
                break
            b = r["style_bucket"]
            g = r["granularity"]
            bid = r["board_id"]
            if bid in used_boards:
                continue
            if bc[b] >= st_bucket_quota.get(b, 1) and pass_i < 2:
                continue
            if pass_i == 0 and gc[g] >= (3 if g in ("L2_shuffled_colloquial", "L3_detailed") else 2):
                continue
            sel_st.append(r)
            used_boards.add(bid)
            bc[b] += 1
            gc[g] += 1

    mt_tier_quota = {
        "tier1_fine_param": 2,
        "tier4_compound_2way": 3,
        "tier4_compound_3way": 1,
        "tier5_compound_struct_param": 2,
        "tier2_slot_swap": 1,
        "tier3_add_remove": 1,
    }
    mt_sorted = sorted(mt_rows, key=lambda r: r["pair_id"])
    sel_mt: List[Dict[str, Any]] = []
    tc = Counter()
    for pass_i in range(3):
        for r in mt_sorted:
            if len(sel_mt) >= n_mt:
                break
            if any(x["pair_id"] == r["pair_id"] for x in sel_mt):
                continue
            t = r.get("edit_tier", "")
            if tc[t] >= mt_tier_quota.get(t, 1) and pass_i < 2:
                continue
            sel_mt.append(r)
            tc[t] += 1

    return sel_st, sel_mt


def compute_text_struct_metrics(pred_board: Optional[Dict[str, Any]], gt_board: Dict[str, Any]) -> Dict[str, float]:
    gt_blocks = gt_board.get("blocks", [])
    if pred_board is None:
        return {"plugin_f1": 0.0, "seq_sim": 0.0, "param_l1": 1.0}
    pr_blocks = pred_board.get("blocks", [])
    gt_names = [b["plugin"] for b in gt_blocks]
    pr_names = [b["plugin"] for b in pr_blocks]

    cg, cp = Counter(gt_names), Counter(pr_names)
    inter = sum((cg & cp).values())
    prec = inter / max(len(pr_names), 1)
    rec = inter / max(len(gt_names), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    seq_sim = difflib.SequenceMatcher(None, gt_names, pr_names).ratio()

    gt_map = {b["plugin"]: b.get("params", {}) for b in gt_blocks}
    pr_map = {b["plugin"]: b.get("params", {}) for b in pr_blocks}
    dists = []
    for pn, gp in gt_map.items():
        if pn not in pr_map:
            dists.append(0.5)
            continue
        pp = pr_map[pn]
        ranges = PLUGIN_RANGES.get(pn, {})
        p_errs = []
        for sym, (lo, hi, default_v) in ranges.items():
            if sym not in gp and sym not in pp:
                continue
            gv = float(gp.get(sym, default_v))
            pv = float(pp.get(sym, default_v))
            span = max(hi - lo, 1e-6)
            p_errs.append(min(1.0, abs(gv - pv) / span))
        dists.append(float(np.mean(p_errs)) if p_errs else 0.0)
    param_l1 = float(np.mean(dists)) if dists else 0.0
    return {"plugin_f1": round(f1, 4), "seq_sim": round(seq_sim, 4), "param_l1": round(param_l1, 4)}


class ClapScorer:
    def __init__(self, device: str = "cuda:1"):
        from transformers import ClapModel, ClapProcessor
        local_clap = "/data/local/models/larger_clap_music_and_speech"
        model_id = local_clap if Path(local_clap).exists() else "laion/larger_clap_music_and_speech"
        self.device = device
        self.processor = ClapProcessor.from_pretrained(model_id)
        self.model = ClapModel.from_pretrained(model_id).to(device).eval()

    @torch.no_grad()
    def embed_batch(self, audio_lrs: List[np.ndarray], sr: int = 48000, act_sec: float = 3.0) -> np.ndarray:
        monos = [calib.loudness_norm_body_mono(a, sr=sr, act_sec=act_sec) for a in audio_lrs]
        inp = self.processor(audio=monos, sampling_rate=sr, return_tensors="pt", padding=True)
        inp = {k: v.to(self.device) for k, v in inp.items()}
        out = self.model.get_audio_features(**inp)
        emb = out.pooler_output if hasattr(out, "pooler_output") else out
        emb = emb / (emb.norm(dim=-1, keepdim=True) + 1e-9)
        return emb.detach().cpu().numpy()

    def embed_audio(self, audio_lr: np.ndarray, sr: int = 48000, act_sec: float = 3.0) -> np.ndarray:
        return self.embed_batch([audio_lr], sr=sr, act_sec=act_sec)[0]

    def sim(self, e1: np.ndarray, e2: np.ndarray) -> float:
        return float(np.dot(e1, e2))


def build_sys_prompt(no_cot: bool) -> str:
    if not no_cot:
        return SYSTEM_PROMPT_SP
    return SYSTEM_PROMPT_SP.replace(
        "先在 <think>...</think> 内用自然简洁的第一人称音色师思路分析听感目标、信号流分工与关键旋钮权衡，随后输出严格合法的 Line DSL 代码块（```dsl ... ```，不含 LV2 URI）。",
        "直接输出严格合法的 Line DSL 代码块（```dsl ... ```，不含 LV2 URI），不需要输出思考过程。",
    )


def generate_batch(model, tokenizer, prompts: List[List[Dict[str, str]]], no_cot: bool, batch_size: int = 10, max_new_tokens: int = 768) -> List[str]:
    outs = []
    tokenizer.padding_side = "left"
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i : i + batch_size]
        texts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in chunk]
        enc = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=320 if no_cot else max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        for j in range(len(chunk)):
            new_toks = gen[j, enc["input_ids"].shape[1] :]
            outs.append(tokenizer.decode(new_toks, skip_special_tokens=True))
    return outs


def compute_expected_preserved(prev_board: Dict[str, Any], gt_board: Dict[str, Any]) -> List[str]:
    gt_map = {b["plugin"]: b.get("params", {}) for b in gt_board.get("blocks", [])}
    return [b["plugin"] for b in prev_board.get("blocks", []) if b["plugin"] in gt_map and gt_map[b["plugin"]] == b.get("params", {})]


def list_checkpoints(ckpt_root: Path) -> List[Tuple[str, Path]]:
    cands = []
    for p in sorted(ckpt_root.glob("checkpoint-*"), key=lambda x: int(x.name.split("-")[-1]) if x.name.split("-")[-1].isdigit() else 999999):
        if (p / "model.safetensors").exists() or (p / "pytorch_model.bin").exists():
            cands.append((p.name, p))
    if not cands and (ckpt_root / "model.safetensors").exists():
        cands.append(("final", ckpt_root))
    return cands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-root", required=True)
    ap.add_argument("--raw-dir", default=str(ROOT / "dataset/v6_sp_dsl"))
    ap.add_argument("--no-cot", action="store_true")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--n-st", type=int, default=10)
    ap.add_argument("--n-mt", type=int, default=10)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    ckpt_root = Path(args.ckpt_root)
    raw_dir = Path(args.raw_dir)
    sel_st, sel_mt = select_stratified_val_subset(raw_dir, n_st=args.n_st, n_mt=args.n_mt)
    print(f"Selected stratified val subset (Active-RMS -26dBFS calibrated): {len(sel_st)} ST + {len(sel_mt)} MT", flush=True)

    clap = ClapScorer(device=args.device)

    # Pre-render calibrated GT & Prev audio + CLAP embeddings once
    st_cache = {}
    for r in sel_st:
        di_key = calib.select_di_key(r["instrument_family"], r["style_bucket"])
        _, di_lr, sr, act_sec = calib.get_calibrated_engine_and_di(di_key)
        gt_res = calib.validate_and_render_calibrated(r["target_pedalboard_json"], di_key=di_key, input_trim_db=0.0)
        st_cache[r["sample_id"]] = {
            "di_key": di_key, "gt_res": gt_res,
            "gt_emb": clap.embed_audio(gt_res["audio"], sr, act_sec),
            "dry_emb": clap.embed_audio(di_lr, sr, act_sec),
        }

    mt_cache = {}
    for r in sel_mt:
        di_key = calib.select_di_key(r["instrument_family"], r["style_bucket"])
        _, _, sr, act_sec = calib.get_calibrated_engine_and_di(di_key)
        prev_res = calib.validate_and_render_calibrated(r["prev_pedalboard_json"], di_key=di_key, input_trim_db=0.0)
        gt_res = calib.validate_and_render_calibrated(r["updated_pedalboard_json"], di_key=di_key, input_trim_db=0.0)
        prev_dist = env.composite_sound_matching_distance(prev_res["audio"], prev_res["metrics"], gt_res["audio"], gt_res["metrics"])
        mt_cache[r["pair_id"]] = {
            "di_key": di_key, "prev_res": prev_res, "gt_res": gt_res,
            "phi_prev": prev_dist["phi"],
            "gt_emb": clap.embed_audio(gt_res["audio"], sr, act_sec),
            "prev_emb": clap.embed_audio(prev_res["audio"], sr, act_sec),
        }

    sys_p = build_sys_prompt(args.no_cot)
    st_msgs = [
        [{"role": "system", "content": sys_p}, {"role": "user", "content": r["user_prompt"].strip()}]
        for r in sel_st
    ]
    mt_msgs = [
        [{"role": "system", "content": sys_p}, {"role": "user", "content": f"当前 LV2 音色链：\n```dsl\n{r['prev_sp_dsl']}\n```\n\n修改需求：{r['user_followup'].strip()}"}]
        for r in sel_mt
    ]

    ckpts = list_checkpoints(ckpt_root)
    print(f"Found {len(ckpts)} checkpoints in {ckpt_root}: {[c[0] for c in ckpts]}", flush=True)

    results = []
    for cname, cpath in ckpts:
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(str(cpath))
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        mdl = AutoModelForCausalLM.from_pretrained(str(cpath), dtype=torch.bfloat16, attn_implementation="sdpa").to(args.device).eval()

        st_outs = generate_batch(mdl, tok, st_msgs, no_cot=args.no_cot, batch_size=10)
        mt_outs = generate_batch(mdl, tok, mt_msgs, no_cot=args.no_cot, batch_size=10)
        del mdl
        torch.cuda.empty_cache()

        # Score Single-Turn (fixed calibrated Active-RMS -26.0 dBFS, NO oracle input-trim search)
        st_phis, st_claps_cal0, st_f1s, st_seqs, st_pl1s = [], [], [], [], []
        st_ok = 0
        for r, out_txt in zip(sel_st, st_outs):
            board, _ = sp_dsl.extract_board_from_text(out_txt)
            tm = compute_text_struct_metrics(board, r["target_pedalboard_json"])
            st_f1s.append(tm["plugin_f1"]); st_seqs.append(tm["seq_sim"]); st_pl1s.append(tm["param_l1"])
            if board is None:
                continue
            cc = st_cache[r["sample_id"]]
            res0 = calib.validate_and_render_calibrated(board, di_key=cc["di_key"], input_trim_db=0.0)
            if not res0["ok"]:
                continue
            st_ok += 1
            dist = env.composite_sound_matching_distance(res0["audio"], res0["metrics"], cc["gt_res"]["audio"], cc["gt_res"]["metrics"])
            st_phis.append(dist["phi"])
            emb = clap.embed_audio(res0["audio"])
            st_claps_cal0.append(clap.sim(emb, cc["gt_emb"]))

        # Score Multi-Turn (cal0)
        mt_phis, mt_claps, mt_closer, mt_clap_closer, mt_dirs, mt_press, mt_f1s, mt_pl1s = [], [], [], [], [], [], [], []
        mt_ok = 0
        for r, out_txt in zip(sel_mt, mt_outs):
            board, _ = sp_dsl.extract_board_from_text(out_txt)
            tm = compute_text_struct_metrics(board, r["updated_pedalboard_json"])
            mt_f1s.append(tm["plugin_f1"]); mt_pl1s.append(tm["param_l1"])
            if board is None:
                continue
            cc = mt_cache[r["pair_id"]]
            res = calib.validate_and_render_calibrated(board, di_key=cc["di_key"], input_trim_db=0.0)
            if not res["ok"]:
                continue
            mt_ok += 1
            dist = env.composite_sound_matching_distance(res["audio"], res["metrics"], cc["gt_res"]["audio"], cc["gt_res"]["metrics"])
            mt_phis.append(dist["phi"])
            mt_closer.append(1.0 if dist["phi"] < cc["phi_prev"] else 0.0)
            da, dt = env.eng.split_active_tail_mr_stft(res["audio"], cc["prev_res"]["audio"], 48000, 3.0)
            ds, _ = env.verify_text_edit_direction(r["user_followup"], cc["prev_res"]["metrics"], res["metrics"], da, dt)
            mt_dirs.append(ds)
            exp_pres = compute_expected_preserved(r["prev_pedalboard_json"], r["updated_pedalboard_json"])
            pres = env.minimal_edit_preservation_score(r["prev_pedalboard_json"]["blocks"], board["blocks"], exp_pres)
            mt_press.append(pres)
            emb = clap.embed_audio(res["audio"])
            cs_pred = clap.sim(emb, cc["gt_emb"])
            cs_prev = clap.sim(cc["prev_emb"], cc["gt_emb"])
            mt_claps.append(cs_pred)
            mt_clap_closer.append(1.0 if cs_pred > cs_prev else 0.0)

        st_clap0_m = float(np.mean(st_claps_cal0)) if st_claps_cal0 else 0.0
        st_phi_m = float(np.mean(st_phis)) if st_phis else 1.0
        mt_clap_m = float(np.mean(mt_claps)) if mt_claps else 0.0
        mt_closer_m = float(np.mean(mt_closer)) if mt_closer else 0.0
        mt_clap_closer_m = float(np.mean(mt_clap_closer)) if mt_clap_closer else 0.0
        mt_pres_m = float(np.mean(mt_press)) if mt_press else 0.0
        f1_m = 0.5 * (float(np.mean(st_f1s)) + float(np.mean(mt_f1s)))
        pl1_m = 0.5 * (float(np.mean(st_pl1s)) + float(np.mean(mt_pl1s)))
        qc_rate = (st_ok + mt_ok) / (len(sel_st) + len(sel_mt))

        # Fixed Active-RMS (-26 dBFS) balanced validation selection score:
        # 30% ST CLAP + 20% (1 - ST Phi) + 25% MT Closer + 15% Text/Struct + 10% QC & Pres
        sel_score = (
            0.30 * st_clap0_m
            + 0.20 * max(0.0, 1.0 - st_phi_m)
            + 0.25 * (0.5 * mt_closer_m + 0.5 * mt_clap_closer_m)
            + 0.15 * (0.5 * f1_m + 0.5 * max(0.0, 1.0 - pl1_m))
            + 0.10 * (0.5 * qc_rate + 0.5 * mt_pres_m)
        )

        rec = {
            "checkpoint": cname,
            "path": str(cpath),
            "elapsed_sec": round(time.time() - t0, 1),
            "selection_score": round(sel_score, 4),
            "qc_rate_pct": round(100.0 * qc_rate, 1),
            "st": {
                "n": len(sel_st), "ok": st_ok,
                "mean_phi": round(st_phi_m, 4),
                "mean_clap_cal0": round(st_clap0_m, 4),
                "plugin_f1": round(float(np.mean(st_f1s)), 4),
                "seq_sim": round(float(np.mean(st_seqs)), 4),
                "param_l1": round(float(np.mean(st_pl1s)), 4),
            },
            "mt": {
                "n": len(sel_mt), "ok": mt_ok,
                "mean_phi": round(float(np.mean(mt_phis)) if mt_phis else 1.0, 4),
                "mean_clap_cal0": round(mt_clap_m, 4),
                "closer_pct": round(100.0 * mt_closer_m, 1),
                "clap_closer_pct": round(100.0 * mt_clap_closer_m, 1),
                "mean_dir": round(float(np.mean(mt_dirs)) if mt_dirs else 0.0, 4),
                "pres_pct": round(100.0 * mt_pres_m, 1),
                "plugin_f1": round(float(np.mean(mt_f1s)), 4),
                "param_l1": round(float(np.mean(mt_pl1s)), 4),
            },
        }
        results.append(rec)
        print(
            f"  [{cname:15s}] score={rec['selection_score']:.4f} | QC={rec['qc_rate_pct']:5.1f}% | "
            f"ST phi={rec['st']['mean_phi']:.4f} clap={rec['st']['mean_clap_cal0']:.4f} f1={rec['st']['plugin_f1']:.3f} | "
            f"MT closer={rec['mt']['closer_pct']:5.1f}% clap_cl={rec['mt']['clap_closer_pct']:5.1f}% pres={rec['mt']['pres_pct']:5.1f}%",
            flush=True,
        )

    best = max(results, key=lambda x: x["selection_score"])
    out_obj = {
        "ckpt_root": str(ckpt_root),
        "no_cot": args.no_cot,
        "calibrated_di_active_rms_dbfs": calib.TARGET_DI_ACTIVE_RMS_DB,
        "val_st_ids": [r["sample_id"] for r in sel_st],
        "val_mt_ids": [r["pair_id"] for r in sel_mt],
        "best_checkpoint": best,
        "all_checkpoints": results,
    }
    Path(args.out_json).write_text(json.dumps(out_obj, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nBEST CHECKPOINT: {best['checkpoint']} ({best['path']}) | score={best['selection_score']:.4f}", flush=True)


if __name__ == "__main__":
    main()
