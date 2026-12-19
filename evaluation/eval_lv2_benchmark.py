"""
Stage 4: Real Linux LV2 Acoustic Evaluation & Diagnostic Suite on Zero-Leakage Held-Out Test Set.
Evaluates Compact Python DSL validity, LV2 executability/param accuracy, real LV2 audio physics
(Split Active/Tail MR-STFT + 6-band psychoacoustics), per-granularity & per-edit-tier breakdowns,
failure histograms, and saves per-sample predictions for deep SFT/RL error analysis.
"""

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

sys.path.insert(0, "/data/local/guitar_oia_train/lv2_env")
sys.path.insert(0, "/data/local/guitar_oia_train/scripts")
import lv2_engine_linux as eng
from sp_dsl import extract_board_from_text
from sp_dsl_trie import SPDSLTrieIndex, load_default_allowed_uris
from lv2_rl_env import (
    composite_sound_matching_distance,
    minimal_edit_preservation_score,
    validate_and_render,
    verify_text_edit_direction,
)
from pack_sft_dataset import get_system_prompt, format_multi_turn_user_msg
from train_guitar_afx_rep import GuitarAFxRepEncoder, audio_to_logmel


def generate_batch(model, tok, prompts_msgs: List[List[Dict[str, str]]], max_new_tokens: int = 1536, bs: int = 16, trie_index=None) -> List[str]:
    outs = []
    for i in range(0, len(prompts_msgs), bs):
        texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in prompts_msgs[i:i+bs]]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
        in_len = enc["input_ids"].shape[1]
        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "pad_token_id": tok.pad_token_id,
        }
        if trie_index is not None:
            gen_kwargs["logits_processor"] = LogitsProcessorList([trie_index.make_processor(prompt_len=in_len)])
        with torch.no_grad():
            gen = model.generate(**enc, **gen_kwargs)
        for row in gen:
            outs.append(tok.decode(row[in_len:], skip_special_tokens=True))
    return outs


def _mean_or_none(vals: List[float], ndigits: int = 4):
    return round(float(np.mean(vals)), ndigits) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--raw-v5", default="/data/local/guitar_oia_train/dataset/raw_v5")
    ap.add_argument("--afx-ckpt", default="/data/local/guitar_oia_train/checkpoints/guitar_afx_rep/guitar_afx_rep_best.pt")
    ap.add_argument("--out-json", default="/data/local/guitar_oia_train/checkpoints/eval_test_report.json")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit-single", type=int, default=0)
    ap.add_argument("--limit-multi", type=int, default=0)
    ap.add_argument("--format", choices=["sp_dsl", "json"], default="sp_dsl")
    ap.add_argument("--no-cot", action="store_true")
    ap.add_argument("--constrained", action="store_true", help="Enable SP-DSL Trie constrained decoding")
    ap.add_argument("--allowed-uris", default="", help="Optional JSON path of allowed LV2 URIs for Trie")
    args = ap.parse_args()

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto").eval()

    afx = None
    if args.afx_ckpt and Path(args.afx_ckpt).exists():
        ck = torch.load(args.afx_ckpt, map_location=device)
        afx = GuitarAFxRepEncoder(emb_dim=ck.get("emb_dim", 256)).to(device).eval()
        afx.load_state_dict(ck["state_dict"])

    raw = Path(args.raw_v5)
    single_rows = [json.loads(l) for l in (raw / "test_single_turn.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    mt_rows = [json.loads(l) for l in (raw / "test_multi_turn.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit_single > 0:
        single_rows = single_rows[: args.limit_single]
    if args.limit_multi > 0:
        mt_rows = mt_rows[: args.limit_multi]

    print(f"Generating single-turn ({len(single_rows)}) + multi-turn ({len(mt_rows)}) test outputs...", flush=True)
    sys_prompt = get_system_prompt(args.format)
    if args.no_cot:
        sys_prompt = sys_prompt.replace("先在 <think>...</think> 内用自然简洁的第一人称音色师思路分析听感目标、信号流分工与关键旋钮权衡，随后输出严格合法的 Line DSL 代码块（```dsl ... ```，不含 LV2 URI）。", "直接输出严格合法的 Line DSL 代码块（```dsl ... ```，不含 LV2 URI），不需要输出思考过程。", 1)
    trie_index = None
    if args.constrained and args.format == "sp_dsl":
        lv2_env_dir = Path("/data/local/guitar_oia_train/lv2_env")
        port_idx = json.loads((lv2_env_dir / "lv2_port_index_linux.json").read_text(encoding="utf-8"))
        allowed_uris = load_default_allowed_uris(lv2_env_dir, custom_path=args.allowed_uris or None)
        trie_index = SPDSLTrieIndex(tok, port_idx, allowed_uris=allowed_uris, constrain_params=True)
        print(f"SP-DSL Trie constrained decoding ENABLED ({len(trie_index.plugin_names)} plugins)", flush=True)

    s_prompts = [[{"role": "system", "content": sys_prompt}, {"role": "user", "content": r["user_prompt"]}] for r in single_rows]
    s_gens = generate_batch(model, tok, s_prompts, bs=args.batch_size, trie_index=trie_index)

    m_prompts = [
        [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": format_multi_turn_user_msg(r["prev_pedalboard_json"], r["user_followup"], fmt=args.format)},
        ]
        for r in mt_rows
    ]
    m_gens = generate_batch(model, tok, m_prompts, bs=args.batch_size, trie_index=trie_index)

    # Evaluate single-turn with per-granularity & per-style diagnostics
    s_stats = {
        "n": len(single_rows), "dsl_ok": 0, "parsed_ok": 0, "lv2_ok": 0, "think_ok": 0,
        "valid_scores": [], "d_act": [], "d_tail": [], "d_phys": [], "phi": [], "afx_sim": [],
        "fail_reasons": Counter(),
    }
    by_gran: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"n": 0, "dsl_ok": 0, "lv2_ok": 0, "d_act": [], "d_tail": [], "d_phys": [], "phi": []})
    by_bucket: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"n": 0, "dsl_ok": 0, "lv2_ok": 0, "d_act": [], "d_tail": [], "d_phys": [], "phi": []})
    preds_dump = []

    for r, txt in zip(single_rows, s_gens):
        gran = r.get("granularity", "unknown")
        bkt = r.get("style_bucket", "unknown")
        by_gran[gran]["n"] += 1
        by_bucket[bkt]["n"] += 1
        has_think = ("<think>" in txt and "</think>" in txt)
        if has_think:
            s_stats["think_ok"] += 1

        b, parse_tag = extract_board_from_text(txt, allow_json_fallback=True)
        if b is not None:
            s_stats["parsed_ok"] += 1
            if parse_tag in ("sp_dsl", "ok"):
                s_stats["dsl_ok"] += 1
                by_gran[gran]["dsl_ok"] += 1
                by_bucket[bkt]["dsl_ok"] += 1

        is_bass = "bass" in r.get("instrument_family", "").lower()
        di_key = "bass" if is_bass else ("gibson" if bkt in ("guitar_high_gain", "guitar_fuzz") else "guitar")
        rc = validate_and_render(b, di_key=di_key) if b is not None else {"ok": False, "valid_score": 0.0, "reason": f"parse:{parse_tag}"}
        rt = validate_and_render(r["target_pedalboard_json"], di_key=di_key)

        rec_out = {
            "task": "single_turn", "id": r["sample_id"], "granularity": gran, "style_bucket": bkt,
            "parse_tag": parse_tag, "lv2_ok": bool(rc["ok"]), "reason": rc["reason"],
            "valid_score": rc.get("valid_score", 0.0), "has_think": has_think,
            "output": txt,
        }
        if rc["ok"] and rt["ok"]:
            s_stats["lv2_ok"] += 1
            s_stats["valid_scores"].append(rc["valid_score"])
            by_gran[gran]["lv2_ok"] += 1
            by_bucket[bkt]["lv2_ok"] += 1
            cos = None
            if afx is not None:
                with torch.no_grad():
                    ec = afx(torch.from_numpy(audio_to_logmel(rc["audio"], rc["sr"]).astype(np.float32)).unsqueeze(0).to(device))
                    et = afx(torch.from_numpy(audio_to_logmel(rt["audio"], rt["sr"]).astype(np.float32)).unsqueeze(0).to(device))
                    cos = float((ec * et).sum().item())
                    s_stats["afx_sim"].append(cos)
            d = composite_sound_matching_distance(rc["audio"], rc["metrics"], rt["audio"], rt["metrics"], rc["sr"], rc["act_sec"], afx_cos_sim=cos)
            s_stats["d_act"].append(d["d_act"])
            s_stats["d_tail"].append(d["d_tail"])
            s_stats["d_phys"].append(d["d_phys"])
            s_stats["phi"].append(d["phi"])
            for grp in (by_gran[gran], by_bucket[bkt]):
                grp["d_act"].append(d["d_act"])
                grp["d_tail"].append(d["d_tail"])
                grp["d_phys"].append(d["d_phys"])
                grp["phi"].append(d["phi"])
            rec_out.update({"d_act": round(d["d_act"], 4), "d_tail": round(d["d_tail"], 4), "d_phys": round(d["d_phys"], 4), "phi": round(d["phi"], 4)})
        else:
            rsn = rc["reason"] if not rc["ok"] else f"gt_fail:{rt['reason']}"
            if rsn.startswith("unknown_plugin:"):
                s_stats["fail_reasons"]["unknown_plugin"] += 1
            else:
                s_stats["fail_reasons"][rsn.split(":")[0]] += 1
        preds_dump.append(rec_out)

    # Evaluate multi-turn with per-edit-tier diagnostics
    m_stats = {
        "n": len(mt_rows), "dsl_ok": 0, "parsed_ok": 0, "lv2_ok": 0, "think_ok": 0,
        "valid_scores": [], "dir_scores": [], "pres_scores": [], "improved_cnt": 0,
        "phi_prev": [], "phi_cand": [], "fail_reasons": Counter(),
    }
    by_tier: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"n": 0, "dsl_ok": 0, "lv2_ok": 0, "improved": 0, "dir_scores": [], "pres_scores": []})

    for r, txt in zip(mt_rows, m_gens):
        tier = r.get("edit_tier", "unknown")
        by_tier[tier]["n"] += 1
        has_think = ("<think>" in txt and "</think>" in txt)
        if has_think:
            m_stats["think_ok"] += 1

        b, parse_tag = extract_board_from_text(txt, allow_json_fallback=True)
        if b is not None:
            m_stats["parsed_ok"] += 1
            if parse_tag in ("sp_dsl", "ok"):
                m_stats["dsl_ok"] += 1
                by_tier[tier]["dsl_ok"] += 1

        is_bass = "bass" in r.get("instrument_family", "").lower()
        di_key = "bass" if is_bass else ("gibson" if r.get("style_bucket") in ("guitar_high_gain", "guitar_fuzz") else "guitar")
        rc = validate_and_render(b, di_key=di_key) if b is not None else {"ok": False, "valid_score": 0.0, "reason": f"parse:{parse_tag}"}
        rp = validate_and_render(r["prev_pedalboard_json"], di_key=di_key)
        rt = validate_and_render(r["updated_pedalboard_json"], di_key=di_key)

        rec_out = {
            "task": "multi_turn", "id": r["pair_id"], "edit_tier": tier, "followup": r["user_followup"],
            "parse_tag": parse_tag, "lv2_ok": bool(rc["ok"]), "reason": rc["reason"],
            "valid_score": rc.get("valid_score", 0.0), "has_think": has_think,
            "output": txt,
        }
        if rc["ok"] and rp["ok"] and rt["ok"]:
            m_stats["lv2_ok"] += 1
            m_stats["valid_scores"].append(rc["valid_score"])
            by_tier[tier]["lv2_ok"] += 1
            da, dt = eng.split_active_tail_mr_stft(rp["audio"], rc["audio"], rc["sr"], rc["act_sec"])
            ds, _ = verify_text_edit_direction(r["user_followup"], rp["metrics"], rc["metrics"], da, dt)
            pres = minimal_edit_preservation_score(
                r["prev_pedalboard_json"]["blocks"],
                rc["resolved_blocks"],
                expected_preserved=(r.get("json_diff") or {}).get("strictly_preserved_plugins"),
            )
            dc = composite_sound_matching_distance(rc["audio"], rc["metrics"], rt["audio"], rt["metrics"], rc["sr"], rc["act_sec"])
            dp = composite_sound_matching_distance(rp["audio"], rp["metrics"], rt["audio"], rt["metrics"], rc["sr"], rc["act_sec"])
            m_stats["dir_scores"].append(ds)
            m_stats["pres_scores"].append(pres)
            m_stats["phi_prev"].append(dp["phi"])
            m_stats["phi_cand"].append(dc["phi"])
            by_tier[tier]["dir_scores"].append(ds)
            by_tier[tier]["pres_scores"].append(pres)
            improved = dc["phi"] < dp["phi"]
            if improved:
                m_stats["improved_cnt"] += 1
                by_tier[tier]["improved"] += 1
            rec_out.update({
                "improved": improved, "phi_prev": round(dp["phi"], 4), "phi_cand": round(dc["phi"], 4),
                "dir_score": round(ds, 4), "pres_score": round(pres, 4),
            })
        else:
            rsn = rc["reason"] if not rc["ok"] else "gt_fail"
            m_stats["fail_reasons"][rsn.split(":")[0]] += 1
        preds_dump.append(rec_out)

    def _summarize_single_group(gmap):
        out = {}
        for k, v in sorted(gmap.items()):
            out[k] = {
                "n": v["n"],
                "dsl_valid_pct": round(100 * v["dsl_ok"] / max(v["n"], 1), 2),
                "lv2_executable_qc_pct": round(100 * v["lv2_ok"] / max(v["n"], 1), 2),
                "mean_active_mr_stft": _mean_or_none(v["d_act"]),
                "mean_tail_mr_stft": _mean_or_none(v["d_tail"]),
                "mean_psychoacoustic_dist": _mean_or_none(v["d_phys"]),
                "mean_phi": _mean_or_none(v["phi"]),
            }
        return out

    def _summarize_tier_group(tmap):
        out = {}
        for k, v in sorted(tmap.items()):
            out[k] = {
                "n": v["n"],
                "dsl_valid_pct": round(100 * v["dsl_ok"] / max(v["n"], 1), 2),
                "lv2_executable_qc_pct": round(100 * v["lv2_ok"] / max(v["n"], 1), 2),
                "acoustic_closer_to_gt_pct": round(100 * v["improved"] / max(v["lv2_ok"], 1), 2),
                "mean_physical_direction_score": _mean_or_none(v["dir_scores"]),
                "mean_untouched_preservation_pct": round(100 * float(np.mean(v["pres_scores"])), 2) if v["pres_scores"] else None,
            }
        return out

    report = {
        "model": args.model,
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "single_turn": {
            "n": s_stats["n"],
            "has_think_pct": round(100 * s_stats["think_ok"] / max(s_stats["n"], 1), 2),
            "dsl_valid_pct": round(100 * s_stats["dsl_ok"] / max(s_stats["n"], 1), 2),
            "parsed_valid_pct": round(100 * s_stats["parsed_ok"] / max(s_stats["n"], 1), 2),
            "lv2_executable_qc_pct": round(100 * s_stats["lv2_ok"] / max(s_stats["n"], 1), 2),
            "mean_valid_score": _mean_or_none(s_stats["valid_scores"]),
            "mean_active_mr_stft": _mean_or_none(s_stats["d_act"]),
            "mean_tail_mr_stft": _mean_or_none(s_stats["d_tail"]),
            "mean_psychoacoustic_dist": _mean_or_none(s_stats["d_phys"]),
            "mean_composite_phi": _mean_or_none(s_stats["phi"]),
            "mean_afx_rep_cos_sim": _mean_or_none(s_stats["afx_sim"]),
            "failure_reasons": dict(s_stats["fail_reasons"]),
            "by_granularity": _summarize_single_group(by_gran),
            "by_style_bucket": _summarize_single_group(by_bucket),
        },
        "multi_turn": {
            "n": m_stats["n"],
            "has_think_pct": round(100 * m_stats["think_ok"] / max(m_stats["n"], 1), 2),
            "dsl_valid_pct": round(100 * m_stats["dsl_ok"] / max(m_stats["n"], 1), 2),
            "lv2_executable_qc_pct": round(100 * m_stats["lv2_ok"] / max(m_stats["n"], 1), 2),
            "mean_valid_score": _mean_or_none(m_stats["valid_scores"]),
            "acoustic_closer_to_gt_pct": round(100 * m_stats["improved_cnt"] / max(m_stats["lv2_ok"], 1), 2),
            "mean_phi_prev": _mean_or_none(m_stats["phi_prev"]),
            "mean_phi_cand": _mean_or_none(m_stats["phi_cand"]),
            "mean_physical_direction_score": _mean_or_none(m_stats["dir_scores"]),
            "mean_untouched_preservation_pct": round(100 * float(np.mean(m_stats["pres_scores"])), 2) if m_stats["pres_scores"] else None,
            "failure_reasons": dict(m_stats["fail_reasons"]),
            "by_edit_tier": _summarize_tier_group(by_tier),
        },
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    preds_p = out_p.with_suffix(".preds.jsonl")
    with open(preds_p, "w", encoding="utf-8") as f:
        for row in preds_dump:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Saved per-sample predictions -> {preds_p}")


if __name__ == "__main__":
    main()
