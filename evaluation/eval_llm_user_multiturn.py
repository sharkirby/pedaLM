#!/usr/bin/env python3
"""
Interactive Multi-Turn Benchmark with Audio-Grounded LLM-as-User (P1-1).

Supports two evaluation backends on the EXACT same unseen test episodes (Scenario A: Scratch->Sculpt,
Scenario B: Edit-from-Board->Converge, up to K=3 interactive turns):
  - `--user-mode qwen`:  48 unseen episodes using local Qwen3.8-27B-FP8 Acoustic-Gap User Sim ($0).
  - `--user-mode astra`: 16 unseen episodes using DISJOINT multimodal `gpt-6.3-astra` listening to
                         actual loudness-matched (-18 dBFS) rendered MP3 audio by ear!

Metrics reported per turn (T1 -> T2 -> T3):
  - Mean Phi ↓, Mean CLAP ↑ (`larger_clap_music_and_speech`, Active-RMS -26/-18 dBFS)
  - Convergence Rate @ T3 (`Phi <= 0.14` or user satisfied), T1->T3 Improvement Rate
  - Avg Turns to Converge, User-Direction Obedience Rate (T2/T3), Dry Exclusion Respect
  - Overshoot Recovery Rate, Dead-FX Rate, CoT Faithfulness, LV2 QC, Plugin Diversity
  - (Astra mode) Ear-Judged User Satisfaction Score (1-10) & User-Declared Satisfied %!
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
import lv2_rl_env as env  # type: ignore
import sp_dsl  # type: ignore
from build_v8_multiturn_sft import check_cot_faithfulness, detect_dead_dry_blocks  # type: ignore
from build_v10_card_sft import format_card_system_prompt  # type: ignore
from dense_catalog_v12 import DenseCatalogV12  # type: ignore
from dense_catalog_v13 import DenseCatalogV13  # type: ignore
from gear_rag import SlotStratifiedGearRAG  # type: ignore
from shared_prefix_qwen3 import StaticPrefixGenerator  # type: ignore
from llm_user_sim import (  # type: ignore
    PERSONAS,
    AstraAudioUserSim,
    QwenAcousticUserSim,
    board_is_dry,
    compute_acoustic_gap,
    verify_phys_axes_obedience,
)
from pack_sft_dataset import format_multi_turn_user_msg, get_system_prompt  # type: ignore

CLAP_DIR = "/data/local/models/larger_clap_music_and_speech"
CANON_PATH = ROOT / "lv2_env/canonical_aliases.json"

_W_HOST = None


def _render_worker(args_t: Tuple[int, Optional[Dict[str, Any]], str]) -> Tuple[int, Dict[str, Any]]:
    global _W_HOST
    if _W_HOST is None:
        _W_HOST = eng.LV2LinuxEngine(force_rebuild=False)
    idx, board, di_key = args_t
    if board is None or not board.get("blocks"):
        return idx, {"ok": False, "reason": "parse_failed"}
    res = calib.validate_and_render_calibrated(board, di_key=di_key, input_trim_db=0.0)
    if not res.get("ok"):
        return idx, {"ok": False, "reason": res.get("reason", "lv2_fail")}
    return idx, {
        "ok": True,
        "audio": res["audio"].astype(np.float32),
        "metrics": res["metrics"],
        "sr": res["sr"],
        "act_sec": res["act_sec"],
    }


def build_unseen_episodes(
    test_st_path: Path,
    test_mt_path: Path,
    n_scratch: int = 24,
    n_edit: int = 24,
    seed: int = 20261221,
) -> List[Dict[str, Any]]:
    """Deterministically builds unseen held-out interactive test episodes (50% Scratch, 50% Edit)."""
    rng = random.Random(seed)
    st_rows = [json.loads(l) for l in test_st_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    mt_rows = [json.loads(l) for l in test_mt_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Stratified scratch selection across style_bucket
    by_st = defaultdict(list)
    for r in st_rows:
        by_st[r.get("style_bucket", "other")].append(r)
    for k in by_st:
        by_st[k].sort(key=lambda x: x["sample_id"])
    st_pick: List[Dict[str, Any]] = []
    buckets = sorted(by_st.keys())
    bi = 0
    while len(st_pick) < n_scratch and any(by_st[b] for b in buckets):
        b = buckets[bi % len(buckets)]
        if by_st[b]:
            st_pick.append(by_st[b].pop(0))
        bi += 1

    # Stratified edit selection across edit_tier
    by_mt = defaultdict(list)
    for r in mt_rows:
        by_mt[r.get("edit_tier", "other")].append(r)
    for k in by_mt:
        by_mt[k].sort(key=lambda x: x["pair_id"])
    mt_pick: List[Dict[str, Any]] = []
    tiers = sorted(by_mt.keys())
    ti = 0
    while len(mt_pick) < n_edit and any(by_mt[t] for t in tiers):
        t = tiers[ti % len(tiers)]
        if by_mt[t]:
            mt_pick.append(by_mt[t].pop(0))
        ti += 1

    episodes: List[Dict[str, Any]] = []
    for i, r in enumerate(st_pick):
        dk = calib.select_di_key(r.get("instrument_family", "electric guitar"), r.get("style_bucket", ""))
        episodes.append({
            "episode_id": f"scratch__{r['sample_id']}",
            "scenario": "scratch",
            "style_bucket": r.get("style_bucket", "other"),
            "instrument_family": r.get("instrument_family", "electric guitar"),
            "di_key": dk,
            "u1": r["user_prompt"].strip(),
            "goal_desc": r["user_prompt"].strip(),
            "prev_board": None,
            "target_board": r["target_pedalboard_json"],
            "persona": PERSONAS[i % len(PERSONAS)],
        })

    for i, r in enumerate(mt_pick):
        dk = calib.select_di_key(r.get("instrument_family", "electric guitar"), r.get("style_bucket", ""))
        episodes.append({
            "episode_id": f"edit__{r['pair_id']}",
            "scenario": "edit",
            "edit_tier": r.get("edit_tier", "other"),
            "style_bucket": r.get("style_bucket", "other"),
            "instrument_family": r.get("instrument_family", "electric guitar"),
            "di_key": dk,
            "u1": r["user_followup"].strip(),
            "goal_desc": f"从初始音色出发实现：{r['user_followup'].strip()}",
            "prev_board": r["prev_pedalboard_json"],
            "target_board": r["updated_pedalboard_json"],
            "persona": PERSONAS[(i + 2) % len(PERSONAS)],
        })

    return episodes


class FastCLAPScorer:
    def __init__(self, device: str = "cuda:1"):
        from transformers import ClapModel, ClapProcessor

        self.dev = torch.device(device if torch.cuda.is_available() else "cpu")
        self.proc = ClapProcessor.from_pretrained(CLAP_DIR)
        self.model = ClapModel.from_pretrained(CLAP_DIR).to(self.dev).eval()

    @torch.no_grad()
    def embed_list(self, audios: List[Tuple[np.ndarray, int, float]]) -> np.ndarray:
        if not audios:
            return np.zeros((0, 512), dtype=np.float32)
        wavs = [calib.loudness_norm_body_mono(a, sr=sr, act_sec=act, target_rms_db=-18.0) for a, sr, act in audios]
        out = []
        for i in range(0, len(wavs), 16):
            inp = self.proc(audio=wavs[i : i + 16], sampling_rate=48000, return_tensors="pt", padding=True).to(self.dev)
            f = self.model.get_audio_features(**inp)
            if not isinstance(f, torch.Tensor):
                f = f.pooler_output
            f = torch.nn.functional.normalize(f.float(), dim=-1)
            out.append(f.cpu().numpy())
        return np.concatenate(out, axis=0)


def _generate_batch(model, tok, msg_lists: List[List[Dict[str, str]]], batch_size: int = 8, max_new: int = 640, max_len: int = 3584) -> List[str]:
    prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msg_lists]
    outs: List[str] = []
    with torch.no_grad():
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i : i + batch_size]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(model.device)
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
            in_len = enc["input_ids"].shape[1]
            for j in range(len(batch)):
                outs.append(tok.decode(gen[j][in_len:], skip_special_tokens=True))
    return outs


def run_interactive_eval(
    model_dir: str,
    episodes: List[Dict[str, Any]],
    user_mode: str = "qwen",
    max_turns: int = 3,
    policy_device: str = "cuda:0",
    clap_device: str = "cuda:1",
    lv2_workers: int = 8,
    model_tag: str = "model",
    use_cards: bool = False,
    card_dir: str = str(ROOT / "card_pipeline/out/cards_v2"),
    scratch_k: int = 9,
    full_catalog_v12: bool = False,
    full_catalog_v13: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    reg = json.loads(CANON_PATH.read_text(encoding="utf-8"))
    active_vocab = set(reg["active_canonical_vocab"])
    host = eng.LV2LinuxEngine(force_rebuild=False)
    use_static_full = bool(full_catalog_v12 or full_catalog_v13)
    if full_catalog_v13:
        cat_v13 = DenseCatalogV13(card_dir)
        sys_prompt = cat_v13.canonical_system_prompt(max_k=8)
        rag = None
    elif full_catalog_v12:
        cat_v12 = DenseCatalogV12(card_dir)
        sys_prompt = cat_v12.canonical_system_prompt(max_k=8)
        rag = None
    else:
        sys_prompt = get_system_prompt("sp_dsl")
        rag = SlotStratifiedGearRAG(card_dir) if use_cards else None

    # Pre-render targets (and prev boards for Scenario B)
    clap = FastCLAPScorer(device=clap_device)
    with ProcessPoolExecutor(max_workers=lv2_workers) as pool:
        tgt_jobs = [(i, ep["target_board"], ep["di_key"]) for i, ep in enumerate(episodes)]
        tgt_renders = dict(pool.map(_render_worker, tgt_jobs))
        prev_jobs = [(i, ep["prev_board"], ep["di_key"]) for i, ep in enumerate(episodes) if ep["prev_board"] is not None]
        prev_renders = dict(pool.map(_render_worker, prev_jobs)) if prev_jobs else {}

    tgt_emb = clap.embed_list([(tgt_renders[i]["audio"], tgt_renders[i]["sr"], tgt_renders[i]["act_sec"]) for i in range(len(episodes))])

    # Load policy
    tok = AutoTokenizer.from_pretrained(model_dir, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation="sdpa").to(policy_device).eval()
    v12_runner = StaticPrefixGenerator(model, tok, sys_prompt) if use_static_full else None
    if v12_runner is not None:
        print(
            f"[V12 Static Prefix] prefix={v12_runner.prefix_len} toks | KV={v12_runner.kv_mb:.0f} MB | cold_prefill={v12_runner.cold_prefill_ms:.1f} ms",
            flush=True,
        )

    qwen_user = QwenAcousticUserSim() if user_mode == "qwen" else None
    astra_user = AstraAudioUserSim() if user_mode == "astra" else None

    # Initialize episode states
    states: List[Dict[str, Any]] = []
    for i, ep in enumerate(episodes):
        tr = tgt_renders[i]
        tgt_is_dry = board_is_dry(ep["target_board"])
        if ep["scenario"] == "edit" and ep["prev_board"] is not None:
            init_user_msg = format_multi_turn_user_msg(ep["prev_board"], ep["u1"], fmt="sp_dsl")
            pr0 = prev_renders[i]
            d0 = env.composite_sound_matching_distance(pr0["audio"], pr0["metrics"], tr["audio"], tr["metrics"], tr["sr"], tr["act_sec"])
            init_phi = float(d0["phi"])
            init_metrics = pr0["metrics"]
            init_blocks = ep["prev_board"]["blocks"]
        else:
            init_user_msg = ep["u1"]
            init_phi = None
            init_metrics = None
            init_blocks = []

        inst_k = "bass" if "bass" in str(ep.get("instrument_family", "")).lower() else "guitar"
        if rag is not None:
            if ep["scenario"] == "edit" and init_blocks:
                c_nms = rag.retrieve_multiturn(ep["u1"], [b["plugin"] for b in init_blocks], instrument=inst_k, k_add=3, max_total=10)
            else:
                c_nms = rag.retrieve_scratch(ep["u1"], instrument=inst_k, k=scratch_k, include_l0=True)
            ep_sys = format_card_system_prompt(rag, c_nms, include_l0=True, max_knobs=6)
        else:
            ep_sys = sys_prompt

        states.append({
            "idx": i,
            "ep": ep,
            "tgt_render": tr,
            "tgt_emb": tgt_emb[i],
            "tgt_is_dry": tgt_is_dry,
            "msgs": [
                {"role": "system", "content": ep_sys},
                {"role": "user", "content": init_user_msg},
            ],
            "user_msgs_raw": [ep["u1"]],
            "done": False,
            "converged_turn": None,
            "turns": [],
            "last_phi": init_phi,
            "last_metrics": init_metrics,
            "last_blocks": init_blocks,
            "pending_axes": [],
            "pending_must_rem": [],
            "pending_overshoot": False,
        })

    # Interactive multi-turn rollout loop
    with ProcessPoolExecutor(max_workers=lv2_workers) as pool:
        for turn in range(1, max_turns + 1):
            active = [st for st in states if not st["done"]]
            if not active:
                break
            if v12_runner is not None:
                outs = [v12_runner.generate_greedy(st["msgs"][1:], max_new_tokens=640)[0] for st in active]
            else:
                outs = _generate_batch(model, tok, [st["msgs"] for st in active], batch_size=8 if use_cards else 16, max_new=640, max_len=4096 if use_cards else 2800)

            # Parse & render all active outputs in parallel
            parsed_boards: List[Optional[Dict[str, Any]]] = []
            dsl_strs: List[str] = []
            for txt in outs:
                b, _ = sp_dsl.extract_board_from_text(txt, allow_json_fallback=True)
                parsed_boards.append(b)
                dsl_strs.append(sp_dsl.extract_sp_dsl_code(txt) or "")

            r_jobs = [(j, parsed_boards[j], active[j]["ep"]["di_key"]) for j in range(len(active))]
            renders = dict(pool.map(_render_worker, r_jobs))

            # Batch CLAP embedding for valid renders
            valid_js = [j for j in range(len(active)) if renders[j].get("ok")]
            clap_sims: Dict[int, float] = {}
            if valid_js:
                embs = clap.embed_list([(renders[j]["audio"], renders[j]["sr"], renders[j]["act_sec"]) for j in valid_js])
                for k, j in enumerate(valid_js):
                    clap_sims[j] = float(np.dot(embs[k], active[j]["tgt_emb"]))

            # Score each turn & prepare user simulator requests
            user_reqs_qwen: List[Tuple[int, Dict[str, Any]]] = []
            user_reqs_astra: List[Tuple[int, Dict[str, Any]]] = []

            for j, st in enumerate(active):
                txt = outs[j]
                board = parsed_boards[j]
                rend = renders[j]
                tr = st["tgt_render"]
                m_cot = re.search(r"<think>(.*?)</think>", txt, flags=re.S)
                cot = m_cot.group(1).strip() if m_cot else ""
                blocks = board["blocks"] if (board and board.get("blocks")) else []
                plugins = [b["plugin"] for b in blocks]
                dead = bool(detect_dead_dry_blocks(blocks)) if blocks else False
                faith_ok = bool(cot) and (len(check_cot_faithfulness(cot, st["last_blocks"], blocks, active_vocab, host)) == 0) if blocks else False

                if not rend.get("ok"):
                    t_rec = {
                        "turn": turn, "lv2_ok": False, "phi": None, "clap": None,
                        "dir_score": None, "inverted": False, "dead_fx": dead, "cot_faithful": False,
                        "plugins": plugins, "dsl": dsl_strs[j], "user_followup": "", "satisfied": False,
                    }
                    st["turns"].append(t_rec)
                    st["done"] = True
                    continue

                d_gt = env.composite_sound_matching_distance(rend["audio"], rend["metrics"], tr["audio"], tr["metrics"], tr["sr"], tr["act_sec"])
                phi_cur = float(d_gt["phi"])
                aura = al.evaluate_pair_auraloss(rend["audio"], tr["audio"], sr=tr["sr"], align_lufs=True, target_lufs=-18.0, device="cpu")
                clap_cur = clap_sims.get(j)

                # Verify directional obedience to previous turn's LLM-User request
                dir_score, any_inv = None, False
                if turn >= 2 and st["last_metrics"] is not None and (st["pending_axes"] or st["pending_must_rem"]):
                    dir_score, any_inv = verify_phys_axes_obedience(
                        st["last_metrics"], rend["metrics"], st["pending_axes"], st["pending_must_rem"], plugins
                    )

                gap = compute_acoustic_gap(
                    rend["metrics"], tr["metrics"], phi_cur, clap_cur=clap_cur,
                    prev_metrics=st["last_metrics"], phi_prev=st["last_phi"],
                    cur_plugins=plugins, tgt_is_dry=st["tgt_is_dry"],
                    prev_expected_axes=st["pending_axes"] if turn >= 2 else None,
                )

                t_rec = {
                    "turn": turn,
                    "lv2_ok": True,
                    "phi": round(phi_cur, 4),
                    "mr_stft": round(float(aura["mr_stft"]), 4),
                    "mel_aw": round(float(aura["mel_aw"]), 4),
                    "clap": round(float(clap_cur), 4) if clap_cur is not None else None,
                    "dir_score": dir_score,
                    "inverted": any_inv,
                    "overshoot_turn": bool(st["pending_overshoot"]),
                    "overshoot_recovered": bool(st["pending_overshoot"] and st["last_phi"] is not None and phi_cur < st["last_phi"] - 0.005),
                    "dead_fx": dead,
                    "cot_faithful": faith_ok,
                    "plugins": plugins,
                    "dsl": dsl_strs[j],
                    "gap_satisfied": gap["satisfied"],
                    "dry_violated": bool(gap["must_remove_cats"]),
                    "user_followup": "",
                    "user_sat_score": None,
                    "satisfied": gap["satisfied"],
                }
                st["turns"].append(t_rec)

                # Update native full-context history with CLEAN SP-DSL (matching Qwen3 template & Web Studio)
                clean_dsl = sp_dsl.format_sp_dsl_fenced(sp_dsl.board_json_to_sp_dsl(board, omit_defaults=True))
                st["msgs"].append({"role": "assistant", "content": clean_dsl})
                st["last_phi"] = phi_cur
                st["last_metrics"] = rend["metrics"]
                st["last_blocks"] = blocks
                st["pending_axes"] = gap["expected_phys_axes"]
                st["pending_must_rem"] = gap["must_remove_cats"]
                st["pending_overshoot"] = bool(gap["overshot_axes"])

                if user_mode == "qwen":
                    if gap["satisfied"]:
                        st["done"] = True
                        st["converged_turn"] = turn
                    elif turn < max_turns:
                        user_reqs_qwen.append((j, {
                            "gap": gap,
                            "persona": st["ep"]["persona"],
                            "instrument": st["ep"]["instrument_family"],
                            "goal_desc": st["ep"]["goal_desc"],
                            "prev_user_msgs": st["user_msgs_raw"],
                            "turn_idx": turn,
                        }))
                else:
                    # Astra mode: ALWAYS ask Astra by ear (even on final turn so we get ear-judged final satisfaction!)
                    user_reqs_astra.append((j, {
                        "tgt_lr": tr["audio"],
                        "cur_lr": rend["audio"],
                        "sr": tr["sr"],
                        "act_sec": tr["act_sec"],
                        "instrument": st["ep"]["instrument_family"],
                        "goal_desc": st["ep"]["goal_desc"],
                        "prev_user_msgs": list(st["user_msgs_raw"]),
                        "turn_idx": turn,
                        "cache_key": f"astra_usr_{model_tag}_{st['ep']['episode_id']}_t{turn}",
                    }))

            # Run User Simulator calls in parallel
            if user_mode == "qwen" and user_reqs_qwen:
                assert qwen_user is not None
                fbs = qwen_user.generate_batch([req for _, req in user_reqs_qwen])
                for (j, _), fb in zip(user_reqs_qwen, fbs):
                    st = active[j]
                    st["turns"][-1]["user_followup"] = fb
                    st["user_msgs_raw"].append(fb)
                    st["msgs"].append({"role": "user", "content": fb})
                    if rag is not None:
                        inst_k = "bass" if "bass" in str(st["ep"].get("instrument_family", "")).lower() else "guitar"
                        c_nms = rag.retrieve_multiturn(fb, [b["plugin"] for b in st["last_blocks"]], instrument=inst_k, k_add=3, max_total=10)
                        st["msgs"][0] = {"role": "system", "content": format_card_system_prompt(rag, c_nms, include_l0=True, max_knobs=6)}
            elif user_mode == "astra" and user_reqs_astra:
                assert astra_user is not None
                def _call_a(item):
                    j, kw = item
                    return j, astra_user.respond_by_ear(**kw)
                with ThreadPoolExecutor(max_workers=4) as apool:
                    for j, resp in apool.map(_call_a, user_reqs_astra):
                        st = active[j]
                        st["turns"][-1]["user_followup"] = resp["user_followup"]
                        st["turns"][-1]["user_sat_score"] = resp["satisfaction_score"]
                        st["turns"][-1]["satisfied"] = resp["satisfied"]
                        if resp["satisfied"]:
                            st["done"] = True
                            st["converged_turn"] = turn
                        elif turn < max_turns:
                            st["user_msgs_raw"].append(resp["user_followup"])
                            st["msgs"].append({"role": "user", "content": resp["user_followup"]})
                            if rag is not None:
                                inst_k = "bass" if "bass" in str(st["ep"].get("instrument_family", "")).lower() else "guitar"
                                c_nms = rag.retrieve_multiturn(resp["user_followup"], [b["plugin"] for b in st["last_blocks"]], instrument=inst_k, k_add=3, max_total=10)
                                st["msgs"][0] = {"role": "system", "content": format_card_system_prompt(rag, c_nms, include_l0=True, max_knobs=6)}

    # Clean up GPU memory
    if v12_runner is not None:
        del v12_runner
    del model
    del clap
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Aggregate turn-by-turn & trajectory metrics (carry forward converged episodes into later turns)
    turn_stats: Dict[str, Any] = {}
    for t in range(1, max_turns + 1):
        phis, mrstfts, melaws, claps, sat_scores, dirs, invs = [], [], [], [], [], [], []
        for st in states:
            if not st["turns"]:
                continue
            # If converged earlier, carry forward final converged state to turn t
            rec = st["turns"][min(t - 1, len(st["turns"]) - 1)]
            if rec["lv2_ok"] and rec["phi"] is not None:
                phis.append(rec["phi"])
            if rec["lv2_ok"] and rec.get("mr_stft") is not None:
                mrstfts.append(rec["mr_stft"])
            if rec["lv2_ok"] and rec.get("mel_aw") is not None:
                melaws.append(rec["mel_aw"])
            if rec["lv2_ok"] and rec["clap"] is not None:
                claps.append(rec["clap"])
            if rec.get("user_sat_score") is not None:
                sat_scores.append(float(rec["user_sat_score"]))
            # Exact turn t obedience stats
            if len(st["turns"]) >= t and st["turns"][t - 1].get("dir_score") is not None:
                dirs.append(float(st["turns"][t - 1]["dir_score"]))
                invs.append(1.0 if st["turns"][t - 1]["inverted"] else 0.0)
        turn_stats[f"T{t}"] = {
            "mean_phi": round(float(np.mean(phis)), 4) if phis else None,
            "mean_mr_stft": round(float(np.mean(mrstfts)), 4) if mrstfts else None,
            "mean_mel_aw": round(float(np.mean(melaws)), 4) if melaws else None,
            "mean_clap": round(float(np.mean(claps)), 4) if claps else None,
            "mean_user_sat": round(float(np.mean(sat_scores)), 2) if sat_scores else None,
            "mean_dir_obey": round(float(np.mean(dirs)), 4) if dirs else None,
            "inv_rate_pct": round(float(np.mean(invs)) * 100.0, 2) if invs else None,
        }

    all_turns = [tr for st in states for tr in st["turns"]]
    n_ep = len(states)
    conv_eps = [st for st in states if st["converged_turn"] is not None or (st["turns"] and st["turns"][-1].get("phi") is not None and st["turns"][-1]["phi"] <= 0.14)]
    imp_eps = [st for st in states if len(st["turns"]) >= 2 and st["turns"][0].get("phi") is not None and st["turns"][-1].get("phi") is not None and st["turns"][-1]["phi"] < st["turns"][0]["phi"]]
    multi_eps = [st for st in states if len(st["turns"]) >= 2]
    ovs_turns = [tr for tr in all_turns if tr.get("overshoot_turn")]
    t1_plugins = [p for st in states if st["ep"]["scenario"] == "scratch" and st["turns"] for p in st["turns"][0].get("plugins", [])]

    summary = {
        "model_dir": model_dir,
        "user_mode": user_mode,
        "n_episodes": n_ep,
        "max_turns": max_turns,
        "elapsed_s": round(time.time() - t0, 1),
        "turn_curve": turn_stats,
        "convergence_at_final_pct": round(len(conv_eps) / max(1, n_ep) * 100.0, 2),
        "user_declared_satisfied_pct": round(sum(1 for st in states if st["converged_turn"] is not None) / max(1, n_ep) * 100.0, 2),
        "multi_turn_improved_pct": round(len(imp_eps) / max(1, len(multi_eps)) * 100.0, 2),
        "avg_turns_used": round(float(np.mean([len(st["turns"]) for st in states])), 2),
        "lv2_ok_pct": round(sum(1 for tr in all_turns if tr["lv2_ok"]) / max(1, len(all_turns)) * 100.0, 2),
        "dead_fx_pct": round(sum(1 for tr in all_turns if tr["dead_fx"]) / max(1, len(all_turns)) * 100.0, 2),
        "cot_faithful_pct": round(sum(1 for tr in all_turns if tr["cot_faithful"]) / max(1, len(all_turns)) * 100.0, 2),
        "overshoot_recovery_pct": round(sum(1 for tr in ovs_turns if tr.get("overshoot_recovered")) / max(1, len(ovs_turns)) * 100.0, 2) if ovs_turns else None,
        "scratch_t1_unique_plugins": len(set(t1_plugins)),
        "episodes": [
            {
                "episode_id": st["ep"]["episode_id"],
                "scenario": st["ep"]["scenario"],
                "converged_turn": st["converged_turn"],
                "turns": [
                    {k: v for k, v in tr.items() if k != "plugins"}
                    for tr in st["turns"]
                ],
            }
            for st in states
        ],
    }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--model-tag", default="v8_1_grpo")
    ap.add_argument("--user-mode", choices=["qwen", "astra"], default="qwen")
    ap.add_argument("--n-scratch", type=int, default=24)
    ap.add_argument("--n-edit", type=int, default=24)
    ap.add_argument("--max-turns", type=int, default=3)
    ap.add_argument("--policy-device", default="cuda:0")
    ap.add_argument("--clap-device", default="cuda:1")
    ap.add_argument("--lv2-workers", type=int, default=8)
    ap.add_argument("--use-cards", action="store_true")
    ap.add_argument("--full-catalog-v12", action="store_true")
    ap.add_argument("--full-catalog-v13", action="store_true")
    ap.add_argument("--card-dir", default=str(ROOT / "card_pipeline/out/cards_v2"))
    ap.add_argument("--scratch-k", type=int, default=9)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    eps = build_unseen_episodes(
        ROOT / "dataset/v8_multiturn_sp_dsl/test_single_turn.jsonl",
        ROOT / "dataset/v8_multiturn_sp_dsl/test_multi_turn.jsonl",
        n_scratch=args.n_scratch,
        n_edit=args.n_edit,
    )
    res = run_interactive_eval(
        model_dir=args.model_dir,
        episodes=eps,
        user_mode=args.user_mode,
        max_turns=args.max_turns,
        policy_device=args.policy_device,
        clap_device=args.clap_device,
        lv2_workers=args.lv2_workers,
        model_tag=args.model_tag,
        use_cards=args.use_cards,
        card_dir=args.card_dir,
        scratch_k=args.scratch_k,
        full_catalog_v12=args.full_catalog_v12,
        full_catalog_v13=args.full_catalog_v13,
    )
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    # Print compact table
    short = {k: v for k, v in res.items() if k != "episodes"}
    print(json.dumps(short, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
