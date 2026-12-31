#!/usr/bin/env python3
"""Stage-3 (v2): Physical-Primary, Cross-DI Dual-Evaluated GRPO for `PedaLM-Ear-0.6B-v2`.

Fixes ALL root causes of GRPO v1 regression:
  1. Physical-Primary Reward (~75% physical exact-DI acoustic fidelity + ~20% upgraded FXEncoderV3):
       R = 2.2 * exp(-0.55 * Mean_2DI_SD_Mel_AW)
         + 1.2 * exp(-0.22 * Mean_2DI_LTAS_MAE_dB)
         + 0.6 * exp(-0.35 * Dyn_Tail_Stereo_Err)
         + 0.9 * Frozen_FXEncoderV3_Cos
         + 0.35 * Slot_F1
         - RareFX_Hallucination_Penalty (blocks spurious dm-GrainDelay / AutoWah / Phaser!)
  2. Cross-DI Dual-Evaluation:
       Every rollout is rendered on TWO distinct DIs (di_0 & di_1), preventing single-DI
       parameter overfitting!
  3. Multi-View Input Sampling (v0 clean + v1 clean + v2deg sep/multi-guitar panning):
       Directly hardens policy against Regime 3 & Regime 4 separation/panning artifacts.
  4. Stronger KL Anchor (`kl_beta=0.07`, `temp=0.75`) so GRPO strictly improves upon SFT v2.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

ROOT = Path("/data/local/guitar_oia_train")
for _p in (ROOT / "audio_match", ROOT / "lv2_env"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audio_features as af  # type: ignore
import auraloss_full as al  # type: ignore
import lv2_engine_linux as eng  # type: ignore
import sp_dsl  # type: ignore
from train_fx_encoder import GuitarFXEncoderV2  # type: ignore
from train_pedalm_ear import (  # type: ignore
    SYSTEM_PROMPT,
    load_pedalm_ear_checkpoint,
    save_pedalm_ear_checkpoint,
)
from train_grpo_ear import (  # type: ignore
    DI_MANIFEST_PATH,
    PROFILES_PATH,
    _has_dsl_loop,
    _set_f1,
    compute_completion_token_logprobs,
)

DEFAULT_DATA_V2 = ROOT / "dataset/audio_match_v2/dataset_v2"
DEFAULT_SFT_V2 = ROOT / "checkpoints/pedalm_ear_0.6b_v2/best"
DEFAULT_FX_V3 = ROOT / "checkpoints/guitar_fx_encoder_v3/guitar_fx_encoder_v3_best.pt"
DEFAULT_OUT_GRPO_V2 = ROOT / "checkpoints/pedalm_ear_0.6b_grpo_v2"

EXOTIC_FX_PLUGINS = {
    "dm-GrainDelay", "AutoWah", "GxQuack", "Shiroverb", "dm-ReverseReverb",
    "CapsPhaserII", "TapTremolo", "MdaDetune", "dm-Octaver", "TapReflector",
}

_W_ENGINE: Optional[eng.LV2LinuxEngine] = None
_W_DIS: Dict[str, np.ndarray] = {}
_W_CAT: Dict[str, Dict[str, Any]] = {}


def _init_worker_v2() -> None:
    global _W_ENGINE, _W_DIS, _W_CAT
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    _W_ENGINE = eng.LV2LinuxEngine(sample_rate=af.SR, force_rebuild=False)
    profs = [json.loads(l) for l in PROFILES_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    _W_CAT = {str(p["name"]): p for p in profs}
    man = json.loads(DI_MANIFEST_PATH.read_text(encoding="utf-8"))
    for _, items in man["splits"].items():
        for it in items:
            x, _ = sf.read(it["abs_path"], always_2d=True, dtype="float32")
            _W_DIS[it["tag"]] = af.ensure_stereo_2xN(x, target_len=af.TOT_SAMPLES)


def _render_rollout_dual_di(task: Tuple[str, Dict[str, Any], List[str], List[float], List[str]]) -> Dict[str, Any]:
    """Render candidate & GT on TWO distinct DIs for anti-overfit cross-DI physical reward."""
    text, gt_board, di_tags, gains_db, gt_slots = task
    assert _W_ENGINE is not None
    if _has_dsl_loop(text):
        return {"ok": False, "reason": "loop"}
    try:
        board, _ = sp_dsl.extract_board_from_text(text)
        if board is None:
            return {"ok": False, "reason": "parse_fail"}
        blks = board.get("blocks") or [n for n in (board.get("nodes") or []) if n.get("kind", "fx") == "fx"]
        if not blks or len(blks) > 8:
            return {"ok": False, "reason": "empty_or_too_long"}

        pred_slots = set()
        pred_names = set()
        for b in blks:
            nm = str(b.get("plugin", ""))
            if nm not in _W_CAT:
                return {"ok": False, "reason": f"unknown:{nm}"}
            _W_ENGINE.resolve(b.get("uri") or nm)
            pred_names.add(nm)
            sl = str(_W_CAT[nm].get("slot", ""))
            if sl:
                pred_slots.add(sl)

        gt_names = {str(b.get("plugin", "")) for b in (gt_board.get("blocks") or [])}
        # Count unprompted exotic FX hallucinations
        spurious_exotic = len((pred_names & EXOTIC_FX_PLUGINS) - gt_names)

        pred_wavs, gt_wavs = [], []
        ltas_l, crest_l, stereo_l, tail_l = [], [], [], []
        mel_p_first, mel_g_first = None, None

        for di_tag, gdb in zip(di_tags[:2], gains_db[:2]):
            di_lr = _W_DIS.get(di_tag)
            if di_lr is None:
                di_lr = next(iter(_W_DIS.values()))
            x = di_lr if abs(gdb) < 1e-4 else (di_lr * float(10.0 ** (gdb / 20.0))).astype(np.float32)

            yp = _W_ENGINE.run_dag(board, x) if (board.get("nodes") and board.get("edges")) else _W_ENGINE.run_serial_chain(blks, x)
            pp = af.extract_acoustic_profile(yp, sr=af.SR)
            if not pp["valid"]:
                return {"ok": False, "reason": "invalid_audio"}
            yg = _W_ENGINE.run_serial_chain(gt_board.get("blocks") or [], x)
            yp_n = af.loudness_norm_body_stereo(yp, sr=af.SR)
            yg_n = af.loudness_norm_body_stereo(yg, sr=af.SR)

            _, ac = af.content_invariant_acoustic_loss(yp_n, yg_n, sr=af.SR)
            ltas_l.append(float(ac["ltas_mae_db"]))
            crest_l.append(float(ac["crest_err_db"]))
            stereo_l.append(float(ac["stereo_err"]))
            tail_l.append(float(ac["tail_err"]))
            pred_wavs.append(yp_n)
            gt_wavs.append(yg_n)
            if mel_p_first is None:
                mel_p_first = af.audio_to_stereo_logmel(yp_n, sr=af.SR, as_fp16=True)
                mel_g_first = af.audio_to_stereo_logmel(yg_n, sr=af.SR, as_fp16=True)

        return {
            "ok": True,
            "pred_wavs": pred_wavs,
            "gt_wavs": gt_wavs,
            "mel_p": mel_p_first,
            "mel_g": mel_g_first,
            "ltas_mae_db": float(np.mean(ltas_l)),
            "crest_err_db": float(np.mean(crest_l)),
            "stereo_err": float(np.mean(stereo_l)),
            "tail_err": float(np.mean(tail_l)),
            "slot_f1": float(_set_f1(pred_slots, set(gt_slots))),
            "spurious_exotic": int(spurious_exotic),
        }
    except Exception as e:
        return {"ok": False, "reason": str(e)[:80]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_V2))
    ap.add_argument("--sft-ckpt", default=str(DEFAULT_SFT_V2))
    ap.add_argument("--fx-ckpt", default=str(DEFAULT_FX_V3))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_GRPO_V2))
    ap.add_argument("--steps", type=int, default=140)
    ap.add_argument("--prompts-per-step", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--lr", type=float, default=4e-6)
    ap.add_argument("--kl-beta", type=float, default=0.07)
    ap.add_argument("--clip-eps", type=float, default=0.18)
    ap.add_argument("--temperature", type=float, default=0.75)
    ap.add_argument("--max-new-tokens", type=int, default=360)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--save-every", type=int, default=45)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[GRPO-Ear-v2] Loading SFT v2 policy & ref from {args.sft_ckpt} on {device}...", flush=True)
    policy, tokenizer = load_pedalm_ear_checkpoint(Path(args.sft_ckpt), device=device, torch_dtype=torch.bfloat16)
    ref_model, _ = load_pedalm_ear_checkpoint(Path(args.sft_ckpt), device=device, torch_dtype=torch.bfloat16)
    for p in ref_model.parameters():
        p.requires_grad = False
    ref_model.eval()

    for p in policy.audio_encoder.parameters():
        p.requires_grad = False
    for p in policy.projector.parameters():
        p.requires_grad = True
    for p in policy.llm.parameters():
        p.requires_grad = True
    policy.llm.gradient_checkpointing_enable()

    fx_reward_enc = GuitarFXEncoderV2().to(device).eval()
    fx_ck = torch.load(args.fx_ckpt, map_location="cpu", weights_only=False)
    fx_reward_enc.load_state_dict(fx_ck["state_dict"], strict=True)
    for p in fx_reward_enc.parameters():
        p.requires_grad = False

    sd_mel_loss_fn = al.SumAndDifferenceSTFTLoss(
        fft_sizes=(256, 512, 1024, 2048),
        sample_rate=af.SR,
        scale="mel",
        n_bins=128,
        perceptual_weighting=True,
        w_sum=0.70,
        w_diff=0.30,
    ).to(device)

    v0_mels = np.load(str(data_dir / "train_v0.npy"), mmap_mode="r")
    v1_mels = np.load(str(data_dir / "train_v1.npy"), mmap_mode="r")
    v2_mels = np.load(str(data_dir / "train_v2deg.npy"), mmap_mode="r")
    metas = [json.loads(l) for l in (data_dir / "train_meta.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    prefix_str = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n<|audio_start|>"
    prefix_ids = tokenizer(prefix_str, add_special_tokens=False, return_tensors="pt")["input_ids"].squeeze(0).to(device)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    eos_id = int(tokenizer.eos_token_id)

    opt = torch.optim.AdamW(
        [
            {"params": policy.llm.parameters(), "lr": args.lr},
            {"params": policy.projector.parameters(), "lr": args.lr * 2.0},
        ],
        weight_decay=0.01,
    )

    pool = ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker_v2)
    history: List[Dict[str, Any]] = []
    best_rolling_r = -1e9
    recent_rs: List[float] = []
    t0 = time.time()

    try:
        for step in range(1, args.steps + 1):
            t_st = time.time()
            prog = (step - 1) / max(1, args.steps - 1)
            lr_mult = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))
            opt.param_groups[0]["lr"] = args.lr * lr_mult
            opt.param_groups[1]["lr"] = args.lr * 2.0 * lr_mult

            chosen_idxs = random.sample(range(len(metas)), args.prompts_per_step)
            rollout_groups = []
            lv2_tasks = []

            policy.eval()
            policy.llm.gradient_checkpointing_disable()
            with torch.no_grad():
                for bi in chosen_idxs:
                    m = metas[bi]
                    # Sample input view: 30% v0 clean, 30% v1 clean, 40% v2deg (BS-RoFormer + panning!)
                    r_v = random.random()
                    if r_v < 0.30:
                        mel_np = np.array(v0_mels[bi], dtype=np.float32)
                    elif r_v < 0.60:
                        mel_np = np.array(v1_mels[bi], dtype=np.float32)
                    else:
                        mel_np = np.array(v2_mels[bi], dtype=np.float32)

                    inst = m.get("instrument", "electric guitar")
                    suf_str = (
                        f"<|audio_end|>\nInstrument: {inst}\n"
                        f"Match the target tone into a canonical LV2/AIDA-X SP-DSL pedalboard chain."
                        f"<|im_end|>\n<|im_start|>assistant\n"
                    )
                    prompt_suf_ids = tokenizer(suf_str, add_special_tokens=False, return_tensors="pt")["input_ids"].squeeze(0).to(device)
                    mel_t = torch.from_numpy(mel_np).unsqueeze(0).to(device)

                    mel_g = mel_t.expand(args.group_size, -1, -1, -1)
                    suf_g = prompt_suf_ids.unsqueeze(0).expand(args.group_size, -1)
                    msk_g = torch.ones_like(suf_g)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        inp_emb, attn_m, _, _ = policy.build_multimodal_inputs(mel_g, prefix_ids, suf_g, msk_g, None)
                        gen_ids = policy.llm.generate(
                            inputs_embeds=inp_emb,
                            attention_mask=attn_m,
                            max_new_tokens=args.max_new_tokens,
                            do_sample=True,
                            temperature=args.temperature,
                            top_p=0.90,
                            pad_token_id=pad_id,
                            eos_token_id=eos_id,
                        )
                    texts = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
                    comp_mask = torch.zeros_like(gen_ids, dtype=torch.long)
                    for gi in range(args.group_size):
                        row = gen_ids[gi].tolist()
                        end = len(row)
                        for pos_k, tid in enumerate(row):
                            if tid == eos_id:
                                end = pos_k + 1
                                break
                        comp_mask[gi, :end] = 1

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        old_lp = compute_completion_token_logprobs(policy, mel_t, prefix_ids, prompt_suf_ids, gen_ids, comp_mask)
                        ref_lp = compute_completion_token_logprobs(ref_model, mel_t, prefix_ids, prompt_suf_ids, gen_ids, comp_mask)

                    rollout_groups.append({
                        "bi": bi,
                        "mel_t": mel_t,
                        "prompt_suf_ids": prompt_suf_ids,
                        "gen_ids": gen_ids,
                        "comp_mask": comp_mask,
                        "old_lp": old_lp.detach(),
                        "ref_lp": ref_lp.detach(),
                    })
                    for txt in texts:
                        lv2_tasks.append((txt, m["board"], m["di_tags"][:2], m["gains_db"][:2], m["slots"]))

            lv2_res = list(pool.map(_render_rollout_dual_di, lv2_tasks))

            rewards_all: List[float] = []
            exec_cnt = 0
            fx_list, aura_list, ltas_list = [], [], []
            with torch.no_grad():
                ok_idx = [i for i, r in enumerate(lv2_res) if r.get("ok")]
                fx_scores: Dict[int, float] = {}
                if ok_idx:
                    mp = np.stack([lv2_res[i]["mel_p"].astype(np.float32) for i in ok_idx], axis=0)
                    mg = np.stack([lv2_res[i]["mel_g"].astype(np.float32) for i in ok_idx], axis=0)
                    zp = fx_reward_enc(torch.from_numpy(mp).to(device))["emb"]
                    zg = fx_reward_enc(torch.from_numpy(mg).to(device))["emb"]
                    cos = (zp * zg).sum(dim=-1).cpu().tolist()
                    for idx_k, cval in zip(ok_idx, cos):
                        fx_scores[idx_k] = float(cval)

                for i, r in enumerate(lv2_res):
                    if not r.get("ok"):
                        rewards_all.append(-1.5)
                        continue
                    exec_cnt += 1
                    sd_vals = []
                    for wp_np, wg_np in zip(r["pred_wavs"], r["gt_wavs"]):
                        wp = torch.from_numpy(wp_np).unsqueeze(0).to(device)
                        wg = torch.from_numpy(wg_np).unsqueeze(0).to(device)
                        sd_vals.append(float(sd_mel_loss_fn(wp, wg).item()))
                    sd_mel = float(np.mean(sd_vals))
                    fxc = fx_scores[i]
                    ltas = r["ltas_mae_db"]
                    dyn_space_err = 0.5 * r["crest_err_db"] + 3.0 * r["stereo_err"] + 0.8 * r["tail_err"]
                    sf1 = r["slot_f1"]
                    exotic_pen = 0.55 * min(2, r["spurious_exotic"])

                    # Physical-primary reward (75%+ exact acoustic metrics, 20% FXEncoderV3)
                    rew = (
                        2.2 * math.exp(-0.55 * sd_mel)
                        + 1.2 * math.exp(-0.22 * ltas)
                        + 0.6 * math.exp(-0.35 * dyn_space_err)
                        + 0.9 * max(0.0, fxc)
                        + 0.35 * sf1
                        - exotic_pen
                    )
                    rewards_all.append(float(rew))
                    fx_list.append(fxc)
                    aura_list.append(sd_mel)
                    ltas_list.append(ltas)

            policy.train()
            policy.audio_encoder.eval()
            policy.llm.gradient_checkpointing_enable()
            opt.zero_grad(set_to_none=True)

            tot_kl = 0.0
            active_groups = 0
            for gi_grp, grp in enumerate(rollout_groups):
                rs = np.array(rewards_all[gi_grp * args.group_size : (gi_grp + 1) * args.group_size], dtype=np.float32)
                std = float(np.std(rs))
                if std < 1e-4:
                    continue
                adv = (rs - float(np.mean(rs))) / (std + 1e-4)
                adv_t = torch.from_numpy(adv).to(device)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    new_lp = compute_completion_token_logprobs(
                        policy, grp["mel_t"], prefix_ids, grp["prompt_suf_ids"], grp["gen_ids"], grp["comp_mask"]
                    )
                msk = grp["comp_mask"].float()
                denom = msk.sum(dim=-1).clamp(min=1.0)
                ratio = torch.exp((new_lp - grp["old_lp"]).clamp(-10.0, 10.0))
                surr1 = ratio * adv_t.unsqueeze(-1)
                surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv_t.unsqueeze(-1)
                pg_loss = (-torch.minimum(surr1, surr2) * msk).sum(dim=-1).div(denom).mean()

                log_r = (grp["ref_lp"] - new_lp).clamp(-10.0, 10.0)
                kl_loss = ((torch.exp(log_r) - log_r - 1.0) * msk).sum(dim=-1).div(denom).mean()

                loss = (pg_loss + args.kl_beta * kl_loss) / max(args.prompts_per_step, 1)
                loss.backward()
                tot_kl += float(kl_loss.item())
                active_groups += 1

            if active_groups > 0:
                torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad], 1.0)
                opt.step()

            mean_r = float(np.mean(rewards_all))
            recent_rs.append(mean_r)
            if len(recent_rs) > 15:
                recent_rs.pop(0)
            roll_r = float(np.mean(recent_rs))

            rec = {
                "step": step,
                "mean_r": round(mean_r, 4),
                "roll15_r": round(roll_r, 4),
                "exec_pct": round(100.0 * exec_cnt / max(len(lv2_res), 1), 1),
                "fx_cos": round(float(np.mean(fx_list)), 4) if fx_list else 0.0,
                "sd_mel_aw": round(float(np.mean(aura_list)), 4) if aura_list else 0.0,
                "ltas_mae": round(float(np.mean(ltas_list)), 3) if ltas_list else 0.0,
                "kl": round(tot_kl / max(active_groups, 1), 4),
                "step_s": round(time.time() - t_st, 1),
                "elapsed_s": round(time.time() - t0, 1),
            }
            history.append(rec)
            if step % 5 == 0 or step == 1 or step == args.steps:
                print(
                    f"[GRPOv2 {step:03d}/{args.steps}] R={rec['mean_r']:.3f} (roll15={rec['roll15_r']:.3f}) | "
                    f"Exec={rec['exec_pct']:.1f}% | SD-Mel={rec['sd_mel_aw']:.3f} LTAS={rec['ltas_mae']:.2f}dB "
                    f"FX={rec['fx_cos']:.3f} | KL={rec['kl']:.4f} ({rec['step_s']:.1f}s/st, tot {rec['elapsed_s']:.0f}s)",
                    flush=True,
                )
            if step >= 20 and roll_r > best_rolling_r:
                best_rolling_r = roll_r
                save_pedalm_ear_checkpoint(policy, tokenizer, out_dir / "best", rec)
            if step % args.save_every == 0:
                save_pedalm_ear_checkpoint(policy, tokenizer, out_dir / f"ckpt_step{step}", rec)

        save_pedalm_ear_checkpoint(policy, tokenizer, out_dir / "final", history[-1] if history else {})
        (out_dir / "grpo_log.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"\nDONE GRPO-Ear-v2 -> {out_dir / 'best'} (best_roll15_r={best_rolling_r:.4f})", flush=True)
    finally:
        pool.shutdown(wait=False)


if __name__ == "__main__":
    main()
