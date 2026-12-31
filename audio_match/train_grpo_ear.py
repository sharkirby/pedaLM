#!/usr/bin/env python3
"""Stage-3 Closed-Loop Audio-Reward GRPO for `PedaLM-Ear-0.6B`.

Solves the many-to-one acoustic equivalence problem of pure SFT:
  Pure SFT penalizes acoustically identical chains that use different equivalent pedals/amps.
  Audio-Reward GRPO samples G=6 complete SP-DSL chains per audio input, renders every
  candidate on the REAL C/C++ 48 kHz stereo LV2 + AIDA-X engine across 16 CPU workers,
  and optimizes a pure perceptual audio reward:
    R = 2.2 * Frozen_GuitarFXEncoderV2_Cos(y_pred, y_gt)
      + 1.5 * exp(-0.55 * Auraloss_SD_Mel_AW(y_pred, y_gt))
      + 0.8 * exp(-0.25 * LTAS_MAE_dB(y_pred, y_gt))
      + 0.3 * Slot_F1(pred_slots, gt_slots)
  (Invalid/unexecutable/loop chains receive R = -1.5.)

Updates `Qwen3-0.6B` LLM + `AudioToQwenProjector` with clipped GRPO + KL anchor against
the Stage-2 SFT reference policy while keeping `GuitarFXEncoderV2` frozen for stability.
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
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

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
    PedaLMEarModel,
    load_pedalm_ear_checkpoint,
    save_pedalm_ear_checkpoint,
)

PROFILES_PATH = ROOT / "card_pipeline/out/cards_v3_3_140/profiles_psycho.jsonl"
DI_MANIFEST_PATH = ROOT / "dataset/audio_match_v1/di_bank_split/manifest.json"
DEFAULT_DATA_DIR = ROOT / "dataset/audio_match_v1/dataset_v1"
DEFAULT_SFT_CKPT = ROOT / "checkpoints/pedalm_ear_0.6b_v1/best"
DEFAULT_FX_CKPT = ROOT / "checkpoints/guitar_fx_encoder_v2/guitar_fx_encoder_v2_best.pt"
DEFAULT_OUT_DIR = ROOT / "checkpoints/pedalm_ear_0.6b_grpo_v1"


# =============================================================================
# Parallel CPU Worker Pool: Parse SP-DSL + Render Candidate & GT on Exact DI
# =============================================================================
_W_ENGINE: Optional[eng.LV2LinuxEngine] = None
_W_DIS: Dict[str, np.ndarray] = {}
_W_CAT: Dict[str, Dict[str, Any]] = {}


def _init_grpo_worker() -> None:
    global _W_ENGINE, _W_DIS, _W_CAT
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    _W_ENGINE = eng.LV2LinuxEngine(sample_rate=af.SR, force_rebuild=False)
    profs = [json.loads(l) for l in PROFILES_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    _W_CAT = {str(p["name"]): p for p in profs}
    man = json.loads(DI_MANIFEST_PATH.read_text(encoding="utf-8"))
    for sp, items in man["splits"].items():
        for it in items:
            x, _ = sf.read(it["abs_path"], always_2d=True, dtype="float32")
            _W_DIS[it["tag"]] = af.ensure_stereo_2xN(x, target_len=af.TOT_SAMPLES)


def _has_dsl_loop(text: str) -> bool:
    dsl = sp_dsl.extract_sp_dsl_code(text) or ""
    lines = [l.strip() for l in dsl.splitlines() if l.strip()]
    if not lines or len(lines) > 8:
        return True
    if len(lines) >= 2 and len(set(lines)) < len(lines):
        return True
    plugs = [re.match(r"^([A-Za-z0-9_\-]+)\s*\(", l).group(1) for l in lines if re.match(r"^([A-Za-z0-9_\-]+)\s*\(", l)]
    if len(plugs) >= 2 and len(set(plugs)) < len(plugs):
        return True
    return False


def _set_f1(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return 2.0 * len(a & b) / (len(a) + len(b))


def _render_rollout_worker(task: Tuple[str, Dict[str, Any], str, float, List[str]]) -> Dict[str, Any]:
    """Parse candidate SP-DSL, execute on real LV2+AIDA-X engine, compute audio features & mel."""
    text, gt_board, di_tag, gain_db, gt_slots = task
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
        for b in blks:
            nm = str(b.get("plugin", ""))
            if nm not in _W_CAT:
                return {"ok": False, "reason": f"unknown_plugin:{nm}"}
            _W_ENGINE.resolve(b.get("uri") or nm)
            sl = str(_W_CAT[nm].get("slot", ""))
            if sl:
                pred_slots.add(sl)

        di_lr = _W_DIS.get(di_tag)
        if di_lr is None:
            di_lr = next(iter(_W_DIS.values()))
        x = di_lr if abs(gain_db) < 1e-4 else (di_lr * float(10.0 ** (gain_db / 20.0))).astype(np.float32)

        y_pred = _W_ENGINE.run_dag(board, x) if (board.get("nodes") and board.get("edges")) else _W_ENGINE.run_serial_chain(blks, x)
        prof_p = af.extract_acoustic_profile(y_pred, sr=af.SR)
        if not prof_p["valid"]:
            return {"ok": False, "reason": "invalid_audio"}

        y_gt = _W_ENGINE.run_serial_chain(gt_board.get("blocks") or [], x)
        y_pred_n = af.loudness_norm_body_stereo(y_pred, sr=af.SR)
        y_gt_n = af.loudness_norm_body_stereo(y_gt, sr=af.SR)

        _, ac = af.content_invariant_acoustic_loss(y_pred_n, y_gt_n, sr=af.SR)
        mel_p = af.audio_to_stereo_logmel(y_pred_n, sr=af.SR, as_fp16=True)
        mel_g = af.audio_to_stereo_logmel(y_gt_n, sr=af.SR, as_fp16=True)

        return {
            "ok": True,
            "pred_wav": y_pred_n,
            "gt_wav": y_gt_n,
            "mel_p": mel_p,
            "mel_g": mel_g,
            "ltas_mae_db": float(ac["ltas_mae_db"]),
            "crest_err_db": float(ac["crest_err_db"]),
            "stereo_err": float(ac["stereo_err"]),
            "slot_f1": float(_set_f1(pred_slots, set(gt_slots))),
        }
    except Exception as e:
        return {"ok": False, "reason": str(e)[:80]}


def compute_completion_token_logprobs(
    model: PedaLMEarModel,
    mel: torch.Tensor,
    prefix_ids: torch.Tensor,
    prompt_suf_ids: torch.Tensor,
    comp_ids: torch.Tensor,
    comp_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute per-token log-probabilities for completion tokens `(N, C)` under multimodal inputs."""
    N = comp_ids.size(0)
    if mel.size(0) == 1 and N > 1:
        mel = mel.expand(N, -1, -1, -1)
    if prompt_suf_ids.ndim == 1:
        prompt_suf_ids = prompt_suf_ids.unsqueeze(0).expand(N, -1)

    P_suf = prompt_suf_ids.size(1)
    full_suf_ids = torch.cat([prompt_suf_ids, comp_ids], dim=1)  # (N, P_suf + C)
    full_suf_mask = torch.cat(
        [torch.ones((N, P_suf), dtype=comp_mask.dtype, device=comp_mask.device), comp_mask],
        dim=1,
    )
    inputs_embeds, attn_mask, _, _ = model.build_multimodal_inputs(
        mel, prefix_ids, full_suf_ids, full_suf_mask, suffix_labels=None
    )
    out = model.llm(inputs_embeds=inputs_embeds, attention_mask=attn_mask, use_cache=False)
    logits = out.logits  # (N, L_fixed + P_suf + C, V)
    n_fixed = prefix_ids.numel() + model.n_audio_tokens
    comp_start = n_fixed + P_suf
    # Token at position `comp_start + j` is predicted by logit at `comp_start + j - 1`
    comp_logits = logits[:, comp_start - 1 : comp_start - 1 + comp_ids.size(1), :].float()  # (N, C, V)
    log_probs = F.log_softmax(comp_logits, dim=-1)
    tok_lp = log_probs.gather(dim=-1, index=comp_ids.unsqueeze(-1)).squeeze(-1)  # (N, C)
    return tok_lp * comp_mask.float()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--sft-ckpt", default=str(DEFAULT_SFT_CKPT))
    ap.add_argument("--fx-ckpt", default=str(DEFAULT_FX_CKPT))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--prompts-per-step", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--clip-eps", type=float, default=0.20)
    ap.add_argument("--temperature", type=float, default=0.82)
    ap.add_argument("--max-new-tokens", type=int, default=360)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--save-every", type=int, default=40)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[GRPO-Ear] Loading policy & frozen ref from {args.sft_ckpt} on {device}...", flush=True)
    policy, tokenizer = load_pedalm_ear_checkpoint(Path(args.sft_ckpt), device=device, torch_dtype=torch.bfloat16)
    ref_model, _ = load_pedalm_ear_checkpoint(Path(args.sft_ckpt), device=device, torch_dtype=torch.bfloat16)
    for p in ref_model.parameters():
        p.requires_grad = False
    ref_model.eval()

    # Keep policy audio_encoder frozen for stability & speed; train LLM + Projector!
    for p in policy.audio_encoder.parameters():
        p.requires_grad = False
    for p in policy.projector.parameters():
        p.requires_grad = True
    for p in policy.llm.parameters():
        p.requires_grad = True
    policy.llm.gradient_checkpointing_enable()

    # Frozen Stage-1 Contrastive GuitarFXEncoderV2 + GPU Auraloss SD-Mel-AW Evaluator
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

    # Load train pool (memmap)
    anc_mels = np.load(str(data_dir / "train_anc.npy"), mmap_mode="r")
    pos_mels = np.load(str(data_dir / "train_pos.npy"), mmap_mode="r")
    metas = [json.loads(l) for l in (data_dir / "train_meta.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    prefix_str = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n<|audio_start|>"
    prefix_ids = tokenizer(prefix_str, add_special_tokens=False, return_tensors="pt")["input_ids"].squeeze(0).to(device)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    eos_id = int(tokenizer.eos_token_id)

    opt = torch.optim.AdamW(
        [
            {"params": policy.llm.parameters(), "lr": args.lr},
            {"params": policy.projector.parameters(), "lr": args.lr * 2.5},
        ],
        weight_decay=0.01,
    )

    pool = ProcessPoolExecutor(max_workers=args.workers, initializer=_init_grpo_worker)
    history: List[Dict[str, Any]] = []
    best_rolling_r = -1e9
    recent_rs: List[float] = []
    t0 = time.time()

    print(
        f"[GRPO-Ear] Starting {args.steps} steps ({args.prompts_per_step} prompts x G={args.group_size} = "
        f"{args.prompts_per_step * args.group_size} rollouts/step) on {len(metas)} train boards...",
        flush=True,
    )

    try:
        for step in range(1, args.steps + 1):
            t_st = time.time()
            # Cosine LR decay
            prog = (step - 1) / max(1, args.steps - 1)
            lr_mult = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))
            opt.param_groups[0]["lr"] = args.lr * lr_mult
            opt.param_groups[1]["lr"] = args.lr * 2.5 * lr_mult

            chosen_idxs = random.sample(range(len(metas)), args.prompts_per_step)
            rollout_groups = []
            lv2_tasks = []

            # 1) Online rollout generation (eval mode, no grad)
            policy.eval()
            policy.llm.gradient_checkpointing_disable()
            with torch.no_grad():
                for bi in chosen_idxs:
                    m = metas[bi]
                    use_pos = random.random() < 0.50
                    mel_np = np.array(pos_mels[bi] if use_pos else anc_mels[bi], dtype=np.float32)
                    di_tag = m["di_pos"] if use_pos else m["di_anc"]
                    gain_db = float(m["gain_pos_db"] if use_pos else m["gain_anc_db"])
                    inst = m.get("instrument", "electric guitar")

                    suf_str = (
                        f"<|audio_end|>\nInstrument: {inst}\n"
                        f"Match the target tone into a canonical LV2/AIDA-X SP-DSL pedalboard chain."
                        f"<|im_end|>\n<|im_start|>assistant\n"
                    )
                    prompt_suf_ids = tokenizer(suf_str, add_special_tokens=False, return_tensors="pt")["input_ids"].squeeze(0).to(device)
                    mel_t = torch.from_numpy(mel_np).unsqueeze(0).to(device)  # (1, 2, 128, 360)

                    # Expand to G candidates for batched generation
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
                            top_p=0.92,
                            pad_token_id=pad_id,
                            eos_token_id=eos_id,
                        )
                    # Decode & build completion mask (up to and including first EOS)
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

                    # Reference & old-policy log-probs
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
                        "texts": texts,
                    })
                    for txt in texts:
                        lv2_tasks.append((txt, m["board"], di_tag, gain_db, m["slots"]))

            # 2) Parallel CPU LV2 + AIDA-X rendering for all P*G rollouts
            lv2_res = list(pool.map(_render_rollout_worker, lv2_tasks))

            # 3) Batch GPU scoring: Frozen GuitarFXEncoderV2 + Auraloss SD-Mel-AW + LTAS + Slot F1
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
                    wp = torch.from_numpy(r["pred_wav"]).unsqueeze(0).to(device)
                    wg = torch.from_numpy(r["gt_wav"]).unsqueeze(0).to(device)
                    sd_mel = float(sd_mel_loss_fn(wp, wg).item())
                    fxc = fx_scores[i]
                    ltas = r["ltas_mae_db"]
                    sf1 = r["slot_f1"]

                    rew = (
                        2.2 * fxc
                        + 1.5 * math.exp(-0.55 * sd_mel)
                        + 0.8 * math.exp(-0.25 * ltas)
                        + 0.3 * sf1
                    )
                    rewards_all.append(float(rew))
                    fx_list.append(fxc)
                    aura_list.append(sd_mel)
                    ltas_list.append(ltas)

            # 4) GRPO Policy Gradient Step (keep frozen audio_encoder strictly in .eval() so BatchNorm/Dropout stay deterministic!)
            policy.train()
            policy.audio_encoder.eval()
            policy.llm.gradient_checkpointing_enable()
            opt.zero_grad(set_to_none=True)

            tot_pg_loss = 0.0
            tot_kl = 0.0
            active_groups = 0

            for gi_grp, grp in enumerate(rollout_groups):
                rs = np.array(rewards_all[gi_grp * args.group_size : (gi_grp + 1) * args.group_size], dtype=np.float32)
                std = float(np.std(rs))
                if std < 1e-4:
                    continue
                adv = (rs - float(np.mean(rs))) / (std + 1e-4)
                adv_t = torch.from_numpy(adv).to(device)  # (G,)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    new_lp = compute_completion_token_logprobs(
                        policy, grp["mel_t"], prefix_ids, grp["prompt_suf_ids"], grp["gen_ids"], grp["comp_mask"]
                    )
                msk = grp["comp_mask"].float()
                denom = msk.sum(dim=-1).clamp(min=1.0)  # (G,)

                ratio = torch.exp((new_lp - grp["old_lp"]).clamp(-10.0, 10.0))
                surr1 = ratio * adv_t.unsqueeze(-1)
                surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv_t.unsqueeze(-1)
                pg_tok = -torch.minimum(surr1, surr2) * msk
                pg_loss = (pg_tok.sum(dim=-1) / denom).mean()

                # Unbiased non-negative KL approximation: exp(ref - new) - (ref - new) - 1
                log_r = (grp["ref_lp"] - new_lp).clamp(-10.0, 10.0)
                kl_tok = (torch.exp(log_r) - log_r - 1.0) * msk
                kl_loss = (kl_tok.sum(dim=-1) / denom).mean()

                loss = (pg_loss + args.kl_beta * kl_loss) / max(args.prompts_per_step, 1)
                loss.backward()
                tot_pg_loss += float(pg_loss.item())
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
                    f"[GRPO {step:03d}/{args.steps}] R={rec['mean_r']:.3f} (roll15={rec['roll15_r']:.3f}) | "
                    f"Exec={rec['exec_pct']:.1f}% | FX={rec['fx_cos']:.3f} SD-Mel={rec['sd_mel_aw']:.3f} "
                    f"LTAS={rec['ltas_mae']:.2f}dB | KL={rec['kl']:.4f} ({rec['step_s']:.1f}s/st, tot {rec['elapsed_s']:.0f}s)",
                    flush=True,
                )

            if step >= 20 and roll_r > best_rolling_r:
                best_rolling_r = roll_r
                save_pedalm_ear_checkpoint(policy, tokenizer, out_dir / "best", rec)
            if step % args.save_every == 0:
                save_pedalm_ear_checkpoint(policy, tokenizer, out_dir / f"ckpt_step{step}", rec)

        save_pedalm_ear_checkpoint(policy, tokenizer, out_dir / "final", history[-1] if history else {})
        (out_dir / "grpo_log.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"\nDONE GRPO-Ear -> {out_dir / 'best'} (best_roll15_r={best_rolling_r:.4f})", flush=True)
    finally:
        pool.shutdown(wait=False)


if __name__ == "__main__":
    main()
