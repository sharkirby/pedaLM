"""
Stage 3: Closed-Loop Verifiable LV2 Multi-Turn GRPO RL Trainer (TRL 1.14.2 + 2x RTX 5090).

Supports two complementary RL regimes:
  --mode edit_grpo        : Fast single-step & chain-context editing GRPO on V5 multi-turn data
                            using parallel Linux LV2 rendering + Split Active/Tail MR-STFT +
                            6-band psychoacoustics + Guitar-AFx-Rep + Guitar-Delta-RM +
                            Deterministic Physical Direction + Minimal-Edit Preservation!
  --mode interactive_kturn: True K-Turn Closed-Loop Interactive Sound Design RL (up to 4 turns
                            calling `audition_pedalboard` tool via TRL `environment_factory`!).
"""

import argparse
import json
import math
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from datasets import Dataset
from transformers import AutoModel, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

sys.path.insert(0, "/data/local/guitar_oia_train/lv2_env")
sys.path.insert(0, "/data/local/guitar_oia_train/scripts")
import lv2_engine_linux as eng
from lv2_rl_env import (
    LV2InteractiveStudioEnv,
    composite_sound_matching_distance,
    extract_board_json,
    minimal_edit_preservation_score,
    validate_and_render,
    verify_text_edit_direction,
)
from sp_dsl import board_json_to_sp_dsl, format_sp_dsl_fenced
from pack_sft_dataset import SYSTEM_PROMPT, compact_board, format_multi_turn_user_msg, format_multi_turn_user_msg
from train_guitar_afx_rep import GuitarAFxRepEncoder, audio_to_logmel
from train_guitar_delta_rm import GuitarDeltaRM, dsp_delta_vec


class LocalAcousticRewardModels:
    """Optional GPU-accelerated Guitar-AFx-Rep + Guitar-Delta-RM scorer (~5 ms/batch, $0 API)."""
    def __init__(self, afx_ckpt: str, rm_ckpt: str, text_model: str, device: str = "cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.afx = None
        self.rm = None
        self.text_cache: Dict[str, torch.Tensor] = {}
        self._lock = threading.Lock()

        if afx_ckpt and Path(afx_ckpt).exists():
            ck = torch.load(afx_ckpt, map_location=self.device)
            self.afx = GuitarAFxRepEncoder(emb_dim=ck.get("emb_dim", 256)).to(self.device).eval()
            self.afx.load_state_dict(ck["state_dict"])
            print(f"Loaded Guitar-AFx-Rep ({afx_ckpt}, val_acc={ck.get('val_acc', 0):.3f})", flush=True)

        if rm_ckpt and Path(rm_ckpt).exists() and self.afx is not None:
            ck = torch.load(rm_ckpt, map_location=self.device)
            self.rm = GuitarDeltaRM(afx_dim=ck.get("afx_dim", 256), dsp_dim=12, text_dim=ck["text_dim"]).to(self.device).eval()
            self.rm.load_state_dict(ck["state_dict"])
            self._tok = AutoTokenizer.from_pretrained(text_model)
            if self._tok.pad_token is None:
                self._tok.pad_token = self._tok.eos_token
            self._txt_lm = AutoModel.from_pretrained(text_model, dtype=torch.bfloat16).to(self.device).eval()
            print(f"Loaded Guitar-Delta-RM ({rm_ckpt}, val_score={ck.get('val_score', 0):.3f})", flush=True)

    @torch.no_grad()
    def embed_audio(self, audio_lr: np.ndarray, sr: int = 48000) -> Optional[torch.Tensor]:
        if self.afx is None:
            return None
        mel_np = audio_to_logmel(audio_lr, sr).astype(np.float32)
        with self._lock:
            mel = torch.from_numpy(mel_np).unsqueeze(0).to(self.device)
            return self.afx(mel).squeeze(0)

    @torch.no_grad()
    def score_delta_rm(self, e_bef: torch.Tensor, e_aft: torch.Tensor, dsp_d: np.ndarray, text: str) -> float:
        if self.rm is None:
            return 0.0
        with self._lock:
            if text not in self.text_cache:
                b = self._tok([text], padding=True, truncation=True, max_length=96, return_tensors="pt").to(self.device)
                out = self._txt_lm(**b).last_hidden_state.float()
                mask = b["attention_mask"].unsqueeze(-1).float()
                emb = torch.nn.functional.normalize((out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0), dim=-1).squeeze(0)
                self.text_cache[text] = emb
            te = self.text_cache[text].unsqueeze(0)
            dd = torch.from_numpy(dsp_d).unsqueeze(0).to(self.device)
            return float(self.rm(e_bef.unsqueeze(0), e_aft.unsqueeze(0), dd, te).item())


def build_edit_grpo_dataset(raw_v5_dir: Path, split: str = "train") -> Dataset:
    rows = []
    for line in (raw_v5_dir / f"{split}_multi_turn.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        prev_cb = compact_board(r["prev_pedalboard_json"])
        tgt_cb = compact_board(r["updated_pedalboard_json"])
        is_bass = "bass" in r.get("instrument_family", "").lower()
        di_key = "bass" if is_bass else ("gibson" if r.get("style_bucket") in ("guitar_high_gain", "guitar_fuzz") else "guitar")
        preserved = (r.get("json_diff") or {}).get("strictly_preserved_plugins", [])

        for followup in [r["user_followup"]] + (r.get("alt_followups", [])[:1] if split == "train" else []):
            user_msg = format_multi_turn_user_msg(r["prev_pedalboard_json"], followup, fmt="sp_dsl")
            rows.append({
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                "prev_board_json": json.dumps(prev_cb, ensure_ascii=False),
                "target_board_json": json.dumps(tgt_cb, ensure_ascii=False),
                "instruction": followup.strip(),
                "di_key": di_key,
                "preserved_json": json.dumps(preserved, ensure_ascii=False),
            })
    return Dataset.from_list(rows)


def build_interactive_kturn_dataset(raw_v5_dir: Path, split: str = "train") -> Dataset:
    """Dataset for K-turn closed-loop sound matching via `LV2InteractiveStudioEnv`."""
    rows = []
    kturn_sys = (
        SYSTEM_PROMPT
        + "\n你可以通过调用 audition_pedalboard(pedalboard_json) 在真实 LV2 引擎中试听并获取声学偏差反馈，最多迭代 4 轮使最终音色逼近目标。"
    )
    for line in (raw_v5_dir / f"{split}_multi_turn.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        prev_cb = compact_board(r["prev_pedalboard_json"])
        tgt_cb = compact_board(r["updated_pedalboard_json"])
        is_bass = "bass" in r.get("instrument_family", "").lower()
        di_key = "bass" if is_bass else ("gibson" if r.get("style_bucket") in ("guitar_high_gain", "guitar_fuzz") else "guitar")
        rows.append({
            "prompt": [
                {"role": "system", "content": kturn_sys},
                {
                    "role": "user",
                    "content": (
                        f"初始 LV2 音色链：\n{format_sp_dsl_fenced(board_json_to_sp_dsl(r['prev_pedalboard_json']))}\n\n"
                        f"调整目标：{r['user_followup'].strip()}。请结合试听工具在 2~4 轮内逐步收敛到最佳音色。"
                    ),
                },
            ],
            "init_board_json": json.dumps(prev_cb, ensure_ascii=False),
            "target_board_json": json.dumps(tgt_cb, ensure_ascii=False),
            "di_key": di_key,
        })
    return Dataset.from_list(rows)


def make_edit_reward_fn(rm_models: Optional[LocalAcousticRewardModels], lv2_workers: int = 12):
    """Returns a TRL 1.14.2 custom reward function scoring rollouts with real Linux LV2 audio."""
    pool = ThreadPoolExecutor(max_workers=lv2_workers)
    ref_cache: Dict[tuple, tuple] = {}
    ref_lock = threading.Lock()

    def _get_ref(board_s: str, di_key: str):
        key = (board_s, di_key)
        with ref_lock:
            hit = ref_cache.get(key)
        if hit is not None:
            return hit
        b_obj = json.loads(board_s)
        res = validate_and_render(b_obj, di_key=di_key)
        emb = None
        if res["ok"] and rm_models is not None and rm_models.afx is not None:
            emb = rm_models.embed_audio(res["audio"], res["sr"])
        val = (b_obj, res, emb)
        with ref_lock:
            if len(ref_cache) > 4096:
                ref_cache.clear()
            ref_cache[key] = val
        return val

    def _score_one(args):
        comp_text, prev_s, tgt_s, instr, di_key, pres_s = args
        board = extract_board_json(comp_text)
        res_c = validate_and_render(board, di_key=di_key)
        if not res_c["ok"]:
            return -1.0 + 0.5 * res_c["valid_score"]

        pres = json.loads(pres_s)
        prev_b, res_p, ep = _get_ref(prev_s, di_key)
        tgt_b, res_t, et = _get_ref(tgt_s, di_key)
        if not (res_p["ok"] and res_t["ok"]):
            return float(res_c["valid_score"])

        sr, act_sec = res_c["sr"], res_c["act_sec"]
        cos_ct, cos_pt, rm_score = None, None, 0.0
        if rm_models is not None and rm_models.afx is not None:
            ec = rm_models.embed_audio(res_c["audio"], sr)
            cos_ct = float((ec * et).sum().item())
            cos_pt = float((ep * et).sum().item())
            d_act_pc, d_tail_pc = eng.split_active_tail_mr_stft(res_p["audio"], res_c["audio"], sr, act_sec)
            dd = dsp_delta_vec(res_p["metrics"], res_c["metrics"], d_act_pc, d_tail_pc)
            rm_score = rm_models.score_delta_rm(ep, ec, dd, instr)
        else:
            d_act_pc, d_tail_pc = eng.split_active_tail_mr_stft(res_p["audio"], res_c["audio"], sr, act_sec)

        d_cand = composite_sound_matching_distance(res_c["audio"], res_c["metrics"], res_t["audio"], res_t["metrics"], sr, act_sec, afx_cos_sim=cos_ct)
        d_prev = composite_sound_matching_distance(res_p["audio"], res_p["metrics"], res_t["audio"], res_t["metrics"], sr, act_sec, afx_cos_sim=cos_pt)

        r_prog = max(-0.6, min(1.0, (d_prev["phi"] - d_cand["phi"]) * 4.0))
        r_match = math.exp(-3.5 * d_cand["phi"])
        r_dir, _ = verify_text_edit_direction(instr, res_p["metrics"], res_c["metrics"], d_act_pc, d_tail_pc)
        r_pres = minimal_edit_preservation_score(prev_b["blocks"], res_c["resolved_blocks"], expected_preserved=pres)
        has_think = 0.1 if ("<think>" in comp_text and "</think>" in comp_text) else 0.0

        w_rm = 0.25 if (rm_models is not None and rm_models.rm is not None) else 0.0
        total = res_c["valid_score"] * (
            0.35 * r_prog
            + 0.25 * r_match
            + 0.20 * r_dir
            + w_rm * rm_score
            + 0.20 * r_pres
            + has_think
        )
        return float(round(total, 4))

    def lv2_multiturn_reward(completions, prev_board_json, target_board_json, instruction, di_key, preserved_json, **kwargs) -> List[float]:
        texts = [c[0]["content"] if isinstance(c, list) else str(c) for c in completions]
        jobs = list(zip(texts, prev_board_json, target_board_json, instruction, di_key, preserved_json))
        return list(pool.map(_score_one, jobs))

    return lv2_multiturn_reward


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["edit_grpo", "interactive_kturn"], default="edit_grpo")
    ap.add_argument("--sft-model", default="/data/local/guitar_oia_train/checkpoints/qwen3_0.6b_sft_v5_sp")
    ap.add_argument("--raw-v5", default="/data/local/guitar_oia_train/dataset/raw_v5")
    ap.add_argument("--afx-ckpt", default="/data/local/guitar_oia_train/checkpoints/guitar_afx_rep/guitar_afx_rep_best.pt")
    ap.add_argument("--rm-ckpt", default="/data/local/guitar_oia_train/checkpoints/guitar_delta_rm/guitar_delta_rm_best.pt")
    ap.add_argument("--text-model", default="/data/local/models/Qwen3-0.6B")
    ap.add_argument("--output-dir", default="/data/local/guitar_oia_train/checkpoints/qwen3_0.6b_grpo_v5")
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--use-vllm", action="store_true")
    args = ap.parse_args()

    os.environ["TRL_EXPERIMENTAL_SILENCE"] = "1"
    os.environ.setdefault("TENSORBOARD_LOGGING_DIR", str(Path(args.output_dir) / "tb_logs"))
    raw_dir = Path(args.raw_v5)

    cfg = GRPOConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=20,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        num_generations=args.num_generations,
        max_completion_length=1536,
        temperature=0.9,
        beta=0.04,
        loss_type="dapo",
        bf16=True,
        use_vllm=args.use_vllm,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=0.35,
        logging_steps=5,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=3,
        report_to="tensorboard",
    )

    if args.mode == "edit_grpo":
        ds_tr = build_edit_grpo_dataset(raw_dir, "train")
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        rm_dev = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
        rm_models = LocalAcousticRewardModels(args.afx_ckpt, args.rm_ckpt, args.text_model, device=rm_dev)
        reward_fn = make_edit_reward_fn(rm_models, lv2_workers=12)
        trainer = GRPOTrainer(
            model=args.sft_model,
            reward_funcs=[reward_fn],
            args=cfg,
            train_dataset=ds_tr,
        )
    else:
        cfg.max_tool_calling_iterations = 4
        ds_tr = build_interactive_kturn_dataset(raw_dir, "train")
        trainer = GRPOTrainer(
            model=args.sft_model,
            args=cfg,
            train_dataset=ds_tr,
            environment_factory=LV2InteractiveStudioEnv,
        )

    trainer.train()
    trainer.save_model(args.output_dir)


if __name__ == "__main__":
    main()
