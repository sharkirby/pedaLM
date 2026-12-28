#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export HTTP_PROXY="http://127.0.0.1:7890"
export HTTPS_PROXY="http://127.0.0.1:7890"
export http_proxy="http://127.0.0.1:7890"
export https_proxy="http://127.0.0.1:7890"
export PYTHONUNBUFFERED=1

ROOT="/data/local/guitar_oia_train"
PY="$ROOT/venv/bin/python"
EVAL_OUT="$ROOT/checkpoints/eval_unseen_psycho_v3"
SFT_CKPT="$ROOT/checkpoints/qwen3_0.6b_sft_psycho_v3_varpool"
GRPO_CKPT="$ROOT/checkpoints/qwen3_0.6b_grpo_psycho_v3_1"
mkdir -p "$EVAL_OUT"
cd "$ROOT"

echo "=========================================================="
echo "[$(date -Iseconds)] STEP 1: Stage-2 FP32 GRPO v3.1 (Counterfactual Knob Gain + VarPool + Compound MT + beta=0.08, 96 steps)"
echo "=========================================================="
rm -rf "$GRPO_CKPT"
"$PY" -u scripts/train_grpo_debiased_clap.py \
  --card-dir "$ROOT/card_pipeline/out/cards_v3" \
  --init-model "$SFT_CKPT" \
  --out-dir "$GRPO_CKPT" \
  --device cuda:0 \
  --max-steps 96 \
  --group-size 4 \
  --ppo-mb-size 2 \
  --ppo-epochs 2 \
  --lr 1.2e-6 \
  --beta 0.08

echo "=========================================================="
echo "[$(date -Iseconds)] STEP 2: Eval GRPO_PsychoV3_1 (s96 & s48) on NDSP-113 MC48+E28 (cards_ndsp113_v3)"
echo "=========================================================="
"$PY" -u scripts/eval_unseen_benchmarks.py \
  --mode ndsp_mc48 --tag GRPO_PsychoV3_1 \
  --model "$GRPO_CKPT" --device cuda:0 \
  --out "$EVAL_OUT/ndsp_mc48_GRPO_PsychoV3_1.json"
if [ -f "$GRPO_CKPT/ckpt_step48/config.json" ]; then
  "$PY" -u scripts/eval_unseen_benchmarks.py \
    --mode ndsp_mc48 --tag GRPO_PsychoV3_1_s48 \
    --model "$GRPO_CKPT/ckpt_step48" --device cuda:0 \
    --out "$EVAL_OUT/ndsp_mc48_GRPO_PsychoV3_1_s48.json"
fi

echo "=========================================================="
echo "[$(date -Iseconds)] STEP 3: Eval GRPO_PsychoV3_1 (s96) on Unseen-12 LV2 GT (cards_v3)"
echo "=========================================================="
"$PY" -u scripts/eval_unseen_benchmarks.py \
  --mode unseen_lv2 --only-unseen --tag GRPO_PsychoV3_1 \
  --model "$GRPO_CKPT" --device cuda:0 \
  --out "$EVAL_OUT/unseen_lv2_GRPO_PsychoV3_1.json"

echo "=========================================================="
echo "[$(date -Iseconds)] ALL GRPO V3.1 TRAIN + EVAL DONE!"
echo "=========================================================="
