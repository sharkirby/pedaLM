#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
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
SFT_DATA="$ROOT/dataset/packed_qwen06b_v14_2_psycho_v3_varpool_sp"
SFT_CKPT="$ROOT/checkpoints/qwen3_0.6b_sft_psycho_v3_varpool"
GRPO_CKPT="$ROOT/checkpoints/qwen3_0.6b_grpo_psycho_v3"
mkdir -p "$EVAL_OUT"
cd "$ROOT"

echo "=========================================================="
echo "[$(date -Iseconds)] STEP 1: Stage-1 Clean SFT (Psycho-Card v3 + VarPool + Astra Winners, 24.8k x 2ep)"
echo "=========================================================="
rm -rf "$SFT_CKPT"
"$PY" -u scripts/train_sft_v12_full121.py \
  --base-model /data/local/models/Qwen3-0.6B \
  --data-dir "$SFT_DATA" \
  --out-dir "$SFT_CKPT" \
  --epochs 2 \
  --batch-size 16 \
  --long-s-thresh 256 \
  --max-suf-len 1200 \
  --lr 3.5e-5 \
  --min-lr-ratio 0.1 \
  --warmup-ratio 0.05 \
  --log-every 25

echo "=========================================================="
echo "[$(date -Iseconds)] STEP 2: Eval Stage-1 SFT_PsychoV3 on NDSP-113 MC48+E28 (cards_ndsp113_v3)"
echo "=========================================================="
"$PY" -u scripts/eval_unseen_benchmarks.py \
  --mode ndsp_mc48 --tag SFT_PsychoV3 \
  --model "$SFT_CKPT" --device cuda:0 \
  --out "$EVAL_OUT/ndsp_mc48_SFT_PsychoV3.json"

echo "=========================================================="
echo "[$(date -Iseconds)] STEP 3: Stage-2 FP32-Master First-Principles De-Biased GRPO (120 steps, 50% ST + 50% MT)"
echo "=========================================================="
rm -rf "$GRPO_CKPT"
"$PY" -u scripts/train_grpo_debiased_clap.py \
  --card-dir "$ROOT/card_pipeline/out/cards_v3" \
  --init-model "$SFT_CKPT" \
  --out-dir "$GRPO_CKPT" \
  --device cuda:0 \
  --max-steps 120 \
  --group-size 4 \
  --ppo-mb-size 2 \
  --ppo-epochs 2 \
  --lr 1.6e-6 \
  --beta 0.04

echo "=========================================================="
echo "[$(date -Iseconds)] STEP 4: Eval GRPO_PsychoV3 (s120 & s60) on NDSP-113 MC48+E28 (cards_ndsp113_v3)"
echo "=========================================================="
"$PY" -u scripts/eval_unseen_benchmarks.py \
  --mode ndsp_mc48 --tag GRPO_PsychoV3 \
  --model "$GRPO_CKPT" --device cuda:0 \
  --out "$EVAL_OUT/ndsp_mc48_GRPO_PsychoV3.json"
if [ -f "$GRPO_CKPT/ckpt_step60/config.json" ]; then
  "$PY" -u scripts/eval_unseen_benchmarks.py \
    --mode ndsp_mc48 --tag GRPO_PsychoV3_s60 \
    --model "$GRPO_CKPT/ckpt_step60" --device cuda:0 \
    --out "$EVAL_OUT/ndsp_mc48_GRPO_PsychoV3_s60.json"
fi

echo "=========================================================="
echo "[$(date -Iseconds)] STEP 5: Eval GRPO_PsychoV3 & SFT_PsychoV3 on Unseen-12 LV2 GT (cards_v3)"
echo "=========================================================="
"$PY" -u scripts/eval_unseen_benchmarks.py \
  --mode unseen_lv2 --only-unseen --tag GRPO_PsychoV3 \
  --model "$GRPO_CKPT" --device cuda:0 \
  --out "$EVAL_OUT/unseen_lv2_GRPO_PsychoV3.json"
"$PY" -u scripts/eval_unseen_benchmarks.py \
  --mode unseen_lv2 --only-unseen --tag SFT_PsychoV3 \
  --model "$SFT_CKPT" --device cuda:0 \
  --out "$EVAL_OUT/unseen_lv2_SFT_PsychoV3.json"

echo "=========================================================="
echo "[$(date -Iseconds)] ALL PSYCHO-CARD V3 TRAIN + EVAL DONE!"
echo "=========================================================="
