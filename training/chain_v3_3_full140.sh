#!/usr/bin/env bash
set -euo pipefail

# Full-140 (121 LV2 + 19 AIDA-X) SFT v3.3 + Anti-Goodhart GRPO v3.3 + Full Eval Suite
# Auto-selects ONLY free GPU(s) (<2000 MiB used) — NEVER touches an occupied GPU!

GPU_MEM_0=$(nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
GPU_MEM_1=$(nvidia-smi --id=1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
echo "[GPU Check] GPU0=${GPU_MEM_0}MiB | GPU1=${GPU_MEM_1}MiB"

if [ "$GPU_MEM_0" -lt 2000 ] && [ "$GPU_MEM_1" -lt 2000 ]; then
  USE_DDP=1
  export CUDA_VISIBLE_DEVICES=0,1
  GRPO_GPU="0"
  echo "[GPU Plan] Both GPUs free -> Dual-5090 DDP for SFT v3.3_full140, then GPU 0 for GRPO + Eval!"
elif [ "$GPU_MEM_0" -lt 2000 ]; then
  USE_DDP=0
  export CUDA_VISIBLE_DEVICES=0
  GRPO_GPU="0"
  echo "[GPU Plan] GPU 0 free (GPU 1 occupied) -> Single-5090 GPU 0!"
elif [ "$GPU_MEM_1" -lt 2000 ]; then
  USE_DDP=0
  export CUDA_VISIBLE_DEVICES=1
  GRPO_GPU="1"
  echo "[GPU Plan] GPU 1 free (GPU 0 occupied) -> Single-5090 GPU 1!"
else
  echo "[ERROR] Both GPUs occupied (GPU0=${GPU_MEM_0}MiB, GPU1=${GPU_MEM_1}MiB)! Refusing to launch."
  exit 1
fi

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
TORCHRUN="$ROOT/venv/bin/torchrun"
EVAL_OUT="$ROOT/checkpoints/eval_v3_3_full140"
SFT_DATA="$ROOT/dataset/packed_qwen06b_v3_3_full140_sp"
SFT_CKPT="$ROOT/checkpoints/qwen3_0.6b_sft_v3_3_full140"
GRPO_CKPT="$ROOT/checkpoints/qwen3_0.6b_grpo_v3_3_full140"
CARDS_140="$ROOT/card_pipeline/out/cards_v3_3_140"
NDSP_CARDS="$ROOT/card_pipeline/out/cards_ndsp113_v3_2"
NDSP_CARDS_CAL="$ROOT/card_pipeline/out/cards_ndsp113_v3_2_cal"
GRPO_EXTRA_FLAGS="${GRPO_EXTRA_FLAGS:---hybrid-hammer}"
mkdir -p "$EVAL_OUT"
cd "$ROOT"

echo "=========================================================="
echo "[$(date -Iseconds)] STEP 1: Stage-1 Full-140 SFT v3.3 (121 LV2 + 19 AIDA-X, 2ep)"
echo "=========================================================="
rm -rf "$SFT_CKPT"
if [ "$USE_DDP" -eq 1 ]; then
  "$TORCHRUN" --nproc_per_node=2 --master_port=29638 scripts/train_sft_v12_full121.py \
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
else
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
fi

export CUDA_VISIBLE_DEVICES="$GRPO_GPU"

echo "=========================================================="
echo "[$(date -Iseconds)] STEP 2: Eval Stage-1 SFT_v3_3_full140 (Explicit-32 + Seen-140 + NDSP-GT-64 + MC48/E28)"
echo "=========================================================="
"$PY" -u scripts/eval_explicit_instructions_v32.py --no-holdout --model "$SFT_CKPT" --card-dir "$CARDS_140" --device cuda:0 --out "$EVAL_OUT/explicit32_SFT_v3_3_full140.json"
"$PY" -u scripts/eval_v33_full140_and_ndsp_gt64.py --mode seen140 --tag SFT_v3_3_full140 --model "$SFT_CKPT" --lv2-card-dir "$CARDS_140" --device cuda:0 --out "$EVAL_OUT/seen140_SFT_v3_3_full140.json"
"$PY" -u scripts/eval_v33_full140_and_ndsp_gt64.py --mode ndsp_gt64 --tag SFT_v3_3_full140_cal --model "$SFT_CKPT" --ndsp-card-dir "$NDSP_CARDS_CAL" --device cuda:0 --out "$EVAL_OUT/ndsp_gt64_SFT_v3_3_full140_cal.json"
"$PY" -u scripts/eval_unseen_benchmarks.py --mode ndsp_mc48 --tag SFT_v3_3_full140 --model "$SFT_CKPT" --device cuda:0 --lv2-card-dir "$CARDS_140" --ndsp-card-dir "$NDSP_CARDS" --out "$EVAL_OUT/ndsp_mc48_SFT_v3_3_full140.json"
"$PY" -u scripts/eval_unseen_benchmarks.py --mode ndsp_mc48 --tag SFT_v3_3_full140_cal --model "$SFT_CKPT" --device cuda:0 --lv2-card-dir "$CARDS_140" --ndsp-card-dir "$NDSP_CARDS_CAL" --out "$EVAL_OUT/ndsp_mc48_SFT_v3_3_full140_cal.json"

echo "=========================================================="
echo "[$(date -Iseconds)] STEP 3: Stage-2 Anti-Goodhart FP32 GRPO v3.3 Full-140 (--no-a2t --no-holdout $GRPO_EXTRA_FLAGS, 96 steps)"
echo "=========================================================="
rm -rf "$GRPO_CKPT"
"$PY" -u scripts/train_grpo_debiased_clap.py \
  --card-dir "$CARDS_140" \
  --no-a2t \
  --no-holdout \
  $GRPO_EXTRA_FLAGS \
  --clean-st-pools "$ROOT/dataset/audit_v33_full140/clean_st_pool_v33_full140.jsonl" \
  --clean-mt-pool "$ROOT/dataset/audit_v33_full140/clean_mt_pool_v33_full140.jsonl" \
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
echo "[$(date -Iseconds)] STEP 4: Eval GRPO_v3_3_full140 (s96 & s48) on Explicit-32 + Seen-140 + NDSP-GT-64 + MC48/E28"
echo "=========================================================="
"$PY" -u scripts/eval_explicit_instructions_v32.py --no-holdout --model "$GRPO_CKPT" --card-dir "$CARDS_140" --device cuda:0 --out "$EVAL_OUT/explicit32_GRPO_v3_3_full140.json"
"$PY" -u scripts/eval_v33_full140_and_ndsp_gt64.py --mode seen140 --tag GRPO_v3_3_full140 --model "$GRPO_CKPT" --lv2-card-dir "$CARDS_140" --device cuda:0 --with-trie --out "$EVAL_OUT/seen140_GRPO_v3_3_full140.json"
"$PY" -u scripts/eval_v33_full140_and_ndsp_gt64.py --mode ndsp_gt64 --tag GRPO_v3_3_full140_cal --model "$GRPO_CKPT" --ndsp-card-dir "$NDSP_CARDS_CAL" --device cuda:0 --with-trie --out "$EVAL_OUT/ndsp_gt64_GRPO_v3_3_full140_cal.json"
"$PY" -u scripts/eval_unseen_benchmarks.py --mode ndsp_mc48 --tag GRPO_v3_3_full140 --model "$GRPO_CKPT" --device cuda:0 --lv2-card-dir "$CARDS_140" --ndsp-card-dir "$NDSP_CARDS" --out "$EVAL_OUT/ndsp_mc48_GRPO_v3_3_full140.json"
"$PY" -u scripts/eval_unseen_benchmarks.py --mode ndsp_mc48 --tag GRPO_v3_3_full140_cal --model "$GRPO_CKPT" --device cuda:0 --lv2-card-dir "$CARDS_140" --ndsp-card-dir "$NDSP_CARDS_CAL" --out "$EVAL_OUT/ndsp_mc48_GRPO_v3_3_full140_cal.json"
"$PY" -u scripts/ndsp_remote_client.py eval-mc48 \
  --infer-json \
    "$EVAL_OUT/ndsp_mc48_SFT_v3_3_full140.json" \
    "$EVAL_OUT/ndsp_mc48_SFT_v3_3_full140_cal.json" \
    "$EVAL_OUT/ndsp_mc48_GRPO_v3_3_full140.json" \
    "$EVAL_OUT/ndsp_mc48_GRPO_v3_3_full140_cal.json" \
  --out-dir "$EVAL_OUT/bridge_mc48"

echo "=========================================================="
echo "[$(date -Iseconds)] ALL FULL-140 v3.3 TRAIN + EVAL COMPLETE!"
echo "=========================================================="
