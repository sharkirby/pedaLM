#!/usr/bin/env bash
set -euo pipefail

# Auto-select free GPU(s): use both 0,1 with DDP if both have <2000 MiB used, else pick the single free GPU!
GPU_MEM_0=$(nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
GPU_MEM_1=$(nvidia-smi --id=1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
echo "[GPU Check] GPU0=${GPU_MEM_0}MiB | GPU1=${GPU_MEM_1}MiB"

if [ "$GPU_MEM_0" -lt 2000 ] && [ "$GPU_MEM_1" -lt 2000 ]; then
  USE_DDP=1
  export CUDA_VISIBLE_DEVICES=0,1
  GRPO_GPU="0"
  echo "[GPU Plan] Both GPUs free -> Dual-5090 DDP for SFT v3.2, then GPU 0 for GRPO v3.2!"
elif [ "$GPU_MEM_1" -lt 2000 ]; then
  USE_DDP=0
  export CUDA_VISIBLE_DEVICES=1
  GRPO_GPU="1"
  echo "[GPU Plan] GPU 1 free (GPU 0 occupied) -> Single-5090 GPU 1 for SFT v3.2 + GRPO v3.2!"
elif [ "$GPU_MEM_0" -lt 2000 ]; then
  USE_DDP=0
  export CUDA_VISIBLE_DEVICES=0
  GRPO_GPU="0"
  echo "[GPU Plan] GPU 0 free (GPU 1 occupied) -> Single-5090 GPU 0 for SFT v3.2 + GRPO v3.2!"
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
EVAL_OUT="$ROOT/checkpoints/eval_unseen_psycho_v3_2"
SFT_DATA="$ROOT/dataset/packed_qwen06b_v14_2_psycho_v3_2_clean_sp"
SFT_CKPT="$ROOT/checkpoints/qwen3_0.6b_sft_psycho_v3_2"
GRPO_CKPT="$ROOT/checkpoints/qwen3_0.6b_grpo_psycho_v3_2"
LV2_CARDS="$ROOT/card_pipeline/out/cards_v3_2"
NDSP_CARDS="$ROOT/card_pipeline/out/cards_ndsp113_v3_2"
NDSP_CARDS_CAL="$ROOT/card_pipeline/out/cards_ndsp113_v3_2_cal"
mkdir -p "$EVAL_OUT"
cd "$ROOT"

echo "=========================================================="
echo "[$(date -Iseconds)] STEP 1: Stage-1 Clean SFT v3.2 (cards_v3_2 + Audited + Astra-2Turn + Explicit-Instr, 2ep)"
echo "=========================================================="
rm -rf "$SFT_CKPT"
if [ "$USE_DDP" -eq 1 ]; then
  "$TORCHRUN" --nproc_per_node=2 --master_port=29632 scripts/train_sft_v12_full121.py \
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

echo "=========================================================="
echo "[$(date -Iseconds)] STEP 2: Eval Stage-1 SFT_v3_2 (Explicit-32 + NDSP-113 MC48/E28 uncal & cal + Unseen-12 LV2)"
echo "=========================================================="
if [ "$USE_DDP" -eq 1 ]; then
  (
    export CUDA_VISIBLE_DEVICES=0
    "$PY" -u scripts/eval_unseen_benchmarks.py --mode ndsp_mc48 --tag SFT_v3_2 --model "$SFT_CKPT" --device cuda:0 --lv2-card-dir "$LV2_CARDS" --ndsp-card-dir "$NDSP_CARDS" --out "$EVAL_OUT/ndsp_mc48_SFT_v3_2.json"
    "$PY" -u scripts/eval_unseen_benchmarks.py --mode ndsp_mc48 --tag SFT_v3_2_cal --model "$SFT_CKPT" --device cuda:0 --lv2-card-dir "$LV2_CARDS" --ndsp-card-dir "$NDSP_CARDS_CAL" --out "$EVAL_OUT/ndsp_mc48_SFT_v3_2_cal.json"
  ) &
  PID_E0=$!
  (
    export CUDA_VISIBLE_DEVICES=1
    "$PY" -u scripts/eval_explicit_instructions_v32.py --model "$SFT_CKPT" --card-dir "$LV2_CARDS" --device cuda:0 --out "$EVAL_OUT/explicit32_SFT_v3_2.json"
    "$PY" -u scripts/eval_unseen_benchmarks.py --mode unseen_lv2 --only-unseen --tag SFT_v3_2 --model "$SFT_CKPT" --device cuda:0 --lv2-card-dir "$LV2_CARDS" --out "$EVAL_OUT/unseen_lv2_SFT_v3_2.json"
  ) &
  PID_E1=$!
  wait "$PID_E0" "$PID_E1"
else
  export CUDA_VISIBLE_DEVICES="$GRPO_GPU"
  "$PY" -u scripts/eval_explicit_instructions_v32.py --model "$SFT_CKPT" --card-dir "$LV2_CARDS" --device cuda:0 --out "$EVAL_OUT/explicit32_SFT_v3_2.json"
  "$PY" -u scripts/eval_unseen_benchmarks.py --mode ndsp_mc48 --tag SFT_v3_2 --model "$SFT_CKPT" --device cuda:0 --lv2-card-dir "$LV2_CARDS" --ndsp-card-dir "$NDSP_CARDS" --out "$EVAL_OUT/ndsp_mc48_SFT_v3_2.json"
  "$PY" -u scripts/eval_unseen_benchmarks.py --mode ndsp_mc48 --tag SFT_v3_2_cal --model "$SFT_CKPT" --device cuda:0 --lv2-card-dir "$LV2_CARDS" --ndsp-card-dir "$NDSP_CARDS_CAL" --out "$EVAL_OUT/ndsp_mc48_SFT_v3_2_cal.json"
  "$PY" -u scripts/eval_unseen_benchmarks.py --mode unseen_lv2 --only-unseen --tag SFT_v3_2 --model "$SFT_CKPT" --device cuda:0 --lv2-card-dir "$LV2_CARDS" --out "$EVAL_OUT/unseen_lv2_SFT_v3_2.json"
fi

export CUDA_VISIBLE_DEVICES="$GRPO_GPU"

echo "=========================================================="
echo "[$(date -Iseconds)] STEP 3: Stage-2 Anti-Goodhart FP32 GRPO v3.2 (ZERO CLAP-A2T! 100% Pure-LV2 0-NDSP 0-OffCard-Knob, 96 steps)"
echo "=========================================================="
rm -rf "$GRPO_CKPT"
"$PY" -u scripts/train_grpo_debiased_clap.py \
  --card-dir "$LV2_CARDS" \
  --no-a2t \
  --clean-st-pools "$ROOT/dataset/audit_v32/clean_st_pool_v32_pure_lv2.jsonl" \
  --clean-mt-pool "$ROOT/dataset/audit_v32/clean_mt_pool_v32_pure_lv2.jsonl" \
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
echo "[$(date -Iseconds)] STEP 4: Eval GRPO_v3_2 (s96 & s48) on Explicit-32 + NDSP-113 MC48/E28 (uncal & cal) + Unseen-12 LV2"
echo "=========================================================="
if [ "$USE_DDP" -eq 1 ]; then
  (
    export CUDA_VISIBLE_DEVICES=0
    "$PY" -u scripts/eval_unseen_benchmarks.py --mode ndsp_mc48 --tag GRPO_v3_2 --model "$GRPO_CKPT" --device cuda:0 --lv2-card-dir "$LV2_CARDS" --ndsp-card-dir "$NDSP_CARDS" --out "$EVAL_OUT/ndsp_mc48_GRPO_v3_2.json"
    "$PY" -u scripts/eval_unseen_benchmarks.py --mode ndsp_mc48 --tag GRPO_v3_2_cal --model "$GRPO_CKPT" --device cuda:0 --lv2-card-dir "$LV2_CARDS" --ndsp-card-dir "$NDSP_CARDS_CAL" --out "$EVAL_OUT/ndsp_mc48_GRPO_v3_2_cal.json"
    if [ -f "$GRPO_CKPT/ckpt_step48/config.json" ]; then
      "$PY" -u scripts/eval_unseen_benchmarks.py --mode ndsp_mc48 --tag GRPO_v3_2_s48_cal --model "$GRPO_CKPT/ckpt_step48" --device cuda:0 --lv2-card-dir "$LV2_CARDS" --ndsp-card-dir "$NDSP_CARDS_CAL" --out "$EVAL_OUT/ndsp_mc48_GRPO_v3_2_s48_cal.json"
    fi
  ) &
  PID_G0=$!
  (
    export CUDA_VISIBLE_DEVICES=1
    "$PY" -u scripts/eval_explicit_instructions_v32.py --model "$GRPO_CKPT" --card-dir "$LV2_CARDS" --device cuda:0 --out "$EVAL_OUT/explicit32_GRPO_v3_2.json"
    "$PY" -u scripts/eval_unseen_benchmarks.py --mode unseen_lv2 --only-unseen --tag GRPO_v3_2 --model "$GRPO_CKPT" --device cuda:0 --lv2-card-dir "$LV2_CARDS" --out "$EVAL_OUT/unseen_lv2_GRPO_v3_2.json"
  ) &
  PID_G1=$!
  wait "$PID_G0" "$PID_G1"
else
  export CUDA_VISIBLE_DEVICES="$GRPO_GPU"
  "$PY" -u scripts/eval_explicit_instructions_v32.py --model "$GRPO_CKPT" --card-dir "$LV2_CARDS" --device cuda:0 --out "$EVAL_OUT/explicit32_GRPO_v3_2.json"
  "$PY" -u scripts/eval_unseen_benchmarks.py --mode ndsp_mc48 --tag GRPO_v3_2 --model "$GRPO_CKPT" --device cuda:0 --lv2-card-dir "$LV2_CARDS" --ndsp-card-dir "$NDSP_CARDS" --out "$EVAL_OUT/ndsp_mc48_GRPO_v3_2.json"
  "$PY" -u scripts/eval_unseen_benchmarks.py --mode ndsp_mc48 --tag GRPO_v3_2_cal --model "$GRPO_CKPT" --device cuda:0 --lv2-card-dir "$LV2_CARDS" --ndsp-card-dir "$NDSP_CARDS_CAL" --out "$EVAL_OUT/ndsp_mc48_GRPO_v3_2_cal.json"
  if [ -f "$GRPO_CKPT/ckpt_step48/config.json" ]; then
    "$PY" -u scripts/eval_unseen_benchmarks.py --mode ndsp_mc48 --tag GRPO_v3_2_s48_cal --model "$GRPO_CKPT/ckpt_step48" --device cuda:0 --lv2-card-dir "$LV2_CARDS" --ndsp-card-dir "$NDSP_CARDS_CAL" --out "$EVAL_OUT/ndsp_mc48_GRPO_v3_2_s48_cal.json"
  fi
  "$PY" -u scripts/eval_unseen_benchmarks.py --mode unseen_lv2 --only-unseen --tag GRPO_v3_2 --model "$GRPO_CKPT" --device cuda:0 --lv2-card-dir "$LV2_CARDS" --out "$EVAL_OUT/unseen_lv2_GRPO_v3_2.json"
fi

echo "=========================================================="
echo "[$(date -Iseconds)] ALL PSYCHO-CARD V3.2 TRAIN + EVAL COMPLETE!"
echo "=========================================================="
