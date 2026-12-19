#!/usr/bin/env bash
# Launch ablation SFT: pedaLM w/o Pedal Isolated CoT (direct SP-Tree Line DSL output)
set -euo pipefail

export TOKENIZERS_PARALLELISM=false
PYTHON="${PYTHON:-python}"
NPROC="${NPROC:-2}"
MASTER_PORT="${MASTER_PORT:-29532}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-0.6B}"
DATA_DIR="${DATA_DIR:-./dataset/packed_qwen06b_v6_sp_nocot}"
OUTPUT_DIR="${OUTPUT_DIR:-./checkpoints/pedalm_qwen3_0.6b_v6_sp_nocot}"
EPOCHS="${EPOCHS:-6}"
LR="${LR:-3e-5}"
BATCH_SIZE="${BATCH_SIZE:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
MAX_LEN="${MAX_LEN:-2304}"

"$PYTHON" -m torch.distributed.run \
  --nproc_per_node="$NPROC" --master_port="$MASTER_PORT" \
  training/train_sft_qwen06b.py \
  --model "$BASE_MODEL" \
  --data-dir "$DATA_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --epochs "$EPOCHS" --lr "$LR" \
  --batch-size "$BATCH_SIZE" --grad-accum "$GRAD_ACCUM" --max-len "$MAX_LEN" \
  --save-strategy epoch --eval-strategy epoch --save-total-limit 8
