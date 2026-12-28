#!/usr/bin/env bash
# Launch 2x RTX 5090 BF16 SFT for PedaLM V7.6 (Recovered alt_followups + Atomic Remove + Bidirectional Direction)
set -euo pipefail

export TOKENIZERS_PARALLELISM=false
export GLOO_SOCKET_IFNAME=lo
export NCCL_SOCKET_IFNAME=lo

ROOT="${ROOT:-/data/local/guitar_oia_train}"
PYTHON="${PYTHON:-${ROOT}/venv/bin/python}"
NPROC="${NPROC:-2}"
MASTER_PORT="${MASTER_PORT:-29536}"
BASE_MODEL="${BASE_MODEL:-/data/local/models/Qwen3-0.6B}"
DATA_DIR="${DATA_DIR:-${ROOT}/dataset/packed_qwen06b_v7_6_mt_recovered_sp}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/checkpoints/qwen3_0.6b_sft_v7_6_mt_recovered_sp}"
EPOCHS="${EPOCHS:-3}"
LR="${LR:-3e-5}"
BATCH_SIZE="${BATCH_SIZE:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
MAX_LEN="${MAX_LEN:-2304}"

"$PYTHON" -m torch.distributed.run \
  --nproc_per_node="$NPROC" --master_port="$MASTER_PORT" \
  "${ROOT}/scripts/train_sft_qwen06b.py" \
  --model "$BASE_MODEL" \
  --data-dir "$DATA_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --epochs "$EPOCHS" --lr "$LR" \
  --batch-size "$BATCH_SIZE" --grad-accum "$GRAD_ACCUM" --max-len "$MAX_LEN" \
  --save-strategy epoch --eval-strategy epoch --save-total-limit 4
