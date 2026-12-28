#!/usr/bin/env bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=WARN

ROOT=/data/local/guitar_oia_train
PY=$ROOT/venv/bin/python

echo "=== [V12 Full-121 SFT] Launch dual-5090 DDP training ==="
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

$PY -m torch.distributed.run --standalone --nproc_per_node=2 \
  $ROOT/scripts/train_sft_v12_full121.py \
  --base-model $ROOT/checkpoints/qwen3_0.6b_sft_v11_hammer \
  --data-dir $ROOT/dataset/packed_qwen06b_v12_full121_sp \
  --out-dir $ROOT/checkpoints/qwen3_0.6b_sft_v12_full121 \
  --epochs 2 \
  --batch-size 16 \
  --long-s-thresh 900 \
  --max-suf-len 1600 \
  --lr 2.5e-5 \
  --warmup-ratio 0.05 \
  --log-every 25
