#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd /data/local/guitar_oia_train
PY=/data/local/guitar_oia_train/venv/bin/python

echo "=== [1/2] Starting V10 Card-Grounded SFT (2x RTX 5090 DDP, no-grad-ckpt, group_by_length, 2 epochs) ==="
CUDA_VISIBLE_DEVICES=0,1 $PY -m torch.distributed.run --nproc_per_node=2 --master_port=29612 \
  scripts/train_sft_v10_card.py \
  --model /data/local/models/Qwen3-0.6B \
  --data-dir /data/local/guitar_oia_train/dataset/packed_qwen06b_v10_card_sp \
  --output-dir /data/local/guitar_oia_train/checkpoints/qwen3_0.6b_sft_v10_card \
  --epochs 2 \
  --lr 3.5e-5 \
  --batch-size 2 \
  --grad-accum 8 \
  --max-len 4096

echo "=== [2/2] Evaluating V10 Card-Grounded SFT on Full Stage 2 Suite (cuda:0) ==="
$PY scripts/eval_v10_card_suite.py \
  --model /data/local/guitar_oia_train/checkpoints/qwen3_0.6b_sft_v10_card \
  --use-cards \
  --device cuda:0 \
  --st-n 100 \
  --out /data/local/guitar_oia_train/checkpoints/eval_v10/sft_v10_card.json
