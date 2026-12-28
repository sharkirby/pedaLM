#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd /data/local/guitar_oia_train
PY=/data/local/guitar_oia_train/venv/bin/python
DATA_DIR=/data/local/guitar_oia_train/dataset/packed_qwen06b_v11_hammer_sp
OUT_DIR=/data/local/guitar_oia_train/checkpoints/qwen3_0.6b_sft_v11_hammer
EVAL_DIR=/data/local/guitar_oia_train/checkpoints/eval_v11
mkdir -p "$EVAL_DIR"

# Detect free VRAM on GPU 0 & GPU 1 to avoid OOM if GPU 0 is shared with another container
FREE0=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)
FREE1=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1)
echo "[$(date -Is)] GPU free MiB: GPU0=${FREE0}, GPU1=${FREE1}"

if [ "$FREE0" -ge 27000 ] && [ "$FREE1" -ge 27000 ]; then
  echo "=== [1/2] Starting V11 Hammer Card SFT (2x RTX 5090 DDP, bs=2, ga=8, eff_bs=32, 2 epochs) ==="
  CUDA_VISIBLE_DEVICES=0,1 $PY -m torch.distributed.run --nproc_per_node=2 --master_port=29614 \
    scripts/train_sft_v10_card.py \
    --model /data/local/models/Qwen3-0.6B \
    --data-dir "$DATA_DIR" \
    --output-dir "$OUT_DIR" \
    --epochs 2 \
    --lr 3.5e-5 \
    --batch-size 2 \
    --grad-accum 8 \
    --max-len 4096
  EVAL_DEV="cuda:0"
else
  # Pick the GPU with more free VRAM (typically GPU 1 with 32 GiB free)
  if [ "$FREE1" -ge "$FREE0" ]; then
    BEST_GPU=1
  else
    BEST_GPU=0
  fi
  echo "=== [1/2] Starting V11 Hammer Card SFT (Single RTX 5090 GPU${BEST_GPU}, bs=2, ga=16, eff_bs=32, 2 epochs) ==="
  CUDA_VISIBLE_DEVICES=$BEST_GPU $PY scripts/train_sft_v10_card.py \
    --model /data/local/models/Qwen3-0.6B \
    --data-dir "$DATA_DIR" \
    --output-dir "$OUT_DIR" \
    --epochs 2 \
    --lr 3.5e-5 \
    --batch-size 2 \
    --grad-accum 16 \
    --max-len 4096
  EVAL_DEV="cuda:${BEST_GPU}"
fi

echo "=== [2/2] Evaluating V11 Hammer Card SFT on Stage 3 Hammer Ablation + Counterfactual Suite (${EVAL_DEV}) ==="
$PY -u scripts/eval_v11_hammer_suite.py \
  --model "$OUT_DIR" \
  --device "$EVAL_DEV" \
  --st-n 100 \
  --out "$EVAL_DIR/sft_v11_hammer.json"

echo "[$(date -Is)] V11_HAMMER_SFT_AND_EVAL_DONE!"
