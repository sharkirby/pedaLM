#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

ROOT="/data/local/guitar_oia_train"
PY="$ROOT/venv/bin/python"
OUT_DIR="$ROOT/checkpoints/pedalm_ear_0.6b_grpo_v1"

cd "$ROOT"
rm -rf "$OUT_DIR"

echo "=========================================================="
echo "[$(date -Iseconds)] STAGE 3: Audio-Reward GRPO on PedaLM-Ear-0.6B (GPU 0)"
echo "=========================================================="
"$PY" -u audio_match/train_grpo_ear.py \
  --steps 120 \
  --prompts-per-step 4 \
  --group-size 6 \
  --lr 5e-6 \
  --kl-beta 0.04 \
  --workers 16 \
  --save-every 40 \
  --out-dir "$OUT_DIR"

echo "=========================================================="
echo "[$(date -Iseconds)] EVALUATING GRPO CHECKPOINT ON HELD-OUT SEEN-140"
echo "=========================================================="
CKPT_USE="$OUT_DIR/best"
if [ ! -f "$CKPT_USE/audio_frontend.pt" ]; then
  CKPT_USE="$OUT_DIR/final"
fi
"$PY" -u audio_match/eval_end_to_end.py \
  --data-dir "$ROOT/dataset/audio_match_v1/dataset_v1" \
  --ckpt-dir "$CKPT_USE" \
  --out "$OUT_DIR/eval_grpo_end_to_end.json" \
  --opt-subset 24 \
  --opt-evals 72 \
  --opt-workers 8 \
  --run-multi-guitar

echo "=========================================================="
echo "[$(date -Iseconds)] GRPO + FULL EVAL COMPLETE!"
echo "=========================================================="
