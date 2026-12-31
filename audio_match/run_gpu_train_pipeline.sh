#!/usr/bin/env bash
set -euo pipefail

# GPU-Polite Full Training + Evaluation Pipeline for PedaLM-Ear Audio-to-Rig v1:
#   Stage 1: 48 kHz Stereo GuitarFXEncoderV2 (~3 GB VRAM, ~5-7 min on RTX 5090)
#   Stage 2: Qwen3-0.6B PedaLM-Ear LALM (Stage-1 Alignment + Stage-2 Joint SFT w/ NTL, ~9 GB VRAM, ~15-20 min)
#   Stage 3: End-to-End Held-Out Seen-140 Evaluation (Paired Auraloss + Unpaired Clean + SepDeg + Multi-Guitar Mix)

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

ROOT="/data/local/guitar_oia_train"
PY="$ROOT/venv/bin/python"
DATA_DIR="$ROOT/dataset/audio_match_v1/dataset_v1"
FX_DIR="$ROOT/checkpoints/guitar_fx_encoder_v2"
EAR_DIR="$ROOT/checkpoints/pedalm_ear_0.6b_v1"

pick_gpu_with_free_mb() {
  local need_mb="$1"
  while true; do
    local f0 f1
    f0=$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
    f1=$(nvidia-smi --id=1 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
    if [ "$f1" -ge "$need_mb" ] && [ "$f1" -ge "$f0" ]; then
      PICKED_GPU="1"
      echo "[$(date -Iseconds)] Selected GPU 1 (free=${f1} MiB >= need=${need_mb} MiB; GPU0 free=${f0} MiB)"
      return 0
    elif [ "$f0" -ge "$need_mb" ]; then
      PICKED_GPU="0"
      echo "[$(date -Iseconds)] Selected GPU 0 (free=${f0} MiB >= need=${need_mb} MiB; GPU1 free=${f1} MiB)"
      return 0
    fi
    echo "[$(date -Iseconds)] Waiting for GPU with >=${need_mb} MiB free (GPU0=${f0} MiB, GPU1=${f1} MiB)..."
    sleep 20
  done
}

cd "$ROOT"

echo "=========================================================="
echo "[$(date -Iseconds)] STAGE 1: Training 48kHz Stereo GuitarFXEncoderV2"
echo "=========================================================="
if [ ! -f "$FX_DIR/guitar_fx_encoder_v2_best.pt" ]; then
  pick_gpu_with_free_mb 6000
  export CUDA_VISIBLE_DEVICES="$PICKED_GPU"
  "$PY" -u audio_match/train_fx_encoder.py \
    --data-dir "$DATA_DIR" \
    --out-dir "$FX_DIR" \
    --epochs 30 \
    --batch-size 96 \
    --lr 6e-4 \
    --workers 6
else
  echo "  [Skip] $FX_DIR/guitar_fx_encoder_v2_best.pt already exists."
fi

echo "=========================================================="
echo "[$(date -Iseconds)] STAGE 2: Training Qwen3-0.6B PedaLM-Ear-0.6B LALM"
echo "=========================================================="
if [ ! -f "$EAR_DIR/best/audio_frontend.pt" ]; then
  pick_gpu_with_free_mb 10000
  export CUDA_VISIBLE_DEVICES="$PICKED_GPU"
  "$PY" -u audio_match/train_pedalm_ear.py \
    --data-dir "$DATA_DIR" \
    --fx-ckpt "$FX_DIR/guitar_fx_encoder_v2_best.pt" \
    --base-llm "$ROOT/checkpoints/qwen3_0.6b_sft_v3_3_full140" \
    --out-dir "$EAR_DIR" \
    --stage1-epochs 1 \
    --stage2-epochs 3 \
    --batch-size 8 \
    --grad-accum 4 \
    --ntl-weight 0.20 \
    --workers 4
else
  echo "  [Skip] $EAR_DIR/best/audio_frontend.pt already exists."
fi

echo "=========================================================="
echo "[$(date -Iseconds)] STAGE 3: End-to-End Evaluation (Paired + Unpaired + Multi-Guitar)"
echo "=========================================================="
pick_gpu_with_free_mb 8000
export CUDA_VISIBLE_DEVICES="$PICKED_GPU"
"$PY" -u audio_match/eval_end_to_end.py \
  --data-dir "$DATA_DIR" \
  --ckpt-dir "$EAR_DIR/best" \
  --out "$EAR_DIR/eval_end_to_end_report.json" \
  --opt-subset 24 \
  --opt-evals 72 \
  --opt-workers 8 \
  --run-multi-guitar

echo "=========================================================="
echo "[$(date -Iseconds)] ALL PEDALM-EAR PIPELINE STAGES COMPLETE!"
echo "=========================================================="
