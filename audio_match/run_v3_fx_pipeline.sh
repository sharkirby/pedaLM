#!/usr/bin/env bash
set -euo pipefail

# End-to-End GPU-Polite Upgrade Pipeline for PedaLM-Ear v2 + FXEncoder v3:
#   Step 1: Build Dataset v2 (18k multi-DI boards + verified hard-negs + multi-guitar panning, 100% CPU)
#   Step 2: Train GuitarFXEncoderV3 (~5 GB VRAM, DI-clustered batch + GRL + delta-reg + continuous margin)
#   Step 3: Train PedaLM-Ear-0.6B-v2 SFT (~9 GB VRAM, 3-view 54k pairs)
#   Step 4: Evaluate PedaLM-Ear-0.6B-v2 SFT on Regimes 1-4 (with FXEncoderV3)
#   Step 5: Train PedaLM-Ear-0.6B-grpo-v2 (Physical-primary dual-DI reward + rare-FX penalty)
#   Step 6: Evaluate PedaLM-Ear-0.6B-grpo-v2 on Regimes 1-4 (with FXEncoderV3)

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

ROOT="/data/local/guitar_oia_train"
PY="$ROOT/venv/bin/python"
DATA_V2="$ROOT/dataset/audio_match_v2/dataset_v2"
DATA_V1="$ROOT/dataset/audio_match_v1/dataset_v1"
FX_V3_DIR="$ROOT/checkpoints/guitar_fx_encoder_v3"
FX_V3_CKPT="$FX_V3_DIR/guitar_fx_encoder_v3_best.pt"
EAR_V2_DIR="$ROOT/checkpoints/pedalm_ear_0.6b_v2"
GRPO_V2_DIR="$ROOT/checkpoints/pedalm_ear_0.6b_grpo_v2"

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
    sleep 30
  done
}

cd "$ROOT"

echo "=========================================================="
echo "[$(date -Iseconds)] STEP 1/6: Build Dataset v2 (100% CPU, 16 workers)"
echo "=========================================================="
if [ ! -f "$DATA_V2/dataset_summary.json" ]; then
  "$PY" -u audio_match/build_audio_match_dataset_v2.py \
    --out-dir "$DATA_V2" \
    --target-train-boards 18000 \
    --val-boards 600 \
    --pan-deg-ratio 0.45 \
    --workers 16
else
  echo "  [Skip] $DATA_V2/dataset_summary.json already exists."
fi

echo "=========================================================="
echo "[$(date -Iseconds)] STEP 2/6: Train GuitarFXEncoderV3 (~5 GB VRAM)"
echo "=========================================================="
if [ ! -f "$FX_V3_CKPT" ]; then
  pick_gpu_with_free_mb 5500
  export CUDA_VISIBLE_DEVICES="$PICKED_GPU"
  "$PY" -u audio_match/train_fx_encoder_v3.py \
    --data-v2 "$DATA_V2" \
    --data-v1 "$DATA_V1" \
    --out-dir "$FX_V3_DIR" \
    --epochs 35 \
    --batch-size 96 \
    --dis-per-batch 10 \
    --lr 6e-4 \
    --workers 6
else
  echo "  [Skip] $FX_V3_CKPT already exists."
fi

echo "=========================================================="
echo "[$(date -Iseconds)] STEP 3/6: Train PedaLM-Ear-0.6B-v2 SFT (3-view 54k pairs)"
echo "=========================================================="
if [ ! -f "$EAR_V2_DIR/best/audio_frontend.pt" ]; then
  pick_gpu_with_free_mb 10000
  export CUDA_VISIBLE_DEVICES="$PICKED_GPU"
  "$PY" -u audio_match/train_pedalm_ear_v2.py \
    --data-dir "$DATA_V2" \
    --fx-ckpt "$FX_V3_CKPT" \
    --base-llm "$ROOT/checkpoints/qwen3_0.6b_sft_v3_3_full140" \
    --out-dir "$EAR_V2_DIR" \
    --stage1-epochs 1 \
    --stage2-epochs 3 \
    --batch-size 8 \
    --grad-accum 4 \
    --ntl-weight 0.20 \
    --workers 4
else
  echo "  [Skip] $EAR_V2_DIR/best/audio_frontend.pt already exists."
fi

echo "=========================================================="
echo "[$(date -Iseconds)] STEP 4/6: Eval PedaLM-Ear-0.6B-v2 SFT (Regimes 1-4)"
echo "=========================================================="
if [ ! -f "$EAR_V2_DIR/eval_sft_v2_report.json" ]; then
  pick_gpu_with_free_mb 7000
  export CUDA_VISIBLE_DEVICES="$PICKED_GPU"
  "$PY" -u audio_match/eval_end_to_end.py \
    --data-dir "$DATA_V1" \
    --ckpt-dir "$EAR_V2_DIR/best" \
    --fx-ckpt "$FX_V3_CKPT" \
    --out "$EAR_V2_DIR/eval_sft_v2_report.json" \
    --opt-subset 24 \
    --opt-evals 72 \
    --opt-workers 8 \
    --run-multi-guitar
else
  echo "  [Skip] $EAR_V2_DIR/eval_sft_v2_report.json already exists."
fi

echo "=========================================================="
echo "[$(date -Iseconds)] STEP 5/6: Train PedaLM-Ear-0.6B-grpo-v2 (Physical Dual-DI)"
echo "=========================================================="
if [ ! -f "$GRPO_V2_DIR/best/audio_frontend.pt" ]; then
  pick_gpu_with_free_mb 11000
  export CUDA_VISIBLE_DEVICES="$PICKED_GPU"
  "$PY" -u audio_match/train_grpo_ear_v2.py \
    --data-dir "$DATA_V2" \
    --sft-ckpt "$EAR_V2_DIR/best" \
    --fx-ckpt "$FX_V3_CKPT" \
    --out-dir "$GRPO_V2_DIR" \
    --steps 140 \
    --prompts-per-step 4 \
    --group-size 6 \
    --lr 4e-6 \
    --kl-beta 0.07 \
    --temperature 0.75 \
    --workers 16
else
  echo "  [Skip] $GRPO_V2_DIR/best/audio_frontend.pt already exists."
fi

echo "=========================================================="
echo "[$(date -Iseconds)] STEP 6/6: Eval PedaLM-Ear-0.6B-grpo-v2 (Regimes 1-4)"
echo "=========================================================="
if [ ! -f "$GRPO_V2_DIR/eval_grpo_v2_report.json" ]; then
  pick_gpu_with_free_mb 7000
  export CUDA_VISIBLE_DEVICES="$PICKED_GPU"
  "$PY" -u audio_match/eval_end_to_end.py \
    --data-dir "$DATA_V1" \
    --ckpt-dir "$GRPO_V2_DIR/best" \
    --fx-ckpt "$FX_V3_CKPT" \
    --out "$GRPO_V2_DIR/eval_grpo_v2_report.json" \
    --opt-subset 24 \
    --opt-evals 72 \
    --opt-workers 8 \
    --run-multi-guitar
else
  echo "  [Skip] $GRPO_V2_DIR/eval_grpo_v2_report.json already exists."
fi

echo "=========================================================="
echo "[$(date -Iseconds)] ALL EAR V2 + FXENCODER V3 PIPELINE STAGES COMPLETE!"
echo "=========================================================="
