#!/usr/bin/env bash
set -euo pipefail

# Resume ONLY the remaining Stage-4 NDSP-GT-64 + MC48/E28 + 4-Template CLAP-A2T + Blind-Ear Judge steps
# (Stage-1 SFT, Stage-3 96-step GRPO, Explicit-32, and Seen-140 are ALREADY COMPLETE!)

GPU_MEM_0=$(nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
GPU_MEM_1=$(nvidia-smi --id=1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
echo "[GPU Check] GPU0=${GPU_MEM_0}MiB | GPU1=${GPU_MEM_1}MiB"

if [ "$GPU_MEM_0" -lt 2000 ]; then
  export CUDA_VISIBLE_DEVICES=0
  echo "[GPU Plan] Running Stage-4 NDSP Resume on free GPU 0!"
elif [ "$GPU_MEM_1" -lt 2000 ]; then
  export CUDA_VISIBLE_DEVICES=1
  echo "[GPU Plan] Running Stage-4 NDSP Resume on free GPU 1!"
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
EVAL_OUT="$ROOT/checkpoints/eval_v3_3_full140"
GRPO_CKPT="$ROOT/checkpoints/qwen3_0.6b_grpo_v3_3_full140"
CARDS_140="$ROOT/card_pipeline/out/cards_v3_3_140"
NDSP_CARDS="$ROOT/card_pipeline/out/cards_ndsp113_v3_2"
NDSP_CARDS_CAL="$ROOT/card_pipeline/out/cards_ndsp113_v3_2_cal"
mkdir -p "$EVAL_OUT"
cd "$ROOT"

echo "=== [1/7] Bridge Health Check ==="
"$PY" -u scripts/ndsp_remote_client.py health

echo "=== [2/7] NDSP-GT-64: GRPO_v3_3_full140_cal (free + trie) ==="
if [ ! -f "$EVAL_OUT/ndsp_gt64_GRPO_v3_3_full140_cal.json" ]; then
  "$PY" -u scripts/eval_v33_full140_and_ndsp_gt64.py \
    --mode ndsp_gt64 --tag GRPO_v3_3_full140_cal \
    --model "$GRPO_CKPT" --ndsp-card-dir "$NDSP_CARDS_CAL" \
    --device cuda:0 --with-trie \
    --out "$EVAL_OUT/ndsp_gt64_GRPO_v3_3_full140_cal.json"
fi

echo "=== [3/7] NDSP-GT-64: GRPO_v3_3_full140_uncal & s48_cal ==="
if [ ! -f "$EVAL_OUT/ndsp_gt64_GRPO_v3_3_full140_uncal.json" ]; then
  "$PY" -u scripts/eval_v33_full140_and_ndsp_gt64.py \
    --mode ndsp_gt64 --tag GRPO_v3_3_full140_uncal \
    --model "$GRPO_CKPT" --ndsp-card-dir "$NDSP_CARDS" \
    --device cuda:0 \
    --out "$EVAL_OUT/ndsp_gt64_GRPO_v3_3_full140_uncal.json"
fi
if [ -f "$GRPO_CKPT/ckpt_step48/config.json" ] && [ ! -f "$EVAL_OUT/ndsp_gt64_GRPO_v3_3_full140_s48_cal.json" ]; then
  "$PY" -u scripts/eval_v33_full140_and_ndsp_gt64.py \
    --mode ndsp_gt64 --tag GRPO_v3_3_full140_s48_cal \
    --model "$GRPO_CKPT/ckpt_step48" --ndsp-card-dir "$NDSP_CARDS_CAL" \
    --device cuda:0 \
    --out "$EVAL_OUT/ndsp_gt64_GRPO_v3_3_full140_s48_cal.json"
fi

echo "=== [4/7] MC48 + E28 GPU Inference: GRPO_v3_3_full140 (uncal & cal) ==="
if [ ! -f "$EVAL_OUT/ndsp_mc48_GRPO_v3_3_full140.json" ]; then
  "$PY" -u scripts/eval_unseen_benchmarks.py \
    --mode ndsp_mc48 --tag GRPO_v3_3_full140 \
    --model "$GRPO_CKPT" --device cuda:0 \
    --lv2-card-dir "$CARDS_140" --ndsp-card-dir "$NDSP_CARDS" \
    --out "$EVAL_OUT/ndsp_mc48_GRPO_v3_3_full140.json"
fi
if [ ! -f "$EVAL_OUT/ndsp_mc48_GRPO_v3_3_full140_cal.json" ]; then
  "$PY" -u scripts/eval_unseen_benchmarks.py \
    --mode ndsp_mc48 --tag GRPO_v3_3_full140_cal \
    --model "$GRPO_CKPT" --device cuda:0 \
    --lv2-card-dir "$CARDS_140" --ndsp-card-dir "$NDSP_CARDS_CAL" \
    --out "$EVAL_OUT/ndsp_mc48_GRPO_v3_3_full140_cal.json"
fi

echo "=== [5/7] Bridge MC48+E28 Render (GRPO uncal & cal; SFT already cached) ==="
"$PY" -u scripts/ndsp_remote_client.py eval-mc48 \
  --infer-json \
    "$EVAL_OUT/ndsp_mc48_GRPO_v3_3_full140.json" \
    "$EVAL_OUT/ndsp_mc48_GRPO_v3_3_full140_cal.json" \
  --out-dir "$EVAL_OUT/bridge_mc48"

echo "=== [6/7] Unified 4-Template CLAP-A2T Scoring (exact score_mc48_clap.py math) ==="
"$PY" -u scripts/score_mc48_v33_clap.py \
  --report-json "$EVAL_OUT/bridge_mc48/mc48_local_render_report.json" \
  --wav-dir "$EVAL_OUT/bridge_mc48/rendered_wavs" \
  --device cuda:0 \
  --out "$EVAL_OUT/mc48_v33_all_clap.json"

echo "=== [7/7] Bidirectional Debiased Blind-Ear Audio Judge (gpt-6.3-astra, 24 odd IDs, LR+RL swap) ==="
"$PY" -u scripts/eval_mc48_v32_blind_ear.py \
  --out "$EVAL_OUT/mc48_v33_blind_ear_judge.json" \
  --strip-dir "$EVAL_OUT/blind_ear_strips" \
  --wav-dir "$EVAL_OUT/bridge_mc48/rendered_wavs" \
  --wav-dir "$ROOT/checkpoints/eval_unseen_debiased/mc48_wavs" \
  --workers 6 \
  --matchup "GRPO_v3.3_cal_vs_GRPO_v3.2_cal=GRPO_v3_3_full140_cal__MC48_free::GRPO_v3_2_cal__MC48_free" \
  --matchup "GRPO_v3.3_cal_vs_SFT_v3.3_cal=GRPO_v3_3_full140_cal__MC48_free::SFT_v3_3_full140_cal__MC48_free" \
  --matchup "GRPO_v3.3_cal_vs_DeepSeek_V4.1=GRPO_v3_3_full140_cal__MC48_free::DeepSeek_V4.1__MC48_free" \
  --matchup "GRPO_v3.3_cal_vs_Astra_6.3=GRPO_v3_3_full140_cal__MC48_free::Astra_6.3__MC48_free"

echo "=========================================================="
echo "[$(date -Iseconds)] ALL STAGE-4 NDSP + 4-TEMPLATE CLAP + BLIND-EAR JUDGE COMPLETE!"
echo "=========================================================="
