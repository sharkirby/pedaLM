#!/usr/bin/env bash
set -euo pipefail

# Resume Full-140 v3.3 from already-trained Stage-1 SFT (`qwen3_0.6b_sft_v3_3_full140`):
#   STEP 2: Eval SFT_v3_3_full140 (Seen-140 + NDSP-GT-64 via Bridge + MC48/E28) + GRPO_v3_2 on NDSP-GT-64
#   STEP 3: Stage-2 Anti-Goodhart FP32 GRPO Full-140 (96 steps, --no-a2t --no-holdout --hybrid-hammer)
#   STEP 4: Eval GRPO_v3_3_full140 (s96 + s48) on Explicit-32 + Seen-140 + NDSP-GT-64 + MC48/E28 via Bridge!

GPU_MEM_0=$(nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
GPU_MEM_1=$(nvidia-smi --id=1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
echo "[GPU Check] GPU0=${GPU_MEM_0}MiB | GPU1=${GPU_MEM_1}MiB"

if [ "$GPU_MEM_0" -lt 2000 ]; then
  export CUDA_VISIBLE_DEVICES=0
  echo "[GPU Plan] Running Full-140 v3.3 Stage 2-4 on free GPU 0!"
elif [ "$GPU_MEM_1" -lt 2000 ]; then
  export CUDA_VISIBLE_DEVICES=1
  echo "[GPU Plan] Running Full-140 v3.3 Stage 2-4 on free GPU 1!"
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
SFT_CKPT="$ROOT/checkpoints/qwen3_0.6b_sft_v3_3_full140"
GRPO_CKPT="$ROOT/checkpoints/qwen3_0.6b_grpo_v3_3_full140"
CARDS_140="$ROOT/card_pipeline/out/cards_v3_3_140"
NDSP_CARDS="$ROOT/card_pipeline/out/cards_ndsp113_v3_2"
NDSP_CARDS_CAL="$ROOT/card_pipeline/out/cards_ndsp113_v3_2_cal"
mkdir -p "$EVAL_OUT"
cd "$ROOT"

echo "=========================================================="
echo "[$(date -Iseconds)] STEP 2: Eval Stage-1 SFT_v3_3_full140 + GRPO_v3_2 baseline on NDSP-GT-64"
echo "=========================================================="
"$PY" -u scripts/eval_v33_full140_and_ndsp_gt64.py --mode seen140 --tag SFT_v3_3_full140 --model "$SFT_CKPT" --lv2-card-dir "$CARDS_140" --device cuda:0 --out "$EVAL_OUT/seen140_SFT_v3_3_full140.json"
"$PY" -u scripts/eval_v33_full140_and_ndsp_gt64.py --mode ndsp_gt64 --tag SFT_v3_3_full140_cal --model "$SFT_CKPT" --ndsp-card-dir "$NDSP_CARDS_CAL" --device cuda:0 --out "$EVAL_OUT/ndsp_gt64_SFT_v3_3_full140_cal.json"
"$PY" -u scripts/eval_v33_full140_and_ndsp_gt64.py --mode ndsp_gt64 --tag GRPO_v3_2_cal --model "$ROOT/checkpoints/qwen3_0.6b_grpo_psycho_v3_2" --ndsp-card-dir "$NDSP_CARDS_CAL" --device cuda:0 --out "$EVAL_OUT/ndsp_gt64_GRPO_v3_2_cal.json"
"$PY" -u scripts/eval_unseen_benchmarks.py --mode ndsp_mc48 --tag SFT_v3_3_full140 --model "$SFT_CKPT" --device cuda:0 --lv2-card-dir "$CARDS_140" --ndsp-card-dir "$NDSP_CARDS" --out "$EVAL_OUT/ndsp_mc48_SFT_v3_3_full140.json"
"$PY" -u scripts/eval_unseen_benchmarks.py --mode ndsp_mc48 --tag SFT_v3_3_full140_cal --model "$SFT_CKPT" --device cuda:0 --lv2-card-dir "$CARDS_140" --ndsp-card-dir "$NDSP_CARDS_CAL" --out "$EVAL_OUT/ndsp_mc48_SFT_v3_3_full140_cal.json"

echo "=========================================================="
echo "[$(date -Iseconds)] STEP 3: Stage-2 Anti-Goodhart FP32 GRPO v3.3 Full-140 (--no-a2t --no-holdout --hybrid-hammer, 96 steps)"
echo "=========================================================="
rm -rf "$GRPO_CKPT"
"$PY" -u scripts/train_grpo_debiased_clap.py \
  --card-dir "$CARDS_140" \
  --no-a2t \
  --no-holdout \
  --hybrid-hammer \
  --clean-st-pools "$ROOT/dataset/audit_v33_full140/clean_st_pool_v33_full140.jsonl" \
  --clean-mt-pool "$ROOT/dataset/audit_v33_full140/clean_mt_pool_v33_full140.jsonl" \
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
echo "[$(date -Iseconds)] STEP 4: Eval GRPO_v3_3_full140 (s96 & s48) on Explicit-32 + Seen-140 + NDSP-GT-64 + MC48/E28"
echo "=========================================================="
"$PY" -u scripts/eval_explicit_instructions_v32.py --no-holdout --model "$GRPO_CKPT" --card-dir "$CARDS_140" --device cuda:0 --out "$EVAL_OUT/explicit32_GRPO_v3_3_full140.json"
"$PY" -u scripts/eval_v33_full140_and_ndsp_gt64.py --mode seen140 --tag GRPO_v3_3_full140 --model "$GRPO_CKPT" --lv2-card-dir "$CARDS_140" --device cuda:0 --with-trie --out "$EVAL_OUT/seen140_GRPO_v3_3_full140.json"
"$PY" -u scripts/eval_v33_full140_and_ndsp_gt64.py --mode ndsp_gt64 --tag GRPO_v3_3_full140_cal --model "$GRPO_CKPT" --ndsp-card-dir "$NDSP_CARDS_CAL" --device cuda:0 --with-trie --out "$EVAL_OUT/ndsp_gt64_GRPO_v3_3_full140_cal.json"
"$PY" -u scripts/eval_v33_full140_and_ndsp_gt64.py --mode ndsp_gt64 --tag GRPO_v3_3_full140_uncal --model "$GRPO_CKPT" --ndsp-card-dir "$NDSP_CARDS" --device cuda:0 --out "$EVAL_OUT/ndsp_gt64_GRPO_v3_3_full140_uncal.json"
if [ -f "$GRPO_CKPT/ckpt_step48/config.json" ]; then
  "$PY" -u scripts/eval_v33_full140_and_ndsp_gt64.py --mode ndsp_gt64 --tag GRPO_v3_3_full140_s48_cal --model "$GRPO_CKPT/ckpt_step48" --ndsp-card-dir "$NDSP_CARDS_CAL" --device cuda:0 --out "$EVAL_OUT/ndsp_gt64_GRPO_v3_3_full140_s48_cal.json"
fi
"$PY" -u scripts/eval_unseen_benchmarks.py --mode ndsp_mc48 --tag GRPO_v3_3_full140 --model "$GRPO_CKPT" --device cuda:0 --lv2-card-dir "$CARDS_140" --ndsp-card-dir "$NDSP_CARDS" --out "$EVAL_OUT/ndsp_mc48_GRPO_v3_3_full140.json"
"$PY" -u scripts/eval_unseen_benchmarks.py --mode ndsp_mc48 --tag GRPO_v3_3_full140_cal --model "$GRPO_CKPT" --device cuda:0 --lv2-card-dir "$CARDS_140" --ndsp-card-dir "$NDSP_CARDS_CAL" --out "$EVAL_OUT/ndsp_mc48_GRPO_v3_3_full140_cal.json"
"$PY" -u scripts/ndsp_remote_client.py eval-mc48 \
  --infer-json \
    "$EVAL_OUT/ndsp_mc48_SFT_v3_3_full140.json" \
    "$EVAL_OUT/ndsp_mc48_SFT_v3_3_full140_cal.json" \
    "$EVAL_OUT/ndsp_mc48_GRPO_v3_3_full140.json" \
    "$EVAL_OUT/ndsp_mc48_GRPO_v3_3_full140_cal.json" \
  --out-dir "$EVAL_OUT/bridge_mc48"

echo "=========================================================="
echo "[$(date -Iseconds)] ALL FULL-140 v3.3 STAGE 2-4 COMPLETE!"
echo "=========================================================="
