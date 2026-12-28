#!/usr/bin/env bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false

ROOT=/data/local/guitar_oia_train
PY=$ROOT/venv/bin/python
OUT_EVAL=$ROOT/checkpoints/eval_v12
mkdir -p "$OUT_EVAL"

# 0. Ensure no leftover local web demo
pkill -f "uvicorn server:app" 2>/dev/null || true
sleep 1

# 1. Start local Qwen3.8-27B-FP8 vLLM UserSim on :8008 (TP=2, 56% VRAM -> ~14 GB free per 5090!)
if ! curl -sf http://127.0.0.1:8008/v1/models | grep -q "Qwen3.8-27B-FP8"; then
    tmux kill-session -t qwen27_user_sim 2>/dev/null || true
    echo "[$(date -Is)] Launching Qwen3.8-27B-FP8 vLLM UserSim on :8008 ..."
    tmux new-session -d -s qwen27_user_sim "bash $ROOT/scripts/serve_qwen27_usersim.sh > $OUT_EVAL/vllm_usersim.log 2>&1"
    for i in $(seq 1 240); do
        if curl -sf http://127.0.0.1:8008/v1/models | grep -q "Qwen3.8-27B-FP8"; then
            echo "  vLLM UserSim READY after $((i*2))s!"
            break
        fi
        sleep 2
    done
fi
curl -sf http://127.0.0.1:8008/v1/models | grep -q "Qwen3.8-27B-FP8"

echo "[$(date -Is)] === [1/3] Running V12 Full-121 Shared-Prefix auraloss GRPO (60 steps) ==="
"$PY" -u "$ROOT/scripts/train_grpo_v12_full121_auraloss.py" \
  --sft-model "$ROOT/checkpoints/qwen3_0.6b_sft_v12_full121" \
  --out-dir "$ROOT/checkpoints/qwen3_0.6b_grpo_v12_full121_auraloss" \
  --policy-device cuda:0 \
  --ref-device cuda:1 \
  --clap-device cuda:1 \
  --max-steps 60 \
  --batch-episodes 2 \
  --group-size 4 \
  --max-turns 3 \
  --ppo-mb-size 3 \
  --rollout-chunk 2 \
  --lr 1.5e-6 \
  --beta 0.025 \
  --sft-mix-weight 0.03 \
  2>&1 | tee "$OUT_EVAL/v12_grpo_train.log"

echo "[$(date -Is)] === [2/3] Running 48-ep Unseen Multi-Turn Eval (V12 SFT vs V12 GRPO, 100% Static Prefix) ==="
"$PY" -u "$ROOT/scripts/eval_llm_user_multiturn.py" \
  --model-dir "$ROOT/checkpoints/qwen3_0.6b_sft_v12_full121" \
  --model-tag sft_v12_full121 \
  --user-mode qwen \
  --n-scratch 24 --n-edit 24 --max-turns 3 \
  --policy-device cuda:0 --clap-device cuda:1 \
  --full-catalog-v12 --card-dir "$ROOT/card_pipeline/out/cards_v25" \
  --out-json "$OUT_EVAL/sft_v12_qwen_user_48.json"

"$PY" -u "$ROOT/scripts/eval_llm_user_multiturn.py" \
  --model-dir "$ROOT/checkpoints/qwen3_0.6b_grpo_v12_full121_auraloss" \
  --model-tag grpo_v12_full121 \
  --user-mode qwen \
  --n-scratch 24 --n-edit 24 --max-turns 3 \
  --policy-device cuda:0 --clap-device cuda:1 \
  --full-catalog-v12 --card-dir "$ROOT/card_pipeline/out/cards_v25" \
  --out-json "$OUT_EVAL/grpo_v12_qwen_user_48.json"

echo "[$(date -Is)] === [3/3] Stopping vLLM and running Full V12 Canonical+Hammer Suite on V12 GRPO ==="
tmux kill-session -t qwen27_user_sim 2>/dev/null || true
sleep 4

"$PY" -u "$ROOT/scripts/eval_v12_full121_suite.py" \
  --model "$ROOT/checkpoints/qwen3_0.6b_grpo_v12_full121_auraloss" \
  --card-dir "$ROOT/card_pipeline/out/cards_v25" \
  --device cuda:0 \
  --st-n 100 --hammer-st-n 50 \
  --out "$OUT_EVAL/grpo_v12_full121_suite.json"

echo "=== V12 GRPO PIPELINE COMPLETE ==="
