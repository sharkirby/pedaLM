#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

ROOT="/data/local/guitar_oia_train"
PY="$ROOT/venv/bin/python"
SFT_DIR="$ROOT/checkpoints/qwen3_0.6b_sft_v11_hammer"
GRPO_DIR="$ROOT/checkpoints/qwen3_0.6b_grpo_v11_hammer_auraloss"
V10_GRPO="$ROOT/checkpoints/qwen3_0.6b_grpo_v10_card_auraloss"
OUT_EVAL="$ROOT/checkpoints/eval_v11"
mkdir -p "$OUT_EVAL"

# 0. Ensure no leftover local web demo
pkill -f "uvicorn server:app" 2>/dev/null || true
sleep 2

# 1. Start local vLLM Qwen3.8-27B-FP8 User Simulator (:8008) reusing tested serve_qwen27_usersim.sh
if ! curl -sf http://127.0.0.1:8008/v1/models | grep -q "Qwen3.8-27B-FP8"; then
  if ! tmux has-session -t qwen27_user_sim 2>/dev/null; then
    echo "[$(date -Is)] Launching local Qwen3.8-27B-FP8 vLLM UserSim on :8008 ..."
    tmux new-session -d -s qwen27_user_sim "bash $ROOT/scripts/serve_qwen27_usersim.sh > $OUT_EVAL/vllm_usersim.log 2>&1"
  fi
  for i in $(seq 1 240); do
    if curl -sf http://127.0.0.1:8008/v1/models | grep -q "Qwen3.8-27B-FP8"; then
      echo "  vLLM UserSim READY after $((i*2))s!"
      break
    fi
    sleep 2
  done
fi
curl -sf http://127.0.0.1:8008/v1/models | grep -q "Qwen3.8-27B-FP8"

# 2. Train V11 Hammer + Higher-KL auraloss Online Multi-Turn GRPO on Card-Psycho v2.5 + GearRAG v3.0 (K=10)
echo "[$(date -Is)] === [1/4] Training V11 Hammer+Auraloss+CardV2.5 Online Multi-Turn GRPO (80 steps) ==="
"$PY" -u "$ROOT/scripts/train_grpo_v11_hammer_auraloss.py" \
  --init-model "$SFT_DIR" \
  --ref-model "$SFT_DIR" \
  --output-dir "$GRPO_DIR" \
  --card-dir "$ROOT/card_pipeline/out/cards_v25" \
  --scratch-k 10 \
  --max-steps 80 \
  --episodes-per-step 4 \
  --group-size 4 \
  --max-turns 3 \
  --ppo-epochs 2 \
  --lr 2.0e-6 \
  --beta 0.025 \
  --gamma 0.85 \
  --eps-low 0.20 \
  --eps-high 0.28 \
  --sft-mix-weight 0.03 \
  --marginal-bal-lambda 0.14 \
  --group-div-alpha 0.16 \
  --p-hammer-anon 0.30 \
  --temperature 0.82 \
  --max-new-tokens 640 \
  --lv2-workers 8 \
  --policy-device cuda:0 \
  --ref-device cuda:1 \
  2>&1 | tee "$OUT_EVAL/v11_grpo_train.log"

# 3. Interactive 48-Episode Eval (Qwen3.8-27B UserSim, Card-Psycho v2.5 + GearRAG v3.0 K=10 + auraloss)
echo "[$(date -Is)] === [2/4] Interactive 48-Ep Eval: SFT V11 Hammer vs GRPO V11 Hammer (Card v2.5 K=10) ==="
"$PY" -u "$ROOT/scripts/eval_llm_user_multiturn.py" \
  --model-dir "$SFT_DIR" \
  --model-tag sft_v11_hammer \
  --use-cards \
  --card-dir "$ROOT/card_pipeline/out/cards_v25" \
  --scratch-k 10 \
  --user-mode qwen \
  --n-scratch 24 --n-edit 24 --max-turns 3 \
  --policy-device cuda:0 --clap-device cuda:1 \
  --out-json "$OUT_EVAL/sft_v11_hammer_qwen_user_48.json"

"$PY" -u "$ROOT/scripts/eval_llm_user_multiturn.py" \
  --model-dir "$GRPO_DIR" \
  --model-tag grpo_v11_hammer \
  --use-cards \
  --card-dir "$ROOT/card_pipeline/out/cards_v25" \
  --scratch-k 10 \
  --user-mode qwen \
  --n-scratch 24 --n-edit 24 --max-turns 3 \
  --policy-device cuda:0 --clap-device cuda:1 \
  --out-json "$OUT_EVAL/grpo_v11_hammer_qwen_user_48.json"

# 4. Stop vLLM cleanly to free both RTX 5090s, then run Full Stage 3 Hammer Ablation + Counterfactual Suite on GRPO V11!
echo "[$(date -Is)] === [3/4] Stopping vLLM UserSim to free full GPUs ==="
tmux kill-session -t qwen27_user_sim 2>/dev/null || true
sleep 4

echo "[$(date -Is)] === [4/4] Full Stage 3 Hammer Ablation + Counterfactual Suite (GRPO V11 Card v2.5 K=10 + v2 K=9) ==="
"$PY" -u "$ROOT/scripts/eval_v11_hammer_suite.py" \
  --model "$GRPO_DIR" \
  --card-dir "$ROOT/card_pipeline/out/cards_v25" \
  --scratch-k 10 \
  --device cuda:0 \
  --st-n 100 \
  --out "$OUT_EVAL/grpo_v11_hammer_v25.json" &
P1=$!
"$PY" -u "$ROOT/scripts/eval_v11_hammer_suite.py" \
  --model "$GRPO_DIR" \
  --card-dir "$ROOT/card_pipeline/out/cards_v2" \
  --scratch-k 9 \
  --device cuda:1 \
  --st-n 100 \
  --out "$OUT_EVAL/grpo_v11_hammer_v2.json" &
P2=$!
wait $P1
wait $P2

echo "[$(date -Is)] V11_HAMMER_STAGE3_ALL_DONE!"
