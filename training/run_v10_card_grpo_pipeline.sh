#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

ROOT="/data/local/guitar_oia_train"
PY="$ROOT/venv/bin/python"
SFT_DIR="$ROOT/checkpoints/qwen3_0.6b_sft_v10_card"
GRPO_DIR="$ROOT/checkpoints/qwen3_0.6b_grpo_v10_card_auraloss"
OUT_EVAL="$ROOT/checkpoints/eval_v10"
mkdir -p "$OUT_EVAL"

# 0. Free any leftover local web demo on 5090 (standing directive: public testing via ModelScope only!)
pkill -f "uvicorn server:app" 2>/dev/null || true
sleep 2

# 1. Start local vLLM Qwen3.8-27B-FP8 User Simulator (:8008) co-resident using tested serve_qwen27_usersim.sh
if ! curl -sf http://127.0.0.1:8008/v1/models | grep -q "Qwen3.8-27B-FP8"; then
  if ! tmux has-session -t qwen27_user_sim 2>/dev/null; then
    echo "[$(date -Is)] Launching local Qwen3.8-27B-FP8 vLLM UserSim on :8008 ..."
    tmux new-session -d -s qwen27_user_sim "bash $ROOT/scripts/serve_qwen27_usersim.sh > $OUT_EVAL/vllm_usersim.log 2>&1"
  else
    echo "[$(date -Is)] Waiting for existing qwen27_user_sim tmux session to finish loading on :8008 ..."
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

# 2. Train V10 Card+Auraloss Online Multi-Turn GRPO (96 steps, G=4, K=3)
echo "[$(date -Is)] === [1/4] Training V10 Card+Auraloss Online Multi-Turn GRPO (96 steps) ==="
"$PY" -u "$ROOT/scripts/train_grpo_v10_card_auraloss.py" \
  --init-model "$SFT_DIR" \
  --ref-model "$SFT_DIR" \
  --output-dir "$GRPO_DIR" \
  --max-steps 96 \
  --episodes-per-step 4 \
  --group-size 4 \
  --max-turns 3 \
  --ppo-epochs 2 \
  --lr 7e-7 \
  --beta 0.06 \
  --gamma 0.85 \
  --eps-low 0.20 \
  --eps-high 0.28 \
  --sft-mix-weight 0.08 \
  --marginal-bal-lambda 0.14 \
  --group-div-alpha 0.16 \
  --temperature 0.80 \
  --max-new-tokens 640 \
  --lv2-workers 8 \
  --policy-device cuda:0 \
  --ref-device cuda:1 \
  2>&1 | tee "$OUT_EVAL/v10_grpo_train.log"

# 3. Interactive 48-Episode Eval (Qwen3.8-27B UserSim, pure zero-peeking GearRAG + auraloss)
echo "[$(date -Is)] === [2/4] Interactive 48-Ep Eval: SFT V10 Card vs GRPO V10 Card+Auraloss ==="
"$PY" -u "$ROOT/scripts/eval_llm_user_multiturn.py" \
  --model-dir "$SFT_DIR" \
  --model-tag sft_v10_card \
  --use-cards \
  --user-mode qwen \
  --n-scratch 24 --n-edit 24 --max-turns 3 \
  --policy-device cuda:0 --clap-device cuda:1 \
  --out-json "$OUT_EVAL/sft_v10_card_qwen_user_48.json"

"$PY" -u "$ROOT/scripts/eval_llm_user_multiturn.py" \
  --model-dir "$GRPO_DIR" \
  --model-tag grpo_v10_card \
  --use-cards \
  --user-mode qwen \
  --n-scratch 24 --n-edit 24 --max-turns 3 \
  --policy-device cuda:0 --clap-device cuda:1 \
  --out-json "$OUT_EVAL/grpo_v10_card_qwen_user_48.json"

# 4. Stop vLLM cleanly to free both RTX 5090s, then run Full Stage 2 BugFix + ST auraloss Suite
echo "[$(date -Is)] === [3/4] Stopping vLLM UserSim to free full GPUs ==="
tmux kill-session -t qwen27_user_sim 2>/dev/null || true
sleep 4

echo "[$(date -Is)] === [4/4] Full Stage 2 BugFix + User Bad-Case + ST auraloss Eval (GRPO V10 Card) ==="
"$PY" -u "$ROOT/scripts/eval_v10_card_suite.py" \
  --model "$GRPO_DIR" \
  --use-cards \
  --device cuda:0 \
  --st-n 100 \
  --out "$OUT_EVAL/grpo_v10_card.json"

echo "[$(date -Is)] V10_CARD_AURALOSS_STAGE2_DONE!"
