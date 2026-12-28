#!/usr/bin/env bash
set -euo pipefail

ROOT="/data/local/guitar_oia_train"
PY="$ROOT/venv/bin/python"
OUT_EVAL="$ROOT/checkpoints/eval_v9_llm_user"
V81_DIR="$ROOT/checkpoints/qwen3_0.6b_grpo_v8_1_onpolicy"
V9_DIR="$ROOT/checkpoints/qwen3_0.6b_grpo_v9_llm_user"
mkdir -p "$OUT_EVAL"

echo "[$(date -Is)] === [V9 Pipeline] Checking Qwen3.8-27B-FP8 UserSim (:8008) ==="
curl -sf http://127.0.0.1:8008/v1/models | grep -q "Qwen3.8-27B-FP8"

echo "[$(date -Is)] === [Stage 2/4] Training V9 Online Interactive Multi-Turn GRPO (80 steps, G=4, K=3) ==="
"$PY" -u "$ROOT/scripts/train_grpo_v9_llm_user.py" \
  --init-model "$V81_DIR" \
  --ref-model "$V81_DIR" \
  --output-dir "$V9_DIR" \
  --max-steps 80 \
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
  --max-new-tokens 576 \
  --lv2-workers 8 \
  --policy-device cuda:0 \
  --ref-device cuda:1 \
  2>&1 | tee "$OUT_EVAL/stage2_v9_train.log"

echo "[$(date -Is)] === [Stage 3a/4] Evaluating V9 on 48 Unseen Interactive Episodes (Local Qwen3.8-27B UserSim) ==="
"$PY" -u "$ROOT/scripts/eval_llm_user_multiturn.py" \
  --model-dir "$V9_DIR" \
  --model-tag v9_llm_user \
  --user-mode qwen \
  --n-scratch 24 --n-edit 24 --max-turns 3 \
  --policy-device cuda:0 --clap-device cuda:1 \
  --out-json "$OUT_EVAL/v9_qwen_user_48.json" \
  2>&1 | tee "$OUT_EVAL/stage3a_v9_qwen_user.log"

echo "[$(date -Is)] === [Stage 3b/4] Stopping Qwen3.8-27B vLLM to free full GPUs for Disjoint Astra User + Unified Regression Eval ==="
tmux kill-session -t qwen27_user_sim 2>/dev/null || true
sleep 4

echo "[$(date -Is)] === [Stage 3c/4] Disjoint Real-Audio gpt-6.3-astra User Interactive Eval (16 Unseen Episodes: v8_1 vs v9) ==="
"$PY" -u "$ROOT/scripts/eval_llm_user_multiturn.py" \
  --model-dir "$V81_DIR" \
  --model-tag v8_1_grpo \
  --user-mode astra \
  --n-scratch 8 --n-edit 8 --max-turns 3 \
  --policy-device cuda:0 --clap-device cuda:1 \
  --out-json "$OUT_EVAL/v8_1_astra_user_16.json" \
  2>&1 | tee "$OUT_EVAL/stage3c_v8_1_astra_user.log"

"$PY" -u "$ROOT/scripts/eval_llm_user_multiturn.py" \
  --model-dir "$V9_DIR" \
  --model-tag v9_llm_user \
  --user-mode astra \
  --n-scratch 8 --n-edit 8 --max-turns 3 \
  --policy-device cuda:0 --clap-device cuda:1 \
  --out-json "$OUT_EVAL/v9_astra_user_16.json" \
  2>&1 | tee "$OUT_EVAL/stage3c_v9_astra_user.log"

echo "[$(date -Is)] === [Stage 4/4] Regression Check on V8 IF-MT & 3-Turn Probe + Unified Suite ==="
"$PY" -u "$ROOT/scripts/eval_v8_kturn_and_if.py" \
  --model-dir "$V9_DIR" \
  --out-json "$OUT_EVAL/v9_probe_if_kturn.json" \
  2>&1 | tee "$OUT_EVAL/stage4a_v9_probe.log"

"$PY" -u "$ROOT/scripts/eval_v7_5_ab_compare.py" --models v9_llm_user \
  2>&1 | tee "$OUT_EVAL/stage4b_v9_unified.log"

echo "[$(date -Is)] V9_LLM_USER_FULL_PIPELINE_DONE!"
