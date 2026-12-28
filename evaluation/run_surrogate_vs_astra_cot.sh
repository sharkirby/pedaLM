#!/usr/bin/env bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false

ROOT=/data/local/guitar_oia_train
PY=$ROOT/venv/bin/python
OUT=$ROOT/checkpoints/eval_v12/surrogate_vs_astra
mkdir -p "$OUT"

if ! curl -sf http://127.0.0.1:8008/v1/models | grep -q "Qwen3.8-27B-FP8"; then
    tmux kill-session -t qwen27_user_sim 2>/dev/null || true
    echo "[$(date -Is)] Launching Qwen3.8-27B-FP8 vLLM on :8008 ..."
    tmux new-session -d -s qwen27_user_sim "bash $ROOT/scripts/serve_qwen27_usersim.sh > $OUT/vllm.log 2>&1"
    for i in $(seq 1 240); do
        if curl -sf http://127.0.0.1:8008/v1/models | grep -q "Qwen3.8-27B-FP8"; then
            echo "  vLLM READY after $((i*2))s!"
            break
        fi
        sleep 2
    done
fi
curl -sf http://127.0.0.1:8008/v1/models | grep -q "Qwen3.8-27B-FP8"

echo "[$(date -Is)] Running Quantitative Surrogate vs Astra CoT & QC Validation ..."
"$PY" -u "$ROOT/scripts/eval_surrogate_vs_astra_cot.py" \
  --device cuda:0 \
  --astra-workers 8 \
  --out-dir "$OUT"

echo "[$(date -Is)] Shutting down vLLM cleanly ..."
tmux kill-session -t qwen27_user_sim 2>/dev/null || true
echo "SURROGATE_EVAL_DONE"
