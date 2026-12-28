#!/usr/bin/env bash
set -euo pipefail

ROOT="/data/local/guitar_oia_train"
PY="${ROOT}/venv/bin/python"
LOG_DIR="${ROOT}/checkpoints/eval_v8_pipeline"
mkdir -p "${LOG_DIR}"

export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export GLOO_SOCKET_IFNAME=lo
export NCCL_SOCKET_IFNAME=lo

SFT_DATA="${ROOT}/dataset/packed_qwen06b_v8_multiturn_sp"
RAW_DATA="${ROOT}/dataset/v8_multiturn_sp_dsl"
SFT_OUT="${ROOT}/checkpoints/qwen3_0.6b_sft_v8_multiturn_sp"
GRPO_OUT="${ROOT}/checkpoints/qwen3_0.6b_grpo_v8_multiturn"

echo "============================================================"
echo "[V8 Full-Context Multi-Turn Pipeline 2x5090] Started at $(date)"
echo "============================================================"

# ------------------------------------------------------------
# Stage 1/4: Cold-Start V8 Multi-Turn SFT (31,790 zero-defect rows, 3 epochs, max_len=3072)
# ------------------------------------------------------------
if [ ! -f "${ROOT}/checkpoints/V8_SFT_DONE" ]; then
    echo ""
    echo ">>> [Stage 1/4] Training V8 Full-Context Multi-Turn SFT on 2x RTX 5090..."
    CUDA_VISIBLE_DEVICES=0,1 "${PY}" -m torch.distributed.run \
        --nproc_per_node=2 --master_port=29538 \
        "${ROOT}/scripts/train_sft_v8_multiturn.py" \
        --model "/data/local/models/Qwen3-0.6B" \
        --data-dir "${SFT_DATA}" \
        --output-dir "${SFT_OUT}" \
        --epochs 3 --lr 3e-5 \
        --batch-size 4 --grad-accum 8 --max-len 3072 \
        --save-strategy epoch --eval-strategy epoch --save-total-limit 4 \
        2>&1 | tee "${LOG_DIR}/stage1_v8_sft.log"
    touch "${ROOT}/checkpoints/V8_SFT_DONE"
else
    echo ">>> [Stage 1/4] Skipping V8 SFT (V8_SFT_DONE already exists)."
fi

# ------------------------------------------------------------
# Stage 2/4: Evaluate V8 SFT (Unified ST/MT/CLAP/HG20 + V8 IF-MT & Autoregressive 3-Turn Probe)
# ------------------------------------------------------------
echo ""
echo ">>> [Stage 2/4] Evaluating V8 SFT on Unified Suite + V8 K-Turn & IF-MT Probes..."
CUDA_VISIBLE_DEVICES=0 "${PY}" -u "${ROOT}/scripts/eval_v7_5_ab_compare.py" --models v8_sft \
    2>&1 | tee "${LOG_DIR}/stage2a_eval_v8_sft_unified.log"
CUDA_VISIBLE_DEVICES=0 "${PY}" -u "${ROOT}/scripts/eval_v8_kturn_and_if.py" \
    --model-dir "${SFT_OUT}" \
    --out-json "${LOG_DIR}/v8_probe_sft.json" \
    2>&1 | tee "${LOG_DIR}/stage2b_eval_v8_sft_kturn.log"

# ------------------------------------------------------------
# Stage 3/4: V8 Full-Context 4-Gate Anchored Multi-Turn GRPO (260 steps, G=8)
# ------------------------------------------------------------
if [ ! -f "${ROOT}/checkpoints/V8_GRPO_DONE" ]; then
    echo ""
    echo ">>> [Stage 3/4] Training V8 4-Gate Full-Context Multi-Turn GRPO on 2x RTX 5090..."
    CUDA_VISIBLE_DEVICES=0,1 "${PY}" -m accelerate.commands.launch \
        --num_processes 2 --mixed_precision bf16 --main_process_port 29518 \
        "${ROOT}/scripts/train_grpo_v8_multiturn.py" \
        --sft-model "${SFT_OUT}" \
        --raw-dir "${RAW_DATA}" \
        --packed-train "${SFT_DATA}/train.jsonl" \
        --output-dir "${GRPO_OUT}" \
        --n-st 350 --n-mt1 450 --n-kturn 600 --num-generations 8 --max-steps 260 \
        --lr 1.2e-6 --beta 0.15 --sft-mix-weight 0.20 --sft-batch-size 2 --grad-accum 2 --lv2-workers 10 \
        2>&1 | tee "${LOG_DIR}/stage3_v8_grpo.log"
    touch "${ROOT}/checkpoints/V8_GRPO_DONE"
else
    echo ">>> [Stage 3/4] Skipping V8 GRPO (V8_GRPO_DONE already exists)."
fi

# ------------------------------------------------------------
# Stage 4/4: Final Unified + V8 K-Turn & IF-MT Comparison Eval
# ------------------------------------------------------------
echo ""
echo ">>> [Stage 4/4] Evaluating V8 GRPO on Unified Suite + V8 K-Turn & IF-MT Probes..."
CUDA_VISIBLE_DEVICES=0 "${PY}" -u "${ROOT}/scripts/eval_v7_5_ab_compare.py" --models v8_sft v8_grpo \
    2>&1 | tee "${LOG_DIR}/stage4a_eval_v8_grpo_unified.log"
CUDA_VISIBLE_DEVICES=0 "${PY}" -u "${ROOT}/scripts/eval_v8_kturn_and_if.py" \
    --model-dir "${GRPO_OUT}" \
    --out-json "${LOG_DIR}/v8_probe_grpo.json" \
    2>&1 | tee "${LOG_DIR}/stage4b_eval_v8_grpo_kturn.log"
touch "${ROOT}/checkpoints/V8_FULL_PIPELINE_DONE"

echo ""
echo "============================================================"
echo "[V8 Full-Context Multi-Turn Pipeline] ALL STAGES COMPLETE at $(date)!"
echo "Unified table: ${ROOT}/checkpoints/eval_v7_5_ab_compare/comparison_table.md"
echo "V8 K-Turn/IF:  ${LOG_DIR}/v8_probe_*.json"
echo "============================================================"
