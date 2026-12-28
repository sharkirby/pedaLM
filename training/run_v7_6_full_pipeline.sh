#!/usr/bin/env bash
set -euo pipefail

ROOT="/data/local/guitar_oia_train"
PY="${ROOT}/venv/bin/python"
LOG_DIR="${ROOT}/checkpoints/eval_v7_6_pipeline"
mkdir -p "${LOG_DIR}"

export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export GLOO_SOCKET_IFNAME=lo
export NCCL_SOCKET_IFNAME=lo

SFT_DATA="${ROOT}/dataset/packed_qwen06b_v7_6_mt_recovered_sp"
RAW_DATA="${ROOT}/dataset/v7_6_mt_recovered_sp_dsl"
SFT_OUT="${ROOT}/checkpoints/qwen3_0.6b_sft_v7_6_mt_recovered_sp"
GRPO_OUT="${ROOT}/checkpoints/qwen3_0.6b_grpo_v7_6_anchored"

echo "============================================================"
echo "[V7.6 Pipeline 2x5090] Started at $(date)"
echo "============================================================"

# ------------------------------------------------------------
# Stage 1/4: Cold-Start V7.6 SFT (31,141 zero-defect rows, 3 epochs)
# ------------------------------------------------------------
if [ ! -f "${ROOT}/checkpoints/V7_6_SFT_DONE" ]; then
    echo ""
    echo ">>> [Stage 1/4] Training V7.6 SFT on 2x RTX 5090 (3 epochs, 31,141 rows)..."
    CUDA_VISIBLE_DEVICES=0,1 "${PY}" -m torch.distributed.run \
        --nproc_per_node=2 --master_port=29536 \
        "${ROOT}/scripts/train_sft_qwen06b.py" \
        --model "/data/local/models/Qwen3-0.6B" \
        --data-dir "${SFT_DATA}" \
        --output-dir "${SFT_OUT}" \
        --epochs 3 --lr 3e-5 \
        --batch-size 4 --grad-accum 8 --max-len 2304 \
        --save-strategy epoch --eval-strategy epoch --save-total-limit 4 \
        2>&1 | tee "${LOG_DIR}/stage1_v7_6_sft.log"
    touch "${ROOT}/checkpoints/V7_6_SFT_DONE"
else
    echo ">>> [Stage 1/4] Skipping V7.6 SFT (V7_6_SFT_DONE already exists)."
fi

# ------------------------------------------------------------
# Stage 2/4: Evaluate V7.6 SFT (Unified ST/MT/CLAP/HG20 + IF-MT Probe)
# ------------------------------------------------------------
echo ""
echo ">>> [Stage 2/4] Evaluating V7.6 SFT on Unified Suite + IF-MT Probe..."
CUDA_VISIBLE_DEVICES=0 "${PY}" -u "${ROOT}/scripts/eval_v7_5_ab_compare.py" --models v7_6_sft \
    2>&1 | tee "${LOG_DIR}/stage2a_eval_v7_6_sft_unified.log"
CUDA_VISIBLE_DEVICES=0 "${PY}" -u "${ROOT}/scripts/eval_if_mt_probe.py" \
    --model-dir "${SFT_OUT}" \
    --out-json "${LOG_DIR}/if_probe_v7_6_sft.json" \
    2>&1 | tee "${LOG_DIR}/stage2b_eval_v7_6_sft_if_probe.log"

# ------------------------------------------------------------
# Stage 3/4: V7.6 Anchored Anti-Collapse + Instruction-Compliance GRPO
# ------------------------------------------------------------
if [ ! -f "${ROOT}/checkpoints/V7_6_GRPO_DONE" ]; then
    echo ""
    echo ">>> [Stage 3/4] Training V7.6 Anchored IF-GRPO on 2x RTX 5090 (280 steps, G=8)..."
    CUDA_VISIBLE_DEVICES=0,1 "${PY}" -m accelerate.commands.launch \
        --num_processes 2 --mixed_precision bf16 --main_process_port 29516 \
        "${ROOT}/scripts/train_grpo_v7_6_anchored.py" \
        --sft-model "${SFT_OUT}" \
        --raw-dir "${RAW_DATA}" \
        --packed-train "${SFT_DATA}/train.jsonl" \
        --output-dir "${GRPO_OUT}" \
        --n-st 450 --n-mt 950 --num-generations 8 --max-steps 280 \
        --lr 1.2e-6 --beta 0.15 --sft-mix-weight 0.20 --sft-batch-size 2 --grad-accum 2 --lv2-workers 10 \
        2>&1 | tee "${LOG_DIR}/stage3_v7_6_grpo.log"
    touch "${ROOT}/checkpoints/V7_6_GRPO_DONE"
else
    echo ">>> [Stage 3/4] Skipping V7.6 GRPO (V7_6_GRPO_DONE already exists)."
fi

# ------------------------------------------------------------
# Stage 4/4: Final Unified + IF-MT Probe Comparison Eval
# ------------------------------------------------------------
echo ""
echo ">>> [Stage 4/4] Evaluating V7.6 GRPO on Unified Suite + IF-MT Probe..."
CUDA_VISIBLE_DEVICES=0 "${PY}" -u "${ROOT}/scripts/eval_v7_5_ab_compare.py" --models v7_6_sft v7_6_grpo \
    2>&1 | tee "${LOG_DIR}/stage4a_eval_v7_6_grpo_unified.log"
CUDA_VISIBLE_DEVICES=0 "${PY}" -u "${ROOT}/scripts/eval_if_mt_probe.py" \
    --model-dir "${GRPO_OUT}" \
    --out-json "${LOG_DIR}/if_probe_v7_6_grpo.json" \
    2>&1 | tee "${LOG_DIR}/stage4b_eval_v7_6_grpo_if_probe.log"
touch "${ROOT}/checkpoints/V7_6_FULL_PIPELINE_DONE"

echo ""
echo "============================================================"
echo "[V7.6 Pipeline 2x5090] ALL STAGES COMPLETE at $(date)!"
echo "Unified table: ${ROOT}/checkpoints/eval_v7_5_ab_compare/comparison_table.md"
echo "IF-MT Probes:  ${LOG_DIR}/if_probe_v7_6_*.json"
echo "============================================================"
