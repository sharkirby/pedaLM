#!/usr/bin/env bash
set -euo pipefail

ROOT="/data/local/guitar_oia_train"
PY="${ROOT}/venv/bin/python"
LOG_DIR="${ROOT}/checkpoints/eval_v8_1_pipeline"
mkdir -p "${LOG_DIR}"

export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export GLOO_SOCKET_IFNAME=lo
export NCCL_SOCKET_IFNAME=lo

OUT_DIR="${ROOT}/checkpoints/qwen3_0.6b_grpo_v8_1_onpolicy"

echo "============================================================"
echo "[V8.1 On-Policy GRPO Pipeline] Started at $(date)"
echo "============================================================"

# Stage 1/3: Harvest On-Policy T2->T3 Self-Generated Prefixes on GPU 1 (~25s, Web Studio stays live on GPU 0!)
echo ">>> [Stage 1/3] Harvesting On-Policy T2->T3 prefixes from v8_grpo on GPU 1..."
CUDA_VISIBLE_DEVICES=1 "${PY}" -u "${ROOT}/scripts/train_grpo_v8_1_onpolicy.py" --harvest-only \
    2>&1 | tee "${LOG_DIR}/stage1_harvest_onpolicy.log"

# Stage 2/3: Train V8.1 On-Policy Prefix-Forked GRPO on 2x RTX 5090 (240 steps, ~25 min)
if [ ! -f "${ROOT}/checkpoints/V8_1_GRPO_DONE" ]; then
    echo ">>> [Stage 2/3] Training V8.1 On-Policy GRPO on 2x RTX 5090..."
    CUDA_VISIBLE_DEVICES=0,1 "${PY}" -m accelerate.commands.launch \
        --num_processes 2 --mixed_precision bf16 --main_process_port 29519 \
        "${ROOT}/scripts/train_grpo_v8_1_onpolicy.py" \
        --output-dir "${OUT_DIR}" \
        --n-st 350 --n-mt1 650 --n-kturn-onpol 360 --n-kturn-gt 240 \
        --num-generations 8 --max-steps 240 --lr 8e-7 --beta 0.18 --sft-mix-weight 0.22 \
        --sft-batch-size 2 --grad-accum 2 --lv2-workers 10 \
        2>&1 | tee "${LOG_DIR}/stage2_v8_1_grpo.log"
    cp -f "${ROOT}/checkpoints/qwen3_0.6b_sft_v7_canonical_sp/allowed"* "${OUT_DIR}/" || true
    touch "${ROOT}/checkpoints/V8_1_GRPO_DONE"
fi

# Stage 3/3: Unified + V8 K-Turn/IF Probe + Astra MT-20 CLAP Rescore (all on GPU 1 so Web Studio on GPU 0 is undisturbed!)
echo ">>> [Stage 3/3] Evaluating v8_1_grpo on Unified Suite + V8 K-Turn/IF + Astra MT-20 CLAP..."
CUDA_VISIBLE_DEVICES=1 "${PY}" -u "${ROOT}/scripts/eval_v7_5_ab_compare.py" --models v8_1_grpo \
    2>&1 | tee "${LOG_DIR}/stage3a_eval_v8_1_unified.log"
CUDA_VISIBLE_DEVICES=1 "${PY}" -u "${ROOT}/scripts/eval_v8_kturn_and_if.py" \
    --model-dir "${OUT_DIR}" \
    --out-json "${LOG_DIR}/v8_1_probe_grpo.json" \
    2>&1 | tee "${LOG_DIR}/stage3b_eval_v8_1_kturn.log"
if [ -f "${ROOT}/checkpoints/eval_astra_mt20_clap/astra_mt20_ckpt.jsonl" ]; then
    CUDA_VISIBLE_DEVICES=1 "${PY}" -u "${ROOT}/scripts/eval_astra_mt20_clap.py" --rescore-only --clap-device cuda:0 \
        2>&1 | tee "${LOG_DIR}/stage3c_rescore_astra_mt20.log"
fi
touch "${ROOT}/checkpoints/V8_1_FULL_PIPELINE_DONE"
echo "[V8.1 On-Policy GRPO Pipeline] ALL STAGES COMPLETE at $(date)!"
