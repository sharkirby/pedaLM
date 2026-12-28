#!/usr/bin/env bash
set -euo pipefail
LOG=/data/local/guitar_oia_train/dataset/v13_acoustic_tournament/run_full.log
mkdir -p "$(dirname "$LOG")"
exec > >(tee -a "$LOG") 2>&1

export GLOO_SOCKET_IFNAME=lo
export NCCL_SOCKET_IFNAME=lo
export VLLM_HOST_IP=127.0.0.1
VPY=/data/local/sage_inference_20260928/vllm_venv/bin/python
GEN=/data/local/guitar_oia_train/scripts/gen_v13_arms_vllm.py

echo "[$(date -Is)] === STEP 1A: Separate-Process Dual-5090 vLLM Generation ==="
CUDA_VISIBLE_DEVICES=0 VLLM_USE_DEEP_GEMM=0 VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONUNBUFFERED=1 \
  "$VPY" "$GEN" --limit 2200 --chunk-size 256 --gpu-util 0.78 --only-arm v12

CUDA_VISIBLE_DEVICES=0 VLLM_USE_DEEP_GEMM=0 VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONUNBUFFERED=1 \
  "$VPY" "$GEN" --limit 2200 --chunk-size 512 --gpu-util 0.78 --only-arm v10 &
PID_V10=$!

CUDA_VISIBLE_DEVICES=1 VLLM_USE_DEEP_GEMM=0 VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONUNBUFFERED=1 \
  "$VPY" "$GEN" --limit 2200 --chunk-size 512 --gpu-util 0.78 --only-arm v11 &
PID_V11=$!

wait "$PID_V10"
wait "$PID_V11"
echo "[$(date -Is)] === STEP 1A ALL 4 ARMS DONE ==="

echo "[$(date -Is)] === STEP 1B+2: 20-Worker LV2 Render + 2200 Blind-Ear Tournament-4pack ==="
PYTHONUNBUFFERED=1 /data/local/guitar_oia_train/venv/bin/python \
  /data/local/guitar_oia_train/scripts/synth_v13_acoustic_tournament.py \
  --limit 2200 --stage 1b2 --lv2-workers 20 --astra-workers 14 --max-usd 14.0

touch /data/local/guitar_oia_train/dataset/v13_acoustic_tournament/TOURNAMENT_2200_DONE
echo "[$(date -Is)] === V13 2200 TOURNAMENT ALL DONE ==="
