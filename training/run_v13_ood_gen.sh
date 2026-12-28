#!/usr/bin/env bash
set -euo pipefail
LOG=/data/local/guitar_oia_train/dataset/v13_ood_rl/run_ood_gen.log
mkdir -p "$(dirname "$LOG")"
exec > >(tee -a "$LOG") 2>&1

echo "[$(date -Is)] === Launching local Qwen3.8-27B-FP8 TP=1 on GPU 1 (:8008) for P1-A OOD 3500 Query Synthesis ==="
tmux kill-session -t qwen27_user_sim 2>/dev/null || true

cat > /tmp/serve_qwen27_gpu1.sh << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
root=/data/local/sage_inference_20260928
model=/data/local/models/Qwen3.8-27B-FP8
export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export GLOO_SOCKET_IFNAME=lo
export NCCL_SOCKET_IFNAME=lo
export VLLM_HOST_IP=127.0.0.1
export VLLM_USE_DEEP_GEMM=0
export VLLM_USE_FLASHINFER_SAMPLER=0
exec "$root/vllm_venv/bin/vllm" serve "$model" \
  --host 127.0.0.1 --port 8008 \
  --served-model-name Qwen3.8-27B-FP8 \
  --trust-remote-code \
  --tensor-parallel-size 1 --dtype bfloat16 \
  --max-model-len 3072 --max-num-seqs 32 \
  --enable-prefix-caching \
  --enforce-eager \
  --gpu-memory-utilization 0.92 \
  --language-model-only
EOF
chmod +x /tmp/serve_qwen27_gpu1.sh
tmux new-session -d -s qwen27_user_sim "bash /tmp/serve_qwen27_gpu1.sh > /data/local/guitar_oia_train/dataset/v13_ood_rl/vllm_qwen27.log 2>&1"

for i in $(seq 1 180); do
  if curl -sf http://127.0.0.1:8008/v1/models | grep -q "Qwen3.8-27B-FP8"; then
    echo "[$(date -Is)] vLLM Qwen3.8-27B-FP8 TP=1 READY on GPU 1 after $((i*2))s!"
    break
  fi
  sleep 2
done
curl -sf http://127.0.0.1:8008/v1/models | grep -q "Qwen3.8-27B-FP8"

PYTHONUNBUFFERED=1 /data/local/guitar_oia_train/venv/bin/python \
  /data/local/guitar_oia_train/scripts/gen_v13_ood_queries.py \
  --n-target 3500 --batch-size 10 --workers 16

tmux kill-session -t qwen27_user_sim 2>/dev/null || true
touch /data/local/guitar_oia_train/dataset/v13_ood_rl/OOD_3500_DONE
echo "[$(date -Is)] === P1-A 3500 OOD QUERIES COMPLETE & GPU 1 RELEASED ==="
