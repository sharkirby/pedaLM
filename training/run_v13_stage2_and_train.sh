#!/usr/bin/env bash
set -euo pipefail
ROOT=/data/local/guitar_oia_train
PY=$ROOT/venv/bin/python
LOG=$ROOT/dataset/v13_acoustic_tournament/run_stage2_and_train.log
mkdir -p "$(dirname "$LOG")"
exec > >(tee -a "$LOG") 2>&1

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=WARN

echo "[$(date -Is)] === [1/5] Resuming Stage 2 Blind-Ear Tournament-4pack (28 workers) ==="
PYTHONUNBUFFERED=1 "$PY" "$ROOT/scripts/synth_v13_acoustic_tournament.py" \
  --limit 2200 --stage 2 --astra-workers 28 --max-usd 13.0
touch "$ROOT/dataset/v13_acoustic_tournament/TOURNAMENT_2200_DONE"
echo "[$(date -Is)] === Stage 2 2200 Tournament COMPLETE ==="

# Wait briefly if v13_ood_gen is still finishing on GPU 1
for i in $(seq 1 120); do
  if [ -f "$ROOT/dataset/v13_ood_rl/OOD_3500_DONE" ] || ! tmux has-session -t v13_ood_gen 2>/dev/null; then
    break
  fi
  echo "[$(date -Is)] Waiting for v13_ood_gen to release GPU 1..."
  sleep 10
done
tmux kill-session -t qwen27_user_sim 2>/dev/null || true
sleep 3

echo "[$(date -Is)] === [2/5] Building V13 Pure-Acoustic SFT + Same-Prompt DPO Dataset ==="
PYTHONUNBUFFERED=1 "$PY" "$ROOT/scripts/build_v13_acoustic_dataset.py" \
  --tourn-dir "$ROOT/dataset/v13_acoustic_tournament" \
  --out-dir "$ROOT/dataset/packed_qwen06b_v13_acoustic_sp" \
  --min-win-score 7.5 \
  --dpo-min-margin 1.5

echo "[$(date -Is)] === [3/5] Training V13 Pure-Acoustic Full-121 SFT ==="
FREE0=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)
FREE1=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1)
echo "[GPU Check] GPU0 free=${FREE0}MiB | GPU1 free=${FREE1}MiB"

if [ "$FREE0" -ge 26000 ] && [ "$FREE1" -ge 26000 ]; then
  echo "  -> Launching Dual-5090 DDP SFT (nproc=2)"
  "$PY" -m torch.distributed.run --standalone --nproc_per_node=2 \
    "$ROOT/scripts/train_sft_v12_full121.py" \
    --base-model "$ROOT/checkpoints/qwen3_0.6b_sft_v11_hammer" \
    --data-dir "$ROOT/dataset/packed_qwen06b_v13_acoustic_sp" \
    --out-dir "$ROOT/checkpoints/qwen3_0.6b_sft_v13_acoustic" \
    --epochs 2 \
    --batch-size 16 \
    --long-s-thresh 900 \
    --max-suf-len 1600 \
    --lr 2.5e-5 \
    --warmup-ratio 0.05 \
    --log-every 25
else
  TRAIN_GPU=1
  if [ "$FREE0" -gt "$FREE1" ]; then TRAIN_GPU=0; fi
  echo "  -> Launching Single-5090 SFT on GPU ${TRAIN_GPU}"
  CUDA_VISIBLE_DEVICES=$TRAIN_GPU PYTHONUNBUFFERED=1 "$PY" \
    "$ROOT/scripts/train_sft_v12_full121.py" \
    --base-model "$ROOT/checkpoints/qwen3_0.6b_sft_v11_hammer" \
    --data-dir "$ROOT/dataset/packed_qwen06b_v13_acoustic_sp" \
    --out-dir "$ROOT/checkpoints/qwen3_0.6b_sft_v13_acoustic" \
    --epochs 2 \
    --batch-size 16 \
    --long-s-thresh 900 \
    --max-suf-len 1600 \
    --lr 2.0e-5 \
    --warmup-ratio 0.05 \
    --log-every 25
fi
touch "$ROOT/checkpoints/V13_SFT_DONE"

echo "[$(date -Is)] === [4/5] Training V13 Shared-Prefix Same-Prompt Acoustic DPO ==="
FREE0=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)
FREE1=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1)
DPO_GPU=1
if [ "$FREE0" -gt "$FREE1" ]; then DPO_GPU=0; fi
CUDA_VISIBLE_DEVICES=$DPO_GPU PYTHONUNBUFFERED=1 "$PY" \
  "$ROOT/scripts/train_dpo_v13_shared_prefix.py" \
  --sft-model "$ROOT/checkpoints/qwen3_0.6b_sft_v13_acoustic" \
  --data-dir "$ROOT/dataset/packed_qwen06b_v13_acoustic_sp" \
  --out-dir "$ROOT/checkpoints/qwen3_0.6b_dpo_v13_acoustic" \
  --device cuda:0 \
  --epochs 2 \
  --pairs-per-step 4 \
  --grad-accum 4 \
  --lr 3.5e-6 \
  --beta 0.12 \
  --nll-weight 0.15
touch "$ROOT/checkpoints/V13_DPO_DONE"

echo "[$(date -Is)] === [5/5] Training V13 P1-A/B OOD Random-Query Blind-Ear + Procedural-MT GRPO (100 steps) ==="
FREE0=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)
FREE1=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1)
RL_GPU=1
if [ "$FREE0" -gt "$FREE1" ]; then RL_GPU=0; fi
CUDA_VISIBLE_DEVICES=$RL_GPU PYTHONUNBUFFERED=1 "$PY" \
  "$ROOT/scripts/train_grpo_v13_acoustic.py" \
  --init-model "$ROOT/checkpoints/qwen3_0.6b_dpo_v13_acoustic" \
  --out-dir "$ROOT/checkpoints/qwen3_0.6b_grpo_v13_ood_acoustic" \
  --ood-st-path "$ROOT/dataset/v13_ood_rl/ood_st_queries_3500.jsonl" \
  --device cuda:0 \
  --max-steps 100 \
  --st-per-step 2 \
  --mt-per-step 2 \
  --group-size 4 \
  --ppo-mb-size 4 \
  --lr 1.2e-6 \
  --beta 0.03 \
  --max-usd 2.5
touch "$ROOT/checkpoints/V13_GRPO_ALL_DONE"
echo "[$(date -Is)] === V13 FULL END-TO-END PIPELINE COMPLETE ==="
