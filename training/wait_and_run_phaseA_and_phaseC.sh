#!/usr/bin/env bash
set -euo pipefail

# Master GPU-Polite Server Queue for:
#   Phase A: Head-to-head `ckpt_step48` full eval (`Explicit-32`, `Seen-140`, `MC48+E28`, 4-template `CLAP-A2T`, Blind-Ear vs `s96` & `v3.2`)
#   Phase C.1: Inference-time card probes on `GRPO_v3.3` (`w/o L0`, `Raw Schema Only`) + `SFT_v3.3_uncal` on `NDSP-GT-64`
#   Phase C.2: 3 Controlled 2-Epoch SFT Ablations (`w/o CoT`, `w/o Psychoacoustic Card`, `w/o Hybrid Hammer`) + Full Evals!
#
# STRICT GPU ETIQUETTE: Polls every 20s and ONLY grabs a GPU when memory.used < 2000 MiB!
# NEVER touches an occupied GPU! Every step is idempotent (skips if output already exists).

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export HTTP_PROXY="http://127.0.0.1:7890"
export HTTPS_PROXY="http://127.0.0.1:7890"
export http_proxy="http://127.0.0.1:7890"
export https_proxy="http://127.0.0.1:7890"
export PYTHONUNBUFFERED=1

ROOT="/data/local/guitar_oia_train"
PY="$ROOT/venv/bin/python"
TORCHRUN="$ROOT/venv/bin/torchrun"
EVAL_OUT="$ROOT/checkpoints/eval_v3_3_full140"
ABL_OUT="$ROOT/checkpoints/eval_v3_3_ablations"
SFT_V33="$ROOT/checkpoints/qwen3_0.6b_sft_v3_3_full140"
GRPO_S96="$ROOT/checkpoints/qwen3_0.6b_grpo_v3_3_full140"
GRPO_S48="$ROOT/checkpoints/qwen3_0.6b_grpo_v3_3_full140/ckpt_step48"
CARDS_140="$ROOT/card_pipeline/out/cards_v3_3_140"
NDSP_CARDS="$ROOT/card_pipeline/out/cards_ndsp113_v3_2"
NDSP_CARDS_CAL="$ROOT/card_pipeline/out/cards_ndsp113_v3_2_cal"

mkdir -p "$EVAL_OUT" "$ABL_OUT"
cd "$ROOT"

wait_for_free_gpu() {
  # Returns first free GPU index (0 or 1) via FREE_GPU, and FREE_BOTH=1 if both <2000 MiB
  while true; do
    local m0 m1
    m0=$(nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    m1=$(nvidia-smi --id=1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    if [ "$m0" -lt 2000 ] && [ "$m1" -lt 2000 ]; then
      FREE_GPU="0"
      FREE_BOTH=1
      echo "[$(date -Iseconds)] [GPU Acquired] BOTH free (GPU0=${m0}MiB, GPU1=${m1}MiB)"
      return 0
    elif [ "$m0" -lt 2000 ]; then
      FREE_GPU="0"
      FREE_BOTH=0
      echo "[$(date -Iseconds)] [GPU Acquired] GPU 0 free (${m0}MiB; GPU1=${m1}MiB occupied)"
      return 0
    elif [ "$m1" -lt 2000 ]; then
      FREE_GPU="1"
      FREE_BOTH=0
      echo "[$(date -Iseconds)] [GPU Acquired] GPU 1 free (${m1}MiB; GPU0=${m0}MiB occupied)"
      return 0
    fi
    echo "[$(date -Iseconds)] [GPU Waiter] Both GPUs busy (GPU0=${m0}MiB, GPU1=${m1}MiB); sleeping 20s..."
    sleep 20
  done
}

# ============================================================================
# PHASE A: Complete Head-to-Head Evaluation of `ckpt_step48` vs `s96`
# ============================================================================
echo "=========================================================="
echo "[$(date -Iseconds)] PHASE A: Evaluating GRPO_v3_3_full140_s48 (Explicit-32 + Seen-140 + MC48/E28 + Blind-Ear)"
echo "=========================================================="

wait_for_free_gpu
export CUDA_VISIBLE_DEVICES="$FREE_GPU"

if [ ! -f "$EVAL_OUT/explicit32_GRPO_v3_3_full140_s48.json" ]; then
  "$PY" -u scripts/eval_explicit_instructions_v32.py --no-holdout \
    --model "$GRPO_S48" --card-dir "$CARDS_140" --device cuda:0 \
    --out "$EVAL_OUT/explicit32_GRPO_v3_3_full140_s48.json"
fi

if [ ! -f "$EVAL_OUT/seen140_GRPO_v3_3_full140_s48.json" ]; then
  "$PY" -u scripts/eval_v33_full140_and_ndsp_gt64.py --mode seen140 \
    --tag GRPO_v3_3_full140_s48 --model "$GRPO_S48" --lv2-card-dir "$CARDS_140" \
    --device cuda:0 --out "$EVAL_OUT/seen140_GRPO_v3_3_full140_s48.json"
fi

if [ ! -f "$EVAL_OUT/ndsp_mc48_GRPO_v3_3_full140_s48.json" ]; then
  "$PY" -u scripts/eval_unseen_benchmarks.py --mode ndsp_mc48 \
    --tag GRPO_v3_3_full140_s48 --model "$GRPO_S48" --device cuda:0 \
    --lv2-card-dir "$CARDS_140" --ndsp-card-dir "$NDSP_CARDS" \
    --out "$EVAL_OUT/ndsp_mc48_GRPO_v3_3_full140_s48.json"
fi

if [ ! -f "$EVAL_OUT/ndsp_mc48_GRPO_v3_3_full140_s48_cal.json" ]; then
  "$PY" -u scripts/eval_unseen_benchmarks.py --mode ndsp_mc48 \
    --tag GRPO_v3_3_full140_s48_cal --model "$GRPO_S48" --device cuda:0 \
    --lv2-card-dir "$CARDS_140" --ndsp-card-dir "$NDSP_CARDS_CAL" \
    --out "$EVAL_OUT/ndsp_mc48_GRPO_v3_3_full140_s48_cal.json"
fi

if [ ! -f "$EVAL_OUT/mc48_v33_s48_blind_ear_judge.json" ]; then
  "$PY" -u scripts/ndsp_remote_client.py eval-mc48 \
    --infer-json \
      "$EVAL_OUT/ndsp_mc48_GRPO_v3_3_full140_s48.json" \
      "$EVAL_OUT/ndsp_mc48_GRPO_v3_3_full140_s48_cal.json" \
    --out-dir "$EVAL_OUT/bridge_mc48"

  "$PY" -u scripts/score_mc48_v33_clap.py \
    --report-json "$EVAL_OUT/bridge_mc48/mc48_local_render_report.json" \
    --wav-dir "$EVAL_OUT/bridge_mc48/rendered_wavs" \
    --device cuda:0 \
    --out "$EVAL_OUT/mc48_v33_all_clap.json"

  "$PY" -u scripts/eval_mc48_v32_blind_ear.py \
    --out "$EVAL_OUT/mc48_v33_s48_blind_ear_judge.json" \
    --strip-dir "$EVAL_OUT/blind_ear_strips" \
    --wav-dir "$EVAL_OUT/bridge_mc48/rendered_wavs" \
    --wav-dir "$ROOT/checkpoints/eval_unseen_debiased/mc48_wavs" \
    --workers 6 \
    --matchup "GRPO_v3.3_s48_cal_vs_s96_cal=GRPO_v3_3_full140_s48_cal__MC48_free::GRPO_v3_3_full140_cal__MC48_free" \
    --matchup "GRPO_v3.3_s48_cal_vs_GRPO_v3.2_cal=GRPO_v3_3_full140_s48_cal__MC48_free::GRPO_v3_2_cal__MC48_free" \
    --matchup "GRPO_v3.3_s48_cal_vs_DeepSeek_V4.1=GRPO_v3_3_full140_s48_cal__MC48_free::DeepSeek_V4.1__MC48_free"
fi

echo "[$(date -Iseconds)] PHASE A COMPLETE!"

# ============================================================================
# PHASE C.1: Inference-Time Zero-Shot Card Probes on GRPO_v3_3_full140 & SFT_uncal
# ============================================================================
echo "=========================================================="
echo "[$(date -Iseconds)] PHASE C.1: Inference-Time Card Representation Probes on NDSP-GT-64"
echo "=========================================================="

wait_for_free_gpu
export CUDA_VISIBLE_DEVICES="$FREE_GPU"

if [ ! -f "$ABL_OUT/ndsp_gt64_GRPO_v3_3_infer_noL0.json" ]; then
  "$PY" -u scripts/eval_v33_full140_and_ndsp_gt64.py --mode ndsp_gt64 \
    --tag GRPO_v3_3_infer_noL0 --model "$GRPO_S96" \
    --ndsp-card-dir "$NDSP_CARDS_CAL" --no-l0 --device cuda:0 \
    --out "$ABL_OUT/ndsp_gt64_GRPO_v3_3_infer_noL0.json"
fi

if [ ! -f "$ABL_OUT/ndsp_gt64_GRPO_v3_3_infer_rawschema.json" ]; then
  "$PY" -u scripts/eval_v33_full140_and_ndsp_gt64.py --mode ndsp_gt64 \
    --tag GRPO_v3_3_infer_rawschema --model "$GRPO_S96" \
    --ndsp-card-dir "$NDSP_CARDS_CAL" --raw-schema --device cuda:0 \
    --out "$ABL_OUT/ndsp_gt64_GRPO_v3_3_infer_rawschema.json"
fi

if [ ! -f "$ABL_OUT/ndsp_gt64_SFT_v3_3_full140_uncal.json" ]; then
  "$PY" -u scripts/eval_v33_full140_and_ndsp_gt64.py --mode ndsp_gt64 \
    --tag SFT_v3_3_full140_uncal --model "$SFT_V33" \
    --ndsp-card-dir "$NDSP_CARDS" --device cuda:0 \
    --out "$ABL_OUT/ndsp_gt64_SFT_v3_3_full140_uncal.json"
fi

echo "[$(date -Iseconds)] PHASE C.1 COMPLETE!"

# ============================================================================
# PHASE C.2: 3 Controlled Trained-from-Scratch Full-140 SFT Ablations (2ep)
#   1) SFT_abl_nocot    : w/o Pedal-Isolated CoT
#   2) SFT_abl_nocard   : w/o Psychoacoustic Card (Raw Schema Only)
#   3) SFT_abl_nohammer : w/o Hybrid Hammer (Fixed Canonical Full-140 Pool)
# ============================================================================
run_one_ablation() {
  local NAME="$1"
  local DATA_DIR="$2"
  local CKPT_DIR="$3"
  local EVAL_FLAGS="$4"

  echo "=========================================================="
  echo "[$(date -Iseconds)] PHASE C.2 ABLATION: $NAME"
  echo "=========================================================="

  if [ ! -f "$CKPT_DIR/model.safetensors" ]; then
    wait_for_free_gpu
    rm -rf "$CKPT_DIR"
    if [ "$FREE_BOTH" -eq 1 ]; then
      export CUDA_VISIBLE_DEVICES=0,1
      "$TORCHRUN" --nproc_per_node=2 --master_port=29642 scripts/train_sft_v12_full121.py \
        --base-model /data/local/models/Qwen3-0.6B \
        --data-dir "$DATA_DIR" \
        --out-dir "$CKPT_DIR" \
        --epochs 2 \
        --batch-size 16 \
        --long-s-thresh 256 \
        --max-suf-len 1200 \
        --lr 3.5e-5 \
        --min-lr-ratio 0.1 \
        --warmup-ratio 0.05 \
        --log-every 25
    else
      export CUDA_VISIBLE_DEVICES="$FREE_GPU"
      "$PY" -u scripts/train_sft_v12_full121.py \
        --base-model /data/local/models/Qwen3-0.6B \
        --data-dir "$DATA_DIR" \
        --out-dir "$CKPT_DIR" \
        --epochs 2 \
        --batch-size 16 \
        --long-s-thresh 256 \
        --max-suf-len 1200 \
        --lr 3.5e-5 \
        --min-lr-ratio 0.1 \
        --warmup-ratio 0.05 \
        --log-every 25
    fi
  fi

  wait_for_free_gpu
  export CUDA_VISIBLE_DEVICES="$FREE_GPU"

  if [ ! -f "$ABL_OUT/seen140_${NAME}.json" ]; then
    # shellcheck disable=SC2086
    "$PY" -u scripts/eval_v33_full140_and_ndsp_gt64.py --mode seen140 \
      --tag "$NAME" --model "$CKPT_DIR" --lv2-card-dir "$CARDS_140" \
      --device cuda:0 $EVAL_FLAGS \
      --out "$ABL_OUT/seen140_${NAME}.json"
  fi

  if [ ! -f "$ABL_OUT/ndsp_gt64_${NAME}_cal.json" ]; then
    # shellcheck disable=SC2086
    "$PY" -u scripts/eval_v33_full140_and_ndsp_gt64.py --mode ndsp_gt64 \
      --tag "${NAME}_cal" --model "$CKPT_DIR" --ndsp-card-dir "$NDSP_CARDS_CAL" \
      --device cuda:0 $EVAL_FLAGS \
      --out "$ABL_OUT/ndsp_gt64_${NAME}_cal.json"
  fi

  if [ ! -f "$ABL_OUT/ndsp_mc48_${NAME}_cal.json" ]; then
    # shellcheck disable=SC2086
    "$PY" -u scripts/eval_unseen_benchmarks.py --mode ndsp_mc48 \
      --tag "${NAME}_cal" --model "$CKPT_DIR" --device cuda:0 \
      --lv2-card-dir "$CARDS_140" --ndsp-card-dir "$NDSP_CARDS_CAL" $EVAL_FLAGS \
      --out "$ABL_OUT/ndsp_mc48_${NAME}_cal.json"
  fi

  if [ ! -f "$ABL_OUT/done_${NAME}.flag" ]; then
    "$PY" -u scripts/ndsp_remote_client.py eval-mc48 \
      --infer-json "$ABL_OUT/ndsp_mc48_${NAME}_cal.json" \
      --out-dir "$ABL_OUT/bridge_mc48"

    "$PY" -u scripts/score_mc48_v33_clap.py \
      --report-json "$ABL_OUT/bridge_mc48/mc48_local_render_report.json" \
      --wav-dir "$ABL_OUT/bridge_mc48/rendered_wavs" \
      --device cuda:0 \
      --out "$ABL_OUT/mc48_ablations_all_clap.json"
    touch "$ABL_OUT/done_${NAME}.flag"
  fi

  echo "[$(date -Iseconds)] COMPLETED ABLATION: $NAME"
}

run_one_ablation "SFT_abl_nocot"    "$ROOT/dataset/packed_qwen06b_v3_3_abl_nocot"    "$ROOT/checkpoints/qwen3_0.6b_sft_v3_3_abl_nocot"    "--no-cot"
run_one_ablation "SFT_abl_nocard"   "$ROOT/dataset/packed_qwen06b_v3_3_abl_nocard"   "$ROOT/checkpoints/qwen3_0.6b_sft_v3_3_abl_nocard"   "--raw-schema"
run_one_ablation "SFT_abl_nohammer" "$ROOT/dataset/packed_qwen06b_v3_3_abl_nohammer" "$ROOT/checkpoints/qwen3_0.6b_sft_v3_3_abl_nohammer" ""

echo "=========================================================="
echo "[$(date -Iseconds)] ALL PHASE A + PHASE C ABLATIONS COMPLETE!"
echo "=========================================================="
