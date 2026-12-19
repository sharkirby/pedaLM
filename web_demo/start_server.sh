#!/usr/bin/env bash
# Start the pedaLM FastAPI real-time LV2 & Neural Tone Baker inference server
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export GUITAR_MODEL_DIR="${GUITAR_MODEL_DIR:-$(cd "$(dirname "$0")/.." && pwd)/checkpoints/pedalm_qwen3_0.6b_v6_sp}"
export GUITAR_WEB_DIR="${GUITAR_WEB_DIR:-$(cd "$(dirname "$0")/../docs" && pwd)}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8765}"
PYTHON="${PYTHON:-python}"

cd "$(dirname "$0")"
exec "$PYTHON" -m uvicorn server:app --host "$HOST" --port "$PORT" --log-level info
