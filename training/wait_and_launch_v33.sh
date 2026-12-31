#!/usr/bin/env bash
set -euo pipefail
echo "[$(date -Iseconds)] Starting nitze_684 GPU free-slot watcher for Full-140 v3.3 (<1000 MiB threshold)..."
while true; do
  M0=$(nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  M1=$(nvidia-smi --id=1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  if [ "$M0" -lt 1000 ] || [ "$M1" -lt 1000 ]; then
    echo "[$(date -Iseconds)] FREE GPU DETECTED! GPU0=${M0}MiB | GPU1=${M1}MiB -> Launching chain_v3_3_full140_stage3to4.sh immediately!"
    exec bash /data/local/guitar_oia_train/scripts/chain_v3_3_full140_stage3to4.sh
  fi
  echo "[$(date -Iseconds)] Busy: GPU0=${M0}MiB | GPU1=${M1}MiB — waiting 20s..."
  sleep 20
done
