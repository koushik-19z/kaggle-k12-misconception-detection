#!/usr/bin/env bash
# Full pipeline on the DGX Spark. Idempotent: every stage skips when its outputs exist; re-run after any interruption.
# Usage: bash spark/run_all.sh /abs/path/competition_data [READER_MODEL] [DIAG_MODEL]
set -euo pipefail
DATA=${1:?path to competition_data}
READER=${2:-Qwen/Qwen3-VL-8B-Instruct}
DIAG=${3:-Qwen/Qwen3-8B}
cd "$(dirname "$0")/.."
export TRITON_PTXAS_PATH=${TRITON_PTXAS_PATH:-/usr/local/cuda/bin/ptxas}
export TOKENIZERS_PARALLELISM=false
mkdir -p results logs
# cgroup memory cap so an OOM kills the job instead of locking the machine (needs systemd-run; falls back to plain python)
if command -v systemd-run >/dev/null 2>&1; then RUN="systemd-run --user --scope -p MemoryMax=105G --quiet"; else RUN=""; fi
log() { echo "[$(date '+%F %T')] $*" | tee -a logs/run_all.log; }
# background GPU logger (thermal / power visibility)
nvidia-smi --query-gpu=timestamp,power.draw,temperature.gpu,clocks.sm,memory.used --format=csv -l 60 > logs/smi.csv 2>&1 &
SMI=$!; trap 'kill $SMI 2>/dev/null || true' EXIT

log "env check"; $RUN python spark/env_check.py | tee -a logs/run_all.log

for J in rf0 rf1 rf2; do
  if [ -f results/reader_oof_${J}_report.json ]; then log "reader $J done, skipping"; continue; fi
  log "reader $J"; $RUN python spark/train_reader.py --job $J --data "$DATA" --model "$READER" --out results 2>&1 | tee logs/reader_$J.log
done
log "merge OOF"; python spark/merge_oof.py --data "$DATA" --out results | tee -a logs/run_all.log

if [ ! -f adapters/star/train_log.json ]; then
  log "reader star"; $RUN python spark/train_reader.py --job star --data "$DATA" --model "$READER" --out results 2>&1 | tee logs/reader_star.log
fi
if [ ! -f results/head_test.npy ]; then
  log "reader test inference"; $RUN python spark/infer_reader.py --split test --adapter adapters/star --data "$DATA" --out results 2>&1 | tee logs/infer_test.log
fi

TAG=diag_$(basename "$DIAG" | tr 'A-Z' 'a-z' | tr -c 'a-z0-9\n' '_')
if [ ! -f results/${TAG}_test.npy ]; then
  log "diagnoser $DIAG"; $RUN python spark/train_diag.py --model "$DIAG" --tag "$TAG" --data "$DATA" --out results 2>&1 | tee logs/diag.log
fi
log "ALL DONE. Send back the results/ folder (git add results && git commit && git push, or scp)."
