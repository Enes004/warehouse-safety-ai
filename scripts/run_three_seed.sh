#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/three_seed
exec 9>results/three_seed/.train.lock
flock -n 9 || { printf '%s\n' 'Training is already running' >&2; exit 1; }
python_bin="${PYTHON_BIN:-.venv/bin/python}"
export YOLO_CONFIG_DIR="$PWD/.venv/ultralytics"
export MPLCONFIGDIR="$PWD/.venv/matplotlib"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6
for seed in 0 1 2; do
  out="results/three_seed/seed${seed}"
  printf 'Seed %s — log: results/three_seed/seed%s.log\n' "$seed" "$seed"
  flags=()
  if [[ -f "$out/protocol.json" ]]; then flags+=(--resume-run); fi
  log="results/three_seed/seed${seed}.log"
  command=("$python_bin" -u -m scripts.train --data results/audit_curated/dataset.yaml
           --out "$out" --device cpu --seed "$seed")
  if "${command[@]}" "${flags[@]}" >> "$log" 2>&1; then
    continue
  else
    status=$?
    printf '\nLauncher exit %s for seed %s\n' "$status" "$seed" >> "$log"
  fi
  if [[ ! -f "$out/protocol.json" ]]; then
    exit "$status"
  fi
  "${command[@]}" --resume-run >> "$log" 2>&1
done
