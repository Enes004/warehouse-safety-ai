#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PYTHON_BIN:-.venv/bin/python}"
export YOLO_CONFIG_DIR="$PWD/.venv/ultralytics" MPLCONFIGDIR="$PWD/.venv/matplotlib"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6
flags=()
output=results/three_seed
if [[ "${1:-}" == --interim ]]; then
  flags=(--interim)
  output="$output/interim"
fi
"$python_bin" -m scripts.analyze_three_seed "${flags[@]}"
scripts/render_demo.sh "$output/selection.json" "$output/thresholds/operating_point.json" "$output/demo"
ffmpeg -v error -y -ss 3 -i "$output/demo/annotated.mp4" -frames:v 1 "$output/demo/frame.jpg"
"$python_bin" -m scripts.document_figures
"$python_bin" -m scripts.build_documents "${flags[@]}"
"$python_bin" -m scripts.verify_deliverables "${flags[@]}"
"$python_bin" -m unittest discover -s tests -v
