#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PYTHON_BIN:-.venv/bin/python}"
export YOLO_CONFIG_DIR="$PWD/.venv/ultralytics"
selection="${1:-results/three_seed/selection.json}"
operating_point="${2:-results/three_seed/thresholds/operating_point.json}"
output="${3:-results/three_seed/demo}"
weights=$("$python_bin" -c 'import json, pathlib, sys; p = pathlib.Path(sys.argv[1]); print(p.parent / json.loads(p.read_text())["checkpoint"])' "$selection")
mkdir -p "$output"
options=(--weights "$weights" --operating-point "$operating_point" --headless)
"$python_bin" -m src.demo "${options[@]}" --source results/demo/forklift_clip.mp4 \
  --zone configs/zone_forklift_clip.json --output "$output/annotated_work.mp4"
ffmpeg -loglevel error -y -i "$output/annotated_work.mp4" -c:v libx264 -crf 19 \
  -pix_fmt yuv420p -movflags +faststart "$output/annotated.mp4"
"$python_bin" -m src.demo "${options[@]}" --source results/demo/held_out_input.jpg \
  --output "$output/held_out.jpg"
ffprobe -v error -show_entries stream=codec_name,width,height,avg_frame_rate,nb_frames \
  -of json "$output/annotated.mp4" > "$output/video_info.json"
