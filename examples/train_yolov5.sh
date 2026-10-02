#!/usr/bin/env bash
# Train the original YOLOv5 (thirdparty_lib/yolov5, boxes only) on an exported dataset.
#
#   examples/train_yolov5.sh                                   # yolov5s, 50 epochs, output/v1.0-yolo
#   EPOCHS=1 LIMIT=200 examples/train_yolov5.sh                # smoke run
#   WEIGHTS=yolov5m.pt VAL_SCENES="session_a session_b" examples/train_yolov5.sh --cache ram
#
# Extra arguments go to yolov5/train.py. Runs land in output/runs/yolov5/<NAME>/, weights in checkpoints/.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASET="$(realpath "${DATASET:-$ROOT/output/v1.0-yolo}")"
ENV_NAME="${ENV_NAME:-micropilot_2d_annotator}"
WEIGHTS="${WEIGHTS:-yolov5s.pt}"   # a yolov5 release name (downloaded) or a path
EPOCHS="${EPOCHS:-50}"
IMGSZ="${IMGSZ:-640}"
BATCH="${BATCH:-16}"
DEVICE="${DEVICE:-0}"
LIMIT="${LIMIT:-0}"                # cap each split at n images
VAL_SCENES="${VAL_SCENES:-}"       # default: last scene by name
NAME="${NAME:-train}"

CONDA="$(command -v conda || echo "$("$ROOT/scripts/find_conda.sh")/bin/conda")"
# `env -u PYTHONPATH`: this machine exports ROS 2's python3.10 site-packages on PYTHONPATH.
# YOLO_AUTOINSTALL=false: train.py checks requirements.txt and would pip-install opencv-python,
# which pulls numpy 2 over SAM3's numpy<2 pin and shadows opencv-python-headless.
py() { env -u PYTHONPATH YOLO_AUTOINSTALL=false "$CONDA" run -n "$ENV_NAME" --no-capture-output python "$@"; }

git -C "$ROOT" submodule update --init thirdparty_lib/yolov5
[ -f "$WEIGHTS" ] && WEIGHTS="$(realpath "$WEIGHTS")"

data="$(py "$ROOT/examples/prepare.py" "$DATASET" --task detect --limit "$LIMIT" \
          ${VAL_SCENES:+--val-scenes $VAL_SCENES} | tee /dev/stderr | tail -1)"

mkdir -p "$ROOT/checkpoints"
cd "$ROOT/checkpoints"   # yolov5 downloads release weights (and its AMP-check model) to cwd
py "$ROOT/thirdparty_lib/yolov5/train.py" --data "$data" --weights "$WEIGHTS" --epochs "$EPOCHS" \
  --img "$IMGSZ" --batch-size "$BATCH" --device "$DEVICE" \
  --project "$ROOT/output/runs/yolov5" --name "$NAME" "$@"
