#!/bin/bash
# Launch the 2D annotator: FastAPI on :8010, Vite preview on :5183 (the 3D tool uses 8000 / 5173).
#
# Both children run in their own process group and are killed by group on exit: `conda run` forks
# uvicorn as a grandchild, so killing the PID alone would leave the port held.
set -euo pipefail

cd "$(dirname "$0")"

export DATAROOT=$(realpath -m "${DATAROOT:-../../output}")  # -m: a missing dir still warns below
export VERSION=${VERSION:-v1.0-yolo}
# The save endpoint writes to disk and has no authentication: stay on loopback unless asked.
BACKEND_HOST=${BACKEND_HOST:-127.0.0.1}
BACKEND_PORT=${BACKEND_PORT:-8010}
CONDA_ENV=${CONDA_ENV:-micropilot_2d_annotator}
CONDA=$(../../scripts/find_conda.sh)/bin/conda

if [ ! -d "$DATAROOT/$VERSION" ] && [ ! -d "$DATAROOT/$VERSION-reviewed" ]; then
  echo "WARNING: no dataset at $DATAROOT/$VERSION — run 'make annotate', set DATAROOT/VERSION," >&2
  echo "         or import one from the GUI." >&2
fi

if [ ! -d frontend/node_modules ]; then
  echo "Installing frontend dependencies (first run)..."
  (cd frontend && npm install)
fi

for port in "$BACKEND_PORT" 5183; do
  if ss -ltn "sport = :$port" | grep -q LISTEN; then
    echo "ERROR: port $port is already in use — run 'make kill-gui' first." >&2
    exit 1
  fi
done

echo "Dataset:  $DATAROOT/$VERSION"
echo "Review:   $DATAROOT/${VERSION%-reviewed}-reviewed  (edits land here; the source is never written)"

pids=()
cleanup() {
  trap - EXIT INT TERM
  for pid in "${pids[@]}"; do
    kill -TERM -"$pid" 2>/dev/null || true  # negative PID = the whole process group
  done
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "Starting backend (FastAPI) on http://$BACKEND_HOST:$BACKEND_PORT ..."
# PYTHONPATH unset: this machine exports ROS 2's python3.10 site-packages on it
setsid env -u PYTHONPATH "$CONDA" run --no-capture-output -n "$CONDA_ENV" \
  uvicorn main:app --host "$BACKEND_HOST" --port "$BACKEND_PORT" --app-dir backend &
pids+=($!)

if [ -n "${DEV:-}" ]; then
  echo "Starting frontend (Vite dev server, DEV=1) ..."
  setsid npm --prefix frontend run dev -- --host &
else
  echo "Building frontend ..."
  npm --prefix frontend run build
  echo "Starting frontend (Vite preview) ..."
  setsid npm --prefix frontend run preview -- --host --port 5183 &
fi
pids+=($!)

echo
echo "GUI: http://localhost:5183     (Ctrl+C to stop both)"
wait -n
