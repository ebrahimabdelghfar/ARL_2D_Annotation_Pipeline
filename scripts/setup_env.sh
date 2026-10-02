#!/usr/bin/env bash
# One-shot bootstrap for micropilot_2d_annotation.
#
#   1. preflight   - conda, GPU, disk
#   2. conda env   - create/reuse micropilot_2d_annotator from environment.yaml
#   3. submodules  - check out thirdparty_lib/sam3 at its pinned commit
#   4. build       - pip install -e SAM3 and this package into that env
#   5. verify      - scripts/verify_env.py
#
# Idempotent: re-running skips an existing env and re-checks everything else.
#
# Usage:
#   ./scripts/setup_env.sh                     # full bootstrap
#   ./scripts/setup_env.sh --force-recreate    # delete and rebuild the conda env
#   ENV_NAME=other ./scripts/setup_env.sh      # different env name
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="${ENV_NAME:-micropilot_2d_annotator}"
ENV_FILE="$ROOT/environment.yaml"
CONSTRAINTS="$ROOT/constraints.txt"
FORCE_RECREATE=0

for arg in "$@"; do
  case "$arg" in
    --force-recreate) FORCE_RECREATE=1 ;;
    -h|--help)        sed -n '2,15p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown option: $arg (try --help)" >&2; exit 2 ;;
  esac
done

step() { printf '\n=== %s ===\n' "$*"; }
die()  { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

# `env -u PYTHONPATH` is load-bearing: this machine exports ROS 2 Humble's python3.10
# site-packages on PYTHONPATH, which must not leak into a python3.11 env.
crun() { env -u PYTHONPATH conda run -n "$ENV_NAME" --no-capture-output "$@"; }

# ---------------------------------------------------------------- 1. preflight
step "1/5 preflight"
if ! command -v conda >/dev/null; then
  CONDA_PREFIX_FOUND="$("$ROOT/scripts/find_conda.sh" || true)"
  [ -n "$CONDA_PREFIX_FOUND" ] || die "conda not on PATH and none of the usual prefixes has one"
  set +u; . "$CONDA_PREFIX_FOUND/etc/profile.d/conda.sh"; set -u   # trips `set -u` on some versions
  export PATH="$CONDA_PREFIX_FOUND/bin:$PATH"
fi
echo "conda      $(conda --version)"

if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | sed 's/^/gpu        /'
else
  echo "gpu        WARNING: nvidia-smi not found; SAM3 needs a CUDA GPU"
fi

avail_gb=$(df -BG --output=avail "$HOME" | tail -1 | tr -dc '0-9')
echo "disk free  ${avail_gb}G"
[ "${avail_gb:-0}" -ge 15 ] || die "need ~15G free for torch + CUDA libs, have ${avail_gb}G"

# ---------------------------------------------------------------- 2. conda env
step "2/5 conda env: $ENV_NAME"
env_exists() { conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; }

if env_exists && [ "$FORCE_RECREATE" -eq 1 ]; then
  echo "removing existing env (--force-recreate)"
  conda env remove -y -n "$ENV_NAME"
fi
if env_exists; then
  echo "env already exists, syncing it with environment.yaml (use --force-recreate to rebuild)"
  env -u PYTHONPATH conda env update -f "$ENV_FILE" -n "$ENV_NAME"
else
  env -u PYTHONPATH conda env create -f "$ENV_FILE" -n "$ENV_NAME"
fi

# ---------------------------------------------------------------- 3. submodules
step "3/5 submodules"
git -C "$ROOT" submodule update --init thirdparty_lib/sam3 thirdparty_lib/yolov5
for lib in sam3 yolov5; do
  printf '  %-20s %s\n' "$lib" "$(git -C "$ROOT/thirdparty_lib/$lib" rev-parse --short HEAD)"
done
echo "license + rationale: thirdparty_lib/MANIFEST.md"

# ---------------------------------------------------------------- 4. build
step "4/5 install SAM3 + micropilot_2d_annotator into $ENV_NAME"
export PIP_CONSTRAINT="$CONSTRAINTS"
torch_before="$(crun python -c 'import torch; print(torch.__version__)' | tr -d '\r')"
crun pip install -e "$ROOT/thirdparty_lib/sam3"
# --no-deps: pyproject declares none, and a resolution here could drift numpy off SAM3's pin
crun pip install -e "$ROOT" --no-deps
# examples/ trainer; its deps are in environment.yaml minus opencv-python (would replace -headless + numpy)
crun pip install --no-deps ultralytics==8.4.165
torch_after="$(crun python -c 'import torch; print(torch.__version__)' | tr -d '\r')"
[ "$torch_before" = "$torch_after" ] || die "SAM3 install changed torch: $torch_before -> $torch_after"
echo "torch unchanged: $torch_after"

# ---------------------------------------------------------------- 5. verify
step "5/5 verify"
crun python "$ROOT/scripts/verify_env.py"

step "done"
echo "Environment ready: $ENV_NAME. Next: make ckpt (SAM3 weights), then make annotate."
