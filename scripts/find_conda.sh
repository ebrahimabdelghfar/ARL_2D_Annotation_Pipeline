#!/usr/bin/env bash
# Print the prefix of a usable conda install, or exit 1.
#
# PATH alone is not enough: `conda init` only edits interactive rc files, so make recipes and
# non-interactive shells routinely see no conda even when one is installed. Both setup_env.sh
# and the makefile resolve conda through here so they agree.
#
#   CONDA_ROOT=/some/prefix   check this prefix first
set -uo pipefail

for exe in "${CONDA_EXE:-}" "$(command -v conda 2>/dev/null || true)"; do
  [ -n "$exe" ] && [ -x "$exe" ] || continue
  (cd "$(dirname "$exe")/.." && pwd) && exit 0
done

for prefix in "${CONDA_ROOT:-}" "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3" \
              "$HOME/mambaforge" "$HOME/conda" /opt/conda /opt/miniconda3 /opt/anaconda3 \
              /usr/local/miniconda3; do
  [ -n "$prefix" ] && [ -x "$prefix/bin/conda" ] || continue
  echo "$prefix"
  exit 0
done

exit 1
