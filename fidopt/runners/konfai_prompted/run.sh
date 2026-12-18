#!/bin/bash
# The runner of the prompted segmentation apps: fidopt run gives it the app the method is (FIDOPT_APP, as konfai-apps
# names one) and its settings (FIDOPT_APP_SET, NAME=VALUE a line, where {modality} stands for the case's), and the
# box the app takes (FIDOPT_BOX). It keeps one session of the app open for the run (serve.py, the session contract of
# prompted.py), in the venv of konfai_app or the Python FIDOPT_APP_PYTHON names.
#   run.sh --serve
# The GPU is the one CUDA_VISIBLE_DEVICES shows, or none.
set -euo pipefail
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
PYTHON="${FIDOPT_APP_PYTHON:-$HERE/../konfai_app/venv/bin/python}"
command -v "$PYTHON" > /dev/null || { echo "no konfai-apps at $PYTHON: run fidopt setup" >&2; exit 2; }
exec "$PYTHON" "$HERE/serve.py" "$@"
