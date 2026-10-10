#!/bin/bash
# Recreate the FireANTs baseline from scratch (python3.14 with venv, internet, a CUDA 13 GPU): the pinned venv with the
# fireants 1.5.0 wheel, then the convention self-check (GPU: take the GPU lock around this script).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
python3 -m venv --clear "$HERE/venv"
"$HERE/venv/bin/pip" install --quiet -r "$HERE/requirements.txt"
"$HERE/venv/bin/pip" install --quiet --no-deps fireants==1.5.0  # its simpleitk==2.2.1 pin has no Python 3.14 wheel
echo "installed: check the field convention with 'imbench check fireants'"
