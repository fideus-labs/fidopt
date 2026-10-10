#!/bin/bash
# IMPACT-Reg from PyPI at the pinned release: the frozen environment of requirements.txt in venv/ (python3 with venv,
# internet; a CUDA 13 GPU for the GPU presets). The presets and their models are downloaded on first use.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
python3 -m venv --clear "$HERE/venv"
# --no-deps: the file is the whole frozen environment, and fireants' own pin of simpleitk (2.2.1) cannot be resolved with it
"$HERE/venv/bin/pip" install --quiet --no-deps -r "$HERE/requirements.txt"
echo "installed: check the field convention with 'imbench check impact_reg@Generic_Rigid'"
