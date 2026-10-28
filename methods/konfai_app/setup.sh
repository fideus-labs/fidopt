#!/bin/bash
# The venv that runs the KonfAI apps of the three tasks (konfai_app, konfai_segmentation, konfai_synthesis): KonfAI and
# konfai-apps at their release, torch for CUDA 13 (TORCH_INDEX=https://download.pytorch.org/whl/cpu for a machine
# without a GPU). Each app's own requirements, the authors' packages pinned in its requirements.txt, are installed by
# konfai-apps on first use.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
KONFAI=1.8.7  # from 1.8.7 an app that declares full_precision_outputs keeps its float32 outputs: a field its digits
TORCH=2.14.1
[ -L "$HERE/venv" ] && rm "$HERE/venv"  # a link to another environment: replaced, its target left as it is
python3 -m venv --clear "$HERE/venv"
"$HERE/venv/bin/pip" install --quiet --upgrade pip
"$HERE/venv/bin/pip" install --quiet "torch==$TORCH" --index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}"
"$HERE/venv/bin/pip" install --quiet "konfai[imaging]==$KONFAI" "konfai-apps==$KONFAI"
"$HERE/venv/bin/konfai-apps" --help > /dev/null
echo "installed: check an app with 'fidopt check konfai_app@<App>'"
