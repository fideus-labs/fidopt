#!/bin/bash
# The venv that runs the KonfAI apps of the three tasks (konfai_app, konfai_segmentation, konfai_synthesis): KonfAI and
# konfai-apps at the commit of main that 1.9.1 will release, KonfAI Scout beside them (fidopt run --scout inspects through
# the apps, or with Scout's own command line for a method without one), torch and torchvision (which some apps import, built for this torch) for CUDA 13 (TORCH_INDEX=https://download.pytorch.org/whl/cpu for a machine
# without a GPU). Each app's own requirements, the authors' packages pinned in its requirements.txt, are installed by
# konfai-apps on first use.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
KONFAI=c676122d345697fc86732e82f967f2906fc6ff13
TORCH=2.14.1
[ -L "$HERE/venv" ] && rm "$HERE/venv"  # a link to another environment: replaced, its target left as it is
python3 -m venv --clear "$HERE/venv"
"$HERE/venv/bin/pip" install --quiet --upgrade pip
"$HERE/venv/bin/pip" install --quiet "torch==$TORCH" "torchvision==0.29.*" --index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}"
KONFAI_GIT="git+https://github.com/fideus-labs/KonfAI@$KONFAI"
"$HERE/venv/bin/pip" install --quiet "konfai[imaging] @ $KONFAI_GIT" "konfai-apps @ $KONFAI_GIT#subdirectory=konfai-apps" \
    "konfai-scout[anthropic,openai] @ $KONFAI_GIT#subdirectory=konfai-scout"
"$HERE/venv/bin/konfai-apps" --help > /dev/null
echo "installed: check an app with 'fidopt check <repository>:<App>'"
