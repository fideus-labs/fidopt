#!/bin/bash
# The venv that runs KonfAI apps: konfai and konfai-apps at the pinned commit, a CUDA torch. Each app's own
# requirements (the authors' packages, pinned in its requirements.txt) are installed by konfai-apps on first use.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
KONFAI_COMMIT=${KONFAI_COMMIT:-main}  # TODO: pin a release
[ -d "$HERE/venv" ] || python3 -m venv "$HERE/venv"
"$HERE/venv/bin/pip" install --quiet --upgrade pip
"$HERE/venv/bin/pip" install --quiet torch --index-url https://download.pytorch.org/whl/cu130
"$HERE/venv/bin/pip" install --quiet "konfai[imaging] @ git+https://github.com/fideus-labs/KonfAI@$KONFAI_COMMIT" \
    "konfai-apps @ git+https://github.com/fideus-labs/KonfAI@$KONFAI_COMMIT#subdirectory=konfai-apps"
"$HERE/venv/bin/konfai-apps" --help > /dev/null
