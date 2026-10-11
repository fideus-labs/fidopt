#!/bin/bash
# The venv that runs KonfAI apps: konfai and konfai-apps with baselines-konfai, at the pinned commit, a CUDA torch.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
KONFAI_COMMIT=${KONFAI_COMMIT:-main}  # TODO: pin once the apps are merged and released
[ -d "$HERE/venv" ] || python3 -m venv "$HERE/venv"
"$HERE/venv/bin/pip" install --quiet --upgrade pip
"$HERE/venv/bin/pip" install --quiet torch --index-url https://download.pytorch.org/whl/cu130
"$HERE/venv/bin/pip" install --quiet "konfai[imaging] @ git+https://github.com/fideus-labs/KonfAI@$KONFAI_COMMIT" \
    "konfai-apps @ git+https://github.com/fideus-labs/KonfAI@$KONFAI_COMMIT#subdirectory=konfai-apps" \
    "baselines-konfai @ git+https://github.com/fideus-labs/KonfAI@$KONFAI_COMMIT#subdirectory=apps/baselines" \
    nibabel scipy
"$HERE/venv/bin/baselines-konfai" --help > /dev/null
