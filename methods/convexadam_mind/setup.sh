#!/bin/bash
# Recreate the ConvexAdam-MIND baseline from scratch (Ubuntu 26.04, python3.14 with venv, git, internet):
# the authors' repository at the pinned commit in src/, the pinned venv in venv/, then the conversion self-check (CPU).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
COMMIT=b229e52e44b114e2040a503334c92269750c16b2  # multimodallearning/convexAdam main, 2025-11-17
[ -d "$HERE/src/.git" ] || git clone https://github.com/multimodallearning/convexAdam "$HERE/src"
git -C "$HERE/src" checkout --quiet "$COMMIT"
python3 -m venv --clear "$HERE/venv"
"$HERE/venv/bin/pip" install --quiet -r "$HERE/requirements.txt"
echo "installed: check the field convention with 'imbench check convexadam_mind'"
