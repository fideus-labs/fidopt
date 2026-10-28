#!/bin/bash
# FastSurfer for labels.py (python3 with venv, git, internet): the authors' repository at the release below and its
# pinned requirements on Python 3.12, in the folder given (default: ./fastsurfer). The network checkpoints come with
# the first run, from the authors' release.
set -euo pipefail
DEST="${1:-$(pwd)/fastsurfer}"
TAG=v2.5.4  # Deep-MI/FastSurfer, 2026-06-02
[ -d "$DEST/.git" ] || git clone --quiet --branch "$TAG" --depth 1 https://github.com/Deep-MI/FastSurfer "$DEST"
python3 -m venv --clear "$DEST/uv" && "$DEST/uv/bin/pip" install --quiet uv==0.12.10
"$DEST/uv/bin/uv" venv --clear --python 3.12 "$DEST/venv"
"$DEST/uv/bin/uv" pip install --quiet --no-cache --python "$DEST/venv/bin/python" -r "$DEST/requirements.txt"
(cd "$DEST" && PYTHONPATH="$DEST" venv/bin/python FastSurferCNN/download_checkpoints.py --all)
echo "FastSurfer $TAG ready in $DEST"
