#!/bin/bash
# TotalSegmentator for segment.py (python3 with venv, internet): the release below in its own environment, in the folder
# given (default: ./totalsegmentator). Its open tasks (total, total_mr and the others its README lists as open) carry
# Apache-2.0 weights; they download on first use from the authors' release.
set -euo pipefail
DEST="${1:-$(pwd)/totalsegmentator}"
VERSION=2.18.0  # wasserth/TotalSegmentator on PyPI
python3 -m venv --clear "$DEST/uv" && "$DEST/uv/bin/pip" install --quiet uv==0.12.10
"$DEST/uv/bin/uv" venv --clear --python 3.12 "$DEST/venv"
"$DEST/uv/bin/uv" pip install --quiet --no-cache --python "$DEST/venv/bin/python" "TotalSegmentator==$VERSION"
echo "TotalSegmentator $VERSION ready in $DEST"
