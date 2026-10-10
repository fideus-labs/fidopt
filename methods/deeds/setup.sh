#!/bin/bash
# Recreate the deeds baseline from scratch (Ubuntu 26.04: g++, zlib headers, python3.14 with venv, git, internet; an
# AVX2 CPU): the author's repository at the pinned commit built with its Makefile in src/, the I/O venv in venv/, then
# the convention self-check (CPU).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
COMMIT=00b46539aa03d23988a241173d8f1f6c0c68dc6a  # mattiaspaul/deedsBCV master, 2025-09-09
[ -d "$HERE/src/.git" ] || git clone https://github.com/mattiaspaul/deedsBCV "$HERE/src"
git -C "$HERE/src" checkout --quiet "$COMMIT"
make -C "$HERE/src" linear deeds applyFloat 2>/dev/null
python3 -m venv --clear "$HERE/venv"
"$HERE/venv/bin/pip" install --quiet -r "$HERE/requirements.txt"
echo "installed: check the field convention with 'imbench check deeds'"
