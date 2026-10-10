#!/bin/bash
# Recreate the NiftyReg baseline from scratch (Ubuntu 26.04: cmake, g++, python3.14 with venv, git, internet): the
# authors' repository at the pinned tag built for CPU (OpenMP) into install/, the I/O venv in venv/, then the convention
# self-check.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
COMMIT=79a17622608fda35dcce9c65560c834009e8743c  # KCL-BMEIS/niftyreg v2.1.2, 2026-09-22
[ -d "$HERE/src/.git" ] || git clone https://github.com/KCL-BMEIS/niftyreg "$HERE/src"
git -C "$HERE/src" checkout --quiet "$COMMIT"
cmake -S "$HERE/src" -B "$HERE/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$HERE/install" \
    -DUSE_CUDA=OFF -DUSE_OPENCL=OFF -DCHECK_GPU=OFF > "$HERE/build.log"
cmake --build "$HERE/build" -j 8 --target install >> "$HERE/build.log" 2>&1
python3 -m venv --clear "$HERE/venv"
"$HERE/venv/bin/pip" install --quiet -r "$HERE/requirements.txt"
echo "installed: check the field convention with 'imbench check niftyreg'"
