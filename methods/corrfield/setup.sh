#!/bin/bash
# Recreate the corrField baseline from scratch (git, internet, a CUDA GPU; convexadam_mind/setup.sh run first): the
# authors' repository at the pinned commit in src/, the ConvexAdam venv reused as venv/ (same needs: torch, nibabel,
# numpy, SimpleITK, scipy), then the convention self-check (GPU: take the GPU lock around this script).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
COMMIT=53598ca8f64b13aeb774bc6e6ace486f78d73688  # multimodallearning/Lung250M-4B main, 2024-01-25
[ -d "$HERE/src/.git" ] || git clone https://github.com/multimodallearning/Lung250M-4B "$HERE/src"
git -C "$HERE/src" fetch --quiet --depth 1 origin "$COMMIT" && git -C "$HERE/src" checkout --quiet "$COMMIT"
# corrfield@l2r: the Learn2Reg organisers' copy of corrField, the baseline of their NLST task
L2R=88475095e35442087a24439ff34ec09f54bc7dac  # MDL-UzL/L2R main, 2025-02-10
[ -d "$HERE/src_l2r/.git" ] || git clone --filter=blob:none --no-checkout https://github.com/MDL-UzL/L2R "$HERE/src_l2r"
git -C "$HERE/src_l2r" sparse-checkout set examples/basic_docker_examples/corrfield
git -C "$HERE/src_l2r" fetch --quiet --depth 1 origin "$L2R" && git -C "$HERE/src_l2r" checkout --quiet "$L2R"
ln -sfn ../convexadam_mind/venv "$HERE/venv"
echo "installed: check the field convention with 'imbench check corrfield'"
