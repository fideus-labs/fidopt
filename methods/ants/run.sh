#!/bin/bash
# ANTs SyN as the Learn2Reg 2024 organisers ran it for LUMIR: ants.registration(fixed, moving, "antsRegistrationSyN[so]")
# (github.com/JHU-MedImage-Reg/LUMIR_L2R, "SyN (ATNs)"). ANTsPy has no wheel for Python 3.14, so the antsRegistration
# command that ANTsPy builds for that transform is written out here, on the ANTs release binaries (ants-*/, version in
# NOTES.md): SyN alone from the identity, cross-correlation of radius 2, 100x70x50x20 iterations, single precision.
#   run.sh FIXED MOVING OUTDIR FIXED_MODALITY MOVING_MODALITY [FIXED_MASK] [MOVING_MASK]
# Writes OUTDIR/DVF.nii.gz: the fixed->moving displacement on the fixed grid, in mm along the ITK (LPS) world axes.
# Modalities and masks are accepted and ignored: the organisers' call uses neither.
set -euo pipefail
ANTS="$(cd "$(dirname "$0")" && pwd)/ants-2.6.5"
export PATH="$ANTS/bin:$PATH" LD_LIBRARY_PATH="$ANTS/lib:${LD_LIBRARY_PATH:-}"
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="${OMP_NUM_THREADS:-$(nproc)}"
TMP="$(mktemp -d -p "$3")"
trap 'rm -rf "$TMP"' EXIT
# --random-seed: a fixed seed, the one setting not in ANTsPy's call
antsRegistration --dimensionality 3 -r Identity --output "$TMP/ants" \
  --transform "SyN[0.2,3,0]" --metric "CC[$1,$2,1,2]" --convergence "[100x70x50x20,1e-6,10]" \
  --shrink-factors 8x4x2x1 --smoothing-sigmas 3x2x1x0vox -x "[NA,NA]" --random-seed 1 --float 1 --write-composite-transform 0
# the warp's number follows the stages, the identity initialisation counted or not as the version chooses
WARP=$(ls "$TMP"/ants*Warp.nii.gz | grep -v InverseWarp)
antsApplyTransforms -d 3 -r "$1" -t "$WARP" -o "DisplacementField[$3/DVF.nii.gz]" --float 1
