#!/bin/bash
# ANTs SyN as the Learn2Reg 2024 organisers ran it for LUMIR: ants.registration(fixed, moving, "antsRegistrationSyN[so]")
# (github.com/JHU-MedImage-Reg/LUMIR_L2R, "SyN (ATNs)"). ANTsPy has no wheel for Python 3.14, so the antsRegistration
# command that ANTsPy builds for that transform is written out here, on the ANTs release binaries (ants-*/, version in
# NOTES.md): SyN alone from the identity, cross-correlation of radius 2, 100x70x50x20 iterations, single precision.
#   run.sh FIXED MOVING OUTDIR FIXED_MODALITY MOVING_MODALITY [FIXED_MASK] [MOVING_MASK]
# Writes OUTDIR/DVF.nii.gz: the fixed->moving displacement on the fixed grid, in mm along the ITK (LPS) world axes.
# Modalities and masks are accepted and ignored: the organisers' call uses neither. A 2D pair runs the same command in
# 2D; the metric takes one value a pixel, so a colour or multiband image is registered as the mean of its components.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ANTS="$HERE/ants-2.6.5"
export PATH="$ANTS/bin:$PATH" LD_LIBRARY_PATH="$ANTS/lib:${LD_LIBRARY_PATH:-}"
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="${OMP_NUM_THREADS:-$(nproc)}"
TMP="$(mktemp -d -p "$3")"
trap 'rm -rf "$TMP"' EXIT
# the dimension; a colour or multiband image becomes the mean of its components, <side>_grey.nii.gz in TMP
DIM=$("$HERE/venv/bin/python" - "$1" "$2" "$TMP" <<'PY'
import sys
import SimpleITK as sitk
for side, path in zip(("fixed", "moving"), sys.argv[1:3]):
    reader = sitk.ImageFileReader()
    reader.SetFileName(path)
    reader.ReadImageInformation()
    if (n := reader.GetNumberOfComponents()) > 1:
        image = sitk.ReadImage(path)
        sitk.WriteImage(sum(sitk.VectorIndexSelectionCast(image, c, sitk.sitkFloat32) for c in range(n)) / n,
                        f"{sys.argv[3]}/{side}_grey.nii.gz")
print(reader.GetDimension())
PY
)
FIXED="$TMP/fixed_grey.nii.gz" MOVING="$TMP/moving_grey.nii.gz"
[ -e "$FIXED" ] || FIXED="$1"
[ -e "$MOVING" ] || MOVING="$2"
# --random-seed: a fixed seed, the one setting not in ANTsPy's call
antsRegistration --dimensionality "$DIM" -r Identity --output "$TMP/ants" \
  --transform "SyN[0.2,3,0]" --metric "CC[$FIXED,$MOVING,1,2]" --convergence "[100x70x50x20,1e-6,10]" \
  --shrink-factors 8x4x2x1 --smoothing-sigmas 3x2x1x0vox -x "[NA,NA]" --random-seed 1 --float 1 --write-composite-transform 0
# the warp's number follows the stages, the identity initialisation counted or not as the version chooses
WARP=$(ls "$TMP"/ants*Warp.nii.gz | grep -v InverseWarp)
antsApplyTransforms -d "$DIM" -r "$1" -t "$WARP" -o "DisplacementField[$3/DVF.nii.gz]" --float 1
