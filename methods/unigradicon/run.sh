#!/bin/bash
# uniGradICON (UGI_MODEL=multigradicon: multiGradICON) through the authors' CLI, official defaults of unigradicon 1.0.5:
#   unigradicon-register --fixed F --fixed_modality ct|mri --moving M --moving_modality ct|mri --transform_out T [--model multigradicon]
#   i.e. --io_iterations 50 --io_sim lncc (instance optimisation on), no segmentation.
# UGI_IO_ITERATIONS (default 50; None = network only) and UGI_IO_SIM (lncc, lncc2, mind; default lncc) select the other
# settings the papers report (NOTES.md); multigradicon/run.sh sets its own default.
# run.sh FIXED MOVING OUTDIR FIXED_MODALITY MOVING_MODALITY [FIXED_MASK] [MOVING_MASK]
# Masks are ignored by default, as by the CLI unless --fixed/moving_segmentation are given; UGI_MASKS=1 passes the
# benchmark's FIXED_MASK/MOVING_MASK as those (the images are multiplied by them: the authors' lung protocol).
# Writes OUTDIR/DVF.nii.gz: the CLI's ITK transform (fixed point -> moving point) sampled on the fixed grid, in mm.
set -euo pipefail
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"

modality() {  # the CLI's preprocessing knows two modalities: ct (clamp -1000..1000 HU) and mri (min..99th percentile)
    case "$1" in
        ct | cbct) echo ct ;;
        mr) echo mri ;;
        *) echo "${UGI_MODEL:-unigradicon}: not applicable, the CLI supports ct and mri, not '$1'" >&2; exit 3 ;;
    esac
}
FM=$(modality "$4")
MM=$(modality "$5")
F=$(realpath "$1")
M=$(realpath "$2")
OUT=$(realpath "$3")

SEG=()
if [ "${UGI_MASKS:-0}" = 1 ] && [ -n "${6:-}" ] && [ -n "${7:-}" ]; then
    # The CLI multiplies each image by its mask and refuses the slightest difference between their headers (the moving
    # mask of LungCT_L2R and the masks of Lung250M differ from their image by a fraction of a millimetre). Each mask is
    # written on its image's grid: the image's geometry when the two arrays have one size, nearest neighbour otherwise.
    "$HERE/venv/bin/python" - "$F" "$(realpath "$6")" "$OUT/fixed_mask.nii.gz" "$M" "$(realpath "$7")" "$OUT/moving_mask.nii.gz" <<'MASKS'
import sys
import SimpleITK as sitk

for image_path, mask_path, out in (sys.argv[1:4], sys.argv[4:7]):
    image, mask = sitk.ReadImage(image_path), sitk.ReadImage(mask_path)
    if mask.GetSize() == image.GetSize():
        mask.CopyInformation(image)
    else:
        mask = sitk.Resample(mask, image, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
    sitk.WriteImage(mask, out)
MASKS
    SEG=(--fixed_segmentation "$OUT/fixed_mask.nii.gz" --moving_segmentation "$OUT/moving_mask.nii.gz")
fi

cd "$HERE"  # the CLI loads network_weights/<model>1.0/Step_2_final.trch relative to the working directory (setup.sh)
"$HERE/venv/bin/unigradicon-register" --fixed "$F" --fixed_modality "$FM" --moving "$M" --moving_modality "$MM" \
    --transform_out "$OUT/transform.hdf5" --model "${UGI_MODEL:-unigradicon}" \
    --io_iterations "${UGI_IO_ITERATIONS:-50}" --io_sim "${UGI_IO_SIM:-lncc}" "${SEG[@]}"

exec "$HERE/venv/bin/python" - "$F" "$OUT" <<'EOF'
import sys
import SimpleITK as sitk

r = sitk.ImageFileReader()
r.SetFileName(sys.argv[1])
r.ReadImageInformation()
tx = sitk.ReadTransform(sys.argv[2] + "/transform.hdf5")
dvf = sitk.TransformToDisplacementField(tx, sitk.sitkVectorFloat64, r.GetSize(), r.GetOrigin(), r.GetSpacing(), r.GetDirection())
sitk.WriteImage(sitk.Cast(dvf, sitk.sitkVectorFloat32), sys.argv[2] + "/DVF.nii.gz")
EOF
