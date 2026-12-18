#!/bin/bash
# The runner of the registration apps: fidopt run gives it the app the method is (FIDOPT_APP, as konfai-apps names one:
# <repository>[@<revision>]:<App>[#<preset>]) and its settings (FIDOPT_APP_SET, NAME=VALUE a line, for --set).
# It runs through konfai-apps, which fetches the app and installs its requirements on first use.
#   run.sh FIXED MOVING OUTDIR FIXED_MODALITY MOVING_MODALITY [FIXED_MASK] [MOVING_MASK]
# Writes OUTDIR/DVF.nii.gz: the app's DisplacementField, on the fixed grid, in mm along the ITK (LPS) world axes.
# The GPU is the one CUDA_VISIBLE_DEVICES shows, or none.
set -euo pipefail
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
# FIDOPT_APP_RUNNER and FIDOPT_APP_PYTHON: konfai-apps and the Python beside it, when not the venv here (an image's)
RUNNER=${FIDOPT_APP_RUNNER:-$HERE/venv/bin/konfai-apps}
PYTHON=${FIDOPT_APP_PYTHON:-$HERE/venv/bin/python}
command -v "$RUNNER" > /dev/null || { echo "no konfai-apps at $RUNNER: run fidopt setup" >&2; exit 2; }
[ -n "${FIDOPT_APP:-}" ] || { echo "the app to run is FIDOPT_APP, which fidopt run sets" >&2; exit 2; }
APP=$FIDOPT_APP  # FIDOPT_APPS names a local folder of apps, used for an app it holds
NAME=${APP#*:}; [ -n "${FIDOPT_APPS:-}" ] && [ -d "$FIDOPT_APPS/${NAME%%#*}" ] && APP="$FIDOPT_APPS/$NAME"  # an app's folder, its preset kept
# a setting may take the pair's modalities, {fixed_modality} and {moving_modality}, and {registration}: rigid where fidopt
# run says so (FIDOPT_REGISTRATION), deformable otherwise
readarray -t SET < <(printf '%s\n' "${FIDOPT_APP_SET:-}" | sed "/^$/d; s/{fixed_modality}/$4/g; s/{moving_modality}/$5/g;
  s/{registration}/${FIDOPT_REGISTRATION:-deformable}/g; s/^/--set=/")
OUT=$(realpath "$3")
INPUTS=(-i "$(realpath "$1")" -i "$(realpath "$2")")
if [ -n "${6:-}" ] && [ -n "${7:-}" ]; then
    INPUTS+=(-i "$(realpath "$6")" -i "$(realpath "$7")")
fi
GPU=()
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] && GPU=(--gpu "${CUDA_VISIBLE_DEVICES%%,*}")  # KonfAI names it as that variable lists it
# --force-update: the app as published, not the copy the cache kept (konfai-apps reads a cached file as it is).
# FIDOPT_APP_RUNNER may be another runner of konfai-apps' interface (konfai-edge-apps: KonfAI Edge), with FIDOPT_APP_RUNNER_ARGS
read -ra MORE <<< "${FIDOPT_APP_RUNNER_ARGS:-}"
"$RUNNER" infer "$APP" "${INPUTS[@]}" -o "$OUT/app" --tmp-dir "$OUT/tmp" --force-update "${GPU[@]}" "${SET[@]}" "${MORE[@]}"
# the app's output: a displacement field, or a transform (the IMPACT-Reg presets) sampled on the fixed grid
FIELD=$(find "$OUT/app" -name "DisplacementField.mha" -o -name "Transform.h5" | head -1)
[ -n "$FIELD" ] || { echo "the app wrote no DisplacementField.mha nor Transform.h5 under $OUT/app" >&2; exit 3; }
"$PYTHON" - "$FIELD" "$(realpath "$1")" "$OUT/DVF.nii.gz" <<'PY'
import sys
import SimpleITK as sitk

field, fixed_path, out = sys.argv[1:4]
if field.endswith(".h5"):
    if fixed_path.endswith(".ome.zarr"):
        from konfai.utils.ome_zarr import get_ome_zarr_info
        info = get_ome_zarr_info(fixed_path)
        grid = info["canonical_shape"][:0:-1], *(info["standard_geometry"][k] for k in ("Origin", "Spacing", "Direction"))
    else:
        reader = sitk.ImageFileReader()
        reader.SetFileName(fixed_path)
        reader.ReadImageInformation()
        grid = reader.GetSize(), reader.GetOrigin(), reader.GetSpacing(), reader.GetDirection()
    image = sitk.TransformToDisplacementField(sitk.ReadTransform(field), sitk.sitkVectorFloat64, *grid)
else:
    image = sitk.ReadImage(field)
sitk.WriteImage(sitk.Cast(image, sitk.sitkVectorFloat32), out)
PY
rm -rf "$OUT/app" "$OUT/tmp"
