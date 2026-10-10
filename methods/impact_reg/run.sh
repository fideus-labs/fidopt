#!/bin/bash
# IMPACT-Reg (impact-reg-konfai): one of its presets, named by the variant: `imbench run impact_reg@FireANTs_SyN ...`.
#   run.sh FIXED MOVING OUTDIR FIXED_MODALITY MOVING_MODALITY [FIXED_MASK] [MOVING_MASK]
# Runs the release pinned in requirements.txt (venv/, see setup.sh), as a user does, with the preset's defaults.
# The masks the dataset allows are passed on. IMBENCH_SETTINGS (imbench tune) and IMPACT_REG_ARGS add arguments to
# `register` (--set NAME=VALUE, --max-voxels N), for a tuned row.
# Writes OUTDIR/DVF.nii.gz: the preset's Transform.h5, a displacement field on the fixed grid, as float32.
set -euo pipefail
BIN="$(cd "$(dirname "$0")" && pwd)/venv/bin"
: "${IMBENCH_VARIANT:?name a preset: impact_reg@<preset>}"
DEVICE=(--cpu "${OMP_NUM_THREADS:-4}")
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] && DEVICE=(--gpu "$CUDA_VISIBLE_DEVICES")
# shellcheck disable=SC2086
MASKS=()
[ -n "${6:-}" ] && MASKS+=(--fixed-mask "$6")
[ -n "${7:-}" ] && MASKS+=(--moving-mask "$7")
"$BIN/impact-reg-konfai" register "$IMBENCH_VARIANT" -f "$1" -m "$2" -o "$3/Output" --tmp-dir "$3/tmp" "${DEVICE[@]}" "${MASKS[@]}" ${IMBENCH_SETTINGS:-} ${IMPACT_REG_ARGS:-}
exec "$BIN/python" - "$1" "$3" <<'PY'
import glob, sys
import SimpleITK as sitk

# Whatever the preset returns (a rigid transform, a displacement field, both composed): sampled on the fixed grid.
reader = sitk.ImageFileReader()
reader.SetFileName(sys.argv[1])
reader.ReadImageInformation()
transform = sitk.ReadTransform(sorted(glob.glob(f"{sys.argv[2]}/Output/**/Transform.h5", recursive=True))[0])
field = sitk.TransformToDisplacementField(transform, sitk.sitkVectorFloat64, reader.GetSize(), reader.GetOrigin(),
                                          reader.GetSpacing(), reader.GetDirection())
sitk.WriteImage(sitk.Cast(field, sitk.sitkVectorFloat32), f"{sys.argv[2]}/DVF.nii.gz")
PY
