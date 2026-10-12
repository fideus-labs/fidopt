#!/bin/bash
# A KonfAI app as a method: the variant names an app of the Hugging Face repository VBoussot/ImpactReg
# (konfai_app@<App>), or an app with settings when method.json gives "app" and "set". It runs through konfai-apps,
# which fetches the app and installs its requirements on first use. IMBENCH_APPS names a local directory of app
# folders instead of the repository.
#   run.sh FIXED MOVING OUTDIR FIXED_MODALITY MOVING_MODALITY [FIXED_MASK] [MOVING_MASK]
# Writes OUTDIR/DVF.nii.gz: the app's DisplacementField, on the fixed grid, in mm along the ITK (LPS) world axes.
# The GPU is the one CUDA_VISIBLE_DEVICES shows, or none.
set -euo pipefail
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
[ -n "${IMBENCH_VARIANT:-}" ] || { echo "konfai_app needs a variant: konfai_app@<App>" >&2; exit 2; }
OUT=$(realpath "$3")
INPUTS=(-i "$(realpath "$1")" -i "$(realpath "$2")")
if [ -n "${6:-}" ] && [ -n "${7:-}" ]; then
    INPUTS+=(-i "$(realpath "$6")" -i "$(realpath "$7")")
fi
GPU=()
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] && GPU=(--gpu 0)
# a variant is an app, or an app with settings: method.json gives "app" and "set" (NAME=VALUE for --set)
readarray -t SPEC < <("$HERE/venv/bin/python" -c '
import json, sys
variant = json.load(open(sys.argv[1]))["variants"].get(sys.argv[2], {})
print(variant.get("app", sys.argv[2]), *[f"--set={s}" for s in variant.get("set", [])], sep="\n")' "$HERE/method.json" "$IMBENCH_VARIANT")
if [ -n "${IMBENCH_APPS:-}" ]; then APP="$IMBENCH_APPS/${SPEC[0]}"; else APP="VBoussot/ImpactReg:${SPEC[0]}"; fi
"$HERE/venv/bin/konfai-apps" infer "$APP" "${INPUTS[@]}" -o "$OUT/app" --tmp-dir "$OUT/tmp" "${GPU[@]}" "${SPEC[@]:1}"
FIELD=$(find "$OUT/app" -name "DisplacementField.mha" | head -1)
[ -n "$FIELD" ] || { echo "the app wrote no DisplacementField.mha under $OUT/app" >&2; exit 3; }
"$HERE/venv/bin/python" -c "import sys, SimpleITK as sitk; sitk.WriteImage(sitk.Cast(sitk.ReadImage(sys.argv[1]), sitk.sitkVectorFloat32), sys.argv[2])" "$FIELD" "$OUT/DVF.nii.gz"
rm -rf "$OUT/app" "$OUT/tmp"
