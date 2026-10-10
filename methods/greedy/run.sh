#!/bin/bash
# greedy (Yushkevich et al.), the authors' wheel picsl_greedy (version in requirements.txt), the deformable command of
# its Quick Start: NCC on a 2x2x2 window, 100x50x10 iterations, the tool's default smoothing; NMI when the two images
# are of different modalities, as its documentation advises. Deformable only: every pair of the corpus is aligned.
#   run.sh FIXED MOVING OUTDIR FIXED_MODALITY MOVING_MODALITY [FIXED_MASK] [MOVING_MASK]
# Writes OUTDIR/DVF.nii.gz: greedy's warp is already the benchmark's field (on the fixed grid, mm, ITK LPS axes).
# Masks are accepted and ignored: the Quick Start command uses none.
HERE="$(cd "$(dirname "$0")" && pwd)"
exec "$HERE/venv/bin/python" - "$@" <<'PY'
import os, sys
import SimpleITK as sitk
from picsl_greedy import Greedy3D

fixed, moving, out, fixed_modality, moving_modality = sys.argv[1:6]
metric = "NCC 2x2x2" if fixed_modality == moving_modality else "NMI"
threads = os.environ.get("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "8")
Greedy3D().execute(f"-d 3 -threads {threads} -m {metric} -i {fixed} {moving} -n 100x50x10 -o {out}/warp.nii.gz")
warp = sitk.ReadImage(f"{out}/warp.nii.gz", sitk.sitkVectorFloat32)
warp.CopyInformation(sitk.ReadImage(fixed))  # the same grid, written back without rounding of the header
sitk.WriteImage(warp, f"{out}/DVF.nii.gz")
PY
