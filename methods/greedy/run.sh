#!/bin/bash
# greedy (Yushkevich et al.), the authors' wheel picsl_greedy (version in requirements.txt), the deformable command of
# its Quick Start as first written (docs abef638, 2019): NCC on a 2x2x2 window, 100x50x10 iterations, the tool's default
# smoothing. The Quick Start's command since 2021 (WNCC, -sv) was compared and not kept (NOTES.md). Deformable only:
# every pair of the corpus is aligned. One intensity space only (method.json "monomodal", a CBCT counting as a CT):
# greedy's one metric for two modalities, NMI, "does not work very well for deformable registration, better for
# affine/rigid" (its reference).
#   run.sh FIXED MOVING OUTDIR FIXED_MODALITY MOVING_MODALITY [FIXED_MASK] [MOVING_MASK]
# Writes OUTDIR/DVF.nii.gz: greedy's warp is already the benchmark's field (on the fixed grid, mm, ITK LPS axes).
# Masks are accepted and ignored: the Quick Start command uses none. A 2D pair runs the same command in 2D (a 2x2
# window); greedy reads a colour or multiband image as it is, its NCC computed on each component and summed.
HERE="$(cd "$(dirname "$0")" && pwd)"
exec "$HERE/venv/bin/python" - "$@" <<'PY'
import os, sys
import SimpleITK as sitk
from picsl_greedy import Greedy2D, Greedy3D

fixed, moving, out = sys.argv[1:4]
threads = os.environ.get("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "8")
reader = sitk.ImageFileReader()
reader.SetFileName(fixed)
reader.ReadImageInformation()
n = reader.GetDimension()
(Greedy2D() if n == 2 else Greedy3D()).execute(f"-d {n} -threads {threads} -m NCC {'x'.join(['2'] * n)} -i {fixed} {moving} -n 100x50x10 -o {out}/warp.nii.gz")
warp = sitk.ReadImage(f"{out}/warp.nii.gz", sitk.sitkVectorFloat32)
warp.CopyInformation(sitk.ReadImage(fixed))  # the same grid, written back without rounding of the header
sitk.WriteImage(warp, f"{out}/DVF.nii.gz")
PY
