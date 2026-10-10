#!/bin/bash
# SynthMorph (Hoffmann et al.), FreeSurfer's mri_synthmorph at the commit of setup.sh with its defaults (regularisation
# 0.5, 7 integration steps, extent 256), its deformable model alone: every pair of the corpus is already aligned, and
# the tool's help says the deformable model "assumes prior affine alignment".
#   run.sh FIXED MOVING OUTDIR FIXED_MODALITY MOVING_MODALITY [FIXED_MASK] [MOVING_MASK]
# Writes OUTDIR/DVF.nii.gz. SynthMorph saves "the transform from moving to fixed" as a displacement field with three
# frames of shifts along the RAS axes; it is turned into the benchmark's field (LPS axes, the fixed grid).
# Masks and modalities are accepted and ignored: the tool takes neither.
HERE="$(cd "$(dirname "$0")" && pwd)"
export FREESURFER_HOME="$HERE/fs" TF_CPP_MIN_LOG_LEVEL=2
GPU=(); [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && GPU=(-g)
"$HERE/venv/bin/python" "$HERE/fs/mri_synthmorph" register -m deform -j "${ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS:-8}" "${GPU[@]}" \
    -t "$3/warp.nii.gz" "$2" "$1" || exit 1
exec "$HERE/venv/bin/python" - "$1" "$3" <<'PY'
import sys
import numpy as np
import SimpleITK as sitk
import surfa as sf

fixed, out = sitk.ReadImage(sys.argv[1]), sys.argv[2]
warp = sf.load_volume(f"{out}/warp.nii.gz")  # (i, j, k, 3), shifts in mm along R, A, S
if warp.baseshape != fixed.GetSize():
    sys.exit(f"the warp's grid {warp.baseshape} is not the fixed grid {fixed.GetSize()}")
u = np.asarray(warp.data, np.float32).transpose(2, 1, 0, 3) * np.float32([-1, -1, 1])  # RAS -> LPS, array (k, j, i)
dvf = sitk.GetImageFromArray(np.ascontiguousarray(u), isVector=True)
dvf.CopyInformation(fixed)
sitk.WriteImage(dvf, f"{out}/DVF.nii.gz")
PY
