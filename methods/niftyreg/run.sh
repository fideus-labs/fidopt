#!/bin/bash
# NiftyReg's reg_f3d, the authors' code (src/, tag in NOTES.md) built in install/, default settings. reg_f3d alone,
# without reg_aladin: every pair of the corpus is rigidly aligned, and this is what Jena et al. (NeurIPS 2024) run on
# pre-aligned pairs.
#   run.sh FIXED MOVING OUTDIR FIXED_MODALITY MOVING_MODALITY [FIXED_MASK] [MOVING_MASK]
# Writes OUTDIR/DVF.nii.gz: the fixed->moving displacement on the fixed grid, in mm along the ITK (LPS) world axes.
# Modalities and masks are accepted and ignored: the default pipeline uses neither.
HERE="$(cd "$(dirname "$0")" && pwd)"
exec "$HERE/venv/bin/python" - "$HERE/install/bin" "$@" <<'EOF'
import os, subprocess, sys, tempfile
import numpy as np, SimpleITK as sitk

bin_dir, fixed_path, moving_path, outdir = sys.argv[1:5]
fixed = sitk.ReadImage(fixed_path, sitk.sitkFloat32)
moving = sitk.ReadImage(moving_path, sitk.sitkFloat32)
if fixed.GetDimension() != 3 or moving.GetDimension() != 3:
    sys.exit(f"this adapter needs 3D scalar images: {fixed.GetSize()}, {moving.GetSize()}")

with tempfile.TemporaryDirectory(dir=outdir) as tmp:
    run = lambda tool, *args: subprocess.run([os.path.join(bin_dir, tool), *args], check=True)
    ref, flo = f"{tmp}/fixed.nii.gz", f"{tmp}/moving.nii.gz"  # NiftyReg reads NIfTI only
    sitk.WriteImage(fixed, ref)
    sitk.WriteImage(moving, flo)
    run("reg_f3d", "-ref", ref, "-flo", flo, "-cpp", f"{tmp}/cpp.nii.gz", "-res", f"{tmp}/moved.nii.gz")
    run("reg_transform", "-ref", ref, "-disp", f"{tmp}/cpp.nii.gz", f"{tmp}/disp.nii.gz")
    disp = sitk.GetArrayFromImage(sitk.ReadImage(f"{tmp}/disp.nii.gz", sitk.sitkVectorFloat32))
if not np.isfinite(disp).all():
    sys.exit("NiftyReg returned a non-finite displacement")

# NiftyReg's displacement is in mm along the NIfTI (RAS) world axes: x and y change sign in LPS
dvf = sitk.GetImageFromArray(disp * np.float32([-1, -1, 1]), isVector=True)
dvf.CopyInformation(fixed)
sitk.WriteImage(dvf, os.path.join(outdir, "DVF.nii.gz"))
EOF
