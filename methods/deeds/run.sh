#!/bin/bash
# deeds' deedsBCV, the author's code (src/, commit in NOTES.md) built with its Makefile, default settings. deedsBCV
# alone, without linearBCV: every pair of the corpus is rigidly aligned.
#   run.sh FIXED MOVING OUTDIR FIXED_MODALITY MOVING_MODALITY [FIXED_MASK] [MOVING_MASK]
# Writes OUTDIR/DVF.nii.gz: the fixed->moving displacement on the fixed grid, in mm along the ITK (LPS) world axes.
# Modalities and masks are accepted and ignored: deeds takes neither.
HERE="$(cd "$(dirname "$0")" && pwd)"
exec "$HERE/venv/bin/python" - "$HERE/src" "$@" <<'EOF'
import os, subprocess, sys, tempfile
import numpy as np, SimpleITK as sitk

bin_dir, fixed_path, moving_path, outdir = sys.argv[1:5]
fixed = sitk.ReadImage(fixed_path, sitk.sitkFloat32)
moving = sitk.ReadImage(moving_path, sitk.sitkFloat32)
if fixed.GetDimension() != 3 or moving.GetDimension() != 3 or min(fixed.GetSize()) < 16:
    sys.exit(f"deeds needs 3D scalar images, >= 16 voxels per fixed axis (grid 8): {fixed.GetSize()}, {moving.GetSize()}")
geometry = lambda im: (im.GetSize(), im.GetSpacing(), im.GetOrigin(), im.GetDirection())
if geometry(moving) != geometry(fixed):
    # deeds reads two arrays of one size and no geometry: identity resampling, linear, the moving minimum outside
    moving = sitk.Resample(moving, fixed, sitk.Transform(), sitk.sitkLinear, float(sitk.GetArrayViewFromImage(moving).min()))

with tempfile.TemporaryDirectory(dir=outdir) as tmp:
    run = lambda tool, *args: subprocess.run([os.path.join(bin_dir, tool), *args], check=True)
    sitk.WriteImage(fixed, f"{tmp}/fixed.nii.gz")
    sitk.WriteImage(moving, f"{tmp}/moving.nii.gz")
    run("deedsBCV", "-F", f"{tmp}/fixed.nii.gz", "-M", f"{tmp}/moving.nii.gz", "-O", f"{tmp}/deeds")
    # deeds' own warp (applyBCVfloat: upsampled displacements, trilinear) applied to the three index ramps gives
    # the moving index each fixed voxel maps to, clamped to the image as deeds clamps its sampling.
    index = np.indices(sitk.GetArrayViewFromImage(fixed).shape, dtype=np.float32)[::-1]  # i, j, k ramps as (k, j, i) arrays
    disp = []
    for axis, ramp in enumerate(index):
        image = sitk.GetImageFromArray(ramp)
        image.CopyInformation(fixed)
        sitk.WriteImage(image, f"{tmp}/ramp.nii.gz")
        run("applyBCVfloat", "-M", f"{tmp}/ramp.nii.gz", "-O", f"{tmp}/deeds", "-D", f"{tmp}/mapped.nii.gz")
        disp.append(sitk.GetArrayFromImage(sitk.ReadImage(f"{tmp}/mapped.nii.gz")) - ramp)
disp = np.stack(disp, -1)  # (k, j, i, 3): voxels along i, j, k
if not np.isfinite(disp).all():
    sys.exit("deeds returned a non-finite displacement")

# voxels along the index axes -> mm along the LPS world axes: u_world = Direction @ diag(spacing) @ u_ijk
to_world = np.array(fixed.GetDirection()).reshape(3, 3) @ np.diag(fixed.GetSpacing())
dvf = sitk.GetImageFromArray((disp @ to_world.T).astype(np.float32), isVector=True)
dvf.CopyInformation(fixed)
sitk.WriteImage(dvf, os.path.join(outdir, "DVF.nii.gz"))
EOF
