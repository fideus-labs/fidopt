#!/bin/bash
# deeds' deedsBCV, the author's code (src/, commit in NOTES.md) built with its Makefile, default settings. deedsBCV
# alone, without linearBCV: every pair of the corpus is rigidly aligned. deeds counts in voxels and ignores the spacing,
# so, as its README asks for thick slices, an anisotropic pair is resampled first onto an isotropic grid with the same
# number of voxels (spacing = the geometric mean of the fixed spacing), and the field is brought back to the fixed grid.
#   run.sh FIXED MOVING OUTDIR FIXED_MODALITY MOVING_MODALITY [FIXED_MASK] [MOVING_MASK]
# Writes OUTDIR/DVF.nii.gz: the fixed->moving displacement on the fixed grid, in mm along the ITK (LPS) world axes.
# Modalities and masks are accepted and ignored: deeds takes neither.
HERE="$(cd "$(dirname "$0")" && pwd)"
exec "$HERE/venv/bin/python" - "$HERE/src" "$@" <<'EOF'
import os, subprocess, sys, tempfile
import numpy as np, SimpleITK as sitk

bin_dir, fixed_path, moving_path, outdir = sys.argv[1:5]
original = sitk.ReadImage(fixed_path, sitk.sitkFloat32)
moving = sitk.ReadImage(moving_path, sitk.sitkFloat32)
fixed = original
spacing = np.array(original.GetSpacing())
if spacing.max() > 1.01 * spacing.min():
    iso = float(np.prod(spacing) ** (1 / 3))
    size = [int(np.ceil((n - 1) * s / iso)) + 1 for n, s in zip(original.GetSize(), spacing)]  # covers the fixed grid
    fixed = sitk.Resample(original, size, sitk.Transform(), sitk.sitkLinear, original.GetOrigin(), (iso,) * 3,
                          original.GetDirection(), float(sitk.GetArrayViewFromImage(original).min()))
if fixed.GetDimension() != 3 or moving.GetDimension() != 3 or min(fixed.GetSize()) < 16:
    sys.exit(f"deeds needs 3D scalar images, >= 16 voxels per fixed axis (grid 8): {fixed.GetSize()}, {moving.GetSize()}")
geometry = lambda im: (im.GetSize(), im.GetSpacing(), im.GetOrigin(), im.GetDirection())
if geometry(moving) != geometry(fixed):
    # deeds reads two arrays of one size and no geometry: identity resampling, linear, the moving minimum outside
    moving = sitk.Resample(moving, fixed, sitk.Transform(), sitk.sitkLinear, float(sitk.GetArrayViewFromImage(moving).min()))

with tempfile.TemporaryDirectory(dir=outdir) as tmp:
    sitk.WriteImage(fixed, f"{tmp}/fixed.nii.gz")
    sitk.WriteImage(moving, f"{tmp}/moving.nii.gz")
    del moving
    subprocess.run([os.path.join(bin_dir, "deedsBCV"), "-F", f"{tmp}/fixed.nii.gz", "-M", f"{tmp}/moving.nii.gz",
                    "-O", f"{tmp}/deeds"], check=True)
    flow = np.fromfile(f"{tmp}/deeds_displacements.dat", np.float32)

# deeds' field as its applyBCV reads it: voxel displacements on the control grid of the last level (u along the
# second image axis j, v along the first i, w along the third k), upsampled trilinearly to every voxel
m, n, o = fixed.GetSize()
step = round((m * n * o / (flow.size // 3)) ** (1 / 3))
coarse = (o // step, n // step, m // step)
u, v, w = flow.reshape(3, *coarse)  # arrays as (k, j, i)


def upsample(c):  # upsampleDeformationsCL: voxel p samples the control grid at p * coarse / full, clamped indices
    for axis, (full, size) in enumerate(zip((o, n, m), coarse)):
        x = np.arange(full) * size / full
        low = np.floor(x).astype(int)
        weight = (x - low).astype(np.float32).reshape([-1 if a == axis else 1 for a in range(3)])
        c = np.take(c, low, axis) * (1 - weight) + np.take(c, np.minimum(low + 1, size - 1), axis) * weight
    return c


disp = np.stack([upsample(c) for c in (v, u, w)], -1)  # (k, j, i, 3): voxels along i, j, k
if not np.isfinite(disp).all():
    sys.exit("deeds returned a non-finite displacement")

# voxels along the index axes -> mm along the LPS world axes: u_world = Direction @ diag(spacing) @ u_ijk
to_world = np.array(fixed.GetDirection()).reshape(3, 3) @ np.diag(fixed.GetSpacing())
dvf = sitk.GetImageFromArray((disp @ to_world.T).astype(np.float32), isVector=True)
dvf.CopyInformation(fixed)
if fixed is not original:  # world vectors: a plain linear resampling onto the fixed grid
    dvf = sitk.Resample(dvf, original, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkVectorFloat32)
sitk.WriteImage(dvf, os.path.join(outdir, "DVF.nii.gz"))
EOF
