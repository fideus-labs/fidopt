#!/bin/bash
# NiftyReg's reg_f3d, the authors' code (src/, tag in NOTES.md) built in install/, default settings. reg_f3d alone,
# without reg_aladin: every pair of the corpus is rigidly aligned, and this is what Jena et al. (NeurIPS 2024) run on
# pre-aligned pairs.
#   run.sh FIXED MOVING OUTDIR FIXED_MODALITY MOVING_MODALITY [FIXED_MASK] [MOVING_MASK]
# Writes OUTDIR/DVF.nii.gz: the fixed->moving displacement on the fixed grid, in mm along the ITK (LPS) world axes.
# Modalities and masks are accepted and ignored: the default pipeline uses neither. A 2D pair runs the same command,
# which NiftyReg takes in 2D. A colour or multiband image is given as its components, the channels of one NIfTI (its
# time points), which reg_f3d registers together: its default NMI is computed on each channel and averaged
# (CheckParameters in _reg_base.cpp). NiftyReg refuses an image with a side above 2048 voxels
# (reg_tools_kernelConvolution): such an image is registered on its grid coarsened evenly to a side of 2048, and the
# field goes back onto the fixed grid, as the corrField adapter does with its voxel budget.
HERE="$(cd "$(dirname "$0")" && pwd)"
exec "$HERE/venv/bin/python" - "$HERE/install/bin" "$@" <<'EOF'
import os, subprocess, sys, tempfile
import numpy as np, SimpleITK as sitk

bin_dir, fixed_path, moving_path, outdir = sys.argv[1:5]
def channels(image):  # float32, one image per component of a colour or multiband image
    n = image.GetNumberOfComponentsPerPixel()
    return [sitk.Cast(image, sitk.sitkFloat32)] if n == 1 else [sitk.VectorIndexSelectionCast(image, c, sitk.sitkFloat32) for c in range(n)]
def fitting(image):  # on its grid coarsened evenly to a side of 2048 voxels, linear, the image's minimum outside
    # ponytail: the tool's size limit costs resolution above 2048; tiles at the native resolution would keep it
    factor = max(image.GetSize()) / 2048
    if factor <= 1:
        return image
    grid = sitk.Image([min(2048, int(np.ceil(n / factor))) for n in image.GetSize()], sitk.sitkUInt8)
    grid.SetSpacing([s * factor for s in image.GetSpacing()]), grid.SetOrigin(image.GetOrigin()), grid.SetDirection(image.GetDirection())
    return sitk.Resample(image, grid, sitk.Transform(), sitk.sitkLinear, float(sitk.GetArrayViewFromImage(image).min()))
def nifti(images, path):  # one image as it is; channels along the 4th axis, a 2D one given a third axis of 1 voxel
    sitk.WriteImage(images[0] if len(images) == 1 else sitk.JoinSeries([sitk.JoinSeries([i]) if i.GetDimension() == 2 else i for i in images]), path)
fixed, moving = channels(sitk.ReadImage(fixed_path)), channels(sitk.ReadImage(moving_path))
reference = [fitting(c) for c in fixed]

with tempfile.TemporaryDirectory(dir=outdir) as tmp:
    run = lambda tool, *args: subprocess.run([os.path.join(bin_dir, tool), *args], check=True)
    ref, flo = f"{tmp}/fixed.nii.gz", f"{tmp}/moving.nii.gz"  # NiftyReg reads NIfTI only
    nifti(reference, ref)
    nifti([fitting(c) for c in moving], flo)
    run("reg_f3d", "-ref", ref, "-flo", flo, "-cpp", f"{tmp}/cpp.nii.gz", "-res", f"{tmp}/moved.nii.gz")
    run("reg_transform", "-ref", ref, "-disp", f"{tmp}/cpp.nii.gz", f"{tmp}/disp.nii.gz")
    disp = sitk.GetArrayFromImage(sitk.ReadImage(f"{tmp}/disp.nii.gz", sitk.sitkVectorFloat32))
if not np.isfinite(disp).all():
    sys.exit("NiftyReg returned a non-finite displacement")

# NiftyReg's displacement is in mm along the NIfTI (RAS) world axes: x and y change sign in LPS
fixed, reference = fixed[0], reference[0]  # their grids
dvf = sitk.GetImageFromArray(disp * np.float32([-1, -1, 1][:fixed.GetDimension()]), isVector=True)
dvf.CopyInformation(reference)
if reference is not fixed:  # back onto the fixed grid, linear, the nearest value past the grid's last sample
    resample = sitk.ResampleImageFilter()
    resample.SetReferenceImage(fixed), resample.SetInterpolator(sitk.sitkLinear), resample.SetUseNearestNeighborExtrapolator(True)
    dvf = resample.Execute(dvf)
sitk.WriteImage(dvf, os.path.join(outdir, "DVF.nii.gz"))
EOF
