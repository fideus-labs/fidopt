#!/bin/bash
# corrField, the authors' code (src/corrfield of Lung250M-4B, commit in NOTES.md) run through its CLI with its defaults.
# corrfield@l2r (IMBENCH_VARIANT=l2r) is the Learn2Reg organisers' baseline instead: their copy of the code
# (src_l2r, MDL-UzL/L2R examples/basic_docker_examples/corrfield) called as their run_corrfield.py calls it.
#   run.sh FIXED MOVING OUTDIR FIXED_MODALITY MOVING_MODALITY FIXED_MASK [MOVING_MASK]
# Writes OUTDIR/DVF.nii.gz: the fixed->moving displacement on the fixed grid, in mm along the ITK (LPS) world axes.
# The fixed mask is required (keypoints are taken inside it); modalities and the moving mask are ignored. GPU only.
HERE="$(cd "$(dirname "$0")" && pwd)"
exec "$HERE/venv/bin/python" - "$HERE/src/corrfield/corrfield.py" "$@" <<'EOF'
import os, subprocess, sys, tempfile
import nibabel as nib, numpy as np, SimpleITK as sitk

script, fixed_path, moving_path, outdir = sys.argv[1:5]
mask_path = sys.argv[7] if len(sys.argv) > 7 else ""
if not mask_path:
    sys.exit("corrField needs a mask of the fixed image (the lungs): its keypoints are taken inside it")
fixed = sitk.ReadImage(fixed_path, sitk.sitkFloat32)
moving = sitk.ReadImage(moving_path, sitk.sitkFloat32)
mask = sitk.ReadImage(mask_path)
if len(np.unique(sitk.GetArrayViewFromImage(mask))) > 2:
    sys.exit(f"corrField needs a binary mask of the fixed image, {mask_path} is not one (some layouts name the image itself)")
mask = sitk.Cast(mask != 0, sitk.sitkUInt8)
if fixed.GetDimension() != 3 or moving.GetDimension() != 3:
    sys.exit(f"corrField needs 3D scalar images: {fixed.GetSize()}, {moving.GetSize()}")
geometry = lambda im: (im.GetSize(), im.GetSpacing(), im.GetOrigin(), im.GetDirection())
# corrField's settings are in voxels (search +-32 then +-8 voxels, patches, keypoint cube), set for the authors' 1 mm
# grids (Lung250M-4B): an axis finer than 1 mm is run at 1 mm, as the authors resample their scans, and the field goes
# back onto the fixed grid. Their scans are also cropped to the lungs: a whole chest at a wide field of view that is
# still above 50 M voxels at 1 mm (LungDIRQA case30, 78 M) is coarsened evenly to 50 M, about 21 GB of VRAM.
# ponytail: a fixed voxel budget sized for 24 GB GPUs; cropping to the lungs as Lung250M-4B does would keep 1 mm.
spacing = np.maximum(fixed.GetSpacing(), 1.0)
spacing = tuple(spacing * max(1.0, (np.prod(np.array(fixed.GetSize()) * fixed.GetSpacing() / spacing) / 50e6) ** (1 / 3)))
grid = fixed
if spacing != fixed.GetSpacing():
    grid = sitk.Image([max(1, round(n * s / t)) for n, s, t in zip(fixed.GetSize(), fixed.GetSpacing(), spacing)], sitk.sitkUInt8)
    grid.SetSpacing(spacing), grid.SetOrigin(fixed.GetOrigin()), grid.SetDirection(fixed.GetDirection())
# corrField reads arrays of one size and no geometry: identity resampling onto the grid, linear with the image's minimum
# outside, nearest with 0 outside for the mask
on_grid = lambda im, how, outside: im if geometry(im) == geometry(grid) else sitk.Resample(im, grid, sitk.Transform(), how, outside, im.GetPixelID())
lowest = lambda im: float(sitk.GetArrayViewFromImage(im).min())
fixed_run = on_grid(fixed, sitk.sitkLinear, lowest(fixed))
moving = on_grid(moving, sitk.sitkLinear, lowest(moving))
mask = on_grid(mask, sitk.sitkNearestNeighbor, 0.0)

if os.environ.get("IMBENCH_VARIANT") == "l2r":
    import scipy.ndimage, torch
    sys.modules.setdefault("scipy.ndimage.interpolation", scipy.ndimage)  # the module the code imports from left SciPy
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(script))), "src_l2r", "examples", "basic_docker_examples", "corrfield", "src"))
    from corrfield import corrfield  # the organisers' copy
    # their arrays are nibabel's, indexed i, j, k: SimpleITK's are k, j, i
    tensor = lambda image: torch.from_numpy(sitk.GetArrayFromImage(image).transpose(2, 1, 0).copy()).cuda().unsqueeze(0).unsqueeze(0).float()
    disp = corrfield(tensor(fixed_run), tensor(mask), tensor(moving), 2.5, 150, 5, 1, 3, 0, 1, 1.4, 0.8, True, [16, 8], [6, 3], [2, 1], [3, 2], ["n", "n"])[0][0].cpu().numpy()
else:
    with tempfile.TemporaryDirectory(dir=outdir) as tmp:
        for name, image in {"fixed": fixed_run, "moving": moving, "mask": mask}.items():
            sitk.WriteImage(image, f"{tmp}/{name}.nii.gz")
        subprocess.run([sys.executable, script, "-F", f"{tmp}/fixed.nii.gz", "-M", f"{tmp}/moving.nii.gz",
                        "-m", f"{tmp}/mask.nii.gz", "-O", f"{tmp}/corrfield"], check=True,
                       timeout=1800)  # a case takes under a minute; LungDIRQA case16 once ran for 13 h
        disp = np.asarray(nib.load(f"{tmp}/corrfield.nii.gz").dataobj)[0]  # (I, J, K, 3), fixed->moving, voxels along i, j, k
if not np.isfinite(disp).all():
    sys.exit("corrField returned a non-finite displacement")

# voxels along the index axes -> mm along the LPS world axes: u_world = Direction @ diag(spacing) @ u_ijk
to_world = np.array(grid.GetDirection()).reshape(3, 3) @ np.diag(grid.GetSpacing())
dvf = sitk.GetImageFromArray((disp @ to_world.T).transpose(2, 1, 0, 3).astype(np.float32), isVector=True)
dvf.CopyInformation(grid)
if grid is not fixed:  # back onto the fixed grid, linear, the nearest value past the grid's last sample
    resample = sitk.ResampleImageFilter()
    resample.SetReferenceImage(fixed), resample.SetInterpolator(sitk.sitkLinear), resample.SetUseNearestNeighborExtrapolator(True)
    dvf = resample.Execute(dvf)
sitk.WriteImage(dvf, os.path.join(outdir, "DVF.nii.gz"))
EOF
