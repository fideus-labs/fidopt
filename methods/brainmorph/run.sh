#!/bin/bash
# BrainMorph (Wang et al.), called as the LUMIR organisers call it (Learn2Reg 2024, LUMIR_L2R/BrainMorph/
# infer_BrainMorph.py): 512 keypoints, the "H" model, thin-plate splines with no regularisation (tps_0).
#   run.sh FIXED MOVING OUTDIR FIXED_MODALITY MOVING_MODALITY [FIXED_MASK] [MOVING_MASK]
# Its script brings each image to RAS, 1 mm and a centred 256^3 box; both images are put on one such box around the
# fixed image first (the pairs are aligned), so that its grid of the fixed box is a field there, then resampled onto
# the fixed grid. Writes OUTDIR/DVF.nii.gz. Masks and modalities are accepted and ignored: the call takes neither.
HERE="$(cd "$(dirname "$0")" && pwd)"
exec "$HERE/venv/bin/python" - "$HERE" "$@" <<'PY'
import glob, os, subprocess, sys
import numpy as np
import SimpleITK as sitk

here, fixed_path, moving_path, out = sys.argv[1:5]
fixed = sitk.ReadImage(fixed_path, sitk.sitkFloat32)
box = sitk.Image([256] * 3, sitk.sitkFloat32)
box.SetDirection((-1.0, 0, 0, 0, -1.0, 0, 0, 0, 1.0))  # RAS: what tio.ToCanonical() leaves untouched
centre = np.array(fixed.TransformContinuousIndexToPhysicalPoint([(s - 1) / 2 for s in fixed.GetSize()]))
box.SetOrigin((centre - np.array(box.GetDirection()).reshape(3, 3) @ np.full(3, 127.5)).tolist())
for name, path in (("y", fixed_path), ("x", moving_path)):  # the organisers' names: x moving, y fixed
    image = sitk.ReadImage(path, sitk.sitkFloat32)
    sitk.WriteImage(sitk.Resample(image, box, sitk.Transform(), sitk.sitkLinear, float(sitk.GetArrayViewFromImage(image).min())), f"{out}/{name}.nii.gz")
subprocess.run([f"{here}/venv/bin/python", "scripts/register.py", "--num_keypoints", "512", "--variant", "H",
                "--weights_dir", f"{here}/weights/", "--moving", f"{out}/x.nii.gz", "--fixed", f"{out}/y.nii.gz",
                "--list_of_aligns", "tps_0", "--list_of_metrics", "mse", "--save_eval_to_disk", "--save_dir", f"{out}/bm"],
               cwd=f"{here}/src", check=True, env={**os.environ, "PYTHONPATH": f"{here}/src"})  # its scripts import scripts.*
grid = np.load(glob.glob(f"{out}/bm/eval_numkey512_variantH/*/grid_0-fixed_0-moving-rot0-tps_0.npy")[0])
grid = np.squeeze(grid)[..., [2, 1, 0]]  # the grid_sample grid of the fixed box, (i, j, k, 3), normalised; back to i, j, k
index = (grid + 1) / 2 * 255  # align_corners: -1 and 1 are the centres of the first and last voxels
d = index - np.stack(np.meshgrid(*[np.arange(256)] * 3, indexing="ij"), -1)  # voxels of the box along i, j, k
u = d * np.array([-1.0, -1.0, 1.0])  # 1 mm voxels along R, A, S (RAS box): mm along L, P, S
field = sitk.GetImageFromArray(np.ascontiguousarray(u.transpose(2, 1, 0, 3)).astype(np.float64), isVector=True)
field.CopyInformation(box)
dvf = sitk.Cast(sitk.Resample(field, fixed, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkVectorFloat64), sitk.sitkVectorFloat32)
sitk.WriteImage(dvf, f"{out}/DVF.nii.gz")
PY
