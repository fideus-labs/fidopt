"""anatomix + ConvexAdam, the ICLR'25 registration pipeline of github.com/neel-dey/anatomix
(anatomix/registration/registration_backend/convexadam), run through its own convex_adam() with the
defaults of its command-line script run_convex_adam_with_network_feats.py. See NOTES.md.

    adapter.py FIXED MOVING OUTDIR FIXED_MODALITY MOVING_MODALITY [FIXED_MASK] [MOVING_MASK]
    adapter.py --selftest

Writes OUTDIR/DVF.nii.gz: the fixed->moving displacement on the FIXED grid, LPS mm, x + u(x) in the moving.
"""
import glob
import os
import sys
import tempfile

import nibabel as nib
import numpy as np
import SimpleITK as sitk
import torch

if os.environ.get("CUDA_VISIBLE_DEVICES") and not torch.cuda.is_available():
    # a silent CPU fallback would take hours on large volumes and time the wrong thing (e.g. a driver too old for cu130)
    sys.exit(f"CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']} but torch sees no usable GPU")
if not torch.cuda.is_available():
    # The backend hard-codes .cuda() and torch.cuda.synchronize(); without a visible GPU they become no-ops, so
    # the same code runs on the CPU (load_model() already picks the CPU by itself). Its two .half() tensors (the
    # discrete displacement mesh and the inverse-consistency scale) stay float32: CPU avg_pool3d has no half kernel.
    # Untouched when a GPU is visible.
    torch.Tensor.cuda = lambda self, *a, **k: self
    torch.nn.Module.cuda = lambda self, *a, **k: self
    torch.Tensor.half = lambda self, *a, **k: self.float()
    torch.cuda.synchronize = lambda *a, **k: None

# argparse defaults of run_convex_adam_with_network_feats.py (= the notebook's AbdomenMRCT settings), and
# --hf_variant anatomix (the ICLR'25 16-channel U-Net) as in the README and the notebook. No masks: --use_mask is off by default.
SETTINGS = dict(hf_variant="anatomix", lambda_weight=0.75, grid_sp=2, disp_hw=1, selected_niter=80,
                selected_smooth=0, grid_sp_adam=2, ic=True, use_mask=False)
CT_WINDOW = (-450.0, 450.0)  # HU clip of every CT in the paper, README and notebook; CT only (CBCT is not calibrated)


def to_itk_dvf(disp, fixed):
    """disp: the backend's disp_*.nii.gz array, (I, J, K, 3) on the (even-padded) fixed voxel grid in nibabel/ITK index
    order, in voxels, fixed -> moving. Returns the ITK displacement field on the unpadded fixed grid, LPS mm."""
    n = np.array(disp.shape[:3], float)
    # convex_adam() warps with grid_sample(grid1 + disp / (n - 1) * 2, align_corners=False): the displacement it
    # actually applies (to its moved image and labels) is disp * n / (n - 1) voxels.
    d = (disp * (n / (n - 1)))[tuple(slice(s) for s in fixed.GetSize())]
    u = (d * fixed.GetSpacing()) @ np.reshape(fixed.GetDirection(), (3, 3)).T  # index offset -> physical offset
    out = sitk.GetImageFromArray(u.transpose(2, 1, 0, 3).astype(np.float32), isVector=True)
    out.CopyInformation(fixed)
    return out


def register(fixed_path, moving_path, outdir, fixed_mod, moving_mod):
    from anatomix.registration.registration_backend.convexadam import convex_adam

    fixed = sitk.ReadImage(fixed_path, sitk.sitkFloat32)
    moving = sitk.ReadImage(moving_path, sitk.sitkFloat32)
    for img in (fixed, moving):
        if img.GetDimension() != 3 or min(img.GetSize()) < 8:
            sys.exit(f"anatomix ConvexAdam registers 3D scalar volumes only, got size {img.GetSize()}")
    # Same voxel grid for both (ConvexAdam compares voxel to voxel): identity resampling keeps physical positions.
    background = float(sitk.GetArrayViewFromImage(moving).min())
    moving = sitk.Resample(moving, fixed, sitk.Transform(), sitk.sitkLinear, background, sitk.sitkFloat32)
    # grid_sp = grid_sp_adam = 2 need even sizes; pad at the far end so voxel (i, j, k) keeps its place, crop back after
    pad = [(0, s % 2) for s in fixed.GetSize()]
    clips = [CT_WINDOW if mod.lower() == "ct" else (None, None) for mod in (fixed_mod, moving_mod)]
    os.makedirs(outdir, exist_ok=True)
    device = torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
    print("device:", device, "settings:", SETTINGS, "clips (fixed, moving):", clips, flush=True)
    with tempfile.TemporaryDirectory(dir=outdir) as tmp:
        paths = []
        for name, img in (("fixed", fixed), ("moving", moving)):
            arr = np.pad(sitk.GetArrayFromImage(img).transpose(2, 1, 0), pad, mode="edge")  # (i, j, k), as nibabel reads
            paths.append(os.path.join(tmp, name + ".nii"))
            nib.save(nib.Nifti1Image(arr, np.eye(4)), paths[-1])
        convex_adam(expname="bench", result_path=tmp, fixed_image=paths[0], moving_image=paths[1],
                    fixed_minclip=clips[0][0], fixed_maxclip=clips[0][1],
                    moving_minclip=clips[1][0], moving_maxclip=clips[1][1], **SETTINGS)
        disp = nib.load(glob.glob(os.path.join(tmp, "disp_*.nii.gz"))[0]).get_fdata(dtype=np.float32)
    sitk.WriteImage(to_itk_dvf(disp, fixed), os.path.join(outdir, "DVF.nii.gz"))


def selftest():
    """to_itk_dvf + SimpleITK resampling == convex_adam()'s own grid_sample warp, on an oblique, anisotropic, odd grid."""
    import torch.nn.functional as F

    rng = np.random.default_rng(0)
    size = (21, 18, 15)  # ITK (x, y, z)
    fixed = sitk.Image(size, sitk.sitkFloat32)
    fixed.SetSpacing((0.7, 1.3, 2.1))
    fixed.SetOrigin((-12.0, 30.5, 7.25))
    fixed.SetDirection(sitk.VersorTransform((0.3, -0.5, 0.8), 0.6).GetMatrix())
    arr = rng.random(size)  # (i, j, k) array, the moving image on the fixed grid
    img = sitk.GetImageFromArray(arr.transpose(2, 1, 0).astype(np.float32))
    img.CopyInformation(fixed)
    padded = np.pad(arr, [(0, s % 2) for s in size], mode="edge")
    H, W, D = padded.shape
    coarse = torch.from_numpy(rng.standard_normal((1, 3, 3, 3, 3))).float()
    disp = 3 * F.interpolate(coarse, size=(H, W, D), mode="trilinear").permute(0, 2, 3, 4, 1)
    # verbatim from convex_adam() in run_convex_adam_with_network_feats.py (the warp of its moved image and labels)
    grid1 = F.affine_grid(torch.eye(3, 4).unsqueeze(0), (1, 1, H, W, D), align_corners=False)
    disp0 = disp / torch.tensor([H - 1, W - 1, D - 1]).view(1, 1, 1, 1, 3) * 2
    theirs = F.grid_sample(torch.from_numpy(padded[None, None]).float(), (grid1 + disp0.flip(4)).float(),
                           align_corners=False, mode="bilinear").squeeze().numpy()[: size[0], : size[1], : size[2]]
    dvf = to_itk_dvf(disp[0].numpy(), fixed)
    ours = sitk.Resample(img, fixed, sitk.DisplacementFieldTransform(sitk.Cast(dvf, sitk.sitkVectorFloat64)),
                         sitk.sitkLinear, 0.0)
    ours = sitk.GetArrayFromImage(ours).transpose(2, 1, 0)
    # compare where the sample lands at least one voxel inside the moving grid (the two pad the border differently)
    target = np.indices(size).transpose(1, 2, 3, 0) + disp[0].numpy()[: size[0], : size[1], : size[2]] * (
        np.array([H, W, D]) / (np.array([H, W, D]) - 1))
    inside = np.all((target >= 1) & (target <= np.array(size) - 2), axis=-1)
    err = np.abs(ours - theirs)[inside].max()
    assert inside.mean() > 0.3 and err < 1e-4, (inside.mean(), err)
    print(f"selftest ok: {inside.sum()} voxels, max |SimpleITK - grid_sample| = {err:.2e}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        selftest()
    else:
        if any(sys.argv[6:8]):
            print("masks ignored: the pipeline's default (--use_mask off) registers without them", flush=True)
        try:
            register(*sys.argv[1:6])
        except torch.cuda.OutOfMemoryError:
            # the same code on the CPU (the shim above): the GPU has too little memory for this pair, not the method
            print("CUDA out of memory: the same pipeline again on the CPU", flush=True)
            os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, "CUDA_VISIBLE_DEVICES": ""})
