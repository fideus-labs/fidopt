#!/bin/bash
# ConvexAdam with MIND-SSC features, the authors' code (src/, commit in NOTES.md) run with its repo defaults.
#   run.sh FIXED MOVING OUTDIR FIXED_MODALITY MOVING_MODALITY [FIXED_MASK] [MOVING_MASK]
# Writes OUTDIR/DVF.nii.gz: the fixed->moving displacement on the fixed grid, in mm along the ITK (LPS) world axes.
# Modalities and masks are accepted and ignored: the default MIND pipeline uses neither (use_mask=False).
# convexadam_mind@l2r2021-lungct (IMBENCH_VARIANT) is the authors' Learn2Reg 2021 LungCT entry instead: the steps of
# their script l2r_2021_convexAdam_task2_docker.py in its order, with their settings; it needs the two lung masks.
HERE="$(cd "$(dirname "$0")" && pwd)"
exec "$HERE/venv/bin/python" - "$HERE/src/src" "$@" <<'EOF'
import os, sys
sys.path.insert(0, sys.argv[1])
import numpy as np, SimpleITK as sitk, torch
from convexAdam.convex_adam_MIND import convex_adam_pt
from convexAdam.convex_adam_utils import resample_moving_to_fixed

fixed_path, moving_path, outdir = sys.argv[2:5]
if "OMP_NUM_THREADS" in os.environ:
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
fixed = sitk.ReadImage(fixed_path, sitk.sitkFloat32)
moving = sitk.ReadImage(moving_path, sitk.sitkFloat32)
if fixed.GetDimension() != 3 or moving.GetDimension() != 3 or min(fixed.GetSize()) < 12:
    sys.exit(f"ConvexAdam needs 3D scalar images, >= 12 voxels per fixed axis (grid_sp=6): {fixed.GetSize()}, {moving.GetSize()}")
geometry = lambda im: (im.GetSize(), im.GetSpacing(), im.GetOrigin(), im.GetDirection())
if geometry(moving) != geometry(fixed):
    moving = resample_moving_to_fixed(fixed, moving)  # the repo's helper: identity transform, linear, 0 outside

# Arrays in ITK index order (i, j, k): what nibabel's get_fdata() hands the official scripts for a NIfTI file.
ijk = lambda im: torch.from_numpy(np.ascontiguousarray(sitk.GetArrayFromImage(im).transpose(2, 1, 0)))


def l2r2021_lungct(fixed, moving, fixed_mask, moving_mask):
    """l2r_2021_convexAdam_task2_docker.py, line for line, for any image size. What differs from the packaged
    function: the images are filled outside the lungs with the nearest lung value, the cost volume is filtered once
    and searched over 13^3 displacements on a grid of 4, no inverse consistency, 50 Adam steps with a diffusion
    weight of 0.65, and the field is smoothed, stored at half resolution and read back as the 2021 evaluation did."""
    import torch.nn as nn, torch.nn.functional as F
    from scipy.ndimage import distance_transform_edt as edt, zoom
    from convexAdam.convex_adam_utils import MINDSSC, coupled_convex
    H, W, D = fixed.shape
    avg3 = nn.Sequential(nn.ReplicationPad3d(1), nn.AvgPool3d(3, stride=1)).cuda()

    def replicated(image, mask):
        inside = (avg3(mask.view(1, 1, H, W, D).cuda()) > 0.9).float()
        nearest = edt((inside[0, 0, ::2, ::2, ::2] == 0).cpu().numpy(), return_distances=False, return_indices=True)
        filled = F.interpolate(image[::2, ::2, ::2].cuda()[nearest[0], nearest[1], nearest[2]].unsqueeze(0).unsqueeze(0), size=(H, W, D), mode="trilinear")
        filled.view(-1)[inside.view(-1) != 0] = image.cuda().reshape(-1)[inside.view(-1) != 0]
        return filled

    def correlate(mind_fix, mind_mov, disp_hw, grid_sp):  # the script's: one box filter on the cost, the package has two
        with torch.no_grad():
            unfold = F.unfold(F.pad(mind_mov, (disp_hw,) * 6).squeeze(0), disp_hw * 2 + 1).view(12, -1, (disp_hw * 2 + 1) ** 2, W // grid_sp, D // grid_sp)
            ssd = torch.zeros((disp_hw * 2 + 1) ** 3, H // grid_sp, W // grid_sp, D // grid_sp, dtype=mind_fix.dtype, device=mind_fix.device)
            for i in range(disp_hw * 2 + 1):
                mind_sum = (mind_fix.permute(1, 2, 0, 3, 4) - unfold[:, i:i + H // grid_sp]).pow(2).sum(0, keepdim=True)
                ssd[i::(disp_hw * 2 + 1)] = F.avg_pool3d(mind_sum.transpose(2, 1), 3, stride=1, padding=1).squeeze(1)
            ssd = ssd.view(disp_hw * 2 + 1, disp_hw * 2 + 1, disp_hw * 2 + 1, H // grid_sp, W // grid_sp, D // grid_sp).transpose(1, 0).reshape((disp_hw * 2 + 1) ** 3, H // grid_sp, W // grid_sp, D // grid_sp)
            return ssd, torch.argmin(ssd, 0)

    grid_sp, disp_hw = 4, 6
    with torch.no_grad():
        mindssc_fix = MINDSSC(replicated(fixed, fixed_mask), 1, 2).half()
        mindssc_mov = MINDSSC(replicated(moving, moving_mask), 1, 2).half()
        mind_fix, mind_mov = F.avg_pool3d(mindssc_fix, grid_sp, stride=grid_sp), F.avg_pool3d(mindssc_mov, grid_sp, stride=grid_sp)
    ssd, ssd_argmin = correlate(mind_fix, mind_mov, disp_hw, grid_sp)
    disp_mesh_t = F.affine_grid(disp_hw * torch.eye(3, 4).cuda().half().unsqueeze(0), (1, 1, disp_hw * 2 + 1, disp_hw * 2 + 1, disp_hw * 2 + 1), align_corners=True).permute(0, 4, 1, 2, 3).reshape(3, -1, 1)
    disp_soft = coupled_convex(ssd, ssd_argmin, disp_mesh_t, grid_sp, (H, W, D))
    disp_hr = F.interpolate(disp_soft * grid_sp, size=(H, W, D), mode="trilinear", align_corners=False)

    grid_sp = 2
    with torch.no_grad():
        mind_fix, mind_mov = F.avg_pool3d(mindssc_fix, grid_sp, stride=grid_sp), F.avg_pool3d(mindssc_mov, grid_sp, stride=grid_sp)
    small = (H // grid_sp, W // grid_sp, D // grid_sp)
    net = nn.Sequential(nn.Conv3d(3, 1, small, bias=False))
    net[0].weight.data[:] = F.interpolate(disp_hr, size=small, mode="trilinear", align_corners=False).float().cpu().data / grid_sp
    net.cuda()
    optimizer = torch.optim.Adam(net.parameters(), lr=1)
    grid0 = F.affine_grid(torch.eye(3, 4).unsqueeze(0).cuda(), (1, 1, *small), align_corners=False)
    scale = torch.tensor([(small[0] - 1) / 2, (small[1] - 1) / 2, (small[2] - 1) / 2]).cuda().unsqueeze(0)
    lambda_weight = 0.65
    for _ in range(50):
        optimizer.zero_grad()
        disp_sample = F.avg_pool3d(F.avg_pool3d(F.avg_pool3d(net[0].weight, 3, stride=1, padding=1), 3, stride=1, padding=1), 3, stride=1, padding=1).permute(0, 2, 3, 4, 1)
        reg_loss = lambda_weight * (((disp_sample[0, :, 1:, :] - disp_sample[0, :, :-1, :]) ** 2).mean() + ((disp_sample[0, 1:, :, :] - disp_sample[0, :-1, :, :]) ** 2).mean()
                                    + ((disp_sample[0, :, :, 1:] - disp_sample[0, :, :, :-1]) ** 2).mean())
        grid_disp = grid0.view(-1, 3).float() + (disp_sample.view(-1, 3) / scale).flip(1).float()
        sampled = F.grid_sample(mind_mov.float(), grid_disp.view(1, *small, 3), align_corners=False, mode="bilinear")
        ((sampled - mind_fix).pow(2).mean(1) * 12).mean().add(reg_loss).backward()
        optimizer.step()
    disp_hr = F.interpolate(disp_sample.permute(0, 4, 1, 2, 3).detach() * grid_sp, size=(H, W, D), mode="trilinear", align_corners=False)
    disp_smooth = F.avg_pool3d(F.avg_pool3d(F.avg_pool3d(disp_hr, 3, padding=1, stride=1), 3, padding=1, stride=1), 3, padding=1, stride=1)
    half = F.interpolate(disp_smooth, scale_factor=0.5, mode="trilinear", align_corners=False)[0].cpu().float().numpy()   # what was submitted
    full = np.stack([zoom(half[c], np.array((H, W, D)) / np.array(half[c].shape), order=2) for c in range(3)], 3)          # as the evaluation read it
    return full.astype(float)


variant = os.environ.get("IMBENCH_VARIANT", "")
if variant == "l2r2021-lungct":
    if len([path for path in sys.argv[7:9] if path]) < 2:
        sys.exit("the Learn2Reg 2021 LungCT settings need the lung masks of both images")
    masks = [sitk.Cast(sitk.ReadImage(path) != 0, sitk.sitkFloat32) for path in sys.argv[7:9]]
    if geometry(masks[1]) != geometry(fixed):
        masks[1] = sitk.Resample(masks[1], fixed, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
    disp = l2r2021_lungct(ijk(fixed), ijk(moving), ijk(masks[0]), ijk(masks[1]))
elif variant:
    sys.exit(f"unknown configuration {variant}")
else:
    disp = convex_adam_pt(ijk(fixed), ijk(moving))  # repo defaults; (I, J, K, 3), fixed->moving, voxels along i, j, k
if not np.isfinite(disp).all():
    sys.exit("ConvexAdam returned a non-finite displacement")

# voxels along the index axes -> mm along the LPS world axes: u_world = Direction @ diag(spacing) @ u_ijk
to_world = np.array(fixed.GetDirection()).reshape(3, 3) @ np.diag(fixed.GetSpacing())
dvf = sitk.GetImageFromArray((disp @ to_world.T).transpose(2, 1, 0, 3).astype(np.float32), isVector=True)
dvf.CopyInformation(fixed)
sitk.WriteImage(dvf, os.path.join(outdir, "DVF.nii.gz"))
EOF
