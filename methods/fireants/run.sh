#!/bin/bash
# FireANTs used alone, as its own tutorial does (fireants 1.5.0, tutorials/tutorial1_basic_usage.py): affine, then greedy
# deformable registration, both on local cross-correlation, with the tutorial's settings.
#   run.sh FIXED MOVING OUTDIR FIXED_MODALITY MOVING_MODALITY [FIXED_MASK] [MOVING_MASK]
# Writes OUTDIR/DVF.nii.gz: the fixed->moving displacement on the fixed grid, in mm along the ITK (LPS) world axes.
# Modalities and masks are accepted and ignored: the tutorial uses neither. FIREANTS_DEFORMABLE=syn runs SyNRegistration
# with the same arguments instead of GreedyRegistration.
HERE="$(cd "$(dirname "$0")" && pwd)"
exec "$HERE/venv/bin/python" - "$@" <<'EOF'
import os, sys
import numpy as np, SimpleITK as sitk, torch
from fireants.io import Image, BatchedImages
from fireants.registration.affine import AffineRegistration
from fireants.registration.greedy import GreedyRegistration
from fireants.registration.syn import SyNRegistration

fixed_path, moving_path, outdir = sys.argv[1:4]
device = "cuda" if torch.cuda.is_available() else "cpu"
fixed = BatchedImages([Image.load_file(fixed_path, device=device)])
moving = BatchedImages([Image.load_file(moving_path, device=device)])

affine = AffineRegistration([4, 2, 1], [200, 100, 50], fixed, moving, optimizer="Adam", optimizer_lr=3e-3, cc_kernel_size=5)
affine.optimize()
deformable = SyNRegistration if os.environ.get("FIREANTS_DEFORMABLE") == "syn" else GreedyRegistration
reg = deformable(scales=[4, 2, 1], iterations=[200, 100, 25], fixed_images=fixed, moving_images=moving,
                 cc_kernel_size=5, deformation_type="compositive", smooth_grad_sigma=1,
                 optimizer="adam", optimizer_lr=0.5, init_affine=affine.get_affine_matrix().detach())
reg.optimize()

# FireANTs' own export: affine and warp composed into one displacement field in physical space, on the fixed grid
reg.save_as_ants_transforms(f"{outdir}/warp.nii.gz")
dvf = sitk.ReadImage(f"{outdir}/warp.nii.gz", sitk.sitkVectorFloat32)
os.remove(f"{outdir}/warp.nii.gz")
if not np.isfinite(sitk.GetArrayViewFromImage(dvf)).all():
    sys.exit("FireANTs returned a non-finite displacement")
sitk.WriteImage(dvf, os.path.join(outdir, "DVF.nii.gz"))
EOF
