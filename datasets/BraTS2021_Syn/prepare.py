"""RSNA-ASNR-MICCAI BraTS 2021, adult glioma, T1, T2 and FLAIR to T1Gd: one folder a subject of the training set, from
TCIA (doi.org/10.7937/jc8x-9874).

    python prepare.py RAW OUT [BraTS2021_nnnnn ...]

RAW holds the package's files BraTS2021_nnnnn_<sequence>.nii.gz, at any depth, as for datasets/BraTS2021 (whose
prepare.py says how to receive them: an IBM Aspera faspex public link, no account, one file at a time if need be).
Only the four sequences are read: the T1 (t1), the post-contrast T1 (t1ce), the T2 (t2) and the FLAIR (flair); the
label map is not.

For every subject RAW holds, or the ones named, OUT/<subject> receives source.nii, the T1, T2 and FLAIR as one image of
three components a voxel in that order, their values and pixel type untouched; t1ce.nii.gz, the post-contrast T1,
copied byte for byte; and mask.nii.gz, the brain: the voxels the provider's skull-stripping left nonzero in any of the
four. The provider registered the four sequences to the SRI24 atlas and resampled them onto one grid (240 x 240 x 155,
1 mm) under one header, which the script checks: the target lies on its source's grid as delivered, and nothing is
registered or resampled here. source.nii is written uncompressed: fidopt build compresses it the same way every time.

Needs SimpleITK.
"""
import shutil
import sys
from pathlib import Path

import SimpleITK as sitk

SOURCE = ("t1", "t2", "flair")  # the source's channels, in this order

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
files = {p.name: p for p in raw.rglob("BraTS2021_*.nii.gz")}
for subject in sys.argv[3:] or sorted(name[:-len("_t1ce.nii.gz")] for name in files if name.endswith("_t1ce.nii.gz")):
    target = sitk.ReadImage(str(files[f"{subject}_t1ce.nii.gz"]))
    images = [sitk.ReadImage(str(files[f"{subject}_{q}.nii.gz"])) for q in SOURCE]
    assert all(i.IsSameImageGeometryAs(target) and i.GetPixelID() == target.GetPixelID() for i in images), \
        f"{subject}: the four sequences are not on one grid, or not of one pixel type"
    (out / subject).mkdir(parents=True, exist_ok=True)
    source = sitk.Compose(images)
    source.CopyInformation(target)
    sitk.WriteImage(source, str(out / subject / "source.nii"))
    shutil.copyfile(files[f"{subject}_t1ce.nii.gz"], out / subject / "t1ce.nii.gz")
    brain = sitk.Cast(target != 0, sitk.sitkUInt8)
    for image in images:
        brain = brain | sitk.Cast(image != 0, sitk.sitkUInt8)
    sitk.WriteImage(brain, str(out / subject / "mask.nii.gz"), True)
    print(subject, flush=True)
