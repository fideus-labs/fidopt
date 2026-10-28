"""UCSD-VS-Longitudinal, the tumour at the first examination: one folder a patient, from TCIA (doi.org/10.7937/wefa-cp23).

    python prepare.py RAW OUT [VS_nnnn ...]

RAW holds the collection's NIfTI files, VS_nnnn_tt_<sequence>.nii.gz, at any depth, received from its Aspera package
("Download" on the collection page: an IBM Aspera public link, no account, which Aspera Connect or IBM's free ascp
fetches, one file at a time if need be).

A case is a patient's dedicated post-contrast T1 of the internal auditory canals at the first examination
(VS_nnnn_01_t1postIAC.nii.gz) and the provider's tumour mask drawn on it (VS_nnnn_01_seg_t1postIAC.nii.gz). Without
names, every patient whose two files RAW holds. In each patient folder of OUT:

- t1postIAC.nii.gz: the provider's file, copied byte for byte (converted with dcm2niix and defaced by the provider).
- labels.nii.gz: the mask, 1 the tumour, 0 elsewhere, as 8-bit integers under the image's header. It must hold 0 and
  1 only and lie on the image's grid voxel for voxel, or the script stops.

Needs SimpleITK and numpy.
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
files = {p.name: p for p in raw.rglob("VS_*_01_*t1postIAC.nii.gz")}
for name in sys.argv[3:] or sorted(n[:7] for n in files if "_seg_" in n and n.replace("_seg_", "_") in files):
    path, seg = files[f"{name}_01_t1postIAC.nii.gz"], files[f"{name}_01_seg_t1postIAC.nii.gz"]
    image, mask = sitk.ReadImage(str(path)), sitk.ReadImage(str(seg))
    spacing = np.array(image.GetSpacing())
    assert mask.GetSize() == image.GetSize() and np.allclose(mask.GetSpacing(), spacing, rtol=1e-3) \
        and np.allclose(mask.GetDirection(), image.GetDirection(), atol=1e-3) \
        and np.allclose(mask.GetOrigin(), image.GetOrigin(), atol=0.05 * spacing.min()), f"{seg.name}: the mask is not on the image's grid"
    values = sitk.GetArrayFromImage(mask)
    assert set(np.unique(values)) == {0, 1}, f"{seg.name}: mask values {np.unique(values)}"
    labels = sitk.GetImageFromArray(values.astype(np.uint8))
    labels.CopyInformation(image)
    (out / name).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, out / name / "t1postIAC.nii.gz")
    sitk.WriteImage(labels, str(out / name / "labels.nii.gz"), True)
    print(name, image.GetSize(), np.round(spacing, 3).tolist(), image.GetPixelIDTypeAsString(), f"{int(values.sum()) * spacing.prod() / 1000:.3f} ml", flush=True)
