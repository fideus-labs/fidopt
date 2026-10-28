"""LASC 2013 MRI: one folder a scan, from the challenge's zips on figshare (CC BY 4.0), one zip a scan: aNNN.zip of
the training set (doi.org/10.6084/m9.figshare.1492978), bNNN.zip of the test set (doi.org/10.6084/m9.figshare.1492989).

    python prepare.py ZIPS OUT [CASE ...]      ZIPS holds the downloaded zips; every scan in it by default

The test scan b005 is the training scan a006, voxel for voxel, under another reference: b005 is left out, so that no
image is in the corpus twice and no test case is a scan the challenge gave for training; a006 stands for it.

Each folder gets image.nii.gz, the image's voxels as delivered (float32), and labels.nii.gz, the reference as one
label (1): gt_binary of a training scan, the single-valued mask the participants were given; of a test scan the union
of the six labels of gt_noclip (the atrial body, the appendage, the four veins), as drawn, before the challenge clips it
at the mitral plane and 10 mm along each vein (gt_std).

The headers are wrong, and are corrected here. They say axial (an identity matrix, or the first two axes reversed
around a centred origin), but the volumes are sagittal: x runs from anterior to posterior, y from superior to inferior,
z towards the patient's right (the descending aorta lies beside the spine on the side of the first slices, the liver
on the side of the last, on each of the 20 scans of the corpus). Each image gets that direction and its origin at zero
(the files keep no scanner position), and each label map its image's geometry: the label map of b018 carries the other
kind of header than its image, on the same voxels.
"""
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

SAGITTAL = (0, 0, -1, 1, 0, 0, 0, -1, 0)  # LPS direction cosines: x posterior, y inferior, z to the patient's right
LABELS = {"gt_binary": {0, 1}, "gt_noclip": {0, 36, 37, 76, 77, 78, 79}}  # body 36, appendage 37, veins 76 to 79
TWICE = {"b005"}  # a006 again

zips, out = Path(sys.argv[1]), Path(sys.argv[2])
for case in sorted(set(sys.argv[3:] or (p.stem for p in zips.glob("[ab][0-9][0-9][0-9].zip"))) - TWICE):
    reference = "gt_binary" if case.startswith("a") else "gt_noclip"
    with zipfile.ZipFile(zips / f"{case}.zip") as archive, tempfile.TemporaryDirectory() as work:
        archive.extractall(work, [m for m in archive.namelist() if m.split(".")[0] in ("image", reference)])
        image, labels = sitk.ReadImage(f"{work}/image.mhd"), sitk.ReadImage(f"{work}/{reference}.mhd")
    assert image.GetSize() == labels.GetSize(), case
    assert set(np.unique(sitk.GetArrayViewFromImage(labels)).tolist()) <= LABELS[reference], case
    image.SetDirection(SAGITTAL)
    image.SetOrigin((0, 0, 0))
    labels = sitk.Cast(labels > 0, sitk.sitkUInt8)
    labels.CopyInformation(image)
    (out / case).mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(out / case / "image.nii.gz"), True)
    sitk.WriteImage(labels, str(out / case / "labels.nii.gz"), True)
    print(case, image.GetSize(), image.GetSpacing(), flush=True)
