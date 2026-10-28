"""Abdominal-DIR-QA: one folder a pair, from the dataset's archive (nifti_format.zip of zenodo.org/records/14362785).

    python prepare.py nifti_format.zip OUT
    TOTALSEG/venv/bin/python ../segment.py total OUT fixed_CT.nii.gz moving_CT.nii.gz CASE ...

Image 1 of a pair is the fixed image, image 2 the moving one. Two things are put right, which the files show and
their headers or the dataset's notes do not say:

- the values are Hounsfield units plus 1024 (air sits at 24 to 28), over a padding of -1024 or 0 outside the
  scanner's field: 1024 is taken off and the padding becomes air;
- the arrays run right to left, posterior to anterior, inferior to superior, while the headers say left to right
  along the first axis, which would mirror the patient: the direction is written as it is, (1, -1, 1) in LPS. The
  landmarks are voxel indices from 0 in that same array, and go through that geometry.

The refined landmark pairs are taken; the few "flagged" pairs, which the authors did not refine, are left out.
segment.py then makes fixed_labels.nii.gz and moving_labels.nii.gz, TotalSegmentator's labels of each image, which is
in Hounsfield units here.
"""
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

archive, out = zipfile.ZipFile(sys.argv[1]), Path(sys.argv[2])
for item in sorted(archive.namelist()):
    match = re.fullmatch(r"nifti_format/case(\d+)_(img|landmarks)([12])\.(nii\.gz|txt)", item)
    if not match:
        continue
    folder, side = out / f"case{int(match[1]):02d}", "fixed" if match[3] == "1" else "moving"
    folder.mkdir(parents=True, exist_ok=True)
    if match[2] == "landmarks":
        with archive.open(item) as source, open(folder / f"{side}_landmarks.txt", "wb") as target:
            shutil.copyfileobj(source, target)
        continue
    with tempfile.NamedTemporaryFile(suffix=".nii.gz") as raw:
        shutil.copyfileobj(archive.open(item), raw, 1 << 24)
        raw.flush()
        image = sitk.ReadImage(raw.name)
    values = np.maximum(sitk.GetArrayFromImage(image) - 1024, -1024).astype(np.int16)
    fixed = sitk.GetImageFromArray(values)
    fixed.SetSpacing(image.GetSpacing())
    fixed.SetDirection((1, 0, 0, 0, -1, 0, 0, 0, 1))
    sitk.WriteImage(fixed, str(folder / f"{side}_CT.nii.gz"), True)
    print(folder.name, side, flush=True)
