"""Abdominal-DIR-QA: one folder a pair, from the dataset's archive (nifti_format.zip of zenodo.org/records/14362785,
3,034,909,606 bytes, md5 299cbbdff9d02a54a4b53fee4442ae40).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases
    python prepare.py --labels OUT [CASE ...]   then their labels, by ../segment.py

A case is the archive's case<n>, named case<nn>; the pool is its 30. Only the members of the cases asked are read, by
HTTP range requests, nothing is written to RAW, and zipfile checks each one's CRC-32.

Image 1 of a pair is the fixed image, image 2 the moving one. Two things are put right, which the files show and
their headers or the dataset's notes do not say:

- the values are Hounsfield units plus 1024 (air sits at 24 to 28), over a padding of -1024 or 0 outside the
  scanner's field: 1024 is taken off and the padding becomes air;
- the arrays run right to left, posterior to anterior, inferior to superior, while the headers say left to right
  along the first axis, which would mirror the patient: the direction is written as it is, (1, -1, 1) in LPS. The
  landmarks are voxel indices from 0 in that same array, and go through that geometry.

The refined landmark pairs are taken; the few "flagged" pairs, which the authors did not refine, are left out.
The third line then makes fixed_labels.nii.gz and moving_labels.nii.gz, TotalSegmentator's labels (task total) of each
image, which is in Hounsfield units here, through ../segment.py, its KonfAI app.
"""
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

if sys.argv[1] == "--labels":
    from segment import labels
    labels(Path(__file__).resolve().parent, "total", {"fixed": "fixed_CT.nii.gz", "moving": "moving_CT.nii.gz"})
    sys.exit()

URL = "https://zenodo.org/api/records/14362785/files/nifti_format.zip/content"
SIZE = 3034909606

archive = open_zip(URL)
if archive.fp.raw.size != SIZE:
    raise SystemExit("nifti_format.zip is not the archive pinned")
cases = {}  # case: (member, "img" or "landmarks", side) of each of its files, in name order
for item in sorted(archive.namelist()):
    if match := re.fullmatch(r"nifti_format/case(\d+)_(img|landmarks)([12])\.(nii\.gz|txt)", item):
        side = "fixed" if match[3] == "1" else "moving"
        cases.setdefault(f"case{int(match[1]):02d}", []).append((item, match[2], side))
if sys.argv[1] == "--pool":
    for case in cases:
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

out = Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
for case in sys.argv[3:] or info["cases"] + info["development"]:
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    for item, kind, side in cases[case]:
        if kind == "landmarks":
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
        print(case, side, flush=True)
