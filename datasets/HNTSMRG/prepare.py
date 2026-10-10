"""HNTS-MRG 2024: one folder a patient, from the training archive (HNTSMRG24_train.zip of zenodo.org/records/11199559).

    python prepare.py HNTSMRG24_train.zip OUT [PATIENT ...]

The archive (15 GB), or its URL (https://zenodo.org/api/records/11199559/files/HNTSMRG24_train.zip/content), from
which remotezip reads only the patients asked for (all 150 by default). Uses SimpleITK, and requests and remotezip
for the URL.

The pre-RT T2 is the fixed image, the mid-RT T2 the moving one, each with its expert mask (1 the primary tumour GTVp,
2 the involved nodes GTVn), copied as they are (fixed_GTV.nii.gz, moving_GTV.nii.gz: the other label set "tumour",
shown and never ranked). The registered pre-RT image and mask the provider adds to midRT/ are left out: the corpus
aligns the pair itself. The centre of each structure that both masks hold, in mm (LPS), is written as one landmark
pair (GTVp first, then GTVn): fixed_landmarks.csv and moving_landmarks.csv. No patient is dropped; a complete
response at mid-RT (patients 21, 25, 29 and 42) leaves no pair.

The labels are TotalSegmentator's (task total_mr) on each image, written next to these files afterwards by
datasets/segment.py: segment.py total_mr OUT fixed_T2.nii.gz moving_T2.nii.gz PATIENT ...
"""
import re
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

NAMES = {"preRT/{0}_preRT_T2": "fixed_T2", "preRT/{0}_preRT_mask": "fixed_GTV",
         "midRT/{0}_midRT_T2": "moving_T2", "midRT/{0}_midRT_mask": "moving_GTV"}


def centres(path: Path) -> dict[int, list[float]]:
    shapes = sitk.LabelShapeStatisticsImageFilter()
    shapes.Execute(sitk.ReadImage(str(path), sitk.sitkUInt8))
    return {k: list(shapes.GetCentroid(k)) for k in shapes.GetLabels()}


source, out = sys.argv[1], Path(sys.argv[2])
if source.startswith("http"):
    import requests
    from remotezip import RemoteZip
    from urllib3.util import Retry
    session = requests.Session()  # Zenodo answers a range in 10 to 30 s and times out now and then
    session.mount("https://", requests.adapters.HTTPAdapter(max_retries=Retry(10, backoff_factor=5, status_forcelist=[429, 500, 502, 503, 504])))
    archive = RemoteZip(source, session=session, timeout=120)
else:
    archive = zipfile.ZipFile(source)
patients = sys.argv[3:] or sorted({m[1] for m in (re.match(r"HNTSMRG24_train/(\d+)/", n) for n in archive.namelist()) if m}, key=int)
for patient in patients:
    folder = out / patient
    folder.mkdir(parents=True, exist_ok=True)
    for member, name in NAMES.items():
        with archive.open(f"HNTSMRG24_train/{patient}/{member.format(patient)}.nii.gz") as stream, open(folder / f"{name}.nii.gz", "wb") as target:
            shutil.copyfileobj(stream, target, 1 << 24)
    fixed, moving = centres(folder / "fixed_GTV.nii.gz"), centres(folder / "moving_GTV.nii.gz")
    both = sorted(fixed.keys() & moving.keys())
    for side, points in (("fixed", fixed), ("moving", moving)):
        np.savetxt(folder / f"{side}_landmarks.csv", np.array([points[k] for k in both]).reshape(-1, 3), fmt="%.17g", delimiter=",")
    print(patient, "structures on both:", both, flush=True)
