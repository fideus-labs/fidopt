"""Bonn presurgical MRI of focal cortical dysplasia type II (OpenNeuro ds004199, version 1.0.6): one folder a patient,
read file by file from OpenNeuro's public S3 bucket (https://s3.amazonaws.com/openneuro.org/ds004199/), without an
account.

    python prepare.py OUT [CASE ...]

A case is a patient with an FCD, named as the dataset names it (sub-00001). By default, the 85 patients of
participants.tsv (group "fcd"); the 85 healthy controls have no lesion mask and are left out. Uses the standard
library, numpy and SimpleITK.

flair.nii.gz is the patient's FLAIR (sub-<id>/anat/sub-<id>_acq-<protocol>_FLAIR.nii.gz, one a patient), copied byte for
byte. roi.nii.gz is the lesion mask drawn on it (sub-<id>/anat/sub-<id>_acq-<protocol>_FLAIR_roi.nii.gz), 1 inside,
written under its FLAIR's header: every mask lies on its FLAIR's grid, but on 61 the header's origin differs by up to
0.001 mm. sub-00048's mask is named acq-32ch10 while its only FLAIR is acq-T2sel: it lies on that FLAIR's grid. The T1
is left out: a case holds one image. No case is dropped.
"""
import csv
import io
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np
import SimpleITK as sitk

BUCKET = "https://s3.amazonaws.com/openneuro.org/ds004199/"


def keys(prefix: str) -> list[str]:
    with urllib.request.urlopen(f"https://s3.amazonaws.com/openneuro.org?list-type=2&prefix=ds004199/{prefix}", timeout=120) as answer:
        return [k[len("ds004199/"):] for k in re.findall(r"<Key>([^<]+)</Key>", answer.read().decode())]


out = Path(sys.argv[1])
with urllib.request.urlopen(BUCKET + "participants.tsv", timeout=120) as answer:
    participants = list(csv.DictReader(io.StringIO(answer.read().decode("utf-8-sig")), delimiter="\t"))
for case in sys.argv[2:] or [p["participant_id"] for p in participants if p["group"] == "fcd"]:
    files = keys(f"{case}/anat/")
    image, = (k for k in files if k.endswith("_FLAIR.nii.gz"))
    mask, = (k for k in files if k.endswith("_FLAIR_roi.nii.gz"))
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(BUCKET + image, folder / "flair.nii.gz")
    urllib.request.urlretrieve(BUCKET + mask, folder / "roi.nii.gz")
    flair, roi = sitk.ReadImage(str(folder / "flair.nii.gz")), sitk.ReadImage(str(folder / "roi.nii.gz"))
    assert roi.GetSize() == flair.GetSize() and np.allclose(roi.GetOrigin(), flair.GetOrigin(), atol=0.01) and \
        np.allclose(roi.GetSpacing(), flair.GetSpacing(), atol=1e-3) and np.allclose(roi.GetDirection(), flair.GetDirection(), atol=1e-3), \
        f"{case}: the mask is not on its FLAIR's grid"
    binary = sitk.Cast(roi != 0, sitk.sitkUInt8)
    binary.CopyInformation(flair)
    sitk.WriteImage(binary, str(folder / "roi.nii.gz"), True)
    print(case, image.split("/")[-1], flush=True)
