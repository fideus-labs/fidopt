"""Lausanne TOF-MRA Aneurysm Cohort (OpenNeuro ds003949): one folder a case, read file by file from OpenNeuro's public
S3 bucket (https://s3.amazonaws.com/openneuro.org/ds003949/), without an account.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A case is a patient, named as the dataset names it (sub-451), with its one session. The pool is the patients sub-451 to
sub-492 that have an aneurysm mask, listed from the bucket: the 36 whose masks were drawn voxel by voxel. The files are
downloaded straight to OUT, nothing to RAW. Uses the standard library, numpy and SimpleITK.

angio.nii.gz is the TOF-MRA as delivered (sub-<id>/ses-<date>/anat/sub-<id>_ses-<date>_angio.nii.gz), copied byte for
byte. aneurysms.nii.gz is the union of the patient's aneurysm masks (derivatives/manual_masks/sub-<id>/ses-<date>/anat/
sub-<id>_ses-<date>_desc-Lesion_<n>_mask.nii.gz, one file an aneurysm, 0 and 1 on the TOF's grid), 1 inside an
aneurysm, on the first mask's header. The T1-weighted image, the skull-stripped and bias-corrected copies of the TOF and
the registrations to a vessel atlas are left out.

Left out of the cases:
- the 127 controls and one patient, sub-482, whose session has no aneurysm mask: an empty truth scores nothing;
- the 119 patients up to sub-441, whose masks are the spheres the radiologist drew around each aneurysm ("weak labels"),
  not its outline;
- sub-450, a patient with a voxel-wise mask whose TOF file is broken: it holds signal in 18 of its 200 slices only, none
  where the mask lies.
"""
import json
import re
import shutil
import sys
import urllib.request
from pathlib import Path

import numpy as np
import SimpleITK as sitk

BUCKET = "https://s3.amazonaws.com/openneuro.org/"


def keys(prefix: str) -> list[str]:
    with urllib.request.urlopen(f"{BUCKET}?list-type=2&prefix={prefix}", timeout=120) as answer:
        return re.findall(r"<Key>([^<]+)</Key>", answer.read().decode())


def fetch(key: str, path: Path) -> None:
    with urllib.request.urlopen(BUCKET + key, timeout=600) as answer, open(path, "wb") as target:
        shutil.copyfileobj(answer, target, 1 << 24)


def lesions(case: str) -> list[str]:
    return sorted(k for k in keys(f"ds003949/derivatives/manual_masks/{case}/") if re.search(r"_desc-Lesion_\d+_mask\.nii\.gz$", k))


if sys.argv[1] == "--pool":
    for case in (f"sub-{i}" for i in range(451, 493)):
        if lesions(case):
            (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

out = Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
for case in sys.argv[3:] or info["cases"] + info["development"]:
    masks = lesions(case)
    if not masks:
        continue  # no such subject, or no aneurysm mask (sub-482)
    session = masks[0].split("/")[4]
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    fetch(f"ds003949/{case}/{session}/anat/{case}_{session}_angio.nii.gz", folder / "angio.nii.gz")
    images = []
    for key in masks:
        fetch(key, folder / "lesion.nii.gz")
        images.append(sitk.ReadImage(str(folder / "lesion.nii.gz")))
    union = np.any([sitk.GetArrayFromImage(m) != 0 for m in images], axis=0)
    labels = sitk.GetImageFromArray(union.astype(np.uint8))
    labels.CopyInformation(images[0])
    sitk.WriteImage(labels, str(folder / "aneurysms.nii.gz"), True)
    (folder / "lesion.nii.gz").unlink()
    print(case, session, len(masks), flush=True)
