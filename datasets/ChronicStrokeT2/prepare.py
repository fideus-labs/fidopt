"""Aphasia Recovery Cohort (OpenNeuro ds004884, version 1.0.2): one folder a subject, read file by file from
OpenNeuro's public S3 bucket (https://s3.amazonaws.com/openneuro.org/ds004884/), without an account.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A case is a subject, named as the dataset names it (sub-M2001). The pool is the 228 subjects that have a lesion map
(derivatives/lesion_masks/, listed from the bucket; sub-M2003 and sub-M2039, the two others with images, have none).
The files are downloaded straight to OUT, nothing to RAW. Uses the standard library, numpy and SimpleITK.

t2w.nii.gz is the T2-weighted image the lesion map was drawn on, the one its sidecar names (SpatialReference: the
subject's first session with a T2w on 227 subjects, the second on sub-M2281), copied byte for byte. lesion.nii.gz is the
lesion map (derivatives/lesion_masks/sub-<id>/ses-<n>/anat/<the T2w's name>_desc-lesion_mask.nii.gz), 1 inside, written
under its T2w's header: every map lies on its T2w's grid, but its header differs in the last digits (a voxel size of
0.99999 or 1.00001 mm for 1 on 22 maps, the qform and sform codes on 198). One map, sub-M2269's, stores its lesion as
the value 1 scaled by its header's slope, 0.0172, as its T2w does: it is written 1. The T1, FLAIR, diffusion and
functional images are left out: a case holds one image. No case is dropped.
"""
import json
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np
import SimpleITK as sitk

BUCKET = "https://s3.amazonaws.com/openneuro.org/"
MASKS = "ds004884/derivatives/lesion_masks/"


def keys(prefix: str) -> list[str]:
    # ponytail: one listing page, 1000 keys; the lesion maps and their sidecars are 456
    with urllib.request.urlopen(f"{BUCKET}?list-type=2&prefix={prefix}", timeout=120) as answer:
        return re.findall(r"<Key>([^<]+)</Key>", answer.read().decode())


if sys.argv[1] == "--pool":
    for case in {key.split("/")[3] for key in keys(MASKS)}:
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

out = Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
for case in sys.argv[3:] or info["cases"] + info["development"]:
    mask = next(k for k in keys(f"{MASKS}{case}/") if k.endswith("_desc-lesion_mask.nii.gz"))
    image = mask.replace("derivatives/lesion_masks/", "").replace("_desc-lesion_mask", "")
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(BUCKET + image, folder / "t2w.nii.gz")
    urllib.request.urlretrieve(BUCKET + mask, folder / "lesion.nii.gz")
    t2w, lesion = sitk.ReadImage(str(folder / "t2w.nii.gz")), sitk.ReadImage(str(folder / "lesion.nii.gz"))
    assert lesion.GetSize() == t2w.GetSize() and np.allclose(lesion.GetOrigin(), t2w.GetOrigin(), atol=0.01) and \
        np.allclose(lesion.GetSpacing(), t2w.GetSpacing(), atol=1e-3) and np.allclose(lesion.GetDirection(), t2w.GetDirection(), atol=1e-3), \
        f"{case}: the lesion map is not on its T2w's grid"
    binary = sitk.Cast(lesion != 0, sitk.sitkUInt8)
    binary.CopyInformation(t2w)
    sitk.WriteImage(binary, str(folder / "lesion.nii.gz"), True)
    print(case, image.split("/")[-1], flush=True)
