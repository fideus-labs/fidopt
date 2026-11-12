"""HNTS-MRG 2024: one folder a patient, from the training archive (HNTSMRG24_train.zip of zenodo.org/records/11199559,
15,015,488,068 bytes), read by HTTP ranges.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases
    python prepare.py --labels OUT [CASE ...]   then their labels, by ../segment.py

A case is a patient's number; the pool is the archive's 150 patients. Only the members of the patients asked for are
downloaded, nothing to RAW, and zipfile checks each one's CRC. Uses SimpleITK and requests.

The pre-RT T2 is the fixed image, the mid-RT T2 the moving one, each with its expert mask (1 the primary tumour GTVp,
2 the involved nodes GTVn), copied as they are (fixed_GTV.nii.gz, moving_GTV.nii.gz: the other label set "tumour",
shown and never ranked). The registered pre-RT image and mask the provider adds to midRT/ are left out: the corpus
aligns the pair itself. The centre of each structure that both masks hold, in mm (LPS), is written as one landmark
pair (GTVp first, then GTVn): fixed_landmarks.csv and moving_landmarks.csv. No patient is dropped; a complete
response at mid-RT (patients 21, 25, 29 and 42) leaves no pair.

The labels are TotalSegmentator's (task total_mr) on each image, written next to these files by the third line through
../segment.py, its KonfAI app.
"""
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL = "https://zenodo.org/api/records/11199559/files/HNTSMRG24_train.zip/content"
SIZE = 15015488068
NAMES = {"preRT/{0}_preRT_T2": "fixed_T2", "preRT/{0}_preRT_mask": "fixed_GTV",
         "midRT/{0}_midRT_T2": "moving_T2", "midRT/{0}_midRT_mask": "moving_GTV"}


def centres(path: Path) -> dict[int, list[float]]:
    shapes = sitk.LabelShapeStatisticsImageFilter()
    shapes.Execute(sitk.ReadImage(str(path), sitk.sitkUInt8))
    return {k: list(shapes.GetCentroid(k)) for k in shapes.GetLabels()}


if sys.argv[1] == "--labels":
    from segment import labels
    labels(Path(__file__).resolve().parent, "total_mr", {"fixed": "fixed_T2.nii.gz", "moving": "moving_T2.nii.gz"})
    sys.exit()
archive = open_zip(URL)
if archive.fp.raw.size != SIZE:
    raise SystemExit("HNTSMRG24_train.zip is not the archive pinned")
if sys.argv[1] == "--pool":
    for patient in {m[1] for m in (re.match(r"HNTSMRG24_train/(\d+)/", n) for n in archive.namelist()) if m}:
        (Path(sys.argv[2]) / patient).mkdir(parents=True, exist_ok=True)
    sys.exit()

info = json.loads((Path(__file__).resolve().parent / "dataset.json").read_text())
out = Path(sys.argv[2])
for patient in sys.argv[3:] or info["cases"] + info["development"]:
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
