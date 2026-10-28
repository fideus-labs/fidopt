"""Prostate158: one folder a biparametric prostate MR, from the authors' two Zenodo records, prostate158_test.zip
(record 6592345, 202,851,041 bytes, MD5 403b3736cb12013ed7585e07cbda6978) and prostate158_train.zip (record 6481141,
2,779,077,552 bytes, MD5 a0d5361b7c4cbf3f17f7ccb9a2e1739c), no account.

    python prepare.py OUT [CASE ...]        the studies named, by default the descriptor's test and development cases
    python prepare.py --pool test OUT       one empty folder a study of the provider's test split, for fidopt draw
    python prepare.py --pool train OUT      the same for its training split, the development cases' pool

The zips are read by HTTP ranges, only the members asked for; their sizes are checked against the ones pinned and
zipfile checks each member's CRC. A study <split>/<nnn>/ holds t2, adc and dwi, which the provider resampled onto one
grid, the T2's, and the T2 zone map of its first reader. A case, named by the study's number, gets:

- image.nii.gz: T2, ADC and the high-b DWI as one image of three components a voxel, in that order, values as
  delivered (no unit; the ADC on the scale of 10^-6 mm^2/s).
- labels.nii.gz: t2_anatomy_reader1.nii.gz, its values as delivered (stored as 16-bit integers or as floats) in 8 bits:
  1 the transitional zone (the gland outside its peripheral zone), 2 the peripheral zone.

A case stops with an error when the four files do not share one grid or the zone map holds another value. Needs
SimpleITK, numpy and requests.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

ZIPS = {"test": ("https://zenodo.org/api/records/6592345/files/prostate158_test.zip/content", 202851041),
        "train": ("https://zenodo.org/api/records/6481141/files/prostate158_train.zip/content", 2779077552)}
STUDIES = {"test": [f"{n:03d}" for n in range(1, 20)], "train": [f"{n:03d}" for n in range(20, 159)]}

if sys.argv[1] == "--pool":
    for study in STUDIES[sys.argv[2]]:
        (Path(sys.argv[3]) / study).mkdir(parents=True, exist_ok=True)
    sys.exit()

out = Path(sys.argv[1])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
archives = {}
for name in sys.argv[2:] or info["cases"] + info["development"]:
    split = "test" if name in STUDIES["test"] else "train"
    if split not in archives:
        archives[split] = open_zip(ZIPS[split][0])
        if archives[split].fp.raw.size != ZIPS[split][1]:
            raise SystemExit(f"prostate158_{split}.zip is not the archive pinned")
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    images = {}
    for part in ("t2", "adc", "dwi", "t2_anatomy_reader1"):
        with tempfile.NamedTemporaryFile(suffix=".nii.gz", dir=folder) as raw:
            raw.write(archives[split].read(f"prostate158_{split}/{split}/{name}/{part}.nii.gz"))
            raw.flush()
            images[part] = sitk.ReadImage(raw.name)
    t2 = images["t2"]
    for part, image in images.items():
        if image.GetSize() != t2.GetSize() or not (np.allclose(image.GetOrigin(), t2.GetOrigin(), atol=1e-3) and np.allclose(image.GetSpacing(), t2.GetSpacing(), atol=1e-4)
                                                    and np.allclose(image.GetDirection(), t2.GetDirection(), atol=1e-4)):
            raise SystemExit(f"{name}: {part} is not on the T2's grid")
    zones = images["t2_anatomy_reader1"]
    if not set(np.unique(sitk.GetArrayViewFromImage(zones)).tolist()) <= {0, 1, 2}:
        raise SystemExit(f"{name}: the zone map holds other values")
    for part in ("adc", "dwi"):
        images[part].CopyInformation(t2)  # the same grid, its last digits as the T2's
    sitk.WriteImage(sitk.Compose([sitk.Cast(images[p], sitk.sitkFloat32) for p in ("t2", "adc", "dwi")]), str(folder / "image.nii.gz"), True)
    zones.CopyInformation(t2)
    zones = sitk.Cast(zones, sitk.sitkUInt8)  # stored as 16-bit integers or floats, whole numbers
    sitk.WriteImage(zones, str(folder / "labels.nii.gz"), True)
    print(name, split, t2.GetSize(), np.round(t2.GetSpacing(), 3), np.bincount(sitk.GetArrayViewFromImage(zones).ravel(), minlength=3)[1:].tolist(), flush=True)
