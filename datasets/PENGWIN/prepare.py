"""PENGWIN: one folder a CT, from the three archives of task 1 of the PENGWIN 2024 challenge on Zenodo (record
10927452): PENGWIN_CT_train_images_part1.zip (CTs 001 to 050, 3,944,991,549 bytes), PENGWIN_CT_train_images_part2.zip
(051 to 100, 3,635,398,992 bytes) and PENGWIN_CT_train_labels.zip (33,326,051 bytes).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A CASE is a CT's number, 001 to 100; the pool is the 100 CTs of the labels archive. Only the members asked for are read
from the archives' URLs, by HTTP ranges, nothing written to RAW: 1.3 GB for the test and development cases. Uses
SimpleITK, numpy and requests.

The CT is the provider's MetaImage, copied byte for byte (CT.mha). Its label map numbers the fragments of each bone,
largest first: 1 to 10 the sacrum's, 11 to 20 the left hip bone's, 21 to 30 the right one's, a bone that is not broken
one fragment. They are merged into one label a bone, 1 sacrum, 2 hip_left, 3 hip_right, as the challenge's evaluation
code merges them to score the anatomy (labels.nii.gz, on the CT's grid). Nothing else is changed.
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL = "https://zenodo.org/api/records/10927452/files/{}/content"
SIZES = {"PENGWIN_CT_train_images_part1.zip": 3944991549, "PENGWIN_CT_train_images_part2.zip": 3635398992,
         "PENGWIN_CT_train_labels.zip": 33326051}
BONE = np.repeat(np.arange(4, dtype=np.uint8), [1, 10, 10, 10])  # a fragment's label to its bone's: 0, 1-10, 11-20, 21-30


def archive(name: str):
    files = open_zip(URL.format(name))
    if files.fp.raw.size != SIZES[name]:
        raise SystemExit(f"{name} is not the archive pinned")
    return files


labels = archive("PENGWIN_CT_train_labels.zip")
if sys.argv[1] == "--pool":
    for name in labels.namelist():
        (Path(sys.argv[2]) / name[:-len(".mha")]).mkdir(parents=True, exist_ok=True)
    sys.exit()

out = Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
images = {}
for part in ("PENGWIN_CT_train_images_part1.zip", "PENGWIN_CT_train_images_part2.zip"):
    zip_ = archive(part)
    images.update(dict.fromkeys(zip_.namelist(), zip_))
for case in sys.argv[3:] or info["cases"] + info["development"]:
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    with images[f"{case}.mha"].open(f"{case}.mha") as stream, open(folder / "CT.mha", "wb") as file:
        shutil.copyfileobj(stream, file, 1 << 24)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        fragments = sitk.ReadImage(labels.extract(f"{case}.mha", tmp))
    values = sitk.GetArrayViewFromImage(fragments)
    assert 0 <= values.min() and values.max() <= 30, f"{case}: a label outside 0 to 30"
    bones = sitk.GetImageFromArray(BONE[values])
    bones.CopyInformation(fragments)
    sitk.WriteImage(bones, str(folder / "labels.nii.gz"), True)
    print(case, flush=True)
