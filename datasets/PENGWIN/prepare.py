"""PENGWIN: one folder a CT, from the three archives of task 1 of the PENGWIN 2024 challenge on Zenodo (record
10927452): PENGWIN_CT_train_images_part1.zip (CTs 001 to 050, 3.9 GB), PENGWIN_CT_train_images_part2.zip (051 to 100,
3.6 GB) and PENGWIN_CT_train_labels.zip (33 MB).

    python prepare.py RAW OUT [CASE ...]

An archive found in RAW under its own name is read there; otherwise only the members asked for are read from its URL,
by HTTP ranges. Without CASE the 100 CTs are written; the corpus needs only its test and development cases
(dataset.json), 1.3 GB of the archives. Uses SimpleITK and numpy, and requests for the URLs.

The CT is the provider's MetaImage, copied byte for byte (CT.mha). Its label map numbers the fragments of each bone,
largest first: 1 to 10 the sacrum's, 11 to 20 the left hip bone's, 21 to 30 the right one's, a bone that is not broken
one fragment. They are merged into one label a bone, 1 sacrum, 2 hip_left, 3 hip_right, as the challenge's evaluation
code merges them to score the anatomy (labels.nii.gz, on the CT's grid). Nothing else is changed.
"""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL = "https://zenodo.org/api/records/10927452/files/{}/content"
BONE = np.repeat(np.arange(4, dtype=np.uint8), [1, 10, 10, 10])  # a fragment's label to its bone's: 0, 1-10, 11-20, 21-30


def archive(raw: Path, name: str):
    return open_zip(raw / name if (raw / name).exists() else URL.format(name))


raw, out = Path(sys.argv[1]), Path(sys.argv[2])
labels = archive(raw, "PENGWIN_CT_train_labels.zip")
images = {}
for part in ("PENGWIN_CT_train_images_part1.zip", "PENGWIN_CT_train_images_part2.zip"):
    zip_ = archive(raw, part)
    images.update(dict.fromkeys(zip_.namelist(), zip_))
for case in sys.argv[3:] or [name[:-len(".mha")] for name in labels.namelist()]:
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
