"""Liver-DIR-QA: one folder a pair, from the dataset's archive (Dataset.zip of zenodo.org/records/13738577).

    python prepare.py Dataset.zip OUT
    TOTALSEG/venv/bin/python ../segment.py total OUT fixed_HU.nii.gz moving_HU.nii.gz CASE ...

Image 1 of a pair is the fixed image, image 2 the moving one. Nothing is changed: the builder takes the Hounsfield
offset and the landmark convention from the descriptor. TotalSegmentator reads Hounsfield units, so each image is also
written with the descriptor's offset applied the way the builder applies it (fixed_HU.nii.gz, moving_HU.nii.gz), and
segment.py makes fixed_labels.nii.gz and moving_labels.nii.gz on those, as for LungDIRQA.

25 of the 40 pairs are also pairs of Abdominal-DIR-QA, by the same authors, who give the table. Those stay out of
this dataset, so that no scan is scored twice: AbdomenDIRQA holds them, with landmarks over the whole abdomen.
"""
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

import SimpleITK as sitk

NAMES = {"img1.nii": "fixed_CT.nii", "img2.nii": "moving_CT.nii", "landmarks1.txt": "fixed_landmarks.txt", "landmarks2.txt": "moving_landmarks.txt"}
IN_ABDOMINAL = {4, 5, 6, 7, 8, 9, 11, 12, 14, 17, 18, 19, 20, 24, 26, 27, 28, 29, 30, 32, 33, 34, 36, 37, 40}

archive, out = zipfile.ZipFile(sys.argv[1]), Path(sys.argv[2])
for item in archive.namelist():
    match = re.fullmatch(r"Dataset/case(\d+)_(.+)", item)
    if match and int(match[1]) not in IN_ABDOMINAL:
        folder = out / f"case{int(match[1]):02d}"
        folder.mkdir(parents=True, exist_ok=True)
        with archive.open(item) as source, open(folder / NAMES[match[2]], "wb") as target:
            shutil.copyfileobj(source, target, 1 << 24)
offset = json.loads((Path(__file__).parent / "dataset.json").read_text())["source"]["layout"]["hu_offset"]
for folder in sorted(p for p in out.iterdir() if p.is_dir()):
    for side in ("fixed", "moving"):
        image = sitk.ReadImage(str(folder / f"{side}_CT.nii"))
        hu = sitk.Cast(sitk.Cast(image, sitk.sitkFloat32) + float(offset), sitk.sitkInt16)  # as fidopt/build.py does
        hu.CopyInformation(image)
        sitk.WriteImage(hu, str(folder / f"{side}_HU.nii.gz"), True)
