"""Liver-DIR-QA: one folder a pair, from the dataset's archive (Dataset.zip of zenodo.org/records/13738577).

    python prepare.py Dataset.zip OUT

Image 1 of a pair is the fixed image, image 2 the moving one. Nothing is changed: the builder takes the Hounsfield
offset and the landmark convention from the descriptor.

25 of the 40 pairs are also pairs of Abdominal-DIR-QA, by the same authors, who give the table. Those stay out of
this dataset, so that no scan is scored twice: AbdomenDIRQA holds them, with landmarks over the whole abdomen.
"""
import re
import shutil
import sys
import zipfile
from pathlib import Path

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
