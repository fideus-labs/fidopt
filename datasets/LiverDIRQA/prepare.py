"""Liver-DIR-QA: one folder a pair, from the dataset's archive (Dataset.zip of zenodo.org/records/13738577,
3,498,531,606 bytes), read by HTTP ranges.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases
    python prepare.py --labels OUT [CASE ...]   then their labels, by ../segment.py

A case is the archive's case<n>, named case<nn>; the pool is its 15 cases that Abdominal-DIR-QA does not hold (below).
Only the members of the cases asked are read, nothing is written to RAW, and zipfile checks each one's CRC-32.

Image 1 of a pair is the fixed image, image 2 the moving one. Nothing is changed: the builder takes the Hounsfield
offset and the landmark convention from the descriptor. TotalSegmentator reads Hounsfield units, so each image is also
written with the descriptor's offset applied the way the builder applies it (fixed_HU.nii.gz, moving_HU.nii.gz), and
the third line makes fixed_labels.nii.gz and moving_labels.nii.gz on those (task total, through ../segment.py, its
KonfAI app), as for LungDIRQA.

25 of the 40 pairs are also pairs of Abdominal-DIR-QA, by the same authors, who give the table. Those stay out of
this dataset, so that no scan is scored twice: AbdomenDIRQA holds them, with landmarks over the whole abdomen.
"""
import json
import re
import shutil
import sys
from pathlib import Path

import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL = "https://zenodo.org/api/records/13738577/files/Dataset.zip/content"
SIZE = 3498531606
NAMES = {"img1.nii": "fixed_CT.nii", "img2.nii": "moving_CT.nii", "landmarks1.txt": "fixed_landmarks.txt", "landmarks2.txt": "moving_landmarks.txt"}
IN_ABDOMINAL = {4, 5, 6, 7, 8, 9, 11, 12, 14, 17, 18, 19, 20, 24, 26, 27, 28, 29, 30, 32, 33, 34, 36, 37, 40}

if sys.argv[1] == "--labels":
    from segment import labels
    labels(Path(__file__).resolve().parent, "total", {"fixed": "fixed_HU.nii.gz", "moving": "moving_HU.nii.gz"})
    sys.exit()
archive = open_zip(URL)
if archive.fp.raw.size != SIZE:
    raise SystemExit("Dataset.zip is not the archive pinned")
cases = {}  # case: (member, file name) of each of its files
for item in archive.namelist():
    match = re.fullmatch(r"Dataset/case(\d+)_(.+)", item)
    if match and int(match[1]) not in IN_ABDOMINAL:
        cases.setdefault(f"case{int(match[1]):02d}", []).append((item, NAMES[match[2]]))
if sys.argv[1] == "--pool":
    for case in cases:
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

out = Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
offset = info["source"]["layout"]["hu_offset"]
for case in sys.argv[3:] or info["cases"] + info["development"]:
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    for item, name in cases[case]:
        with archive.open(item) as source, open(folder / name, "wb") as target:
            shutil.copyfileobj(source, target, 1 << 24)
    for side in ("fixed", "moving"):
        image = sitk.ReadImage(str(folder / f"{side}_CT.nii"))
        hu = sitk.Cast(sitk.Cast(image, sitk.sitkFloat32) + float(offset), sitk.sitkInt16)  # as fidopt/build.py does
        hu.CopyInformation(image)
        sitk.WriteImage(hu, str(folder / f"{side}_HU.nii.gz"), True)
    print(case, flush=True)
