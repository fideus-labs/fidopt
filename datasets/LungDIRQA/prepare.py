"""Lung-DIR-QA: one folder a pair, from the dataset's archive (lung_landmarks.zip of zenodo.org/records/8200423,
16,190,124,133 bytes), read by HTTP ranges, and the images in Hounsfield units that TotalSegmentator labels.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases
    python prepare.py --labels OUT [CASE ...]   then their labels, by ../segment.py

A case is the archive's case<n>, named case<nn>; the pool is its 30. Only the members of the cases asked are read,
nothing is written to RAW, and zipfile checks each one's CRC-32.

Image 1 of a pair is the fixed image, image 2 the moving one, landmarks1 and landmarks2 their points; they are copied
as they are, and the builder takes the Hounsfield offset (the values are HU plus 1024) and the landmark convention
(voxel indices from 1) from the descriptor.

TotalSegmentator reads Hounsfield units, so each image is also written with the descriptor's offset applied the way
the builder applies it (fixed_HU.nii.gz, moving_HU.nii.gz), and the third line makes fixed_labels.nii.gz and
moving_labels.nii.gz on those (task total, through ../segment.py, its KonfAI app). On the stored values, 1024 too high,
it finds a fraction of the lungs at most.
"""
import json
import re
import shutil
import sys
from pathlib import Path

import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL = "https://zenodo.org/api/records/8200423/files/lung_landmarks.zip/content"
SIZE = 16190124133
NAMES = {"image1.nii": "fixed_CT.nii", "image2.nii": "moving_CT.nii",
         "landmarks1.txt": "fixed_landmarks.txt", "landmarks2.txt": "moving_landmarks.txt"}

if sys.argv[1] == "--labels":
    from segment import labels
    labels(Path(__file__).resolve().parent, "total", {"fixed": "fixed_HU.nii.gz", "moving": "moving_HU.nii.gz"})
    sys.exit()
archive = open_zip(URL)
if archive.fp.raw.size != SIZE:
    raise SystemExit("lung_landmarks.zip is not the archive pinned")
if sys.argv[1] == "--pool":
    for item in archive.namelist():
        if match := re.fullmatch(r"zenodo_zip/images_and_landmarks/nii-txt/case(\d+)_image1\.nii", item):
            (Path(sys.argv[2]) / f"case{int(match[1]):02d}").mkdir(parents=True, exist_ok=True)
    sys.exit()

info = json.loads((Path(__file__).parent / "dataset.json").read_text())
offset = info["source"]["layout"]["hu_offset"]
out = Path(sys.argv[2])
for case in sys.argv[3:] or info["cases"] + info["development"]:
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    for suffix, name in NAMES.items():
        with archive.open(f"zenodo_zip/images_and_landmarks/nii-txt/case{int(case[4:])}_{suffix}") as source, \
                open(folder / name, "wb") as target:
            shutil.copyfileobj(source, target, 1 << 24)
    for side in ("fixed", "moving"):
        image = sitk.ReadImage(str(folder / f"{side}_CT.nii"))
        hu = sitk.Cast(sitk.Cast(image, sitk.sitkFloat32) + float(offset), sitk.sitkInt16)  # as fidopt/build.py does
        hu.CopyInformation(image)
        sitk.WriteImage(hu, str(folder / f"{side}_HU.nii.gz"), True)
    print(case, flush=True)
