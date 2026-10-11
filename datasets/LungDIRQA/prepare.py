"""Lung-DIR-QA: one folder a pair, from the dataset's archive (lung_landmarks.zip of zenodo.org/records/8200423), and the
images in Hounsfield units that TotalSegmentator labels.

    python prepare.py lung_landmarks.zip OUT [CASE ...]
    TOTALSEG/venv/bin/python ../segment.py total OUT fixed_HU.nii.gz moving_HU.nii.gz CASE ...

Image 1 of a pair is the fixed image, image 2 the moving one, landmarks1 and landmarks2 their points; they are copied
as they are, and the builder takes the Hounsfield offset (the values are HU plus 1024) and the landmark convention
(voxel indices from 1) from the descriptor. The CASEs named are written, by default the descriptor's test and
development cases.

TotalSegmentator reads Hounsfield units, so each image is also written with the descriptor's offset applied the way
the builder applies it (fixed_HU.nii.gz, moving_HU.nii.gz), and segment.py makes fixed_labels.nii.gz and
moving_labels.nii.gz on those. On the stored values, 1024 too high, it finds a fraction of the lungs at most.
"""
import json
import shutil
import sys
import zipfile
from pathlib import Path

import SimpleITK as sitk

NAMES = {"image1.nii": "fixed_CT.nii", "image2.nii": "moving_CT.nii",
         "landmarks1.txt": "fixed_landmarks.txt", "landmarks2.txt": "moving_landmarks.txt"}

info = json.loads((Path(__file__).parent / "dataset.json").read_text())
offset = info["source"]["layout"]["hu_offset"]
archive, out = zipfile.ZipFile(sys.argv[1]), Path(sys.argv[2])
for case in sys.argv[3:] or info["cases"] + info["development"]:
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    for suffix, name in NAMES.items():
        with archive.open(f"zenodo_zip/images_and_landmarks/nii-txt/case{int(case[4:])}_{suffix}") as source, \
                open(folder / name, "wb") as target:
            shutil.copyfileobj(source, target, 1 << 24)
    for side in ("fixed", "moving"):
        image = sitk.ReadImage(str(folder / f"{side}_CT.nii"))
        hu = sitk.Cast(sitk.Cast(image, sitk.sitkFloat32) + float(offset), sitk.sitkInt16)  # as regbench/build.py does
        hu.CopyInformation(image)
        sitk.WriteImage(hu, str(folder / f"{side}_HU.nii.gz"), True)
    print(case, flush=True)
