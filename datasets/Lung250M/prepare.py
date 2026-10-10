"""Lung250M-4B: one folder per pair that has manual landmarks, from the dataset's archive.

    python prepare.py Lung250M-4B.zip OUT        (needs torch, to read the dataset's landmark file, and SimpleITK)

The archive's lms_validation.pth holds, for 27 pairs, the landmarks its authors placed by hand: one row a point, the
voxel index (x, y, z, from 0) in image _1 then in image _2. Twelve of those pairs enter the corpus:

    094, 097        TCIA-Ventilation
    114 to 123      TCIA-NLST: the scans of Learn2Reg NLST's ten validation pairs, here with manual landmarks

The others stay out: 054 to 056 are Learn2Reg LungCT's validation pairs (L2R_LungCT scores them), 002 and 008 are
EMPIRE10 scans and 104 to 113 DIR-Lab COPDgene scans, which the archive does not hold.
"""
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

CASES = (94, 97, *range(114, 124))

archive, out = zipfile.ZipFile(sys.argv[1]), Path(sys.argv[2])
landmarks = torch.load(archive.open("Lung250M-4B/lms_validation.pth"), map_location="cpu", weights_only=False)
for case in CASES:
    folder = out / f"case_{case:03d}"
    folder.mkdir(parents=True, exist_ok=True)
    for side, index in (("fixed", 1), ("moving", 2)):
        for kind, name in (("imagesTs", "CT"), ("masksTs", "lungmask")):
            with archive.open(f"Lung250M-4B/{kind}/case_{case:03d}_{index}.nii.gz") as source, open(folder / f"{side}_{name}.nii.gz", "wb") as target:
                shutil.copyfileobj(source, target, 1 << 24)
    points = landmarks[str(case)].numpy()
    np.savetxt(folder / "fixed_landmarks.csv", points[:, :3], fmt="%.6f", delimiter=",")
    np.savetxt(folder / "moving_landmarks.csv", points[:, 3:], fmt="%.6f", delimiter=",")
    print(folder.name, len(points), "landmarks", flush=True)
