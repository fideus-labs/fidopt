"""Lung250M-4B: one folder per pair that has manual landmarks, and per development pair, from the dataset's archive.

    python prepare.py Lung250M-4B.zip OUT [CASE ...]     (needs torch, to read the dataset's landmark file, and SimpleITK)

The archive's lms_validation.pth holds, for 27 pairs, the landmarks its authors placed by hand: one row a point, the
voxel index (x, y, z, from 0) in image _1 then in image _2. Twelve of those pairs enter the corpus:

    094, 097        TCIA-Ventilation
    114 to 123      TCIA-NLST: the scans of Learn2Reg NLST's ten validation pairs, here with manual landmarks

The others stay out: 054 to 056 are Learn2Reg LungCT's validation pairs (L2R_LungCT scores them), 002 and 008 are
EMPIRE10 scans and 104 to 113 DIR-Lab COPDgene scans, which the archive does not hold.

The development pairs (the descriptor's) are training pairs of the archive: their correspondences are corrField's
(corrfieldTr/<case>.csv, the same columns), automatic, not placed by hand. The CASEs named are written, by default the
twelve and the development pairs.
"""
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

CASES = (94, 97, *range(114, 124))

info = json.loads((Path(__file__).parent / "dataset.json").read_text())
archive, out = zipfile.ZipFile(sys.argv[1]), Path(sys.argv[2])
landmarks = torch.load(archive.open("Lung250M-4B/lms_validation.pth"), map_location="cpu", weights_only=False)
for name in sys.argv[3:] or [f"case_{case:03d}" for case in CASES] + info["development"]:
    manual = int(name[5:]) in CASES
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    for side, index in (("fixed", 1), ("moving", 2)):
        for kind, file in (("images", "CT"), ("masks", "lungmask")):
            with archive.open(f"Lung250M-4B/{kind}{'Ts' if manual else 'Tr'}/{name}_{index}.nii.gz") as source, open(folder / f"{side}_{file}.nii.gz", "wb") as target:
                shutil.copyfileobj(source, target, 1 << 24)
    points = landmarks[str(int(name[5:]))].numpy() if manual else np.loadtxt(archive.open(f"Lung250M-4B/corrfieldTr/{name}.csv"), delimiter=",")
    np.savetxt(folder / "fixed_landmarks.csv", points[:, :3], fmt="%.6f", delimiter=",")
    np.savetxt(folder / "moving_landmarks.csv", points[:, 3:], fmt="%.6f", delimiter=",")
    print(folder.name, len(points), "landmarks" if manual else "automatic correspondences", flush=True)
