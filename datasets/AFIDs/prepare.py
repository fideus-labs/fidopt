"""AFIDs: one folder a pair of subjects, from the two image sets its authors release themselves on OpenNeuro.

    python prepare.py FOLDER OUT      FOLDER holds ds004470/ (SNSX, 32 healthy adults at 7 T) and ds004471/ (LHSCPD,
                                      40 patients with Parkinson's disease at 1.5 T, with contrast agent)

The pair is the T1 MR of two subjects of one set, each on its own grid, with the 32 anatomical fiducials of the AFIDs
protocol: for each brain, the mean placement of several raters (the set's afids_groundtruth). The fiducial files
are 3D Slicer's, in RAS: the first two coordinates are negated to give them in LPS. A subject enters one pair only.

The subjects of a set are put in the order of sha256("2026:AFIDs:<subject>") and paired two by two in that order.
"""
import hashlib
import shutil
import sys
from pathlib import Path

import numpy as np

source, out = Path(sys.argv[1]), Path(sys.argv[2])


def fiducials(path: Path) -> np.ndarray:
    rows = [line.split(",") for line in path.read_text().splitlines() if not line.startswith("#")]
    rows.sort(key=lambda row: int(row[11]))  # the fiducial's number, 1 to 32
    return np.array([[-float(row[1]), -float(row[2]), float(row[3])] for row in rows])


for name in ("ds004470", "ds004471"):
    subjects = sorted((p for p in (source / name).glob("sub-*") if p.is_dir()), key=lambda p: hashlib.sha256(f"2026:AFIDs:{p.name}".encode()).hexdigest())
    for fixed, moving in zip(subjects[::2], subjects[1::2]):
        folder = out / f"{fixed.name}_{moving.name}"
        folder.mkdir(parents=True, exist_ok=True)
        for side, subject in (("fixed", fixed), ("moving", moving)):
            shutil.copyfile(next(subject.glob("anat/*_T1w.nii.gz")), folder / f"{side}_T1.nii.gz")
            points = fiducials(next((source / name / "derivatives" / "afids_groundtruth" / subject.name).glob("anat/*_afids.fcsv")))
            np.savetxt(folder / f"{side}_landmarks.csv", points, fmt="%.6f", delimiter=",")
        print(folder.name, flush=True)
