"""STACOM 2011 cardiac motion: one folder a volunteer, from the challenge's archives
(https://www.cardiacatlas.org/motion-tracking-2011-challenge/: v<N>.zip a volunteer, and the ground truth cMac.zip).

    python prepare.py RAW OUT

RAW holds cMac.zip and the volunteers' zips; a folder is written for each volunteer zip found there. The fixed image
is the first frame of the fused 3D tagged MR sequence (NIFTI00.nii, end diastole), the moving image its end-systolic
frame, as the challenge's readme numbers it (3DTAG_es). Both are copied as they are.

The landmarks are the 12 that two observers tracked by hand, in the frame of those volumes (LMKS/VTK_COORDINATES, in
mm): the mean of the two observers, or observer 1 alone where the readme's table excludes observer 2's track.
"""
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

VOLUNTEERS = ["v1", "v2", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16"]
END_SYSTOLE = dict(zip(VOLUNTEERS, [10, 10, 10, 10, 10, 11, 10, 10, 10, 11, 10, 10, 11, 8, 9]))
EXCLUDED = {"v7": [2], "v10": [6, 10], "v11": [6], "v12": [6, 9], "v13": [6, 11]}  # observer 2's, numbered from 1

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
truth = zipfile.ZipFile(raw / "cMac.zip")


def points(volunteer: str, observer: int, frame: int) -> np.ndarray:
    text = truth.read(f"cMAC/GT/3DTAG/{volunteer}/LMKS/VTK_COORDINATES/obs{observer}_groundTruth{frame:02d}.vtk")
    return np.array(text.decode().split("float", 1)[1].split(), float).reshape(12, 3)


for archive in sorted(raw.glob("v*.zip")):
    volunteer, folder = archive.stem, out / archive.stem
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as images:
        for side, frame in (("fixed", 0), ("moving", END_SYSTOLE[volunteer])):
            with images.open(f"{volunteer}/3DTAG/NIFTI/NIFTI{frame:02d}.nii") as source, open(folder / f"{side}_MR.nii", "wb") as target:
                shutil.copyfileobj(source, target, 1 << 24)
            one, two = points(volunteer, 1, frame), points(volunteer, 2, frame)
            excluded = [k - 1 for k in EXCLUDED.get(volunteer, [])]
            two[excluded] = one[excluded]
            np.savetxt(folder / f"{side}_landmarks.txt", (one + two) / 2, fmt="%.6f")
