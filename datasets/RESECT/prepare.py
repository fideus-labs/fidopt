"""RESECT: one folder a patient, from the dataset's NIfTI files (doi.org/10.11582/2017.00004).

    python prepare.py FOLDER OUT      FOLDER is RESECT/NIFTI, one folder a case

The pair is the intra-operative ultrasound before resection (fixed) and the pre-operative FLAIR MR (moving), in the
frame of the navigation system, with the experts' landmark pairs. The landmark files give, for each pair, the point
in the MR then the point in the ultrasound, in the world frame of MINC (x to the right, y to the front): the first
two coordinates are negated to give them in LPS. The ultrasound's mask is where the sweep recorded something.
"""
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

ROW = re.compile(r"^\s*" + r"\s+".join([r"(-?[\d.]+)"] * 6), re.M)

source, out = Path(sys.argv[1]), Path(sys.argv[2])
for case in sorted(source.iterdir(), key=lambda p: int(p.name[4:])):
    points = case / "Landmarks" / f"{case.name}-MRI-beforeUS.tag"
    if not points.exists():
        continue  # one patient has no ultrasound before resection
    folder = out / f"case{int(case.name[4:]):02d}"
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(case / "US" / f"{case.name}-US-before.nii.gz", folder / "fixed_US.nii.gz")
    shutil.copyfile(case / "MRI" / f"{case.name}-FLAIR.nii.gz", folder / "moving_FLAIR.nii.gz")
    sitk.WriteImage(sitk.Cast(sitk.ReadImage(str(folder / "fixed_US.nii.gz")) > 0, sitk.sitkUInt8), str(folder / "fixed_mask.nii.gz"), True)
    pairs = np.array([[float(v) for v in row] for row in ROW.findall(points.read_text())]) * [-1, -1, 1, -1, -1, 1]
    np.savetxt(folder / "moving_landmarks.csv", pairs[:, :3], fmt="%.6f", delimiter=",")
    np.savetxt(folder / "fixed_landmarks.csv", pairs[:, 3:], fmt="%.6f", delimiter=",")
    print(folder.name, len(pairs), "landmarks", f"{np.linalg.norm(pairs[:, :3] - pairs[:, 3:], axis=1).mean():.2f} mm apart", flush=True)
