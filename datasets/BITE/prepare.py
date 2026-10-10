"""BITE: one folder a patient, from group 2 of the MNI BITE database
(nist.mni.mcgill.ca/bite-brain-images-of-tumors-for-evaluation-database, group2.tar.gz).

    python prepare.py FOLDER OUT      FOLDER is group2 of the archive, one folder a patient (01 to 14)

The pair is the intra-operative 3D ultrasound before resection (fixed) and the pre-operative T1-weighted MR with
gadolinium (moving), both in the MNI Talairach-like brain frame the provider moved them into, with the experts'
landmark pairs (NN_all.tag: the sets of the two or three experts together). The images are MINC, MINC1 for the
ultrasound and MINC2 for the MR: nibabel reads both (h5py for MINC2), and they are written as NIfTI with the same
values (the integer type MINC stores them in, and a scale) and the same world frame, their axes reordered to RAS
without resampling. SimpleITK is not used to read them: it gives the MINC world coordinates as if they were LPS. The tag
files give, for each pair, the point in the MR then the point in the ultrasound, in the world frame of MINC (x to the
right, y to the front): the first two coordinates are negated to give them in LPS. The ultrasound's mask is where the
sweep recorded something.
"""
import re
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

ROW = re.compile(r"^\s*" + r"\s+".join([r"(-?[\d.]+)"] * 6), re.M)


def nifti(source: Path, destination: Path) -> np.ndarray:
    image = nib.load(source)
    stored = image.get_data_dtype().newbyteorder("=")
    image = nib.as_closest_canonical(nib.Nifti1Image(np.asarray(image.dataobj, np.float32), image.affine, dtype=stored))
    nib.save(image, destination)
    return np.asanyarray(image.dataobj)


source, out = Path(sys.argv[1]), Path(sys.argv[2])
for case in sorted(p for p in source.iterdir() if p.is_dir()):
    folder = out / f"case{case.name}"
    folder.mkdir(parents=True, exist_ok=True)
    us = nifti(next(case.glob(f"{case.name}?_us_tal.mnc")), folder / "fixed_US.nii.gz")
    nifti(case / f"{case.name}_mr_tal.mnc", folder / "moving_T1.nii.gz")
    reference = nib.load(folder / "fixed_US.nii.gz")
    nib.save(nib.Nifti1Image((us > 0).astype(np.uint8), reference.affine), folder / "fixed_mask.nii.gz")
    pairs = np.array([[float(v) for v in row] for row in ROW.findall((case / f"{case.name}_all.tag").read_text())]) * [-1, -1, 1, -1, -1, 1]
    np.savetxt(folder / "moving_landmarks.csv", pairs[:, :3], fmt="%.6f", delimiter=",")
    np.savetxt(folder / "fixed_landmarks.csv", pairs[:, 3:], fmt="%.6f", delimiter=",")
    print(folder.name, len(pairs), "landmarks", f"{np.linalg.norm(pairs[:, :3] - pairs[:, 3:], axis=1).mean():.2f} mm apart", flush=True)
