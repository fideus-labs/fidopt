"""BITE: one folder a patient, from group 2 of the MNI BITE database
(nist.mni.mcgill.ca/bite-brain-images-of-tumors-for-evaluation-database), its archive group2.tar.gz
(2,153,957,827 bytes, md5 6897543888679dd30837b1c96f9a8238), served without an account.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The archive is downloaded whole to RAW/group2.tar.gz when it is not there and checked against its MD5; of each patient
asked for, the three files read are unpacked beside it (RAW/group2/01/...). A case is a patient, case01 to case14, the
archive's folders 01 to 14; the pool is the 14.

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
import json
import re
import sys
import tarfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import download_file

URL = "https://www.bic.mni.mcgill.ca/uploads/Services/group2.tar.gz"
MD5 = "6897543888679dd30837b1c96f9a8238"
ROW = re.compile(r"^\s*" + r"\s+".join([r"(-?[\d.]+)"] * 6), re.M)


def nifti(source: Path, destination: Path) -> np.ndarray:
    image = nib.load(source)
    stored = image.get_data_dtype().newbyteorder("=")
    image = nib.as_closest_canonical(nib.Nifti1Image(np.asarray(image.dataobj, np.float32), image.affine, dtype=stored))
    nib.save(image, destination)
    return np.asanyarray(image.dataobj)


if sys.argv[1] == "--pool":
    for n in range(1, 15):
        (Path(sys.argv[2]) / f"case{n:02d}").mkdir(parents=True, exist_ok=True)
    sys.exit()

import nibabel as nib  # the cases only: the pool needs none

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
names = sys.argv[3:] or info["cases"] + info["development"]
with tarfile.open(download_file(raw / "group2.tar.gz", URL, MD5)) as archive:
    for member in archive:
        match = re.fullmatch(r"group2/(\d\d)/\1(?:._us_tal\.mnc|_mr_tal\.mnc|_all\.tag)", member.name)
        if match and f"case{match[1]}" in names:
            archive.extract(member, raw, filter="data")
for name in names:
    case = raw / "group2" / name.removeprefix("case")
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    us = nifti(next(case.glob(f"{case.name}?_us_tal.mnc")), folder / "fixed_US.nii.gz")
    nifti(case / f"{case.name}_mr_tal.mnc", folder / "moving_T1.nii.gz")
    reference = nib.load(folder / "fixed_US.nii.gz")
    nib.save(nib.Nifti1Image((us > 0).astype(np.uint8), reference.affine), folder / "fixed_mask.nii.gz")
    pairs = np.array([[float(v) for v in row] for row in ROW.findall((case / f"{case.name}_all.tag").read_text())]) * [-1, -1, 1, -1, -1, 1]
    np.savetxt(folder / "moving_landmarks.csv", pairs[:, :3], fmt="%.6f", delimiter=",")
    np.savetxt(folder / "fixed_landmarks.csv", pairs[:, 3:], fmt="%.6f", delimiter=",")
    print(folder.name, len(pairs), "landmarks", f"{np.linalg.norm(pairs[:, :3] - pairs[:, 3:], axis=1).mean():.2f} mm apart", flush=True)
