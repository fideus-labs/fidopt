"""RESECT: one folder a patient, from the dataset's NIfTI files (doi.org/10.11582/2017.00004).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The files come from the archive's public copy (ns9999k.webs.sigma2.no/10.11582_2017.00004, RESECT/NIFTI, no account),
three a patient, into RAW under the archive's paths (RAW/Case1/US/Case1-US-before.nii.gz, ...), each checked against the
MD5 the archive publishes beside it. A case is a patient, case01 for Case1; the pool is the 22 patients with landmarks
before resection (Case11 has no ultrasound before resection).

The pair is the intra-operative ultrasound before resection (fixed) and the pre-operative FLAIR MR (moving), in the
frame of the navigation system, with the experts' landmark pairs. The landmark files give, for each pair, the point
in the MR then the point in the ultrasound, in the world frame of MINC (x to the right, y to the front): the first
two coordinates are negated to give them in LPS. The ultrasound's mask is where the sweep recorded something.
Needs SimpleITK, numpy and requests.
"""
import json
import re
import shutil
import sys
import urllib.request
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import download_file

URL = "https://ns9999k.webs.sigma2.no/10.11582_2017.00004/RESECT/NIFTI/"
PATIENTS = [1, 2, 3, 4, 5, 6, 7, 8, 12, 13, 14, 15, 16, 17, 18, 19, 21, 23, 24, 25, 26, 27]
ROW = re.compile(r"^\s*" + r"\s+".join([r"(-?[\d.]+)"] * 6), re.M)


def fetched(raw: Path, relative: str) -> Path:
    """RAW/<relative>, the archive's file, checked against the MD5 published beside it."""
    with urllib.request.urlopen(URL + relative + ".md5", timeout=600) as reply:
        md5 = reply.read().split()[0].decode()
    return download_file(raw / relative, URL + relative, md5)


if sys.argv[1] == "--pool":
    for n in PATIENTS:
        (Path(sys.argv[2]) / f"case{n:02d}").mkdir(parents=True, exist_ok=True)
    sys.exit()

source, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
for name in sys.argv[3:] or info["cases"] + info["development"]:
    n = int(name[4:])
    if name != f"case{n:02d}" or n not in PATIENTS:
        raise SystemExit(f"{name}: not a case of the pool (--pool)")
    case = f"Case{n}"
    points = fetched(source, f"{case}/Landmarks/{case}-MRI-beforeUS.tag")
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(fetched(source, f"{case}/US/{case}-US-before.nii.gz"), folder / "fixed_US.nii.gz")
    shutil.copyfile(fetched(source, f"{case}/MRI/{case}-FLAIR.nii.gz"), folder / "moving_FLAIR.nii.gz")
    sitk.WriteImage(sitk.Cast(sitk.ReadImage(str(folder / "fixed_US.nii.gz")) > 0, sitk.sitkUInt8), str(folder / "fixed_mask.nii.gz"), True)
    pairs = np.array([[float(v) for v in row] for row in ROW.findall(points.read_text())]) * [-1, -1, 1, -1, -1, 1]
    np.savetxt(folder / "moving_landmarks.csv", pairs[:, :3], fmt="%.6f", delimiter=",")
    np.savetxt(folder / "fixed_landmarks.csv", pairs[:, 3:], fmt="%.6f", delimiter=",")
    print(folder.name, len(pairs), "landmarks", f"{np.linalg.norm(pairs[:, :3] - pairs[:, 3:], axis=1).mean():.2f} mm apart", flush=True)
