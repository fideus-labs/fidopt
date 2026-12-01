"""Spine CT and ultrasound, two ex-vivo phantoms (zenodo.org/records/4813508, version 3, CC BY 4.0): one folder a
phantom, the CT and the acquired 3D ultrasound as delivered, and the landmark pairs that are scored.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The deposit is one Data.zip that holds a zip a dataset; only CaninePhantom.zip and Lamb.zip are read from it, by HTTP
range requests (45 and 93 MB), nothing to RAW. HumanSubjects.zip (CT with simulated ultrasound) is another task and is
not read: the pool is the two phantoms, CaninePhantom and Lamb. In each case folder of OUT:

- fixed.nii, moving.nii: the deposit's CT.nii (Hounsfield units) and US.nii, byte for byte, each on its own grid and in
  its own frame: the pose the provider delivers, nothing resampled. The two frames do not overlap; the task is the rigid
  CT to ultrasound registration from there.
- fixed_landmarks.csv, moving_landmarks.csv: the scored pairs, x,y,z in mm in ITK's LPS. Landmarks.tag gives 21 pairs
  in the RAS world coordinates of CT.nii and US.nii (the files it names; the deposit's *corrected.nii.gz have other
  origins and do not match them), so x and y change sign. A pair with a point outside its image is left out (Lamb 2, 7
  and 14, outside US.nii; no point is moved or clamped); the first six pairs left are the initialisation pairs of the
  first build and are not scored either; the rest are: 15 on the canine phantom, 12 on the lamb.

Needs SimpleITK, numpy and requests.
"""
import io
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip  # noqa: E402

DEPOSIT = "https://zenodo.org/api/records/4813508/files/Data.zip/content"  # version 3 of the record
SIZES = {"CaninePhantom.zip": 45456664, "Lamb.zip": 93277758}  # as in that version's Data.zip


def inside(image: sitk.Image, points: np.ndarray) -> np.ndarray:
    indices = np.array([image.TransformPhysicalPointToContinuousIndex(p.tolist()) for p in points])
    return np.all((indices >= -0.5) & (indices < np.array(image.GetSize()) - 0.5), axis=1)


def read(content: bytes, folder: Path, name: str) -> sitk.Image:
    (folder / name).write_bytes(content)
    return sitk.ReadImage(str(folder / name))


def prepare(deposit: zipfile.ZipFile, out: Path, name: str) -> None:
    assert deposit.getinfo(f"{name}.zip").file_size == SIZES[f"{name}.zip"], "the deposit changed"
    content = io.BytesIO()
    with deposit.open(f"{name}.zip") as member:  # read by the megabyte: one range request each, retried on its own
        shutil.copyfileobj(member, content, 1 << 20)
    files = zipfile.ZipFile(content)
    member = {Path(m).name: m for m in files.namelist()}
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    fixed, moving = read(files.read(member["CT.nii"]), folder, "fixed.nii"), read(files.read(member["US.nii"]), folder, "moving.nii")
    text = files.read(member["Landmarks.tag"]).decode().split("Points =", 1)[1]
    points = np.array([[float(v) for v in line.split()[:6]] for line in text.splitlines() if len(line.split()) >= 6])
    assert points.shape == (21, 6), name
    x, y = points[:, :3] * [-1, -1, 1], points[:, 3:] * [-1, -1, 1]  # RAS -> LPS
    valid = np.flatnonzero(inside(fixed, x) & inside(moving, y))
    scored = valid[6:]
    np.savetxt(folder / "fixed_landmarks.csv", x[scored], delimiter=",", fmt="%.17g")
    np.savetxt(folder / "moving_landmarks.csv", y[scored], delimiter=",", fmt="%.17g")
    print(name, json.dumps({"outside": (np.setdiff1d(np.arange(21), valid) + 1).tolist(), "initialisation": (valid[:6] + 1).tolist(),
                            "scored": (scored + 1).tolist(), "start_mm": round(float(np.linalg.norm(x[scored] - y[scored], axis=1).mean()), 1)}), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        for name in SIZES:
            (Path(sys.argv[2]) / name.removesuffix(".zip")).mkdir(parents=True, exist_ok=True)
        sys.exit()
    deposit = open_zip(DEPOSIT)
    info = json.loads(Path(__file__).with_name("dataset.json").read_text())
    for name in sys.argv[3:] or info["cases"] + info["development"]:
        prepare(deposit, Path(sys.argv[2]), name)
