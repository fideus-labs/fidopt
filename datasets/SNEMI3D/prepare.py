"""SNEMI3D: one folder a section of the challenge's two electron microscopy stacks (snemi.zip of
zenodo.org/records/7142003, 194,608,530 bytes, CC BY 4.0), the section as both images: the corpus builder adds the
known deformation.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A case is a section, <stack>_z<index> (test_z005: section 5 of the test stack); the pool is the 200 sections of the
two stacks, 100 each. The stack a case needs, image/<stack>-input.tif of the zip (105 MB), is read from it by HTTP
ranges into RAW/<stack>-input.tif unless RAW holds it, and checked against its sha256 (source_checksums.json). Each
case folder gets fixed.nii.gz and moving.nii.gz, the section as delivered, and landmarks.csv, 100 points seeded by the
case's name. Needs SimpleITK, numpy and requests.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL = "https://zenodo.org/api/records/7142003/files/snemi.zip/content"
SIZE = 194608530
HERE = Path(__file__).parent
SOURCES = {row["file"].split("-")[0]: row for row in json.loads((HERE / "source_checksums.json").read_text())}
POOL = [f"{stack}_z{i:03}" for stack in ("test", "train") for i in range(100)]


def sections(raw: Path, stack: str) -> np.ndarray:
    row = SOURCES[stack]
    path = raw / row["file"]
    if not path.exists():
        archive = open_zip(URL)
        if archive.fp.raw.size != SIZE:
            raise SystemExit("snemi.zip is not the archive pinned")
        raw.mkdir(parents=True, exist_ok=True)
        with archive.open(row["archive_member"]) as source, open(raw / (row["file"] + ".part"), "wb") as target:
            shutil.copyfileobj(source, target, 1 << 24)
        (raw / (row["file"] + ".part")).rename(path)
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != row["sha256"]:
            raise ValueError("Source checksum mismatch")
    a = sitk.GetArrayFromImage(sitk.ReadImage(str(path)))
    if a.shape != (100, 1024, 1024) or a.dtype != np.uint8:
        raise ValueError("Unexpected source stack")
    return a


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        for name in POOL:
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
        sys.exit()
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    info = json.loads((HERE / "dataset.json").read_text())
    arrays = {}
    for name in sys.argv[3:] or info["cases"] + info["development"]:
        if name not in POOL:
            raise ValueError("Unknown selected section")
        split, index = name.split("_z")
        if split not in arrays:
            arrays[split] = sections(raw, split)
        im = sitk.GetImageFromArray(arrays[split][int(index)])
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        for side in ["fixed", "moving"]:
            sitk.WriteImage(im, str(folder / f"{side}.nii.gz"), True)
        seed = int.from_bytes(hashlib.sha256(f"2026:SNEMI3D:{name}:points".encode()).digest()[:8], "little")
        points = np.random.default_rng(seed).uniform(20, 1003, size=(100, 2))
        np.savetxt(folder / "landmarks.csv", points, delimiter=",", fmt="%.17g")
        print(name, flush=True)
