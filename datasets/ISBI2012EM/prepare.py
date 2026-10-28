"""ISBI 2012 EM stacks: one folder a section, fixed and moving the same section; the build adds the known warp.

    python prepare.py SOURCE OUT [CASE ...]

SOURCE is ISBI-2012-challenge.zip, local or at https://downloads.imagej.net/ISBI-2012-challenge.zip (ETag
"1e0765b-5f426cb2eb9e5", 31,487,579 bytes), read by HTTP ranges; every member read is checked against its sha256.
A case is test_z<k> (test-volume.tif) or train_z<k> (train-volume.tif), k the section from 000. The TIFF headers give
4 nm a pixel (ImageJ, 0.25 pixel a nm): image.nii.gz keeps the 8-bit section as stored, its spacing 4 nm.
landmarks.csv holds 100 points, in pixels from index 0, at least 20 pixels inside every border, drawn from the case's
seed; the build moves the moving side's points through the warp. The labels are not read.
Needs SimpleITK and numpy, and requests for the URL.
"""
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

SHA256 = {"test-volume.tif": "83650e9c2e8f44a4bd8add0d502a765c552aebba237e3ee5c5ba25064236e9b2",
          "train-volume.tif": "c42268d985d224aafa2de75a3f071088ba05eb557ee16425b75cdb5aa5ead2c2"}


def stack(archive, member: str) -> np.ndarray:
    data = archive.read(member)
    if hashlib.sha256(data).hexdigest() != SHA256[member]:
        raise ValueError(f"{member}: not the file pinned")
    with tempfile.NamedTemporaryFile(suffix=".tif") as file:  # ITK reads a TIFF from a file
        file.write(data)
        file.flush()
        array = sitk.GetArrayFromImage(sitk.ReadImage(file.name))
    if array.shape != (30, 512, 512) or array.dtype != np.uint8:
        raise ValueError(f"{member}: unexpected stack {array.shape} {array.dtype}")
    return array


if __name__ == "__main__":
    info = json.loads(Path(__file__).with_name("dataset.json").read_text())
    source, out = sys.argv[1], Path(sys.argv[2])
    names = sys.argv[3:] or info["cases"] + info["development"]
    with open_zip(source) as archive:
        stacks = {split: stack(archive, f"{split}-volume.tif") for split in {name.split("_z")[0] for name in names}}
    for name in names:
        split, index = name.split("_z")
        section = sitk.GetImageFromArray(stacks[split][int(index)])
        section.SetSpacing((4.0, 4.0))
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        for side in ("fixed", "moving"):
            sitk.WriteImage(section, str(folder / f"{side}.nii.gz"), True)
        seed = int.from_bytes(hashlib.sha256(f"2026:ISBI2012EM:{name}:points".encode()).digest()[:8], "little")
        points = np.random.default_rng(seed).uniform(20, 491, size=(100, 2))
        np.savetxt(folder / "landmarks.csv", points, delimiter=",", fmt="%.17g")
        print(name, flush=True)
