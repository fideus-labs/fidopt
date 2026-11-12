"""CREMI test volumes A+, B+ and C+: one folder a section, fixed and moving the same section; the build adds the known
warp.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

RAW is a folder for the cropped HDF5 volumes of https://cremi.org/data/; a volume not there is downloaded and checked
against its MD5. A case is <volume>_z<k>, volume Aplus, Bplus or Cplus (A+, B+, C+), k the section from 000; the pool
is the 125 sections of each volume.
volumes/raw gives 4 nm a pixel in the plane (attribute resolution, 40 x 4 x 4 nm): image.nii.gz keeps the 8-bit
section as stored, its spacing 4 nm. landmarks.csv holds 100 points, in pixels from index 0, at least 20 pixels inside
every border, drawn from the case's seed; the build moves the moving side's points through the warp.
Needs SimpleITK, numpy, h5py, and requests for a download.
"""
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import download_file

URL = "https://cremi.org/static/data/"
FILES = {"Aplus": ("sample_A+_20160601.hdf", "5b77b53d56333a261f80c7c3bc2168be"),
         "Bplus": ("sample_B+_20160601.hdf", "d4d53f207b00978c83e4d853b150b1d7"),
         "Cplus": ("sample_C+_20160601.hdf", "69c7677c952f847c550375e516166dfa")}


def section(source: Path, volume: str, index: int) -> np.ndarray:
    name, md5 = FILES[volume]
    with h5py.File(download_file(source / name, URL + name.replace("+", "%2B"), md5), "r") as file:
        raw = file["volumes/raw"]
        if raw.shape != (125, 1250, 1250) or raw.dtype != np.uint8 or list(raw.attrs["resolution"]) != [40, 4, 4]:
            raise ValueError(f"{name}: unexpected volume")
        return raw[index]


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        for volume in FILES:
            for index in range(125):
                (Path(sys.argv[2]) / f"{volume}_z{index:03d}").mkdir(parents=True, exist_ok=True)
        sys.exit()
    info = json.loads(Path(__file__).with_name("dataset.json").read_text())
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    for name in sys.argv[3:] or info["cases"] + info["development"]:
        volume, index = name.split("_z")
        image = sitk.GetImageFromArray(section(raw, volume, int(index)))
        image.SetSpacing((4.0, 4.0))
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        for side in ("fixed", "moving"):
            sitk.WriteImage(image, str(folder / f"{side}.nii.gz"), True)
        seed = int.from_bytes(hashlib.sha256(f"2026:CREMI:{name}:points".encode()).digest()[:8], "little")
        points = np.random.default_rng(seed).uniform(20, 1229, size=(100, 2))
        np.savetxt(folder / "landmarks.csv", points, delimiter=",", fmt="%.17g")
        print(name, flush=True)
