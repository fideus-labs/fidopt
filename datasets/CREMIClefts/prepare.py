"""CREMI training volumes A, B and C: one folder a block, the synaptic clefts its labels.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

RAW is a folder for the cropped HDF5 volumes of https://cremi.org/data/; a volume not there is downloaded and checked
against its MD5. Each volume (125 x 1250 x 1250 voxels of 40 x 4 x 4 nm) is cut into eight blocks, halves along each
axis; a case is <volume>_z<k>_y<j>_x<i>, the block's first voxel, and the pool is the 24 blocks. image.nii.gz is
volumes/raw as stored, 8-bit, spacing 4 x 4 x 40 nm, origin the block's offset in nm. labels.nii.gz is
volumes/labels/clefts made semantic: every cleft id becomes 1, the background (the largest uint64) 0. Nothing is
resampled.
Needs SimpleITK, numpy, h5py, and requests for a download.
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import download_file

URL = "https://cremi.org/static/data/"
FILES = {"A": ("sample_A_20160501.hdf", "6fc1a45835b57e44afac3d6217c609d8"),
         "B": ("sample_B_20160501.hdf", "16397ec1f7e0ba324b506303b0dc5034"),
         "C": ("sample_C_20160501.hdf", "2b5ea85255330640d43b1784283b712d")}
EDGES = {"z": (0, 62, 125), "y": (0, 625, 1250), "x": (0, 625, 1250)}


def blocks() -> list[str]:
    return [f"{v}_z{z:03}_y{y:04}_x{x:04}" for v in FILES for z in EDGES["z"][:2] for y in EDGES["y"][:2] for x in EDGES["x"][:2]]


def image(array: np.ndarray, offset: list[int]) -> sitk.Image:
    out = sitk.GetImageFromArray(array)
    out.SetSpacing((4.0, 4.0, 40.0))
    out.SetOrigin((offset[2] * 4.0, offset[1] * 4.0, offset[0] * 40.0))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        for name in blocks():
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
        sys.exit()
    info = json.loads(Path(__file__).with_name("dataset.json").read_text())
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    for name in sys.argv[3:] or info["cases"] + info["development"]:
        if name not in blocks():
            raise ValueError(f"Unknown block: {name}")
        volume, *starts = name.split("_")
        start = [int(s[1:]) for s in starts]
        cut = tuple(slice(s, EDGES[a][EDGES[a].index(s) + 1]) for a, s in zip("zyx", start))
        file_name, md5 = FILES[volume]
        with h5py.File(download_file(source / file_name, URL + file_name, md5), "r") as file:
            raw, clefts = file["volumes/raw"], file["volumes/labels/clefts"]
            if raw.shape != clefts.shape or raw.shape != (125, 1250, 1250) or list(raw.attrs["resolution"]) != [40, 4, 4]:
                raise ValueError(f"{file_name}: unexpected volume")
            grey, labels = raw[cut], clefts[cut] != np.iinfo(np.uint64).max
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(image(grey, start), str(folder / "image.nii.gz"), True)
        sitk.WriteImage(image(labels.astype(np.uint8), start), str(folder / "labels.nii.gz"), True)
        print(name, grey.shape, int(labels.sum()), "cleft voxels", flush=True)
