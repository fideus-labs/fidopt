"""Lucchi++, the EPFL hippocampus FIB-SEM sub-volumes with their mitochondria re-annotated: one folder a block.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

RAW is a folder for the four HDF5 files of Lucchi++ in Hugging Face pytc/tutorial (folder lucchi++, revision
3798f68d1688f44008a792e32b98f3d649385b81); a file not there is downloaded and checked against its MD5. Each sub-volume
(165 x 768 x 1024 voxels of 5 nm) is cut into eight blocks, halves along each axis; a case is
<test|train>_z<k>_y<j>_x<i>, the block's first voxel, and the pool is the 16 blocks of the test and training volumes. image.nii.gz is the 8-bit image as stored, spacing 5 nm,
origin the block's offset in nm; labels.nii.gz the mitochondria mask (0 or 1) as stored. Nothing is resampled.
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

URL = "https://huggingface.co/datasets/pytc/tutorial/resolve/3798f68d1688f44008a792e32b98f3d649385b81/lucchi%2B%2B/"
MD5 = {"test_im.h5": "0ddf670384306505425d364f28eaa9ed", "test_mito.h5": "e10c00bb62fb030b92b0e7fa2f490dbd",
       "train_im.h5": "04d22af390fcbe1692817c0018329840", "train_mito.h5": "e21f3b820d9cadb4b52826ce51834e1b"}
EDGES = {"z": (0, 82, 165), "y": (0, 384, 768), "x": (0, 512, 1024)}


def blocks(split: str) -> list[str]:
    return [f"{split}_z{z:03}_y{y:03}_x{x:04}" for z in EDGES["z"][:2] for y in EDGES["y"][:2] for x in EDGES["x"][:2]]


def read(source: Path, name: str, cut) -> np.ndarray:
    with h5py.File(download_file(source / name, URL + name, MD5[name]), "r") as file:
        if file["main"].shape != (165, 768, 1024) or file["main"].dtype != np.uint8:
            raise ValueError(f"{name}: unexpected volume")
        return file["main"][cut]


def image(array: np.ndarray, start: list[int]) -> sitk.Image:
    out = sitk.GetImageFromArray(array)
    out.SetSpacing((5.0, 5.0, 5.0))
    out.SetOrigin([5.0 * s for s in start[::-1]])
    return out


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        for name in blocks("test") + blocks("train"):
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
        sys.exit()
    info = json.loads(Path(__file__).with_name("dataset.json").read_text())
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    for name in sys.argv[3:] or info["cases"] + info["development"]:
        split, *starts = name.split("_")
        if name not in blocks(split):
            raise ValueError(f"Unknown block: {name}")
        start = [int(s[1:]) for s in starts]
        cut = tuple(slice(s, EDGES[a][EDGES[a].index(s) + 1]) for a, s in zip("zyx", start))
        grey, mito = read(source, f"{split}_im.h5", cut), read(source, f"{split}_mito.h5", cut)
        if not set(np.unique(mito)) <= {0, 1}:
            raise ValueError(f"{name}: the mask is not binary")
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(image(grey, start), str(folder / "image.nii.gz"), True)
        sitk.WriteImage(image(mito, start), str(folder / "labels.nii.gz"), True)
        print(name, grey.shape, int(mito.sum()), "mitochondria voxels", flush=True)
