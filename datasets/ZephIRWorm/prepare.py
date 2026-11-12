"""ZephIR's worms: one folder a pair of volumes of one freely moving C. elegans, from the data of Ryu et al., PLOS
Computational Biology 2024 (Zenodo 10818810, CC BY 4.0).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The record is one zip, "zephir supplementary data.zip" (14,869,755,504 bytes, md5 9ae1c3262f4fd89300a7a92e18b9b4fe),
at https://zenodo.org/api/records/10818810/files/zephir%20supplementary%20data.zip/content, read without an account.
Its members are deflated one by one, so a file comes out alone, read by HTTP ranges, zipfile checking its CRC-32. For
the pairs asked for, a recording's data.h5 and annotations.h5 are written whole to RAW/<recording>/ when not there:
ZM9624_Ex(myo-20_mCherry), the test pairs' worm, 144 MB, and nguyen2017_AL_w1, the development pairs', 4.7 GB (HDF5
reads by seeking, which a deflated member does not allow). --pool reads the two annotations.h5 alone, in memory.

A recording is data.h5/data, (time, channel, z, y, x) in 8 bits, and annotations.h5, one row a point: t_idx (the
volume), worldline_id (the neuron), provenance (who placed it) and x, y, z as fractions of the volume's sides, the
centre of voxel i at (i + 0.5) / n (ZephIR's own convention, zephir/utils/utils.py).

A case is two volumes of one worm whose every neuron carries a point: for ZM9624 the 25 volumes whose 178 points were
all placed or checked by people (a provenance other than NEIR, ZephIR's own results), for the Nguyen worm the 800 volumes
that hold the 79 tracks of its authors' lab (LEIF). The volumes of a worm are put in the order of
sha256("2026:ZephIRWorm:<worm>:<volume>") and paired two by two in that order, the first fixed, the second moving: no
volume is in two cases (the 25th of ZM9624 is left out). The pool is every pair of both worms; the development pairs are
the Nguyen worm's first 10. An image is one channel of the volume, as stored: the one that shows the neurons' nuclei and
little else, channel 1 for ZM9624 (channel 0 also shows the pharynx), channel 0 for the Nguyen worm (channel 1 is its
faint calcium signal). The record gives no voxel size: the spacing is 1 along x and y, so that distances are in pixels,
and STEP along z, the distance between two planes in pixels as the corpus estimated it on the images (the descriptor's
notes say how). The points of a pair are the neurons in one order, a row the neuron's number then x, y, z as voxel
indices (from 0).
"""
import hashlib
import io
import json
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL = "https://zenodo.org/api/records/10818810/files/zephir%20supplementary%20data.zip/content"
SIZE = 14869755504
WORMS = {  # the recording's folder: the name in the cases, the channel, STEP, who placed the points
    "ZM9624_Ex(myo-20_mCherry)": ("ZM9624", 1, 3.6, lambda tags: ~np.isin(tags, [b"NEIR", b"ZEIR"])),
    "nguyen2017_AL_w1": ("Nguyen", 0, 4.5, lambda tags: tags == b"LEIF"),
}

archive = open_zip(URL)
if archive.fp.raw.size != SIZE:
    raise SystemExit("zephir supplementary data.zip is not the archive pinned")


def fetch(raw: Path, folder: str, name: str) -> Path:
    """RAW/<folder>/<name>, the member written whole once (zipfile checks its CRC-32)."""
    path = raw / folder / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(name + ".part")
        with archive.open(f"zephir/{folder}/{name}") as source, open(part, "wb") as target:
            shutil.copyfileobj(source, target, 1 << 24)
        part.rename(path)
    return path


def pairs(annotations, worm: str, placed) -> tuple[dict, dict, np.ndarray, np.ndarray]:
    """The worm's pairs {case: (fixed volume, moving volume)}, its annotation rows, the rows its people placed, and its
    neurons."""
    with h5py.File(annotations, "r") as file:
        rows = {key: file[key][()] for key in ("t_idx", "worldline_id", "provenance", "x", "y", "z")}
    keep = placed(rows["provenance"])
    neurons = np.unique(rows["worldline_id"])
    full = [int(t) for t in np.unique(rows["t_idx"]) if len(set(rows["worldline_id"][keep & (rows["t_idx"] == t)])) == len(neurons)]
    order = sorted(full, key=lambda t: hashlib.sha256(f"2026:ZephIRWorm:{worm}:{t}".encode()).hexdigest())
    return {"{}_t{:04d}_t{:04d}".format(worm, *v): v for v in zip(order[::2], order[1::2])}, rows, keep, neurons


if sys.argv[1] == "--pool":
    for folder, (worm, _, _, placed) in WORMS.items():
        for case in pairs(io.BytesIO(archive.read(f"zephir/{folder}/annotations.h5")), worm, placed)[0]:
            (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
names, done = sys.argv[3:] or info["cases"] + info["development"], set()
for folder, (worm, channel, step, placed) in WORMS.items():
    if not any(name.startswith(f"{worm}_") for name in names):
        continue
    cases, rows, keep, neurons = pairs(fetch(raw, folder, "annotations.h5"), worm, placed)
    with h5py.File(fetch(raw, folder, "data.h5"), "r") as file:
        data = file["data"]
        shape = np.array(data.shape[:1:-1])  # x, y, z
        for name in [name for name in names if name in cases]:
            case = out / name
            case.mkdir(parents=True, exist_ok=True)
            for side, t in zip(("fixed", "moving"), cases[name]):
                image = sitk.GetImageFromArray(data[t, channel])
                image.SetSpacing((1.0, 1.0, step))
                sitk.WriteImage(image, str(case / f"{side}.nii.gz"), True)
                here = keep & (rows["t_idx"] == t)
                at = dict(zip(rows["worldline_id"][here].tolist(),  # a neuron entered twice keeps its last row, as ZephIR reads it
                              np.c_[rows["x"][here], rows["y"][here], rows["z"][here]].astype(float) * shape - 0.5))
                (case / f"{side}_neurons.csv").write_text("neuron,x,y,z\n" + "".join(
                    f"{n},{','.join(f'{v:.6f}' for v in at[n])}\n" for n in neurons.tolist()))
            print(case.name, len(neurons), "points", flush=True)
            done.add(name)
if set(names) - done:
    raise SystemExit(f"not pairs of the pool (--pool): {' '.join(sorted(set(names) - done))}")
