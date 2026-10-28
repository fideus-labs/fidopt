"""ZephIR's worms: one folder a pair of volumes of one freely moving C. elegans, from the data of Ryu et al., PLOS
Computational Biology 2024 (Zenodo 10818810, CC BY 4.0).

    python prepare.py SOURCE OUT      SOURCE holds, under zephir/, the two recordings' folders with their data.h5,
                                      annotations.h5 and metadata.json: ZM9624_Ex(myo-20_mCherry) (the test pairs) and
                                      nguyen2017_AL_w1 (the development pairs; without it only the test pairs are written)

The record is one zip, "zephir supplementary data.zip" (14,869,755,504 bytes, md5 9ae1c3262f4fd89300a7a92e18b9b4fe),
at https://zenodo.org/api/records/10818810/files/zephir%20supplementary%20data.zip/content, read without an account.
Its members are deflated one by one, so the six files needed (138 MB for the first worm, 4.7 GB for the second) come
out alone: fetch.open_zip(URL).open(member) reads one by HTTP ranges.

A recording is data.h5/data, (time, channel, z, y, x) in 8 bits, and annotations.h5, one row a point: t_idx (the
volume), worldline_id (the neuron), provenance (who placed it) and x, y, z as fractions of the volume's sides, the
centre of voxel i at (i + 0.5) / n (ZephIR's own convention, zephir/utils/utils.py).

A case is two volumes of one worm whose every neuron carries a point: for ZM9624 the 25 volumes whose 178 points were
all placed or checked by people (a provenance other than NEIR, ZephIR's own results), for the Nguyen worm 20 of the 800
volumes that hold the 79 tracks of its authors' lab (LEIF), the first 20 in the seeded order. The volumes of a worm are
put in the order of sha256("2026:ZephIRWorm:<worm>:<volume>") and paired two by two in that order, the first fixed,
the second moving: no volume is in two cases (the 25th of ZM9624 is left out). An image is one channel of the volume,
as stored: the one that shows the neurons' nuclei and little else, channel 1 for ZM9624 (channel 0 also shows the
pharynx), channel 0 for the Nguyen worm (channel 1 is its faint calcium signal). The record gives no voxel size: the
spacing is 1 along x and y, so that distances are in pixels, and STEP along z, the distance between two planes in
pixels as the corpus estimated it on the images (the descriptor's notes say how). The points of a pair are the neurons
in one order, a row the neuron's number then x, y, z as voxel indices (from 0).
"""
import hashlib
import sys
from pathlib import Path

import h5py
import numpy as np
import SimpleITK as sitk

WORMS = {  # the recording's folder: the name in the cases, the channel, STEP, who placed the points, volumes kept
    "ZM9624_Ex(myo-20_mCherry)": ("ZM9624", 1, 3.6, lambda tags: ~np.isin(tags, [b"NEIR", b"ZEIR"]), None),
    "nguyen2017_AL_w1": ("Nguyen", 0, 4.5, lambda tags: tags == b"LEIF", 20),
}

source, out = Path(sys.argv[1]) / "zephir", Path(sys.argv[2])
for folder, (worm, channel, step, placed, kept) in WORMS.items():
    if not (source / folder / "data.h5").exists():
        continue
    with h5py.File(source / folder / "annotations.h5", "r") as file:
        rows = {key: file[key][()] for key in ("t_idx", "worldline_id", "provenance", "x", "y", "z")}
    keep = placed(rows["provenance"])
    neurons = np.unique(rows["worldline_id"])
    full = [int(t) for t in np.unique(rows["t_idx"]) if len(set(rows["worldline_id"][keep & (rows["t_idx"] == t)])) == len(neurons)]
    order = sorted(full, key=lambda t: hashlib.sha256(f"2026:ZephIRWorm:{worm}:{t}".encode()).hexdigest())[:kept]
    with h5py.File(source / folder / "data.h5", "r") as file:
        data = file["data"]
        shape = np.array(data.shape[:1:-1])  # x, y, z
        for volumes in zip(order[::2], order[1::2]):
            case = out / "{}_t{:04d}_t{:04d}".format(worm, *volumes)
            case.mkdir(parents=True, exist_ok=True)
            for side, t in zip(("fixed", "moving"), volumes):
                image = sitk.GetImageFromArray(data[t, channel])
                image.SetSpacing((1.0, 1.0, step))
                sitk.WriteImage(image, str(case / f"{side}.nii.gz"), True)
                here = keep & (rows["t_idx"] == t)
                at = dict(zip(rows["worldline_id"][here].tolist(),  # a neuron entered twice keeps its last row, as ZephIR reads it
                              np.c_[rows["x"][here], rows["y"][here], rows["z"][here]].astype(float) * shape - 0.5))
                (case / f"{side}_neurons.csv").write_text("neuron,x,y,z\n" + "".join(
                    f"{n},{','.join(f'{v:.6f}' for v in at[n])}\n" for n in neurons.tolist()))
            print(case.name, len(neurons), "points", flush=True)
