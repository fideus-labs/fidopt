"""FIRE: one folder a pair of fundus photographs, from the dataset's archive (FIRE.7z, 264 MB, sha256 4f164d89a572d88a
5f46bf7fe433813a21561163c83481d6e101573621f79700, from projects.ics.forth.gr/cvrl/fire/), unpacked by any 7z tool.

    python prepare.py FIRE OUT      FIRE is the unpacked folder: Images/, Ground Truth/, Masks/

Image 1 of a pair is the reference image (fixed), image 2 the test image (moving), as the dataset names them. Each is
written as delivered, its colour pixels decoded once from the JPEG (ITK's own libjpeg, SimpleITK 2.5.6), with a
spacing of 1: 72 of the 268 files carry a JPEG density of 72 dpi, which ITK reads as a pixel of 0.35 mm, the others
none, and the camera gives no pixel size, so every distance is in pixels. The mask of the camera's circular field of
view (Masks/mask.png) is each image's mask. The ten point pairs of a pair (Ground Truth/control_points_<pair>_1_2.txt:
x, y in the reference image, then x, y in the test image, in pixels) are split into one file per image.

The dataset forms its 134 pairs from 124 images (equal byte for byte): an image is often in several pairs, up to eight,
and 36 pairs are all the pairs of nine images of one eye. Pairs that share an image show the same eye, so one pair is
kept from each group of pairs linked by a shared image, the first in the order of sha256("2026:FIRE:<pair>"): 42
cases, each a different eye, none sharing an image with another.
"""
import hashlib
import shutil
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

source, out = Path(sys.argv[1]), Path(sys.argv[2])
pairs = sorted(p.name[len("control_points_"):-len("_1_2.txt")] for p in (source / "Ground Truth").glob("control_points_*_1_2.txt"))
image = {f"{p}_{i}": hashlib.sha256((source / "Images" / f"{p}_{i}.jpg").read_bytes()).hexdigest() for p in pairs for i in (1, 2)}

group = {}  # a pair's group: the pairs linked to it by shared images, merged pair by pair
for pair in pairs:
    linked = {pair} | {q for q in group if {image[f"{q}_1"], image[f"{q}_2"]} & {image[f"{pair}_1"], image[f"{pair}_2"]}}
    merged = set().union(*(group.get(q, {q}) for q in linked))
    for q in merged:
        group[q] = merged
order = lambda pair: hashlib.sha256(f"2026:FIRE:{pair}".encode()).hexdigest()
for pair in sorted({min(g, key=order) for g in group.values()}):
    folder = out / pair
    folder.mkdir(parents=True, exist_ok=True)
    for side, index in (("fixed", 1), ("moving", 2)):
        photo = sitk.ReadImage(str(source / "Images" / f"{pair}_{index}.jpg"))
        photo.SetSpacing((1.0, 1.0))
        sitk.WriteImage(photo, str(folder / f"{side}.nii.gz"), True)
    shutil.copyfile(source / "Masks" / "mask.png", folder / "mask.png")
    points = np.loadtxt(source / "Ground Truth" / f"control_points_{pair}_1_2.txt", ndmin=2)
    np.savetxt(folder / "fixed_points.txt", points[:, :2], fmt="%g")
    np.savetxt(folder / "moving_points.txt", points[:, 2:], fmt="%g")
    print(pair, flush=True)
