"""FIRE: one folder a pair of fundus photographs, from the dataset's archive (FIRE.7z, 264 MB, sha256 4f164d89a572d88a
5f46bf7fe433813a21561163c83481d6e101573621f79700, from projects.ics.forth.gr/cvrl/fire/).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The archive is downloaded whole to RAW/FIRE.7z when it is not there, checked against its sha256, and unpacked into RAW
(Images/, Ground Truth/, Masks/). The pool is CASES, the 42 pairs the rule below picks, checked against the archive
when it is read. Needs py7zr (pip install py7zr), SimpleITK, numpy and requests.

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
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session

URL = "https://projects.ics.forth.gr/cvrl/fire/FIRE.7z"
SHA256 = "4f164d89a572d88a5f46bf7fe433813a21561163c83481d6e101573621f79700"
CASES = ["A01", "A02", "A09", "A12", "A14", "P03", "P05", "P07", "P11", "P16", "P19", "P20", "P22", "P23", "P24", "P25",
         "P27", "P28", "P29", "P31", "P32", "P33", "P34", "P35", "P36", "P38", "P39", "P46", "P49", "S01", "S04", "S19",
         "S45", "S46", "S49", "S53", "S54", "S57", "S59", "S61", "S64", "S67"]

if sys.argv[1] == "--pool":
    for pair in CASES:
        (Path(sys.argv[2]) / pair).mkdir(parents=True, exist_ok=True)
    sys.exit()

import numpy as np
import py7zr
import SimpleITK as sitk

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
if not any(raw.glob("**/Ground Truth")):
    archive = raw / "FIRE.7z"
    if not archive.exists():
        raw.mkdir(parents=True, exist_ok=True)
        with _session().get(URL, stream=True, timeout=600) as reply, open(raw / "FIRE.7z.part", "wb") as part:
            reply.raise_for_status()
            part.writelines(reply.iter_content(1 << 22))
        (raw / "FIRE.7z.part").replace(archive)
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise SystemExit(f"{archive}: not the archive pinned")
    with py7zr.SevenZipFile(archive) as files:
        files.extractall(raw)
source = next(raw.glob("**/Ground Truth")).parent
pairs = sorted(p.name[len("control_points_"):-len("_1_2.txt")] for p in (source / "Ground Truth").glob("control_points_*_1_2.txt"))
image = {f"{p}_{i}": hashlib.sha256((source / "Images" / f"{p}_{i}.jpg").read_bytes()).hexdigest() for p in pairs for i in (1, 2)}

group = {}  # a pair's group: the pairs linked to it by shared images, merged pair by pair
for pair in pairs:
    linked = {pair} | {q for q in group if {image[f"{q}_1"], image[f"{q}_2"]} & {image[f"{pair}_1"], image[f"{pair}_2"]}}
    merged = set().union(*(group.get(q, {q}) for q in linked))
    for q in merged:
        group[q] = merged
order = lambda pair: hashlib.sha256(f"2026:FIRE:{pair}".encode()).hexdigest()
assert sorted({min(g, key=order) for g in group.values()}) == CASES, "the archive no longer gives CASES"
info = json.loads((Path(__file__).resolve().parent / "dataset.json").read_text())
for pair in sys.argv[3:] or info["cases"] + info["development"]:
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
