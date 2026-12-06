"""BUU-LSPINE: one folder a pair of lateral lumbar spine radiographs of two patients, from the Burapha University
Faculty of Informatics' 2,000-patient release ("dataset2024.zip", 4,023,726,207 bytes, on Google Drive, linked from
services.informatics.buu.ac.th/spine under its end-user licence agreement, no account).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

OUT receives one folder a pair. RAW stays empty: the archive is read by HTTP ranges, only the members asked for; its
size is checked against the one pinned and zipfile checks each member's CRC. It holds an AP and a lateral (LA)
radiograph of each of 2,000 patients, named <number>-<sex>-<age>Y<view>, view 0 for AP and 1 for LA, with a CSV of the
same name. Only the LA views are used: their CSV gives 11 vertebral edge lines (the upper and lower endplates of L1 to
L5, then the upper endplate of S1), each as the x and y of its anterior and posterior corners in pixels, and a class
(spondylolisthesis, LSTV), not used. The provider flipped every right-facing LA view to face left.

The 2,000 LA images, one a patient, are put in the order of sha256("2026:BUULSpine:<number>") and paired two by two in
that order, the first fixed: 1,000 pairs, named <fixed number>_<moving number>.

An image is the provider's JPEG, three equal 8-bit components a pixel, written as delivered with spacing 1 and the
unit the pixel: the release gives no pixel size (the JPEG's 150 dpi is no detector's). Its 22 corners are written one
a row, <side>_points.txt, in the CSV's order, each line's anterior corner first, the first pixel's centre at 0. A pair
stops with an error when a CSV does not hold 11 lines or a corner lies off its image. Needs SimpleITK, numpy and
requests.
"""
import csv
import hashlib
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

ARCHIVE = ("https://drive.usercontent.google.com/download?id=1qFdU420eLo6rSR0lyuWB9M3rfknXFhvm&export=download&confirm=t",
           4023726207)
FOLDER = "datasetลงหน้าเว็บ/LA/"  # the archive's folder, Thai for "dataset for the web page"

archive = open_zip(ARCHIVE[0])
if archive.fp.raw.size != ARCHIVE[1]:
    raise SystemExit("not the archive pinned")
lateral = {Path(n).stem[:4]: Path(n).stem for n in archive.namelist() if n.startswith(FOLDER) and n.endswith(".jpg")}
assert len(lateral) == 2000
order = sorted(lateral, key=lambda i: hashlib.sha256(f"2026:BUULSpine:{i}".encode()).hexdigest())
pairs = {f"{a}_{b}": (a, b) for a, b in zip(order[::2], order[1::2])}
if sys.argv[1] == "--pool":
    for name in pairs:
        (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    sys.exit()

out = Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for name in sys.argv[3:] or info["cases"] + info["development"]:
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    for side, number in zip(("fixed", "moving"), pairs[name]):
        stem = lateral[number]
        with tempfile.NamedTemporaryFile(suffix=".jpg", dir=folder) as raw:
            raw.write(archive.read(FOLDER + stem + ".jpg"))
            raw.flush()
            image = sitk.ReadImage(raw.name)
        image.SetSpacing((1.0, 1.0)), image.SetOrigin((0.0, 0.0))
        lines = [row for row in csv.reader(io.StringIO(archive.read(FOLDER + stem + ".csv").decode())) if row]
        if len(lines) != 11:
            raise SystemExit(f"{name}: {stem}.csv holds {len(lines)} lines, not 11")
        corners = np.array([[float(v) for v in row[:4]] for row in lines]).reshape(22, 2)
        if not ((corners >= 0) & (corners <= np.array(image.GetSize()) - 1)).all():
            raise SystemExit(f"{name}: a corner of {stem} lies off its image")
        sitk.WriteImage(image, str(folder / f"{side}.nii.gz"), True)
        np.savetxt(folder / f"{side}_points.txt", corners, fmt="%.17g")
    print(name, flush=True)
