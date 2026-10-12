"""MSU-PID: one folder an Arabidopsis plant, from the database's archive (MVA15-MSU-PID.zip, 318 MB, linked from
cvlab.cse.msu.edu/multi-modality-imagery-database-msu-pid.html).

    python prepare.py ARCHIVE OUT [PLANT ...]

ARCHIVE is the zip or its URL (https://www.cse.msu.edu/computervision/MVA15-MSU-PID.zip), from which remotezip reads
only the six files a plant needs; PLANT is a plant's number, 1 to 16 (all by default). Uses numpy and Pillow, and
remotezip for the URL.

A case is one plant, named plant_<n> as the database names its folders. Its chlorophyll fluorescence image (_fmp) at
9 am on day 7 is the fixed image, the one at 9 am on day 9, the last day, the moving one: both copied as they are (8-bit
grey PNG, no pixel size). Their leaf label maps (_label_fmp.png, a palette PNG whose index is the leaf's number, which
a leaf keeps over the days, 0 the background) are written as grey PNGs of those numbers (fixed_labels.png,
moving_labels.png), since ITK reads a palette PNG as its colours. The leaf tips (_tips_fmp.txt: a row a leaf, its
number, the outer tip x y, then the inner tip x y, in MATLAB's pixel coordinates from 1; nan for a leaf not visible)
give a landmark pair for each tip of each leaf both files hold, matched by the leaf's number, leaf by leaf in the
order of the numbers, the outer tip first (fixed_tips.txt, moving_tips.txt: x y a row). Nothing else is changed and
no plant is dropped. The five bean plants of the database are not used.
"""
import sys
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

FRAMES = {"fixed": "day_7_hour_9", "moving": "day_9_hour_9"}


def tips(text: str) -> dict[int, list[float]]:
    """{leaf number: [outer x, outer y, inner x, inner y]} of the leaves the file gives both tips of."""
    rows = [line.split() for line in text.splitlines()]
    return {int(float(r[0])): [float(v) for v in r[1:]] for r in rows if len(r) == 5 and "nan" not in " ".join(r).lower()}


source, out = sys.argv[1], Path(sys.argv[2])
if source.startswith("http"):
    from remotezip import RemoteZip
    archive = RemoteZip(source)
else:
    archive = zipfile.ZipFile(source)
for plant in sys.argv[3:] or [str(n) for n in range(1, 17)]:
    folder, files = out / f"plant_{plant}", f"Release/Dataset/{{}}/Arabidopsis/plant_{plant}/plant_{plant}"
    folder.mkdir(parents=True, exist_ok=True)
    points = {}
    for side, frame in FRAMES.items():
        (folder / f"{side}_fmp.png").write_bytes(archive.read(f"{files.format('Images')}_{frame}_fmp.png"))
        labels = Image.open(BytesIO(archive.read(f"{files.format('Labels')}_{frame}_label_fmp.png")))
        assert labels.mode == "P", f"plant_{plant} {frame}: a palette PNG is expected, got {labels.mode}"
        Image.fromarray(np.array(labels)).save(folder / f"{side}_labels.png")
        points[side] = tips(archive.read(f"{files.format('Labels')}_{frame}_tips_fmp.txt").decode())
    both = sorted(points["fixed"].keys() & points["moving"].keys())
    for side, leaves in points.items():
        np.savetxt(folder / f"{side}_tips.txt", np.array([leaves[k] for k in both]).reshape(-1, 2), fmt="%.6f")
    print(f"plant_{plant}: tips of leaves {both} on both frames", flush=True)
