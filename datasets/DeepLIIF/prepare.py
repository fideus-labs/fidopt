"""DeepLIIF (Ghahremani et al., Nature Machine Intelligence 2022; Zenodo record 4751737, version 1): one folder a tile,
its Ki67 IHC (fixed, colour) and its DAPI (moving, grey), the two registered by the authors.

    python prepare.py SOURCE OUT [CASE ...]
    python prepare.py SOURCE --pool              the descriptor's cases, one a line

SOURCE is https://zenodo.org/api/records/4751737/files, from whose two archives (DeepLIIF_Testing_Set.zip and
DeepLIIF_Training_Set.zip) only the PNG of each case is read, by HTTP range requests; or a folder holding those PNGs.
Each PNG is checked against its size and sha256 in source_checksums.json. A CASE is a tile's name (Lung_26000_28000_1_0);
by default the descriptor's test and development cases (selection.json: one tile a parent region, the test tiles from
the provider's testing set, the development tiles from its training set).

A provider PNG is six panels of 512 x 512 side by side: IHC, hematoxylin, DAPI, LAP2beta, marker, segmentation. Panel 0
is written as fixed.png (RGB) and panel 2, whose three planes are equal, as moving.png (one plane). landmarks.csv: 100
pixels (x,y, from 0) drawn among those where DAPI is above its 60th percentile, 64 pixels or more from the border (the
known warp moves a point by at most 64 pixels along each axis, dataset.json "warp"), the same points on both images.

Needs numpy, Pillow, and requests for the URL.
"""
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

MARGIN, POINTS = 64, 100
here = Path(__file__).parent
info = json.loads((here / "dataset.json").read_text())
pins = {Path(row["file"]).stem: row for row in json.loads((here / "source_checksums.json").read_text())}
source = sys.argv[1]
if sys.argv[2] == "--pool":
    print("\n".join(info["cases"] + info["development"]))
    sys.exit()
archives = {}


def read(case: str) -> bytes:
    pin = pins[case]
    if Path(source).is_dir():
        data = (Path(source) / pin["file"]).read_bytes()
    else:
        name = pin["member"].split("/")[0] + ".zip"
        archives.setdefault(name, open_zip(f"{source}/{name}/content"))
        data = archives[name].read(pin["member"])
    assert len(data) == pin["bytes"] and hashlib.sha256(data).hexdigest() == pin["sha256"], f"{case}: not the pinned file"
    return data


for case in sys.argv[3:] or info["cases"] + info["development"]:
    panels = np.asarray(Image.open(io.BytesIO(read(case))).convert("RGB"))
    assert panels.shape == (512, 3072, 3) and panels.dtype == np.uint8, case
    ihc, dapi = panels[:, :512], panels[:, 1024:1536]
    assert (dapi == dapi[:, :, :1]).all(), f"{case}: the DAPI panel is not grey"
    dapi = dapi[:, :, 0]
    inside = dapi > max(1, np.percentile(dapi, 60))
    inside[:MARGIN] = inside[-MARGIN:] = inside[:, :MARGIN] = inside[:, -MARGIN:] = False
    rows = np.argwhere(inside)
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"2026:{case}".encode()).digest()[:8], "little"))
    folder = Path(sys.argv[2]) / case
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(ihc).save(folder / "fixed.png")
    Image.fromarray(dapi).save(folder / "moving.png")
    np.savetxt(folder / "landmarks.csv", rows[rng.choice(len(rows), POINTS, replace=False)][:, ::-1], fmt="%d", delimiter=",")
    print(case, flush=True)
