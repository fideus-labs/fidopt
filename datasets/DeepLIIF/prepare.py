"""DeepLIIF (Ghahremani et al., Nature Machine Intelligence 2022; Zenodo record 4751737, version 1): one folder a tile,
its Ki67 IHC (fixed, colour) and its DAPI (moving, grey), the two registered by the authors.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The tiles are read from the record's three archives of DeepLIIF, DeepLIIF_Testing_Set.zip, DeepLIIF_Training_Set.zip
and DeepLIIF_Validation_Set.zip (https://zenodo.org/api/records/4751737/files/<archive>/content, each pinned by its
size), only the PNG of each case, by HTTP range requests, nothing to RAW. zipfile checks each PNG against its CRC-32,
and a PNG of the descriptor's cases is checked against its size and sha256 in source_checksums.json too. A CASE is a
tile's name (Lung_26000_28000_1_0); the pool is the 1,264 tiles of the three archives. By default the descriptor's
test and development cases (selection.json: one tile a parent region, the test tiles from the provider's testing set,
the development tiles from its training set).

A provider PNG is six panels of 512 x 512 side by side: IHC, hematoxylin, DAPI, LAP2beta, marker, segmentation. Panel 0
is written as fixed.png (RGB) and panel 2, whose three planes are equal, as moving.png (one plane). landmarks.csv: 100
pixels (x,y, from 0) drawn among those where DAPI is above its 60th percentile, 64 pixels or more from the border (the
known warp moves a point by at most 64 pixels along each axis, dataset.json "warp"), the same points on both images.

Needs numpy, Pillow and requests.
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

URL = "https://zenodo.org/api/records/4751737/files/{}.zip/content"
SIZE = {"DeepLIIF_Testing_Set": 1011233522, "DeepLIIF_Training_Set": 1013956248, "DeepLIIF_Validation_Set": 161416136}
MARGIN, POINTS = 64, 100
here = Path(__file__).parent
info = json.loads((here / "dataset.json").read_text())
pins = {Path(row["file"]).stem: row for row in json.loads((here / "source_checksums.json").read_text())}
members = {}  # tile: (its archive, its member)
for name, size in SIZE.items():
    archive = open_zip(URL.format(name))
    if archive.fp.raw.size != size:
        raise SystemExit(f"{name}.zip is not the archive pinned")
    members.update((Path(m).stem, (archive, m)) for m in archive.namelist() if m.endswith(".png"))
if sys.argv[1] == "--pool":
    for case in members:
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()


def read(case: str) -> bytes:
    archive, member = members[case]
    data, pin = archive.read(member), pins.get(case)
    assert not pin or (pin["member"] == member and len(data) == pin["bytes"] and hashlib.sha256(data).hexdigest() == pin["sha256"]), \
        f"{case}: not the pinned file"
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
