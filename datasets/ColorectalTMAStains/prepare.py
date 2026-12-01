"""Colorectal_Cancer_IHC_CISH_HE_Epithelium_Segmentation (doi.org/10.18710/DIGQGQ, DataverseNO, version 1.0, CC0):
one folder a cancer core, its H&E section (fixed) and its CD44 section (moving), each with its epithelium mask.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The deposit holds one zip a stain (HE.zip, CD44.zip, 16 to 19 GB): <stain>/Cancer/<stain>_<core>.jpg, a whole TMA core
scanned at 40x (about 8,000 to 10,000 pixels a side), and <stain>_<core>.png, its binary epithelium mask (the H&E
names have a double underscore). Only the four members of a core are read, by HTTP range requests, and checked against
source_checksums.json for the cores built so far; nothing is written to RAW. The images are written as decoded, RGB,
with no pixel size (the JPEG gives none); the masks as 0/1.

Only the cores whose two sections show the same tissue are cases, one a patient: the pool is the 34 of screen.json, and
screen.py says how they were chosen.

Needs SimpleITK, numpy, Pillow and requests.
"""
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

Image.MAX_IMAGE_PIXELS = None
ZIPS = {"HE": "https://dataverse.no/api/access/datafile/233917", "CD44": "https://dataverse.no/api/access/datafile/233913"}
SEP = {"HE": "__", "CD44": "_"}
here = Path(__file__).parent

if sys.argv[1] == "--pool":
    for core in json.loads((here / "screen.json").read_text())["pool"]:
        (Path(sys.argv[2]) / core).mkdir(parents=True, exist_ok=True)
    sys.exit()

info = json.loads((here / "dataset.json").read_text())
known = {row["file"]: row["sha256"] for row in json.loads((here / "source_checksums.json").read_text())}
archives = {stain: open_zip(url, expires=600) for stain, url in ZIPS.items()}
for core in sys.argv[3:] or info["cases"] + info["development"]:
    folder = Path(sys.argv[2]) / core
    folder.mkdir(parents=True, exist_ok=True)
    for side, stain in (("fixed", "HE"), ("moving", "CD44")):
        arrays = []
        for suffix in ("jpg", "png"):
            member = f"{stain}/Cancer/{stain}{SEP[stain]}{core}.{suffix}"
            content = archives[stain].read(member)
            digest = hashlib.sha256(content).hexdigest()
            assert member not in known or digest == known[member], f"{member} changed"
            print(member, len(content), digest, ZIPS[stain], sep="\t", flush=True)
            with Image.open(io.BytesIO(content)) as im:
                arrays.append(np.array(im))
        image, mask = arrays
        assert image.ndim == 3 and image.shape[2] == 3 and mask.shape == image.shape[:2] and mask.any()
        sitk.WriteImage(sitk.GetImageFromArray(image, isVector=True), str(folder / f"{side}.mha"), False)
        sitk.WriteImage(sitk.GetImageFromArray((mask > 0).astype(np.uint8)), str(folder / f"{side}_labels.mha"), False)
    print(core, image.shape, flush=True)
