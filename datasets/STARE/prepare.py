"""STARE's vessel segmentation set, twenty colour photographs of the retina with their vessels drawn by hand: one folder
an image, from Adam Hoover's STARE page (cecas.clemson.edu/~ahoover/stare/probing/).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The page's two archives stare-images.tar and labels-ah.tar are downloaded whole to RAW, once, from
http://cecas.clemson.edu/~ahoover/stare/probing (the https address does not answer). The archives carry no version:
their SHA-256 on 2026-10-14 is checked below, and a changed archive stops the script. A case is named by its image,
im0001 to im0324; the pool is the twenty images labels-ah.tar labels, listed from its headers by range requests.

image.nii.gz is the photograph as stored (a gzipped PPM, 700 x 605 pixels), in colour, one vector of red, green and blue
a pixel; the files give no pixel size, so its spacing is 1. labels.nii.gz is the first observer's hand labelling
(Adam Hoover, im<id>.ah.ppm.gz), vessel 255 made label 1. The second observer's labelling (labels-vk.tar, Valentina
Kouznetsova) is not used. Nothing else is changed.
Needs SimpleITK, numpy, Pillow and requests.
"""
import gzip
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import Remote, open_tar

URL = "http://cecas.clemson.edu/~ahoover/stare/probing"
SHA256 = {"stare-images.tar": "5f7b509b6067cad4f1be84933145d783de9ec087b3eaaf4db0103dd0144dd433",
          "labels-ah.tar": "ebf2f1e17ca955f24579d9edd990e2dae79a5c82def69f0985d8e24f826ddd2f"}

if sys.argv[1] == "--pool":
    for member in open_tar(f"{URL}/labels-ah.tar"):
        if member.isfile():
            (Path(sys.argv[2]) / member.name.split(".")[0]).mkdir(parents=True, exist_ok=True)
    sys.exit()
raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())


def members(name: str) -> dict[str, np.ndarray]:
    """Every PPM of the archive, decoded, by file name, once the archive's checksum is checked (19 MB at most: read
    whole, kept in RAW)."""
    path = raw / name
    if not path.exists():
        file = Remote(f"{URL}/{name}")
        data = bytearray(file.size)
        file.readinto(data)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256[name]:
        raise SystemExit(f"{name}: not the archive of 2026-10-14 (SHA-256 {hashlib.sha256(data).hexdigest()})")
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        return {m.name: np.array(Image.open(io.BytesIO(gzip.decompress(tar.extractfile(m).read()))))
                for m in tar.getmembers() if m.isfile()}


photos, labels = members("stare-images.tar"), members("labels-ah.tar")
for case in sys.argv[3:] or info["cases"] + info["development"]:
    photo, vessels = photos[f"{case}.ppm.gz"], labels[f"{case}.ah.ppm.gz"]
    assert photo.ndim == 3 and photo.shape[2] == 3 and vessels.shape == photo.shape[:2], case
    assert set(np.unique(vessels)) == {0, 255}, f"{case}: the labelling is not binary"
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    image = sitk.GetImageFromArray(photo, isVector=True)
    mask = sitk.GetImageFromArray((vessels == 255).astype(np.uint8))
    mask.CopyInformation(image)
    sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
    sitk.WriteImage(mask, str(folder / "labels.nii.gz"), True)
    print(case, flush=True)
