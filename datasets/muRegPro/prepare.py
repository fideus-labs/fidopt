"""µ-RegPro: one folder a pair, from the challenge's two public archives on Zenodo, read by HTTP ranges: holdout.zip,
its 35 test pairs (doi.org/10.5281/zenodo.19414480, record 19414481, 58,341,791 bytes), and train.zip, its 65
training pairs (zenodo.org/records/7870105, 109,513,114 bytes).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A pair is named as the archives name it (case000073); the pool is the 100 pairs of both, from their member lists. Only
the members of the pairs named are read, zipfile checking each one's CRC-32; nothing is written to RAW.

The pair is the transrectal ultrasound (fixed) and the T2 MR (moving) of one prostate, both at 0.8 mm. The label
files hold six masks an image: the gland, then up to five landmarks (a calcification, a cyst, the apex, ...), each
drawn in both images by the challenge's experts. The gland becomes the label; a landmark becomes a point, the centre
of its mask, when both images have it. The images are written again as they are read, which gives them one geometry
in place of the two that their headers carry.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

ARCHIVES = {"https://zenodo.org/api/records/19414481/files/holdout.zip/content": 58341791,
            "https://zenodo.org/api/records/7870105/files/train.zip/content": 109513114}

pairs = {}  # pair: its archive and its ultrasound's member
for url, size in ARCHIVES.items():
    archive = open_zip(url)
    if archive.fp.raw.size != size:
        raise SystemExit(f"{url}: not the archive pinned")
    pairs.update({Path(item).name[:-7]: (archive, item) for item in archive.namelist() if "/us_images/case" in item})
if sys.argv[1] == "--pool":
    for name in pairs:
        (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    sys.exit()
out = Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())


def read(archive, name: str) -> sitk.Image:
    with tempfile.NamedTemporaryFile(suffix=".nii.gz") as raw:
        raw.write(archive.read(name))
        raw.flush()
        return sitk.ReadImage(raw.name)


for name in sys.argv[3:] or info["cases"] + info["development"]:
    archive, item = pairs[name]
    split, case = item.split("/")[0], Path(item).name  # holdout or train
    folder = out / case[:-7]
    folder.mkdir(parents=True, exist_ok=True)
    centres = {}
    for side, kind in (("fixed", "us"), ("moving", "mr")):
        image = read(archive, f"{split}/{kind}_images/{case}")
        sitk.WriteImage(image, str(folder / f"{side}.nii.gz"), True)
        masks = sitk.GetArrayFromImage(read(archive, f"{split}/{kind}_labels/{case}"))  # (mask, z, y, x)
        gland = sitk.GetImageFromArray((masks[0] > 0).astype(np.uint8))
        gland.CopyInformation(image)
        sitk.WriteImage(gland, str(folder / f"{side}_labels.nii.gz"), True)
        centres[side] = {k: image.TransformContinuousIndexToPhysicalPoint(np.argwhere(masks[k] > 0).mean(0)[::-1].tolist())
                         for k in range(1, len(masks)) if masks[k].any()}
    both = sorted(centres["fixed"].keys() & centres["moving"].keys())
    for side in ("fixed", "moving"):
        np.savetxt(folder / f"{side}_landmarks.csv", np.array([centres[side][k] for k in both]).reshape(-1, 3), fmt="%.6f", delimiter=",")
    print(folder.name, len(both), "landmarks", flush=True)
