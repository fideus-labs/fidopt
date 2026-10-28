"""µ-RegPro: one folder a pair, from the challenge's two public archives: holdout.zip, its 35 test pairs
(doi.org/10.5281/zenodo.19414480), and train.zip, its 65 training pairs (zenodo.org/records/7870105).

    python prepare.py holdout.zip OUT
    python prepare.py train.zip OUT

The pair is the transrectal ultrasound (fixed) and the T2 MR (moving) of one prostate, both at 0.8 mm. The label
files hold six masks an image: the gland, then up to five landmarks (a calcification, a cyst, the apex, ...), each
drawn in both images by the challenge's experts. The gland becomes the label; a landmark becomes a point, the centre
of its mask, when both images have it. The images are written again as they are read, which gives them one geometry
in place of the two that their headers carry.
"""
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

archive, out = zipfile.ZipFile(sys.argv[1]), Path(sys.argv[2])


def read(name: str) -> sitk.Image:
    with tempfile.NamedTemporaryFile(suffix=".nii.gz") as raw:
        raw.write(archive.read(name))
        raw.flush()
        return sitk.ReadImage(raw.name)


for item in sorted(n for n in archive.namelist() if "/us_images/case" in n):
    split, case = item.split("/")[0], Path(item).name  # holdout or train
    folder = out / case[:-7]
    folder.mkdir(parents=True, exist_ok=True)
    centres = {}
    for side, kind in (("fixed", "us"), ("moving", "mr")):
        image = read(f"{split}/{kind}_images/{case}")
        sitk.WriteImage(image, str(folder / f"{side}.nii.gz"), True)
        masks = sitk.GetArrayFromImage(read(f"{split}/{kind}_labels/{case}"))  # (mask, z, y, x)
        gland = sitk.GetImageFromArray((masks[0] > 0).astype(np.uint8))
        gland.CopyInformation(image)
        sitk.WriteImage(gland, str(folder / f"{side}_labels.nii.gz"), True)
        centres[side] = {k: image.TransformContinuousIndexToPhysicalPoint(np.argwhere(masks[k] > 0).mean(0)[::-1].tolist())
                         for k in range(1, len(masks)) if masks[k].any()}
    both = sorted(centres["fixed"].keys() & centres["moving"].keys())
    for side in ("fixed", "moving"):
        np.savetxt(folder / f"{side}_landmarks.csv", np.array([centres[side][k] for k in both]).reshape(-1, 3), fmt="%.6f", delimiter=",")
    print(folder.name, len(both), "landmarks", flush=True)
