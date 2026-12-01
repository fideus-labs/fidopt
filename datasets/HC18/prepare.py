"""HC18, 2D ultrasound of the fetal head with the ellipse a sonographer drew to measure its circumference: one folder an
examination, from the training set of the deposit on Zenodo (record 1327317, doi:10.5281/zenodo.1327317).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The training set names its images <n>_HC.png, then <n>_2HC.png, <n>_3HC.png... for the other images of examination n
(000 to 805, numbered in the order of the head circumference). A case is examination n's first image, <n>_HC; the pool
is the 806 examinations. Only a case's two members are read from training_set.zip, by range requests, nothing to RAW;
the archive's listing (each member's name, CRC-32 and size) is pinned by its SHA-256, and zipfile checks every member
read against its CRC-32. The test set's ellipses are not published, and its images are no case.

image.nii.gz is the image as stored (a grey PNG, mostly 800 x 540), its spacing the pixel size in mm that
training_set_pixel_size_and_HC.csv gives it (MD5 pinned). labels.nii.gz is 1, fetal_head, inside the ellipse:
<n>_HC_Annotation.png holds it as a closed line about 2.5 pixels wide, filled here, the line included.
Needs SimpleITK, numpy, scipy and Pillow, and requests.
"""
import csv
import hashlib
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session, open_zip

HERE = Path(__file__).parent
RECORD = "https://zenodo.org/api/records/1327317/files/"
LISTING = "1d4ff658e846c47c32adfd7e96421e2b11d1d4d4a376d62440da64e5fef9a0a2"  # training_set.zip: name, CRC-32, size
SIZES_MD5 = "c0761518fece2bd2d2ad4218f2cd9777"  # training_set_pixel_size_and_HC.csv, as Zenodo gives it


def archive():
    z = open_zip(RECORD + "training_set.zip/content")
    listing = "".join(f"{i.filename}\t{i.CRC:08x}\t{i.file_size}\n" for i in sorted(z.infolist(), key=lambda i: i.filename))
    if hashlib.sha256(listing.encode()).hexdigest() != LISTING:
        raise SystemExit("training_set.zip: not the archive pinned")
    return z


def main() -> None:
    if sys.argv[1] == "--pool":
        for name in archive().namelist():
            if match := re.fullmatch(r"training_set/(\d{3}_HC)\.png", name):
                (Path(sys.argv[2]) / match[1]).mkdir(parents=True, exist_ok=True)
        return
    out = Path(sys.argv[2])
    info = json.loads((HERE / "dataset.json").read_text())
    reply = _session().get(RECORD + "training_set_pixel_size_and_HC.csv/content", timeout=300)
    reply.raise_for_status()
    if hashlib.md5(reply.content).hexdigest() != SIZES_MD5:
        raise SystemExit("training_set_pixel_size_and_HC.csv: not the file pinned")
    size = {row["filename"].removesuffix(".png"): float(row["pixel size(mm)"]) for row in csv.DictReader(io.StringIO(reply.text))}
    z = archive()
    for case in sys.argv[3:] or info["cases"] + info["development"]:
        grey = np.array(Image.open(io.BytesIO(z.read(f"training_set/{case}.png"))))
        line = np.array(Image.open(io.BytesIO(z.read(f"training_set/{case}_Annotation.png")))) > 0
        head = ndimage.binary_fill_holes(line)
        assert grey.ndim == 2 and line.shape == grey.shape, case
        assert ndimage.label(line)[1] == 1 and head.sum() > 2 * line.sum(), f"{case}: the ellipse is not one closed line"
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        image = sitk.GetImageFromArray(grey)
        image.SetSpacing((size[case], size[case]))
        labels = sitk.GetImageFromArray(head.astype(np.uint8))
        labels.CopyInformation(image)
        sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
        sitk.WriteImage(labels, str(folder / "labels.nii.gz"), True)
        print(case, grey.shape, f"{size[case]:.4f} mm, head {head.mean():.0%} of the image", flush=True)


if __name__ == "__main__":
    main()
