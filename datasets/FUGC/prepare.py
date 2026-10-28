"""FUGC, transvaginal ultrasound of the uterine cervix with its anterior and posterior lips outlined: one folder an image,
from the challenge's dataset on Zenodo (record 16893174, doi:10.5281/zenodo.16893174, "FUGC (Dataset).zip").

    python prepare.py --pool OUT [--training]   one empty folder an image of the test split (with --training, of the
                                                labelled training and validation images), for fidopt draw
    python prepare.py OUT [CASE ...]            the cases named, by default the descriptor's test and development cases

A case is named by its split and file: test_0001 (dataset/test), val_0001 (dataset/val) or train_0001
(dataset/train/labeled_data); the 450 unlabelled training images are not used. Only a case's two members are read, by
range requests; the archive's listing (each member's name, CRC-32 and size) is pinned by its SHA-256, and zipfile checks
every member read against its CRC-32.

image.nii.gz is the image as stored (544 x 336, cropped by the provider), in colour, one vector of red, green and blue a
pixel (the scanner's tinted grey); the files give no pixel size, so its spacing is 1. labels.nii.gz is the provider's
label PNG as stored, 1 the anterior lip and 2 the posterior lip.
Needs SimpleITK, numpy and Pillow, and requests.
"""
import hashlib
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

HERE = Path(__file__).parent
URL = "https://zenodo.org/api/records/16893174/files/FUGC%20(Dataset).zip/content"
LISTING = "daf4119bfba2b7280379b0871c5e9e7da83efa7fc959804da8fb7f379c9d2712"  # the zip: name, CRC-32, size
FOLDERS = {"test": "test", "val": "val", "train": "train/labeled_data"}  # case prefix: folder under FUGC (Dataset)/dataset


def archive():
    z = open_zip(URL)
    listing = "".join(f"{i.filename}\t{i.CRC:08x}\t{i.file_size}\n" for i in sorted(z.infolist(), key=lambda i: i.filename))
    if hashlib.sha256(listing.encode()).hexdigest() != LISTING:
        raise SystemExit("FUGC (Dataset).zip: not the archive pinned")
    return z


def main() -> None:
    if sys.argv[1] == "--pool":
        splits = ("train", "val") if "--training" in sys.argv else ("test",)
        for name in archive().namelist():
            for split in splits:
                if match := re.fullmatch(rf"FUGC \(Dataset\)/dataset/{FOLDERS[split]}/labels/(\d{{4}})\.png", name):
                    (Path(sys.argv[2]) / f"{split}_{match[1]}").mkdir(parents=True, exist_ok=True)
        return
    out = Path(sys.argv[1])
    info = json.loads((HERE / "dataset.json").read_text())
    z = archive()
    for case in sys.argv[2:] or info["cases"] + info["development"]:
        split, number = case.split("_")
        folder = f"FUGC (Dataset)/dataset/{FOLDERS[split]}"
        photo = Image.open(io.BytesIO(z.read(f"{folder}/images/{number}.png")))
        lips = np.array(Image.open(io.BytesIO(z.read(f"{folder}/labels/{number}.png"))))
        assert photo.mode == "RGB" and lips.shape == photo.size[::-1] and set(np.unique(lips)) <= {0, 1, 2}, case
        out_case = out / case
        out_case.mkdir(parents=True, exist_ok=True)
        image = sitk.GetImageFromArray(np.array(photo), isVector=True)
        labels = sitk.GetImageFromArray(lips)
        labels.CopyInformation(image)
        sitk.WriteImage(image, str(out_case / "image.nii.gz"), True)
        sitk.WriteImage(labels, str(out_case / "labels.nii.gz"), True)
        print(case, photo.size, f"anterior lip {(lips == 1).mean():.0%}, posterior {(lips == 2).mean():.0%}", flush=True)


if __name__ == "__main__":
    main()
