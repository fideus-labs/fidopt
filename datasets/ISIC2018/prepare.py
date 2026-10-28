"""ISIC 2018 Task 1, dermoscopic photographs of skin lesions with the lesion's outline: one folder an image, from the
challenge's archives on the ISIC archive's S3 bucket (challenge.isic-archive.com/data/, "2018").

    python prepare.py --pool OUT [--training]      one empty folder an eligible image, for fidopt draw
    python prepare.py SOURCE OUT [CASE ...]        the cases named, by default the twenty of source.json

SOURCE is the folder that holds the challenge's zips, local or at its URL
(https://isic-archive.s3.amazonaws.com/challenges/2018): ISIC2018_Task1-2_Test_Input.zip and
ISIC2018_Task1_Test_GroundTruth.zip for a test image, ISIC2018_Task1-2_Training_Input.zip and
ISIC2018_Task1_Training_GroundTruth.zip for a training image. Only the members of the cases asked for are read (by range
requests from the URL). The zips carry no version: the SHA-256 of every member read is pinned in source.json, and a
member that changed stops the script; another case needs its line in source.json first. A case is named by its image,
ISIC_<7 digits>.

--pool writes the test images the descriptor's strata hold (the 701 of the challenge's 1000 test images that the ISIC
archive gives under CC0, see the descriptor), or with --training the challenge's 2594 training images (all CC0), read
from the training ground truth's file names.

image.nii.gz is the photograph as stored (a JPEG), in colour, one vector of red, green and blue a pixel; the files give no
pixel size, so its spacing is 1. labels.nii.gz is the challenge's mask (ISIC_<id>_segmentation.png), 255 made label 1,
skin_lesion. Nothing else is changed.
Needs SimpleITK, numpy and Pillow, and requests for the URL.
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

Image.MAX_IMAGE_PIXELS = None  # the largest photographs hold 30 million pixels, over Pillow's guard
HERE = Path(__file__).parent
ZIPS = {"test": ("ISIC2018_Task1-2_Test_Input", "ISIC2018_Task1_Test_GroundTruth"),
        "training": ("ISIC2018_Task1-2_Training_Input", "ISIC2018_Task1_Training_GroundTruth")}


def main() -> None:
    if sys.argv[1] == "--pool":
        out = Path(sys.argv[2])
        if "--training" in sys.argv:
            names = open_zip(f"https://isic-archive.s3.amazonaws.com/challenges/2018/{ZIPS['training'][1]}.zip").namelist()
            cases = [m.group(1) for m in map(re.compile(r"(ISIC_\d{7})_segmentation\.png$").search, names) if m]
        else:
            cases = [c for s in json.loads((HERE / "dataset.json").read_text())["draw"]["strata"].values() for c in s]
        for case in cases:
            (out / case).mkdir(parents=True, exist_ok=True)
        return
    source, out = sys.argv[1].rstrip("/"), Path(sys.argv[2])
    pins = json.loads((HERE / "source.json").read_text())
    archives = {}

    def member(case: str, role: str) -> bytes:
        split, sha = pins[case]["split"], pins[case][role]
        folder = ZIPS[split][role == "mask"]
        if folder not in archives:
            archives[folder] = open_zip(f"{source}/{folder}.zip")
        name = f"{folder}/{case}_segmentation.png" if role == "mask" else f"{folder}/{case}.jpg"
        data = archives[folder].read(name)
        if hashlib.sha256(data).hexdigest() != sha:
            raise SystemExit(f"{name}: not the file pinned in source.json")
        return data

    for case in sys.argv[3:] or sorted(pins):
        photo = np.array(Image.open(io.BytesIO(member(case, "image"))))
        lesion = np.array(Image.open(io.BytesIO(member(case, "mask"))))
        assert photo.ndim == 3 and photo.shape[2] == 3 and lesion.shape == photo.shape[:2], case
        assert set(np.unique(lesion)) <= {0, 255} and (lesion == 255).any(), f"{case}: the mask is not binary"
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        image = sitk.GetImageFromArray(photo, isVector=True)
        mask = sitk.GetImageFromArray((lesion == 255).astype(np.uint8))
        mask.CopyInformation(image)
        sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
        sitk.WriteImage(mask, str(folder / "labels.nii.gz"), True)
        print(case, photo.shape[:2], f"lesion {(lesion == 255).mean():.0%} of the image", flush=True)


if __name__ == "__main__":
    main()
