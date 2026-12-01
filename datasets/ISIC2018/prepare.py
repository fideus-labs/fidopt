"""ISIC 2018 Task 1, dermoscopic photographs of skin lesions with the lesion's outline: one folder an image, from the
challenge's archives on the ISIC archive's S3 bucket (challenge.isic-archive.com/data/, "2018"), read by HTTP ranges.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A case is named by its image, ISIC_<7 digits>. The pool is the challenge's 3694 images (2594 training, 100 validation,
1000 test), read from the file names of its three ground truth archives; the descriptor's strata hold the 701 test
images the ISIC archive gives under CC0 (see the descriptor).

The zips are at https://isic-archive.s3.amazonaws.com/challenges/2018: ISIC2018_Task1-2_Test_Input.zip and
ISIC2018_Task1_Test_GroundTruth.zip for a test image, and likewise for a training or validation image. Only the members
of the cases asked for are read, by range requests, nothing to RAW. The zips carry no version: their sizes are pinned
below and the SHA-256 of the members of the descriptor's cases in source.json, and a member that changed stops the
script; another case is checked against its CRC-32 in the zip only.

image.nii.gz is the photograph as stored (a JPEG), in colour, one vector of red, green and blue a pixel; the files give no
pixel size, so its spacing is 1. labels.nii.gz is the challenge's mask (ISIC_<id>_segmentation.png), 255 made label 1,
skin_lesion. Nothing else is changed.
Needs SimpleITK, numpy, Pillow and requests.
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
URL = "https://isic-archive.s3.amazonaws.com/challenges/2018/{}.zip"
ZIPS = {"test": ("ISIC2018_Task1-2_Test_Input", "ISIC2018_Task1_Test_GroundTruth"),
        "training": ("ISIC2018_Task1-2_Training_Input", "ISIC2018_Task1_Training_GroundTruth"),
        "validation": ("ISIC2018_Task1-2_Validation_Input", "ISIC2018_Task1_Validation_GroundTruth")}
SIZES = {"ISIC2018_Task1-2_Test_Input": 2370457338, "ISIC2018_Task1_Test_GroundTruth": 9680101,
         "ISIC2018_Task1-2_Training_Input": 11165358566, "ISIC2018_Task1_Training_GroundTruth": 27402895,
         "ISIC2018_Task1-2_Validation_Input": 239231159, "ISIC2018_Task1_Validation_GroundTruth": 759706}


def archive(name: str):
    files = open_zip(URL.format(name))
    if files.fp.raw.size != SIZES[name]:
        raise SystemExit(f"{name}.zip is not the archive pinned")
    return files


def main() -> None:
    if sys.argv[1] == "--pool":
        for _, truth in ZIPS.values():
            for match in map(re.compile(r"(ISIC_\d{7})_segmentation\.png$").search, archive(truth).namelist()):
                if match:
                    (Path(sys.argv[2]) / match[1]).mkdir(parents=True, exist_ok=True)
        return
    out = Path(sys.argv[2])
    pins = json.loads((HERE / "source.json").read_text())
    info = json.loads((HERE / "dataset.json").read_text())
    archives = {}

    def opened(name: str):
        if name not in archives:
            archives[name] = archive(name)
        return archives[name]

    def member(case: str, role: str) -> bytes:
        pin = pins.get(case)  # a case with no line in source.json: the zip's size and the member's CRC-32 only
        split = pin["split"] if pin else next((s for s, (_, truth) in ZIPS.items()
                                               if f"{truth}/{case}_segmentation.png" in opened(truth).namelist()), None)
        if split is None:
            raise SystemExit(f"{case}: not an image of the challenge (--pool)")
        folder = ZIPS[split][role == "mask"]
        name = f"{folder}/{case}_segmentation.png" if role == "mask" else f"{folder}/{case}.jpg"
        data = opened(folder).read(name)
        if pin and hashlib.sha256(data).hexdigest() != pin[role]:
            raise SystemExit(f"{name}: not the file pinned in source.json")
        return data

    for case in sys.argv[3:] or info["cases"] + info["development"]:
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
