"""RHPE (Radiological Hand Pose Estimation): one folder a pair of hand radiographs of two children, from the files the
Universidad de los Andes links at bcv-uniandes.github.io/baar-wp on Google Drive, no account: RHPE_test.zip
(182,193,394 bytes), RHPE_val.zip (1,639,597,850 bytes), RHPE_train.zip (12,611,576,866 bytes) and
RHPE_Annotations.zip (2,349,624 bytes, pinned by SHA-256).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The image archives are read by HTTP ranges, only the members asked for, nothing to RAW; their sizes are checked against
the ones pinned and zipfile checks each member's CRC. A split's images (RHPE_<split>/<id>.png, 79 test, 713 validation
and 5,491 training, those the provider's Readme.txt deleted already gone), each with its 17 keypoints in
RHPE_anatomical_ROIs_<split>.json, are put in the order of sha256("2026:RHPE:<id>") and paired two by two in that order,
the first fixed: 39 test pairs (one image left over), 356 validation pairs and 2,745 training pairs (one left over
each). A pair is named <fixed id>_<moving id>. The pool is the pairs of the three splits.

An image is the provider's 8-bit grey PNG, both hands of the child side by side, written as delivered with spacing 1
and the unit the pixel: no pixel size is given. The 17 keypoints mark the hand on the image's left (the provider's
non-dominant hand): three on each finger, then two at the wrist, in the COCO file's order (f1_0 to f5_2, anchor_0,
anchor_1); x and y in pixels from the top-left corner, the first pixel's centre at 0. They are written one a row,
<side>_points.txt. A pair stops with an error when an image has not one annotation of 17 visible keypoints inside it.
Needs SimpleITK, numpy and requests.
"""
import hashlib
import io
import json
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

DRIVE = "https://drive.usercontent.google.com/download?export=download&confirm=t&id="
ARCHIVES = {"test": ("1BIP9XFe80TkgUyhGnHh4SXRJmJ0Zfry1", 182193394),
            "val": ("1zVy4-dYNbCT5MoJXIiJdpe8HnM654mRZ", 1639597850),
            "train": ("1_xMnPjqae3lplKtDjjE1YW301TDzV93F", 12611576866)}
ANNOTATIONS = ("1x4E_xbcqm1UYUFQBBzUfHkVMkr-A72WO", "4b35c08b0406fc2c4b6c913d427a2f3ef40e05685938ada76936ab91ec8107de")

data = urllib.request.urlopen(DRIVE + ANNOTATIONS[0], timeout=300).read()
if hashlib.sha256(data).hexdigest() != ANNOTATIONS[1]:
    raise SystemExit("RHPE_Annotations.zip is not the file pinned")
notes = zipfile.ZipFile(io.BytesIO(data))


def split(name: str) -> tuple[dict, dict]:
    """{image id: its 17 keypoints} and {pair name: (fixed id, moving id)} of a split."""
    coco = json.loads(notes.read(f"RHPE_Annotations/RHPE_anatomical_ROIs_{name}.json"))
    files = {image["id"]: Path(image["file_name"]).stem for image in coco["images"]}
    points = {}
    for note in coco["annotations"]:
        marks = np.array(note["keypoints"], float).reshape(17, 3)
        assert files[note["image_id"]] not in points and (marks[:, 2] == 2).all(), note["image_id"]
        points[files[note["image_id"]]] = marks[:, :2]
    order = sorted(points, key=lambda i: hashlib.sha256(f"2026:RHPE:{i}".encode()).hexdigest())
    return points, {f"{a}_{b}": (a, b) for a, b in zip(order[::2], order[1::2])}


splits = {name: split(name) for name in ARCHIVES}
if sys.argv[1] == "--pool":
    for _, pairs in splits.values():
        for name in pairs:
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    sys.exit()

out = Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
archives = {}
for name in sys.argv[3:] or info["cases"] + info["development"]:
    (part,) = [s for s in splits if name in splits[s][1]]
    if part not in archives:
        archives[part] = open_zip(DRIVE + ARCHIVES[part][0])
        if archives[part].fp.raw.size != ARCHIVES[part][1]:
            raise SystemExit(f"RHPE_{part}.zip is not the archive pinned")
    points, pairs = splits[part]
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    for side, image_id in zip(("fixed", "moving"), pairs[name]):
        with tempfile.NamedTemporaryFile(suffix=".png", dir=folder) as raw:
            raw.write(archives[part].read(f"RHPE_{part}/{image_id}.png"))
            raw.flush()
            image = sitk.ReadImage(raw.name)
        image.SetSpacing((1.0, 1.0)), image.SetOrigin((0.0, 0.0))
        marks = points[image_id]
        if image.GetNumberOfComponentsPerPixel() != 1 or not ((marks >= 0) & (marks <= np.array(image.GetSize()) - 1)).all():
            raise SystemExit(f"{name}: {image_id} is not a grey image holding its keypoints")
        sitk.WriteImage(image, str(folder / f"{side}.nii.gz"), True)
        np.savetxt(folder / f"{side}_points.txt", marks, fmt="%.17g")
    print(name, flush=True)
