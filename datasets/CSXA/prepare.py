"""CSXA: one folder a pair of lateral radiographs of the cervical spine of two patients, from the three files of the
Cervical Spine X-ray Atlas on Science Data Bank (doi:10.57760/sciencedb.15391, CC BY 4.0): datasets-PNG.zip (1.39 GB,
the 4963 images), datasets-JSON.zip (1.47 GB, their keypoints) and datasets.xlsx (8.6 MB, a row an image).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The three files are read from Science Data Bank, which needs no account: the cases' members of the two archives by
HTTP ranges, the archives' sizes checked and zipfile checking each member's CRC, and the spreadsheet whole, kept in RAW
and checked against its MD5. The pool is every pair, listed from the PNG archive's member list. Uses SimpleITK, numpy,
openpyxl and requests.

The 4963 images are of 4963 people, named by the provider NNNNSAA (a number, the sex, the age). They are put in the
order of sha256("2026:CSXA:<image>") and paired two by two in that order, the first of two fixed: 2481 pairs, each
person in one pair only, the last image (1870063) in none. A pair is named <fixed>_<moving>.

An image (datasets-PNG/<image>.png) is a capture of the hospital viewer's screen: an RGBA PNG, or a JPEG under a .png
name. Its pixels are decoded once, by content, with ITK's own libpng or libjpeg (SimpleITK 2.5.6), the pixels of the
copy labelme embedded in its JSON, and written in colour as delivered, red, green and blue: the alpha band of a PNG is
left out (opaque, but for black pixels on some edges), so that the two images of a pair hold the same bands. Its
spacing is the provider's pixel equivalent (datasets.xlsx, column G: the pixels of one centimetre of the viewer's
ruler), 10 / pixel equivalent mm. Its 23 keypoints (datasets-JSON/<image>.json, labelme 5.1.1 or 5.2.1: x, y in
pixels from the image's top-left corner, the first pixel's centre at 0.5) are written one a row, <side>_points.txt, in
the order of the provider's code (aux_info_cal.py): the C2 centroid, the two lower corners of C2, then the top left,
top right, bottom left and bottom right corners of C3 to C7. A pair stops with an error when a JSON does not hold the
23 keypoints once each or names another image size, or an image is not in colour.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import download_file, open_zip

SCIDB = "https://china.scidb.cn/download?fileId="
FILES = {"datasets-PNG.zip": "801011b2c734ad280b9326a29358730f", "datasets-JSON.zip": "5dada884dd8d622531e826f2452e35d7",
         "datasets.xlsx": "4deb4690ce87b3f491be184fb8d3b41f"}  # file ids on Science Data Bank
SIZES = {"datasets-PNG.zip": 1394632623, "datasets-JSON.zip": 1466370159}
SHEET_MD5 = "9c6d27010efc62554ffb1f16dc0a8cb3"
POINTS = ["C2 centroid", "C2 bottom left", "C2 bottom right"] + \
    [f"C{v} {corner}" for v in range(3, 8) for corner in ("top left", "top right", "bottom left", "bottom right")]


def archive(name: str):
    remote = open_zip(SCIDB + FILES[name])
    if remote.fp.raw.size != SIZES[name]:
        raise SystemExit(f"{name} is not the archive pinned")
    return remote


images = archive("datasets-PNG.zip")
order = sorted((Path(n).stem for n in images.namelist() if n.endswith(".png")), key=lambda i: hashlib.sha256(f"2026:CSXA:{i}".encode()).hexdigest())
pairs = [f"{a}_{b}" for a, b in zip(order[::2], order[1::2])]
if sys.argv[1] == "--pool":
    for pair in pairs:
        (Path(sys.argv[2]) / pair).mkdir(parents=True, exist_ok=True)
    sys.exit()
import openpyxl  # the cases only: the pool needs none

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((Path(__file__).resolve().parent / "dataset.json").read_text())
sheet = download_file(raw / "datasets.xlsx", SCIDB + FILES["datasets.xlsx"], SHEET_MD5)
rows = openpyxl.load_workbook(sheet, read_only=True, data_only=True).worksheets[0].iter_rows(min_row=3, values_only=True)
pixels_a_cm = {int(row[0]): float(row[6]) for row in rows if row[0] is not None}  # the image's number: its pixel equivalent
keypoints = archive("datasets-JSON.zip")
for pair in sys.argv[3:] or info["cases"] + info["development"]:
    if pair not in pairs:
        raise SystemExit(f"{pair}: not a pair")
    folder = out / pair
    folder.mkdir(parents=True, exist_ok=True)
    for side, image in zip(("fixed", "moving"), pair.split("_")):
        data = images.read(f"datasets-PNG/{image}.png")
        decoded = folder / (side + (".jpg" if data[:2] == b"\xff\xd8" else ".png"))  # named as what it holds
        decoded.write_bytes(data)
        photo = sitk.ReadImage(str(decoded))
        decoded.unlink()
        if photo.GetNumberOfComponentsPerPixel() == 4:
            photo = sitk.Compose([sitk.VectorIndexSelectionCast(photo, c) for c in range(3)])
        record = json.loads(keypoints.read(f"datasets-JSON/{image}.json"))
        labels = sorted(shape["label"] for shape in record["shapes"])
        if photo.GetNumberOfComponentsPerPixel() != 3 or labels != sorted(POINTS) or (record["imageWidth"], record["imageHeight"]) != photo.GetSize():
            raise SystemExit(f"{pair}: {image} is not a colour image with its 23 keypoints")
        spacing = 10 / pixels_a_cm[int(image[:4])]
        photo.SetSpacing((spacing, spacing))
        photo.SetOrigin((0.0, 0.0))
        sitk.WriteImage(photo, str(folder / f"{side}.nii.gz"), True)
        point = {shape["label"]: shape["points"][0] for shape in record["shapes"]}
        np.savetxt(folder / f"{side}_points.txt", [point[name] for name in POINTS], fmt="%.17g")
    print(pair, flush=True)
