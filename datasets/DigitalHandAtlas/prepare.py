"""Digital Hand Atlas: one folder a pair of left-hand radiographs of two children, from the USC Image Processing and
Informatics Lab's atlas ("Digital Hand Atlas.zip", 7,270,275,966 bytes, on Google Drive, linked from
ipilab.usc.edu, no account) and the 37 landmarks Payer et al. placed on 895 of its images
(github.com/christianpayer/MedicalDataAugmentationTool-HeatmapRegression, hand_xray/hand_xray_dataset/setup, GPL-3.0).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases
    python prepare.py --subjects           LEFT_OUT recomputed from the atlas's DICOM headers, and checked

The archive is read by HTTP ranges, only the members asked for, nothing to RAW; zipfile checks each member's CRC and the
archive's size is checked against the one pinned. The landmark files are read at the commit pinned and checked by
SHA-256; the pool, the 362 pairs below, comes from them alone.

The images are the 895 of the three cross-validation folds of Payer's setup (cv/set1-3/test.txt); all.csv names 15
more, outside the folds, which are left out. The atlas followed some children over several years: images whose DICOM
headers give one birth date and sex in one ethnic group of the atlas's folders are taken as one child (twins too).
In the order of sha256("2026:DigitalHandAtlas:<id>") the first image of each child is kept and its later ones
(LEFT_OUT, 171 images; python prepare.py --subjects recomputes them from the headers) are left out: 724 images of at
most 722 children (two films are in twice under headers that disagree), paired two by two in that order, the first
fixed, 362 pairs. A pair is named <fixed id>_<moving id>.

An image is the atlas's DICOM (DICOM/<group>/<group><age>/<id>.dcm), a film digitised by the lab: 16-bit, MONOCHROME2,
written as delivered. It carries no pixel size, so the spacing is 1 and the unit the pixel. The 37 landmarks of
all.csv (id, then x and y of each, in pixels, the first pixel's centre at 0, as Payer's code reads them with an
identity spacing) are written one a row, <side>_landmarks.txt. A pair stops with an error when an image's grid does not
hold its landmarks. Needs SimpleITK, numpy and requests, and pydicom for --subjects.
"""
import csv
import hashlib
import io
import json
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

ATLAS = ("https://drive.usercontent.google.com/download?id=1dVkT4EgxTtgJtUDh28bkHR_aWd8tESO5&export=download&confirm=t",
         7270275966)
PAYER = "https://raw.githubusercontent.com/christianpayer/MedicalDataAugmentationTool-HeatmapRegression/20560277bc4f2ed94f0fb49ad786e840bf0bf585/hand_xray/hand_xray_dataset/setup/"
FILES = {"all.csv": "401b23872a6774266350515a4847f142c2a4cbb00bb4b3b64e8b6874d81d07fb",
         "cv/set1/test.txt": "8c353aed5be22619959a483a246b7113065b5de5742f5227c7cdf66fb61021e2",
         "cv/set2/test.txt": "34e14f8e66e6d5084bdbb76282daf4400c54d4fd351acba6ff9c36ad94178e3e",
         "cv/set3/test.txt": "092c7317046a2efdb55b459c94db46fc98c46e08cc573ed239e1c389312d1933"}
#: the later images of a child the atlas imaged more than once (one birth date, sex and ethnic group), in the draw's order
LEFT_OUT = {
    "3146", "3147", "3150", "3152", "3154", "3159", "3166", "3167", "3175", "3184", "3205", "3208", "3217", "3221",
    "3224", "3230", "3231", "3237", "3243", "3244", "3245", "3263", "3271", "3272", "3274", "3758", "3772", "3828",
    "3831", "3833", "3834", "3835", "3849", "4091", "4094", "4095", "4111", "4175", "4183", "4184", "4208", "4330",
    "4331", "4335", "4340", "4342", "4344", "4358", "4362", "4386", "4480", "4481", "4490", "4522", "4529", "4719",
    "4729", "4732", "4740", "5008", "5031", "5040", "5049", "5075", "5103", "5113", "5114", "5119", "5126", "5152",
    "5171", "5180", "5187", "5190", "5191", "5207", "5208", "5222", "5230", "5237", "5249", "5268", "5274", "5280",
    "5283", "5285", "5286", "5287", "5290", "5294", "5298", "5300", "5301", "5304", "5307", "5308", "5309", "5319",
    "5322", "5323", "5330", "5353", "5369", "5381", "5393", "5398", "5400", "5401", "5506", "5509", "5517", "5520",
    "5522", "5523", "5530", "5531", "5534", "5535", "5536", "5550", "5553", "5555", "5556", "5559", "5562", "5563",
    "5601", "5609", "5708", "5709", "5710", "5715", "5719", "5721", "5728", "5729", "5733", "5734", "5735", "5743",
    "5744", "5745", "5746", "5758", "5759", "5770", "5774", "5900", "5906", "5908", "5915", "5923", "6007", "6016",
    "6017", "6024", "6028", "6029", "6037", "6038", "6046", "6049", "6052", "6055", "6057", "6112", "6126", "6144",
    "7092", "7146", "7180"
}


def payer(name: str) -> str:
    data = urllib.request.urlopen(PAYER + name, timeout=300).read()
    if hashlib.sha256(data).hexdigest() != FILES[name]:
        raise SystemExit(f"{name}: not the file pinned")
    return data.decode()


points = {row[0]: np.array(row[1:], float).reshape(37, 2) for row in csv.reader(io.StringIO(payer("all.csv")))}
folds = sorted({i for s in (1, 2, 3) for i in payer(f"cv/set{s}/test.txt").split()},
               key=lambda i: hashlib.sha256(f"2026:DigitalHandAtlas:{i}".encode()).hexdigest())
assert len(folds) == 895 and set(folds) <= set(points) and LEFT_OUT <= set(folds)
images = [i for i in folds if i not in LEFT_OUT]
pairs = {f"{a}_{b}": (a, b) for a, b in zip(images[::2], images[1::2])}
if sys.argv[1] == "--pool":
    for name in pairs:
        (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    sys.exit()

atlas = open_zip(ATLAS[0])
if atlas.fp.raw.size != ATLAS[1]:
    raise SystemExit("the atlas is not the archive pinned")
dicom = {}
for member in atlas.namelist():
    if member.startswith("Digital Hand Atlas/DICOM/") and member.lower().endswith(".dcm"):
        dicom.setdefault(Path(member).stem, []).append(member)
if sys.argv[1] == "--subjects":
    import pydicom
    seen, later = set(), set()
    for i in folds:
        (member,) = dicom[i]
        with atlas.open(member) as file:
            head = pydicom.dcmread(io.BytesIO(file.read(8192)), stop_before_pixels=True, force=True)
        child = (head.PatientBirthDate, member.split("/")[2][:3], head.PatientSex)
        if child in seen:
            later.add(i)
        seen.add(child)
    print(f"{len(seen)} children, {len(later)} later images", "as LEFT_OUT" if later == LEFT_OUT else "NOT as LEFT_OUT")
    sys.exit(later != LEFT_OUT)

out = Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for name in sys.argv[3:] or info["cases"] + info["development"]:
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    for side, image_id in zip(("fixed", "moving"), pairs[name]):
        assert len(dicom[image_id]) == 1, (image_id, dicom[image_id])
        with tempfile.NamedTemporaryFile(suffix=".dcm", dir=folder) as raw:
            raw.write(atlas.read(dicom[image_id][0]))
            raw.flush()
            image = sitk.ReadImage(raw.name)
        if image.GetDimension() == 3:
            image = image[:, :, 0]
        image.SetSpacing((1.0, 1.0)), image.SetOrigin((0.0, 0.0)), image.SetDirection((1.0, 0.0, 0.0, 1.0))
        marks = points[image_id]
        if not ((marks >= 0) & (marks <= np.array(image.GetSize()) - 1)).all():
            raise SystemExit(f"{name}: a landmark of {image_id} lies off its image")
        sitk.WriteImage(image, str(folder / f"{side}.nii.gz"), True)
        np.savetxt(folder / f"{side}_landmarks.txt", marks, fmt="%g")
    print(name, flush=True)
