"""MIDRC-RICORD-1A (TCIA, doi.org/10.7937/VTW4-X588, CC BY-NC 4.0): one folder a patient, the chest CT series the
radiologists outlined and their outlines as label maps.

    python prepare.py --pool OUT          one empty folder a patient, for fidopt draw
    python prepare.py RAW OUT [CASE ...]  the cases named, by default the descriptor's test and development cases

The collection holds 120 chest CT studies of 110 COVID-19 positive patients from four sites (229 series). Its
annotation file, MD.ai's JSON export (MIDRC-RICORD-1a_annotations_labelgroup_all_2020-Dec-8.json in a zip on the
collection's page), holds freehand polygons, one a finding and a slice, on one axial series a study. A case is a
patient, named by its PatientID without "MIDRC-RICORD-1A-" (<site>-<number>), and its earliest study with outlines.
Its series comes from the NBIA API, which needs no account, one folder a series in RAW.

- image.nii.gz: the outlined series as read, in Hounsfield units;
- labels.nii.gz: 1 inside a polygon of "Infectious opacity", "Infectious TIB/micronodules" or "Infectious cavity";
- ignore.nii.gz: 1 inside a polygon of "Noninfectious nodule/mass", "Atelectasis" or "Other noninfectious opacity",
  where no infectious finding lies.

A polygon's vertices are (column, row) pixel positions on its slice (SOPInstanceUID); it is filled with its edge,
as the converter the collection's page links (dcmqi's mdai2dcm.py) fills it. Left out of the pool: the 2 patients
without any outline and the 4 whose outlines hold no infectious finding. A series whose slices are not evenly spaced
stops the case (SITE2-000051's holds two different images at ten positions; dataset.json holds it out).

Needs pydicom, SimpleITK, numpy, Pillow and requests.
"""
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pydicom
import requests
import SimpleITK as sitk
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import TCIA, tcia_series

ANNOTATIONS = "https://www.cancerimagingarchive.net/wp-content/uploads/MIDRC-RICORD-1a_annotations_labelgroup_all_2020-Dec-8.json_.zip"
ETAG = '"d9f83b-6053e7c57eff0"'  # the zip of 14,284,859 bytes, md5 b6daa874693f26949d3a8c2263d8b209
INFECTIOUS = {"Infectious opacity", "Infectious TIB/micronodules", "Infectious cavity"}
OTHER = {"Noninfectious nodule/mass", "Atelectasis", "Other noninfectious opacity"}
PREFIX = "MIDRC-RICORD-1A-"

reply = requests.get(ANNOTATIONS, timeout=600)
reply.raise_for_status()
assert reply.headers.get("ETag") == ETAG, "the annotation file changed"
with zipfile.ZipFile(io.BytesIO(reply.content)) as archive:
    export = json.loads(archive.read("MIDRC-RICORD-1a_annotations_labelgroup_all_2020-Dec-8.json"))
names = {label["id"]: label["name"] for group in export["labelGroups"] for label in group["labels"]}
polygons = {}  # series: [(SOPInstanceUID, label name, vertices)]
for a in export["datasets"][0]["annotations"]:
    if a["data"] and names[a["labelId"]] in INFECTIOUS | OTHER:
        polygons.setdefault(a["SeriesInstanceUID"], []).append((a["SOPInstanceUID"], names[a["labelId"]], a["data"]["vertices"]))
listing = requests.get(f"{TCIA}getSeries?Collection=MIDRC-RICORD-1A&format=json", timeout=600).json()
assert len(listing) == 229, "the collection changed"
earliest = {}  # case: its earliest outlined series
for item in sorted(listing, key=lambda x: (x["StudyDate"], x["StudyInstanceUID"])):
    if item["SeriesInstanceUID"] in polygons:
        earliest.setdefault(item["PatientID"][len(PREFIX):], item["SeriesInstanceUID"])
cases = {case: uid for case, uid in earliest.items() if any(name in INFECTIOUS for _, name, _ in polygons[uid])}
assert len(earliest) == 108 and len(cases) == 104, "the outlines changed"

if sys.argv[1] == "--pool":
    for case in cases:
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

info = json.loads((Path(__file__).parent / "dataset.json").read_text())
raw, out = Path(sys.argv[1]), Path(sys.argv[2])
for case in sys.argv[3:] or info["cases"] + info["development"]:
    series = tcia_series(raw, cases[case])
    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(series))
    heads = [pydicom.dcmread(f, stop_before_pixels=True) for f in files]
    steps = np.diff([float(np.dot(np.cross(*np.reshape(h.ImageOrientationPatient, (2, 3))), h.ImagePositionPatient)) for h in heads])
    if np.ptp(steps) > 0.01:
        raise SystemExit(f"{case}: slices not evenly spaced ({np.unique(np.round(steps, 2)).tolist()} mm)")
    image = sitk.ReadImage(files)
    slices = {h.SOPInstanceUID: k for k, h in enumerate(heads)}
    width, height = image.GetSize()[:2]
    maps = {group: np.zeros(image.GetSize()[::-1], np.uint8) for group in ("labels", "ignore")}
    for sop, name, vertices in polygons[cases[case]]:
        mask = Image.new("1", (width, height))
        ImageDraw.Draw(mask).polygon([tuple(v) for v in vertices], fill=1, outline=1)
        maps["labels" if name in INFECTIOUS else "ignore"][slices[sop]] |= np.asarray(mask, np.uint8)
    maps["ignore"][maps["labels"] > 0] = 0
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
    for group, values in maps.items():
        label = sitk.GetImageFromArray(values)
        label.CopyInformation(image)
        sitk.WriteImage(label, str(folder / f"{group}.nii.gz"), True)
    ml = {g: round(float(v.sum() * np.prod(image.GetSpacing()) / 1000), 1) for g, v in maps.items()}
    print(case, image.GetSize(), np.round(image.GetSpacing(), 3).tolist(), ml, flush=True)
