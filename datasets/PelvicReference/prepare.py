"""Pelvic-Reference-Data: one folder a patient, from the TCIA collection (doi.org/10.7937/TCIA.2019.WOSKQ5OO).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases
    python prepare.py --labels OUT [CASE ...]   then their labels, by ../segment.py

The pool is the collection's 58 patients, listed by the NBIA API, less the two left out below. A patient's series come
from the NBIA API, which needs no account, one folder a series in RAW; the two spreadsheets of the collection's page,
Landmark_Coordinates.zip and Isocenter_Coordinates_TCIA.xlsx, are downloaded into RAW and checked against their MD5. A
patient has two series, both of modality CT: the planning CT and the Elekta XVI CBCT, told apart by the manufacturer
(patient 016's CT is named "New_CBCT"). Needs SimpleITK, numpy and requests.

The CBCT is the fixed image, the planning CT the moving one, each written as it is read, in 16-bit integers. Each
patient's sheet of Landmark_Coordinates.zip gives the landmark pairs, CBCT then CT, as X, Y, Z. The files do not say
in which frame; the images show it, the landmarks falling on bone only this way:

- Z is the slice, counted from 1 at the head end of each image;
- in the CBCT, X and Y are the column and the row, counted from 1;
- in the CT, X and Y are a column and a row of the CBCT's grid carried onto the CT's isocentre: the authors resampled
  the CT around it before placing the points (doi.org/10.31579/2640-1053/076). The isocentre comes from the second
  spreadsheet, in the CT's coordinates.

The points are written in millimetres in the world (LPS) frame of their own image. Two patients are left out, whose
CT landmarks do not fall on the CT's bone: 028 (nor do its CBCT landmarks fall on the CBCT's: they belong to other
images) and 002 (one slice and 2 mm off, where on every other case checked they fit the bone best as they are).

The labels, TotalSegmentator's (task total), are then made on both images by the third line, through ../segment.py, its
KonfAI app.
"""
import io
import json
import os
import re
import sys
import urllib.request
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import TCIA, download_file, tcia_series

PAGE = "https://www.cancerimagingarchive.net/wp-content/uploads/"
MD5 = {"Landmark_Coordinates.zip": "44e0114d2845292d16ff831acf92c8c6",  # 659,378 bytes
       "Isocenter_Coordinates_TCIA.xlsx": "9c85d2c3858c5c0eed8ad1dbf19f1e1d"}  # 11,154 bytes
LEFT_OUT = {"Pelvic-Ref-002", "Pelvic-Ref-028"}
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def sheet(data: bytes) -> list[dict]:
    """The rows of an .xlsx file's first sheet, {column letter: value}: an .xlsx is XML in a zip."""
    book = zipfile.ZipFile(io.BytesIO(data))
    strings = ["".join(s.itertext()) for s in ET.fromstring(book.read("xl/sharedStrings.xml")).findall("m:si", NS)]
    rows = []
    for row in ET.fromstring(book.read("xl/worksheets/sheet1.xml")).iter(f"{{{NS['m']}}}row"):
        cells = {}
        for c in row.findall("m:c", NS):
            if (v := c.find("m:v", NS)) is not None:
                cells[re.match(r"[A-Z]+", c.get("r"))[0]] = strings[int(v.text)] if c.get("t") == "s" else float(v.text)
        rows.append(cells)
    return rows


def series(folder: Path):
    """(patient, kind, file names) of every series under the folder."""
    for directory, _, files in os.walk(folder):
        if any(f.endswith(".dcm") for f in files):
            names = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(directory)
            header = sitk.ImageFileReader()
            header.SetFileName(names[0])
            header.ReadImageInformation()
            yield header.GetMetaData("0010|0020").strip(), "CBCT" if header.GetMetaData("0008|0070").upper().startswith("ELEKTA") else "CT", names


if sys.argv[1] == "--labels":
    from segment import labels
    labels(Path(__file__).resolve().parent, "total", {"fixed": "fixed_CBCT.nii.gz", "moving": "moving_CT.nii.gz"})
    sys.exit()
uids = {}  # patient: its series
with urllib.request.urlopen(f"{TCIA}getSeries?Collection=Pelvic-Reference-Data&format=json", timeout=600) as response:
    for item in json.load(response):
        uids.setdefault(item["PatientID"], []).append(item["SeriesInstanceUID"])
pool = sorted(uids.keys() - LEFT_OUT)
if sys.argv[1] == "--pool":
    for name in pool:
        (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
files = {name: download_file(raw / name, PAGE + name, md5) for name, md5 in MD5.items()}
landmarks = zipfile.ZipFile(files["Landmark_Coordinates.zip"])
isocentre = {r["A"]: np.array([r["B"], r["C"], r["D"]]) for r in sheet(files["Isocenter_Coordinates_TCIA.xlsx"].read_bytes()) if str(r.get("A", "")).startswith("Pelvic")}
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
for patient in sys.argv[3:] or info["cases"] + info["development"]:
    if patient not in pool:
        raise SystemExit(f"{patient}: not a case of the pool (--pool)")
    found = {}
    for uid in uids[patient]:
        for owner, kind, names in series(tcia_series(raw, uid)):
            assert owner == patient and kind not in found, (patient, uid)
            found[kind] = names
    cbct, ct = (sitk.ReadImage(found[kind], sitk.sitkInt16) for kind in ("CBCT", "CT"))
    assert cbct.GetDirection() == ct.GetDirection() == (1, 0, 0, 0, 1, 0, 0, 0, 1), patient  # slice k counts from the feet
    folder = out / patient
    folder.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(cbct, str(folder / "fixed_CBCT.nii.gz"), True)
    sitk.WriteImage(ct, str(folder / "moving_CT.nii.gz"), True)
    rows = [r for r in sheet(landmarks.read(f"Landmark_Coordinates/{patient}.xlsx")) if isinstance(r.get("A"), float)]
    points = np.array([[r["A"], r["B"], r["C"], r["F"], r["G"], r["H"]] for r in rows])
    fixed = np.array([cbct.TransformContinuousIndexToPhysicalPoint((x - 1, y - 1, cbct.GetSize()[2] - z)) for x, y, z in points[:, :3]])
    centre = np.array(cbct.TransformContinuousIndexToPhysicalPoint([(n - 1) / 2 for n in cbct.GetSize()]))
    moving = np.array([cbct.TransformContinuousIndexToPhysicalPoint((x - 1, y - 1, 0)) for x, y, _ in points[:, 3:]]) - centre + isocentre[patient]
    moving[:, 2] = [ct.TransformContinuousIndexToPhysicalPoint((0, 0, ct.GetSize()[2] - z))[2] for z in points[:, 5]]
    np.savetxt(folder / "fixed_landmarks.csv", fixed, fmt="%.6f", delimiter=",")
    np.savetxt(folder / "moving_landmarks.csv", moving, fmt="%.6f", delimiter=",")
    print(patient, len(points), "landmarks", flush=True)
