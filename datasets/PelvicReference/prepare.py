"""Pelvic-Reference-Data: one folder a patient, from the TCIA collection (doi.org/10.7937/TCIA.2019.WOSKQ5OO).

    python prepare.py DICOM Landmark_Coordinates.zip Isocenter_Coordinates_TCIA.xlsx OUT      (SimpleITK)

DICOM holds the patients' series, each in its own folder at any depth: the TCIA Data Retriever's tree, or the zips of
services.cancerimagingarchive.net/nbia-api/services/v1/getImage?SeriesInstanceUID=... unpacked one a folder (no
account). The two spreadsheets are on the collection's page. A patient has two series, both of modality CT: the
planning CT and the Elekta XVI CBCT, told apart by the manufacturer (patient 016's CT is named "New_CBCT").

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

The labels are then made on both images: segment.py total OUT fixed_CBCT.nii.gz moving_CT.nii.gz CASE ...
"""
import io
import os
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import SimpleITK as sitk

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


dicom, out = Path(sys.argv[1]), Path(sys.argv[4])
landmarks = zipfile.ZipFile(sys.argv[2])
isocentre = {r["A"]: np.array([r["B"], r["C"], r["D"]]) for r in sheet(Path(sys.argv[3]).read_bytes()) if str(r.get("A", "")).startswith("Pelvic")}
found = {}
for patient, kind, names in series(dicom):
    found.setdefault(patient, {})[kind] = names
for patient in sorted(found.keys() - LEFT_OUT):
    cbct, ct = (sitk.ReadImage(found[patient][kind], sitk.sitkInt16) for kind in ("CBCT", "CT"))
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
