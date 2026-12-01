"""Sunnybrook Cardiac Data: one folder a patient, from the Cardiac Atlas Project's files
(https://www.cardiacatlas.org/sunnybrook-cardiac-data/: SCD_IMAGES_01.zip to SCD_IMAGES_05.zip, scd_manualcontours.zip
and scd_patientdata.csv, direct links, no account).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A case is a patient as the contours name it (SC-HF-I-01); the pool is the 45 patients of scd_patientdata.csv. The files
are downloaded whole to RAW, once, from the page's links (its file server answers no range request), and checked
against the MD5 pinned in FILES: the spreadsheet, the contours and the image archive that holds the patient
(SCD_IMAGES_01.zip holds SCD0000101 to SCD0000901, each next archive the next ten patients). Needs pydicom, numpy,
SimpleITK and requests.

The contours number the images of the short-axis cine series of the 2009 challenge (IM-0001-<n>-icontour-manual.txt).
The archives hold each patient's whole study under its CAP name (the spreadsheet maps SC-HF-I-1 to SCD0000101), that
series being its largest CINESAX_<k> folder, or unnamed_4 for SC-N-05, whose CINESAX_13 repeats 7 of its 8 slices
later in the session (on all 45 patients the blood pool under the end-diastolic contours is 1.6 to 4 times brighter
than the myocardium in that series). Image <n> of the contours is instance <n> of the series, 20 frames a slice location:
frame (n - 1) % 20 of location (n - 1) // 20. SC-HYP-37's series lacks instances 95 and 98, on no contoured frame.

The fixed image is the frame the cardiologist contoured with the epicardium (end diastole), the moving image the frame
contoured without it (end systole): that frame of every slice location, stacked on the slices' own grid, values as
stored. The labels are 1 inside the endocardial contour of each contoured slice of that frame (the blood pool, the
papillary muscles and trabeculations included, as the challenge drew it); a pixel is in when its centre is, the
contour points being x = column, y = row in pixels. The epicardium is contoured at end diastole only (on all 45
patients), so the myocardium is not a label; the papillary contours are not used.
"""
import csv
import io
import json
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pydicom
import requests
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import download_file

SERIES = {"SC-N-05": "unnamed_4"}
URL = "https://www.cardiacatlas.org/share/download.php?id={}&token={}&download"
#: file -> the page's link to it (file id, public token) and its MD5, read on 2026-11-10
FILES = {"scd_patientdata.csv": (66, "Y1D66ieUdbXFlqmZ4icHJheJy44MXUPY", "afa77378f4e4244d66f749cf45ebf7b7"),
         "scd_manualcontours.zip": (61, "gFjv8psvCQu2vDYldUW9TYUIDic11fDt", "4851fa5af2e6e0154155f6bda97f7453"),
         "SCD_IMAGES_01.zip": (98, "kUVtCTMzfjlHwunzFYST7yNGFnlUtV7W", "b39defc0e9485af1247ec728518fd9b4"),
         "SCD_IMAGES_02.zip": (99, "2euh4WH03DynHi9Y5elb2HSWJaJIeWER", "4462c68201dcbd339d99e2a98732c643"),
         "SCD_IMAGES_03.zip": (100, "eT37AbXslu1JQp1GSZy2BmmWzWmXDdfx", "8e67bd28df77dec365a804cbe6fd2193"),
         "SCD_IMAGES_04.zip": (101, "Qn0dY2lHTyTIBF5qNHRkbHdUSnWnS4Yy", "f70f38c7e1b0426bfe7db1320deaa7db"),
         "SCD_IMAGES_05.zip": (102, "nYALJl6kS6cj5jgK9R8CKDpgQwZn1pm3", "e67d046d62311a98bbf6e1857e72021c")}

if sys.argv[1] == "--pool":
    reply = requests.get(URL.format(*FILES["scd_patientdata.csv"][:2]), timeout=300)
    reply.raise_for_status()
    for row in csv.DictReader(io.StringIO(reply.content.decode("utf-8-sig"))):
        (Path(sys.argv[2]) / re.sub(r"-(\d)$", r"-0\1", row["OriginalID"])).mkdir(parents=True, exist_ok=True)
    sys.exit()
raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
wanted = sys.argv[3:] or info["cases"] + info["development"]


def source(name: str) -> Path:
    file, token, md5 = FILES[name]
    return download_file(raw / name, URL.format(file, token), md5)


cap = {row["OriginalID"]: row["PatientID"] for row in csv.DictReader(open(source("scd_patientdata.csv"), encoding="utf-8-sig"))}
contours = zipfile.ZipFile(source("scd_manualcontours.zip"))


def inside(points: np.ndarray, shape) -> np.ndarray:
    """The pixels whose centre lies inside the closed polygon (even-odd rule)."""
    y, x = (a.ravel().astype(float) for a in np.indices(shape))
    mask = np.zeros(x.size, bool)
    for (x0, y0), (x1, y1) in zip(points, np.roll(points, -1, 0)):
        mask ^= ((y0 > y) != (y1 > y)) & (x < x0 + (y - y0) * (x1 - x0) / (y1 - y0 if y1 != y0 else 1))
    return mask.reshape(shape)


for case in wanted:
    patient = cap[re.sub(r"-0(\d+)$", r"-\1", case)]
    drawn = defaultdict(dict)  # image number -> {"i": points, "o": points, ...}
    for name in contours.namelist():
        match = re.fullmatch(rf"SCD_ManualContours/{case}/contours-manual/IRCCI-expert/IM-0001-(\d+)-(\w+?)contour-manual\.txt", name)
        if match:
            drawn[int(match[1])][match[2]] = np.loadtxt(io.BytesIO(contours.read(name)), ndmin=2)
    folders = defaultdict(list)  # (archive, series folder) -> files
    for archive in [zipfile.ZipFile(source(f"SCD_IMAGES_{int(patient[3:8]) // 10 + 1:02d}.zip"))]:
        for name in archive.namelist():
            if name.startswith(f"{patient}/") and name.endswith(".dcm"):
                folders[archive, name.split("/")[1]].append(name)
    archive, series = max((k for k in folders if k[1] == SERIES[case]) if case in SERIES else
                          (k for k in folders if k[1].startswith("CINESAX_")), key=lambda k: len(folders[k]))
    images = {}
    for name in folders[archive, series]:
        header = pydicom.dcmread(io.BytesIO(archive.read(name)), stop_before_pixels=True)
        images[int(header.InstanceNumber)] = (name, header)
    first = next(iter(images.values()))[1]
    row, column = np.array(first.ImageOrientationPatient, float).reshape(2, 3)
    normal = np.cross(row, column)
    locations = defaultdict(dict)  # position along the normal -> {frame: instance number}
    for number, (_, header) in images.items():
        locations[round(float(np.dot(header.ImagePositionPatient, normal)), 1)][(number - 1) % 20] = number
    positions = sorted(locations)
    frame = {n: k for p in positions for k, n in locations[p].items()}
    steps = np.diff(positions)
    assert np.ptp(steps) < 0.1 and all(len({(n - 1) // 20 for n in locations[p].values()}) == 1 for p in positions), f"{case}: irregular stack"
    phases = {"fixed": {frame[n] for n, c in drawn.items() if "o" in c},
              "moving": {frame[n] for n, c in drawn.items() if "o" not in c}}
    assert all(len(v) == 1 for v in phases.values()), f"{case}: contours on several frames of a phase {phases}"
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    spacing = [float(first.PixelSpacing[1]), float(first.PixelSpacing[0]), float(steps.mean())]
    for side, (k,) in phases.items():
        numbers = [locations[p][k] for p in positions]
        pixels = [pydicom.dcmread(io.BytesIO(archive.read(images[n][0]))).pixel_array for n in numbers]
        labels = [inside(drawn[n]["i"], a.shape) if "i" in drawn.get(n, {}) else np.zeros(a.shape, bool) for n, a in zip(numbers, pixels)]
        for array, name in ((np.stack(pixels), f"{side}_MR.nii.gz"), (np.stack(labels).astype(np.uint8), f"{side}_labels.nii.gz")):
            image = sitk.GetImageFromArray(array)
            image.SetSpacing(spacing)
            image.SetOrigin([float(v) for v in images[numbers[0]][1].ImagePositionPatient])
            image.SetDirection(np.column_stack([row, column, normal]).ravel().tolist())
            sitk.WriteImage(image, str(folder / name), True)
    print(case, patient, series, f"slices {len(positions)} x {spacing[2]:.2f} mm (thickness {first.SliceThickness})",
          f"frames ED {phases['fixed']} ES {phases['moving']}", flush=True)
