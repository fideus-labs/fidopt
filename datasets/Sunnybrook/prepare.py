"""Sunnybrook Cardiac Data: one folder a patient, from the Cardiac Atlas Project's files
(https://www.cardiacatlas.org/sunnybrook-cardiac-data/: SCD_IMAGES_01.zip to SCD_IMAGES_05.zip, scd_manualcontours.zip
and scd_patientdata.csv, direct links, no account).

    python prepare.py RAW OUT CASE...

RAW holds those files, CASE is a patient as the contours name it (SC-HF-I-01). Needs pydicom, numpy and SimpleITK.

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
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

SERIES = {"SC-N-05": "unnamed_4"}

raw, out, wanted = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
cap = {row["OriginalID"]: row["PatientID"] for row in csv.DictReader(open(raw / "scd_patientdata.csv", encoding="utf-8-sig"))}
contours = zipfile.ZipFile(raw / "scd_manualcontours.zip")
archives = [zipfile.ZipFile(p) for p in sorted(raw.glob("SCD_IMAGES_*.zip"))]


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
    for archive in archives:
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
