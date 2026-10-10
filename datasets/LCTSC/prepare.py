"""LCTSC: one folder a pair of patients, from TCIA (doi.org/10.7937/K9/TCIA.2017.3R3FVZ08).

    python prepare.py RAW OUT [<pair> ...]

Each of the 60 patients has one planning CT and one RT structure set with the contours of five organs at risk. The
patient's name says the institution (Sx in LCTSC-Train-Sx-yyy and LCTSC-Test-Sx-yyy). The 20 patients of each
institution are put in the order of sha256("2026:LCTSC:<patient>") and paired two by two in that order: a pair joins
two patients of one institution, and is named after them without the collection's prefix, fixed first.

The series come from the NBIA API, which needs no account, one folder a series in RAW; the pairs are all 30, or the
ones named. For each patient:

- the CT is written as NIfTI as read, in 16-bit integers (Hounsfield units);
- the five contours are filled slice by slice on the CT's grid into one label map: 1 Heart, the organ whose centres
  the corpus puts together ("centre" in the descriptor), then in the order of their names 2 Esophagus, 3 Lung_L,
  4 Lung_R, 5 SpinalCord. A contour inside another would be a hole; on the pairs checked, the contours of a slice
  never overlap. Where two organs share a voxel, the higher number keeps it.

Needs pydicom, SimpleITK and numpy.
"""
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1/"
STRUCTURES = ("Heart", "Esophagus", "Lung_L", "Lung_R", "SpinalCord")
raw, out = Path(sys.argv[1]), Path(sys.argv[2])


def series(uid: str) -> Path:
    folder = raw / uid
    if not folder.exists():
        with urllib.request.urlopen(f"{API}getImage?SeriesInstanceUID={uid}", timeout=600) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        archive.extractall((raw / f"{uid}.part"))
        (raw / f"{uid}.part").rename(folder)
    return folder


def fill(polygon: np.ndarray, mask: np.ndarray) -> None:
    """Flip the pixels of a slice whose centres lie inside the polygon (i, j): a contour inside another is a hole."""
    lo = np.maximum(np.floor(polygon.min(0)).astype(int), 0)
    hi = np.minimum(np.ceil(polygon.max(0)).astype(int) + 1, mask.shape[::-1])
    j, i = np.mgrid[lo[1]:hi[1], lo[0]:hi[0]]
    x, y = i.reshape(-1, 1), j.reshape(-1, 1)
    x0, y0 = polygon[:, 0], polygon[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        crossings = ((y0 > y) != (y1 > y)) & (x < x0 + (y - y0) * (x1 - x0) / (y1 - y0))
    mask[lo[1]:hi[1], lo[0]:hi[0]] ^= (crossings.sum(1) % 2 == 1).reshape(j.shape)


def labels(rtstruct: pydicom.Dataset, image: sitk.Image) -> sitk.Image:
    number = {roi.ROIName: roi.ROINumber for roi in rtstruct.StructureSetROISequence}
    contours = {roi.ReferencedROINumber: roi.ContourSequence for roi in rtstruct.ROIContourSequence}
    label = np.zeros(image.GetSize()[::-1], np.uint8)
    for value, name in enumerate(STRUCTURES, 1):
        mask = np.zeros(label.shape, bool)
        for contour in contours[number[name]]:
            points = np.array([image.TransformPhysicalPointToContinuousIndex(p) for p in np.reshape(contour.ContourData, (-1, 3)).tolist()])
            k = round(points[0, 2])
            assert np.allclose(points[:, 2], k, atol=0.01) and 0 <= k < label.shape[0], (name, points[0])
            fill(points[:, :2], mask[k])
        label[mask] = value
    result = sitk.GetImageFromArray(label)
    result.CopyInformation(image)
    return result


with urllib.request.urlopen(f"{API}getSeries?Collection=LCTSC&format=json", timeout=600) as response:
    found = {(item["PatientID"], item["Modality"]): item["SeriesInstanceUID"] for item in json.load(response)}
patients = sorted({patient for patient, _ in found})
assert len(patients) == 60, f"{len(patients)} patients, not 60: the pairs depend on all of them"
pairs = {}
for site in ("S1", "S2", "S3"):
    group = sorted((p for p in patients if f"-{site}-" in p), key=lambda p: hashlib.sha256(f"2026:LCTSC:{p}".encode()).hexdigest())
    pairs.update({f"{a.removeprefix('LCTSC-')}_{b.removeprefix('LCTSC-')}": (a, b) for a, b in zip(group[::2], group[1::2])})

for name in sys.argv[3:] or sorted(pairs):
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    for side, patient in zip(("fixed", "moving"), pairs[name]):
        directory = series(found[patient, "CT"])
        image = sitk.ReadImage(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(directory)), sitk.sitkInt16)
        sitk.WriteImage(image, str(folder / f"{side}_CT.nii.gz"), True)
        rtstruct = pydicom.dcmread(next(series(found[patient, "RTSTRUCT"]).glob("*.dcm")))
        label = labels(rtstruct, image)
        sitk.WriteImage(label, str(folder / f"{side}_labels.nii.gz"), True)
        voxels = np.bincount(sitk.GetArrayViewFromImage(label).ravel(), minlength=6)[1:].tolist()
        print(name, patient, image.GetSize(), image.GetSpacing(), voxels, flush=True)
