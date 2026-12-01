"""LCTSC: native CT and RTSTRUCT of disjoint patients, from TCIA.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The provider's entire 24-patient Test split makes 12 same-site pairs; 20 other Train patients make ten development
pairs. The pool is the 30 pairs of its 60 patients: within each split and site, the patients in the order of
SHA256(2026:LCTSC:<patient>), two by two. The exact CT/RTSTRUCT series UIDs and every consumed DICOM byte are pinned
in source.json. NBIA needs no account.
For each selected patient:

- the CT is written as NIfTI as read, in 16-bit integers (Hounsfield units);
- the five contours are filled slice by slice on the CT's grid into one label map: 1 Heart, then 2 Esophagus, 3 Lung_L,
  4 Lung_R, 5 SpinalCord. A contour inside another would be a hole; on the pairs checked, the contours of a slice
  never overlap. Where two organs share a voxel, the higher number keeps it.

Needs pydicom, SimpleITK, numpy and requests.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import tcia_series

STRUCTURES = ("Heart", "Esophagus", "Lung_L", "Lung_R", "SpinalCord")
raw, out = Path(sys.argv[1]), Path(sys.argv[2])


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


sources = json.loads(Path(__file__).with_name("source.json").read_text())
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
groups = {}  # the patients of each split and site
for patient in sources:
    groups.setdefault(patient.rsplit("-", 1)[0], []).append(patient)
pairs = {}
for patients in groups.values():
    patients.sort(key=lambda patient: hashlib.sha256(f"2026:LCTSC:{patient}".encode()).hexdigest())
    for fixed, moving in zip(patients[::2], patients[1::2]):
        pairs[f"{fixed.removeprefix('LCTSC-')}_{moving.removeprefix('LCTSC-')}"] = (fixed, moving)
assert set(info["cases"] + info["development"]) <= pairs.keys()
if sys.argv[1] == "--pool":
    for name in pairs:
        (out / name).mkdir(parents=True, exist_ok=True)
    sys.exit()


def verified_series(patient: str, modality: str) -> Path:
    entry = sources[patient][modality]
    directory = tcia_series(raw, entry["uid"])
    actual = {str(path.relative_to(directory)): path for path in directory.rglob("*") if path.is_file()}
    expected = {row["file"]: row for row in entry["files"]}
    if actual.keys() != expected.keys():
        raise ValueError(f"{patient} {modality}: unexpected source files")
    for name, row in expected.items():
        path = actual[name]
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if path.stat().st_size != row["bytes"] or digest != row["sha256"]:
            raise ValueError(f"{patient} {modality}: source changed: {name}")
    return directory


for name in sys.argv[3:] or info["cases"] + info["development"]:
    if name not in pairs:
        raise ValueError(f"Not an LCTSC pair (--pool): {name}")
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    for side, patient in zip(("fixed", "moving"), pairs[name]):
        directory = verified_series(patient, "CT")
        image = sitk.ReadImage(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(directory)), sitk.sitkInt16)
        sitk.WriteImage(image, str(folder / f"{side}_CT.nii.gz"), True)
        rt_directory = verified_series(patient, "RTSTRUCT")
        rtstruct = pydicom.dcmread(next(rt_directory.glob("*.dcm")))
        referenced = rtstruct.ReferencedFrameOfReferenceSequence[0].RTReferencedStudySequence[0].RTReferencedSeriesSequence[0].SeriesInstanceUID
        if referenced != sources[patient]["CT"]["uid"]:
            raise ValueError(f"{patient}: RTSTRUCT references another CT")
        label = labels(rtstruct, image)
        sitk.WriteImage(label, str(folder / f"{side}_labels.nii.gz"), True)
        voxels = np.bincount(sitk.GetArrayViewFromImage(label).ravel(), minlength=6)[1:].tolist()
        print(name, patient, image.GetSize(), image.GetSpacing(), voxels, flush=True)
