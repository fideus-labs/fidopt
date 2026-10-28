"""Pancreatic-CT-CBCT-SEG: one folder a patient, from the collection's DICOM files (doi.org/10.7937/TCIA.ESHQ-4D90).

    python prepare.py DICOM OUT

DICOM holds the collection's files in any layout: TCIA's Data Retriever, or each series fetched through the NBIA API
without an account (services.cancerimagingarchive.net/nbia-api/services/v1/getImage?SeriesInstanceUID=...). The
planning CT, the "Aligned" CBCTs and the structure sets are needed; the RT doses and the original CBCTs are not. It
needs pydicom and SimpleITK.

The pair is the planning CT (fixed) and the first of the patient's two CBCTs by date (moving), as the provider
delivers it: aligned rigidly on an implanted fiducial marker or a stent, then resampled onto the CT's grid. The images
are written as they are read, the CBCT as 16-bit integers, which hold all its values, and with the CT's header, which
its own matches to a micrometre (it is written with fewer digits).

The labels are the radiation oncologists' contours, filled at the voxel centres: 1 the stomach with the first two
segments of the duodenum, 2 the rest of the small bowel (2 where the two overlap, by a few voxels). The two maps are drawn to different extents (on the CBCT the
dataset says only inside the volume of interest, the low-dose PTV plus 1 cm; on the planning CT up to 2 cm past it),
and the dataset's authors compute the overlap inside that volume. Both maps are cut to it (the planning CT's
structure "ROI") and to the slices the CBCT covers, which that volume overruns on some patients.
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

LABELS = {"Stomach_duo": 1, "Bowel_sm": 2}


def fill(polygon: np.ndarray, shape: tuple) -> np.ndarray:
    """The pixels of a (rows, columns) slice whose centre lies inside the polygon, given in (column, row) indices."""
    out = np.zeros(shape, bool)
    low = np.maximum(np.floor(polygon.min(0)).astype(int), 0)
    high = np.minimum(np.ceil(polygon.max(0)).astype(int), np.array(shape[::-1]) - 1)
    if (high < low).any():
        return out
    rows, columns = np.mgrid[low[1]:high[1] + 1, low[0]:high[0] + 1].astype(float)
    inside = np.zeros(rows.shape, bool)
    for (xa, ya), (xb, yb) in zip(polygon, np.roll(polygon, -1, 0)):  # even-odd rule: count the edges crossed
        if ya != yb:
            crosses = (ya > rows) != (yb > rows)
            inside ^= crosses & (columns < xa + (rows - ya) * (xb - xa) / (yb - ya))
    out[low[1]:high[1] + 1, low[0]:high[0] + 1] = inside
    return out


def masks(structures: pydicom.Dataset, image: sitk.Image) -> dict[str, np.ndarray]:
    """{structure name: its (z, y, x) mask on the image's grid}; contours of one slice combine by the even-odd rule."""
    names = {r.ROINumber: r.ROIName for r in structures.StructureSetROISequence}
    out = {}
    for roi in structures.ROIContourSequence:
        mask = np.zeros(image.GetSize()[::-1], bool)
        for contour in getattr(roi, "ContourSequence", []):
            points = np.array(contour.ContourData, float).reshape(-1, 3)
            index = np.array([image.TransformPhysicalPointToContinuousIndex(p) for p in points.tolist()])
            k = int(round(index[:, 2].mean()))
            if 0 <= k < mask.shape[0]:
                mask[k] ^= fill(index[:, :2], mask.shape[1:])
        out[names[roi.ReferencedROINumber]] = mask
    return out


def labels(found: dict[str, np.ndarray], suffix: str, inside: np.ndarray, image: sitk.Image) -> sitk.Image:
    array = np.zeros(inside.shape, np.uint8)
    for name, value in LABELS.items():
        array[found[f"{name}_{suffix}"] & inside] = value
    out = sitk.GetImageFromArray(array)
    out.CopyInformation(image)
    return out


source, out = Path(sys.argv[1]), Path(sys.argv[2])
series, info, structures = defaultdict(list), {}, defaultdict(list)
for path in sorted(source.rglob("*.dcm")):
    header = pydicom.dcmread(path, stop_before_pixels=True)
    if header.Modality == "CT":
        series[header.SeriesInstanceUID].append(path)
        info[header.SeriesInstanceUID] = header.PatientID, header.get("SeriesDescription", ""), header.SeriesDate
    elif header.Modality == "RTSTRUCT":
        structures[header.PatientID].append(pydicom.dcmread(path))


def read(uid: str) -> sitk.Image:
    return sitk.ReadImage(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(series[uid][0].parent), uid))


def referenced(structure_set: pydicom.Dataset) -> str:
    return structure_set.ReferencedFrameOfReferenceSequence[0].RTReferencedStudySequence[0].RTReferencedSeriesSequence[0].SeriesInstanceUID


for patient, sets in sorted(structures.items()):
    planned = next(s for s in sets if any(r.ROIName == "Stomach_duo_planCT" for r in s.StructureSetROISequence))
    first = min((uid for uid, (p, description, _) in info.items() if p == patient and description.startswith("Aligned")),
                key=lambda uid: info[uid][2])
    ct, cbct = read(referenced(planned)), read(first)
    if ct.GetSize() != cbct.GetSize() or not np.allclose(ct.GetOrigin() + ct.GetSpacing() + ct.GetDirection(),
                                                         cbct.GetOrigin() + cbct.GetSpacing() + cbct.GetDirection(), atol=1e-3):
        raise SystemExit(f"{patient}: the aligned CBCT is not on the planning CT's grid")
    cbct.CopyInformation(ct)  # the same grid, its header written to fewer digits
    on_ct, on_cbct = masks(planned, ct), masks(next(s for s in sets if referenced(s) == first), cbct)
    values = sitk.GetArrayViewFromImage(cbct)
    inside = on_ct["ROI"] & (values > -1000).any((1, 2))[:, None, None]  # the volume of interest, in the CBCT's slices
    folder = out / patient
    folder.mkdir(parents=True, exist_ok=True)
    assert -32768 <= values.min() and values.max() <= 32767
    sitk.WriteImage(ct, str(folder / "ct.nii.gz"), True)
    sitk.WriteImage(sitk.Cast(cbct, sitk.sitkInt16), str(folder / "cbct.nii.gz"), True)
    sitk.WriteImage(labels(on_ct, "planCT", inside, ct), str(folder / "ct_labels.nii.gz"), True)
    sitk.WriteImage(labels(on_cbct, "CBCT", inside, cbct), str(folder / "cbct_labels.nii.gz"), True)
    print(patient, info[first][1], info[first][2], flush=True)
