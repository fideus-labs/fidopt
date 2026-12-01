"""Pancreatic-CT-CBCT-SEG: one folder a patient, from the collection's DICOM files (doi.org/10.7937/TCIA.ESHQ-4D90).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

RAW receives the series from TCIA's NBIA API, which needs no account, one folder a series: a patient's structure sets,
the planning CT and the first "Aligned" CBCT by series date (the API's metadata of the series); the RT doses, the
original CBCTs and the other aligned CBCT are not fetched. The pool is the collection's 40 patients, as the API lists
them. It needs pydicom, SimpleITK and requests.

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
import json
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import TCIA, tcia_series  # noqa: E402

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


with urllib.request.urlopen(f"{TCIA}getSeries?Collection=Pancreatic-CT-CBCT-SEG&format=json", timeout=600) as response:
    listing = json.load(response)
if sys.argv[1] == "--pool":
    for patient in {item["PatientID"] for item in listing}:
        (Path(sys.argv[2]) / patient).mkdir(parents=True, exist_ok=True)
    sys.exit()
raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())


def read(uid: str) -> sitk.Image:
    return sitk.ReadImage(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(tcia_series(raw, uid)), uid))


def dated(uid: str) -> datetime:
    """The series' date, its headers' SeriesDate, as the API's metadata gives it ("Sat Jul 28 00:00:00 UTC 2012")."""
    with urllib.request.urlopen(f"{TCIA}getSeriesMetaData?SeriesInstanceUID={uid}", timeout=600) as response:
        return datetime.strptime(json.load(response)[0]["Series Date"], "%a %b %d %H:%M:%S %Z %Y")


def referenced(structure_set: pydicom.Dataset) -> str:
    return structure_set.ReferencedFrameOfReferenceSequence[0].RTReferencedStudySequence[0].RTReferencedSeriesSequence[0].SeriesInstanceUID


for patient in sys.argv[3:] or info["cases"] + info["development"]:
    items = [item for item in listing if item["PatientID"] == patient]
    sets = [pydicom.dcmread(next(tcia_series(raw, item["SeriesInstanceUID"]).glob("*.dcm")))
            for item in items if item["Modality"] == "RTSTRUCT"]
    planned = next(s for s in sets if any(r.ROIName == "Stomach_duo_planCT" for r in s.StructureSetROISequence))
    dates = {item["SeriesInstanceUID"]: dated(item["SeriesInstanceUID"]) for item in items
             if item["Modality"] == "CT" and (item.get("SeriesDescription") or "").startswith("Aligned")}
    first = min(dates, key=dates.get)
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
    print(patient, dates[first].date(), flush=True)
