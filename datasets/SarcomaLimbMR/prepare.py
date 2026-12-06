"""Soft-tissue-Sarcoma: one folder a patient, from TCIA (doi.org/10.7937/K9/TCIA.2015.7GO2GSKS).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Each of the 51 patients has one RT structure set drawn on its T2-weighted fat-saturated MR (RTstruct_T2FS, 26
patients) or its STIR MR (RTstruct_STIR, 25), the contours of an expert radiation oncologist; the structure sets on
the T1, the PET, the CT and the MR resampled to the PET (the Aligned_* series) were carried there by a rigid
registration and are not read. The structure set names the series it was drawn on: that series is written as NIfTI as
read (the scanner's values, its own grid and plane, axial, coronal or sagittal), image.nii.gz, after a check that its
slices are evenly spaced.

labels.nii.gz, on that grid: 1 GTV_Mass, the tumour without the oedema around it; 2 what GTV_Edema, the tumour with
that oedema (drawn for 32 patients), adds to it. Each contour is filled on its slice at the voxel centres, the
contours of one slice of a structure by the even-odd rule. No patient is dropped.

The pool is the 51 patients, listed by TCIA's NBIA API. The series come from that API, which needs no account, one
folder a series in RAW. Needs pydicom, SimpleITK, numpy and requests.
"""
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import TCIA, tcia_series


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


def mask(roi: pydicom.Dataset, image: sitk.Image) -> np.ndarray:
    array = np.zeros(image.GetSize()[::-1], bool)
    for contour in roi.ContourSequence:
        points = np.array([image.TransformPhysicalPointToContinuousIndex(p) for p in np.reshape(contour.ContourData, (-1, 3)).tolist()])
        k = round(points[0, 2])
        assert np.allclose(points[:, 2], k, atol=0.05) and 0 <= k < array.shape[0], points[0]
        fill(points[:, :2], array[k])
    return array


with urllib.request.urlopen(f"{TCIA}getSeries?Collection=Soft-tissue-Sarcoma&Modality=RTSTRUCT&format=json", timeout=600) as response:
    drawn = {s["PatientID"]: s["SeriesInstanceUID"] for s in json.load(response) if s["SeriesDescription"] in ("RTstruct_T2FS", "RTstruct_STIR")}

if sys.argv[1] == "--pool":
    for patient in drawn:
        (Path(sys.argv[2]) / patient).mkdir(parents=True, exist_ok=True)
    sys.exit()
raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for patient in sys.argv[3:] or info["cases"] + info["development"]:
    if patient not in drawn:
        raise SystemExit(f"{patient}: not a patient of the collection (--pool)")
    rtstruct = pydicom.dcmread(next(tcia_series(raw, drawn[patient]).glob("*.dcm")))
    (uid,) = [s.SeriesInstanceUID for f in rtstruct.ReferencedFrameOfReferenceSequence
              for st in f.RTReferencedStudySequence for s in st.RTReferencedSeriesSequence]
    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(tcia_series(raw, uid)), uid)
    image = sitk.ReadImage(files)
    slices = [image.TransformPhysicalPointToContinuousIndex([float(v) for v in pydicom.dcmread(f, stop_before_pixels=True).ImagePositionPatient]) for f in files]
    assert np.allclose(slices, [(0, 0, k) for k in range(len(files))], atol=0.01), f"{patient}: slices not evenly spaced"
    names = {r.ROINumber: r.ROIName for r in rtstruct.StructureSetROISequence}
    rois = {names[r.ReferencedROINumber]: mask(r, image) for r in rtstruct.ROIContourSequence}
    labels = np.where(rois["GTV_Mass"], 1, np.where(rois.get("GTV_Edema", False), 2, 0)).astype(np.uint8)
    result = sitk.GetImageFromArray(labels)
    result.CopyInformation(image)
    (out / patient).mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(out / patient / "image.nii.gz"), True)
    sitk.WriteImage(result, str(out / patient / "labels.nii.gz"), True)
    outside = int((rois["GTV_Mass"] & ~rois["GTV_Edema"]).sum()) if "GTV_Edema" in rois else None  # mass the oedema contour leaves out
    print(patient, rtstruct.SeriesDescription, image.GetSize(), np.round(image.GetSpacing(), 3).tolist(), image.GetPixelIDTypeAsString(),
          {n: int(m.sum()) for n, m in rois.items()}, "mass outside GTV_Edema:", outside, flush=True)
