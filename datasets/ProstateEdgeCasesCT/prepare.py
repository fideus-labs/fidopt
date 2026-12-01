"""Prostate-Anatomical-Edge-Cases: one folder a patient, from TCIA (doi.org/10.7937/QSTF-ST65, CC BY 4.0).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Each of the 131 patients has one radiotherapy simulation CT of the pelvis and one RT structure set on it, exported
from ARIA, with five contours drawn by hand (ROIGenerationAlgorithm MANUAL): Prostate, Bladder, Rectum,
Femur_Head_L and Femur_Head_R (AEC-101's also holds a BODY, left out). The pool is the 123 patients the NBIA API lists
once BROKEN is out. The series come from the NBIA API, which needs no account, one folder a series in RAW: the
structure set, then the CT it refers to. In each patient folder of OUT:

- image.nii.gz: the CT as read, in Hounsfield units, 16 bits. A series that is not axial or whose slices are unevenly
  spaced stops the script.
- labels.nii.gz: the contours filled slice by slice on the CT's grid, at the voxel centres, into one label map
  (LABELS): 1 Prostate, 2 Bladder, 3 Rectum, 4 Femur_Head_L, 5 Femur_Head_R. A contour inside another of its
  structure is a hole. Where two structures share a voxel, the lower number keeps it: the prostate over the bladder
  and the rectum. A contour off the CT's slices stops the script. A femoral head without contours is left out of the
  map: on five patients with a hip arthroplasty the head on the operated side is the prosthesis, and no head was drawn
  there (AEC-010, 012 and 027 on the right, 037 and 106 on the left; AEC-020 and 111, on the left, are not listed
  among the arthroplasties).
- ignore.nii.gz: 1 on the slices below the lowest labelled one, 0 elsewhere. The femoral heads stop on a plane that
  cuts the femurs, about the lesser trochanters, and the CT runs further down: below the lowest structure nothing is
  annotated, the femoral shafts included, which a method that segments the whole femur would otherwise be charged for.

Left out (BROKEN): the eight patients whose structure set holds a prostate or a rectum without a single contour,
an organ every pelvic CT of a prostate patient shows, which a method that segments it would be scored a false positive
for. AEC-072's Rectum also holds 178 cc where the provider's paper gives 39 cc.

Needs pydicom, SimpleITK, numpy and requests.
"""
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import tcia_series

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1/"
LABELS = {"Prostate": 1, "Bladder": 2, "Rectum": 3, "Femur_Head_L": 4, "Femur_Head_R": 5}
BROKEN = {p: "its Rectum has no contour" for p in ("Prostate-AEC-009", "Prostate-AEC-116", "Prostate-AEC-117", "Prostate-AEC-119",
                                                  "Prostate-AEC-125", "Prostate-AEC-127", "Prostate-AEC-134")}
BROKEN["Prostate-AEC-072"] = "its Prostate has no contour"
AXIAL = [1, 0, 0, 0, 1, 0]

with urllib.request.urlopen(f"{API}getSeries?Collection=Prostate-Anatomical-Edge-Cases&format=json", timeout=600) as response:
    series = {(item["PatientID"], item["Modality"]): item for item in json.load(response)}
patients = sorted({p for p, _ in series})
assert len(patients) == 131, f"{len(patients)} patients, not 131: the collection changed"
if sys.argv[1] == "--pool":
    for name in patients:
        if name not in BROKEN:
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    sys.exit()
raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())


def ct(uid: str) -> sitk.Image:
    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(tcia_series(raw, uid)), uid)
    headers = [pydicom.dcmread(f, stop_before_pixels=True) for f in files]
    assert all(np.allclose(np.abs(np.array(h.ImageOrientationPatient, float)), AXIAL, atol=1e-4) for h in headers), f"{uid}: not axial"
    steps = np.diff([float(h.ImagePositionPatient[2]) for h in headers])
    assert ((steps > 0).all() or (steps < 0).all()) and np.ptp(steps) < 1e-3, f"{uid}: slices not evenly spaced"
    image = sitk.ReadImage(files)
    if image.GetPixelID() != sitk.sitkInt16:
        values = sitk.GetArrayViewFromImage(image)
        assert values.min() >= -32768 and values.max() <= 32767 and (values == np.round(values)).all(), uid
        image = sitk.Cast(image, sitk.sitkInt16)
    return image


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


def labels(rtstruct: pydicom.Dataset, image: sitk.Image) -> tuple[sitk.Image, dict]:
    """The label map, and the voxels each pair of structures shares."""
    names = {roi.ROINumber: roi.ROIName for roi in rtstruct.StructureSetROISequence}
    masks = {}
    for roi in rtstruct.ROIContourSequence:
        name = names[roi.ReferencedROINumber]
        if name not in LABELS or not roi.get("ContourSequence"):
            continue
        mask = np.zeros(image.GetSize()[::-1], bool)
        for contour in roi.ContourSequence:
            points = np.array([image.TransformPhysicalPointToContinuousIndex(p) for p in np.reshape(contour.ContourData, (-1, 3)).tolist()])
            k = round(points[0, 2])
            assert np.allclose(points[:, 2], k, atol=0.01) and 0 <= k < len(mask), (name, points[0])
            fill(points[:, :2], mask[k])
        masks[name] = mask
    assert {"Prostate", "Bladder", "Rectum"} <= masks.keys(), sorted(masks)
    shared = {f"{a}/{b}": int((masks[a] & masks[b]).sum()) for a in masks for b in masks if LABELS[a] < LABELS[b] and (masks[a] & masks[b]).any()}
    array = np.zeros(image.GetSize()[::-1], np.uint8)
    for name in sorted(masks, key=LABELS.get, reverse=True):
        array[masks[name]] = LABELS[name]
    result = sitk.GetImageFromArray(array)
    result.CopyInformation(image)
    return result, shared


def ignore(label: sitk.Image) -> sitk.Image:
    """1 on the slices below the lowest labelled one (towards the feet), 0 elsewhere."""
    array = sitk.GetArrayViewFromImage(label)
    held = np.nonzero(array.reshape(len(array), -1).any(1))[0]
    out = np.zeros(array.shape, np.uint8)
    if label.GetDirection()[8] > 0:  # slice 0 at the feet
        out[:held[0]] = 1
    else:
        out[held[-1] + 1:] = 1
    result = sitk.GetImageFromArray(out)
    result.CopyInformation(label)
    return result


for name in sys.argv[3:] or info["cases"] + info["development"]:
    if name in BROKEN:
        raise SystemExit(f"{name}: left out, {BROKEN[name]}")
    rtstruct = pydicom.dcmread(next(tcia_series(raw, series[name, "RTSTRUCT"]["SeriesInstanceUID"]).glob("*.dcm")))
    (uid,) = [s.SeriesInstanceUID for f in rtstruct.ReferencedFrameOfReferenceSequence
              for st in f.RTReferencedStudySequence for s in st.RTReferencedSeriesSequence]
    assert uid == series[name, "CT"]["SeriesInstanceUID"], name
    image = ct(uid)
    label, shared = labels(rtstruct, image)
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
    sitk.WriteImage(label, str(folder / "labels.nii.gz"), True)
    below = ignore(label)
    sitk.WriteImage(below, str(folder / "ignore.nii.gz"), True)
    ml = np.bincount(sitk.GetArrayViewFromImage(label).ravel(), minlength=6)[1:] * np.prod(image.GetSpacing()) / 1000
    print(name, image.GetSize(), [round(s, 4) for s in image.GetSpacing()], np.round(image.GetDirection(), 3).tolist()[::4],
          dict(zip(LABELS, ml.round(1).tolist())), "shared voxels", shared,
          int(sitk.GetArrayViewFromImage(below)[:, 0, 0].sum()), "slices ignored", flush=True)
