"""CC-Tumor-Heterogeneity: one folder a patient, from TCIA (doi.org/10.7937/ERZ5-QZ59).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases
    python prepare.py --labels OUT [CASE ...]   then their labels, by ../segment.py, its prostate taken out

Each of the 23 patients had pelvic MR before radiotherapy, 2 to 2.5 weeks into it and 4 to 5 weeks into it (two
times for CCTH-A06), and each MR time has one RT structure set drawn on its sagittal T2 series (on the axial one for
CCTH-B07's third). The first time is the fixed image, the second the moving one: the structure sets in the order of
their study dates, then the T2 series each one refers to, written as NIfTI as read (the scanner's values).

Each structure set holds two contours drawn by hand (ROIGenerationAlgorithm MANUAL), both named Ut-MRT2-Sag-<time>:
ROI 1, the larger, and ROI 2, inside it for the most part, which shrinks under treatment. Each is filled slice by
slice on the T2's grid, at the voxel centres, into a map of its own: ROI 2 into fixed_tumour.nii.gz and
moving_tumour.nii.gz (the other label set "tumour"), ROI 1 into fixed_uterus.nii.gz and moving_uterus.nii.gz (the
set "uterus"), 1 inside and 0 outside. Where a slice holds several contours of one ROI they are islands (none lies
inside another on any of the 68 structure sets), so the even-odd fill makes no hole. The centre of the tumour, the
centroid of its voxels in mm (LPS), is written as one landmark pair when both masks hold it: fixed_landmarks.csv and
moving_landmarks.csv, empty if a tumour were gone at the second time (each structure set holds a tumour contour).
No patient is dropped.

The series come from the NBIA API, which needs no account, one folder a series in RAW. The pool is the 23 patients,
those of the collection's structure sets as the API lists them. Needs pydicom, SimpleITK, numpy and requests.

The labels are TotalSegmentator's (task total_mr) on each image, written next to these files by --labels through
../segment.py, its KonfAI app. --labels then takes out its prostate (label 17), which these women do not have: the
network puts it on 19 of the 26 images built, on the tumour on some.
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
SETS = {"2": "tumour", "1": "uterus"}  # ROI number -> the label set it fills
PROSTATE = 17  # in TotalSegmentator's total_mr
raw, out = Path(sys.argv[1]), Path(sys.argv[2])
if sys.argv[1] == "--labels":
    from segment import labels
    out, patients = labels(Path(__file__).resolve().parent, "total_mr",
                           {"fixed": "fixed_T2.nii.gz", "moving": "moving_T2.nii.gz"})
    for patient in patients:
        for side in ("fixed", "moving"):
            path = out / patient / f"{side}_labels.nii.gz"
            sitk.WriteImage(sitk.ChangeLabel(sitk.ReadImage(str(path)), {PROSTATE: 0}), str(path), True)
    sys.exit()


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


def centres(path: Path) -> dict[int, list[float]]:
    shapes = sitk.LabelShapeStatisticsImageFilter()
    shapes.Execute(sitk.ReadImage(str(path), sitk.sitkUInt8))
    return {k: list(shapes.GetCentroid(k)) for k in shapes.GetLabels()}


def mask(roi: pydicom.Dataset, image: sitk.Image) -> sitk.Image:
    array = np.zeros(image.GetSize()[::-1], bool)
    for contour in roi.ContourSequence:
        points = np.array([image.TransformPhysicalPointToContinuousIndex(p) for p in np.reshape(contour.ContourData, (-1, 3)).tolist()])
        k = round(points[0, 2])
        assert np.allclose(points[:, 2], k, atol=0.05) and 0 <= k < array.shape[0], points[0]
        fill(points[:, :2], array[k])
    result = sitk.GetImageFromArray(array.astype(np.uint8))
    result.CopyInformation(image)
    return result


structures = {}  # patient -> [(study date, RTSTRUCT series)]
with urllib.request.urlopen(f"{API}getSeries?Collection=CC-Tumor-Heterogeneity&Modality=RTSTRUCT&format=json", timeout=600) as response:
    for item in json.load(response):
        structures.setdefault(item["PatientID"], []).append((item["StudyDate"], item["SeriesInstanceUID"]))
if sys.argv[1] == "--pool":
    for patient in structures:
        (out / patient).mkdir(parents=True, exist_ok=True)
    sys.exit()

info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for patient in sys.argv[3:] or info["cases"] + info["development"]:
    folder = out / patient
    folder.mkdir(parents=True, exist_ok=True)
    for side, (date, uid) in zip(("fixed", "moving"), sorted(structures[patient])):
        rtstruct = pydicom.dcmread(next(tcia_series(raw, uid).glob("*.dcm")))
        (t2_uid,) = [s.SeriesInstanceUID for f in rtstruct.ReferencedFrameOfReferenceSequence
                     for st in f.RTReferencedStudySequence for s in st.RTReferencedSeriesSequence]
        t2 = sitk.ReadImage(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(tcia_series(raw, t2_uid)), t2_uid))
        sitk.WriteImage(t2, str(folder / f"{side}_T2.nii.gz"), True)
        voxels = {}
        for roi in rtstruct.ROIContourSequence:
            label = mask(roi, t2)
            sitk.WriteImage(label, str(folder / f"{side}_{SETS[str(roi.ReferencedROINumber)]}.nii.gz"), True)
            voxels[SETS[str(roi.ReferencedROINumber)]] = int(sitk.GetArrayViewFromImage(label).sum())
        assert voxels.keys() == set(SETS.values()), (patient, side, voxels)
        print(patient, side, date[:10], t2.GetSize(), np.round(t2.GetSpacing(), 3).tolist(), voxels, flush=True)
    fixed, moving = centres(folder / "fixed_tumour.nii.gz"), centres(folder / "moving_tumour.nii.gz")
    both = sorted(fixed.keys() & moving.keys())
    for side, points in (("fixed", fixed), ("moving", moving)):
        np.savetxt(folder / f"{side}_landmarks.csv", np.array([points[k] for k in both]).reshape(-1, 3), fmt="%.17g", delimiter=",")
