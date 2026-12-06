"""CPTAC-PDA-Tumor-Annotations: one folder a patient, from TCIA (doi.org/10.7937/BW9V-BX61 on the images of
doi.org/10.7937/K9/TCIA.2018.SC20FO18, both CC BY 4.0).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The annotations are RT structure sets, one a lesion and a series: the contours of the lesion, drawn in the axial
plane, with the organ it lies in as its name ("PANCREAS - 1", "LIVER - 2"); a twin set holds its seed point and is not
read. TCIA's metadata report (REPORT, a CSV) lists them with the series each was drawn on.

A case is a patient: the CT series that holds a contour of the primary tumour (a lesion named after the pancreas or the
pancreatic duct), at the time point before treatment, in the earliest such examination, the series with the most images,
then the highest series number. Each contour names the image it was drawn on. A series that holds several acquisitions
one after the other (each pass with its own contours) gives the stack of evenly spaced slices that holds the most of the
tumour's contours whole, then the longest; a series without such a stack of 20 slices (a few key images), or not axial,
is passed over for the next in that order. The pool is every patient with one, but those the corpus holds elsewhere
(LEFT_OUT) and those whose series cannot be read as a volume (UNUSABLE, found on the cases drawn: the others are read
when they are drawn); --pool also prints each patient and its scanner's maker, the draw's strata. The annotators drew at
most five target lesions a scan and two an organ: the primary tumour is always one of them, the metastases and nodes are
not all drawn, so only the primary tumour is written.

The series come from the NBIA API, which needs no account, one folder a series in RAW. In each patient folder of OUT:

- image.nii.gz: the series, or its stack, as read: a CT in Hounsfield units (16 bits), axial, its geometry from the
  slices' own positions.
- labels.nii.gz, on that grid: 1 in the primary tumour, 0 elsewhere. Each contour is filled on the slice it names,
  where it must lie, at the voxel centres, the contours of one lesion on one slice by the even-odd rule.

The same script prepares the corpus's other CPTAC annotation sets, which call main() with their own collection.
Needs pydicom, SimpleITK, numpy and requests.
"""
import csv
import io
import json
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import TCIA, tcia_series

REPORT = "https://www.cancerimagingarchive.net/wp-content/uploads/Metadata_Report_CPTAC_PDA_2025_10_20-1.csv"
MINIMUM = 20  # slices: fewer are a few key images, not an examination
UNUSABLE = {"C3L-03639": "its one annotated CT series is 27 key images, unevenly spaced"}
LEFT_OUT = {"C3L-03348": "TotalSegMR's development image s0359 is this patient's MR series 'WATER: Ax LAVA-Flex T1'"}


def organ(tracking: str) -> str:
    """'PANCREAS - 1' is the first target lesion of the pancreas."""
    return re.sub(r"\s*-\s*\d+$", "", tracking).strip()


def cases(collection: str, report: str, primary: tuple[str, ...], modality: str, left_out=()) -> dict[str, dict]:
    """patient: its series that hold the primary tumour, the preferred one first, each with the structure sets of the
    tumour on it and its other target lesions."""
    with urllib.request.urlopen(f"{TCIA}getSeries?Collection={collection}&format=json", timeout=600) as response:
        about = {s["SeriesInstanceUID"]: s for s in json.load(response)}
    with urllib.request.urlopen(urllib.request.Request(report, headers={"User-Agent": "prepare.py"}), timeout=600) as response:
        rows = list(csv.DictReader(io.StringIO(response.read().decode("utf-8-sig"))))
    series: dict[str, list[dict]] = {}
    for row in rows:
        if row["Annotation Type"] == "Segmentation" and row["ReferencedSeriesModality"] == modality:
            series.setdefault(row["ReferencedSeriesInstanceUID"], []).append(row)
    found: dict[str, dict] = {}
    for uid, drawn in series.items():
        tumour = [row for row in drawn if organ(row["Tracking ID"]) in primary]
        patient = drawn[0]["PatientID"]
        if not tumour or patient in left_out:
            continue
        assert about[uid]["PatientID"] == patient and len({row["ClinicalTrialTimePointID"] for row in drawn}) == 1, uid
        order = (drawn[0]["ClinicalTrialTimePointID"] != "Pre-Dose", about[uid]["StudyDate"], -about[uid]["ImageCount"],
                 -int(about[uid].get("SeriesNumber") or 0), uid)
        found.setdefault(patient, []).append({"order": order, "series": uid, "about": about[uid], "tumour": tumour,
                                              "others": [row for row in drawn if row not in tumour]})
    return {patient: sorted(series, key=lambda s: s["order"]) for patient, series in found.items()}


def read(raw: Path, uid: str, modality: str, drawn: list[set[str]]) -> tuple[sitk.Image, dict[str, int]]:
    """The stack of the series the lesions were drawn on (``drawn``: the SOP instance UIDs of the images each lesion's
    contours name), and each image's slice in it. A series may hold several acquisitions one after the other (two
    passes over the same levels, each with its own contours; a few key images): its images, in the order of their
    instance numbers, are cut where the step between two changes, and the piece of at least MINIMUM slices that
    holds the most lesions whole, then the longest, is the case's image. The
    geometry comes from the slices' own positions (ITK turns the third axis over when a header gives a negative
    SpacingBetweenSlices), the slices put in the order of their normal."""
    headers = sorted((pydicom.dcmread(f, stop_before_pixels=True) for f in tcia_series(raw, uid).glob("*.dcm")), key=lambda h: int(h.InstanceNumber))
    headers = [h for h in headers if h.SeriesInstanceUID == uid]
    positions = np.array([[float(v) for v in h.ImagePositionPatient] for h in headers])
    steps = np.diff(positions, axis=0)
    cuts = [0] + [i + 1 for i in range(1, len(steps)) if not np.allclose(steps[i], steps[i - 1], atol=0.02)] + [len(headers)]
    # a cut leaves the image before it at the head of a piece of its own or at the tail of the last: both are tried
    pieces = [list(range(lo, hi)) for lo, hi in zip(cuts, cuts[1:])]
    pieces += [piece[1:] for piece in pieces] + [[piece[0] - 1] + piece for piece in pieces if piece[0]]
    stacks = [piece for piece in pieces if len(piece) >= MINIMUM
              and np.allclose(np.diff(positions[piece], axis=0), positions[piece[1]] - positions[piece[0]], atol=0.02)]
    held = lambda piece: sum(lesion <= {headers[i].SOPInstanceUID for i in piece} for lesion in drawn)
    stack = max(stacks, key=lambda piece: (held(piece), len(piece)), default=[])
    assert stack and held(stack), f"{uid}: no stack of {MINIMUM} evenly spaced slices holds a lesion's images"
    rows, columns = np.reshape([float(v) for v in headers[stack[0]].ImageOrientationPatient], (2, 3))
    normal = np.cross(rows, columns)
    stack.sort(key=lambda i: float(positions[i] @ normal))
    step = (positions[stack[-1]] - positions[stack[0]]) / (len(stack) - 1)
    assert step @ normal > 0.9999 * np.linalg.norm(step), f"{uid}: slices not stacked along their normal"
    image = sitk.ReadImage([str(headers[i].filename) for i in stack])
    image.SetDirection(np.column_stack([rows, columns, normal]).ravel().tolist())
    image.SetOrigin(positions[stack[0]].tolist())
    image.SetSpacing((*image.GetSpacing()[:2], float(np.linalg.norm(step))))
    if modality == "CT":
        assert np.allclose(image.GetDirection(), np.eye(3).ravel(), atol=1e-3), f"{uid}: not axial"
        values = sitk.GetArrayViewFromImage(image)
        assert values.min() >= -32768 and values.max() <= 32767, uid
        image = sitk.Cast(image, sitk.sitkInt16)
    return image, {headers[i].SOPInstanceUID: k for k, i in enumerate(stack)}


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


def contours(raw: Path, row: dict) -> list:
    """The contours of one structure set: one lesion on one series."""
    rtstruct = pydicom.dcmread(next(tcia_series(raw, row["SeriesInstanceUID"]).glob("*.dcm")))
    (uid,) = [s.SeriesInstanceUID for f in rtstruct.ReferencedFrameOfReferenceSequence
              for st in f.RTReferencedStudySequence for s in st.RTReferencedSeriesSequence]
    (roi,) = rtstruct.ROIContourSequence  # its name is not always the report's ("RT KIDNEY - 1" for "RIGHT KIDNEY - 1")
    assert uid == row["ReferencedSeriesInstanceUID"], (uid, row["Tracking ID"])
    assert all(c.ContourGeometricType == "CLOSED_PLANAR" and len(c.ContourImageSequence) == 1 for c in roi.ContourSequence), row["Tracking ID"]
    return [c for c in roi.ContourSequence if int(c.NumberOfContourPoints) > 2]  # two points enclose nothing (C3N-01167: a stray pair off the image)


def lesion(drawn: list, image: sitk.Image, slices: dict[str, int]) -> np.ndarray:
    """The lesion on the image's grid: each contour filled on the slice of the image it names, where it must lie."""
    array = np.zeros(image.GetSize()[::-1], bool)
    for contour in drawn:
        points = np.array([image.TransformPhysicalPointToContinuousIndex(p) for p in np.reshape(contour.ContourData, (-1, 3)).tolist()])
        k = slices[contour.ContourImageSequence[0].ReferencedSOPInstanceUID]
        assert np.allclose(points[:, 2], k, atol=0.05), (k, points[0])
        assert (points[:, :2].min(0) > -1).all() and (points[:, :2].max(0) < image.GetSize()[:2]).all(), "a contour off the image"
        fill(points[:, :2], array[k])
    return array


def main(collection: str, report: str, primary: tuple[str, ...], modality: str, left_out=(), argv=sys.argv[1:]) -> None:
    found = cases(collection, report, primary, modality, left_out)
    if argv[0] == "--pool":
        for patient in sorted(found):
            (Path(argv[1]) / patient).mkdir(parents=True, exist_ok=True)
            print(patient, found[patient][0]["about"].get("Manufacturer"), sep="\t")
        return
    raw, out = Path(argv[0]), Path(argv[1])
    info = json.loads(Path(sys.argv[0]).resolve().with_name("dataset.json").read_text())  # the script run's descriptor
    for patient in argv[2:] or info["cases"] + info["development"]:
        for case in found[patient]:
            drawn = [contours(raw, row) for row in case["tumour"]]
            try:
                image, slices = read(raw, case["series"], modality, [{c.ContourImageSequence[0].ReferencedSOPInstanceUID for c in d} for d in drawn])
                break
            except AssertionError as error:  # a reformat, a few key images: the next series
                print(patient, "series passed over:", error, flush=True)
        else:
            raise SystemExit(f"{patient}: no usable series")
        millilitre = float(np.prod(image.GetSpacing())) / 1000
        on = [i for i, d in enumerate(drawn) if all(c.ContourImageSequence[0].ReferencedSOPInstanceUID in slices for c in d)]
        pieces = [lesion(drawn[i], image, slices) for i in on]  # the lesions drawn on this stack: another pass has its own
        labels = sitk.GetImageFromArray(np.any(pieces, 0).astype(np.uint8))
        labels.CopyInformation(image)
        (out / patient).mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(image, str(out / patient / "image.nii.gz"), True)
        sitk.WriteImage(labels, str(out / patient / "labels.nii.gz"), True)
        about = case["about"]
        print(patient, about.get("Manufacturer"), about.get("ManufacturerModelName"), repr(about.get("SeriesDescription")), image.GetSize(),
              np.round(image.GetSpacing(), 3).tolist(), image.GetPixelIDTypeAsString(),
              [(case["tumour"][i]["Tracking ID"], round(float(piece.sum()) * millilitre, 2), float(case["tumour"][i]["ROIVolume"] or "nan")) for i, piece in zip(on, pieces)],
              "ml filled, ml in the report;", len(drawn) - len(on), "on another stack; other targets:", [row["Tracking ID"] for row in case["others"]], flush=True)


if __name__ == "__main__":
    main("CPTAC-PDA", REPORT, ("PANCREAS", "PANCREATIC DUCT"), "CT", LEFT_OUT | UNUSABLE)
