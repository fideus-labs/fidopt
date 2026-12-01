"""Pediatric-CT-SEG: one folder a pair of children, from the collection's DICOM files (doi.org/10.7937/TCIA.X0H0-1706).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

RAW receives the series of the two children of each pair prepared from TCIA's NBIA API, which needs no account, one
folder a series. Each child has one CT series and one structure set. It needs pydicom, SimpleITK and requests.

The pair is the CT of two children of one sex, each in its own frame, with the dataset's contours. In each sex the
children are put in order of age (in whole years), then of sha256("2026:PediatricCT:<patient>"), and paired two by two
in that order: 90 pairs of boys, 89 of girls, and the last girl is left out. The pairing reads every child's age and
sex from the API's listing of the collection's 359 studies, the age and sex of the CT headers; the pool is these 179
pairs, each named after its two children.

The images are written as they are read, in Hounsfield units and 16 bits, on a regular grid: a series that misses
slices (Pediatric-CT-SEG-377 misses two, in the image and in the contours, as the collection holds it) gets each
missing slice from its nearest neighbour, image and labels alike. The labels are the contours filled at the voxel
centres, one value a structure (STRUCTURES, in the order of the dataset's table); a structure with no contour is
absent. The skin is left out: it is the 2-mm band under the body's outline, found by a program and corrected by hand,
the outline of the body rather than an organ; so is the body outline (BODY) one structure set adds. Where two
structures overlap, the one listed first wins (a few voxels between the bowels), and the bones yield to all (they hold
nine tenths of each femoral head).

One structure set is wrong: Pediatric-CT-SEG-D1572D48's draws the large intestine around both shoulders, a femoral head
in the right shoulder and the small intestine in the air outside the body, which turns the alignment on the centres of
the structures upside down; its pair 0D53FEEE_D1572D48 is held out of the draw (draw.held_out) and is never a
development case.
"""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import TCIA, tcia_series  # noqa: E402

STRUCTURES = ["Bladder", "Rectum", "Gonads", "Prostate", "UteroCervix", "Femoral Head Lef", "Femoral Head Rig",
              "Small Intestine", "Large Intestine", "Spinal Canal", "Gall Bladder", "Kidney Left", "Kidney Right", "Spleen",
              "Liver", "Stomach", "Pancreas", "Duodenum", "Adrenal Left", "Adrenal Right", "Heart", "Esophagus", "Lung_L",
              "Lung_R", "Breast Left", "Breast Right", "Thymus", "Bones"]  # label = position + 1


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


def labels(structures: pydicom.Dataset, image: sitk.Image, z: np.ndarray) -> np.ndarray:
    """The structures on the image's slices, at heights z; contours of one slice combine by the even-odd rule."""
    names = {r.ROINumber: r.ROIName for r in structures.StructureSetROISequence}
    contours = {names[roi.ReferencedROINumber]: roi.ContourSequence for roi in structures.ROIContourSequence
                if len(getattr(roi, "ContourSequence", []))}
    if contours.keys() - set(STRUCTURES) - {"Skin", "BODY"}:
        raise SystemExit(f"{structures.PatientID}: unknown structures {contours.keys() - set(STRUCTURES) - {'Skin', 'BODY'}}")
    array = np.zeros(image.GetSize()[::-1], np.uint8)
    for value, name in reversed(list(enumerate(STRUCTURES, 1))):  # the first listed is painted last
        mask = np.zeros(array.shape, bool)
        for contour in contours.get(name, []):
            points = np.array(contour.ContourData, float).reshape(-1, 3)
            k = np.abs(z - points[:, 2].mean()).argmin()
            if abs(z[k] - points[:, 2].mean()) < np.diff(z).min() / 2:
                index = np.array([image.TransformPhysicalPointToContinuousIndex(p) for p in points.tolist()])
                mask[k] ^= fill(index[:, :2], mask.shape[1:])
        array[mask] = value
    return array


with urllib.request.urlopen(f"{TCIA}getPatientStudy?Collection=Pediatric-CT-SEG&format=json", timeout=600) as response:
    studies = json.load(response)
children = {item["PatientID"]: (item["PatientSex"], int(item["PatientAge"].rstrip("Y"))) for item in studies}
if len(children) != 359:
    raise SystemExit(f"the pairing needs the age and sex of each of the 359 children, {len(children)} listed")
pairs = {}  # case: (fixed, moving)
for sex in ("M", "F"):
    group = sorted((p for p in children if children[p][0] == sex),
                   key=lambda p: (children[p][1], hashlib.sha256(f"2026:PediatricCT:{p}".encode()).hexdigest()))
    for fixed, moving in zip(group[::2], group[1::2]):
        pairs["_".join(p.removeprefix("Pediatric-CT-SEG-") for p in (fixed, moving))] = fixed, moving
if sys.argv[1] == "--pool":
    for case in pairs:
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
with urllib.request.urlopen(f"{TCIA}getSeries?Collection=Pediatric-CT-SEG&format=json", timeout=600) as response:
    series = {(item["PatientID"], item["Modality"]): item["SeriesInstanceUID"] for item in json.load(response)}
for case in sys.argv[3:] or info["cases"] + info["development"]:
    if case not in pairs:
        raise SystemExit(f"{case}: not a pair of this dataset (--pool)")
    (fixed, moving), folder = pairs[case], out / case
    folder.mkdir(parents=True, exist_ok=True)
    for side, patient in (("fixed", fixed), ("moving", moving)):
        uid = series[patient, "CT"]
        files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(tcia_series(raw, uid)), uid)
        image = sitk.ReadImage(files)
        z = np.array([float(pydicom.dcmread(f, stop_before_pixels=True).ImagePositionPatient[2]) for f in files])
        assert image.GetDirection() == (1, 0, 0, 0, 1, 0, 0, 0, 1) and (np.diff(z) > 0).all()
        step = np.median(np.diff(z))  # a missing slice takes its nearest neighbour's image and labels
        nearest = np.abs(z[0] + step * np.arange(round((z[-1] - z[0]) / step) + 1)[:, None] - z).argmin(1)
        values = sitk.GetArrayFromImage(image)
        assert -32768 <= values.min() and values.max() <= 32767
        structures = pydicom.dcmread(next(tcia_series(raw, series[patient, "RTSTRUCT"]).glob("*.dcm")))
        for array, name in ((values.astype(np.int16), "CT"), (labels(structures, image, z), "labels")):
            regular = sitk.GetImageFromArray(array[nearest])
            regular.SetOrigin(image.GetOrigin()), regular.SetSpacing(image.GetSpacing()[:2] + (step,))
            sitk.WriteImage(regular, str(folder / f"{side}_{name}.nii.gz"), True)
    print(case, *(children[p][1] for p in (fixed, moving)), flush=True)
