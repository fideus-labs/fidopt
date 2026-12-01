"""Advanced-MRI-Breast-Lesions: one folder a session, from TCIA (doi.org/10.7937/C7X1-YN57, CC BY 4.0).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The collection holds 632 breast MR sessions, one a patient, and 99 of them carry a DICOM SEG (dcmqi), "ROI", with one
segment a lesion, each described as "Tumor" or "Benign". The SEG lies on the grid of the session's "Registered AX Sen
Vibrant MultiPhase" series: the dynamic contrast-enhanced acquisition, five phases in one series (one before the
contrast agent, four after), as the provider registered them. Only those 99 sessions are cases here: the pool, as the
NBIA API lists them.

The series come from the NBIA API, which needs no account, one folder a series in RAW: the SEG, then the dynamic
series it refers to (about 300 MB, the API serves a series whole). In each folder of OUT:

- image.nii.gz: one phase of the dynamic series as read, the second one after the contrast agent (PHASE: the phase
  whose subtraction fits the outlines of the cases built best, see the notes), its values the scanner's. A series that is
  not axial, whose slices are unevenly spaced or whose phases do not share their slices stops the script.
- labels.nii.gz: the SEG's segments on that grid, 1 in a lesion described as "Tumor", 2 in one described as "Benign"
  and 0 elsewhere. The SEG's frames share the image's axes and pixel size, and each goes to the slice at its
  position: a frame off the slices, or two segments on one voxel, stops the script.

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
from fetch import TCIA, tcia_series

PHASE = 3  # TemporalPositionIdentifier: 1 before the contrast agent, 2 to 5 after
KINDS = {"Tumor": 1, "Benign": 2}

with urllib.request.urlopen(f"{TCIA}getSeries?Collection=Advanced-MRI-Breast-Lesions&format=json", timeout=600) as response:
    series = {item["SeriesInstanceUID"]: item for item in json.load(response)}
segs = {item["PatientID"]: uid for uid, item in series.items() if item["Modality"] == "SEG"}
pool = sorted(segs)
assert len(pool) == 99 == sum(item["Modality"] == "SEG" for item in series.values()), "not 99 sessions with one SEG: the collection changed"
if sys.argv[1] == "--pool":
    for name in pool:
        (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    sys.exit()
raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())


def phase(uid: str) -> sitk.Image:
    """The PHASE of the dynamic series, its slices in the order of their positions."""
    headers = {f: pydicom.dcmread(f, stop_before_pixels=True) for f in sorted(tcia_series(raw, uid).glob("*.dcm"))}
    axes = next(iter(headers.values())).ImageOrientationPatient
    assert all(np.allclose(h.ImageOrientationPatient, axes, atol=1e-4) for h in headers.values()) and np.allclose(np.abs(axes), [1, 0, 0, 0, 1, 0], atol=1e-4), f"{uid}: not axial"
    slices = {k: sorted((float(h.ImagePositionPatient[2]), str(f)) for f, h in headers.items() if int(h.TemporalPositionIdentifier) == k)
              for k in sorted({int(h.TemporalPositionIdentifier) for h in headers.values()})}
    assert list(slices) == [1, 2, 3, 4, 5] and all([z for z, _ in s] == [z for z, _ in slices[1]] for s in slices.values()), f"{uid}: phases"
    steps = np.diff([z for z, _ in slices[PHASE]])
    assert (steps > 0).all() and np.ptp(steps) < 1e-2, f"{uid}: slices not evenly spaced"
    return sitk.ReadImage([f for _, f in slices[PHASE]])


def labels(seg: pydicom.Dataset, image: sitk.Image) -> tuple[sitk.Image, list[str]]:
    """The lesions on the image's grid, and what the SEG calls each segment."""
    kinds = {s.SegmentNumber: s.SegmentDescription for s in seg.SegmentSequence}
    assert seg.SegmentationType == "BINARY" and all(s.SegmentLabel == "Mass" for s in seg.SegmentSequence) and set(kinds.values()) <= set(KINDS), kinds
    shared = seg.SharedFunctionalGroupsSequence[0]
    assert np.allclose(shared.PlaneOrientationSequence[0].ImageOrientationPatient, np.array(image.GetDirection()).reshape(3, 3).T[:2].ravel(), atol=1e-4)
    assert np.allclose([float(v) for v in shared.PixelMeasuresSequence[0].PixelSpacing][::-1], image.GetSpacing()[:2], atol=1e-4)
    array = np.zeros(image.GetSize()[::-1], np.uint8)
    for frame, item in zip(seg.pixel_array.reshape(-1, seg.Rows, seg.Columns), seg.PerFrameFunctionalGroupsSequence):
        index = image.TransformPhysicalPointToContinuousIndex([float(v) for v in item.PlanePositionSequence[0].ImagePositionPatient])
        k = round(index[2])
        assert np.allclose(index, (0, 0, k), atol=0.02) and 0 <= k < len(array) and frame.shape == array.shape[1:], index
        assert not array[k][frame > 0].any(), "two segments on one voxel"
        array[k][frame > 0] = KINDS[kinds[item.SegmentIdentificationSequence[0].ReferencedSegmentNumber]]
    out = sitk.GetImageFromArray(array)
    out.CopyInformation(image)
    return out, list(kinds.values())


for name in sys.argv[3:] or info["cases"] + info["development"]:
    if name not in pool:
        raise SystemExit(f"{name}: not a case, the session carries no SEG (--pool)")
    seg = pydicom.dcmread(next(tcia_series(raw, segs[name]).glob("*.dcm")))
    (reference,) = seg.ReferencedSeriesSequence
    about = series[reference.SeriesInstanceUID]
    assert about["PatientID"] == name and about["SeriesDescription"] == "Registered AX Sen Vibrant MultiPhase", name
    image = phase(reference.SeriesInstanceUID)
    lesions, kinds = labels(seg, image)
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
    sitk.WriteImage(lesions, str(folder / "labels.nii.gz"), True)
    values = sitk.GetArrayViewFromImage(lesions)
    assert all((values == KINDS[kind]).any() for kind in kinds), f"{name}: an empty kind"
    ml = np.prod(image.GetSpacing()) / 1000
    print(name, image.GetSize(), [round(s, 4) for s in image.GetSpacing()], kinds, "tumour", round(int((values == 1).sum()) * ml, 2), "ml, benign",
          round(int((values == 2).sum()) * ml, 2), "ml", flush=True)
