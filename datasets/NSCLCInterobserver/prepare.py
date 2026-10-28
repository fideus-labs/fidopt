"""NSCLC-Radiomics-Interobserver1 (TCIA, doi.org/10.7937/tcia.2019.cwvlpd26, version 3, CC BY-NC 3.0): one folder a
patient, the pretreatment CT and the primary tumour as most of five radiation oncologists outlined it by hand.

    python prepare.py --pool OUT          one empty folder a patient with a SEG, for fidopt draw
    python prepare.py RAW OUT [CASE ...]  the cases named, by default the descriptor's test and development cases

Each of the 22 patients (interobs05 to interobs34) has one CT; 21 have one RTSTRUCT and one DICOM SEG of ten segments,
described "GTV-1vis-1" to "GTV-1vis-5" (each oncologist's manual outline) and "GTV-1auto-1" to "GTV-1auto-5" (the same five
editing an in-house autosegmentation). The series come from the NBIA API, which needs no account, one folder a series
in RAW.

- image.nii.gz: the CT the SEG refers to, as read, in Hounsfield units;
- labels.nii.gz: 1 where at least three of the five manual segments lie, painted on the CT's grid.

The CT's files are sorted along the slice normal; a CT whose slices are not evenly spaced stops the case. Needs pydicom,
SimpleITK, numpy and requests.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pydicom
import requests
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import TCIA, tcia_series

listing = requests.get(f"{TCIA}getSeries?Collection=NSCLC-Radiomics-Interobserver1&format=json", timeout=600).json()
segs = {item["PatientID"]: item["SeriesInstanceUID"] for item in listing if item["Modality"] == "SEG"}
cts = {item["SeriesInstanceUID"]: item["PatientID"] for item in listing if item["Modality"] == "CT"}
assert len(cts) == 22 and len(segs) == 21, "the collection changed"

if sys.argv[1] == "--pool":
    for case in segs:
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

info = json.loads((Path(__file__).parent / "dataset.json").read_text())
raw, out = Path(sys.argv[1]), Path(sys.argv[2])
for case in sys.argv[3:] or info["cases"] + info["development"]:
    seg = pydicom.dcmread(next(tcia_series(raw, segs[case]).glob("*.dcm")))
    uid = seg.ReferencedSeriesSequence[0].SeriesInstanceUID
    assert cts.get(uid) == case, (case, "the SEG refers to no CT of the patient")
    heads = {f: pydicom.dcmread(f, stop_before_pixels=True) for f in tcia_series(raw, uid).glob("*.dcm")}
    place = {f: float(np.dot(np.cross(*np.reshape(h.ImageOrientationPatient, (2, 3))), h.ImagePositionPatient)) for f, h in heads.items()}
    files = sorted(heads, key=place.get)
    steps = np.diff([place[f] for f in files])
    if np.ptp(steps) > 0.01:
        raise SystemExit(f"{case}: slices not evenly spaced ({np.unique(np.round(steps, 2)).tolist()} mm)")
    ct = sitk.ReadImage([str(f) for f in files])
    orientation = seg.SharedFunctionalGroupsSequence[0].PlaneOrientationSequence[0].ImageOrientationPatient
    assert np.allclose(orientation, np.array(ct.GetDirection()).reshape(3, 3).T[:2].ravel(), atol=1e-4), case
    manual = {s.SegmentNumber: s.SegmentDescription for s in seg.SegmentSequence if s.SegmentDescription.startswith("GTV-1vis-")}
    assert sorted(manual.values()) == [f"GTV-1vis-{i}" for i in range(1, 6)], (case, [s.SegmentDescription for s in seg.SegmentSequence])
    votes = np.zeros(ct.GetSize()[::-1], np.uint8)
    for frame, item in zip(seg.pixel_array.reshape(-1, seg.Rows, seg.Columns), seg.PerFrameFunctionalGroupsSequence):
        if item.SegmentIdentificationSequence[0].ReferencedSegmentNumber not in manual:
            continue
        index = ct.TransformPhysicalPointToContinuousIndex([float(v) for v in item.PlanePositionSequence[0].ImagePositionPatient])
        k = round(index[2])
        assert np.allclose(index, (0, 0, k), atol=0.01) and 0 <= k < ct.GetSize()[2], (case, index)
        votes[k] += frame > 0
    array = (votes >= 3).astype(np.uint8)
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(ct, str(folder / "image.nii.gz"), True)
    labels = sitk.GetImageFromArray(array)
    labels.CopyInformation(ct)
    sitk.WriteImage(labels, str(folder / "labels.nii.gz"), True)
    print(case, ct.GetSize(), np.round(ct.GetSpacing(), 3).tolist(), f"{array.sum() * np.prod(ct.GetSpacing()) / 1000:.1f} mL", flush=True)
