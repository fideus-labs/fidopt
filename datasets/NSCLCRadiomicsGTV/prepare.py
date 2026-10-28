"""NSCLC-Radiomics, Lung1 (TCIA, doi.org/10.7937/K9/TCIA.2015.PF0M9REI, version 4, CC BY-NC 3.0): one folder a patient,
the planning CT and the primary tumour a radiation oncologist outlined on it.

    python prepare.py --pool OUT          one empty folder a patient with a SEG, for fidopt draw
    python prepare.py RAW OUT [CASE ...]  the cases named, by default the descriptor's test and development cases

Each of the 422 patients (LUNG1-001 to LUNG1-422) has one CT, one RTSTRUCT and, but LUNG1-128, one DICOM SEG made
from the RTSTRUCT (dcmqi). The series come from the NBIA API, which needs no account, one folder a series in RAW.

- image.nii.gz: the CT the SEG refers to, as read, in Hounsfield units;
- labels.nii.gz: 1 where the SEG's segment "GTV-1" (the primary gross tumour volume) lies, painted on the CT's grid.
  The SEG's other segments (lungs, heart, oesophagus, spinal cord, not on every patient) are not used.

The CT's files are sorted along the slice normal; a file held twice (LUNG1-246's slice 39, the image version 4 added,
same position and pixels) is read once. A CT whose slices are not evenly spaced stops the case: LUNG1-014, LUNG1-021
and LUNG1-085 miss slices, as the collection's page says. Needs pydicom, SimpleITK, numpy and requests.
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

listing = requests.get(f"{TCIA}getSeries?Collection=NSCLC-Radiomics&format=json", timeout=600).json()
segs = {item["PatientID"]: item["SeriesInstanceUID"] for item in listing if item["Modality"] == "SEG"}
cts = {item["SeriesInstanceUID"]: item["PatientID"] for item in listing if item["Modality"] == "CT"}
assert len(cts) == 422 and len(segs) == 421, "the collection changed"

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
    for a, b in zip(files[:-1], files[1:]):  # a file twice (LUNG1-246's slice 39): the second copy is not read
        if abs(place[a] - place[b]) < 1e-3 and np.array_equal(pydicom.dcmread(a).pixel_array, pydicom.dcmread(b).pixel_array):
            files.remove(b)
    steps = np.diff([place[f] for f in files])
    if np.ptp(steps) > 0.01:
        raise SystemExit(f"{case}: slices not evenly spaced ({np.unique(np.round(steps, 2)).tolist()} mm)")
    ct = sitk.ReadImage([str(f) for f in files])
    orientation = seg.SharedFunctionalGroupsSequence[0].PlaneOrientationSequence[0].ImageOrientationPatient
    assert np.allclose(orientation, np.array(ct.GetDirection()).reshape(3, 3).T[:2].ravel(), atol=1e-4), case
    gtv = [s.SegmentNumber for s in seg.SegmentSequence if s.get("SegmentDescription", "").strip() == "GTV-1"]
    assert len(gtv) == 1, (case, [s.get("SegmentDescription") for s in seg.SegmentSequence])
    array = np.zeros(ct.GetSize()[::-1], np.uint8)
    for frame, item in zip(seg.pixel_array.reshape(-1, seg.Rows, seg.Columns), seg.PerFrameFunctionalGroupsSequence):
        if item.SegmentIdentificationSequence[0].ReferencedSegmentNumber != gtv[0]:
            continue
        index = ct.TransformPhysicalPointToContinuousIndex([float(v) for v in item.PlanePositionSequence[0].ImagePositionPatient])
        k = round(index[2])
        assert np.allclose(index, (0, 0, k), atol=0.01) and 0 <= k < ct.GetSize()[2], (case, index)
        array[k][frame > 0] = 1
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(ct, str(folder / "image.nii.gz"), True)
    labels = sitk.GetImageFromArray(array)
    labels.CopyInformation(ct)
    sitk.WriteImage(labels, str(folder / "labels.nii.gz"), True)
    print(case, ct.GetSize(), np.round(ct.GetSpacing(), 3).tolist(), f"{array.sum() * np.prod(ct.GetSpacing()) / 1000:.1f} mL", flush=True)
