"""C4KC-KiTS: one folder a patient, the late arterial CT and its kidney and tumour labels, from TCIA
(doi.org/10.7937/TCIA.2019.IX49E8NX): the 210 training cases of the KiTS19 challenge, KiTS-00nnn being KiTS19's
case_00nnn.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The pool is the collection's 210 patients but those left out below: 178. Each patient has one DICOM SEG, the KiTS19
labels, drawn on one CT series of the preoperative study, the late arterial one; the collection also holds the study's
other phases (noncontrast, late), which are not used. The series come from the NBIA API, which needs no account, one
folder a series in RAW. For each case:

- the CT, the series the SEG refers to, is written as NIfTI as read, in Hounsfield units and 16 bits (image.nii.gz);
- the SEG's two segments are painted on the CT's grid into one map (labels.nii.gz): 1 the kidney ("Kidney"), 2 the
  tumour ("Mass"). They never overlap.

Left out, so that no CT is held twice and no label is known to be wrong:
- the 20 patients whose CT AorticTreeCTA holds (its prepare.py names them);
- the 8 patients whose CT is a test or development case of SAROSBodyCT (KiTS-00035, 076, 077, 108, 172, 177, 187
  and 195), left out when the test set grew on 2026-10-19;
- KiTS-00015, KiTS-00023, KiTS-00037 and KiTS-00125: TCIA's SEGs (made on 2020-05-04) hold the labels as KiTS19 froze
  them for the 2019 challenge, without the corrections its authors made to these four cases on 20 December 2019 (the
  repository's changelog.md: a fluid collection of the spleen labelled kidney on case 15, a cystic tumour labelled
  kidney on case 37, the tumours misplaced on cases 23 and 125). On these four the voxels of TCIA's segments differ
  from the corrected data/case_00nnn/segmentation.nii.gz of github.com/neheller/kits19; on case 0 they are the same.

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
IN_AORTIC_TREE = {8, 26, 29, 47, 73, 79, 88, 124, 151, 162, 165, 170, 171, 184, 186, 189, 194, 198, 203, 207}
CORRECTED_LATER = {15, 23, 37, 125}
IN_SAROS = {35, 76, 77, 108, 172, 177, 187, 195}  # SAROSBodyCT's test and development cases (2026-10-19)
CASES = [f"KiTS-{n:05d}" for n in range(210) if n not in IN_AORTIC_TREE | CORRECTED_LATER | IN_SAROS]
SEGMENTS = {"Kidney": 1, "Mass": 2}

if sys.argv[1] == "--pool":
    for case in CASES:
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
dataset = json.loads((Path(__file__).parent / "dataset.json").read_text())

with urllib.request.urlopen(f"{API}getSeries?Collection=C4KC-KiTS&format=json", timeout=600) as response:
    listing = json.load(response)
segs = {item["PatientID"]: item["SeriesInstanceUID"] for item in listing if item["Modality"] == "SEG"}
cts = {item["SeriesInstanceUID"]: item["PatientID"] for item in listing if item["Modality"] == "CT"}

for case in sys.argv[3:] or dataset["cases"] + dataset["development"]:
    if case not in CASES:
        raise SystemExit(f"{case}: not a case of this dataset (--pool)")
    seg = pydicom.dcmread(next(tcia_series(raw, segs[case]).glob("*.dcm")))
    uid = seg.ReferencedSeriesSequence[0].SeriesInstanceUID
    assert cts.get(uid) == case, (case, "the SEG refers to no CT of the patient")
    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(tcia_series(raw, uid)), uid)
    z = np.array([float(pydicom.dcmread(f, stop_before_pixels=True).ImagePositionPatient[2]) for f in files])
    assert np.allclose(np.diff(z), np.diff(z)[0], atol=1e-3), (case, "uneven slices")
    ct = sitk.ReadImage(files, sitk.sitkInt16)
    orientation = seg.SharedFunctionalGroupsSequence[0].PlaneOrientationSequence[0].ImageOrientationPatient
    assert np.allclose(orientation, np.array(ct.GetDirection()).reshape(3, 3).T[:2].ravel(), atol=1e-4), case
    names = {s.SegmentNumber: s.SegmentLabel.strip() for s in seg.SegmentSequence}
    assert sorted(names.values()) == sorted(SEGMENTS), (case, names)
    array = np.zeros(ct.GetSize()[::-1], np.uint8)
    for frame, info in zip(seg.pixel_array.reshape(-1, seg.Rows, seg.Columns), seg.PerFrameFunctionalGroupsSequence):
        index = ct.TransformPhysicalPointToContinuousIndex([float(v) for v in info.PlanePositionSequence[0].ImagePositionPatient])
        k = round(index[2])
        assert np.allclose(index, (0, 0, k), atol=0.01) and 0 <= k < ct.GetSize()[2], (case, index)
        inside = frame > 0
        assert not array[k][inside].any(), (case, "the segments overlap")
        array[k][inside] = SEGMENTS[names[info.SegmentIdentificationSequence[0].ReferencedSegmentNumber]]
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(ct, str(folder / "image.nii.gz"), True)
    labels = sitk.GetImageFromArray(array)
    labels.CopyInformation(ct)
    sitk.WriteImage(labels, str(folder / "labels.nii.gz"), True)
    print(case, ct.GetSize(), np.round(ct.GetSpacing(), 3).tolist(), np.bincount(array.ravel(), minlength=3)[1:].tolist(), flush=True)
