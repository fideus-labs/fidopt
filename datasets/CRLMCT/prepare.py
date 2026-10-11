"""Colorectal-Liver-Metastases: one folder a pair of patients, from TCIA (doi.org/10.7937/QXK2-QG03).

    python prepare.py --list                      the case names
    python prepare.py RAW OUT [<case> ...]

Each of the 197 patients has one preoperative portal-venous CT and one DICOM SEG drawn on it. The patients are put in
the order of sha256("2026:CRLMCT:<patient>") and paired two by two in that order; the last one of the order,
CRLM-CT-1158, is left out. A case is named <fixed>_<moving> after the two patients' numbers, without the CRLM-CT-
prefix.

The series come from the NBIA API, which needs no account, one folder a series in RAW; the pairs are all 98, or the
ones named. For each patient:

- the CT, the series the SEG refers to, is written as NIfTI as read, in Hounsfield units and 16 bits;
- the SEG's segments, found by their labels, are painted on the CT's grid into one map: 1 the liver ("Liver", which
  holds the tumours and the vessels inside it), then 2 the hepatic veins ("Hepatic") and 3 the portal veins ("Portal")
  painted over it. The tumours ("Tumor_1" to "Tumor_<n>") and the future liver remnant ("Liver Remnant") are left out:
  between two patients neither is one structure seen twice.

Needs pydicom, SimpleITK and numpy.
"""
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1/"
PATIENTS = [f"CRLM-CT-{n}" for n in range(1001, 1199) if n != 1024]  # the collection has no 1024
order = sorted(PATIENTS, key=lambda p: hashlib.sha256(f"2026:CRLMCT:{p}".encode()).hexdigest())
PAIRS = {f"{a[-4:]}_{b[-4:]}": (a, b) for a, b in zip(order[::2], order[1::2])}

if sys.argv[1:] == ["--list"]:
    print(*sorted(PAIRS), sep="\n")
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])


def series(uid: str) -> Path:
    folder = raw / uid
    if not folder.exists():
        with urllib.request.urlopen(f"{API}getImage?SeriesInstanceUID={uid}", timeout=600) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        archive.extractall((raw / f"{uid}.part"))
        (raw / f"{uid}.part").rename(folder)
    return folder


with urllib.request.urlopen(f"{API}getSeries?Collection=Colorectal-Liver-Metastases&format=json", timeout=600) as response:
    found = {(item["PatientID"], item["Modality"]): item["SeriesInstanceUID"] for item in json.load(response)}
assert sorted({patient for patient, _ in found}) == sorted(PATIENTS), "the collection changed: the pairs depend on all of it"

for name in sys.argv[3:] or sorted(PAIRS):
    if name not in PAIRS:
        raise SystemExit(f"{name}: not a case of this dataset (--list)")
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    for side, patient in zip(("fixed", "moving"), PAIRS[name]):
        seg = pydicom.dcmread(next(series(found[patient, "SEG"]).glob("*.dcm")))
        uid = seg.ReferencedSeriesSequence[0].SeriesInstanceUID
        assert uid == found[patient, "CT"], (patient, "the SEG refers to another series")
        files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(series(uid)), uid)
        z = np.array([float(pydicom.dcmread(f, stop_before_pixels=True).ImagePositionPatient[2]) for f in files])
        assert np.allclose(np.diff(z), np.diff(z)[0], atol=1e-3), (patient, "uneven slices")
        ct = sitk.ReadImage(files, sitk.sitkInt16)
        sitk.WriteImage(ct, str(folder / f"{side}_CT.nii.gz"), True)
        orientation = seg.SharedFunctionalGroupsSequence[0].PlaneOrientationSequence[0].ImageOrientationPatient
        assert np.allclose(orientation, np.array(ct.GetDirection()).reshape(3, 3).T[:2].ravel(), atol=1e-4), patient
        names = {s.SegmentNumber: s.SegmentLabel.strip() for s in seg.SegmentSequence}
        tumours = [label for label in names.values() if label.startswith("Tumor_")]
        assert sorted(names.values()) == sorted(["Liver", "Liver Remnant", "Hepatic", "Portal", *tumours]), (patient, names)
        masks = {label: np.zeros(ct.GetSize()[::-1], bool) for label in names.values()}
        for frame, info in zip(seg.pixel_array.reshape(-1, seg.Rows, seg.Columns), seg.PerFrameFunctionalGroupsSequence):
            index = ct.TransformPhysicalPointToContinuousIndex([float(v) for v in info.PlanePositionSequence[0].ImagePositionPatient])
            k = round(index[2])
            assert np.allclose(index, (0, 0, k), atol=0.01) and 0 <= k < ct.GetSize()[2], (patient, index)
            masks[names[info.SegmentIdentificationSequence[0].ReferencedSegmentNumber]][k] |= frame > 0
        array = np.zeros(ct.GetSize()[::-1], np.uint8)
        for label, value in (("Liver", 1), ("Hepatic", 2), ("Portal", 3)):  # in this order: the veins over the liver
            array[masks[label]] = value
        image = sitk.GetImageFromArray(array)
        image.CopyInformation(ct)
        sitk.WriteImage(image, str(folder / f"{side}_labels.nii.gz"), True)
        counts = np.bincount(array.ravel())[1:].tolist()
        print(name, patient, ct.GetSize(), ct.GetSpacing(), counts, len(tumours), "tumours", flush=True)
