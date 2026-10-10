"""RIDER Lung CT: one folder a patient, from TCIA (the RIDER Lung CT collection and its RIDER-LungCT-Seg contours).

    python prepare.py RAW OUT [RIDER-<id> ...]

Each patient was scanned twice within 15 minutes: the test scan is the fixed image, the retest the moving one.
RIDER-LungCT-Seg gives each scan one DICOM SEG with two segments, the primary tumour drawn by a radiation oncologist
(GTVp_*_man) and the same tumour from an automatic method (GTVp_*_auto): the manual one is the label. The CT is the
series the SEG refers to. The series come from the NBIA API, which needs no account, one folder a series in RAW; the
patients are those whose two scans both have a SEG (28 of the 32), or the ones named. The CT and the tumour are
written as NIfTI on the CT's grid, the CT in 16 bits. One change: the voxels the DICOM marks as padding (its Pixel
Padding Value, -3024 HU, all around the reconstructed circle) become air, -1024. Left as they were, that circle, which
stays with the scanner while the patient moves, drew ANTs' rigid alignment to the scanner instead of the patient: it
left 9 to 18 mm between the tumour centres on five of the ten test pairs. Needs pydicom, SimpleITK and numpy.
"""
import io
import json
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1/"
raw, out = Path(sys.argv[1]), Path(sys.argv[2])


def series(uid: str) -> Path:
    folder = raw / uid
    if not folder.exists():
        with urllib.request.urlopen(f"{API}getImage?SeriesInstanceUID={uid}", timeout=600) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        archive.extractall((raw / f"{uid}.part"))
        (raw / f"{uid}.part").rename(folder)
    return folder


segs = {}
with urllib.request.urlopen(f"{API}getSeries?Collection=RIDER%20Lung%20CT&Modality=SEG&format=json", timeout=600) as response:
    for item in json.load(response):
        match = re.fullmatch(r"(RIDER-\d+)_\d+_(TEST|RETEST)", item.get("SeriesDescription", ""))
        if match:
            segs.setdefault(match[1], {})[match[2]] = item["SeriesInstanceUID"]

for patient in sys.argv[3:] or sorted(p for p, scans in segs.items() if len(scans) == 2):
    folder = out / patient
    folder.mkdir(parents=True, exist_ok=True)
    for side, scan in (("fixed", "TEST"), ("moving", "RETEST")):
        seg = pydicom.dcmread(next(series(segs[patient][scan]).glob("*.dcm")))
        uid = seg.ReferencedSeriesSequence[0].SeriesInstanceUID
        files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(series(uid)), uid)
        header = pydicom.dcmread(files[0], stop_before_pixels=True)
        ct = sitk.ReadImage(files)
        padding = header.PixelPaddingValue * float(header.RescaleSlope) + float(header.RescaleIntercept)  # -3024 HU
        ct = sitk.Mask(ct, ct != padding, -1024)  # outside the reconstructed circle: air
        values = sitk.MinimumMaximumImageFilter()
        values.Execute(ct)
        assert -32768 <= values.GetMinimum() and values.GetMaximum() <= 32767, (patient, scan)
        ct = sitk.Cast(ct, sitk.sitkInt16)  # the Hounsfield units as read, in 16 bits instead of the reader's 32
        sitk.WriteImage(ct, str(folder / f"{side}_CT.nii.gz"), True)
        manual = [s.SegmentNumber for s in seg.SegmentSequence if s.SegmentAlgorithmType == "MANUAL"]
        assert len(manual) == 1, (patient, scan, "manual segments", manual)
        orientation = seg.SharedFunctionalGroupsSequence[0].PlaneOrientationSequence[0].ImageOrientationPatient
        assert np.allclose(orientation, np.array(ct.GetDirection()).reshape(3, 3).T[:2].ravel(), atol=1e-4), (patient, scan)
        label = np.zeros(ct.GetSize()[::-1], np.uint8)
        for frame, info in zip(seg.pixel_array.reshape(-1, seg.Rows, seg.Columns), seg.PerFrameFunctionalGroupsSequence):
            if info.SegmentIdentificationSequence[0].ReferencedSegmentNumber == manual[0]:
                i, j, k = ct.TransformPhysicalPointToIndex([float(v) for v in info.PlanePositionSequence[0].ImagePositionPatient])
                assert (i, j) == (0, 0) and 0 <= k < label.shape[0], (patient, scan, i, j, k)
                label[k] |= frame.astype(np.uint8)
        image = sitk.GetImageFromArray(label)
        image.CopyInformation(ct)
        sitk.WriteImage(image, str(folder / f"{side}_labels.nii.gz"), True)
        print(patient, scan, uid, ct.GetSize(), ct.GetSpacing(), int(label.sum()), "tumour voxels", flush=True)
