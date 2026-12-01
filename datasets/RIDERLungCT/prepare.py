"""RIDER Lung CT: one folder a patient, from TCIA (the RIDER Lung CT collection and its RIDER-LungCT-Seg contours).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Each patient was scanned twice within 15 minutes: the test scan is the fixed image, the retest the moving one.
RIDER-LungCT-Seg gives each scan one DICOM SEG with two segments, the primary tumour drawn by a radiation oncologist
(GTVp_*_man) and the same tumour from an automatic method (GTVp_*_auto): the manual one is the label. The CT is the
series the SEG refers to. The pool is the 28 patients source.json lists as eligible, both scans with a manual contour;
the series of the test and development cases and every extracted source file are pinned there. Another patient's two
SEG are those the NBIA API lists as <patient>_<date>_TEST and _RETEST, and each of its series holds as many files as
the API lists, whose CRC-32 zipfile checks as it unpacks them. The NBIA API needs no account and keeps one folder per
series in RAW. The CT and the tumour are written as NIfTI on the CT's grid, the CT in 16 bits. One change: the voxels
the DICOM marks as padding (its Pixel Padding Value, -3024 HU, all around the reconstructed circle) become air, -1024.
Left as they were, that circle, which stays with the scanner while the patient moves, can pull intensity alignment
toward the scanner rather than the patient. The build keeps native grids and estimates a rigid start from intensities.
Needs pydicom, SimpleITK, numpy and requests.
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
from fetch import TCIA, tcia_series

PIN = json.loads((Path(__file__).parent / "source.json").read_text())
if sys.argv[1] == "--pool":
    for patient in PIN["eligible_patients"]:
        (Path(sys.argv[2]) / patient).mkdir(parents=True, exist_ok=True)
    sys.exit()
raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
listed = {}  # the series of the patients source.json does not pin, as the NBIA API lists them


def verified_series(uid: str) -> Path:
    folder = tcia_series(raw, uid)
    if uid not in PIN["series"]:  # another patient's: the API's file count, zipfile having checked each CRC-32
        if len(list(folder.glob("*.dcm"))) != listed[uid]["ImageCount"]:
            raise OSError(f"{uid}: not as many DICOM files as the NBIA API lists")
        return folder
    actual = {str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in folder.rglob("*") if path.is_file()}
    if actual != PIN["series"][uid]["files"]:
        raise OSError(f"{uid}: source files differ from the pinned TCIA series")
    return folder


for patient in sys.argv[3:] or info["cases"] + info["development"]:
    if patient not in PIN["patients"]:
        with urllib.request.urlopen(f"{TCIA}getSeries?Collection=RIDER%20Lung%20CT&PatientID={patient}&format=json", timeout=600) as response:
            listed |= {item["SeriesInstanceUID"]: item for item in json.load(response)}
    folder = out / patient
    folder.mkdir(parents=True, exist_ok=True)
    for side, scan in (("fixed", "TEST"), ("moving", "RETEST")):
        selected = PIN["patients"].get(patient, {}).get(scan) or {"seg_uid": next(
            uid for uid, item in listed.items() if item["PatientID"] == patient and (item.get("SeriesDescription") or "").endswith(f"_{scan}"))}
        seg_files = list(verified_series(selected["seg_uid"]).glob("*.dcm"))
        if len(seg_files) != 1:
            raise OSError(f"{patient} {scan}: expected one pinned SEG file")
        seg = pydicom.dcmread(seg_files[0])
        uid = seg.ReferencedSeriesSequence[0].SeriesInstanceUID
        if uid != selected.get("ct_uid", uid):
            raise OSError(f"{patient} {scan}: SEG references another CT series")
        files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(verified_series(uid)), uid)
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
