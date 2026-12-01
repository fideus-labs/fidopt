"""QIN-PROSTATE-Repeatability: one folder a patient, from TCIA (doi.org/10.7937/K9/TCIA.2018.MR1CKGND).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Each of the 15 patients had two prostate MR exams on one scanner within two weeks: the T2 axial series of the first
exam is the fixed image, the second exam's the moving one. Each T2 series has one DICOM SEG, drawn by a radiologist
on that exam alone: the prostate, its peripheral zone, the suspected lesion where one was seen, a normal region on
some exams. The label map is the series' grid with 1 the prostate and 2 the peripheral zone painted over it, so
that 1 is the gland outside the peripheral zone. The lesion is a map of its own (1 the lesion, empty on an exam
without one), so that its voxels stay gland or peripheral zone in the label map. The normal region is left out: a
sample of tissue placed by the reader, not a structure of both exams. A slice of the label map that lies apart from
the gland, past empty slices, is a stray stroke and is cleared: the first exam of PCAMPMRI-00005 paints the gland
once more seven empty slices above its top, nearly the contour of the slice ten below (no other exam has a gap).
The series come from the NBIA API, which needs no account, one folder a series in RAW; the pool is the 15 patients.
source.json freezes their series and the SHA-256 of each DICOM file, checked even in an existing cache.
The T2, the labels and the lesion are written as NIfTI on the T2's grid, nothing else changed. Needs pydicom,
SimpleITK, numpy and requests.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import tcia_series

LABELS = {"Prostate": 1, "Peripheral zone of the prostate": 2, "Lesion": 3}  # 1 and 2 painted in this order, 3 apart
source = json.loads(Path(__file__).with_name("source.json").read_text())
if sys.argv[1] == "--pool":
    for patient in source["pairs"]:
        (Path(sys.argv[2]) / patient).mkdir(parents=True, exist_ok=True)
    sys.exit()
raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())


def checked_series(uid: str) -> Path:
    if uid not in source["series"]:
        raise ValueError(f"Unpinned DICOM series: {uid}")
    folder = tcia_series(raw, uid)
    found = {}
    for path in sorted(folder.glob("*.dcm")):
        with path.open("rb") as stream:
            found[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    if found != source["series"][uid]:
        raise ValueError(f"DICOM files differ from the pinned series: {uid}")
    return folder


segs = source["pairs"]  # frozen patient -> [(study date, SEG series)]

for patient in sys.argv[3:] or info["cases"] + info["development"]:
    assert len(segs[patient]) == 2, (patient, segs[patient])
    folder = out / patient
    folder.mkdir(parents=True, exist_ok=True)
    for side, (date, uid) in zip(("fixed", "moving"), sorted(segs[patient])):
        seg = pydicom.dcmread(next(checked_series(uid).glob("*.dcm")))
        t2_uid = seg.ReferencedSeriesSequence[0].SeriesInstanceUID
        t2_folder = checked_series(t2_uid)
        paths = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(t2_folder), t2_uid)
        if {Path(path) for path in paths} != {t2_folder / name for name in source["series"][t2_uid]}:
            raise ValueError(f"GDCM selected files outside the pinned series: {t2_uid}")
        t2 = sitk.ReadImage(paths)
        sitk.WriteImage(t2, str(folder / f"{side}_T2.nii.gz"), True)
        orientation = seg.SharedFunctionalGroupsSequence[0].PlaneOrientationSequence[0].ImageOrientationPatient
        assert np.allclose(orientation, np.array(t2.GetDirection()).reshape(3, 3).T[:2].ravel(), atol=1e-4), (patient, side)
        value = {s.SegmentNumber: LABELS.get(s.SegmentedPropertyTypeCodeSequence[0].CodeMeaning, 0) for s in seg.SegmentSequence}
        label, lesion = np.zeros(t2.GetSize()[::-1], np.uint8), np.zeros(t2.GetSize()[::-1], np.uint8)
        frames = [(value[info.SegmentIdentificationSequence[0].ReferencedSegmentNumber], frame, info)
                  for frame, info in zip(seg.pixel_array.reshape(-1, seg.Rows, seg.Columns), seg.PerFrameFunctionalGroupsSequence)]
        for number, frame, info in sorted(frames, key=lambda f: f[0]):
            if number:
                i, j, z = t2.TransformPhysicalPointToIndex([float(v) for v in info.PlanePositionSequence[0].ImagePositionPatient])
                assert (i, j) == (0, 0) and 0 <= z < label.shape[0], (patient, side, i, j, z)
                if number == 3:
                    lesion[z][frame > 0] = 1
                else:
                    label[z][frame > 0] = number
        filled = np.flatnonzero(label.any((1, 2)))
        runs = np.split(filled, np.flatnonzero(np.diff(filled) > 1) + 1)
        label[np.setdiff1d(filled, max(runs, key=len))] = 0  # the gland is one run of slices: a slice apart is a stray stroke
        for name, array in (("labels", label), ("lesion", lesion)):
            image = sitk.GetImageFromArray(array)
            image.CopyInformation(t2)
            sitk.WriteImage(image, str(folder / f"{side}_{name}.nii.gz"), True)
        print(patient, side, date, t2.GetSize(), t2.GetSpacing(), np.bincount(label.ravel(), minlength=3)[1:].tolist(), int(lesion.sum()), flush=True)
