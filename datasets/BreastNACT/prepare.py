"""Breast-MRI-NACT-Pilot: one folder a patient, from TCIA (doi.org/10.7937/K9/TCIA.2016.QHsyhJKy).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Each patient had a DCE MR of the breast with the tumour before neoadjuvant chemotherapy (MRI 1), after its first
cycle (MRI 2), after the anthracycline cycles (MRI 3) and, for some, after a taxane (MRI 4): one unilateral sagittal
series a visit, fat-suppressed T1 3D gradient echo, a pre-contrast phase then two or more post-contrast phases. The
pre-contrast phase of MRI 1 is the fixed image, that of MRI 2 the moving one. Each visit has its own analysis by the
provider, as DICOM SEG on that visit's DCE grid:

- Labels: 1 the "Breast Tissue Segmentation", the pre-contrast image above a threshold (60% of the 95th percentile
  inside the operator's box around the tumour) that keeps the fibroglandular tissue and leaves out the suppressed fat.
- fixed_tumour, moving_tumour (the other label set "tumour", shown and never ranked): the "VOI PE Segmentation
  thresh=70", the voxels of that tissue inside the box that enhance by 70% or more on the early phase, whose volume is
  the study's functional tumour volume.

The visit is the SEG's Clinical Trial Time Point ID (T1 to T4). The DCE series is the study's series numbered as the
SEG's number divided by 10000 (the provider's numbering, Sref*10000 + 2001), checked against the images the SEG was
derived from, and the pre-contrast phase is the one the SEG's private SER timing indices (0117,1035) name first. The
frame positions of some of these SEG sit half a pixel off their image's, at the pixel corner: each frame is put on its
slice with its pixel (0, 0) on the image's, where the breast tissue mask is exactly the image above one value (printed).

The pool is the 49 of the collection's 64 patients whose MRI 2 the provider analysed (POOL), those with three or four
analysed visits: the 15 others have two, the second 62 to 179 days after MRI 1, where MRI 2 came 12 to 70 days after it.

The series come from the NBIA API, which needs no account, one folder a series in RAW. source.json freezes the
20 selected patients, the descriptor's test and development cases, and every DICOM file's SHA-256, checked even in an
existing cache. Another patient's series are those the API lists, each holding as many files as it lists, whose CRC-32
zipfile checks as it unpacks them. The images and the masks are written as NIfTI on the pre-contrast grid, nothing else
changed. Needs pydicom, SimpleITK, numpy and requests.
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

VISITS = {"fixed": "T1", "moving": "T2"}
POOL = [1, 3, 4, 6, 7, 8, 11, 12, 14, 15, 19, 20, 21, 22, 23, 24, 25, 26, 30, 31, 33, 34, 35, 36, 37, 40, 42, 43, 45,
        46, 47, 48, 49, 50, 51, 52, 53, 54, 56, 57, 58, 59, 61, 62, 63, 64, 65, 66, 68]  # UCSF-BR-<n>

if sys.argv[1] == "--pool":
    for n in POOL:
        (Path(sys.argv[2]) / f"UCSF-BR-{n:02d}").mkdir(parents=True, exist_ok=True)
    sys.exit()
raw, out = Path(sys.argv[1]), Path(sys.argv[2])
source = json.loads(Path(__file__).with_name("source.json").read_text())
descriptor = json.loads(Path(__file__).with_name("dataset.json").read_text())
names = sys.argv[3:] or descriptor["cases"] + descriptor["development"]
listing = source["listing"]
for patient in sorted(set(names) - {item["PatientID"] for item in listing}):  # not in source.json: as the API lists it
    with urllib.request.urlopen(f"{TCIA}getSeries?Collection={source['collection']}&PatientID={patient}&format=json", timeout=600) as response:
        listing = listing + json.load(response)
images = {item["SeriesInstanceUID"]: item["ImageCount"] for item in listing}


def checked_series(uid: str) -> list[Path]:
    files = sorted(tcia_series(raw, uid).glob("*.dcm"))
    if uid not in source["series"]:  # another patient's: the API's file count, zipfile having checked each CRC-32
        if len(files) != images[uid]:
            raise ValueError(f"{uid}: {len(files)} DICOM files where the NBIA API lists {images[uid]}")
        return files
    found = {}
    for path in files:
        with path.open("rb") as stream:
            found[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    if found != source["series"][uid]:
        raise ValueError(f"DICOM files differ from the pinned series: {uid}")
    return files


def mask(seg: pydicom.Dataset, image: sitk.Image) -> np.ndarray:
    orientation = seg.SharedFunctionalGroupsSequence[0].PlaneOrientationSequence[0].ImageOrientationPatient
    assert np.allclose(orientation, np.array(image.GetDirection()).reshape(3, 3).T[:2].ravel(), atol=1e-4)
    label = np.zeros(image.GetSize()[::-1], np.uint8)
    for frame, info in zip(seg.pixel_array.reshape(-1, seg.Rows, seg.Columns), seg.PerFrameFunctionalGroupsSequence):
        i, j, k = image.TransformPhysicalPointToContinuousIndex([float(v) for v in info.PlanePositionSequence[0].ImagePositionPatient])
        assert all(min(abs(v), abs(v - 0.5)) < 0.01 for v in (i, j)) and abs(k - round(k)) < 0.01, (i, j, k)  # at the centre or the corner
        label[round(k)][frame > 0] = 1
    return label


dce = {(item["StudyInstanceUID"], item["SeriesNumber"]): item["SeriesInstanceUID"] for item in listing if item["Modality"] == "MR"}
segs = {}  # patient -> visit -> {description: SEG file}
for item in listing:
    if item["SeriesDescription"] in ("Breast Tissue Segmentation", "VOI PE Segmentation thresh=70") and \
            item["PatientID"] in names:
        path = checked_series(item["SeriesInstanceUID"])[0]
        visit = pydicom.dcmread(path, stop_before_pixels=True).ClinicalTrialTimePointID
        segs.setdefault(item["PatientID"], {}).setdefault(visit, {})[item["SeriesDescription"]] = path

for patient in names:
    folder = out / patient
    folder.mkdir(parents=True, exist_ok=True)
    for side, visit in VISITS.items():
        tissue, tumour = (pydicom.dcmread(segs[patient][visit][d]) for d in ("Breast Tissue Segmentation", "VOI PE Segmentation thresh=70"))
        files = checked_series(dce[tissue.StudyInstanceUID, int(tissue.SeriesNumber) // 10000])
        headers = {f: pydicom.dcmread(f, stop_before_pixels=True) for f in files}
        files.sort(key=lambda f: int(headers[f].InstanceNumber))
        slices = len({tuple(headers[f].ImagePositionPatient) for f in files})
        assert len(files) % slices == 0, (patient, side, len(files), slices)
        phases = [files[n:n + slices] for n in range(0, len(files), slices)]
        timing = [int(v) for v in tissue[0x0117, 0x1035].value]
        sources = {s.ReferencedSOPInstanceUID for s in tissue.SourceImageSequence}
        uids = [{headers[f].SOPInstanceUID for f in phases[t]} for t in timing[:2]]
        assert len(sources & uids[0]) == tissue.NumberOfFrames and sources <= uids[0] | uids[1], (patient, side)
        normal = np.cross(*np.reshape([float(v) for v in headers[files[0]].ImageOrientationPatient], (2, 3)))
        pre = sorted(phases[timing[0]], key=lambda f: float(np.dot(normal, [float(v) for v in headers[f].ImagePositionPatient])))
        image = sitk.ReadImage([str(f) for f in pre])
        sitk.WriteImage(image, str(folder / f"{side}_T1.nii.gz"), True)
        masks = {name: mask(seg, image) for name, seg in (("labels", tissue), ("tumour", tumour))}
        for name, array in masks.items():
            label = sitk.GetImageFromArray(array)
            label.CopyInformation(image)
            sitk.WriteImage(label, str(folder / f"{side}_{name}.nii.gz"), True)
        frames = masks["labels"].any((1, 2))  # the slices the provider's mask covers
        values, tissue_mask = sitk.GetArrayFromImage(image)[frames], masks["labels"][frames] > 0
        centre = image.TransformContinuousIndexToPhysicalPoint([(n - 1) / 2 for n in image.GetSize()])
        print(patient, side, visit, headers[files[0]].StudyDate, image.GetSize(), image.GetSpacing(), f"phase {timing[0]} of {len(phases)}",
              f"centre x {centre[0]:.0f} mm", "tissue", int(tissue_mask.sum()), "above", values[tissue_mask].min(), "outside at most",
              values[~tissue_mask].max(), "tumour", int(masks["tumour"].sum()), flush=True)
