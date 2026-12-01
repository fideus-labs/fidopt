"""Duke-Breast-Cancer-MRI: one folder a patient, the pre-contrast and first post-contrast series of the patient's
pre-operative DCE MR, from TCIA (doi.org/10.7937/TCIA.e3sv-re93, CC BY-NC 4.0).

    python prepare.py --pin MAPPING [CASE ...]   source.json from the provider's file path mapping table
    python prepare.py --pool OUT                 one empty folder a patient of the pool, for fidopt draw
    python prepare.py RAW OUT [CASE ...]         the cases named, by default the descriptor's test and development cases

The provider's mapping table (Breast-Cancer-MRI-filepath_filename-mapping.xlsx on the collection's page, 51,952,623
bytes, ETag "318bbef-6053e667e6321") names each DICOM file's sequence as the provider sorted it: pre (the fat-saturated
T1-weighted gradient echo before contrast), post_1 to post_4 (the same sequence after it) and T1 (without fat
saturation). source.json pins, for each case, the series of its pre and post_1 files, their number of files and the
SHA-256 of their sorted SOP Instance UIDs; --pin writes it (it needs openpyxl). Another patient's are read the same
way from the table itself, fetched from its URL below and checked against its SHA-256 (openpyxl again).

A case is a patient:

- pre.nii.gz, the source: the pre series, read by SimpleITK (GDCM), its slices sorted along the slice normal, values
  unchanged;
- post1.nii.gz, the target: the post_1 series, read the same way. The provider gives the two as series of one
  examination, acquired one after the other with one geometry: the target must lie on the source's grid, or the case
  stops with an error; nothing is registered, the motion between the two stays;
- mask.nii.gz: the body in the field (breasts, chest wall), from the source alone: its voxels above the Otsu threshold
  of the log intensities of its non-zero voxels, the largest connected part, closed by 2 voxels and its holes filled
  slice by slice (as ISPY2_Syn's).

RAW receives each series from the NBIA API, which needs no account, one folder a series, checked against its pins.
The pool, the descriptor's strata, is the 922 patients but the 209 with one of the provider's breast and
fibroglandular tissue segmentations, which a segmentation dataset of these images takes: the 127 of the SEG series
(train_ids.csv and test_ids.csv on the collection's page) and the 100 of the 3D segmentation supplement, 18 in both.
Needs pydicom, SimpleITK, numpy and requests.
"""
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session, tcia_series

here = Path(__file__).parent
SOURCE = here / "source.json"
MAPPING = ("https://www.cancerimagingarchive.net/wp-content/uploads/Breast-Cancer-MRI-filepath_filename-mapping.xlsx",
           "109fb8bdfc3b28e0ccf6f4200e42a3a88cb32c490876b23212610dc6b6fe9d79")


def digest(uids) -> str:
    return hashlib.sha256("\n".join(sorted(uids)).encode()).hexdigest()


def series(raw: Path, pin: dict) -> sitk.Image:
    folder = tcia_series(raw, pin["series"])
    heads = {f: pydicom.dcmread(f, stop_before_pixels=True) for f in folder.glob("*.dcm")}
    if len(heads) != pin["files"] or digest(h.SOPInstanceUID for h in heads.values()) != pin["sop_uids_sha256"]:
        raise SystemExit(f"{pin['series']}: not the series pinned")
    first = next(iter(heads.values()))
    normal = np.cross(*np.reshape(np.array(first.ImageOrientationPatient, float), (2, 3)))
    files = sorted(heads, key=lambda f: float(np.dot(normal, np.array(heads[f].ImagePositionPatient, float))))
    return sitk.ReadImage([str(f) for f in files])


def body(image: sitk.Image) -> sitk.Image:
    log = sitk.Log(sitk.Cast(image, sitk.sitkFloat32) + 1)
    otsu = sitk.OtsuThresholdImageFilter()  # over the non-zero voxels, so that zero-filled air does not set it
    otsu.SetInsideValue(0), otsu.SetOutsideValue(1), otsu.SetMaskValue(1)
    mask = otsu.Execute(log, sitk.Cast(image > 0, sitk.sitkUInt8))
    parts = sitk.RelabelComponent(sitk.ConnectedComponent(mask), sortByObjectSize=True)
    mask = sitk.BinaryMorphologicalClosing(parts == 1, [2, 2, 2])
    slices = [sitk.BinaryFillhole(mask[:, :, k]) for k in range(mask.GetSize()[2])]
    for s in slices[1:]:
        s.CopyInformation(slices[0])
    filled = sitk.JoinSeries(slices)
    filled.CopyInformation(mask)
    return sitk.Cast(filled, sitk.sitkUInt8)


def names(args: list[str]) -> list[str]:
    info = json.loads((here / "dataset.json").read_text())
    return args or info["cases"] + info["development"]


def table(mapping, cases: list[str]) -> dict:
    """The pins of the cases from the provider's mapping table (a path or a file object)."""
    import openpyxl
    sheet = openpyxl.load_workbook(mapping, read_only=True).worksheets[0]
    found = {}  # (patient, sequence) -> {series: [sop uids]}
    for row in sheet.iter_rows(min_row=2, values_only=True):
        if row[1]:
            _, patient, sequence, _ = row[1].split("/")
            found.setdefault((patient, sequence), {}).setdefault(row[2].split("/")[3], []).append(row[0])
    pins = {}
    for case in cases:
        pins[case] = {}
        for sequence in ("pre", "post_1"):
            (uid, sops), = found[(case, sequence)].items()
            pins[case][sequence] = {"series": uid, "files": len(sops), "sop_uids_sha256": digest(sops)}
    return pins


if sys.argv[1] == "--pin":
    SOURCE.write_text(json.dumps(table(sys.argv[2], names(sys.argv[3:])), indent=1) + "\n")
elif sys.argv[1] == "--pool":
    info = json.loads((here / "dataset.json").read_text())
    for stratum in info["draw"]["strata"].values():
        for case in stratum:
            (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
else:
    raw, out, pins = Path(sys.argv[1]), Path(sys.argv[2]), json.loads(SOURCE.read_text())
    if other := [case for case in names(sys.argv[3:]) if case not in pins]:  # not pinned: read from the table
        data = _session().get(MAPPING[0], timeout=600).content
        if hashlib.sha256(data).hexdigest() != MAPPING[1]:
            raise SystemExit("the mapping table is not the one pinned")
        pins |= table(io.BytesIO(data), other)
    for case in names(sys.argv[3:]):
        source, target = series(raw, pins[case]["pre"]), series(raw, pins[case]["post_1"])
        if source.GetSize() != target.GetSize() or not (np.allclose(source.GetOrigin(), target.GetOrigin(), atol=1e-3) and
                np.allclose(source.GetDirection(), target.GetDirection(), atol=1e-6) and np.allclose(source.GetSpacing(), target.GetSpacing(), atol=1e-5)):
            raise SystemExit(f"{case}: the post-contrast series is not on the pre-contrast grid")
        target.CopyInformation(source)
        mask = body(source)
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(source, str(folder / "pre.nii.gz"), True)
        sitk.WriteImage(target, str(folder / "post1.nii.gz"), True)
        sitk.WriteImage(mask, str(folder / "mask.nii.gz"), True)
        print(case, source.GetSize(), np.round(source.GetSpacing(), 3), "mask", f"{np.mean(sitk.GetArrayViewFromImage(mask)):.2f}", flush=True)
