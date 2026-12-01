"""FDG-PET-CT-Lesions (autoPET), CT to PET: one folder a study, from TCIA (doi.org/10.7937/gkr0-xv29).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

RAW receives the CT and PET series from the NBIA API, which needs no account (the defaced images, CC BY 4.0), one
folder a series, as ../AutoPETCT/prepare.py fetches and reads them. The pool is the collection's 1,014 studies, as the
API lists them. Each study is one PET/CT session on one Siemens Biograph mCT: the CT and the PET share one frame of
reference. In each case folder of OUT, all three on the PET's grid:

- CT.nii.gz: the CT brought onto the PET's grid as the challenge's conversion script brings it (lab-midas/
  TCIA_processing, tcia_dicom_to_nifti.py: nilearn's resample_to_img, a cubic spline, -1024 outside the CT), here with
  SimpleITK's cubic B-spline, rounded to whole Hounsfield units.
- SUV.nii.gz: the PET (Bq/mL, each slice's rescale slope applied by the reader) in body-weight SUV, as the provider's
  NIfTI release computes it since its version 2 (QIBA, with z-rad): the weight over the dose decayed from the injection
  to the start of the series, the time the scanner corrects every slice to; float32.
- mask.nii.gz: the body where the PET holds data: the CT above -500 HU and the air it encloses in the body (the lungs
  and airways; body says how), opened by one voxel in the slice so that the table comes apart, its largest component,
  each slice's holes filled, minus the voxels where the PET reads exactly 0 (its defaced box, and the edges of its
  axial field).

On the study compared (PETCT_3049d4f1a4_2002-02-24), the CT and the SUV agree with the provider's NIfTI release (FDAT,
version 2) outside the defaced boxes, which it does not have. Needs pydicom, SimpleITK and numpy.
"""
import importlib.util
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import TCIA, tcia_series  # noqa: E402

HERE = Path(__file__).resolve().parent


def sibling(name: str):
    """A sibling dataset's prepare.py, whose functions are reused."""
    spec = importlib.util.spec_from_file_location(f"{name}_prepare", HERE.parent / name / "prepare.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def suv_factor(folder: Path) -> float:
    """Body-weight SUV per Bq/mL: the scanner decay-corrects every slice to the start of the series (DecayCorrection
    START, no slice acquired before it), so the dose is decayed from the injection to that time."""
    headers = [pydicom.dcmread(f, stop_before_pixels=True) for f in sorted(folder.glob("*.dcm"))]
    first, drug = headers[0], headers[0].RadiopharmaceuticalInformationSequence[0]
    seconds = lambda tm: int(tm[:2]) * 3600 + int(tm[2:4]) * 60 + float(tm[4:])  # a DICOM TM, HHMMSS.FFFFFF
    start = seconds(first.SeriesTime)
    elapsed = start - seconds(drug.RadiopharmaceuticalStartTime)
    assert first.Units == "BQML" and first.DecayCorrection == "START" and 1800 < elapsed < 3 * 3600, folder
    assert min(seconds(h.AcquisitionTime) for h in headers) > start - 1, folder  # the first slices may read microseconds early
    return float(first.PatientWeight) * 1000 / (float(drug.RadionuclideTotalDose) * 0.5 ** (elapsed / float(drug.RadionuclideHalfLife)))


def body(ct: sitk.Image, pet: sitk.Image) -> sitk.Image:
    """The body where the PET holds data: the CT above -500 HU with the air it encloses inside the body, opened by one
    voxel in the slice so that the table comes apart, its largest component, each slice's holes filled, minus the
    voxels where the PET reads exactly 0.

    On the PET's grid a chest wall can be one or two voxels thick: opened alone, it breaks, and the lung behind it no
    longer is a hole of its slice. So the air each slice of the CT encloses is added first, in its 3D pieces, where the
    body made without it (opened, largest component, holes filled) already holds most of a piece: the lungs and the
    airways, held on the slices whose wall is whole, join; the table's hollow and the air the table and the back
    enclose, which that body never holds, stay out."""
    def fill(mask: sitk.Image) -> sitk.Image:  # each slice's holes filled
        filled = sitk.JoinSeries([sitk.BinaryFillhole(mask[:, :, k]) for k in range(mask.GetSize()[2])])
        filled.CopyInformation(mask)
        return filled
    solid = lambda mask: fill(sitk.RelabelComponent(sitk.ConnectedComponent(sitk.BinaryMorphologicalOpening(mask, [1, 1, 0])), sortByObjectSize=True) == 1)
    dense = ct > -500
    pieces = sitk.ConnectedComponent(fill(dense) & ~dense)
    held = sitk.LabelIntensityStatisticsImageFilter()
    held.Execute(pieces, sitk.Cast(solid(dense), sitk.sitkFloat32))
    air = sitk.ChangeLabel(pieces, {label: 0 for label in held.GetLabels() if held.GetMean(label) < 0.5}) > 0
    return sitk.Cast(solid(dense | air) & (pet != 0), sitk.sitkUInt8)


def studies() -> dict[str, dict[str, str]]:
    """Each study of the collection, {modality: series UID}, as the NBIA API lists them."""
    with urllib.request.urlopen(f"{TCIA}getSeries?Collection=FDG-PET-CT-Lesions&format=json", timeout=600) as response:
        listing = json.load(response)
    found = {}
    for item in listing:
        found.setdefault(f"{item['PatientID']}_{item['StudyDate'][:10]}", {})[item["Modality"]] = item["SeriesInstanceUID"]
    return found


def prepare(raw: Path, out: Path, names: list[str]) -> None:
    auto, listed = sibling("AutoPETCT"), studies()
    info = json.loads((HERE / "dataset.json").read_text())
    for name in names or info["cases"] + info["development"]:
        uids, folder = listed[name], out / name
        folder.mkdir(parents=True, exist_ok=True)
        series = tcia_series(raw, uids["PT"])
        pet = sitk.Cast(auto.read(series, uids["PT"]), sitk.sitkFloat32) * suv_factor(series)
        ct = auto.read(tcia_series(raw, uids["CT"]), uids["CT"])
        ct = sitk.Cast(sitk.Round(sitk.Resample(ct, pet, sitk.Transform(), sitk.sitkBSpline, -1024, sitk.sitkFloat32)), sitk.sitkInt16)
        mask = body(ct, pet)
        for image, file in ((ct, "CT"), (pet, "SUV"), (mask, "mask")):
            sitk.WriteImage(image, str(folder / f"{file}.nii.gz"), True)
        inside = sitk.GetArrayViewFromImage(pet)[sitk.GetArrayViewFromImage(mask) > 0]
        print(name, pet.GetSize(), f"SUV in the body: median {np.median(inside):.2f}, max {inside.max():.1f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        for name in studies():
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    else:
        prepare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
