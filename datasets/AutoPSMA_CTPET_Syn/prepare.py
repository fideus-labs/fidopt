"""PSMA-PET-CT-Lesions (autoPET III and IV), CT to PET: one folder a study, from TCIA (doi.org/10.7937/r7ep-3x37).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

RAW receives the CT and PET series from the NBIA API, which needs no account (the defaced images, CC BY 4.0), one
folder a series, as ../AutoPSMA/prepare.py fetches and reads them. The pool is the 337 studies of the descriptor's
strata, each a patient's first study (the descriptor says which patients it leaves out): a patient's later study is no
case here. Each study is one PET/CT session on one of three scanners (Siemens Biograph mCT Flow 20,
Siemens Biograph 64-4R TruePoint, GE Discovery 690): the CT and the PET share one frame of reference. In each case
folder of OUT, all three on the PET's grid, as ../AutoPET_CTPET_Syn/prepare.py makes them for the FDG studies:

- CT.nii.gz: the CT brought onto the PET's grid as the challenge's conversion script brings it (lab-midas/
  TCIA_processing, tcia_dicom_to_nifti.py: nilearn's resample_to_img, a cubic spline, -1024 outside the CT), here with
  SimpleITK's cubic B-spline, rounded to whole Hounsfield units. The GE scanner's CTs fill the voxels around the
  reconstructed circle with -3024, set to air (-1024) first, as ../AutoPSMA/prepare.py does. A CT whose slices are not
  evenly spaced (PSMA_738bc5d9946240f3_1997-09-26: its thighs every 15 mm, the rest every 2.5 mm) is first filled in
  between its slices (read), where ITK's series reader would put them up to 18 cm off their place.
- SUV.nii.gz: the PET (Bq/mL, each slice's rescale slope applied by the reader) in body-weight SUV, with
  ../AutoPET_CTPET_Syn/prepare.py's suv_factor: the weight over the dose decayed from the injection to the start of
  the series, the time all three scanners correct every slice to (DecayCorrection START); float32.
- mask.nii.gz: the body where the PET holds data, as ../AutoPET_CTPET_Syn/prepare.py's body makes it: the CT above
  -500 HU and the air it encloses in the body (the lungs and airways), opened by one voxel in the slice so that the
  table comes apart, its largest component, each slice's holes filled, minus the voxels where the PET reads exactly 0
  (its defaced box, the air, the edges of its axial field).

One study drawn was taken out of the pool and the draw redone: PSMA_e3c4639102fe5c51_2003-08-19, whose header puts
the injection 7.2 minutes before the PET starts while its image shows an hour's uptake, so that no SUV can be computed
(suv_factor stops on it). Needs pydicom, SimpleITK, numpy and requests.
"""
import importlib.util
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fetch import TCIA, tcia_series  # noqa: E402


def sibling(name: str):
    """A sibling dataset's prepare.py, whose functions are reused."""
    spec = importlib.util.spec_from_file_location(f"{name}_prepare", HERE.parent / name / "prepare.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read(folder: Path, uid: str, fill: bool = False) -> sitk.Image:
    """The series as ../AutoPSMA/prepare.py reads it, when its slices are evenly spaced. ITK's series reader spreads the
    slices evenly from the first to the last, so that a series whose slices are not would come out stretched, each slice
    off its place: such a CT (fill) is filled in between its slices, linearly, on the grid of its smallest step, and any
    other such series stops prepare.py."""
    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(folder), uid)
    headers = [pydicom.dcmread(f, stop_before_pixels=True) for f in files]
    normal = np.cross(*np.array(headers[0].ImageOrientationPatient, float).reshape(2, 3))
    corners = np.array([h.ImagePositionPatient for h in headers], float)
    order = np.argsort(corners @ normal)
    files, corners = [files[i] for i in order], corners[order]
    z = corners @ normal
    steps = np.diff(z)
    if np.ptp(steps) < 0.01:
        return sitk.ReadImage(files)
    assert fill and np.allclose(corners - np.outer(z - z[0], normal), corners[0], atol=0.01), folder  # parallel slices on one line
    grid = z[0] + steps.min() * np.arange(round((z[-1] - z[0]) / steps.min()) + 1)
    k = np.minimum(np.searchsorted(z, grid, "right") - 1, len(z) - 2)
    w = ((grid - z[k]) / steps[k]).astype(np.float32)[:, None, None]
    slices = np.stack([sitk.GetArrayFromImage(sitk.ReadImage(f))[0] for f in files]).astype(np.float32)
    image, first = sitk.GetImageFromArray((1 - w) * slices[k] + w * slices[k + 1]), sitk.ReadImage(files[0])
    image.SetOrigin(first.GetOrigin()), image.SetDirection(first.GetDirection()), image.SetSpacing((*first.GetSpacing()[:2], float(steps.min())))
    return image


def prepare(raw: Path, out: Path, names: list[str]) -> None:
    auto, syn = sibling("AutoPSMA"), sibling("AutoPET_CTPET_Syn")
    with urllib.request.urlopen(f"{TCIA}getSeries?Collection=PSMA-PET-CT-Lesions&format=json", timeout=600) as response:
        listing = json.load(response)
    studies = {}
    for item in listing:
        studies.setdefault(f"{item['PatientID']}_{item['StudyDate'][:10]}", {})[item["Modality"]] = item["SeriesInstanceUID"]
    info = json.loads((HERE / "dataset.json").read_text())
    for name in names or info["cases"] + info["development"]:
        uids, folder = studies[name], out / name
        folder.mkdir(parents=True, exist_ok=True)
        series = tcia_series(raw, uids["PT"])
        pet = sitk.Cast(read(series, uids["PT"]), sitk.sitkFloat32) * syn.suv_factor(series)
        ct = read(tcia_series(raw, uids["CT"]), uids["CT"], fill=True)
        ct = sitk.Mask(ct, ct != auto.PADDING, -1024)  # outside the GE scanner's reconstructed circle: air
        ct = sitk.Cast(sitk.Round(sitk.Resample(ct, pet, sitk.Transform(), sitk.sitkBSpline, -1024, sitk.sitkFloat32)), sitk.sitkInt16)
        mask = syn.body(ct, pet)
        for image, file in ((ct, "CT"), (pet, "SUV"), (mask, "mask")):
            sitk.WriteImage(image, str(folder / f"{file}.nii.gz"), True)
        inside = sitk.GetArrayViewFromImage(pet)[sitk.GetArrayViewFromImage(mask) > 0]
        print(name, pet.GetSize(), pet.GetSpacing(), f"SUV in the body: median {np.median(inside):.2f}, max {inside.max():.1f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        for name in set().union(*json.loads((HERE / "dataset.json").read_text())["draw"]["strata"].values()):
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    else:
        prepare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
