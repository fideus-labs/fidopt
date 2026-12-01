"""ACRIN-NSCLC-FDG-PET (ACRIN 6668), CT to PET: one folder a patient, from TCIA (doi.org/10.7937/tcia.2019.30ilqfcl).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

RAW receives the CT and PET series from the NBIA API, which needs no account (CC BY 3.0), one folder a series. The pool
is the 129 patients with an eligible paired session, as the descriptor's strata list them by scanner: eligibility reads
the DICOM headers, so the list is the descriptor's rather than redrawn from the API. A case's two series are an
attenuation-corrected FDG PET and a CT of the patient's first PET/CT study, by date and time, in which both are original
images, the PET's header gives the SUV (Bq/mL decay-corrected to the start of the series, a weight, a dose in becquerels
injected 30 minutes to 3 hours before) and counts every slice the series holds, and the CT, not a localizer, shares the
PET's frame of reference: of several such PETs the first acquired, of several such CTs the one with the most slices,
then the finest pixels, then the lowest series number. SERIES pins those of the test and development cases;
first_session finds any patient's through the API, from one header a series. In each case folder of OUT, all three on
the PET's grid, as ../AutoPET_CTPET_Syn/prepare.py makes them:

- CT.nii.gz: the CT brought onto the PET's grid by a cubic B-spline, -1024 outside the CT, rounded to whole Hounsfield
  units. Values under -1024 (the GE scanners' padding around the reconstructed circle, -3024 or -2000) are air first.
- SUV.nii.gz: the PET in Bq/mL (each slice's own rescale slope) in body-weight SUV, with
  ../AutoPET_CTPET_Syn/prepare.py's suv_factor: the weight over the dose decayed from the injection to the start of the
  series, the time the scanners correct every slice to (DecayCorrection START); float32.
- mask.nii.gz: the body where the PET holds data, ../AutoPET_CTPET_Syn/prepare.py's body: the CT above -500 HU and
  the air it encloses in the body (the lungs and airways), opened by one voxel in the slice, its largest component,
  each slice's holes filled, minus the voxels where the PET reads exactly 0.

A series is read slice by slice (read): the grid comes from the slices' own positions, sorted along the slice normal,
and a series with a slice more than 0.1 mm off the even grid from its first slice to its last stops prepare.py, so that
neither a series stored feet first nor a missing slice can move the anatomy. Other datasets use read(), and prepare()
with their own SERIES; prepare() takes a function that finds the series of a case SERIES does not pin. Needs pydicom,
SimpleITK, numpy and requests.
"""
import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fetch import TCIA, _session, tcia_series  # noqa: E402

SERIES = {  # case: (PET series, CT series)
    "ACRIN-NSCLC-FDG-PET-016": ("1.3.6.1.4.1.14519.5.2.1.7009.2403.280317026517416850126150607518",
                                "1.3.6.1.4.1.14519.5.2.1.7009.2403.175577333926845185182844125805"),
    "ACRIN-NSCLC-FDG-PET-033": ("1.3.6.1.4.1.14519.5.2.1.7009.2403.293972663628228479775872288150",
                                "1.3.6.1.4.1.14519.5.2.1.7009.2403.133084208412260248057119819465"),
    "ACRIN-NSCLC-FDG-PET-039": ("1.3.6.1.4.1.14519.5.2.1.7009.2403.383453362916938808634214887302",
                                "1.3.6.1.4.1.14519.5.2.1.7009.2403.168930207270688317286661380005"),
    "ACRIN-NSCLC-FDG-PET-046": ("1.3.6.1.4.1.14519.5.2.1.7009.2403.260587834574595796898293840167",
                                "1.3.6.1.4.1.14519.5.2.1.7009.2403.155233991955029094001805667991"),
    "ACRIN-NSCLC-FDG-PET-087": ("1.3.6.1.4.1.14519.5.2.1.7009.2403.332928463695388690964116332359",
                                "1.3.6.1.4.1.14519.5.2.1.7009.2403.640794641925296078172133324627"),
    "ACRIN-NSCLC-FDG-PET-091": ("1.3.6.1.4.1.14519.5.2.1.7009.2403.166985126921890479592626259342",
                                "1.3.6.1.4.1.14519.5.2.1.7009.2403.100073898689165897025387739093"),
    "ACRIN-NSCLC-FDG-PET-096": ("1.3.6.1.4.1.14519.5.2.1.7009.2403.238336210156409430986646843484",
                                "1.3.6.1.4.1.14519.5.2.1.7009.2403.124541351401102560222006292963"),
    "ACRIN-NSCLC-FDG-PET-102": ("1.3.6.1.4.1.14519.5.2.1.7009.2403.262205718136083284150128682510",
                                "1.3.6.1.4.1.14519.5.2.1.7009.2403.248808916536079042325689179076"),
    "ACRIN-NSCLC-FDG-PET-110": ("1.3.6.1.4.1.14519.5.2.1.7009.2403.247858578334493251394811373532",
                                "1.3.6.1.4.1.14519.5.2.1.7009.2403.108724911802667471401976456818"),
    "ACRIN-NSCLC-FDG-PET-115": ("1.3.6.1.4.1.14519.5.2.1.7009.2403.290102678478932409394062820337",
                                "1.3.6.1.4.1.14519.5.2.1.7009.2403.231990656295196131767222070694"),
    "ACRIN-NSCLC-FDG-PET-128": ("1.3.6.1.4.1.14519.5.2.1.7009.2403.157268051641494161971218380015",
                                "1.3.6.1.4.1.14519.5.2.1.7009.2403.739904253565394497181631340749"),
    "ACRIN-NSCLC-FDG-PET-129": ("1.3.6.1.4.1.14519.5.2.1.7009.2403.305933627668294984286584962074",
                                "1.3.6.1.4.1.14519.5.2.1.7009.2403.574762307886241884427045327588"),
    "ACRIN-NSCLC-FDG-PET-137": ("1.3.6.1.4.1.14519.5.2.1.7009.2403.231181880592920274104377663722",
                                "1.3.6.1.4.1.14519.5.2.1.7009.2403.155236395745191331085680339379"),
    "ACRIN-NSCLC-FDG-PET-139": ("1.3.6.1.4.1.14519.5.2.1.7009.2403.217564874042322974166217140234",
                                "1.3.6.1.4.1.14519.5.2.1.7009.2403.248622149357664054664524912259"),
    "ACRIN-NSCLC-FDG-PET-143": ("1.3.6.1.4.1.14519.5.2.1.7009.2403.179800627791806140789537765237",
                                "1.3.6.1.4.1.14519.5.2.1.7009.2403.296086630673740906183192556205"),
    "ACRIN-NSCLC-FDG-PET-144": ("1.3.6.1.4.1.14519.5.2.1.7009.2403.952845662357877740089227122596",
                                "1.3.6.1.4.1.14519.5.2.1.7009.2403.561604484814157974453572488530"),
    "ACRIN-NSCLC-FDG-PET-145": ("1.3.6.1.4.1.14519.5.2.1.7009.2403.213178991870822031340041128899",
                                "1.3.6.1.4.1.14519.5.2.1.7009.2403.793414223210387869307533074404"),
    "ACRIN-NSCLC-FDG-PET-168": ("1.3.6.1.4.1.14519.5.2.1.7009.2403.181332018005475460133976091025",
                                "1.3.6.1.4.1.14519.5.2.1.7009.2403.714909766067680146507613296861"),
    "ACRIN-NSCLC-FDG-PET-171": ("1.3.6.1.4.1.14519.5.2.1.7009.2403.146277501803242743359452710582",
                                "1.3.6.1.4.1.14519.5.2.1.7009.2403.104060039498240889280995301857"),
    "ACRIN-NSCLC-FDG-PET-192": ("1.3.6.1.4.1.14519.5.2.1.7009.2403.218927594792309320256697699251",
                                "1.3.6.1.4.1.14519.5.2.1.7009.2403.227588537260677707967481553867"),
    "ACRIN-NSCLC-FDG-PET-232": ("1.3.6.1.4.1.14519.5.2.1.7009.2403.284347667912258070380325133561",
                                "1.3.6.1.4.1.14519.5.2.1.7009.2403.142795607374441815331134489210"),
}


def sibling(name: str):
    """A sibling dataset's prepare.py, whose functions are reused."""
    spec = importlib.util.spec_from_file_location(f"{name}_prepare", HERE.parent / name / "prepare.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read(folder: Path) -> sitk.Image:
    """The series in float32, each slice under its own rescale slope and intercept, on the grid its slices' positions
    give: sorted along the normal of the slices, each of which must lie within 0.1 mm of the even grid from the first
    to the last (the GE scanners' bed positions join 0.02 to 0.08 mm off)."""
    slices = [pydicom.dcmread(f) for f in sorted(folder.glob("*.dcm"))]
    first = slices[0]
    along = np.array(first.ImageOrientationPatient, float).reshape(2, 3)  # along a row, down a column
    normal = np.cross(*along)
    assert all(np.allclose(s.ImageOrientationPatient, first.ImageOrientationPatient, atol=1e-4) and (s.Rows, s.Columns) == (first.Rows, first.Columns)
               and np.allclose(s.PixelSpacing, first.PixelSpacing, atol=1e-4) for s in slices), folder
    slices.sort(key=lambda s: float(np.dot(s.ImagePositionPatient, normal)))
    corners = np.array([s.ImagePositionPatient for s in slices], float)
    z = corners @ normal
    step = (z[-1] - z[0]) / (len(z) - 1)
    off = np.abs(corners - (corners[0] + np.outer(np.arange(len(z)) * step, normal))).max()  # from the even grid, in mm
    assert step > 0 and off < 0.1, (folder, off, np.unique(np.diff(z).round(2)))
    image = sitk.GetImageFromArray(np.stack([s.pixel_array * np.float32(s.RescaleSlope) + np.float32(s.RescaleIntercept) for s in slices]).astype(np.float32))
    image.SetOrigin(corners[0].tolist())
    image.SetSpacing((float(first.PixelSpacing[1]), float(first.PixelSpacing[0]), float(step)))
    image.SetDirection(np.stack([*along, normal], axis=1).ravel().tolist())
    return image


def header(uid: str) -> pydicom.Dataset:
    """The header of one image of the series, as the NBIA API serves it."""
    session = _session()
    sop = session.get(f"{TCIA}getSOPInstanceUIDs", params={"SeriesInstanceUID": uid, "format": "json"}, timeout=600).json()[0]["SOPInstanceUID"]
    reply = session.get(f"{TCIA}getSingleImage", params={"SeriesInstanceUID": uid, "SOPInstanceUID": sop}, timeout=600)
    reply.raise_for_status()
    return pydicom.dcmread(io.BytesIO(reply.content), stop_before_pixels=True)


def gives_suv(pet: pydicom.Dataset) -> bool:
    """Whether the PET's header gives the body-weight SUV as ../AutoPET_CTPET_Syn/prepare.py's suv_factor reads it."""
    seconds = lambda tm: int(tm[:2]) * 3600 + int(tm[2:4]) * 60 + float(tm[4:])  # a DICOM TM, HHMMSS.FFFFFF
    try:
        drug = pet.RadiopharmaceuticalInformationSequence[0]
        return (pet.Units == "BQML" and pet.DecayCorrection == "START" and "ATTN" in pet.CorrectedImage and float(pet.PatientWeight) > 0
                and float(drug.RadionuclideTotalDose) > 1e6 and float(drug.RadionuclideHalfLife) > 0  # a dose in Bq, not MBq
                and 1800 < seconds(pet.SeriesTime) - seconds(drug.RadiopharmaceuticalStartTime) < 3 * 3600)
    except (AttributeError, IndexError, TypeError, ValueError):  # a value missing or empty
        return False


def first_session(patient: str) -> tuple[str, str]:
    """The patient's (PET, CT) series by the rule SERIES follows (see above), through the NBIA API."""
    listing = _session().get(f"{TCIA}getSeries", params={"Collection": "ACRIN-NSCLC-FDG-PET", "PatientID": patient, "format": "json"}, timeout=600).json()
    with_ct = {item["StudyInstanceUID"] for item in listing if item["Modality"] == "CT"}
    pets = [(header(item["SeriesInstanceUID"]), item) for item in listing if item["Modality"] == "PT" and item["StudyInstanceUID"] in with_ct]
    order = lambda p: (p[0].get("StudyDate", ""), p[0].get("StudyTime", ""), p[0].get("SeriesTime", ""), int(p[0].get("SeriesNumber") or 0))
    for pet, item in sorted(pets, key=order):
        if pet.ImageType[0] == "ORIGINAL" and gives_suv(pet) and int(pet.get("NumberOfSlices") or item["ImageCount"]) == item["ImageCount"]:
            cts = [(header(ct["SeriesInstanceUID"]), ct) for ct in listing if ct["Modality"] == "CT" and ct["StudyInstanceUID"] == item["StudyInstanceUID"]]
            cts = [(h, ct) for h, ct in cts if h.get("FrameOfReferenceUID") == pet.FrameOfReferenceUID and h.ImageType[0] == "ORIGINAL"
                   and "LOCALIZER" not in h.ImageType]
            if cts:
                best = max(cts, key=lambda c: (c[1]["ImageCount"], -float(c[0].PixelSpacing[0]), -int(c[0].get("SeriesNumber") or 0)))
                return item["SeriesInstanceUID"], best[1]["SeriesInstanceUID"]
    raise SystemExit(f"{patient}: no PET/CT study whose PET gives the SUV with a CT of its frame")


def prepare(series: dict, raw: Path, out: Path, names: list[str], find=None) -> None:
    """The cases named into OUT, each from its (PET, CT) series in series, or from find(case) for a case series does
    not hold when find is given."""
    syn = sibling("AutoPET_CTPET_Syn")
    for name in names:
        (pet_uid, ct_uid), folder = series[name] if name in series or find is None else find(name), out / name
        folder.mkdir(parents=True, exist_ok=True)
        pet_files, ct_files = tcia_series(raw, pet_uid), tcia_series(raw, ct_uid)
        frames = {pydicom.dcmread(next(f.glob("*.dcm")), stop_before_pixels=True).FrameOfReferenceUID for f in (pet_files, ct_files)}
        assert len(frames) == 1, name  # one session, one frame of reference
        pet = read(pet_files) * syn.suv_factor(pet_files)
        ct = sitk.Maximum(read(ct_files), -1024)  # the padding around the reconstructed circle: air
        ct = sitk.Cast(sitk.Round(sitk.Resample(ct, pet, sitk.Transform(), sitk.sitkBSpline, -1024, sitk.sitkFloat32)), sitk.sitkInt16)
        mask = syn.body(ct, pet)
        for image, file in ((ct, "CT"), (pet, "SUV"), (mask, "mask")):
            sitk.WriteImage(image, str(folder / f"{file}.nii.gz"), True)
        inside = sitk.GetArrayViewFromImage(pet)[sitk.GetArrayViewFromImage(mask) > 0]
        print(name, pet.GetSize(), np.round(pet.GetSpacing(), 2), f"SUV in the body: median {np.median(inside):.2f}, max {inside.max():.1f}", flush=True)


if __name__ == "__main__":
    info = json.loads((HERE / "dataset.json").read_text())
    if sys.argv[1] == "--pool":
        for case in set().union(*info["draw"]["strata"].values()):
            (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    else:
        prepare(SERIES, Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or info["cases"] + info["development"], first_session)
