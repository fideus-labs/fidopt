"""I-SPY2: one folder a patient, the pre-contrast and early post-contrast phases of its pre-treatment DCE, from TCIA
(doi.org/10.7937/TCIA.D8Z0-9T85).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Each patient had a breast DCE MR before treatment (T0), axial and bilateral, a pre-contrast phase then post-contrast
phases of 80 to 100 s each. The provider's laboratory (UCSF's Breast Imaging Research Program) stored every phase of
it in one series, "ISPY2: VOLSER: uni-lateral cropped: original DCE" (the breast with the tumour, cropped by whole
voxels at the acquired spacing) or, where the acquisition had fewer than 384 voxels a row, "ISPY2: VOLSER: bi-lateral:
original DCE", the whole field. Its percent enhancement and SER maps are computed on that series; the SER map's private
tag (0117,1035), "SER timing indices", names the 0-origin indices of the pre-contrast, early and late phases it used
(the early one at an effective 120 to 150 s after injection, the late one near 450 s). A case is a patient:

- pre.nii.gz, the source: the phase the SER timing indices name first (pre-contrast);
- early.nii.gz, the target: the phase they name second (early post-contrast). Both phases are slices of one series
  and one acquisition, on the same slice positions: the target lies on the source's grid as delivered, nothing is
  registered (the motion between the two phases stays);
- mask.nii.gz: the body in the field (breast, chest wall), made from the source alone: its voxels above the Otsu
  threshold of the log intensities of its non-zero voxels, which sets the air apart from the fat the sequence
  suppresses (some scanners fill the air with zeros, which would pull the threshold into the air's noise), the largest
  connected part, closed by 2 voxels and its holes filled slice by slice.

The phases are told apart by Temporal Position Identifier (0020,0100), which must run over the 0-origin phases the
series' (0117,1030) counts, each phase on the same slice positions. Each phase is read by SimpleITK (GDCM), its slices
sorted along the slice normal, values unchanged: the series must carry one rescale slope and intercept, or none.

RAW receives the two series of each patient from the NBIA API, which needs no account (version 1, CC BY 4.0), one
folder a series. The pool is the 717 patients of the 719 with a T0 study holding a VOLSER original DCE (ISPY2-733962
and ISPY2-835137 have none), as the API lists them. Needs pydicom, SimpleITK, numpy and requests.
"""
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import TCIA, tcia_series


def phase(heads: dict, index: int) -> sitk.Image:
    """The phase's slices, sorted along the slice normal, as SimpleITK reads them."""
    files = [f for f, h in heads.items() if int(h.TemporalPositionIdentifier) == index]
    normal = np.cross(*np.reshape(np.array(heads[files[0]].ImageOrientationPatient, float), (2, 3)))
    files.sort(key=lambda f: float(np.dot(normal, np.array(heads[f].ImagePositionPatient, float))))
    return sitk.ReadImage([str(f) for f in files])


def body(image: sitk.Image) -> sitk.Image:
    log = sitk.Log(sitk.Cast(image, sitk.sitkFloat32) + 1)
    otsu = sitk.OtsuThresholdImageFilter()  # over the non-zero voxels: the zeros some scanners fill the air with would set it in the air's noise
    otsu.SetInsideValue(0), otsu.SetOutsideValue(1), otsu.SetMaskValue(1)
    mask = otsu.Execute(log, sitk.Cast(image > 0, sitk.sitkUInt8))
    parts = sitk.RelabelComponent(sitk.ConnectedComponent(mask), sortByObjectSize=True)
    mask = sitk.BinaryMorphologicalClosing(parts == 1, [2, 2, 2])
    slices = [sitk.BinaryFillhole(mask[:, :, k]) for k in range(mask.GetSize()[2])]
    for s in slices[1:]:  # an oblique grid gives each slice its own origin; the volume's geometry is set below
        s.CopyInformation(slices[0])
    filled = sitk.JoinSeries(slices)
    filled.CopyInformation(mask)
    return sitk.Cast(filled, sitk.sitkUInt8)


def volser() -> dict:
    """patient -> {"dce": uid, "ser": uid}: the VOLSER series of the T0 studies, as the NBIA API lists them."""
    with urllib.request.urlopen(f"{TCIA}getSeries?Collection=ISPY2&format=json", timeout=600) as response:
        listing = [s for s in json.load(response) if s.get("StudyDesc", "").endswith("T0") and s.get("SeriesDescription", "").startswith("ISPY2: VOLSER:")]
    series = {}  # patient -> {"dce": uid, "ser": uid}
    for s in listing:
        kind = "dce" if s["SeriesDescription"].endswith("original DCE") else "ser" if s["SeriesDescription"].endswith(": SER") else None
        if kind:
            assert kind not in series.get(s["PatientID"], {}), (s["PatientID"], kind)
            series.setdefault(s["PatientID"], {})[kind] = s["SeriesInstanceUID"]
    return series


def main(raw: Path, out: Path, names: list[str]) -> None:
    series = volser()
    for patient in names:
        ser = pydicom.dcmread(next(tcia_series(raw, series[patient]["ser"]).glob("*.dcm")), stop_before_pixels=True)
        pre, early, late = (int(v) for v in ser[0x0117, 0x1035].value)
        heads = {f: pydicom.dcmread(f, stop_before_pixels=True) for f in tcia_series(raw, series[patient]["dce"]).glob("*.dcm")}
        first = next(iter(heads.values()))
        phases = int(first[0x0117, 0x1030].value)
        positions = {}
        for f, h in heads.items():
            positions.setdefault(int(h.TemporalPositionIdentifier), set()).add(tuple(np.round(np.array(h.ImagePositionPatient, float), 3)))
        assert sorted(positions) == list(range(phases)) and len({frozenset(p) for p in positions.values()}) == 1, (patient, sorted(positions), phases)
        scaling = {(h.get("RescaleSlope"), h.get("RescaleIntercept")) for h in heads.values()}
        assert len(scaling) == 1, (patient, scaling)
        delays = [float(v) for v in first[0x0117, 0x1034].value]
        source, target = phase(heads, pre), phase(heads, early)
        assert source.GetSize() == target.GetSize() and np.allclose(source.GetOrigin(), target.GetOrigin()) and \
            np.allclose(source.GetDirection(), target.GetDirection()) and np.allclose(source.GetSpacing(), target.GetSpacing())
        mask = body(source)
        folder = out / patient
        folder.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(source, str(folder / "pre.nii.gz"), True)
        sitk.WriteImage(target, str(folder / "early.nii.gz"), True)
        sitk.WriteImage(mask, str(folder / "mask.nii.gz"), True)
        print(patient, first.Manufacturer, first.ManufacturerModelName, first.get("MagneticFieldStrength"), first.SeriesDescription.split(": ")[2],
              source.GetSize(), np.round(source.GetSpacing(), 3), f"{phases} phases, pre {pre} early {early} late {late},",
              f"early at {delays[early]:.0f} s", "scaling", scaling.pop(), "mask", f"{np.mean(sitk.GetArrayViewFromImage(mask)):.2f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        for patient, kinds in volser().items():
            if "dce" in kinds:
                (Path(sys.argv[2]) / patient).mkdir(parents=True, exist_ok=True)
        sys.exit()
    info = json.loads((Path(__file__).parent / "dataset.json").read_text())
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or info["cases"] + info["development"])
