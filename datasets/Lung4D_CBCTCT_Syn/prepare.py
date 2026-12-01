"""4D-Lung, CBCT to CT: one folder a case, from the TCIA collection (doi.org/10.7937/K9/TCIA.2016.ELN8YGLE).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

cases.json names each case's two series, the 50% phase of a 4D cone-beam CT and the 50% phase of a 4D fan-beam CT of
the same patient. They come from the NBIA API, which needs no account, one folder a series in RAW. The ten patients
are those L2R_ThoraxCBCT does not hold (it holds 100, 101, 102, 105, 108, 109, 110, 111, 114 and 117, matched by
image); put in the order of sha256("2026:4D-Lung:<patient>"), the first five (106, 112, 113, 116, 119) give the test
cases and the last five (103, 104, 107, 115, 118) the development cases. A patient gives two cases: its first 4D CT
with the cone-beam session nearest in days, and its last 4D CT with the nearest other session (the patient's last
session when it has one 4D CT with named phases: 103, 104, 106). The pool is the 20 cases cases.json names.

Each transform was made once by the corpus, the CT fixed and the CBCT moving, and is applied here, never computed
again: transforms/<case>.npz holds the box of the CT's grid the CBCT's field of view reaches (start and size, in
voxels) and the transform, a CT point x going to the CBCT point outer(bspline(inner(x))): inner, the registration's
rigid stage, and outer, the rigid start it began from (each a matrix and a translation), and the cubic B-spline
between them (its grid, and its coefficients in mm, kept as float32). Each case folder gets:

- CT.nii.gz, the target: the 4D CT's phase cut to the box, its voxels untouched (16-bit, Hounsfield units);
- CBCT.nii.gz, the image: the CBCT resampled onto that box through the transform, linearly, -2000 (the value the
  provider gives outside the reconstruction) outside it;
- mask.nii.gz: the CT's body (above -500 HU, opened by 2 mm in the slice so that the couch comes apart, its largest
  component, each slice's holes filled) inside the CBCT's field of view carried by the same transform (nearest
  neighbour). The field of view is the disc of 250 pixels (220 mm) about the centre of each of the CBCT's 50 slices:
  the reconstruction goes 7 pixels further, where it carries a bright ring.

Needs SimpleITK, numpy and requests.
"""
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import tcia_series

PAD, RADIUS = -2000, 250  # the CBCT's value outside its reconstruction; the field of view kept, in pixels


def field_of_view(cbct: sitk.Image) -> sitk.Image:
    n = cbct.GetSize()
    y, x = np.mgrid[:n[1], :n[0]]
    disc = np.hypot(x - (n[0] - 1) / 2, y - (n[1] - 1) / 2) <= RADIUS
    out = sitk.GetImageFromArray(np.repeat(disc[None].astype(np.uint8), n[2], 0))
    out.CopyInformation(cbct)
    return out


def body(ct: sitk.Image) -> sitk.Image:
    mask = sitk.BinaryMorphologicalOpening(ct > -500, [2, 2, 0])
    mask = sitk.RelabelComponent(sitk.ConnectedComponent(mask), sortByObjectSize=True) == 1
    filled = sitk.JoinSeries([sitk.BinaryFillhole(mask[:, :, k]) for k in range(mask.GetSize()[2])])
    filled.CopyInformation(mask)
    return sitk.Cast(filled, sitk.sitkUInt8)


def affine(values: np.ndarray) -> sitk.AffineTransform:
    out = sitk.AffineTransform(3)
    out.SetMatrix(values[:9].tolist())
    out.SetTranslation(values[9:].tolist())
    return out


def transform(saved: dict) -> sitk.Transform:
    """The saved transform, a CT point x to its CBCT point outer(bspline(inner(x)))."""
    bspline = sitk.BSplineTransform(3, 3)
    bspline.SetFixedParameters(saved["grid"].tolist())
    bspline.SetParameters(saved["coefficients"].astype(float).tolist())
    return sitk.CompositeTransform([affine(saved["outer"]), bspline, affine(saved["inner"])])  # the last one first


def read(folder: Path) -> sitk.Image:
    return sitk.ReadImage(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(folder)), sitk.sitkInt16)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    cases = json.loads((here / "cases.json").read_text())
    if sys.argv[1] == "--pool":
        for name in cases:
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
        sys.exit()
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    info = json.loads((here / "dataset.json").read_text())
    for name in sys.argv[3:] or info["cases"] + info["development"]:
        ct, cbct = read(tcia_series(raw, cases[name]["ct"])), read(tcia_series(raw, cases[name]["cbct"]))
        keep = np.load(here / "transforms" / f"{name}.npz")
        box = keep["box"].tolist()
        target = sitk.RegionOfInterest(ct, box[3:], box[:3])
        to_cbct = transform(keep)
        (out / name).mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(target, str(out / name / "CT.nii.gz"), True)
        sitk.WriteImage(sitk.Resample(cbct, target, to_cbct, sitk.sitkLinear, PAD, sitk.sitkInt16), str(out / name / "CBCT.nii.gz"), True)
        reach = sitk.Resample(field_of_view(cbct), target, to_cbct, sitk.sitkNearestNeighbor, 0)
        sitk.WriteImage(body(target) & reach, str(out / name / "mask.nii.gz"), True)
        print(name, target.GetSize(), flush=True)
