"""Pelvic-Reference-Data, CBCT to CT: one folder a patient, from the TCIA collection (doi.org/10.7937/TCIA.2019.WOSKQ5OO).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The pool is the collection's 58 patients, listed by the NBIA API, but those LEFT_OUT: the 20 PelvicReference holds,
and 036 and 048, drawn and left out, their registrations having failed (the descriptor's notes give the numbers). A
patient has two series, both of modality CT: the planning CT (Philips) and the treatment CBCT (Elekta), told apart by
the manufacturer (patient 016's CT is named "New_CBCT"). They come from the NBIA API, which needs no account, one
folder a series in RAW.

A case needs its transform in transforms/, which the test and development cases have. Each transform was made
once by the corpus, the CT fixed and the CBCT moving, and is applied here, never computed again: transforms/<case>.npz
holds the box of the CT's grid the CBCT's field of view reaches (start and size, in voxels) and the transform as the
registration composed it, a CT point x going to the CBCT point outer(bspline(inner(x))): inner, the registration's
rigid stage, and outer, the rigid start it began from (each a matrix and a translation), and the cubic B-spline
between them (its grid, and its coefficients in mm, kept as float32). Each case folder gets:

- CT.nii.gz, the target: the planning CT cut to the box, its voxels untouched (16-bit, Hounsfield units);
- CBCT.nii.gz, the image: the CBCT resampled onto that box through the transform, linearly, -1024 outside it;
- mask.nii.gz: the CT's body (above -500 HU, opened by 2 mm in the slice so that the couch comes apart, its largest
  component, each slice's holes filled) inside the CBCT's field of view carried by the same transform (nearest
  neighbour). The field of view is read from the CBCT itself: on each slice, the disc about the image centre that
  reaches its farthest voxel not at -1024, a cylinder 41 cm across whose end slices narrow to a few centimetres.

Needs SimpleITK, numpy and requests.
"""
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import TCIA, tcia_series

PAD = -1024  # the CBCT's value outside its reconstruction (air inside it can read the same)
LEFT_OUT = {f"Pelvic-Ref-{n:03d}" for n in (1, 3, 4, 5, 6, 9, 11, 13, 14, 15, 24, 29, 33, 34, 35, 37, 38, 49, 54, 57,  # PelvicReference's
                                           36, 48)}  # registrations failed


def series() -> dict[str, dict[str, str]]:
    """{patient: {"CT": series UID, "CBCT": series UID}} of the collection."""
    found = {}
    with urllib.request.urlopen(f"{TCIA}getSeries?Collection=Pelvic-Reference-Data&format=json", timeout=600) as response:
        for item in json.load(response):
            kind = "CBCT" if item["Manufacturer"].upper().startswith("ELEKTA") else "CT"
            found.setdefault(item["PatientID"], {})[kind] = item["SeriesInstanceUID"]
    assert len(found) == 58 and all(len(kinds) == 2 for kinds in found.values()), "not a CT and a CBCT a patient: the collection changed"
    return found


def field_of_view(cbct: sitk.Image) -> sitk.Image:
    """The CBCT's reconstructed region, slice by slice."""
    values = sitk.GetArrayViewFromImage(cbct)  # z, y, x
    y, x = np.mgrid[:values.shape[1], :values.shape[2]]
    radius = np.hypot(x - (values.shape[2] - 1) / 2, y - (values.shape[1] - 1) / 2)
    disc = np.zeros(values.shape, np.uint8)
    for k, plane in enumerate(values):
        if (plane != PAD).any():
            disc[k] = radius <= radius[plane != PAD].max()
    out = sitk.GetImageFromArray(disc)
    out.CopyInformation(cbct)
    return out


def body(ct: sitk.Image) -> sitk.Image:
    """The CT's body."""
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


def case(raw: Path, uids: dict[str, str], saved: Path, out: Path) -> None:
    ct, cbct = (sitk.ReadImage(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(tcia_series(raw, uids[kind]))), sitk.sitkInt16)
                for kind in ("CT", "CBCT"))
    keep = np.load(saved)
    box = keep["box"].tolist()
    target = sitk.RegionOfInterest(ct, box[3:], box[:3])
    to_cbct = transform(keep)
    out.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(target, str(out / "CT.nii.gz"), True)
    sitk.WriteImage(sitk.Resample(cbct, target, to_cbct, sitk.sitkLinear, PAD, sitk.sitkInt16), str(out / "CBCT.nii.gz"), True)
    reach = sitk.Resample(field_of_view(cbct), target, to_cbct, sitk.sitkNearestNeighbor, 0)
    sitk.WriteImage(body(target) & reach, str(out / "mask.nii.gz"), True)


if __name__ == "__main__":
    found = series()
    if sys.argv[1] == "--pool":
        for name in found.keys() - LEFT_OUT:
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
        sys.exit()
    raw, out, here = Path(sys.argv[1]), Path(sys.argv[2]), Path(__file__).resolve().parent
    info = json.loads((here / "dataset.json").read_text())
    for name in sys.argv[3:] or info["cases"] + info["development"]:
        saved = here / "transforms" / f"{name}.npz"
        if name not in found or not saved.exists():
            raise SystemExit(f"{name}: not a patient of the collection with a transform in transforms/")
        case(raw, found[name], saved, out / name)
        print(name, flush=True)
