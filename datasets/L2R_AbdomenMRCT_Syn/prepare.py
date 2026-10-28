"""Learn2Reg 2021 AbdomenMRCT, MR to CT: one folder a patient, its MR registered onto its CT by the corpus, from the
pairs of L2R_AbdomenMRCT as the corpus built them.

    PYTHONPATH=<repository> python prepare.py OUT [CASE ...]     (FIDOPT_DATA and FIDOPT_DEV: the built corpus)

The challenge's archive (AbdomenMRCT.zip, on the organisers' cloud) sits behind a password: the source is
L2R_AbdomenMRCT built from it, its eight paired patients (three test pairs, five development pairs), read from
$FIDOPT_DATA/L2R_AbdomenMRCT/<case> and $FIDOPT_DEV/L2R_AbdomenMRCT/<case> (fidopt verify checks them against
their recorded checksums). Each pair is the challenge's MR (fixed.ome.zarr) and CT (moving.ome.zarr) of one patient,
both resampled by the organisers onto one grid of 192 x 160 x 192 voxels of 2 mm and roughly aligned, not voxel for
voxel; the MR is 0 past its own field of view.

The cases are the pairs with a transform in transforms/. Each transform was made once by the corpus, the CT fixed and
the MR moving, and is applied here, never computed again: transforms/<case>.npz holds the box of the CT's grid kept
(start and size, in voxels) and the transform as the registration composed it, a CT point x going to the MR point
outer(bspline(inner(x))): outer, the start (the identity: the organisers' alignment), inner, the registration's rigid
stage (each a matrix and a translation), and the cubic B-spline between them (its grid, and its coefficients in hundredths of a mm, as
16-bit integers). Each case folder gets:

- CT.nii.gz, the target: the challenge's CT cut to the box, its voxels untouched (float32, Hounsfield units as the
  organisers' resampling left them);
- MR.nii.gz, the image: the challenge's MR resampled onto that box through the transform, linearly, float32, 0 past
  its grid;
- mask.nii.gz: the CT's body (above -500 HU, opened by 2 mm in the slice so that the couch comes apart, its largest
  component, each slice's holes filled) inside the MR's field of view carried both by the transform and by its rigid
  part alone (nearest neighbour; past the MR's field of view the B-spline is extrapolated, not registered). The field
  of view is read from the MR: on each axial slice, its voxels above 0 with their holes filled.

Needs SimpleITK, numpy and fidopt (for the OME-Zarr stores).
"""
import os
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from fidopt import store

HERE = Path(__file__).resolve().parent
TEST = ["0006_0000_0006_0001", "0007_0000_0007_0001", "0008_0000_0008_0001"]


def slices(mask: sitk.Image, each) -> sitk.Image:
    """each(2D mask) applied to every axial slice (the third axis)."""
    out = sitk.JoinSeries([each(mask[:, :, k]) for k in range(mask.GetSize()[2])])
    out.CopyInformation(mask)
    return sitk.Cast(out, sitk.sitkUInt8)


def body(ct: sitk.Image) -> sitk.Image:
    mask = sitk.BinaryMorphologicalOpening(ct > -500, [2, 2, 0])
    mask = sitk.RelabelComponent(sitk.ConnectedComponent(mask), sortByObjectSize=True) == 1
    return slices(mask, sitk.BinaryFillhole)


def field_of_view(mr: sitk.Image) -> sitk.Image:
    return slices(mr > 0, sitk.BinaryFillhole)


def affine(values: np.ndarray) -> sitk.AffineTransform:
    out = sitk.AffineTransform(3)
    out.SetMatrix(values[:9].tolist())
    out.SetTranslation(values[9:].tolist())
    return out


def rigid(saved) -> sitk.Transform:
    """The transform without its B-spline, outer(inner(x))."""
    return sitk.CompositeTransform([affine(saved["outer"]), affine(saved["inner"])])


def transform(saved) -> sitk.Transform:
    """The saved transform, a CT point x to its MR point outer(bspline(inner(x)))."""
    bspline = sitk.BSplineTransform(3, 3)
    bspline.SetFixedParameters(saved["grid"].tolist())
    bspline.SetParameters((saved["coefficients"] * 0.01).tolist())  # hundredths of a mm
    return sitk.CompositeTransform([affine(saved["outer"]), bspline, affine(saved["inner"])])  # the last one first


def case(ct: sitk.Image, mr: sitk.Image, saved, out: Path) -> None:
    box = saved["box"].tolist()
    target = sitk.RegionOfInterest(ct, box[3:], box[:3])
    to_mr = transform(saved)
    out.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(target, str(out / "CT.nii.gz"), True)
    sitk.WriteImage(sitk.Resample(mr, target, to_mr, sitk.sitkLinear, 0.0, sitk.sitkFloat32), str(out / "MR.nii.gz"), True)
    view = field_of_view(mr)
    reach = sitk.Resample(view, target, to_mr, sitk.sitkNearestNeighbor, 0) & sitk.Resample(view, target, rigid(saved), sitk.sitkNearestNeighbor, 0)
    sitk.WriteImage(body(target) & reach, str(out / "mask.nii.gz"), True)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    for name in sys.argv[2:] or sorted(p.stem for p in (HERE / "transforms").glob("*.npz")):
        pair = Path(os.environ["FIDOPT_DATA" if name in TEST else "FIDOPT_DEV"]) / "L2R_AbdomenMRCT" / name
        ct, mr = (store.read(pair / f"{side}.ome.zarr", sitk.sitkFloat32) for side in ("moving", "fixed"))
        case(ct, mr, np.load(HERE / "transforms" / f"{name}.npz"), out / name)
        print(name, flush=True)
