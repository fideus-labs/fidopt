"""Learn2Reg 2021 AbdomenMRCT, MR to CT: one folder a patient, its MR registered onto its CT by the corpus, from the
challenge's archive, read by HTTP ranges.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The archive is AbdomenMRCT.zip (release 1.1, 1,916,666,413 bytes), shared without an account on the organisers' cloud
(cloud.imi.uni-luebeck.de/s/yiQZfo43YBBg7zL, linked from learn2reg.grand-challenge.org/Datasets/). A case is one of its
eight paired patients of imagesTr, named as L2R_AbdomenMRCT names the pair: its three test pairs 0006_0000_0006_0001
to 0008_0000_0008_0001, its five development pairs case_0001 to case_0005. The patient's MR (AbdomenMRCT_<id>_0000)
and CT (AbdomenMRCT_<id>_0001) are copied to RAW as they are in the archive, both resampled by the organisers onto one
grid of 192 x 160 x 192 voxels of 2 mm and roughly aligned, not voxel for voxel; the MR is 0 past its own field of view.

The pool is the eight pairs with a transform in transforms/ (the eight pairs of imagesTs, the challenge's test set,
have none). Each transform was made once by the corpus, the CT fixed and the MR moving, and is applied here, never
computed again: transforms/<case>.npz holds the box of the CT's grid kept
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

Needs SimpleITK, numpy and requests.
"""
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

HERE = Path(__file__).resolve().parent
URL = "https://cloud.imi.uni-luebeck.de/public.php/dav/files/yiQZfo43YBBg7zL"  # AbdomenMRCT.zip
SIZE = 1916666413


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


def read(archive, raw: Path, scan: str) -> sitk.Image:
    """A scan of imagesTr, copied to RAW, as float32."""
    path = raw / f"AbdomenMRCT_{scan}.nii.gz"
    with archive.open(f"AbdomenMRCT/imagesTr/{path.name}") as source, open(path, "wb") as target:
        shutil.copyfileobj(source, target, 1 << 24)
    return sitk.ReadImage(str(path), sitk.sitkFloat32)


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        for path in (HERE / "transforms").glob("*.npz"):
            (Path(sys.argv[2]) / path.stem).mkdir(parents=True, exist_ok=True)
        sys.exit()
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    raw.mkdir(parents=True, exist_ok=True)
    info = json.loads((HERE / "dataset.json").read_text())
    archive = open_zip(URL)
    if archive.fp.raw.size != SIZE:
        raise SystemExit("AbdomenMRCT.zip is not the archive pinned")
    for name in sys.argv[3:] or info["cases"] + info["development"]:
        patient = re.search(r"\d{4}", name)[0]  # case_0001, 0006_0000_0006_0001
        ct, mr = read(archive, raw, f"{patient}_0001"), read(archive, raw, f"{patient}_0000")
        case(ct, mr, np.load(HERE / "transforms" / f"{name}.npz"), out / name)
        print(name, flush=True)
