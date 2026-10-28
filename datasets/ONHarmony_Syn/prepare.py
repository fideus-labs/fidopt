"""ON-Harmony (OpenNeuro ds004712, snapshot 2.0.1, CC0), Siemens T1w to Philips T1w: one folder a subject, read file by
file from OpenNeuro's open bucket without an account.

    python prepare.py RAW OUT [CASE ...]           the cases, through the transforms kept in transforms/
    python prepare.py --pool OUT                   one empty folder a subject a case can be made of, for fidopt draw
    python prepare.py --register RAW CASE ...      how transforms/<case>.tfm was made (not to run again, see below)

Two files a subject are downloaded into RAW under the snapshot's names, each checked against its pinned MD5 (the
bucket's ETag; a file already there is checked, not downloaded again):

    sub-N/ses-OXF1PRI001/anat/sub-N_ses-OXF1PRI001_T1w.nii.gz   MPRAGE, Siemens Prisma (32-channel coil), FMRIB, Oxford
    sub-N/ses-NOT2ING001/anat/sub-N_ses-NOT2ING001_T1w.nii.gz   T1 TFE, Philips Ingenia, SPMIC, Nottingham
    sub-N/ses-NOT2ING001/anat/sub-N_ses-NOT2ING001_T1w.json      its sidecar, for the Philips scaling

The two scans are separate visits to two sites, and the provider registers nothing: transforms/<case>.tfm holds the
rigid transform the corpus computed once for each case. In each case folder of OUT, all three on the Siemens grid:

- siemens.nii.gz: the Siemens T1w as delivered, byte for byte.
- philips.nii.gz: the Philips T1w brought onto that grid through transforms/<case>.tfm, in one resampling by a cubic
  B-spline, 0 past its own grid, negative overshoots set to 0; float32, in the scanner's display values (the subjects of
  the provider's phase A come in Philips' floating-point values, 40 to 130 times larger, and are scaled back by
  their sidecar's PhilipsRescaleSlope x PhilipsScaleSlope).
- mask.nii.gz: the head where both images hold data: the Philips scan, on that grid, above a twentieth of its 99th
  percentile, its largest connected part, the holes of each axial slice filled, where the Siemens scan is not 0 and
  where the Philips scan's nearest voxel through the transform is not 0 (the provider set the face it removed to 0, in
  each scan separately).

A transform maps a point of the Siemens scan to the point of the Philips scan that shows it (ITK's convention): a rigid
(Euler) transform about the centre of the registration's mask. --register found it by registering the Philips scan
to the Siemens scan, started from the two heads' centres of mass, on Mattes mutual information (64 bins, a quarter of
the mask's voxels drawn with seed 2026) inside the Siemens scan's own head mask (made as above, where it is not 0),
over three levels (the images shrunk 4, 2 and 1 times and smoothed by 2, 1 and 0 mm), by regular-step gradient descent
(SimpleITK). The registration is not run again by a build: a second run need not give the same digits.

Needs SimpleITK and numpy, and requests to read the files.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import download_file

HERE = Path(__file__).resolve().parent
BUCKET = "https://s3.amazonaws.com/openneuro.org/ds004712/"
SESSIONS = ("OXF1PRI001", "NOT2ING001")  # source, target
# subject: MD5 (ETag) of its Siemens T1w, its Philips T1w and the Philips T1w's sidecar in snapshot 2.0.1 (None: not read)
PINNED = {
    "03286": ("d5982739a006cfb04e48579036338884", "724b4b94015d8aa1f8dc117f1d12907c", "05cd9bead922e678760cb93ad3bca794"),
    "03997": ("bb4af162151b779cdcb1441904e729ff", "081cb2d7e0879ad54f0e796aece6619b", "467f7a017e2ae87258dbfc94427bb4eb"),
    "10975": ("161c4003663c1ada00ccd9cad777eb29", "270f6910d19cbe3c1f00740c335889e0", "e36e7ac59663122dd1397624fa5f4b4f"),
    "12813": ("10e91767ec5d9182e3df29ff94fca787", "37f8657f69e176a0bb04c4f80648a945", "2cc9b47ced6a8eeb2a108d928e568833"),
    "13192": ("8dbe76755e0401dd905c5a5061b2c898", "f3f7a31bfa01c9cd3118efe613ef5fd5", "14db823add6b3e038e7d594e43e5f2b6"),
    "13305": ("85c543470333ae75788739a3db39f615", "0d5bd83b2d76a3a7881b9cbc9fbfd0fc", None),
    "14221": ("4f2124087239e0426431ae8b0773e9cf", "6e93627187705d2178e89956e72e6714", "588ca8d71d93bd0187422cfd688411c0"),
    "14229": ("ece0f6647b133b90c41d663afaea09c2", "69a2b93134d619d1a7e7b733608a917c", None),
    "14230": ("f861dd1554ede07df0ec81670d6f5be1", "5b0bb59116a7dda9ae182db30734d959", "1535d04164866aa4f8772b5f09caca7d"),
    "14482": ("f0425d5a49a90249ea6ecaac61eb68f5", "0c07daddf9255ec8371fad45898a8975", "b892a6ddf4deb38223278d810e33d975"),
    "15320": ("24a6d7dbae7dff5512b580f128c900b7", "07536bb0a561b52c449495e19192b1f7", "1592c7213ae971e32a8df1feb6b7618d"),
    "16745": ("ee126d2460c8e626f0f8f021fdb09059", "0e6ba93395f7e9fc85bf983d681e0b4d", "508ad8b9e2323998f7962f720336cf2c"),
    "16766": ("9b442c46d25663a4098b64f2c5cb1eb6", "cb6ee4c3d7feb0da352897eebcc78d06", "5f9d1f924217395e9f60913538cf0d20"),
    "16793": ("0a4b48d02a05c663a0e2897e92875cbb", "9bf1847700059c818db787c4c820f76d", "9d4ea297da6a8cd2ac510fd097aef6f6"),
    "16794": ("4027ae156d0f042e37b1a70de7630086", "e96c692e3434c5c869adf89ab651d883", "865e786fa1ed1572f70b6ab4400d0387"),
    "16841": ("648ff58ebd9d00d0393b9bd83c668665", "0f8b80eccbcdc30b231345cef8343f54", "78498c1f732d0f2d5c4be6f54e9dbab8"),
    "16842": ("22551d2ceb0e4427ae2d4abf67f8b181", "0cb769a837b6a325776ba1fa75457861", "cbb9e55d3ee3039b8911491dda341b08"),
    "16974": ("457cbf69134a45b9fef0d359451aa5a5", "556aa136bd01e2080f2acdb0e30f0b7e", "1a8935911f825c4c652dbd27d717d71b"),
    "16975": ("65a2760ba7f86e30694b26dc07d3f69c", "6a833c1deb760d0004732a3c8c1e93f2", "8e186bc92c6a73c7966298280e60bd80"),
    "16981": ("c0a45dbce6579c48e6c231f7edd216a1", "a72c2b458189b67c0682ea7a83996f47", "4e934b45e9ddc2fefabf5c8e11ad5a14")
}


def fetch(raw: Path, subject: str, k: int, suffix: str = ".nii.gz") -> Path:
    relative = f"sub-{subject}/ses-{SESSIONS[min(k, 1)]}/anat/sub-{subject}_ses-{SESSIONS[min(k, 1)]}_T1w{suffix}"
    return download_file(raw / relative, BUCKET + relative, PINNED[subject][k])


def display(raw: Path, subject: str, image: sitk.Image) -> sitk.Image:
    """The Philips T1w in the scanner's display values: dcm2niix wrote some in Philips' floating-point values instead
    (UsePhilipsFloatNotDisplayScaling 1 in the sidecar), which are the display values divided by RescaleSlope x
    ScaleSlope, 40 to 130 times larger."""
    side = json.loads(fetch(raw, subject, 2, ".json").read_text())
    return image * (side["PhilipsRescaleSlope"] * side["PhilipsScaleSlope"]) if side["UsePhilipsFloatNotDisplayScaling"] else image


def head(image: sitk.Image) -> sitk.Image:
    level = float(np.percentile(sitk.GetArrayViewFromImage(image), 99)) / 20
    mask = sitk.RelabelComponent(sitk.ConnectedComponent(image > level), sortByObjectSize=True) == 1
    slices = sitk.GetArrayFromImage(mask)
    filled = sitk.GetImageFromArray(np.stack([sitk.GetArrayFromImage(sitk.BinaryFillhole(sitk.GetImageFromArray(s))) for s in slices]))
    filled.CopyInformation(mask)
    return filled


def register(fixed: sitk.Image, moving: sitk.Image, mask: sitk.Image) -> sitk.Transform:
    centre = fixed.TransformContinuousIndexToPhysicalPoint(np.argwhere(sitk.GetArrayViewFromImage(mask)).mean(0)[::-1].tolist())
    moving_head = sitk.Cast(head(moving) & (moving != 0), sitk.sitkUInt8)
    other = moving.TransformContinuousIndexToPhysicalPoint(np.argwhere(sitk.GetArrayViewFromImage(moving_head)).mean(0)[::-1].tolist())
    transform = sitk.Euler3DTransform(centre)
    transform.SetTranslation(np.subtract(other, centre).tolist())
    method = sitk.ImageRegistrationMethod()
    method.SetMetricAsMattesMutualInformation(64)
    method.SetMetricFixedMask(mask)
    method.SetMetricSamplingStrategy(method.RANDOM)
    method.SetMetricSamplingPercentage(0.25, 2026)
    method.SetInterpolator(sitk.sitkLinear)
    method.SetShrinkFactorsPerLevel([4, 2, 1])
    method.SetSmoothingSigmasPerLevel([2, 1, 0])
    method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    method.SetOptimizerAsRegularStepGradientDescent(1.0, 1e-4, 300, relaxationFactor=0.5, gradientMagnitudeTolerance=1e-8)
    method.SetOptimizerScalesFromPhysicalShift()
    method.SetInitialTransform(transform, inPlace=True)
    method.Execute(fixed, moving)
    return transform


def images(raw: Path, subject: str) -> tuple[Path, sitk.Image, sitk.Image]:
    path = fetch(raw, subject, 0)
    target = sitk.ReadImage(str(fetch(raw, subject, 1)), sitk.sitkFloat32)
    return path, sitk.ReadImage(str(path), sitk.sitkFloat32), display(raw, subject, target)


def prepare(raw: Path, out: Path, names: list[str]) -> None:
    info = json.loads((HERE / "dataset.json").read_text())
    for name in names or info["cases"] + info["development"]:
        path, source, target = images(raw, name[4:])
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, folder / "siemens.nii.gz")
        transform = sitk.ReadTransform(str(HERE / "transforms" / f"{name}.tfm"))
        moved = sitk.Maximum(sitk.Resample(target, source, transform, sitk.sitkBSpline, 0.0, sitk.sitkFloat32), 0.0)
        held = sitk.Resample(sitk.Cast(target != 0, sitk.sitkUInt8), source, transform, sitk.sitkNearestNeighbor, 0)
        mask = sitk.Cast(head(moved) & (source != 0) & held, sitk.sitkUInt8)
        sitk.WriteImage(moved, str(folder / "philips.nii.gz"), True)
        sitk.WriteImage(mask, str(folder / "mask.nii.gz"), True)
        inside = sitk.GetArrayViewFromImage(moved)[sitk.GetArrayViewFromImage(mask) > 0]
        print(name, f"mask {inside.size * np.prod(source.GetSpacing()) / 1e6:.2f} L, target in it: median {np.median(inside):.0f}, "
              f"99.9th percentile {np.percentile(inside, 99.9):.0f}, max {inside.max():.0f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        held = set(json.loads((HERE / "dataset.json").read_text())["draw"].get("held_out", []))
        for subject in PINNED:
            if f"sub-{subject}" not in held:
                (Path(sys.argv[2]) / f"sub-{subject}").mkdir(parents=True, exist_ok=True)
    elif sys.argv[1] == "--register":
        (HERE / "transforms").mkdir(exist_ok=True)
        for name in sys.argv[3:]:
            _, source, target = images(Path(sys.argv[2]), name[4:])
            transform = register(source, target, sitk.Cast(head(source) & (source != 0), sitk.sitkUInt8))
            sitk.WriteTransform(transform, str(HERE / "transforms" / f"{name}.tfm"))
            print(name, np.round(transform.GetParameters(), 4).tolist(), flush=True)
    else:
        prepare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
