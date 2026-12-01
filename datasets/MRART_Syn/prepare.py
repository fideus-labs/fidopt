"""MR-ART (OpenNeuro ds004173), motion-corrupted T1w to still T1w: one folder a subject, from the dataset's snapshot
1.0.2 in OpenNeuro's open bucket (CC0), read file by file without an account.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Two files a subject are downloaded into RAW, under the snapshot's own names (a file already there is not downloaded
again):

    sub-XXXXXX/anat/sub-XXXXXX_acq-headmotion2_T1w.nii.gz     the MPRAGE during which the subject nodded ten times
    sub-XXXXXX/anat/sub-XXXXXX_acq-standard_T1w.nii.gz        the MPRAGE of the same session, the subject still

A case is a subject (sub-000103). A subject can be a case when a neuroradiologist rated its still scan good (score 1 in
derivatives/scores.tsv, which repeats each subject's scans.tsv) and its headmotion2 scan medium or bad (2 or 3): 115 of
the 148, the pool, read from the release's derivatives/scores.tsv. The two scans are two acquisitions of one session
with one prescription, so their grids are the same, but the head does not come back to the same place after nodding,
and the provider registers nothing: transforms/<case>.tfm holds the rigid transform the corpus computed once for each
case of the descriptor. In each case folder of OUT, all three on the motion scan's grid:

- motion.nii.gz: the headmotion2 scan as delivered, byte for byte.
- still.nii.gz: the still scan brought onto the motion scan's grid through transforms/<case>.tfm, in one resampling by
  a cubic B-spline, 0 past its own grid, negative overshoots set to 0; float32, in the scanner's units as delivered.
- mask.nii.gz: the head where both images hold data: the still scan, on that grid, above a twentieth of its 99th
  percentile, its largest connected part, the holes of each slice of its third axis (axial) filled, where the motion
  scan is not 0 and where the still scan's nearest voxel through the transform is not 0 (the provider set the face it
  removed to 0, in each scan separately).

A transform maps a point of the motion scan to the point of the still scan that shows it (ITK's convention): a rigid
(Euler) transform about the centre of the registration's mask. A second step wrote transforms/<case>.tfm,

    python prepare.py --register RAW CASE ...

by registering the still scan to the motion scan, started from the scanner's frame (the identity), on Mattes mutual
information (64 bins, a quarter of the mask's voxels drawn with seed 2026) inside the motion scan's own head mask (made
as above, from the motion scan, where it is not 0), over three levels (the images shrunk 4, 2 and 1 times and smoothed
by 2, 1 and 0 mm), by regular-step gradient descent (SimpleITK 2.5). The registration is not run again for a case whose
transform is kept: a second run need not give the same digits. A case of the pool with no transform kept is registered
the same way when it is prepared, its transform not kept.

No subject of the pool is dropped. Needs SimpleITK and numpy, and requests to read the files.
"""
import csv
import io
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import Remote

HERE = Path(__file__).resolve().parent
BUCKET = "https://s3.amazonaws.com/openneuro.org/ds004173/"


def read(relative: str) -> bytes:
    remote = Remote(BUCKET + relative)
    return remote.read(remote.size)


def fetch(raw: Path, name: str, acquisition: str) -> Path:
    relative = f"{name}/anat/{name}_acq-{acquisition}_T1w.nii.gz"
    path = raw / relative
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        part.write_bytes(read(relative))
        part.rename(path)
    return path


def pool() -> list[str]:
    """The subjects whose still scan was rated good and whose headmotion2 scan was rated medium or bad."""
    score = {row["bids_name"]: row["score"] for row in csv.DictReader(io.StringIO(read("derivatives/scores.tsv").decode()), delimiter="\t")}
    names = sorted({name.split("_")[0] for name in score})
    return [n for n in names if score.get(f"{n}_acq-standard_T1w") == "1" and score.get(f"{n}_acq-headmotion2_T1w") in ("2", "3")]


def head(image: sitk.Image) -> sitk.Image:
    level = float(np.percentile(sitk.GetArrayViewFromImage(image), 99)) / 20
    mask = sitk.RelabelComponent(sitk.ConnectedComponent(image > level), sortByObjectSize=True) == 1
    slices = sitk.GetArrayFromImage(mask)  # one slice a row of the third axis; the grid is oblique, so not through JoinSeries
    filled = sitk.GetImageFromArray(np.stack([sitk.GetArrayFromImage(sitk.BinaryFillhole(sitk.GetImageFromArray(s))) for s in slices]))
    filled.CopyInformation(mask)
    return filled


def register(motion: sitk.Image, still: sitk.Image, mask: sitk.Image, start: sitk.Transform | None = None) -> sitk.Transform:
    centre = motion.TransformContinuousIndexToPhysicalPoint(np.argwhere(sitk.GetArrayViewFromImage(mask)).mean(0)[::-1].tolist())
    transform = sitk.Euler3DTransform(centre)
    if start is not None:
        transform.SetParameters(start.GetParameters())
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
    method.Execute(motion, still)
    return transform


def images(raw: Path, name: str) -> tuple[Path, sitk.Image, sitk.Image]:
    path = fetch(raw, name, "headmotion2")
    return path, sitk.ReadImage(str(path), sitk.sitkFloat32), sitk.ReadImage(str(fetch(raw, name, "standard")), sitk.sitkFloat32)


def prepare(raw: Path, out: Path, names: list[str]) -> None:
    info = json.loads((HERE / "dataset.json").read_text())
    for name in names or info["cases"] + info["development"]:
        path, motion, still = images(raw, name)
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, folder / "motion.nii.gz")
        kept = HERE / "transforms" / f"{name}.tfm"
        if kept.exists():
            transform = sitk.ReadTransform(str(kept))
        else:  # a case outside the descriptor's
            transform = register(motion, still, sitk.Cast(head(motion) & (motion != 0), sitk.sitkUInt8))
        moved = sitk.Maximum(sitk.Resample(still, motion, transform, sitk.sitkBSpline, 0.0, sitk.sitkFloat32), 0.0)
        held = sitk.Resample(sitk.Cast(still != 0, sitk.sitkUInt8), motion, transform, sitk.sitkNearestNeighbor, 0)
        mask = sitk.Cast(head(moved) & (motion != 0) & held, sitk.sitkUInt8)
        sitk.WriteImage(moved, str(folder / "still.nii.gz"), True)
        sitk.WriteImage(mask, str(folder / "mask.nii.gz"), True)
        inside = sitk.GetArrayViewFromImage(moved)[sitk.GetArrayViewFromImage(mask) > 0]
        print(name, f"mask {inside.size * np.prod(motion.GetSpacing()) / 1e6:.2f} L, still scan in it: median {np.median(inside):.0f}, "
              f"99.9th percentile {np.percentile(inside, 99.9):.0f}, max {inside.max():.0f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        for name in pool():
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    elif sys.argv[1] == "--register":
        (HERE / "transforms").mkdir(exist_ok=True)
        for name in sys.argv[3:]:
            _, motion, still = images(Path(sys.argv[2]), name)
            transform = register(motion, still, sitk.Cast(head(motion) & (motion != 0), sitk.sitkUInt8))
            sitk.WriteTransform(transform, str(HERE / "transforms" / f"{name}.tfm"))
            print(name, np.round(transform.GetParameters(), 4).tolist(), flush=True)
    else:
        prepare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
