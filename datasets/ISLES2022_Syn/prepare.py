"""ISLES 2022, diffusion to FLAIR: one folder a patient of the training set, read by HTTP ranges out of ISLES-2022.zip
(Zenodo record 7153326, version 2.3, no account), checked against the record's size and MD5 pinned.

    python prepare.py --pool OUT              one empty folder for each of the 250 training cases
    python prepare.py RAW OUT [CASE ...]      the cases (by default the descriptor's), through transforms/<case>.tfm
    python prepare.py --register RAW CASE ... how transforms/<case>.tfm was made (not to run again)

RAW keeps the three files read a case, under their BIDS names. In each case folder, all on the DWI's grid:
- image.nii.gz: the DWI at b=1000 and its ADC map, as delivered, as one image of two channels (dwi, adc);
- flair.nii.gz: the FLAIR of the same session, brought onto the DWI's grid through transforms/<case>.tfm in one cubic
  B-spline resampling, 0 past its own grid, negative overshoots set to 0, 32-bit floats;
- mask.nii.gz: where the DWI is not 0 and the FLAIR's nearest voxel through the transform is not 0 (the provider
  skull-stripped both).

The provider registers nothing: the FLAIR has its own grid and frame. A transform maps a point of the DWI to the point
of the FLAIR that shows it (ITK's convention), a rigid (Euler) transform about the centre of the DWI's brain.
--register finds it from the scanner frame (the identity) on Mattes mutual information (64 bins, a quarter of the
mask's voxels drawn with seed 2026) inside the DWI's brain, over three levels (shrunk 4, 2, 1 times, smoothed 2, 1, 0
mm), by regular-step gradient descent (SimpleITK), and is kept only if it overlaps the two brains (where each image is
not 0) better than the scanner frame does; otherwise the scanner frame is kept (strokecase0087, about 1 mm off;
strokecase0207, where the registration drifted). A build does not run it again. Needs SimpleITK, numpy and requests.
"""
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session, open_zip

RECORD = "https://zenodo.org/api/records/7153326"
ARCHIVE = ("ISLES-2022.zip", 1692717470, "md5:302ee280373cdd5c190ab763d72a7a50")
FILES = {"dwi": "ISLES-2022/sub-{0}/ses-0001/dwi/sub-{0}_ses-0001_dwi.nii.gz",
         "adc": "ISLES-2022/sub-{0}/ses-0001/dwi/sub-{0}_ses-0001_adc.nii.gz",
         "flair": "ISLES-2022/sub-{0}/ses-0001/anat/sub-{0}_ses-0001_FLAIR.nii.gz"}
HERE = Path(__file__).resolve().parent


def archive():
    files = {f["key"]: f for f in _session().get(RECORD, timeout=300).json()["files"]}
    f = files[ARCHIVE[0]]
    if (f["size"], f["checksum"]) != ARCHIVE[1:]:
        raise SystemExit(f"{ARCHIVE[0]}: not the file pinned")
    return open_zip(f["links"]["self"])


def images(raw: Path, case: str, zipped=None) -> dict:
    out = {}
    for kind, member in FILES.items():
        path = raw / Path(member.format(case)).name
        if not path.exists():
            zipped = zipped or archive()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.with_suffix(".part").write_bytes(zipped.read(member.format(case)))
            path.with_suffix(".part").rename(path)
        out[kind] = sitk.ReadImage(str(path), sitk.sitkFloat32)
    return out


def brain(dwi: sitk.Image) -> sitk.Image:
    return sitk.Cast(dwi != 0, sitk.sitkUInt8)


def register(dwi: sitk.Image, flair: sitk.Image) -> sitk.Transform:
    mask = brain(dwi)
    centre = dwi.TransformContinuousIndexToPhysicalPoint(np.argwhere(sitk.GetArrayViewFromImage(mask)).mean(0)[::-1].tolist())
    transform = sitk.Euler3DTransform(centre)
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
    method.Execute(dwi, flair)
    inside = sitk.GetArrayViewFromImage(mask) > 0

    def overlap(t: sitk.Transform) -> float:
        held = sitk.GetArrayFromImage(sitk.Resample(sitk.Cast(flair != 0, sitk.sitkUInt8), dwi, t, sitk.sitkNearestNeighbor, 0)) > 0
        return 2 * (held & inside).sum() / (held.sum() + inside.sum())

    if overlap(transform) <= overlap(sitk.Euler3DTransform(centre)):
        transform = sitk.Euler3DTransform(centre)  # the scanner frame
    return transform


def prepare(raw: Path, out: Path, cases: list[str]) -> None:
    zipped = None
    for case in cases:
        if not all((raw / Path(m.format(case)).name).exists() for m in FILES.values()):
            zipped = zipped or archive()
        i = images(raw, case, zipped)
        dwi, adc, flair = i["dwi"], i["adc"], i["flair"]
        if adc.GetSize() != dwi.GetSize() or not np.allclose(adc.GetOrigin(), dwi.GetOrigin(), atol=1e-3) \
                or not np.allclose(adc.GetDirection(), dwi.GetDirection(), atol=1e-4):
            raise SystemExit(f"{case}: the ADC is not on the DWI's grid")
        adc.CopyInformation(dwi)
        transform = sitk.ReadTransform(str(HERE / "transforms" / f"{case}.tfm"))
        moved = sitk.Maximum(sitk.Resample(flair, dwi, transform, sitk.sitkBSpline, 0.0, sitk.sitkFloat32), 0.0)
        held = sitk.Resample(sitk.Cast(flair != 0, sitk.sitkUInt8), dwi, transform, sitk.sitkNearestNeighbor, 0)
        mask = sitk.Cast(brain(dwi) & held, sitk.sitkUInt8)
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(sitk.Compose(dwi, adc), str(folder / "image.nii.gz"), True)
        sitk.WriteImage(moved, str(folder / "flair.nii.gz"), True)
        sitk.WriteImage(mask, str(folder / "mask.nii.gz"), True)
        inside = sitk.GetArrayViewFromImage(moved)[sitk.GetArrayViewFromImage(mask) > 0]
        print(case, f"mask {inside.size * np.prod(dwi.GetSpacing()) / 1e6:.2f} L, FLAIR in it: median {np.median(inside):.0f}, "
              f"99.9th percentile {np.percentile(inside, 99.9):.0f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        for name in archive().namelist():
            if name.startswith("ISLES-2022/sub-") and name.endswith("_dwi.nii.gz"):
                (Path(sys.argv[2]) / name.split("/")[1].removeprefix("sub-")).mkdir(parents=True, exist_ok=True)
    elif sys.argv[1] == "--register":
        (HERE / "transforms").mkdir(exist_ok=True)
        for case in sys.argv[3:]:
            i = images(Path(sys.argv[2]), case)
            transform = register(i["dwi"], i["flair"])
            sitk.WriteTransform(transform, str(HERE / "transforms" / f"{case}.tfm"))
            print(case, np.round(transform.GetParameters(), 4).tolist(), flush=True)
    else:
        info = json.loads((HERE / "dataset.json").read_text())
        prepare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or info["cases"] + info["development"])
