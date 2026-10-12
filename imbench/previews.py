"""Small images to look at a result with: the site's viewer loads them, the scorer never does.

    <previews>/<dataset>/<case>/fixed.nii.gz, moving.nii.gz                   the pair, once
    <previews>/<dataset>/<case>/labels_fixed.nii.gz, labels_moving.nii.gz     their label maps, once
    <previews>/<dataset>/<case>/points_fixed.nii.gz, points_moving.nii.gz     their landmarks as small balls, once
    <previews>/<dataset>/<case>/<method>.nii.gz                               the moving image through that method's field
    <previews>/<dataset>/<case>/labels_<method>.nii.gz                        the moving labels through it

Everything of a case is on one grid, the fixed image's box at an isotropic spacing that keeps its longest side under
``SIDE`` voxels (four times as many on a 2D image, which is seen whole rather than slice by slice), as 8-bit: a
preview shows where structures land, it is not data. An image keeps one intensity window (its 0.5th to 99.5th
percentiles) before and after the warp, so "moving" and a method's result compare by eye.

The label maps keep each structure's value, so the viewer can show one structure or all; the moving labels carried
by a method's field show where that method put them, over the fixed image's. A 2D case gives 2D previews, a colour
image in grey (the mean of its components).
"""
import os
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from . import fields
from .corpus import Case, descriptor

SIDE = 160


def folder(case: Case) -> Path | None:
    root = os.environ.get("IMBENCH_PREVIEWS")
    return Path(root) / case.dataset / case.name if root else None


def kept(case: Case, method: str) -> bool:
    """Is the preview of that method on that case there?"""
    out = folder(case)
    return out is not None and (out / f"{'moving' if method == 'identity' else method}.nii.gz").exists()


def grid(fixed: sitk.Image) -> sitk.Image:
    extent, n = np.array(fixed.GetSize()) * fixed.GetSpacing(), fixed.GetDimension()
    spacing = max(extent.max() / (SIDE if n == 3 else 4 * SIDE), min(fixed.GetSpacing()))
    reference = sitk.Image([max(1, int(round(e / spacing))) for e in extent], sitk.sitkUInt8)
    reference.SetSpacing([spacing] * n)
    reference.SetDirection(fixed.GetDirection())
    # the same box: the first voxel's corner stays where it is
    corner = np.array(fixed.TransformContinuousIndexToPhysicalPoint([-0.5] * n))
    half = np.array(fixed.GetDirection()).reshape(n, n) @ ([spacing / 2] * n)
    reference.SetOrigin((corner + half).tolist())
    return reference


def window(image: sitk.Image) -> tuple[float, float]:
    low, high = np.percentile(sitk.GetArrayViewFromImage(image)[(slice(None, None, 2),) * image.GetDimension()], (0.5, 99.5))
    return float(low), float(max(high, low + 1e-6))


def shown(image: sitk.Image, reference: sitk.Image, transform: sitk.Transform, limits: tuple[float, float]) -> sitk.Image:
    moved = sitk.Resample(sitk.Cast(image, sitk.sitkFloat32), reference, transform, sitk.sitkLinear, limits[0])
    return sitk.Cast(sitk.IntensityWindowing(moved, limits[0], limits[1], 0, 255), sitk.sitkUInt8)


def labels(case: Case) -> tuple | None:
    """The pair's label maps, unless the dataset does not rank on them (a program's output beside landmarks placed by
    people)."""
    return case.labels if "dice" not in descriptor(case.dataset).get("unranked", []) else None


def label_map(path, reference: sitk.Image, transform: sitk.Transform = sitk.Transform()) -> sitk.Image:
    return sitk.Resample(sitk.ReadImage(str(path)), reference, transform, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt16)


def points(case: Case, side: int, reference: sitk.Image) -> sitk.Image | None:
    """One image's landmarks on the preview grid, each a ball of two voxels (one when there are hundreds)."""
    if not case.landmarks:
        return None
    marks = np.loadtxt(case.landmarks[side], delimiter=",", ndmin=2)
    index = np.rint([reference.TransformPhysicalPointToContinuousIndex(p) for p in marks.tolist()]).astype(int)[:, ::-1]
    r = 1 if len(marks) > 400 else 2
    ball = np.array(list(np.ndindex(*(2 * r + 1,) * index.shape[1]))) - r
    voxels = (index[:, None, :] + ball[(ball ** 2).sum(1) <= r * r][None]).reshape(-1, index.shape[1])
    mask = np.zeros(reference.GetSize()[::-1], np.uint8)
    mask[tuple(voxels[np.all((voxels >= 0) & (voxels < mask.shape), axis=1)].T)] = 1
    image = sitk.GetImageFromArray(mask)
    image.CopyInformation(reference)
    return image


def write(case: Case, method: str, field: sitk.Image | None) -> None:
    """The case's own previews, each when it is not there yet, and the moving image through ``field``."""
    out = folder(case)
    if out is None:
        return
    out.mkdir(parents=True, exist_ok=True)
    fixed, moving = fields.grey(sitk.ReadImage(str(case.fixed))), fields.grey(sitk.ReadImage(str(case.moving)))
    reference, limits = grid(fixed), window(moving)
    pair = labels(case)
    once = {"fixed": lambda: shown(fixed, reference, sitk.Transform(), window(fixed)),
            "moving": lambda: shown(moving, reference, sitk.Transform(), limits),
            "labels_fixed": lambda: pair and label_map(pair[0], reference), "labels_moving": lambda: pair and label_map(pair[1], reference),
            "points_fixed": lambda: points(case, 0, reference), "points_moving": lambda: points(case, 1, reference)}
    for name, make in once.items():
        if not (out / f"{name}.nii.gz").exists() and (image := make()) is not None:
            sitk.WriteImage(image, str(out / f"{name}.nii.gz"), True)
    if method != "identity":
        transform = sitk.DisplacementFieldTransform(sitk.Cast(field, sitk.sitkVectorFloat64))
        sitk.WriteImage(shown(moving, reference, transform, limits), str(out / f"{method}.nii.gz"))
        if pair:
            sitk.WriteImage(label_map(pair[1], reference, transform), str(out / f"labels_{method}.nii.gz"), True)
