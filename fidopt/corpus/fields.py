"""Displacement fields and what is done with them.

The benchmark's field: a float32 image on the fixed image's grid with one component per dimension (3 in 3D, 2 in 2D),
the displacement u of each fixed voxel in mm along the world (ITK, LPS) axes, so that the fixed point x corresponds to
x + u(x) in the moving image. It is what ``sitk.DisplacementFieldTransform`` and ANTs read. A dataset whose descriptor
names another unit (``"unit": "px"`` for photographs that give no pixel size) has its spacing, its fields and its
errors in that unit.
"""
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from . import store


def covers(field, fixed) -> bool:
    """Does every voxel center of ``fixed`` have a nearest voxel in ``field`` (images, or their geometry read the same
    way), the rule a landmark is scored by? The corners of the fixed image answer for all its voxels."""
    n = fixed.GetDimension()
    to_world, of_field = (np.array(g.GetDirection()).reshape(n, n) @ np.diag(g.GetSpacing()) for g in (fixed, field))
    corners = np.array(list(np.ndindex(*[2] * n))) * (np.array(fixed.GetSize()) - 1) @ to_world.T + fixed.GetOrigin()
    index = (corners - field.GetOrigin()) @ np.linalg.inv(of_field).T
    return bool(np.all((index >= -0.5) & (index < np.array(field.GetSize()) - 0.5)))


def off_grid(output, image, name: str) -> str | None:
    """Why ``output`` is not on ``image``'s grid, or None: its size, spacing, origin and direction, within what a
    file's header rounds."""
    if output.GetSize() != image.GetSize() or not np.allclose(output.GetSpacing(), image.GetSpacing(), rtol=1e-4):
        return (f"{name} is not on the image's grid: size {output.GetSize()}, spacing {tuple(output.GetSpacing())} for "
                f"{image.GetSize()}, {tuple(image.GetSpacing())}")
    if not np.allclose(output.GetDirection(), image.GetDirection(), atol=1e-4):  # it moves the origin too
        return f"{name} is not on the image's grid: direction {output.GetDirection()} for {image.GetDirection()}"
    if not np.allclose(output.GetOrigin(), image.GetOrigin(), rtol=0, atol=1e-2):
        return f"{name} is not on the image's grid: origin {output.GetOrigin()} for {image.GetOrigin()}"
    return None


def read(path, fixed, coarse: bool = False) -> sitk.Image:
    """The field at ``path``, once ``check`` finds nothing to refuse in it."""
    check(path, fixed, coarse)
    return sitk.Cast(store.read(path), sitk.sitkVectorFloat32)


def check(path, fixed, coarse: bool = False):
    """The grid of the field at ``path``, checked against the fixed image it must be defined on: its grid, or with
    ``coarse`` (an image too large for memory, large.py) a grid of the method's choice, coarser, along its axes, that
    covers it. ``fixed`` is the image, or its geometry read the same way. The values are read slab by slab, for a field
    may be larger than this machine's memory."""
    from konfai_apps import entry_of
    field, components, n = store.geometry(path), store.channels(path), fixed.GetDimension()
    if components != n or field.GetDimension() != n or (field.GetSize() != fixed.GetSize() and not coarse):
        raise ValueError(f"{path}: a field of {n} components on the fixed grid {fixed.GetSize()} is expected, got "
                         f"{components} component(s) on {field.GetSize()}.")
    if coarse:
        if not (np.allclose(field.GetDirection(), fixed.GetDirection(), atol=1e-4) and covers(field, fixed)):
            raise ValueError(f"{path}: the field is not along the fixed image's axes or does not cover it (a fixed voxel "
                             f"center without a nearest voxel in the field).")
    elif off := off_grid(field, fixed, str(path)):
        raise ValueError(off)
    dataset, group, case = entry_of(Path(path))
    for slab in dataset.iter_data_blocks(group, case)():
        _finite(slab)
    return field


def _finite(values: np.ndarray) -> None:
    """Refuse a field that holds what float32 cannot, an infinity once in it."""
    if not np.isfinite(values.astype(np.float32, copy=False)).all():
        raise ValueError("the field holds non-finite values")


def _on(field: sitk.Image, fixed) -> sitk.Image:
    """``field`` with the geometry of ``fixed`` (an image, or its geometry read the same way)."""
    field.SetSpacing(fixed.GetSpacing()), field.SetOrigin(fixed.GetOrigin()), field.SetDirection(fixed.GetDirection())
    return field


def zero(fixed) -> sitk.Image:
    return _on(sitk.Image(fixed.GetSize(), sitk.sitkVectorFloat32, fixed.GetDimension()), fixed)


def from_voxels(displacement: np.ndarray, fixed) -> sitk.Image:
    """A Learn2Reg field, ``displacement[i, j, k] = (di, dj, dk)`` in voxels along the index axes, as a benchmark field:
    u = D S d, with D the direction and S the spacing of the fixed image."""
    n = fixed.GetDimension()
    to_world = np.array(fixed.GetDirection()).reshape(n, n) @ np.diag(fixed.GetSpacing())
    array = np.ascontiguousarray(np.transpose(displacement, (*reversed(range(n)), n)) @ to_world.T, dtype=np.float32)
    _finite(array)
    return _on(sitk.GetImageFromArray(array, isVector=True), fixed)


def gray(image: sitk.Image) -> sitk.Image:
    """One value a pixel: a color or multiband image as the mean of its components, any other image as it is."""
    n = image.GetNumberOfComponentsPerPixel()
    return image if n == 1 else sum(sitk.VectorIndexSelectionCast(image, c, sitk.sitkFloat32) for c in range(n)) / n
