"""Displacement fields and what is done with them.

The benchmark's field: a float32 image on the fixed image's grid with one component per dimension (3 in 3D, 2 in 2D),
the displacement u of each fixed voxel in mm along the world (ITK, LPS) axes, so that the fixed point x corresponds to
x + u(x) in the moving image. It is what ``sitk.DisplacementFieldTransform`` and ANTs read. A dataset whose descriptor
names another unit (``"unit": "px"`` for photographs that give no pixel size) has its spacing, its fields and its
errors in that unit.
"""
import numpy as np
import SimpleITK as sitk

from . import store


def covers(field: sitk.Image, fixed) -> bool:
    """Does every voxel center of ``fixed`` (an image, or its geometry read the same way) have a nearest voxel in
    ``field``, the rule a landmark is scored by? The corners of the fixed image answer for all its voxels."""
    n = fixed.GetDimension()
    to_world = np.array(fixed.GetDirection()).reshape(n, n) @ np.diag(fixed.GetSpacing())
    corners = [np.array(fixed.GetOrigin()) + to_world @ (np.array(c) * (np.array(fixed.GetSize()) - 1)) for c in np.ndindex(*[2] * n)]
    index = np.array([field.TransformPhysicalPointToContinuousIndex(p.tolist()) for p in corners])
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
    """The field at ``path``, checked against the fixed image it must be defined on: its grid, or with ``coarse`` (an
    image too large for memory, large.py) a grid of the method's choice, coarser, along its axes, that covers it.
    ``fixed`` is the image, or its geometry read the same way."""
    field, n = store.read(path), fixed.GetDimension()
    if field.GetNumberOfComponentsPerPixel() != n or field.GetDimension() != n or (field.GetSize() != fixed.GetSize() and not coarse):
        raise ValueError(f"{path}: a field of {n} components on the fixed grid {fixed.GetSize()} is expected, got "
                         f"{field.GetNumberOfComponentsPerPixel()} component(s) on {field.GetSize()}.")
    if coarse:
        if not (np.allclose(field.GetDirection(), fixed.GetDirection(), atol=1e-4) and covers(field, fixed)):
            raise ValueError(f"{path}: the field is not along the fixed image's axes or does not cover it (a fixed voxel "
                             f"center without a nearest voxel in the field).")
    elif off := off_grid(field, fixed, str(path)):
        raise ValueError(off)
    return _held(sitk.Cast(field, sitk.sitkVectorFloat32))


def _held(field: sitk.Image) -> sitk.Image:
    """``field``, refused when it holds what float32 cannot, an infinity once in it."""
    if not np.isfinite(sitk.GetArrayViewFromImage(field)).all():
        raise ValueError("the field holds non-finite values")
    return field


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
    return _held(_on(sitk.GetImageFromArray(array, isVector=True), fixed))


def gray(image: sitk.Image) -> sitk.Image:
    """One value a pixel: a color or multiband image as the mean of its components, any other image as it is."""
    n = image.GetNumberOfComponentsPerPixel()
    return image if n == 1 else sum(sitk.VectorIndexSelectionCast(image, c, sitk.sitkFloat32) for c in range(n)) / n
