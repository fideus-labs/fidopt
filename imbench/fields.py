"""Displacement fields and what is done with them.

The benchmark's field: a float32 image on the fixed image's grid with one component per dimension (3 in 3D, 2 in 2D),
the displacement u of each fixed voxel in mm along the world (ITK, LPS) axes, so that the fixed point x corresponds to
x + u(x) in the moving image. It is what ``sitk.DisplacementFieldTransform`` and ANTs read. A dataset whose descriptor
names another unit (``"unit": "px"`` for photographs that give no pixel size) has its spacing, its fields and its
errors in that unit.
"""
import numpy as np
import SimpleITK as sitk


def covers(field: sitk.Image, fixed) -> bool:
    """Does every voxel centre of ``fixed`` (an image, or its geometry read the same way) have a nearest voxel in
    ``field``, the rule a landmark is scored by? The corners of the fixed image answer for all its voxels."""
    n = fixed.GetDimension()
    to_world = np.array(fixed.GetDirection()).reshape(n, n) @ np.diag(fixed.GetSpacing())
    corners = [np.array(fixed.GetOrigin()) + to_world @ (np.array(c) * (np.array(fixed.GetSize()) - 1)) for c in np.ndindex(*[2] * n)]
    index = np.array([field.TransformPhysicalPointToContinuousIndex(p.tolist()) for p in corners])
    return bool(np.all((index >= -0.5) & (index < np.array(field.GetSize()) - 0.5)))


def read(path, fixed, coarse: bool = False) -> sitk.Image:
    """The field at ``path``, checked against the fixed image it must be defined on: its grid, or with ``coarse`` (an
    image too large for memory, large.py) a grid of the method's choice, coarser, along its axes, that covers it.
    ``fixed`` is the image, or its geometry read the same way."""
    field, n = sitk.ReadImage(str(path)), fixed.GetDimension()
    if field.GetNumberOfComponentsPerPixel() != n or field.GetDimension() != n or (field.GetSize() != fixed.GetSize() and not coarse):
        raise ValueError(f"{path}: a field of {n} components on the fixed grid {fixed.GetSize()} is expected, got "
                         f"{field.GetNumberOfComponentsPerPixel()} component(s) on {field.GetSize()}.")
    if coarse:
        if not (np.allclose(field.GetDirection(), fixed.GetDirection(), atol=1e-4) and covers(field, fixed)):
            raise ValueError(f"{path}: the field is not along the fixed image's axes or does not cover it (a fixed voxel "
                             f"centre without a nearest voxel in the field).")
    elif not (np.allclose(field.GetSpacing(), fixed.GetSpacing(), rtol=1e-4)
              and np.allclose(field.GetDirection(), fixed.GetDirection(), atol=1e-4)
              and np.allclose(field.GetOrigin(), fixed.GetOrigin(), atol=1e-2)):
        raise ValueError(f"{path}: the field is not on the fixed image's grid (spacing, direction or origin differ).")
    if not np.isfinite(sitk.GetArrayViewFromImage(field)).all():
        raise ValueError(f"{path}: the field holds non-finite values.")
    return sitk.Cast(field, sitk.sitkVectorFloat32)


def at_points(field: sitk.Image, points: np.ndarray, mode: str = "constant") -> tuple[np.ndarray, np.ndarray]:
    """The displacement at world points, interpolated by a cubic B-spline (0 outside the field) as the official
    Learn2Reg code reads a field at a landmark, and which points lie inside the field (their nearest voxel exists).
    A coarse field is read with ``mode="nearest"``: past its outer voxel centres, out to the edges of its voxels, it
    keeps its edge values, as ITK reads it, rather than falling to 0 over half a coarse voxel."""
    from scipy.ndimage import map_coordinates

    u = sitk.GetArrayFromImage(field).astype(np.float64)  # (z, y, x, 3), or (y, x, 2) in 2D
    index = np.array([field.TransformPhysicalPointToContinuousIndex(p.tolist()) for p in points])  # (x, y, z)
    inside = np.all((np.floor(index + 0.5) >= 0) & (np.floor(index + 0.5) < field.GetSize()), axis=1)
    moved = np.stack([map_coordinates(u[..., c], index[:, ::-1].T, order=3, mode=mode) for c in range(u.shape[-1])], 1)
    return moved, inside


def zero(fixed: sitk.Image) -> sitk.Image:
    field = sitk.Image(fixed.GetSize(), sitk.sitkVectorFloat32, fixed.GetDimension())
    field.CopyInformation(fixed)
    return field


def from_voxels(displacement: np.ndarray, fixed: sitk.Image) -> sitk.Image:
    """A Learn2Reg field, ``displacement[i, j, k] = (di, dj, dk)`` in voxels along the index axes, as a benchmark field:
    u = D S d, with D the direction and S the spacing of the fixed image."""
    n = fixed.GetDimension()
    to_world = np.array(fixed.GetDirection()).reshape(n, n) @ np.diag(fixed.GetSpacing())
    array = np.ascontiguousarray(np.transpose(displacement, (*reversed(range(n)), n)) @ to_world.T, dtype=np.float32)
    field = sitk.GetImageFromArray(array, isVector=True)
    field.CopyInformation(fixed)
    return field


def to_voxels(field: sitk.Image) -> np.ndarray:
    """The inverse of ``from_voxels``: [i, j, k, 3], voxels along the index axes."""
    n = field.GetDimension()
    to_index = np.linalg.inv(np.array(field.GetDirection()).reshape(n, n) @ np.diag(field.GetSpacing()))
    return np.transpose(sitk.GetArrayFromImage(field).astype(np.float64) @ to_index.T, (*reversed(range(n)), n))


def warp(moving: sitk.Image, fixed: sitk.Image, field: sitk.Image, nearest: bool = False) -> sitk.Image:
    """``moving`` brought onto the fixed grid through the field."""
    transform = sitk.DisplacementFieldTransform(sitk.Cast(field, sitk.sitkVectorFloat64))
    interpolator = sitk.sitkNearestNeighbor if nearest else sitk.sitkLinear
    return sitk.Resample(moving, fixed, transform, interpolator, 0.0, moving.GetPixelID())


def warp_labels(moving_labels: sitk.Image, fixed: sitk.Image, field: sitk.Image) -> np.ndarray:
    """Nearest-neighbour warp of a label map, the Learn2Reg way: a voxel whose x + u(x) falls outside the moving image's
    voxel centres is background, as with the official ``map_coordinates(order=0, mode='constant')``. ITK alone takes
    the edge voxel up to half a voxel outside, which changes the labels that touch the image border."""
    warped = sitk.GetArrayFromImage(warp(moving_labels, fixed, field, nearest=True))
    u, n = sitk.GetArrayViewFromImage(field), field.GetDimension()
    grid = np.array(field.GetDirection()).reshape(n, n) @ np.diag(field.GetSpacing())
    ramps = np.ogrid[tuple(slice(0, s) for s in warped.shape)][::-1]  # i, j(, k): the index along each image axis
    # x + u(x) - moving origin, in mm
    moved = [field.GetOrigin()[c] - moving_labels.GetOrigin()[c] + sum(grid[c, a] * ramps[a] for a in range(n))
             + u[..., c] for c in range(n)]
    to_index = np.linalg.inv(np.array(moving_labels.GetDirection()).reshape(n, n) @ np.diag(moving_labels.GetSpacing()))
    for axis in range(n):
        index = sum(to_index[axis, c] * moved[c] for c in range(n))
        # 1e-6 voxel: a border voxel that does not move stays in, whatever the rounding of the world coordinates
        warped[(index < -1e-6) | (index > moving_labels.GetSize()[axis] - 1 + 1e-6)] = 0
    return warped


def jacobian(field: sitk.Image) -> np.ndarray:
    """det(I + grad u) at every voxel. SimpleITK's filter differentiates the components along the index axes and
    ignores the direction cosines: the vectors are first rotated into the index axes (u' = D^T u) and the direction
    dropped."""
    direction = np.array(field.GetDirection()).reshape(field.GetDimension(), field.GetDimension())
    rotated = sitk.GetImageFromArray(sitk.GetArrayFromImage(field).astype(np.float64) @ direction, isVector=True)
    rotated.SetSpacing(field.GetSpacing())
    return sitk.GetArrayFromImage(sitk.DisplacementFieldJacobianDeterminant(rotated))


def grey(image: sitk.Image) -> sitk.Image:
    """One value a pixel: a colour or multiband image as the mean of its components, any other image as it is."""
    n = image.GetNumberOfComponentsPerPixel()
    return image if n == 1 else sum(sitk.VectorIndexSelectionCast(image, c, sitk.sitkFloat32) for c in range(n)) / n
