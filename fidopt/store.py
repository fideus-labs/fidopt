"""A corpus image, whatever holds it: an OME-Zarr store, as the corpus keeps its images, or a file SimpleITK reads.

The corpus stores every image, mask and label map as OME-Zarr (large.py says how); a method, and the evaluation,
are handed ordinary images. ``read`` gives a store's level 0 as the image it was written from, voxel for voxel, with
its type, its channels and its geometry; ``write`` is its inverse; ``nifti`` gives a method the file it expects.
"""
import shutil
from pathlib import Path

import dask.array as da
import numpy as np
import SimpleITK as sitk

# ITK's warnings (a NIfTI's header items a MetaImage cannot keep, on every case) say nothing a user can act on
sitk.ProcessObject_SetGlobalWarningDisplay(False)

SUFFIX = ".ome.zarr"
#: What a mask or a label map is named by: its coarser levels take the most frequent label, an image's the mean.
LABELS = ("labels", "mask", "ignore")


def stored(path) -> bool:
    return str(path).endswith(SUFFIX)


def read(path, pixel: int | None = None) -> sitk.Image:
    """The image at ``path``, cast to ``pixel`` (a SimpleITK pixel id) when one is asked for."""
    if not stored(path):
        return sitk.ReadImage(str(path)) if pixel is None else sitk.ReadImage(str(path), pixel)
    from . import large
    image = large.read(path)
    return image if pixel is None else sitk.Cast(image, pixel)


def geometry(path):
    """The image's size, spacing, origin and direction, read like an ``sitk.Image``'s, without its voxels."""
    if stored(path):
        from . import large
        return large.grid(path)
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    return reader


def write(image: sitk.Image, path: Path) -> None:
    """``image`` as the store ``path``: its voxels, type, channels and geometry as they are."""
    from . import large
    array = sitk.GetArrayFromImage(image)
    if image.GetNumberOfComponentsPerPixel() > 1:
        array = np.moveaxis(array, -1, 0)
    if Path(path).exists():
        shutil.rmtree(path)
    large.write(da.from_array(array, chunks=array.shape), Path(path), image.GetSpacing(), image.GetOrigin(),
                labels=any(word in Path(path).name for word in LABELS), direction=image.GetDirection())


def same(a: sitk.Image, b: sitk.Image) -> bool:
    """Whether two images are one: type, channels, voxels, geometry, exactly."""
    x, y = sitk.GetArrayViewFromImage(a), sitk.GetArrayViewFromImage(b)
    return (a.GetPixelID() == b.GetPixelID() and x.shape == y.shape and np.array_equal(x, y) and a.GetSpacing() == b.GetSpacing()
            and a.GetOrigin() == b.GetOrigin() and a.GetDirection() == b.GetDirection())
