"""A corpus image, whatever holds it: an OME-Zarr store, as the corpus keeps its images, or a file SimpleITK reads.

The corpus stores every image, mask and label map as OME-Zarr (large.py says how). ``read`` gives a store's level 0 as
the image it was written from, voxel for voxel, with its type, its channels and its geometry; ``write`` is its
inverse; ``geometry`` gives the grid alone, without the voxels.
"""
import gzip
import math
import shutil
import struct
import zlib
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


def finite(path) -> bool:
    """Whether the values of a NIfTI file are all finite, read from the file itself: ITK gives a NaN or an infinity as 0.
    A file that is cut short, or damaged, is refused: ITK gives the voxels it lacks as 0. True for a header ITK refuses."""
    short = ValueError(f"{Path(path).name} is cut short or damaged: its voxels cannot all be read")
    try:
        with open(path, "rb") as raw, (gzip.open(raw) if raw.peek(2)[:2] == b"\x1f\x8b" else raw) as file:
            header = file.read(348)
            order = "<" if header[:1] == b"\x5c" else ">"  # the header opens on its own size, 348
            if struct.unpack_from(f"{order}i", header)[0] != 348:  # not a NIfTI-1 header
                return True
            kind, start = struct.unpack_from(f"{order}h", header, 70)[0], struct.unpack_from(f"{order}f", header, 108)[0]
            n, *shape = struct.unpack_from(f"{order}8h", header, 40)
            missing = math.prod(max(size, 1) for size in shape[:max(n, 0)]) * struct.unpack_from(f"{order}h", header, 72)[0] // 8
            try:
                file.read(max(int(start) - 348, 0))  # ITK reads on from the header when the start is within it
            except (OverflowError, ValueError):  # the start itself: ITK reads the voxels all the same
                return False
            values = np.dtype(order + {16: "f4", 64: "f8"}.get(kind, "u1"))  # of whole numbers, the length alone
            if file is raw and kind not in (16, 64):
                missing += file.tell() - file.seek(0, 2)
            while block := file.read(1 << 24):
                missing -= len(block)
                if kind in (16, 64) and not np.isfinite(np.frombuffer(block, values, len(block) // values.itemsize)).all():
                    return False
    except (EOFError, gzip.BadGzipFile, zlib.error):
        raise short from None
    except (OSError, struct.error):
        return True
    if missing > 0:
        raise short
    return True


def read(path, pixel: int | None = None) -> sitk.Image:
    """The image at ``path``, cast to ``pixel`` (a SimpleITK pixel id), each of its channels, when one is asked for. A
    NIfTI whose values are not all finite, or that is cut short, is refused."""
    if not stored(path):
        if str(path).endswith((".nii", ".nii.gz")) and not finite(path):
            raise ValueError(f"{Path(path).name} holds non-finite values")
        image = sitk.ReadImage(str(path))  # not ReadImage(path, pixel), which makes one channel of several
    else:
        from . import large
        image = large.read(path)
    if pixel is None:
        return image
    channels = image.GetNumberOfComponentsPerPixel()
    return sitk.Cast(image, pixel) if channels == 1 else sitk.Compose([sitk.VectorIndexSelectionCast(image, c, pixel) for c in range(channels)])


def geometry(path):
    """The image's size, spacing, origin and direction, read like an ``sitk.Image``'s, without its voxels."""
    if stored(path):
        from . import large
        return large.grid(path)
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    return reader


def channels(path) -> int:
    """How many values a pixel of the image holds, read without its voxels."""
    if stored(path):
        from . import large
        return large.channels(path)
    return geometry(path).GetNumberOfComponents()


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


def link(source: Path, target: Path) -> None:
    """A link to an image, or its copy: Windows allows a link to an administrator, or in its developer mode."""
    try:
        target.symlink_to(source.resolve())
    except OSError:
        (shutil.copytree if source.is_dir() else shutil.copyfile)(source, target)


def same(a: sitk.Image, b: sitk.Image) -> bool:
    """Whether two images are one: type, channels, voxels, geometry, exactly."""
    x, y = sitk.GetArrayViewFromImage(a), sitk.GetArrayViewFromImage(b)
    return (a.GetPixelID() == b.GetPixelID() and x.shape == y.shape and np.array_equal(x, y) and a.GetSpacing() == b.GetSpacing()
            and a.GetOrigin() == b.GetOrigin() and a.GetDirection() == b.GetDirection())
