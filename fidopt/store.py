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


def nifti(path, folder: Path) -> Path:
    """What a method reads of ``path``: the file itself, or a store's image written as NIfTI in ``folder``."""
    if not path or not stored(path):
        return path
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / Path(path).name.replace(SUFFIX, ".nii.gz")
    if not out.exists():
        sitk.WriteImage(read(path), str(out))
    return out


def same(a: sitk.Image, b: sitk.Image) -> bool:
    """Whether two images are one: type, channels, voxels, geometry, exactly."""
    x, y = sitk.GetArrayViewFromImage(a), sitk.GetArrayViewFromImage(b)
    return (a.GetPixelID() == b.GetPixelID() and x.shape == y.shape and np.array_equal(x, y) and a.GetSpacing() == b.GetSpacing()
            and a.GetOrigin() == b.GetOrigin() and a.GetDirection() == b.GetDirection())


def convert(folder: Path) -> list[Path]:
    """Every NIfTI image under a case's ``folder`` rewritten as a store beside it and removed, once the store reads
    back as the same image; the stores written."""
    out = []
    for source in sorted(folder.rglob("*.nii.gz")):
        if any(part.endswith(SUFFIX) for part in source.relative_to(folder).parts):
            continue
        image, target = sitk.ReadImage(str(source)), source.with_name(source.name.replace(".nii.gz", SUFFIX))
        aside = target.parent / ".converting" / target.name  # written apart: a store half written is never read as the image
        aside.parent.mkdir(exist_ok=True)
        write(image, aside)
        if not same(image, read(aside)):
            shutil.rmtree(aside.parent)
            raise SystemExit(f"{source}: its store does not read back as the same image; the file is kept")
        if target.exists():
            shutil.rmtree(target)
        aside.rename(target)
        aside.parent.rmdir()
        source.unlink()
        out.append(target)
    return out
