"""Images too large for memory (whole slides, light-sheet volumes): stored as multiscale OME-Zarr, read a level at a
time.

A large dataset (``"large": true`` in its descriptor) keeps each image, mask and label map of a case as an OME-Zarr
store (NGFF 0.5, Zarr v3, sharded) named like the NIfTI it replaces: fixed.ome.zarr, moving.ome.zarr, fixed_mask.ome.zarr,
truth/fixed_labels.ome.zarr. Level 0 holds the provider's pixels and channels untouched. Each next level halves every
axis, rounded up (the last voxel repeated), down to one chunk, so that every level covers the whole image: the mean of
each block of 2 x 2 (x 2) voxels for an image, its most frequent label for a mask or a label map. The array axes are
the world axes (OME-Zarr has no direction cosines), a channel axis first when there are several channels, in the
benchmark's unit: mm, or the dataset's.

A method reads the level it can hold and returns its field on a grid of its choice that covers the fixed image
(``fields.read``). One that reads no OME-Zarr is given each image and mask at its finest level within the method's
``"max_voxels"`` and ``"max_side"`` (method.json), as NIfTI. The landmarks are scored at full resolution, the field read
at each of them; the label maps at their finest level within LABEL_VOXELS, the same for every method; the field's
regularity on its own grid.

Building never holds a level 0 whole: images are read, aligned and downsampled block by block (dask).
"""
import os
import shutil
import tempfile
from pathlib import Path
from typing import NamedTuple

import dask
import dask.array as da
import numpy as np
import SimpleITK as sitk
import zarr

from . import build
from .corpus import Case

CHUNKS = {2: (512, 4096), 3: (64, 256)}  # the side of a chunk and of a shard: few files, each shard written once
MAX_VOXELS = 2**24     # what a method that reads no OME-Zarr is given at most, unless its method.json says otherwise
LABEL_VOXELS = 2**26   # the label maps are scored at their finest level within this, whatever the method
WORKERS = min(4, os.cpu_count() or 1)  # blocks in flight, each a shard and its source: about 1 GB in all for a 3D CT


class Grid(NamedTuple):
    """A level's geometry, read like an ``sitk.Image``'s: enough to check a field against an image never read whole."""
    size: tuple
    spacing: tuple
    origin: tuple

    def GetSize(self): return self.size
    def GetSpacing(self): return self.spacing
    def GetOrigin(self): return self.origin
    def GetDimension(self): return len(self.size)
    def GetDirection(self): return tuple(np.eye(len(self.size)).ravel())


def _levels(path) -> list:
    import ngff_zarr
    return ngff_zarr.from_ngff_zarr(str(path)).images


def _spatial(image) -> list[str]:
    return [d for d in image.dims if d in "zyx"][::-1]  # x, y(, z)


def _grid(image) -> Grid:
    axes = _spatial(image)
    return Grid(tuple(int(image.data.shape[image.dims.index(d)]) for d in axes), tuple(float(image.scale[d]) for d in axes),
                tuple(float(image.translation[d]) for d in axes))


def grid(path, level: int = 0) -> Grid:
    return _grid(_levels(path)[level])


def level(path, voxels: float, side: float = np.inf) -> int:
    """The finest level of at most ``voxels`` voxels and ``side`` voxels along any axis, or the coarsest."""
    sizes = [_grid(image).size for image in _levels(path)]
    return next((k for k, n in enumerate(sizes) if np.prod(n) <= voxels and max(n) <= side), len(sizes) - 1)


def read(path, level: int = 0) -> sitk.Image:
    """A level of an OME-Zarr image as an ordinary image, its channels as the components of each voxel."""
    image = _levels(path)[level]
    geometry = _grid(image)
    array = np.asarray(image.data)
    out = sitk.GetImageFromArray(np.moveaxis(array, 0, -1) if "c" in image.dims else array, isVector="c" in image.dims)
    out.SetSpacing(geometry.spacing)
    out.SetOrigin(geometry.origin)
    return out


def _mean(array: da.Array, axes: dict) -> da.Array:
    """The mean of each block, rounded half up for integers as ITK's bin shrink does."""
    if np.issubdtype(array.dtype, np.floating):
        return da.coarsen(np.mean, array, axes).astype(array.dtype)
    count, wide = int(np.prod(list(axes.values()))), np.int64 if array.dtype.itemsize >= 4 else np.int32
    return ((da.coarsen(np.sum, array.astype(wide), axes) + count // 2) // count).astype(array.dtype)


def write(array: da.Array, path: Path, spacing, origin, labels: bool = False) -> None:
    """``array`` ((c,) (z,) y, x: a channel axis first when there are several) as a multiscale OME-Zarr store, its
    spacing and origin along x, y(, z); each level computed block by block from the one written before it."""
    from ngff_zarr.methods._dask import _mode  # the most frequent label of a block, ngff-zarr's own

    n = len(spacing)
    channels, (chunk, shard) = array.ndim - n, CHUNKS[n]
    dims = ("c",) * channels + ("z", "y", "x")[3 - n:]
    root = zarr.open_group(str(path), mode="w", zarr_format=3)
    datasets, factor = [], 1
    while True:
        name = str(len(datasets))
        stored = root.create_array(name, shape=array.shape, dtype=array.dtype, chunks=array.shape[:channels] + (chunk,) * n,
                                   shards=array.shape[:channels] + (shard,) * n, compressors=zarr.codecs.ZstdCodec(level=3),
                                   dimension_names=dims, fill_value=0)
        with dask.config.set(scheduler="threads", num_workers=WORKERS):
            da.store(array.rechunk(stored.shards), stored, lock=False)
        datasets.append({"path": name, "coordinateTransformations": [
            {"type": "scale", "scale": [1.0] * channels + [s * factor for s in spacing[::-1]]},
            # the centre of a level's first voxel, (factor - 1) / 2 voxels of level 0 in
            {"type": "translation", "translation": [0.0] * channels + [o + (factor - 1) * s / 2 for o, s in zip(origin[::-1], spacing[::-1])]}]})
        if max(array.shape[channels:]) <= chunk:
            break
        array = da.from_zarr(stored, chunks=stored.shards)
        array = da.pad(array, [(0, 0)] * channels + [(0, s % 2) for s in array.shape[channels:]], mode="edge")
        array, factor = (_mode if labels else _mean)(array, {a: 2 for a in range(channels, array.ndim)}), 2 * factor
    axes = [{"name": "c", "type": "channel"}] * channels + [{"name": d, "type": "space"} for d in dims[channels:]]
    root.attrs["ome"] = {"version": "0.5", "multiscales": [{"name": path.name.removesuffix(".ome.zarr"), "axes": axes, "datasets": datasets}]}


def source(path: Path) -> tuple[da.Array, tuple, tuple]:
    """A provider's image as a lazy array, channels first, with its spacing and origin along x, y(, z): an OME-Zarr
    store, or a file SimpleITK reads, by blocks where its format allows (MetaImage, uncompressed NIfTI), whole
    otherwise. An image whose axes are not the world axes is refused: OME-Zarr would lose its direction."""
    if path.name.endswith(".zarr"):
        image = _levels(path)[0]
        if set(image.dims) - set("czyx"):
            raise SystemExit(f"{path}: axes {image.dims}, of which only c, z, y, x are read")
        geometry = grid(path)
        return image.data.transpose(*sorted(range(len(image.dims)), key=lambda a: "czyx".index(image.dims[a]))), geometry.spacing, geometry.origin
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    n, size = reader.GetDimension(), reader.GetSize()
    if not np.allclose(reader.GetDirection(), np.eye(n).ravel(), atol=1e-6):
        raise SystemExit(f"{path}: its axes are not the world axes (direction {reader.GetDirection()})")
    channels = reader.GetNumberOfComponents() > 1
    with open(path, "rb") as stream:  # a compressed MetaImage is read whole by ITK whatever the region asked for
        streams = path.suffix == ".nii" or path.suffix in (".mha", ".mhd") and b"CompressedData = True" not in stream.read(4096)
    if not streams:
        array = sitk.GetArrayFromImage(sitk.ReadImage(str(path)))
        array = da.from_array(np.moveaxis(array, -1, 0) if channels else array, chunks=-1)
    else:
        reader.SetExtractSize([1] * n)
        dtype = sitk.GetArrayViewFromImage(reader.Execute()).dtype
        shape = (reader.GetNumberOfComponents(),) * channels + tuple(size[::-1])

        def block(_, block_info=None):
            location = block_info[None]["array-location"][int(channels):]
            part = sitk.ImageFileReader()
            part.SetFileName(str(path))
            part.SetExtractIndex([lo for lo, _ in location][::-1])
            part.SetExtractSize([hi - lo for lo, hi in location][::-1])
            values = sitk.GetArrayFromImage(part.Execute())
            return np.moveaxis(values, -1, 0) if channels else values

        template = da.empty(shape, chunks=shape[:int(channels)] + (CHUNKS[n][1],) * n, dtype=bool)
        array = template.map_blocks(block, dtype=dtype, meta=np.array((), dtype))
    return array, reader.GetSpacing(), reader.GetOrigin()


def _landmarks(source_csv: Path, image: Path, destination: Path, spec: dict) -> None:
    """build's landmarks, read through a one-voxel image with the OME-Zarr image's geometry: the same rows, placed the
    same way, without reading the image."""
    geometry = grid(image)
    header = sitk.Image([1] * len(geometry.size), sitk.sitkUInt8)
    header.SetSpacing(geometry.spacing)
    header.SetOrigin(geometry.origin)
    with tempfile.TemporaryDirectory(dir=os.environ.get("IMBENCH_WORK")) as tmp:
        sitk.WriteImage(header, f"{tmp}/geometry.mha")  # MetaImage: the geometry's digits as they are
        build._landmarks(source_csv, Path(f"{tmp}/geometry.mha"), destination, spec)


def build_case(layout: dict, source_folder: Path, destination: Path) -> None:
    """build.build_case for a large dataset: each image, mask and label map read from the provider's file block by
    block and written as an OME-Zarr store; the landmarks as build writes them."""
    (destination / "truth").mkdir(parents=True, exist_ok=True)
    for side in ("fixed", "moving"):
        array, spacing, origin = source(source_folder / layout[side])
        if layout.get("hu_offset"):
            array = (array.astype(np.float32) + layout["hu_offset"]).astype(np.int16)
        write(array, destination / f"{side}.ome.zarr", spacing, origin)
        if layout.get(f"{side}_mask"):  # a 0/1 mask, on its image's grid
            mask = source(source_folder / layout[f"{side}_mask"])[0]
            if mask.shape[-len(spacing):] != array.shape[-len(spacing):]:
                raise SystemExit(f"{source_folder.name}: the {side} mask is not on its image's grid")
            write((mask != 0).astype(np.uint8), destination / f"{side}_mask.ome.zarr", spacing, origin, labels=True)
        maps = {f"{side}_labels": layout.get(f"{side}_labels")}
        maps.update({f"{side}_labels_{name}": files[side == "moving"] for name, files in layout.get("other_labels", {}).items()})
        for name, file in maps.items():
            if file:  # on its own grid, as the provider gives it
                values, map_spacing, map_origin = source(source_folder / file)
                write(values, destination / "truth" / f"{name}.ome.zarr", map_spacing, map_origin, labels=True)
        points = layout.get(f"{side}_landmarks")
        if points and (source_folder / points).exists():
            _landmarks(source_folder / points, destination / f"{side}.ome.zarr", destination / "truth" / f"{side}_landmarks.csv", layout["landmarks"])
        elif points:
            print(f"{destination.name}: no {side} landmarks in the source")


def _resampled(moving: Path, fixed: Grid, transform: sitk.Transform, nearest: bool, outside: float) -> da.Array:
    """The moving store's level 0 on the fixed grid through ``transform`` (fixed point -> moving point, affine), one
    shard of the fixed grid at a time: each reads the part of the moving image its corners map to, and goes through
    sitk.Resample as build.align does, which gives the same voxels."""
    stored, geometry = zarr.open_array(str(moving / "0"), mode="r"), grid(moving)
    n = len(fixed.size)
    channels = stored.ndim - n
    origin, spacing = np.array(geometry.origin), np.array(geometry.spacing)

    def block(_, block_info=None):
        location = block_info[None]["array-location"][channels:]
        start, size = [lo for lo, _ in location][::-1], [hi - lo for lo, hi in location][::-1]  # x, y(, z)
        reference = sitk.Image(size, sitk.sitkUInt8)
        reference.SetSpacing(fixed.spacing)
        reference.SetOrigin((np.array(fixed.origin) + np.multiply(start, fixed.spacing)).tolist())
        corners = [transform.TransformPoint(reference.TransformIndexToPhysicalPoint([int(c * (s - 1)) for c, s in zip(corner, size)]))
                   for corner in np.ndindex(*[2] * n)]
        index = (np.array(corners) - origin) / spacing  # where they land in the moving image, x, y(, z)
        low = np.clip(np.floor(index.min(0)).astype(int) - 1, 0, geometry.size)
        high = np.clip(np.ceil(index.max(0)).astype(int) + 2, 0, geometry.size)
        if np.any(high <= low):  # the block sees none of the moving image
            return np.full(stored.shape[:channels] + tuple(size[::-1]), outside, stored.dtype)
        values = stored[(slice(None),) * channels + tuple(slice(lo, hi) for lo, hi in zip(low[::-1], high[::-1]))]
        part = sitk.GetImageFromArray(np.moveaxis(values, 0, -1) if channels else values, isVector=bool(channels))
        part.SetSpacing(geometry.spacing)
        part.SetOrigin((origin + low * spacing).tolist())
        moved = sitk.GetArrayFromImage(sitk.Resample(part, reference, transform, sitk.sitkNearestNeighbor if nearest else sitk.sitkLinear,
                                                     outside, part.GetPixelID()))
        return np.moveaxis(moved, -1, 0) if channels else moved

    shape = stored.shape[:channels] + tuple(fixed.size[::-1])
    template = da.empty(shape, chunks=shape[:channels] + (CHUNKS[n][1],) * n, dtype=bool)
    return template.map_blocks(block, dtype=stored.dtype, meta=np.array((), stored.dtype))


def _moving_maps(folder: Path) -> list[Path]:
    return [p for p in (folder / "moving_mask.ome.zarr", folder / "truth" / "moving_labels.ome.zarr") if p.exists()] + \
        sorted((folder / "truth").glob("moving_labels_*.ome.zarr"))


def align(dataset: str, name: str, folder: Path, how: str) -> None:
    """build.align for a large case: the moving image, its mask and labels brought onto the fixed grid shard by shard,
    the landmarks moved as build.align moves them. Where the transform needs images (ANTs on the pair, the centroids
    of the labels), build.alignment computes it on their levels within MAX_VOXELS, written as NIfTI."""
    with tempfile.TemporaryDirectory(dir=os.environ.get("IMBENCH_WORK")) as tmp:
        if not how.startswith("landmarks"):
            (Path(tmp) / "truth").mkdir()
            for side in ("fixed", "moving"):
                image = folder / f"{side}.ome.zarr"
                sitk.WriteImage(read(image, level(image, MAX_VOXELS)), f"{tmp}/{side}.nii.gz")
                labels = folder / "truth" / f"{side}_labels.ome.zarr"
                if labels.exists():
                    sitk.WriteImage(read(labels, level(labels, MAX_VOXELS)), f"{tmp}/truth/{side}_labels.nii.gz")
        transform = build.alignment(dataset, name, folder if how.startswith("landmarks") else Path(tmp), how)
    fixed = grid(folder / "fixed.ome.zarr")
    for path in [folder / "moving.ome.zarr", *_moving_maps(folder)]:
        nearest = path.name != "moving.ome.zarr"
        outside = 0.0 if nearest else float(da.from_zarr(zarr.open_array(str(path / "0"), mode="r")).min().compute())  # air, for a CT
        aligned = path.with_name(f"aligned_{path.name}")
        write(_resampled(path, fixed, transform, nearest, outside), aligned, fixed.spacing, fixed.origin, labels=nearest)
        shutil.rmtree(path)
        aligned.rename(path)
    points = folder / "truth" / "moving_landmarks.csv"
    if points.exists():
        inverse = transform.GetInverse()
        np.savetxt(points, [inverse.TransformPoint(p) for p in np.loadtxt(points, delimiter=",", ndmin=2).tolist()], fmt="%.17g", delimiter=",")


def inputs(case: Case, folder: Path, info: dict) -> list[str]:
    """What run.sh is given for a large case, fixed, moving and their masks: the stores, to a method that reads
    OME-Zarr (``"ome_zarr"`` in its method.json), otherwise each image and its mask at the finest level within the
    method's ``"max_voxels"``, and ``"max_side"`` along any axis when a tool has such a limit, as NIfTI in ``folder``."""
    paths = {"fixed": case.fixed, "moving": case.moving, "fixed_mask": case.fixed_mask, "moving_mask": case.moving_mask}
    if info.get("ome_zarr"):
        return [str(p or "") for p in paths.values()]
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for name, path in paths.items():
        if path:  # a mask at its image's level: the same grid
            image = paths[name.removesuffix("_mask")]
            k = level(image, info.get("max_voxels", MAX_VOXELS), info.get("max_side", np.inf))
            sitk.WriteImage(read(path, k), str(folder / f"{name}.nii.gz"))
        out.append(str(folder / f"{name}.nii.gz") if path else "")
    return out


def labels_level(case: Case) -> int:
    """The level a case's label maps are scored at: their finest within LABEL_VOXELS, the same for every method."""
    return level((case.labels or next(iter(case.other_labels.values())))[0], LABEL_VOXELS)


def scored(case: Case, field: Path, folder: Path) -> Case:
    """The case as evaluation.stage reads one, at the levels its field is scored at: the fixed image and its mask
    brought onto the field's own grid from their level nearest it (the field's regularity, inside the body and the
    mask), the label maps at the case's label level, the landmarks as they are, at full resolution."""
    out = folder / case.name
    (out / "truth").mkdir(parents=True)
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(field))
    reader.ReadImageInformation()
    grid = sitk.Image(reader.GetSize(), sitk.sitkUInt8)
    grid.SetSpacing(reader.GetSpacing()), grid.SetOrigin(reader.GetOrigin()), grid.SetDirection(reader.GetDirection())
    near = level(case.fixed, np.prod(reader.GetSize()))
    for name, path, nearest in (("fixed", case.fixed, False), ("fixed_mask", case.fixed_mask, True)):
        if path:
            image = read(path, near)
            sitk.WriteImage(sitk.Resample(image, grid, sitk.Transform(), sitk.sitkNearestNeighbor if nearest else sitk.sitkLinear,
                                          0.0, image.GetPixelID()), str(out / f"{name}.nii.gz"))
    k = labels_level(case) if case.labels or case.other_labels else 0
    for path in [*(case.labels or ()), *(p for pair in case.other_labels.values() for p in pair)]:
        sitk.WriteImage(read(path, k), str(out / "truth" / path.name.replace(".ome.zarr", ".nii.gz")))
    for path in case.landmarks or ():
        shutil.copy(path, out / "truth" / path.name)
    return Case(case.dataset, case.name, out)
