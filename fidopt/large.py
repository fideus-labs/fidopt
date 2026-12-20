"""The corpus's OME-Zarr stores, and the images too large for memory (whole slides, light-sheet volumes), read a
level at a time.

Each image, mask and label map of a case is an OME-Zarr store (NGFF 0.6, Zarr v3, sharded, lossless) named after
what it holds: fixed.ome.zarr, moving.ome.zarr, fixed_mask.ome.zarr, truth/fixed_labels.ome.zarr. Level 0 holds the
provider's voxels, type and channels untouched. Each next level halves every axis, rounded up (the last voxel
repeated), down to one chunk, so that every level covers the whole image: the mean of each block of 2 x 2 (x 2) voxels
for an image, its most frequent label for a mask or a label map. A channel axis comes first when there are several
channels. The scale and the translation are the spacing and the origin along the array's axes, in the benchmark's
unit: mm, or the dataset's. The image's direction is the store's intrinsic-to-world transformation (NGFF 0.6, RFC-5):
a rotation about level 0's first voxel, whose translation is therefore the image's origin, to the last digit. Any reader
of the format places the image, KonfAI's among them. store.py reads and writes a whole image this way.

A large dataset (``"large": true`` in its descriptor) is one whose images do not fit in memory: built block by block
here, its array axes the world's.

A method reads the level it can hold and returns its field on a grid of its choice that covers the fixed image
(``fields.read``). One that reads no OME-Zarr is given each image and mask at its finest level within
MAX_VOXELS, and ``"max_side"`` along any axis when its app.json names such a limit, as NIfTI. The landmarks are scored at full resolution, the field read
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

from . import build, store
from .corpus import Case

CHUNKS = {2: (512, 4096), 3: (64, 256)}  # the side of a chunk and of a shard: few files, each shard written once
MAX_VOXELS = 2**24     # what a method that reads no OME-Zarr is given at most
LABEL_VOXELS = 2**26   # the label maps are scored at their finest level within this, whatever the method
# lossless, and smaller than a gzipped NIfTI with its levels: the bytes of each value side by side before zstd
CODEC = zarr.codecs.BloscCodec(cname="zstd", clevel=5, shuffle="shuffle")
WORKERS = min(4, os.cpu_count() or 1)  # blocks in flight, each a shard and its source: about 1 GB in all for a 3D CT


class Grid(NamedTuple):
    """A level's geometry, read like an ``sitk.Image``'s: enough to check a field against an image never read whole."""
    size: tuple
    spacing: tuple
    origin: tuple
    direction: tuple = ()  # row-major, as ITK's; the world's axes when the store states none

    def GetSize(self): return self.size
    def GetSpacing(self): return self.spacing
    def GetOrigin(self): return self.origin
    def GetDimension(self): return len(self.size)
    def GetDirection(self): return self.direction or tuple(np.eye(len(self.size)).ravel())


def _levels(path) -> list:
    import ngff_zarr
    return ngff_zarr.from_ngff_zarr(str(path)).images


def _spatial(image) -> list[str]:
    return [d for d in image.dims if d in "zyx"][::-1]  # x, y(, z)


def _grid(image) -> Grid:
    axes = _spatial(image)
    return Grid(tuple(int(image.data.shape[image.dims.index(d)]) for d in axes), tuple(float(image.scale[d]) for d in axes),
                tuple(float(image.translation[d]) for d in axes))


def _direction(path, n: int) -> np.ndarray:
    """The direction of a store's ``n`` spatial axes, as ITK's matrix: its intrinsic-to-world transformation's."""
    found = zarr.open_group(str(path), mode="r").attrs["ome"]["multiscales"][0].get("coordinateTransformations")
    if not found:
        if "konfai" in zarr.open_group(str(path), mode="r").attrs:  # read as if on the world's axes, it would be misplaced
            raise SystemExit(f"{path}: its geometry is in the konfai attribute of an earlier corpus: fetch the dataset again")
        return np.eye(n)
    turn = found[0]["transformations"][0]
    matrix = np.array(turn[turn["type"]], float)  # a rotation, or an affine for axes that are mirrored or not quite orthogonal
    return matrix[-n:, matrix.shape[0] - n:matrix.shape[0]][::-1, ::-1]


def grid(path, level: int = 0) -> Grid:
    """A level's geometry. A level's translation runs along the array's axes: its first voxel sits at the image's
    origin, level 0's translation, moved by the direction applied to how far the level's is from it."""
    levels = _levels(path)
    found, first = _grid(levels[level]), _grid(levels[0]).origin
    direction = _direction(path, len(found.size))
    origin = np.array(first) + direction @ (np.array(found.origin) - first)
    return Grid(found.size, found.spacing, tuple(origin.tolist()), tuple(direction.ravel().tolist()))


def described(name: str, channels: int, levels: list[str], spacing, origin, direction=None) -> dict:
    """A store's ``ome`` attribute: its ``levels``, each twice as coarse as the one before, under the geometry given
    along x, y(, z) (``direction`` row-major, as ITK's; the world's axes by default)."""
    n = len(spacing)
    turn = (np.eye(n) if direction is None else np.array(direction, float).reshape(n, n))[::-1, ::-1]  # along z, y, x
    matrix = np.eye(channels + n)
    matrix[channels:, channels:] = turn
    first = np.array([0.0] * channels + [float(o) for o in origin[::-1]])
    rigid = np.allclose(turn.T @ turn, np.eye(n), atol=1e-10, rtol=0) and np.linalg.det(turn) > 0
    linear = {"type": "rotation", "rotation": matrix.tolist()} if rigid else \
        {"type": "affine", "affine": np.column_stack((matrix, np.zeros(channels + n))).tolist()}
    axes = [{"name": "c", "type": "channel"}] * channels + [{"name": d, "type": "space"} for d in "zyx"[3 - n:]]
    # the world's axes are ITK's (LPS): what each one points to, for a volume; a plane has no anatomy to name
    towards = {"z": "inferior-to-superior", "y": "anterior-to-posterior", "x": "right-to-left"} if n == 3 else {}
    world = [{**a, "orientation": {"type": "anatomical", "value": towards[a["name"]]}} if a["name"] in towards else a for a in axes]
    datasets = []
    for k, level in enumerate(levels):
        factor = 2 ** k
        datasets.append({"path": level, "coordinateTransformations": [{
            "type": "sequence", "input": {"path": level}, "output": {"name": "intrinsic"}, "transformations": [
                {"type": "scale", "scale": [1.0] * channels + [float(s) * factor for s in spacing[::-1]]},
                # the centre of a level's first voxel, (factor - 1) / 2 voxels of level 0 in
                {"type": "translation", "translation": [0.0] * channels + [float(o + (factor - 1) * s / 2) for o, s in zip(origin[::-1], spacing[::-1])]}]}]})
    return {"version": "0.6", "multiscales": [{
        "name": name, "datasets": datasets,
        "coordinateSystems": [{"name": "intrinsic", "axes": axes}, {"name": "world", "axes": world}],
        "coordinateTransformations": [{
            "type": "sequence", "name": "intrinsic_to_world", "input": {"name": "intrinsic"}, "output": {"name": "world"},
            "transformations": [linear, {"type": "translation", "translation": (first - matrix @ first).tolist()}]}]}]}


def level(path, voxels: float, side: float = np.inf) -> int:
    """The finest level of at most ``voxels`` voxels and ``side`` voxels along any axis, or the coarsest."""
    sizes = [_grid(image).size for image in _levels(path)]
    return next((k for k, n in enumerate(sizes) if np.prod(n) <= voxels and max(n) <= side), len(sizes) - 1)


def read(path, level: int = 0) -> sitk.Image:
    """A level of an OME-Zarr image as an ordinary image, its channels as the components of each voxel."""
    image = _levels(path)[level]
    geometry = grid(path, level)
    array = np.asarray(image.data)
    out = sitk.GetImageFromArray(np.moveaxis(array, 0, -1) if "c" in image.dims else array, isVector="c" in image.dims)
    out.SetSpacing(geometry.spacing)
    out.SetOrigin(geometry.origin)
    out.SetDirection(geometry.GetDirection())
    return out


def _mean(array: da.Array, axes: dict) -> da.Array:
    """The mean of each block, rounded half up for integers as ITK's bin shrink does."""
    if np.issubdtype(array.dtype, np.floating):
        return da.coarsen(np.mean, array, axes).astype(array.dtype)
    count, wide = int(np.prod(list(axes.values()))), np.int64 if array.dtype.itemsize >= 4 else np.int32
    return ((da.coarsen(np.sum, array.astype(wide), axes) + count // 2) // count).astype(array.dtype)


def write(array: da.Array, path: Path, spacing, origin, labels: bool = False, direction=None) -> None:
    """``array`` ((c,) (z,) y, x: a channel axis first when there are several) as a multiscale OME-Zarr store, its
    spacing, origin and ``direction`` (row-major, as ITK's; the world's axes by default) along x, y(, z); each level
    computed block by block from the one written before it."""
    from ngff_zarr.methods._dask import _mode  # the most frequent label of a block, ngff-zarr's own

    n = len(spacing)
    channels, (chunk, shard) = array.ndim - n, CHUNKS[n]
    dims = ("c",) * channels + ("z", "y", "x")[3 - n:]
    root = zarr.open_group(str(path), mode="w", zarr_format=3)
    levels = []
    while True:
        name = str(len(levels))
        stored = root.create_array(name, shape=array.shape, dtype=array.dtype, chunks=array.shape[:channels] + (chunk,) * n,
                                   shards=array.shape[:channels] + (shard,) * n, compressors=CODEC,
                                   dimension_names=dims, fill_value=0)
        with dask.config.set(scheduler="threads", num_workers=WORKERS):
            da.store(array.rechunk(stored.shards), stored, lock=False)
        levels.append(name)
        if max(array.shape[channels:]) <= chunk:
            break
        array = da.from_zarr(stored, chunks=stored.shards)
        array = da.pad(array, [(0, 0)] * channels + [(0, s % 2) for s in array.shape[channels:]], mode="edge")
        array = (_mode if labels else _mean)(array, {a: 2 for a in range(channels, array.ndim)})
    root.attrs["ome"] = described(path.name.removesuffix(".ome.zarr"), channels, levels, spacing, origin, direction)


def source(path: Path) -> tuple[da.Array, tuple, tuple]:
    """A provider's image as a lazy array, channels first, with its spacing and origin along x, y(, z): an OME-Zarr
    store, or a file SimpleITK reads, by blocks where its format allows (MetaImage, uncompressed NIfTI), whole
    otherwise. An image whose axes are not the world axes is refused, whatever its format: the corpus's store keeps
    none."""
    zarr = path.name.endswith(".zarr")
    image = _levels(path)[0] if zarr else None
    if zarr and set(image.dims) - set("czyx"):
        raise SystemExit(f"{path}: axes {image.dims}, of which only c, z, y, x are read")
    reader = grid(path) if zarr else store.geometry(path)  # both read as ITK's
    n, size = reader.GetDimension(), reader.GetSize()
    if not np.allclose(reader.GetDirection(), np.eye(n).ravel(), atol=1e-6):
        raise SystemExit(f"{path}: its axes are not the world axes (direction {reader.GetDirection()})")
    if zarr:
        return image.data.transpose(*sorted(range(len(image.dims)), key=lambda a: "czyx".index(image.dims[a]))), reader.spacing, reader.origin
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
    with tempfile.TemporaryDirectory(dir=os.environ.get("FIDOPT_WORK")) as tmp:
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


def _resampled(moving: Path, fixed: Grid, transform: sitk.Transform, nearest: bool, outside: float, reach: float = 0.0) -> da.Array:
    """The moving store's level 0 on the fixed grid through ``transform`` (fixed point -> moving point), one shard of
    the fixed grid at a time: each reads the part of the moving image its corners map to, widened by ``reach`` (the
    largest distance a non-affine transform moves a point from where the affine part of it would), and goes through
    sitk.Resample as build.align does, which gives the same voxels."""
    stored, geometry = zarr.open_array(str(moving / "0"), mode="r"), grid(moving)
    n = len(fixed.size)
    channels = stored.ndim - n
    origin, spacing = np.array(geometry.origin), np.array(geometry.spacing)
    to_index = np.linalg.inv(np.array(geometry.GetDirection()).reshape(n, n) * spacing)  # a point -> its moving index

    def block(_, block_info=None):
        location = block_info[None]["array-location"][channels:]
        start, size = [lo for lo, _ in location][::-1], [hi - lo for lo, hi in location][::-1]  # x, y(, z)
        reference = sitk.Image(size, sitk.sitkUInt8)
        reference.SetSpacing(fixed.spacing)
        reference.SetOrigin((np.array(fixed.origin) + np.multiply(start, fixed.spacing)).tolist())
        corners = [transform.TransformPoint(reference.TransformIndexToPhysicalPoint([int(c * (s - 1)) for c, s in zip(corner, size)]))
                   for corner in np.ndindex(*[2] * n)]
        index = (np.array(corners) - origin) @ to_index.T  # where they land in the moving image, x, y(, z)
        wide = np.ceil(reach / spacing).astype(int)
        low = np.clip(np.floor(index.min(0)).astype(int) - 1 - wide, 0, geometry.size)
        high = np.clip(np.ceil(index.max(0)).astype(int) + 2 + wide, 0, geometry.size)
        if np.any(high <= low):  # the block sees none of the moving image
            return np.full(stored.shape[:channels] + tuple(size[::-1]), outside, stored.dtype)
        values = stored[(slice(None),) * channels + tuple(slice(lo, hi) for lo, hi in zip(low[::-1], high[::-1]))]
        part = sitk.GetImageFromArray(np.moveaxis(values, 0, -1) if channels else values, isVector=bool(channels))
        part.SetSpacing(geometry.spacing), part.SetDirection(geometry.GetDirection())
        part.SetOrigin((origin + np.array(geometry.GetDirection()).reshape(n, n) @ (low * spacing)).tolist())
        moved = sitk.GetArrayFromImage(sitk.Resample(part, reference, transform, sitk.sitkNearestNeighbor if nearest else sitk.sitkLinear,
                                                     outside, part.GetPixelID()))
        return np.moveaxis(moved, -1, 0) if channels else moved

    shape = stored.shape[:channels] + tuple(fixed.size[::-1])
    template = da.empty(shape, chunks=shape[:channels] + (CHUNKS[n][1],) * n, dtype=bool)
    return template.map_blocks(block, dtype=stored.dtype, meta=np.array((), stored.dtype))


def place(path: Path, origin, direction) -> None:
    """A store's geometry restated, its voxels untouched: every level's under this origin and direction, its spacing kept."""
    root = zarr.open_group(str(path), mode="r+")
    known = root.attrs["ome"]["multiscales"][0]
    root.attrs["ome"] = described(known["name"], _levels(path)[0].dims.count("c"), [d["path"] for d in known["datasets"]],
                                  grid(path).spacing, origin, direction)


def align(dataset: str, name: str, folder: Path, how: str) -> None:
    """build.align for a large case: its stores placed by their headers alone (build.place), never resampled. Where
    the transform needs images (elastix or ANTs on the pair), build.alignment computes it
    on their levels within MAX_VOXELS, written as NIfTI."""
    with tempfile.TemporaryDirectory(dir=os.environ.get("FIDOPT_WORK")) as tmp:
        if how != "landmarks":
            (Path(tmp) / "truth").mkdir()
            for side in ("fixed", "moving"):
                image = folder / f"{side}.ome.zarr"
                sitk.WriteImage(read(image, level(image, MAX_VOXELS)), f"{tmp}/{side}.nii.gz")
                labels = folder / "truth" / f"{side}_labels.ome.zarr"
                if labels.exists():
                    sitk.WriteImage(read(labels, level(labels, MAX_VOXELS)), f"{tmp}/truth/{side}_labels.nii.gz")
        transform = build.alignment(dataset, name, folder if how == "landmarks" else Path(tmp), how)
    build.place(folder, transform)


def warp(dataset: str, name: str, folder: Path, spec: dict, secret: str | None = None) -> None:
    """build.warp for a large case: its known transform drawn on the fixed grid's geometry, the moving image and its
    maps resampled through it shard by shard, each shard reading the moving box its corners map to widened by the
    warp's reach; the landmarks as build.warp places them, the new points drawn in the fixed image's foreground at its
    level within MAX_VOXELS and placed at full resolution."""
    fixed = grid(folder / "fixed.ome.zarr")
    transform = build.warp_transform(dataset, name, fixed, spec, secret)
    for path in [folder / "moving.ome.zarr", *build._moving_maps(folder, ".ome.zarr")]:
        nearest = path.name != "moving.ome.zarr"
        outside = 0.0 if nearest else float(da.from_zarr(zarr.open_array(str(path / "0"), mode="r")).min().compute())
        warped = path.with_name(f"warped_{path.name}")
        write(_resampled(path, fixed, transform, nearest, outside, build.reach(spec)), warped, fixed.spacing, fixed.origin, labels=nearest)
        shutil.rmtree(path)
        warped.rename(path)
    image = folder / "fixed.ome.zarr"
    build.warp_points(dataset, name, folder, transform, spec, read(image, level(image, MAX_VOXELS)), fixed)


def inputs(case: Case, folder: Path, info: dict) -> list[str]:
    """What run.sh is given for a large case, fixed, moving and their masks: the stores, to a method that reads
    OME-Zarr (``"ome_zarr"`` in its app.json), otherwise each image and its mask at the finest level within the
    MAX_VOXELS, and ``"max_side"`` along any axis when a tool has such a limit, as NIfTI in ``folder``."""
    paths = {"fixed": case.fixed, "moving": case.moving, "fixed_mask": case.fixed_mask, "moving_mask": case.moving_mask}
    if info.get("ome_zarr"):
        return [str(p or "") for p in paths.values()]
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for name, path in paths.items():
        if path:  # a mask at its image's level: the same grid
            image = paths[name.removesuffix("_mask")]
            k = level(image, MAX_VOXELS, info.get("max_side", np.inf))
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
    out = folder / case.slug
    (out / "truth").mkdir(parents=True)
    reader = store.geometry(field)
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
