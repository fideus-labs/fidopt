"""Small images to look at a result with: the site's viewer loads them, the scorer never does.

    <previews>/<dataset>/<case>/fixed.nii.gz, moving.nii.gz                   the pair, once
    <previews>/<dataset>/<case>/labels_fixed.nii.gz, labels_moving.nii.gz     their label maps, once
    <previews>/<dataset>/<case>/points_fixed.nii.gz, points_moving.nii.gz     their landmarks as small balls, once
    <previews>/<dataset>/<case>/<method>.nii.gz                               the moving image through that method's field
    <previews>/<dataset>/<case>/labels_<method>.nii.gz                        the moving labels through it

A segmentation case keeps the same names: its image as ``fixed``, its truth as ``labels_fixed``, a method's map, in
the dataset's ids, as ``labels_<method>``. A synthesis case: the real image of the target modality as ``fixed``, the
source image as ``moving``, a method's synthetic image as ``<method>``, in the real image's intensity window.

Everything of a case is on one grid, the fixed image's box at an isotropic spacing that keeps its longest side under
``SIDE`` voxels (four times as many on a 2D image, which is seen whole rather than slice by slice), as 8-bit: a
preview shows where structures land, it is not data. An image keeps one intensity window (its 0.5th to 99.5th
percentiles) before and after the warp, so "moving" and a method's result compare by eye.

The label maps keep each structure's value, so the viewer can show one structure or all; the moving labels carried
by a method's field show where that method put them, over the fixed image's. A 2D case gives 2D previews, a colour
image in grey (the mean of its components).

``result`` writes a row's result image as the site reads it from Hugging Face (docs/results-format.md), under the
folder ``FIDOPT_RESULT_IMAGES`` names: a registration's field as an OME-NGFF RFC-5 displacements transform, a
segmentation's map or a synthetic image as a store.
"""
import os
import shutil
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from . import fields, store
from .corpus import Case, descriptor, task

SIDE = 160
RESULTS = "fideus-labs/fidopt-results"  # the hub dataset the site reads result images from (campaign/upload_results.py)
UNITS = {"mm": "millimeter", "m": "meter", "µm": "micrometer", "nm": "nanometer", "px": "pixel"}


def folder(case: Case) -> Path | None:
    root = os.environ.get("FIDOPT_PREVIEWS")
    return Path(root) / case.dataset / case.slug if root else None


def kept(case: Case, method: str) -> bool:
    """Is the preview of that method on that case there: its image, or its labels?"""
    out = folder(case)
    name = "moving" if method == "identity" else method
    return out is not None and any((out / f"{n}.nii.gz").exists() for n in (name, f"labels_{name}"))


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
    return sitk.Resample(store.read(path), reference, transform, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt16)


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
    fixed, moving = fields.grey(store.read(case.fixed)), fields.grey(store.read(case.moving))
    reference, limits = grid(fixed), window(moving)
    pair = labels(case)
    once = {"fixed": lambda: shown(fixed, reference, sitk.Transform(), window(fixed)),
            "moving": lambda: shown(moving, reference, sitk.Transform(), limits),
            "labels_fixed": lambda: pair and label_map(pair[0], reference), "labels_moving": lambda: pair and label_map(pair[1], reference),
            "points_fixed": lambda: points(case, 0, reference), "points_moving": lambda: points(case, 1, reference)}
    _once(out, once)
    if method != "identity":
        transform = sitk.DisplacementFieldTransform(sitk.Cast(field, sitk.sitkVectorFloat64))
        sitk.WriteImage(shown(moving, reference, transform, limits), str(out / f"{method}.nii.gz"))
        if pair:
            sitk.WriteImage(label_map(pair[1], reference, transform), str(out / f"labels_{method}.nii.gz"), True)


def own(case: Case) -> bool:
    """The case's own previews, before any method ran: what the site's thumbnail and viewer show of it. False when it
    cannot be read here (no preview folder, a case that is not built, or a large one)."""
    out = folder(case)
    if out is None or case.large or not case.folder.exists():
        return False
    out.mkdir(parents=True, exist_ok=True)
    kind = task(descriptor(case.dataset))
    if kind == "segmentation":
        image = fields.grey(store.read(case.image))
        reference = grid(image)
        _once(out, {"fixed": lambda: shown(image, reference, sitk.Transform(), window(image)),
                    "labels_fixed": lambda: case.truth_labels and label_map(case.truth_labels, reference)})
    elif kind == "synthesis":
        real, source = fields.grey(store.read(case.target)), fields.grey(store.read(case.image))
        reference = grid(real)
        _once(out, {"fixed": lambda: shown(real, reference, sitk.Transform(), window(real)),
                    "moving": lambda: shown(source, reference, sitk.Transform(), window(source))})
    else:
        write(case, "identity", None)
    return True


def _once(out: Path, made: dict) -> None:
    for name, make in made.items():
        if not (out / f"{name}.nii.gz").exists() and (image := make()) is not None:
            sitk.WriteImage(image, str(out / f"{name}.nii.gz"), True)


def write_segmentation(case: Case, method: str, prediction: sitk.Image) -> None:
    """The case's image and truth, each once, and the method's map in the dataset's ids."""
    out = folder(case)
    if out is None:
        return
    out.mkdir(parents=True, exist_ok=True)
    image = fields.grey(store.read(case.image))
    reference = grid(image)
    _once(out, {"fixed": lambda: shown(image, reference, sitk.Transform(), window(image)),
                "labels_fixed": lambda: label_map(case.truth_labels, reference)})
    sitk.WriteImage(sitk.Resample(prediction, reference, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt16),
                    str(out / f"labels_{method}.nii.gz"), True)


def write_synthesis(case: Case, method: str, synthetic: sitk.Image) -> None:
    """The real image and the source image, each once, and the method's synthetic image in the real one's window."""
    out = folder(case)
    if out is None:
        return
    out.mkdir(parents=True, exist_ok=True)
    real, source = fields.grey(store.read(case.target)), fields.grey(store.read(case.image))
    reference, limits = grid(real), window(real)
    _once(out, {"fixed": lambda: shown(real, reference, sitk.Transform(), limits),
                "moving": lambda: shown(source, reference, sitk.Transform(), window(source))})
    sitk.WriteImage(shown(fields.grey(synthetic), reference, sitk.Transform(), limits), str(out / f"{method}.nii.gz"))


def result(row: dict, case: Case, method: str, dataset: str, machine: str, output: Path) -> None:
    """The row's result image, <FIDOPT_RESULT_IMAGES>/<machine>/<method>/<dataset>/<case>/, when the row has no error:
    the field at most 128 samples a side (512 in 2D); a label map or a synthetic image whole, as a multiscale store like
    the corpus's, the viewer reading the level it needs."""
    root = os.environ.get("FIDOPT_RESULT_IMAGES")
    if not root or "error" in row or case.large or not output.exists():
        return
    out = Path(root, machine, method, dataset, case.name.replace("/", "__"))
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    meta = {"method": method, "dataset": dataset, "case": case.name, "machine": machine,
            **{key: row[key] for key in ("built", "version", "fidopt", "date") if key in row}}
    image = sitk.ReadImage(str(output))
    if output.name.startswith("DVF"):
        return displacements(image, store.geometry(case.fixed), out / "field.ome.zarr", meta,
                             UNITS[descriptor(dataset).get("unit", "mm")])
    import zarr
    name = "labels.ome.zarr" if output.name.startswith("SEG") else "image.ome.zarr"
    store.write(image, out / name)  # its pyramid: modes for a label map, means for an image
    zarr.open_group(str(out / name), mode="r+").attrs.update({"fidopt": meta})


def imaged(machine: str, method: str, dataset: str) -> set[str] | None:
    """The cases of a run whose result image exists: under FIDOPT_RESULT_IMAGES, in the batch campaign/upload_results.py
    is sending (<folder>.outgoing), or on the hub it sends them to. None when the hub cannot be read."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import EntryNotFoundError
    root = Path(os.environ["FIDOPT_RESULT_IMAGES"])
    where = Path(machine, method, dataset)
    names = {p.name for folder in (root, root.with_name(root.name + ".outgoing")) for p in (folder / where).glob("*")}
    try:
        names |= {Path(e.path).name for e in HfApi().list_repo_tree(RESULTS, path_in_repo=where.as_posix(), repo_type="dataset")}
    except EntryNotFoundError:
        pass
    except Exception:  # offline: no case is taken for missing
        return None
    return {name.replace("__", "/") for name in names}


def displacements(field: sitk.Image, fixed, path: Path, meta: dict, unit: str = "millimeter", side: int = 0) -> None:
    """fidopt's field (u_x, u_y, u_z at each point of its grid) sampled on a world-aligned isotropic grid over the box of
    ``fixed`` (anything with its size, spacing, origin and direction), as RFC-5 displacements from fixed to moving."""
    import zarr
    get = lambda name: getattr(fixed, name.lower()) if hasattr(fixed, name.lower()) else getattr(fixed, "Get" + name)()
    size, spacing, origin, direction = (np.array(get(name), float) for name in ("Size", "Spacing", "Origin", "Direction"))
    n = len(size)
    corners = [origin + direction.reshape(n, n) @ (np.array(c) * (size - 1) * spacing) for c in np.ndindex(*[2] * n)]
    low, high = np.min(corners, 0), np.max(corners, 0)  # the world bounding box, LPS x, y(, z)
    step = float(max(high - low)) / ((side or (128 if n == 3 else 512)) - 1)
    grid = sitk.Image([int(np.floor((h - l) / step)) + 1 for l, h in zip(low, high)], sitk.sitkUInt8)
    grid.SetSpacing([step] * n), grid.SetOrigin(low.tolist())
    sampled = sitk.Resample(field, grid, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkVectorFloat64)
    u = sitk.GetArrayFromImage(sampled)[..., ::-1].astype(np.float16)  # [(z,) y, x, (u_z,) u_y, u_x]
    axes = [{"name": a, "type": "space", "unit": unit} for a in "zyx"[3 - n:]]
    root = zarr.open_group(str(path), mode="w", zarr_format=3)
    root.create_array("0", data=u, chunks=u.shape, compressors=zarr.codecs.ZstdCodec())
    root.attrs.update({"ome": {
        "version": "0.6.dev4",
        "coordinateSystems": [{"name": "fixed", "axes": axes}, {"name": "moving", "axes": axes}],
        "multiscales": [{"name": "field",
                         "coordinateSystems": [{"name": "field", "axes": axes + [{"name": "d", "type": "displacement"}]}],
                         "datasets": [{"path": "0", "coordinateTransformations": [{"type": "sequence", "input": "0", "output": "field",
                             "transformations": [{"type": "scale", "scale": [step] * n + [1]},
                                                 {"type": "translation", "translation": low[::-1].tolist() + [0]}]}]}]}],
        "coordinateTransformations": [{"type": "displacements", "name": "field", "path": "0", "input": "fixed", "output": "moving"}]},
        "fidopt": meta})
