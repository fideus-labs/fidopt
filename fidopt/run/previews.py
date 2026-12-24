"""The result images the site's viewer reads from Hugging Face (docs/results-format.md), the scorer never does.

``result`` writes a row's result image under the folder ``FIDOPT_RESULT_IMAGES`` names: a registration's field as an
OME-Zarr 0.6 displacement field, as KonfAI writes one, a segmentation's map or a synthetic image as a store; the campaign
sends them to the hub with the rows.
"""
import json
import os
import shutil
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from .. import store
from ..corpus import Case, descriptor, slug, use
UNITS = {"mm": "millimeter", "m": "meter", "µm": "micrometer", "nm": "nanometer", "px": "pixel"}


def result(row: dict, case: Case, method: str, dataset: str, machine: str, output: Path) -> None:
    """The row's result image, <FIDOPT_RESULT_IMAGES>/<machine>/<method>/<dataset>/<case>/ (the method by its folder's
    name, corpus.slug; a prompted method's dataset by its board's name, published.named), when the row has no error:
    the field at most 128 samples a side (512 in 2D); a label map or a synthetic image whole, as a multiscale store like
    the corpus's, the viewer reading the level it needs."""
    root = os.environ.get("FIDOPT_RESULT_IMAGES")
    if not root or "error" in row or case.large or not output.exists() or use(descriptor(case.dataset).get("license")) == "ask":
        return  # an ask dataset's images are not redistributed, nor are images made from them
    out = Path(root, machine, slug(method), dataset, case.name.replace("/", "__"))
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    meta = {"method": method, "dataset": dataset, "case": case.name, "machine": machine,
            **{key: row[key] for key in ("built", "version", "fidopt", "date") if key in row}}
    try:
        image = sitk.ReadImage(str(output))
        if output.name.startswith("DVF"):
            return displacements(image, store.geometry(case.fixed), out / "field.ome.zarr", meta,
                                 UNITS[descriptor(case.dataset).get("unit", "mm")])
        import zarr
        name = "labels.ome.zarr" if output.name.startswith("SEG") else "image.ome.zarr"
        store.write(image, out / name)  # its pyramid: modes for a label map, means for an image
        zarr.open_group(str(out / name), mode="r+").attrs.update({"fidopt": meta})
    except BaseException:  # a folder half written would pass for the case's image
        shutil.rmtree(out, ignore_errors=True)
        raise


def displacements(field: sitk.Image, fixed, path: Path, meta: dict, unit: str = "millimeter") -> None:
    """fidopt's field (u_x, u_y, u_z at each point of its grid) sampled on a world-aligned isotropic grid over the box of
    ``fixed`` (anything with its size, spacing, origin and direction), stored as KonfAI writes one: an OME-Zarr 0.6
    displacement field (RFC-5), in ``unit`` (none
    declared for pixels, no NGFF length unit), the row beside the OME metadata."""
    size, spacing, origin, direction = (np.array(getattr(fixed, "Get" + name)(), float) for name in ("Size", "Spacing", "Origin", "Direction"))
    n = len(size)
    corners = [origin + direction.reshape(n, n) @ (np.array(c) * (size - 1) * spacing) for c in np.ndindex(*[2] * n)]
    low, high = np.min(corners, 0), np.max(corners, 0)  # the world bounding box, LPS x, y(, z)
    step = float(max(high - low)) / ((128 if n == 3 else 512) - 1)
    grid = sitk.Image([int(np.floor((h - l) / step)) + 1 for l, h in zip(low, high)], sitk.sitkUInt8)
    grid.SetSpacing([step] * n), grid.SetOrigin(low.tolist())
    sampled = sitk.Resample(field, grid, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkVectorFloat64)
    u = np.moveaxis(sitk.GetArrayFromImage(sampled).astype(np.float16), -1, 0)
    from konfai.utils.ome_zarr import write_ome_zarr
    write_ome_zarr(path, u, spacing=[step] * n, origin=low.tolist(), displacement_field=True, chunks=u.shape)  # declares millimeters
    document = Path(path, "zarr.json")
    meta_json = json.loads(document.read_text())
    for system in meta_json["attributes"]["ome"]["multiscales"][0]["coordinateSystems"]:
        for axis in system["axes"]:
            if axis["type"] == "space":
                axis.pop("unit", None)
                if unit != "pixel":
                    axis["unit"] = unit
    meta_json["attributes"]["fidopt"] = meta
    document.write_text(json.dumps(meta_json, indent=2))
