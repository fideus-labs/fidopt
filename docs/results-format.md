# Result images

The site shows a method's result over the case it was run on. The corpus images are read live from the Hugging Face
dataset of the dataset's licence, `fideus-labs/fidopt` or `fideus-labs/fidopt-restrictive`; the results from the
scores' repository of the same licence, `fideus-labs/fidopt-results` or `fideus-labs/fidopt-results-restrictive`, laid
out as below. The site holds no token: where Hugging Face asks for one, a visitor gives their own read-only token,
kept in their browser.

Only runs scored after this format exists have a result image. A row without one still shows its case.

## Layout

```text
<machine>/<method>/<dataset>/<case>/
    field.ome.zarr     registration: the method's displacement field
    labels.ome.zarr    segmentation: the method's label map
    image.ome.zarr     synthesis: the method's synthetic image
```

`<machine>`, `<method>` and `<dataset>` are those of the row (the columns of `scores/<task>.parquet`, `PROTOCOL.md`),
the `/`, `:` and `#` of the method's name written `--` (`fideus-labs--fidopt-registration--CorrField--l2r` for
`fideus-labs/fidopt-registration:CorrField#l2r`). `<case>` is the row's case name with `/` written `__`. A case with
an error in its row has no folder. A new run of the case replaces its folder.

## What every store holds

- Zarr v3, one array, compressed with zstd, in one chunk. These are previews, small enough to read whole.
- The world frame is the case images' physical space as fidopt reads them: ITK's LPS axes, in the dataset's unit
  (millimetres, or the `unit` of a 2D dataset).
- The group's attributes include `fidopt`, the row the store belongs to:

  ```json
  {"fidopt": {
    "method": "fideus-labs/fidopt-registration:ANTs_SyN",
    "dataset": "AMOS_CTCT",
    "case": "amos_0001_amos_0002",
    "machine": "laptop-rtx-pro-5000-24gb",
    "built": "09ef53fcc0b58499",
    "version": "2.6.0",
    "fidopt": "0.1.0",
    "date": "2026-10-21"
  }}
  ```

  `built` and `version` are the row's. The site shows a store only when its `built` equals the row's: a store left
  from an older build of the case is not drawn.

## Segmentation and synthesis

`labels.ome.zarr` is the method's label map, in the dataset's label values. `image.ome.zarr` is the synthetic image,
in its own values. Each is the method's output whole, on its own grid, written with `fidopt.store.write`, the corpus's
own format (OME-NGFF 0.6, the direction in its transformation to the world): a multiscale pyramid in sharded chunks, its
levels made by the most frequent label for a label map and by the mean for an image. The viewer reads the level it
needs, as it does a corpus image, and can go down to the full resolution: a super-resolution result is judged on the
detail a reduced copy would lose. Kept whole, these results can also be scored again without running the method.

## Segmentation from prompts

A prompted method's result under one of its protocols (PROTOCOL.md) is under its board's name, as its rows name it:
`<machine>/<method>/<dataset>.<protocol>/<case>/labels.ome.zarr`, the folder of its scores' repository being that of
the dataset. It is the mask of the method's last step, each lesion it was given at its structure's label as the truth
holds it, the lesions it was not given at 0.

## Registration: the field, as an OME-NGFF RFC-5 transform

`field.ome.zarr` holds the method's field as a `displacements` transform of
[RFC-5](https://ngff.openmicroscopy.org/rfc/5/) (OME-NGFF 0.6.dev4, accepted with minor revisions; the version is
written in the store and pinned here).

- **Convention:** fidopt's (PROTOCOL, section 2). The fixed point `x` corresponds to `x + u(x)` in the moving image,
  `u` in world units. In RFC-5 terms the transform maps the `fixed` coordinate system to the `moving` one.
- **Array `0`:** shape `[z, y, x, 3]` (2D: `[y, x, 2]`), float16. The last axis holds the displacement along the
  world axes in array order: `u_z, u_y, u_x`. fidopt's fields and ITK give `u_x, u_y, u_z`: reverse them.
- **Grid:** axis-aligned in the world frame, so no rotation is needed, and covering the fixed image's world bounding
  box. Isotropic spacing, the longest side at most 128 samples in 3D, 512 in 2D. Sample the method's full field at
  these points (linear interpolation). The viewer interpolates linearly between samples.
- **Attributes of the group:**

  ```json
  {"ome": {
    "version": "0.6.dev4",
    "coordinateSystems": [
      {"name": "fixed",  "axes": [{"name": "z", "type": "space", "unit": "millimeter"}, {"name": "y", "type": "space", "unit": "millimeter"}, {"name": "x", "type": "space", "unit": "millimeter"}]},
      {"name": "moving", "axes": [{"name": "z", "type": "space", "unit": "millimeter"}, {"name": "y", "type": "space", "unit": "millimeter"}, {"name": "x", "type": "space", "unit": "millimeter"}]}
    ],
    "multiscales": [{
      "name": "field",
      "coordinateSystems": [{"name": "field", "axes": [
        {"name": "z", "type": "space", "unit": "millimeter"}, {"name": "y", "type": "space", "unit": "millimeter"},
        {"name": "x", "type": "space", "unit": "millimeter"}, {"name": "d", "type": "displacement"}]}],
      "datasets": [{"path": "0", "coordinateTransformations": [{"type": "sequence", "input": "0", "output": "field",
        "transformations": [{"type": "scale", "scale": [4.25, 4.25, 4.25, 1]}, {"type": "translation", "translation": [30.5, -130.5, -249.5, 0]}]}]}]
    }],
    "coordinateTransformations": [{"type": "displacements", "name": "field", "path": "0", "input": "fixed", "output": "moving"}]
  },
  "fidopt": {"method": "fideus-labs/fidopt-registration:ANTs_SyN", "dataset": "AMOS_CTCT", "case": "amos_0001_amos_0002", "built": "09ef53fcc0b58499"}}
  ```

  The `scale` is the sample spacing and the `translation` the world position of the first sample, along LPS z, y, x
  (here 4.25 mm and the corner of an AMOS CT). A 2D
  field drops the `z` axis everywhere. A dataset in another unit writes that unit (`micrometer`, or `pixel` for a
  dataset whose unit is `px`).

## Writing one in Python

```python
import numpy as np, SimpleITK as sitk, zarr

def write_field(field: sitk.Image, fixed: sitk.Image, path, row: dict, unit="millimeter", side=128):
    """field: fidopt's displacement field on the fixed grid (u_x, u_y, u_z per voxel)."""
    n = fixed.GetDimension()
    corners = [fixed.TransformContinuousIndexToPhysicalPoint([c * (s - 1) for c, s in zip(cs, fixed.GetSize())])
               for cs in np.ndindex(*[2] * n)]
    low, high = np.min(corners, 0), np.max(corners, 0)                      # world bounding box, LPS x, y, z
    step = float(max(high - low)) / (side - 1)
    size = [int(np.floor((h - l) / step)) + 1 for l, h in zip(low, high)]
    grid = sitk.Image(size, sitk.sitkUInt8); grid.SetSpacing([step] * n); grid.SetOrigin(low.tolist())
    sampled = sitk.Resample(field, grid, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkVectorFloat64)
    u = sitk.GetArrayFromImage(sampled)[..., ::-1].astype(np.float16)     # [z, y, x, u_z u_y u_x]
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
        "fidopt": row})
```

## Reading one in the browser

The viewer reads a store's `zarr.json` and its one chunk over HTTPS with the visitor's token, decodes it (zstd), and
for each voxel of the fixed image it draws: takes the voxel's world point `x`, interpolates `u` at `x` on the field's
grid, and samples the moving image at `x + u(x)`, linearly for the image and by nearest neighbour for its labels.
Points of the fixed image outside the field's grid take the nearest sample.
