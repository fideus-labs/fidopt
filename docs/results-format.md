# Result images

The site shows a method's result over the case it was run on. The corpus images are read live from the Hugging Face
dataset of the dataset's licence, `fideus-labs/fidopt` or `fideus-labs/fidopt-restrictive`; the results from the
scores' repository of the same licence, `fideus-labs/fidopt-results` or `fideus-labs/fidopt-results-restrictive`, laid
out as below. The site holds no token: where Hugging Face asks for one, a visitor gives their own read-only token,
kept in their browser.

A row without a result image still shows its case.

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

- Zarr v3, compressed with zstd. A field is a preview, one array in one chunk, small enough to read whole; a label map or
  an image is the whole result, a pyramid in sharded chunks.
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

`fidopt.previews.displacements(field, fixed, path, row)` writes one (`unit=` for a dataset in another unit).

## Reading one in the browser

The viewer reads a store's `zarr.json` and its one chunk over HTTPS with the visitor's token, decodes it (zstd), and
for each voxel of the fixed image it draws: takes the voxel's world point `x`, interpolates `u` at `x` on the field's
grid, and samples the moving image at `x + u(x)`, linearly for the image and by nearest neighbour for its labels.
Points of the fixed image outside the field's grid take the nearest sample.
