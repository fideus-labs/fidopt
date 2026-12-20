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

  `built`, `version` and `date` are the row's. The site shows a store only when its `date` is the row's: a store left
  from an earlier run is not drawn.

## Segmentation and synthesis

`labels.ome.zarr` is the method's label map, in the dataset's label values. `image.ome.zarr` is the synthetic image,
in its own values. Each is the method's output whole, on its own grid, written with `fidopt.store.write`, the corpus's
own format (OME-NGFF 0.6, the direction in its transformation to the world): a multiscale pyramid in sharded chunks, its
levels made by the most frequent label for a label map and by the mean for an image. Kept whole, a result can be looked
at down to its full resolution, and scored again without running the method.

## Segmentation from prompts

A prompted method's result under one of its protocols (PROTOCOL.md) is under its board's name, as its rows name it:
`<machine>/<method>/<dataset>.<protocol>/<case>/labels.ome.zarr`, the folder of its scores' repository being that of
the dataset. It is the mask of the method's last step, each lesion it was given at its structure's label as the truth
holds it, the lesions it was not given at 0.

## Registration: the field, as KonfAI writes one

`field.ome.zarr` holds the method's field as KonfAI writes a displacement field: an OME-Zarr 0.6 image whose first
axis is the displacement's components, typed `displacement` as [RFC-5](https://ngff.openmicroscopy.org/rfc/5/) types
it. KonfAI reads it back as a field (`konfai.utils.ome_zarr.is_displacement_field`).

- **Convention:** fidopt's (PROTOCOL, section 2). The fixed point `x` corresponds to `x + u(x)` in the moving image,
  `u` in world units.
- **Array `scale0/image`:** shape `[3, z, y, x]` (2D: `[2, y, x]`), float16, one plane a component, in the order of
  the axes: `u_z, u_y, u_x`. fidopt's fields and ITK give `u_x, u_y, u_z`: reverse them. KonfAI reads them in ITK's
  order, in millimetres.
- **Grid:** axis-aligned in the world frame (the rotation the store holds is the identity), covering the fixed image's
  world bounding box. Isotropic spacing, the longest side at most 128 samples in 3D, 512 in 2D. The method's full field
  is sampled at these points (linear interpolation); the viewer interpolates linearly between samples.
- **Geometry:** the dataset's `scale` is `[1, s, s, s]`, the sample spacing, and its `translation` `[0, z, y, x]`, the
  world position of the first sample along LPS z, y, x. The axes declare the dataset's unit: `millimeter`,
  `micrometer`, or none for a dataset in pixels (`px`), which NGFF has no length unit for.
- **Attributes of the group:** `ome`, as KonfAI's `write_ome_zarr(..., displacement_field=True)` writes it, and
  `fidopt`, the row the store belongs to:

  ```json
  {"ome": {"version": "0.6", "multiscales": [{
     "coordinateSystems": [
       {"name": "intrinsic", "axes": [{"name": "c", "type": "displacement", "discrete": true},
         {"name": "z", "type": "space", "unit": "millimeter"}, {"name": "y", "type": "space", "unit": "millimeter"},
         {"name": "x", "type": "space", "unit": "millimeter"}]},
       {"name": "world", "axes": ["... the same, with their anatomical orientation"]}],
     "datasets": [{"path": "scale0/image", "coordinateTransformations": [{"type": "sequence", "name": "scale0_to_intrinsic",
       "input": {"path": "scale0/image"}, "output": {"name": "intrinsic"},
       "transformations": [{"type": "scale", "scale": [1.0, 4.25, 4.25, 4.25]},
                           {"type": "translation", "translation": [0.0, 30.5, -130.5, -249.5]}]}]}],
     "coordinateTransformations": [{"type": "sequence", "name": "intrinsic_to_world",
       "input": {"name": "intrinsic"}, "output": {"name": "world"},
       "transformations": [{"type": "rotation", "path": "coordinateTransformations/rotation"},
                           {"type": "translation", "translation": [0.0, 0.0, 0.0, 0.0]}]}]}]},
   "fidopt": {"method": "fideus-labs/fidopt-registration:ANTs_SyN", "dataset": "AMOS_CTCT", "case": "amos_0001_amos_0002", "built": "09ef53fcc0b58499"}}
  ```

  (here 4.25 mm and the corner of an AMOS CT). A 2D field drops the `z` axis everywhere.

`fidopt.previews.displacements(field, fixed, path, row)` writes one (`unit=` for a dataset in another unit). A reader
gives a point of the fixed image outside the field's grid the nearest sample.
