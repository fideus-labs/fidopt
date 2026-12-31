# Results format

What fidopt publishes of each result, on Hugging Face: a row of numbers, and the result's image for the site's viewer.
Both are in the results repository of the dataset's license,
[fideus-labs/fidopt-results](https://huggingface.co/datasets/fideus-labs/fidopt-results) or
`fideus-labs/fidopt-results-restrictive`, as the dataset itself is in `fideus-labs/fidopt` or
`fideus-labs/fidopt-restrictive`.

## The rows

A Parquet table per task, `scores/<task>.parquet`, one row a test case:

| Columns | What they say |
|---|---|
| `method`, `dataset`, `case`, `machine` | what was run, and where. A prompted method's `dataset` is `<dataset>.<protocol>` |
| the metrics, `seconds`, `ram_mb`, `vram_mb` | the scores, time and memory ([the protocol](protocol.md#3-scoring)) |
| `date` | the day it ran |
| `truth` | the version of the ground truth it was scored against; none, the first |
| `built` | the digest of the case as it was built: a row whose `built` is missing or differs from the case's is stale |
| `error` | why the case failed, when it did |
| `row` | the whole row as JSON. It adds the method's `version`, `fidopt`'s, and, when an app ran, the commit of its Hugging Face repository (`app_revision`) and KonfAI's version (`konfai`): the oldest rows hold neither |

The evaluation KonfAI ran, every value resolved, is kept with the rows it scored (`scores/evaluations.parquet`).

A row without a result image still shows its case. No image is kept on a dataset too large for memory.

## The images

```text
<machine>/<method>/<dataset>/<case>/
    field.ome.zarr     registration: the method's displacement field
    labels.ome.zarr    segmentation: the method's label map
    image.ome.zarr     synthesis: the method's synthetic image
```

`<machine>`, `<method>` and `<dataset>` are the row's, the `/`, `:` and `#` of the method's name written `--`
(`fideus-labs--fidopt-registration--CorrField--l2r` for `fideus-labs/fidopt-registration:CorrField#l2r`). `<case>` is
the row's case name with `/` written `__`. A case with an error in its row has no folder. A new run of the case replaces
its folder.

## What every store holds

- Zarr v3, compressed with zstd. A field is a preview, one array in one chunk, small enough to read whole.
- The world frame is the case images' physical space as fidopt reads them: ITK's LPS axes, in the dataset's unit
  (millimeters unless its descriptor's `unit` says otherwise).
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
in its own values. Each is the method's output whole, on its own grid, in the corpus's own format (`fidopt.corpus.store.write`:
OME-NGFF 0.6, a pyramid in sharded chunks, its levels made by the most frequent label or by the mean): it can be looked
at down to its full resolution, and scored again without running the method.

## Segmentation from prompts

A prompted method's result under one of its [protocols](protocol.md#segmentation-from-prompts) is under its board's
name, as its rows name it: `<machine>/<method>/<dataset>.<protocol>/<case>/labels.ome.zarr`, the folder of its scores'
repository being that of the dataset. It is the mask of the method's last step, each lesion it was given at its
structure's label as the truth holds it, the lesions it was not given at 0.

## Registration: the field, as KonfAI writes one

`field.ome.zarr` holds the method's field as KonfAI writes a displacement field: an OME-Zarr 0.6 image whose first
axis is the displacement's components, typed `displacement` as [RFC-5](https://ngff.openmicroscopy.org/rfc/5/) types
it. KonfAI reads it back as a field (`konfai.utils.ome_zarr.is_displacement_field`). Its convention is
[the protocol](protocol.md#2-the-field-and-its-convention)'s.

- **Array `scale0/image`:** shape `[3, z, y, x]` (2D: `[2, y, x]`), float16, one plane a component, in the order of
  the axes: `u_z, u_y, u_x`. fidopt's fields and ITK give `u_x, u_y, u_z`: reverse them. KonfAI reads them in ITK's
  order, in millimeters.
- **Grid:** axis-aligned in the world frame (the rotation the store holds is the identity), covering the fixed image's
  world bounding box. Isotropic spacing, the longest side at most 128 samples in 3D, 512 in 2D. The method's full field
  is sampled at these points (linear interpolation); the viewer interpolates linearly between samples.
- **Geometry:** the dataset's `scale` is `[1, s, s, s]`, the sample spacing, and its `translation` `[0, z, y, x]`, the
  world position of the first sample along LPS z, y, x. The axes declare the dataset's unit by its name in
  NGFF (`millimeter`, `micrometer`), or none for a dataset in pixels (`px`), which NGFF has no length unit for.

A 2D field drops the `z` axis everywhere.

`fidopt.run.previews.displacements(field, fixed, path, row)` writes one (`unit=` for a dataset in another unit). A reader
gives a point of the fixed image outside the field's grid the nearest sample.
