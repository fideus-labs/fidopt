# Porting details

## What to read in the authors' inference (A.1)

- **Reader**: their reader is part of the method. Simplest exact route: write the case as the wrapped app writes it
  (SimpleITK), read it back with their reader from bytes (`nib.Nifti1Image.from_bytes`), call their functions. The
  way back too (FastSurfer: mgz → NIfTI → SimpleITK nearest; float32 headers can flip nearest ties).
- **Orientation**: RAS/LPS/LIA, nibabel (i, j, k) vs ITK (z, y, x); resampled or permuted to the nearest axes.
  LPS = `Canonical` + `Flip` 1, 2. nnU-Net, TotalSegmentator (`as_closest_canonical`) and MONAI's `Orientation`
  permute and flip, never resample: use `Canonical(resample: false)`; plain `Canonical` resamples a tilted CT (6.4 %
  apart). Bench one tilted case (a straight one with a rotated header will do).
- **Grid rule** (voxel count and where voxel 0 lands):
  - MONAI: voxel 0's centre kept, `round((n-1) s/s' + 1)`.
  - scipy zoom (TotalSegmentator): corners aligned, `round(n s/s')`, and a float64 cast before it when the authors'
    array is float64.
  - nnU-Net: `round(n s/s')`, extents aligned, B-spline 3, order 0 along z if anisotropy > 3.
  - KonfAI `Resample`: extents aligned, `floor(n s/s')`.
  - Nearest neighbour: half to even in torch `grid_sample`, up in ITK. Antialiasing (PIL's pass order changed: from Pillow 13 the vertical pass runs first when the height shrinks more than twice
    what the width does; 12.2 ran the horizontal first on every shape tried, so check the authors' version): PIL/torchvision triangle,
    skimage Gaussian `(s-1)/2`.
- **Precision**: autocast dtype and TF32 (SAM 3: bfloat16 for the whole process; KonfAI's `autocast: true` is fp16): put
  `torch.autocast(x.device.type, dtype=..., enabled=not torch.compiler.is_exporting())` in the network. PyTorch's cuDNN
  convolutions run TF32 by default from Ampere on: a port of a float32 reference sets
  `torch.backends.cudnn.allow_tf32 = False` in its network (DFCAN F-actin: 2.9e-3 on the GPU, 1.5e-4 without). Bench
  on the GPU too: a port benched on the CPU only can fail there (an index built on the CPU).
- **Intensities**: clip, statistics over what, ddof (nnU-Net 0, KonfAI 1), int casts, scaling.
- **Crops**: crop to non-zero, body mask, cascade crop (TotalSegmentator 2.18: always 20 mm), per-slice box.
- **Window**: size, overlap, placement (nnU-Net spreads steps evenly), padding, blending, precision. Forks change
  this (nnsyn: no Gaussian, fp16 accumulation; FastSurfer adds logits in fp16).
- **Copies and folds**: nnU-Net mirrors the checkpoint's `inference_allowed_mirroring_axes`, whatever
  `use_mirroring` says.
- **Output**: argmax then nearest back, or nnU-Net's logits resampled back then `Argmax` in `final_transforms`;
  label merges, components, instance ids; a synthesis's de-normalisation.
- **Training**: loss, heads, patch, batch, optimiser, schedule, augmentations, data and its licence.
- **A value read from the case** (FastSurfer's scale = 1/voxel size) cannot reach a network: fix it and name the
  variant it equals (`--vox_size 1`).

## Network and weights

- nnU-Net: `plainconvunet.py` / `residualencoderunet.py` are weight-exact but cannot be subclassed from `model.py`:
  compose `blocks.ResidualBlockD` + `_nnunet_common.build_unet_decoder`.
- A network that pads itself or runs one whole window: `downsampling_factor()` returns `None`.
- An intensity step or float de-normalisation can sit inside the network (it exports with it).
- Keras `.h5` with h5py, no TensorFlow: layers under `model_weights` or root; auto-named layers sort by suffix;
  conv kernel `permute(4, 3, 0, 1, 2)`; BN eps 1e-3.
- Mamba's selective scan exports as an associative scan; checkpoint it for fine-tuning.
- Docstring: weights' URL, hash, licence, training data and its licence.
- `_load_weights(path)["Model"]` reads a `.safetensors` back, for `convert.py`'s equality check.
- Authors' NumPy copied into a stage runs on today's NumPy: from 2.4, `a[i] = b[np.where(...)]` (an array of one
  into an element) raises; index by `int(np.where(...)[0][0])`.

## Stages

- A `Resample` inverted onto labels takes no `interpolation` (stated, it is used for the inverse too).
- A stage used twice: `TensorCast#2`.
- `UnNormalize` takes ints only. `Standardize` defaults to `inverse: true`: an input's ZScore needs `{inverse: false}`.
- `Mask` names the source group on disk (`Volume_1`). It compiles over a nested model's group in
  `before_reduction_transforms` only; over a group of the case (nnsyn's body mask) the compiler refuses it.
- Every group read with the input's windows (a mask too) needs the input's shape-changing stages.
- Built-ins of KonfAI after 1.8.8: `Resample grid: faces|zoom|centers`, `interpolation:
  bspline|nearest_even`, `inverse_interpolation`, `antialias: triangle|gaussian`; `Canonical(resample: false)`;
  `Crop source, labels, margin_mm, fill`; app.json `"needs"`. Prefer them to a custom stage: they compile.
- Custom `Resample`: subclass it, target grid a `_DerivedGrid`, `patch_locality` WHOLE_VOLUME with a reason;
  integer maps take the built-in's nearest. `transform_shape` gets spatial shapes only.
- Every custom stage declares `patch_locality` (`konfai.data.transform.base`).
- Two resamplings (TotalSegmentator's zoom, then nnU-Net's), nnU-Net's argmax between their inverses: the zoom's
  inverse at `inverse_interpolation: nearest` commutes with it, so `Argmax` goes in `final_transforms` (lung_nodules:
  0 voxels apart, and it compiles). nnU-Net sizes its grid from the header's exact spacing.
- MONAI's `KeepLargestConnectedComponent()`: `KeepLargestComponent {per_label: true, connectivity: 26}`. In
  `final_transforms`, after the inverses, when they only flip, permute or put back what a crop took away (which keep
  every label's components); an inverse that resamples or cuts a padding away can split or merge them: put it where
  the authors do, and compare. Of two components of one size KonfAI keeps the first in scan order, MONAI the one its
  sort puts last.
- TotalSegmentator sub-tasks: generate the port from `.konfai-app-pilot/tssub/work/gen.py` (one spec per task).

## Windows, output, streaming

- `placement` on the `Patch` (KonfAI #288): `pad` (default, KonfAI's own), `end` (MONAI's sliding window: last window on
  the last voxel, Gaussian floored at 1e-3), `spread` (nnU-Net and TotalSegmentator, `overlap: 0.5`; TotalSegmentator's
  `total`, `total_mr` and `total_v3` tasks, their fast and fastest modes included, step by 0.8: `overlap: 0.2`, which
  only shows on a case long enough for a second window count).
- An output smaller than the window (a 288 mask from a 1008 input): a second destination group of the same source,
  `is_input: false`, `Resample shape: [288, 288], inverse: true`, and `same_as_group: SRC:THAT_GROUP`. It is the single
  read, but Edge refuses it: to compile, upsample in the network and measure both.
- A network that takes the whole case: `patch_size: [0, 0, 0]` (one window per case), never `Patch: None`. On a GPU
  too small, KonfAI re-tiles the first and exits 75 on the second (SynthSR, SynthSeg 1.0 on a 10 GB card).
- `patch_combine`: `Mean`, `Gaussian`, `Cosinus`, `Trim`; `None` is not a mean.
- Blend precision: KonfAI rounds a float32 output to fp16 before blending. `full_precision_outputs = True` keeps float32
  when the authors do (up to 2e-4 on a float output; many ports pass without it). nnU-Net sums in float16 itself:
  `patch_combine: GaussianFloat16` with `full_precision_outputs = True` (0 voxels apart where a float32 sum left a
  structure at Dice 0.978).
- Labels: `reduction: Vote` after `Argmax`. Output chain: `after_reduction_transforms`, inverses, `final_transforms`.
- A local filter (non-local means, a blur) streams exactly in windows: `overlap` in voxels (an int; a float is a
  fraction of the window) at least twice its halo, `patch_combine: Trim`, and a sentinel `pad_value` (-1e38) the
  network reads as "past the image" to keep the authors' edge rule.
- A number of the whole case (a maximum, a noise level) reaches the network as a second destination group of the same
  source, one constant channel: `Clip {min_value: "percentile:100", max_value: max}` for the maximum, `CaseStatistic`
  for a statistic of a local quantity (its graphs run in float64, on ONNX Runtime only: no web). Never scale the image
  by it instead when the authors' thresholds are absolute.
- Streaming: KonfAI sweeps the axis where the window covers the least, and streams only if that is axis 0. Permute
  inside the network, prove it on a case long along axis 0. A network needing every slice of another axis holds the
  whole volume: say it does not stream.

## The method's own code on Edge

Where a step's code runs decides whether it streams and compiles, not its format:

| the step | where it goes | streams | Edge |
|---|---|---|---|
| pointwise (threshold, cast, intensity map, a label head) | the network's forward, or after the blend as a pointwise stage | yes | yes |
| local with a small neighbourhood (blur, morphology) | the network's forward, per window | yes, in the window | yes |
| over the whole case (percentile, histogram, components, a bounding box) | the forward with `patch_size: [0, 0, 0]` (one window, the case) | no: held whole | yes |
| a grid change (resample, crop, pad) | KonfAI's built-ins, which invert it | yes | yes |
| data-dependent shapes (NMS, clustering), non-tensor libraries (scipy) | a Python stage | as declared | no |

A step inside the forward runs per copy, before the reduction, and is never inverted; it must keep the window's
extents and read no case attribute (spacing, origin).

## Postprocessing that is not tensors

In tensors where possible (authors' torch code verbatim), otherwise a Python stage from their code at their library
version, checked decision by decision. Per window: in the network; per case: `final_transforms`. Data-dependent
shapes cost Edge only. numba promotes to float64; `fastremap.renumber` numbers by first appearance.

## Configs

- `Evaluation.yml`: Dice per label; synthesis MAE/PSNR/SSIM in `Mask_0` (`dynamic_range` for MR).
  `"inputs_evaluations"` in app.json.
- `Uncertainty.yml` only with copies; fails on 2D today.
- `Config.yml`: groups `Volume_0`, `Reference_0`. nnU-Net: CE + Dice, SGD Nesterov 0.99, wd 3e-5, Poly 1e-2 / 0.9.
  Training-only aux heads dropped. Constant LR is `ConstantLR`. Instance methods: `"no_fine_tune"`. Say whether the
  batch fits 10 GB.
- `app.json`: terminology, volume types, `"models"`, `"tta"`, SPDX licence, a description saying what runs and what
  is left out.
- `icon.png`: `python icon.py <dir> <App>` draws it, one row of its `APPS` table per app (task and dimension, motif,
  labels); its docstring holds the rules, and it refuses an icon whose pictogram nears the tile's edge. Never by hand.
- Test-time copies: konfai-apps runs none by default; when the authors' default has copies, fidopt's method.json
  states `"tta"` and `fidopt run` passes it.

## Parameter-free export (C)

`t.max()` not `t.amax()`; no boolean `torch.where`; Python loops unroll, keep the graph to hundreds of nodes; export
and run in ONNX Runtime once before the benches. Vectorise loops over offsets by chunks, summed in the loop's order
(`cumsum` on the CPU kept the non-local means ports to the bit; prove it with `compare`). A float64 graph takes its constants as float64 tensors (`torch.full`'s fill rounds to
float32). ONNX Runtime constant-folds large index tensors of a fixed window (15 GB): build them from small gathers.
