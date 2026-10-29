---
name: konfai-app
description: Turn any method that is not KonfAI into a whole KonfAI app - every feature konfai-apps offers (inference that streams any case on any GPU, ensembles, test-time copies, evaluation, uncertainty, fine-tuning, --set, Slicer and the server, a KonfAI Edge program for native and in-browser runs) - by porting it into KonfAI's own terms, and prove it with fidopt compare (the outputs against the authors' tool) and fidopt check-app (every feature on a real case). Use when adding a method, porting or re-porting one, replacing a wrapped app (ExternalNet), making an app run out of core or in the browser, or when a wrapped app runs out of GPU memory.
---

# Make a method a whole KonfAI app

A method joins fidopt as a KonfAI app. An app that hands the case to the authors' code (`ExternalNet`, the
`wrap-method` skill) runs, but it is KonfAI in name only: their sliding window, their resampling, the whole case on
their terms. It does not stream (MONAI's wholeBody bundle inverts a 105-channel output on the GPU and fails half the
CTs of a 10 GB card; its port runs them in 2.5 GB), it cannot be compiled (`konfai.portable.compile_prediction`
refuses a model that runs Python on the case: on 2026-10-28 every fidopt app but CTFM_WholeBody was refused), it
cannot be fine-tuned, and no `--set` reaches inside it. This skill makes the method a KonfAI app with everything that
implies, and proves it.

The rules below come from 25 ports: the pilot of 2026-10-28 (LWNet, TotalSegmentator kidney_cysts, SynthSR, four
classical filters) and wave 2 (InstanSeg, Cellpose, FCBFormer, VM-UNet, TXV PSPNet, SynthSeg, DFCAN x2, StarDist,
MONAI wholeBody x2 and BraTS, lungmask R231 and lobes, TotalSegmentator liver_vessels and lung_vessels, nnsyn). Their
gaps and bench JSONs are in `.konfai-app-pilot/` (`GAPS.md`, `<slug>/`). Read the port closest to yours first.

## What a whole app is

| feature | what makes it | proved by |
|---|---|---|
| inference, the authors' result | the network a KonfAI module, its weights converted, every stage before and after it a KonfAI transform, the authors' defaults as the config's defaults | `fidopt compare` (port level) |
| any case on any GPU | KonfAI streams the windows: no stage holds the whole case | `fidopt compare --streaming`; peak GPU memory under 10 GB on the largest case |
| ensemble | each fold a checkpoint, `app.json` `"models"`, combined as the authors combine them | `fidopt check-app` (`--ensemble 1`), `compare` at the defaults |
| test-time copies | the authors' copies, as below ("Test-time copies") | `check-app` (`--tta`), `compare --candidate-args "--tta N"` |
| evaluation | `Evaluation.yml` (templates below), `app.json` `"inputs_evaluations"` | `check-app` (`eval`, a finite score against the case's truth) |
| uncertainty | `Uncertainty.yml` on the inference stack (`Variance`, `SegmentationDisagreement`), whenever the app stacks copies | `check-app` (`infer -uncertainty`, then `uncertainty`) |
| fine-tuning | `Config.yml`: the authors' training as far as KonfAI can hold it (below), or app.json `"no_fine_tune": "<why>"` when it cannot be | `check-app` (`fine-tune` one epoch, then the tuned app's inference) |
| settings | every hyperparameter a config key, `Annotated` with one line, the authors' value as default | `check-app` (`konfai-apps show`) |
| Slicer, the server, MCP | `app.json`: inputs and outputs with their `volume_type`, a segmentation's `terminology` (ids, names, colours), `display_name`, `short_description`, `description`, `license`, `task`, `icon.png` | `check-app` (`app.json`, every written label named) |
| KonfAI Edge | every stage in the compiler's `OP_MAP`, the model exportable to ONNX, a fixed window | `check-app` (compiles and runs once), `compare --edge` (same result) |
| weights | published weights fetched by URL and SHA-256 in `convert.py`, converted once, shipped as `.safetensors` once KonfAI #282 is merged (`.pt` until then: check-app says n/a) | `check-app` (`weights`) |

## Choose the form

Ask these questions in order; the first that answers decides.

1. **Does a trained network do the work, whatever its framework** (PyTorch, Keras/TensorFlow with an `.h5`, a JAX
   checkpoint, a TorchScript or bioimage.io archive; a U-Net, nnU-Net folds, a GAN generator, a registration
   network)? **Port it**, section A. A Keras network is a port, not a wrapped tool: its `.h5` is read without
   TensorFlow (A.4). Postprocessing that is not a tensor operation (instance clustering, flow dynamics, NMS, connected
   components) does not change the answer: A.7.
2. **Is it a cascade, a method that runs another model first** (TotalSegmentator's sub-tasks crop the CT around the
   organs its 6 mm `total` model finds; a detector then a segmenter)? Port each model; the first one is a nested app
   (`KonfAIInference` in the second's Prediction.yml) and the step between them a KonfAI stage. KonfAI has no stage
   yet that crops to the box of another group's labels with a margin in mm: until it has, port the second model
   alone, say in `app.json` what is left out, and measure what it costs (A.10 recipe c). It is the dominant gap of
   every TotalSegmentator sub-task port: `compare` fails on the structures the context changes.
3. **Is it a registration by optimisation** (Demons, ConvexAdam, B-splines, SyN, FireANTs)? **An IMPACT-Reg app**,
   section B.
4. **Is it an algorithm with no weights?** Read its source at the pinned version first (for a binary, the library
   it was built from: ANTs' `DenoiseImage` is ITK's remote module ITKAdaptiveDenoising, pinned in ANTs'
   `Modules/Remote/*.remote.cmake`; a wheel that ships only a `.so` has its `.pyx` on GitHub at the tag). Then:
   - it reads the case's **geometry** (a sigma in mm, a spacing, a direction): it is a **KonfAI stage**, not a network
     (a network is handed tensors only, and a module that reads the case's attributes is refused by the compiler).
     Its final form is a built-in KonfAI transform with its program op and its Edge op (a KonfAI PR); until then a
     stage in `model.py` that runs and streams (declare its locality, a halo for a filter), said in the app's notes;
   - otherwise a **parameter-free KonfAI model**, section C. If it reads a statistic of the whole image (a histogram,
     a global noise level, the maximum), its window holds the whole case (C, "The window").
5. **No source at all** (a closed binary, a web service): `wrap-method`, as a stopgap. `check-app` says which features
   it lacks; report them with what would close them. An algorithm that is hard to write in tensors (a watershed, a
   graph cut, NMS in C) is not this rung: it is a Python stage in a port (A.7), which costs Edge only.

Whatever the form, **keep every setting a method.json variant sets reachable under the same name**: a variant's
`"set": ["sigma=0.55"]` reaches a model key only; a setting that moves into a stage needs its dotted path
(`Predictor.Dataset.groups_src.Volume_0.groups_dest.Volume.transforms.model:Gaussian.sigma=0.55`), and the variant's
`set` changes with the app. **A variant with its own weights is its own app** (MONAI wholeBody's lowres: other
weights and another spacing): the method.json variant names it with `"app"`, not `"set"`. A bool in `"set"` is the
string `True`/`False` as Python reads it: `"false"` read by `fire` is truthy (MONAI lowres ran the 1.5 mm model).

What already exists, read before writing anything:
- **Ports:** `fidopt-segmentation/CTFM_WholeBody` (compiles), `VBoussot/TotalSegmentator-KonfAI` and
  `MRSegmentator-KonfAI` (`~/Documents/hf_bundles`, nnU-Net checkpoints converted by `build.py`, ensembles,
  `Evaluation.yml`, `Uncertainty.yml`), `VBoussot/ImpactSynth` (every feature, fine-tuning and test-time copies
  included: the model of a complete app), and the 25 ports, `<App>_Port` in `fidopt-segmentation` (LWNet, Otsu_Nuclei,
  TotalSegmentator kidney_cysts, liver_vessels, lung_vessels, Cellpose_cyto3, InstanSeg, FCBFormer, VMUNet, TXV_PSPNet,
  StarDist_HE, SynthSeg, Lungmask, Lungmask_Lobes, MONAI_BraTS, MONAI_WholeBody, MONAI_WholeBody_Lowres) and
  `fidopt-synthesis` (SynthSR, nnsyn_CBCT_HN, DFCAN_Factin, DFCAN_MTs, Gaussian_Blur, ANTs_Denoise, DIPY_NLMeans).
  VM-UNet and both DFCANs pass every level, Edge included: the models of a port that compiles.
- **KonfAI's model catalog**: declarative graphs (`konfai/models/yaml/`, docs `reference/components/models.md`; its
  `PlainConvUNet.yml` has 4 stages only) and Python models (`konfai/models/python/segmentation/plainconvunet.py`,
  `residualencoderunet.py`: weight-exact for nnU-Net's PlainConvUNet and ResidualEncoderUNet, any depth, kernels per
  stage). Use those for nnU-Net. They cannot be subclassed from `model.py` (`@config` re-reads their keys; their
  `outputs_criterions` is `None`, "holds the value 'None' where a block is expected"): a variant composes
  `konfai.network.blocks.ResidualBlockD` and `_nnunet_common.build_unet_decoder` instead.
- **The weight bridge:** `konfai.utils.pretrained.transfer_weights_by_execution_order` and `Model.pretrained_from`.
- **The compiler** (`konfai/portable.py`, docs `usage/portable.md`; branch `fix/portable-weightless-apps` and the
  `feat/portable-*` stack): `OP_MAP` lists the stages a program holds. **KonfAI Edge** (fideye `konfai-edge/`,
  worktree `~/Documents/fideye-fidopt`, branch `krs/fidopt`; `DIVERGENCES.md`): `konfai-edge-apps infer` takes
  konfai-apps' arguments on an app folder carrying `prediction.json`.
- **MONAI's window placement** (`feat/monai-windows`), the **config check** (`konfai <WORKFLOW> --check`, #284),
  **safetensors weights** (#282): branches until merged.

## A. Port a network

1. **Read the authors' inference, all of it**, at the pinned version: their config (a MONAI bundle's
   `inference.json`, nnU-Net's `plans.json`, `dataset.json` and the checkpoint's own keys, a package's `predict`, the
   TotalSegmentator task's entry and what `python_api` overrides), not their README, and not the package source
   alone when they ship an archive: a TorchScript or bioimage.io `.pt` runs its own code (unzip it, diff `code/`;
   InstanSeg's archive merges instances by smaller area, its package by IoU): port what the archive runs. Write in
   `model.py`'s docstring the table every port carries, one line per stage, the authors' stage, then the KonfAI stage,
   with what each does exactly:
   - **how they read the file.** Their reader is part of the method: SynthSR takes its grid from nibabel's affine,
     the float32 sform ITK writes (a 1 mm oblique scan reads 1 ± 3e-8, so `ceil(n f)` adds a voxel on some axes);
     a port built from KonfAI's float64 geometry was 37 % off. Rebuild the header as their reader sees it (write a
     one-voxel NIfTI with SimpleITK, read `srow_*`);
   - **orientation**: RAS, LPS, the axis order the network takes (nibabel's (i, j, k), not ITK's (z, y, x)), and
     whether they resample to reorient (`Canonical` does on an oblique case) or permute to the nearest axes
     (FreeSurfer, lab2im's `align_volume_to_ref`: no resampling; KonfAI lacks it). LPS is `Canonical` then
     `Flip` of axes 1 and 2;
   - **spacing and the grid rule**: how many voxels and where voxel 0 lands. MONAI: voxel 0's centre kept,
     `round((n - 1) s / s' + 1)`. scipy's `ndimage.zoom` (TotalSegmentator): corners aligned, `round(n s / s')`.
     nnU-Net's own (a task TotalSegmentator does not resample first, nnsyn): `round(n s / s')`, extents aligned,
     B-spline order 3, order 0 along z when the anisotropy is over 3. KonfAI's `Resample`: extents aligned,
     `floor(n s / s')`. The interpolation each way (PIL and torchvision shrink with a triangle filter, skimage with a
     Gaussian of sigma `(s - 1) / 2` and zero edges, skimage enlarges with a B-spline), what is read past the image.
     **Nearest neighbour rounds a half to even in torch's `grid_sample` (MONAI) and up in ITK**: 0.54 % of voxels
     apart at 3 mm on a 2.5 mm CT;
   - **intensities**: clip bounds, statistics over what (whole volume, non-zero voxels, a foreground mask, the
     plans' dataset-wide values), the variance's ddof (nnU-Net's ZScore 0, KonfAI's `Standardize` 1: negligible),
     casts that truncate (TotalSegmentator casts to int), scaling;
   - **crops and fields of view**: a foreground crop (nnU-Net's crop to non-zero, off in some forks), a body mask, a
     cascade's crop (question 2; TotalSegmentator 2.18's `crop_addon` is 20 mm whenever no `crop_model` is given,
     pleural's 50 mm is dead code), a per-slice body box (lungmask), a field-of-view detection (LWNet's `get_fov`);
   - **the window**: size, overlap, **placement** (MONAI ends the last window inside the volume; nnU-Net spreads its
     steps evenly, `compute_steps_for_sliding_window`, and that alone moved a cyst's Dice from 0.87 to 0.98),
     padding, blending (constant, Gaussian, its sigma and floor), precision (fp16 under autocast, fp16 accumulation).
     **A fork of nnU-Net changes this** (nnsyn: no Gaussian, fp16 accumulation): read the fork's predictor, not
     nnU-Net's;
   - **test-time copies and folds**: which copies by default. nnU-Net mirrors the axes of the checkpoint's
     `inference_allowed_mirroring_axes`, whatever `use_mirroring` says (nnsyn passes `True` and mirrors nothing);
     `NoMirroring` trainers and TotalSegmentator's `tta=False` have none. The folds, averaged as softmax or logits;
   - **the output**: argmax, the way back to the image's grid (labels by nearest neighbour after the argmax, or, as
     nnU-Net does, **logits resampled back (order 1) then the argmax**: `Argmax` in `final_transforms` after the
     inverse), label merges and deletions (auxiliary classes), connected components, instance postprocessing, label
     ids and names; a synthesis's scaling;
   - **training**, for `Config.yml`: loss, heads, patch, batch, optimiser, learning rate and schedule,
     augmentations, and what the training data was (real pairs, or images generated on the fly). Unpublished training
     is said here and in `app.json`.
2. **Have the reference running** before writing the port, on two or three cases of a dataset it belongs to: the
   largest it handles among them, and **cases where it finds something** (its campaign row has structures > 0: two
   empty maps compare nothing; COVIDLungCT's radiopaedia cases are 8-bit, not HU, and HNCBCTCT_Syn's CBCTs are on
   0-255: a CT method on them is meaningless). The reference is the published wrapped app (fidopt runs it from Hugging
   Face without FIDOPT_APPS) or the private adapter (`~/Documents/fidopt-local/methods/<name>/`); see "References"
   under the benches for running it in little disk and memory. Run it twice (`compare --repeat`): multithreaded tools
   often do not repeat themselves (ITK's adaptive NLM, DIPY's NLM, greedy).
3. **The network**: the catalog model weight-exact for the authors' architecture first; otherwise a
   `network.Network` in `model.py` that builds the authors' module under one name, or rebuilds it (a Keras network
   in torch, modules named like the Keras layers). The authors' architecture code may be copied verbatim into
   `model.py` when its licence allows it, with its notice. Never a module that reads the case's attributes. A network
   that pads itself to a multiple (or runs one whole window) returns `None` from `downsampling_factor()`: otherwise a
   free (`0`) window axis is padded to KonfAI's estimate, which multiplies the pools of alternative sub-models
   (InstanSeg: 320 padded to 512 px, 10 % apart). A linear recurrence (Mamba's selective scan) exports as a log-depth
   associative scan (Hillis-Steele), held to the reference loop in `convert.py`; it keeps about log2(L) copies for
   autograd: checkpoint it per group for fine-tuning. An intensity step or a float de-normalisation can sit inside
   the network as a module (CTFM's `ScaleIntensityRange`): it exports with it.
4. **The weights**: `convert.py` beside `model.py`, run once: the published weights fetched by URL and checked by
   SHA-256, loaded into the KonfAI graph (by key under the network's name, or by
   `transfer_weights_by_execution_order`), and both networks run on one random input with odd, non-square sides,
   every head of a multi-head network compared (1e-3 of the largest magnitude at most; a faithful conversion gives 0
   to 1e-5). A **Keras** `.h5` is read with h5py, no TensorFlow: the layer names under `model_weights` (a weights-only
   file) or at the root (a complete model): handle both; auto-named layers (`conv3d_12`) sort by their numeric
   suffix, the creation order; a conv kernel `(k, k, k, in, out)` becomes `permute(4, 3, 0, 1, 2)`;
   BatchNormalization's `gamma, beta, moving_mean, moving_variance` become `weight, bias, running_mean, running_var`,
   with Keras's eps (1e-3, not torch's 1e-5); mind channels-last against channels-first and `'same'` padding;
   `convert.py --keras PYTHON SRC` runs the authors' network in their own environment for the logit check. One file
   per fold; `app.json` `"models"` names them; the docstring says where the weights come from, at which hash, under
   which licence, and on which data they were trained with its licence (MSD Task08 is CC BY-SA 4.0, ISIC 2018 CC
   BY-NC, Kvasir-SEG research only).
5. **Every stage a built-in** of the compiler's `OP_MAP` (`Canonical`, `Permute`, `Flip`, `Resample`, `Clip`,
   `Standardize`, `Normalize`, `UnNormalize`, `Padding`, `TensorCast`, `Softmax`, `Argmax`, `SelectLabel`, `Crop`...).
   Rules learned the hard way:
   - **A `Resample` inverted onto a label map takes no `interpolation`.** Unset, it follows the dtype (linear for
     the image, nearest for an integer map); stated, it is used for the inverse too, and a linear inverse blends
     labels into others (kidney_cysts' spurious left cysts).
   - A stage used twice in one chain is keyed `TensorCast#2` on the current branch (the published bundles' `/0` is
     refused).
   - `UnNormalize` takes ints only: a float de-normalisation goes in the network.
   - `Mask` names the source group as it is on disk (`Volume_1`), not the destination name. In `final_transforms`
     it blocks Edge (the compiler admits a `Mask` only over a nested model's group).
   - When the authors' stage has no built-in (KonfAI's missing pieces below), a stage in `model.py` runs and streams
     but the compiler refuses it: the app has no Edge program until the option joins the built-in in KonfAI (with
     its program op and Edge op, a KonfAI PR: ask Valentin). Say so in `app.json` and in REPORT.md. **When a built-in
     comes close, measure both** (recipe c): if the built-in moves a structure past the limit (FCBFormer with
     KonfAI's `Resample` instead of skimage's antialiasing: up to 1.1 % apart, one frame's Dice 0.79), the custom
     stage is the default and the built-in a variant whose Edge result REPORT.md gives.
   - **A custom `Resample`** (a grid rule, antialiasing): subclass `Resample`, its target grid a `_DerivedGrid`
     subclass (`konfai/data/transform/resample.py`), `__call__` calls `super()` then replaces the values,
     `patch_locality` WHOLE_VOLUME with its reason; the inverse is the built-in's; an integer map (a label map, a
     `Config.yml` target) takes the built-in's nearest result, forward and inverse, never a blur. `transform_shape`
     receives spatial shapes only, no channel axis.
6. **The windows and the output**: `Patch` (`patch_size`, `overlap`, `pad_value`), the output's `patch_combine`,
   `min_weight`, `reduction`, `autocast` as the authors do. `patch_combine` is `Mean`, `Gaussian`, `Cosinus` or
   `Trim`; left `None` it is not an equal-weight mean (nnsyn's mean of windows needs `Mean`: `None` was 2.5e-2 apart).
   **`full_precision_outputs = True` on every port** whose output is a float written or thresholded: KonfAI blends in
   float16 otherwise (DFCAN 2e-4 apart from that alone; an Edge result closer to the reference than the port is the
   sign). A label map is reduced as labels (`reduction: Vote` after `Argmax`). The output chain runs
   `after_reduction_transforms`, then the inverses of the input's stages, then `final_transforms`: a grid-level
   postprocessing (components, NMS) goes in `after_reduction_transforms`, a step on the image's grid (nnU-Net's argmax
   after the logits' resampling) in `final_transforms`.
   **Streaming**: KonfAI sweeps the windows along the axis where they cover the smallest share of the extent
   (`best_sweep_axis`: the least `min(patch, n) / n`) and streams only when that is the first axis, the one it writes
   slabs along. So it depends on the case: TotalSegmentator lung_vessels streams on a long chest CT, liver_vessels is
   held whole on a short abdomen ("its patch grid is swept along another axis than the first"). To stream: the
   network takes its axes as KonfAI's first axis comes (any permutation inside the network, not a `Permute` stage),
   and the proof runs on a case long along the first axis; a case wider than tall is held whole, not a bug. A window
   nearly as long as that axis is held whole too (`compare --streaming` says why). A 2D image of one window has
   nothing to stream: whole and streamed must still agree. **A network that takes the whole volume** (padding to a
   multiple of 2^levels inside itself) declares no `patch_size`, and the compiler refuses that today.
7. **Postprocessing that is not a tensor operation** (instance clustering, Cellpose's flow dynamics, StarDist's NMS,
   lungmask's per-slice crop, connected components, label fusion): a module after the network, in tensors where it
   can be (Cellpose's dynamics, InstanSeg's clustering: the authors' torch code verbatim, numba and fastremap
   rewritten); otherwise a Python stage in `model.py`, from the authors' code at their library's version (StarDist's
   NMS from Clipper 6.4.2, pyclipper's), checked decision by decision against their compiled function. A per-window
   step (a data-dependent crop and resize) sits in the network module; a per-case one in `final_transforms`.
   Porting notes: numba promotes to float64, `fastremap.renumber` numbers by first appearance, 2D
   `binary_fill_holes` equals `fill_voids`, MKL-DNN modules are plain torch. Data-dependent shapes (`nonzero`, loops
   to convergence) do not export: prove the network exports alone, name in REPORT.md the stage Edge waits on. It
   costs Edge only; never a reason to wrap.
8. **Test-time copies.** konfai-apps runs none unless asked (`--tta 0`), and a method run through fidopt cannot ask
   (method.json has `"set"`, not konfai-apps' options): copies written as KonfAI augmentations of the prediction
   (`app.json` `"tta"`, ImpactSynth's `combine: Concat`, `reduction: Concat` and an `InferenceStack` mean, which is
   also what Edge needs) are not the default run. Until Valentin decides how a joined method gets its authors'
   copies (open question below), write them as augmentations when the authors make them optional, and compare with
   `--candidate-args "--tta N"` against the authors' copies; when the authors' default run has them, say in the
   report that the app's default differs. Copy 0 is the identity, the others distinct mirrors.
9. **The other configs**, each with the app's group names (`Volume_0`, `Reference_0`, `Mask_0`):
   - `Evaluation.yml`: segmentation `Dice` (or `DiceSaveMap`) per label; synthesis `MAE`, `PSNR`, `SSIM` in
     `Mask_0`, with `dynamic_range` set for an MR (left `None`, it falls back to the CT range). konfai-apps gives a
     mask of ones when none is given. `app.json`'s `"inputs_evaluations"` maps each Evaluation.yml to its inputs: copy
     a port's.
   - `Uncertainty.yml` when there are several folds or test-time copies. On 2D images KonfAI's `InferenceStack`
     fails today (KonfAI's missing pieces): uncertainty is n/a there.
   - `Config.yml`: the authors' training as step 1 wrote it down, groups as `Volume_0` and `Reference_0` (the label
     group is `Reference_0`, as in Evaluation.yml), so `konfai-apps fine-tune` continues from the converted weights.
     - nnU-Net: CE on the head's conv plus Dice on its softmax (the head needs a `Softmax`), SGD Nesterov 0.99, weight
       decay 3e-5, `PolyLRScheduler` 1e-2 exponent 0.9, its patch and batch, augmentations left out.
     - Heads: an auxiliary head used in training only (PSPNet's) is dropped, said. BCE plus soft Dice: an output
       `[0, z]` with CE is BCE-with-logits; `Softmax` then Dice on labels `[1]` is soft Dice on the sigmoid (on a
       `[t, p]` output, labels `[1]` read `p`).
     - Augmentations as far as KonfAI has them: KonfAI draws each independently, where torchvision picks one;
       KonfAI's `Brightness` is additive in image units, not ColorJitter's factor.
     - A constant learning rate is `ConstantLR` (`Constant` resolves to a criterion scheduler and crashes); a
       custom criterion is `model:<Class>`.
     - Targets the corpus cannot make (StarDist's distances, instance flows): train the heads it can and say which.
       When none can be (Cellpose and InstanSeg need instance labels; the corpus truth is binary), no Config.yml and
       `app.json` `"no_fine_tune": "<why>"`: check-app says n/a with that reason. Unpublished training: a plain
       fine-tuning Config.yml, said in the docstring and `app.json`.
     - A network trained on generated images (SynthSR's BrainGenerator) fine-tunes on real pairs: say what cannot
       be reproduced. Say whether the authors' batch fits 10 GB (VM-UNet's batch 32 does not); a tuned app keeps
       the optimiser state (SynthSR: 159 MB for 53).
   - `app.json`: as `wrap-method` step 5, the reference's `terminology`, inputs and outputs with their
     `volume_type` (drop an input the method never reads), `"inputs_evaluations"`, `"models"`, `"tta"`,
     `"mc_dropout": false`, the SPDX licence, `icon.png` (the wrapped app's; otherwise any 128 x 128 PNG: check-app
     does not read it yet), and a description that says what runs, at which pin, what is left out, and the numbers of
     step 11. Correct what the wrapped app's description gets wrong (SynthSR is not "bias field corrected";
     TotalSegmentator's crop margin is 20 mm, not 10 or 20 voxels).
10. **When a stage differs, find it stage by stage**, with three recipes:
    - (a) a copy of the app whose network's first module is `Identity` and whose output is an `OutputLayerDataset`
      writing the network's input: compare it with the authors' preprocessed array;
    - (b) an `OutputLayerDataset` writing the label map on the network's grid, before the way back: compare it with
      the authors' map at that point;
    - (c) the reference with stages switched off or changed to the port's (TotalSegmentator without its crop, with
      KonfAI's window placement): `compare` the port against that variant, and the variant against the reference.
      The first gap left is the port's own, the second what the port leaves out costs (lung_vessels: 0.0017 % apart
      from the uncropped package, all its gap the crop). No bench option runs it yet: a script calling the authors'
      function (`.konfai-app-pilot/nnunet/work/ts_variant.py`), its outputs given to `--reference-from`.
11. **Run it** on the largest case (`konfai-apps infer <App> -i image.nii.gz -o out --gpu 0`: it must fit 10 GB),
    **prove it** with both benches until both say OK or every failure is named, write `REPORT.md` in the app folder
    (below), then **join** (`verify-method`).

## B. Registration through IMPACT-Reg

A registration app is a `Prediction.yml` whose model is an IMPACT-Reg engine
(`impact_reg_konfai.models.convexadam:RegistrationNet`, `elastix`, `fireants`), every hyperparameter a key
(`fidopt-registration/ConvexAdam_MIND`, `Elastix_BSpline`, `FireANTs_Greedy`). The authors' settings are the
defaults; a setting tuned for a family is a variant, never the main line. An engine IMPACT-Reg lacks is added to
IMPACT-Reg or ITK-IMPACT, on a branch, with Valentin; an IMPACT app that misses parity gets ITK-IMPACT fixed, never
swapped for the authors' code. Prove it with `fidopt check` (the field's convention), `fidopt compare --repeat`
against the adapter (optimisers rarely repeat themselves) and `fidopt check-app`.

## C. A parameter-free model

The algorithm written in torch as a `network.Network` without parameters, from the authors' source at the pinned
version, step by step in the authors' order (rounding, bin edges, index rules, boundary handling: Otsu's port is 0
pixels apart from scikit-image because it copies NumPy's bin edges).
- **Skeleton**: an `add_module` graph whose last module is named as the output (`Synthetic`, `Segmentation`);
  `full_precision_outputs = True` (as every port, A.6); `in_channels` a key (the export takes its example input from
  it); `downsampling_factor()` returning `None`; inputs the method never reads dropped; settings keys of the model.
- **The window**: an algorithm that reads a statistic of the whole image needs one window holding the case.
  `patch_size: [0, ...]` does that but does not compile; a fixed window larger than any case, padded with a sentinel
  `pad_value` the network leaves out, works when the algorithm can ignore padding (Otsu: one 2048 x 2048 window,
  exact up to that size, said in `app.json`); a reflection at the image's edge cannot be recovered that way.
- **Export** (the compiler uses the dynamo exporter): `t.max()` rather than `t.amax()` for a full reduction; no
  `torch.where` on booleans (ONNX Runtime has no boolean Where: `&`, `|`); float64 inside the graph works in ORT for
  Pad, Min, Where on floats, ScatterElements, CumSum, ArgMax; Python loops unroll, so batch offsets as a channel
  dimension and keep the graph to hundreds of nodes (both NLM ports, unrolled to thousands, never finished
  exporting). Export and run the graph in ONNX Runtime on one case before the benches.
- `Config.yml` and `Uncertainty.yml` do not apply; everything else does. Hold it to the authors' code with
  `fidopt compare --repeat`.

## KonfAI's missing pieces

Met by the ports; each is a KonfAI or KonfAI Edge pull request for Valentin to decide. A port that needs one keeps a
stage in `model.py` (or leaves the step out), says so, and is finished when the piece lands. "Cost" is what leaving
the piece out (or the built-in in its place) measured.

| piece | for | today, and its cost |
|---|---|---|
| crop to another group's labels with a margin in mm, behind a nested app | TotalSegmentator sub-tasks | crop left out: the dominant gap (cyst Dice 0.79-0.92 by context; lung_vessels all its gap) |
| `Patch` placement `spread` (nnU-Net's evenly spread steps) | every nnU-Net port | KonfAI's stride: a cyst's Dice 0.87 for 0.98, an airway wall 0.968 |
| `Resample` grid rules: scipy zoom (corners, `round(n s/s')`), nnU-Net's (`round(n s/s')`, B-spline 3, order 0 along an anisotropic z), MONAI (voxel 0, `round((n-1)s/s'+1)`), `ceil` | TotalSegmentator, nnU-Net, MONAI bundles, SynthSR | custom stage, no Edge (three nnU-Net ports blocked); nnU-Net's resampling left out costs about 0.02 Dice (liver_vessels) |
| nearest neighbour rounding a half to even (torch `grid_sample`) | MONAI bundles | ITK rounds up: 0.54 % apart (wholeBody lowres) |
| `Resample` antialiasing (torchvision's triangle filter, skimage's Gaussian `(s-1)/2` with zero edges), a separate inverse interpolation, B-spline | LWNet, FCBFormer, most 2D pipelines | custom stage; the built-in is 0.3 % (LWNet) to 1.1 % apart, one Dice 0.79 (FCBFormer) |
| centre crop to the shorter side, then resize | TXV | custom stage |
| per-slice body-box crop, resized to a fixed grid, with its inverse | lungmask | Python stage in the network |
| connected-component postprocessing; label fusion of two models | lungmask, SynthSeg, StarDist | Python stage |
| instance postprocessing with data-dependent shapes (clustering, flow dynamics, NMS) | InstanSeg, Cellpose, StarDist | module or Python stage, no Edge |
| `Mask` in `final_transforms` (not over a nested model's group) | nnsyn | blocks Edge |
| `Canonical` to the nearest axes without resampling, and to other targets than RAS | SynthSR, FreeSurfer-family tools, lungmask | custom stage; LPS = `Canonical` + `Flip` 1, 2 |
| least-squares scaling onto a group (beside `HistogramMatching`) | SynthSR | custom stage |
| `Standardize` over non-zero voxels | MONAI bundles | custom stage |
| Gaussian smoothing in mm (ITK's recursive Gaussian, halo locality) | Gaussian_Blur, ANTs' Rician model | custom stage |
| a whole-case window the compiler exports with dynamic shape; whole-volume networks without `patch_size`; a compilable 2D `[1, 0, 0]` window | SynthSR, SynthSeg, StarDist, both NLMs, lungmask | not compilable |
| `InferenceStack` on 2D images (SimpleITK vector length 3 for 2) | LWNet and every 2D app with copies | uncertainty fails |
| safetensors weights (#282), `--check` (#284), a warning on a `Resample` interpolation inverted onto labels, a refusal of the `Constant` scheduler | every app | `.pt`; no check |
| KonfAI Edge runs an app without checkpoints; writes `InferenceStack.mha` only under `-uncertainty` | Otsu and every weightless app; apps with copies | refused; extra file |
| KonfAI Edge: the compiler emits the output's `accumulation_dtype` | DFCAN and any float output | fp16 against fp32: 1.6e-3 apart |
| KonfAI Edge: CTFM_WholeBody on ULS23Lesions 001166_01_01_033_lesion_01 keeps 288 of KonfAI's 1455 liver voxels | CTFM | unexplained |

## The benches

Both run each method through the method contract or konfai-apps, as people run it, take the app from the local
folder `FIDOPT_APPS` (nothing is published to check it) and run on the remote machine, in
`/home/vorps/fidopt-agents/<slug>/` (never its `/tmp`: a tmpfs with a per-user quota shared with the campaign, same
uid; `df` does not show it, filling it failed two campaign jobs), on the CPU while the campaign holds the GPU. The
environment: `FIDOPT_KONFAI_PYTHON` (the konfai_app venv's Python by default; put the branch KonfAI first on
`PYTHONPATH` to run a port that needs it: check-app's KonfAI line says which KonfAI ran), `FIDOPT_PORTABLE_PYTHON` (a
Python whose KonfAI has `konfai.portable`, with `onnx` and `onnxscript`: the shared `tools/portable-python`, which
sets its own PYTHONPATH; the compile appends the caller's after it, so an app's own requirements import),
`konfai-edge-apps` (`tools/bin/`, `ORT_DYLIB_PATH` naming ONNX Runtime's library), `FIDOPT_EDGE_MEMORY_BUDGET` (`8G`;
Edge's default is 4 GiB).

**References** (what step A.2 runs):
- A pinned environment too big for the disk is layered: `python -m venv --without-pip` from the konfai_app venv's
  base Python at `$HOME/.cache/baselines-konfai/<name>-<version>/venv`, a `.pth` naming the konfai_app venv's
  site-packages, the authors' package `pip install --no-deps --target` its site-packages (TotalSegmentator 2.18 and
  nnunetv2: 220 MB instead of 4 GB), a `bin/<cli>` stub if the app calls one, then `touch venv/.ready`:
  `pinned_environment` then skips its build. REPORT.md says which versions it runs on (nnsyn's ran torch 2.15 with
  the authors' forks, not their 2.7.1 pin). One reference at a time: keep its outputs (`compare --reference-only
  --keep`), delete its environment and `~/.local/share/uv`, then the next.
- MONAI bundles on the CPU: the bundle run given an override JSON `{"checkpointloader#map_location": "@device",
  "dataloader#num_workers": 0}` (`.konfai-app-pilot/monai/work/reference-adapters/`). Python 3.14
  starts workers by forkserver: a script calling nnU-Net needs an `if __name__ == "__main__"` guard.
- PYTHONPATH leaks into a reference's pinned environment (the wrapped model.py passes `os.environ`): never put a
  port's extra site (or the portable site) on it for a reference run (protobuf broke SynthSR's TensorFlow, InstanSeg's
  reference crashed).
- Memory: a reference may need far more than a port (TotalSegmentator's RSS 10-30 GB, SynthSeg 7-10 GB): no 6G
  `MemoryMax` on a reference run; run it alone, or the candidate alone, and give each's peak RAM. A large nnU-Net's
  one-epoch fine-tune does not fit a CPU scope either: `check-app --no-fine-tune` on the CPU, the fine-tune line on
  the GPU later.
- Disk: konfai-apps `--tmp-dir` copies the whole app with its weights (400 MB a run); KonfAI decompresses inputs into
  `$HOME/.cache/konfai/decompressed/arch-<pid>` (165 MB a process), not TMPDIR. A shared reference venv may be
  rebuilt by the campaign mid-run: copy it, or pin it.

**`fidopt compare REFERENCE CANDIDATE --on DATASET [CASE ...]`** holds the outputs, as the methods wrote them:

| level | what runs | held to | limit |
|---|---|---|---|
| port | the candidate (`--candidate-args` for konfai-apps' options: `--tta 3`, `--set sigma=0.55`) | the reference; with `--repeat`, twice its own spread if larger | segmentation: 0.1 % of voxels apart and every structure over 1000 voxels at a Dice of 0.98; synthesis: relative L2 1e-3; registration: 99th percentile 0.1 mm |
| streaming (`--streaming`) | the candidate made to stream, then made to hold the case whole | each other | the same values; the report says whether it streamed, or why not |
| Edge (`--edge RUNNER --backend ort`) | the program compiled at the candidate's `--set` settings, run by `konfai-edge-apps` through the same run.sh | the candidate | the port's; a refused compile fails this level only, and names the stages outside `OP_MAP` |

`--keep DIR` keeps every output (`.npz`, a label map in its smallest integer type), `--reference-from DIR` reuses the
reference's (it says when DIR lacks a run and runs it, e.g. `reference_again` under `--repeat`), `--reference-only`
runs the reference alone: iterate a port without rerunning its reference. `--instances` matches the candidate's
instances to the reference's by overlap before counting voxels apart (ids in no set order). Two empty maps are n/a,
and a run where every case is n/a is not OK. Every run's seconds and peak RAM and GPU memory are in the report.

**`fidopt check-app CANDIDATE --on DATASET CASE`** runs every feature on the case and reads what it wrote: app.json,
the configs, the weights, infer, eval, uncertainty, `--ensemble 1`, `--tta`, show, fine-tune one epoch then the tuned
app's inference, and the Edge program compiled and run once (`FIDOPT_EDGE_RUNNER`). `--out` is written after every
line and keeps every command's log in `<out>-logs/`. A command the kernel killed says "killed (memory)". eval needs
one finite score (n/a when the case's truth holds none of the app's structures: choose another case).

Reading `compare`:
- **Voxels apart, nearly all on boundaries, every large structure above 0.98**: arithmetic; the port is faithful.
- **A share over the limit, still on boundaries**: often a resampling the port cannot reproduce yet (KonfAI's
  missing pieces); measure it by recipe (c) and name it. A thresholded thin structure (vessels) moves with any
  change of its input: LWNet's reference moves 0.21 % for one grey level, twice the limit; a 1000-2000-voxel
  nnU-Net structure moves with its context (a cyst's Dice 0.79-0.92 by crop). Report that sensitivity (rerun the
  reference on its input changed by one quantum); whether the limit should follow it is Valentin's call.
- **Voxels apart inside structures, or a large structure's Dice down**: a stage differs: A.10.
- **A float output 1e-4 apart, Edge closer to the reference than the port**: `full_precision_outputs` missing (A.6).
- **Streamed and whole apart**: a KonfAI bug, reported with the case. **The whole run out of memory and the streamed
  run present**: streaming doing its job.
- **Edge apart beyond the limit**: `DIVERGENCES.md` first; otherwise a KonfAI Edge bug, reported with the case.
  `autocast: true` runs float32 in the program.
- **An Edge refusal names the first stage the compiler meets**, not always the real blocker (Cellpose's "free axis"
  hides its data-dependent shapes): export the network alone to tell them apart.

What the benches cannot do yet (do it by hand, say so in REPORT.md): run a reference variant for recipe (c)
(`--reference-variant`); measure a reference's sensitivity (`--jitter`: one quantum on the input, the limit following
it); say "one window, nothing to stream" rather than "streamed", and whether the input or the output is held whole by
a `final_transforms` or WHOLE_VOLUME stage; a check-app line "the network exports alone"; read `icon.png`; cap each
run's memory so a reference killed by the OOM killer fails one case, not the bench.

## Open questions for Valentin

- How a joined method gets its authors' test-time copies: a method.json field passing konfai-apps options, or
  konfai-apps defaulting to `app.json`'s `"tta"`, or the copies inside the network behind a key (SynthSR's flip:
  the default kept and exported, `--tta` and uncertainty then n/a).
- Whether `compare`'s limits follow a reference's measured sensitivity (thin thresholded structures, context-
  dependent nnU-Net structures).
- NumPy or Python modules inside a port's network (lungmask's per-slice crop, StarDist's NMS, Cellpose's dynamics):
  accepted at the cost of Edge, or each one a KonfAI stage and Edge op first?
- lungmask: its first postprocessing runs on the 256 x 256 stack before the way back; the port does it on the image's
  grid (2-16 voxels apart of 30 M). Exact, or as is?
- When a port is OK on every level it can reach, does it replace its wrapped app on Hugging Face and in method.json,
  and what happens to the campaign rows of the wrapped app (MONAI lowres's rows ran the 1.5 mm model and are
  quarantined)?
- Licences: weights without a licence (VM-UNet) or trained on non-commercial data (ISIC 2018, Kvasir-SEG, StarDist's
  data): joined, or "shown apart" (`verify-method`)?
- Each row of "KonfAI's missing pieces".

## Report

`REPORT.md` in the app folder (not published: the app's description carries its summary), and to Valentin: the form
and why, the cases (and why they hold structures), at each level the voxels apart (on boundaries, worst large
structure) or the image and field distances, the reference's own spread and sensitivity, the peak RAM and GPU memory
against the reference's, whether each case streamed, `check-app`'s lines, what the port leaves out and what recipe
(c) measured it costs, the missing KonfAI pieces it waits on, the reference's environment and versions, the weights'
and training data's licences, and what the wrapped app's description gets wrong.

Never change the contract, the benches' limits, the compiler's admitted stages or the reference to make a port pass,
and never commit, publish or push without Valentin's word.
