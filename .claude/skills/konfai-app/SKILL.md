---
name: konfai-app
description: Turn any method that is not KonfAI into a whole KonfAI app - every feature konfai-apps offers (inference that streams any case on any GPU, ensembles, test-time copies, evaluation, uncertainty, fine-tuning, --set, Slicer and the server, a KonfAI Edge program for native and in-browser runs) - by porting it into KonfAI's own terms, and prove it with fidopt compare (the outputs against the authors' tool) and fidopt check-app (every feature on a real case). Use when adding a method, porting or re-porting one, replacing a wrapped app (ExternalNet), making an app run out of core or in the browser, or when a wrapped app runs out of GPU memory.
---

# Make a method a whole KonfAI app

A method joins fidopt as a KonfAI app. An app that hands the case to the authors' code (`ExternalNet`, the
`wrap-method` skill) runs, but it is KonfAI in name only: their sliding window, their resampling, the whole case on
their terms. It does not stream (MONAI's wholeBody bundle inverts a 105-channel output on the GPU and fails half the
CTs of a 10 GB card), it cannot be compiled (`konfai.portable.compile_prediction` refuses a model that runs Python on
the case: on 2026-10-28 every fidopt app but CTFM_WholeBody was refused), it cannot be fine-tuned, and no `--set`
reaches inside it. This skill makes the method a KonfAI app with everything that implies, and proves it.

The pilot of 2026-10-28 (LWNet, TotalSegmentator kidney_cysts, SynthSR, four classical filters; reports and bench
JSONs in `.konfai-app-pilot/`) is where most of the rules below come from. Read the report of the pilot method
closest to yours before starting.

## What a whole app is

| feature | what makes it | proved by |
|---|---|---|
| inference, the authors' result | the network a KonfAI module, its weights converted, every stage before and after it a KonfAI transform, the authors' defaults as the config's defaults | `fidopt compare` (port level) |
| any case on any GPU | KonfAI streams the windows: no stage holds the whole case | `fidopt compare --streaming`; peak GPU memory under 10 GB on the largest case |
| ensemble | each fold a checkpoint, `app.json` `"models"`, combined as the authors combine them | `fidopt check-app` (`--ensemble 1`), `compare` at the defaults |
| test-time copies | the authors' copies, as below ("Test-time copies") | `check-app` (`--tta`), `compare --candidate-args "--tta N"` |
| evaluation | `Evaluation.yml` (templates below), `app.json` `"inputs_evaluations"` | `check-app` (`eval`, finite scores against the case's truth) |
| uncertainty | `Uncertainty.yml` on the inference stack (`Variance`, `SegmentationDisagreement`), whenever the app stacks copies | `check-app` (`infer -uncertainty`, then `uncertainty`) |
| fine-tuning | `Config.yml`: the authors' training as far as KonfAI can hold it (below) | `check-app` (`fine-tune` one epoch, then the tuned app's inference) |
| settings | every hyperparameter a config key, `Annotated` with one line, the authors' value as default | `check-app` (`konfai-apps show`) |
| Slicer, the server, MCP | `app.json`: inputs and outputs with their `volume_type`, a segmentation's `terminology` (ids, names, colours), `display_name`, `short_description`, `description`, `license`, `task`, `icon.png` | `check-app` (`app.json`, every written label named) |
| KonfAI Edge | every stage in the compiler's `OP_MAP`, the model exportable to ONNX, a fixed window | `check-app` (compiles and runs once), `compare --edge` (same result) |
| weights | published weights fetched by URL and SHA-256 in `convert.py`, converted once, shipped as `.safetensors` once KonfAI #282 is merged (`.pt` until then: check-app says n/a) | `check-app` (`weights`) |

## Choose the form

Ask these questions in order; the first that answers decides.

1. **Does a trained network do the work, whatever its framework** (PyTorch, Keras/TensorFlow with an `.h5`, a JAX
   checkpoint; a U-Net, a SegResNet, nnU-Net folds, a GAN generator, a registration network)? **Port it**, section A.
   A Keras network is a port, not a wrapped tool: its weights file is read without TensorFlow (A.4).
2. **Is it a cascade, a method that runs another model first** (TotalSegmentator's sub-tasks crop the CT around the
   organs its 6 mm `total` model finds; a detector then a segmenter)? Port each model; the first one is a nested app
   (`KonfAIInference` in the second's Prediction.yml) and the step between them a KonfAI stage. KonfAI has no stage
   yet that crops to the box of another group's labels with a margin in mm (KonfAI PR): until it has, port the
   second model alone, say in `app.json` what is left out, and measure what it costs (A.9 recipe c): `compare` will
   fail on the structures the context changes.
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
5. **None of these** (no source, an algorithm that cannot be written in tensors: a graph cut, a watershed in C):
   `wrap-method`, as a stopgap. `check-app` says which features it lacks; report them with what would close them.

Whatever the form, **keep every setting a method.json variant sets reachable under the same name**: a variant's
`"set": ["sigma=0.55"]` reaches a model key only; a setting that moves into a stage needs its dotted path
(`Predictor.Dataset.groups_src.Volume_0.groups_dest.Volume.transforms.model:Gaussian.sigma=0.55`), and the variant's
`set` changes with the app.

What already exists, read before writing anything:
- **Ports:** `fidopt-segmentation/CTFM_WholeBody` (compiles), `VBoussot/TotalSegmentator-KonfAI` and
  `MRSegmentator-KonfAI` (`~/Documents/hf_bundles`: nnU-Net checkpoints converted by `build.py`, ensembles,
  `Evaluation.yml`, `Uncertainty.yml`; their `model.py` is the pattern for an nnU-Net network), `VBoussot/ImpactSynth`
  (every feature, fine-tuning and test-time copies included: the model of a complete app), and the pilot's ports:
  `LWNet_Port`, `TotalSegmentator_kidney_cysts_Port`, `Otsu_Nuclei_Port` (fidopt-segmentation), `SynthSR_Port`,
  `Gaussian_Blur_Port`, `ANTs_Denoise_Port`, `DIPY_NLMeans_Port` (fidopt-synthesis).
- **KonfAI's model catalog** (`konfai/models/yaml/`, docs `reference/components/models.md`): declarative graphs with
  their validation level. `PlainConvUNet.yml` has 4 stages; nnU-Net models have 5 to 7: use the TotalSegmentator-
  KonfAI `model.py` pattern (UNetBlock recursion, strides per stage) for them.
- **The weight bridge:** `konfai.utils.pretrained.transfer_weights_by_execution_order` and `Model.pretrained_from`.
- **The compiler** (`konfai/portable.py`, docs `usage/portable.md`; branch `fix/portable-weightless-apps` and the
  `feat/portable-*` stack): `OP_MAP` lists the stages a program holds. **KonfAI Edge** (fideye `konfai-edge/`,
  worktree `~/Documents/fideye-fidopt`, branch `krs/fidopt`; `DIVERGENCES.md`): `konfai-edge-apps infer` takes
  konfai-apps' arguments on an app folder carrying `prediction.json`.
- **MONAI's window placement** (`feat/monai-windows`), the **config check** (`konfai <WORKFLOW> --check`, #284),
  **safetensors weights** (#282): branches until merged.

## A. Port a network

1. **Read the authors' inference, all of it**, at the pinned version: their config (a MONAI bundle's
   `inference.json`, nnU-Net's `plans.json` and `dataset.json`, a package's `predict`, the TotalSegmentator task's
   entry and what `python_api` overrides), not their README. Write in `model.py`'s docstring the table every port
   carries, one line per stage, the authors' stage, then the KonfAI stage, with what each does exactly:
   - **how they read the file.** Their reader is part of the method: SynthSR takes its grid from nibabel's affine,
     the float32 sform ITK writes (a 1 mm oblique scan reads 1 ± 3e-8, so `ceil(n f)` adds a voxel on some axes);
     a port built from KonfAI's float64 geometry was 37 % off. Rebuild the header as their reader sees it (write a
     one-voxel NIfTI with SimpleITK, read `srow_*`);
   - **orientation**: RAS, LPS, the axis order the network takes (nibabel's (i, j, k), not ITK's (z, y, x)), and
     whether they resample to reorient (`Canonical` does on an oblique case) or permute to the nearest axes
     (FreeSurfer, lab2im's `align_volume_to_ref`: no resampling; KonfAI lacks it);
   - **spacing and the grid rule**: how many voxels and where voxel 0 lands. MONAI: voxel 0's centre kept,
     `round((n - 1) s / s' + 1)`. scipy's `ndimage.zoom` (TotalSegmentator): corners aligned, `round(n s / s')`.
     KonfAI's `Resample`: extents aligned, `floor(n s / s')`. The interpolation each way (PIL and torchvision shrink
     with antialiasing, skimage enlarges with a B-spline), what is read past the image;
   - **intensities**: clip bounds, statistics over what (whole volume, non-zero voxels, a foreground mask, the
     plans' dataset-wide values), casts that truncate (TotalSegmentator casts to int), scaling;
   - **crops and fields of view**: a foreground crop, a body mask, a cascade's crop (question 2), a field-of-view
     detection (LWNet's `get_fov`);
   - **the window**: size, overlap, **placement** (MONAI ends the last window inside the volume; nnU-Net spreads its
     steps evenly, `compute_steps_for_sliding_window`, and that alone moved a cyst's Dice from 0.87 to 0.98),
     padding, blending (constant, Gaussian, its sigma and floor), precision (fp16 under autocast or not);
   - **test-time copies and folds**: which copies by default (nnU-Net's mirroring; `NoMirroring` trainers and
     TotalSegmentator's `tta=False` have none), the folds, averaged as softmax or logits;
   - **the output**: argmax, the way back to the image's grid (labels by nearest neighbour after the argmax, or
     probabilities resampled before it), label merges and deletions (auxiliary classes), connected-component
     filters, label ids and names; a synthesis's scaling;
   - **training**, for `Config.yml`: loss, patch, batch, optimiser, learning rate and schedule, augmentations, and
     what the training data was (real pairs, or images generated on the fly).
2. **Have the reference running** before writing the port, on two or three cases of a dataset it belongs to, the
   largest it handles among them: the published wrapped app (fidopt runs it from Hugging Face without
   FIDOPT_APPS) or the private adapter (`~/Documents/fidopt-local/methods/<name>/`). A pinned environment too big
   for the machine can be layered instead: a venv whose `.pth` points at the konfai_app venv's site-packages, the
   authors' package installed `--no-deps` (TotalSegmentator 2.18 and nnunetv2: 220 MB instead of 4 GB); say which
   packages it runs on. Python 3.14 starts workers by forkserver: a script calling nnU-Net needs an
   `if __name__ == "__main__"` guard. Run the reference twice (`compare --repeat`): multithreaded tools often do not
   repeat themselves (ITK's adaptive NLM, DIPY's NLM, greedy).
3. **The network**: the catalog graph weight-exact for the authors' architecture first; otherwise a
   `network.Network` in `model.py` that builds the authors' module under one name, or rebuilds it (a Keras network
   in torch, modules named like the Keras layers). The authors' architecture code may be copied verbatim into
   `model.py` when its licence allows it, with its notice. Never a module that reads the case's attributes.
4. **The weights**: `convert.py` beside `model.py`, run once: the published weights fetched by URL and checked by
   SHA-256, loaded into the KonfAI graph (by key under the network's name, or by
   `transfer_weights_by_execution_order`), and both networks run on one random input, their logits compared (1e-3 of
   the largest magnitude at most; a faithful conversion gives 0 to 1e-5). A **Keras** `.h5` is read with h5py, no
   TensorFlow: a conv kernel `(k, k, k, in, out)` becomes `permute(4, 3, 0, 1, 2)`; BatchNormalization's
   `gamma, beta, moving_mean, moving_variance` become `weight, bias, running_mean, running_var`, with Keras's eps
   (1e-3, not torch's 1e-5); mind channels-last against channels-first and `'same'` padding; `convert.py --keras
   PYTHON SRC` runs the authors' network in their own environment for the logit check. One file per fold;
   `app.json` `"models"` names them; the docstring says where the weights come from, at which hash, under which
   licence.
5. **Every stage a built-in** of the compiler's `OP_MAP` (`Canonical`, `Permute`, `Flip`, `Resample`, `Clip`,
   `Standardize`, `Normalize`, `Padding`, `TensorCast`, `Softmax`, `Argmax`, `SelectLabel`, `Mask`...). Rules learned
   the hard way:
   - **A `Resample` inverted onto a label map takes no `interpolation`.** Unset, it follows the dtype (linear for
     the image, nearest for an integer map); stated, it is used for the inverse too, and a linear inverse blends
     labels into others (kidney_cysts' spurious left cysts).
   - A stage used twice in one chain is keyed `TensorCast#2` on the current branch (the published bundles' `/0` is
     refused).
   - An intensity step can sit inside the network as a module (CTFM's `ScaleIntensityRange`): it exports with it.
   - When the authors' stage has no built-in (the grid rules above, antialiasing, a nearest-axes reorientation, a
     least-squares scaling onto the input, a normalisation over non-zero voxels, a Gaussian in mm), a stage in
     `model.py` runs and streams but the compiler refuses it: the app has no Edge program until the option joins
     the built-in in KonfAI (with its program op and Edge op, a KonfAI PR: ask Valentin). Say so in `app.json` and
     list it in the report. The table "KonfAI's missing pieces" below holds the ones met so far.
6. **The windows and the output**: `Patch` (`patch_size`, `overlap`, `pad_value`), the output's `patch_combine`,
   `min_weight`, `reduction`, `autocast` as the authors do. A label map is reduced as labels (`reduction: Vote` after
   `Argmax`). **Streaming**: KonfAI streams a case when its windows sweep along the first axis, the one it writes
   slabs along; a window nearly as long as that axis, or a network whose axis order puts another axis first, is held
   whole (`compare --streaming` says why). A 2D image of one window has nothing to stream: whole and streamed must
   still agree. **A network that takes the whole volume** (padding to a multiple of 2^levels inside itself) declares
   no `patch_size`, and the compiler refuses that today (KonfAI's missing pieces).
7. **Test-time copies.** konfai-apps runs none unless asked (`--tta 0`), and a method run through fidopt cannot ask
   (method.json has `"set"`, not konfai-apps' options): copies written as KonfAI augmentations of the prediction
   (`app.json` `"tta"`, ImpactSynth's `combine: Concat`, `reduction: Concat` and an `InferenceStack` mean, which is
   also what Edge needs) are not the default run. Until Valentin decides how a joined method gets its authors'
   copies (open question below), write them as augmentations when the authors make them optional, and compare with
   `--candidate-args "--tta N"` against the authors' copies; when the authors' default run has them, say in the
   report that the app's default differs. Copy 0 is the identity, the others distinct mirrors.
8. **The other configs**, each with the app's group names (`Volume_0`, `Reference_0`, `Mask_0`):
   - `Evaluation.yml`: segmentation `Dice` (or `DiceSaveMap`) per label; synthesis `MAE`, `PSNR`, `SSIM` in
     `Mask_0`, with `dynamic_range` set for an MR (left `None`, it falls back to the CT range). konfai-apps gives a
     mask of ones when none is given. The pilot's ports hold templates.
   - `Uncertainty.yml` when there are several folds or test-time copies. On 2D images KonfAI's `InferenceStack`
     fails today (KonfAI's missing pieces): uncertainty is n/a there.
   - `Config.yml`: the authors' training as step 1 wrote it down, groups as `Volume_0` and `Reference_0`, so
     `konfai-apps fine-tune` continues from the converted weights. nnU-Net: CE on the head's conv plus Dice on its
     softmax (the head needs a `Softmax`), SGD Nesterov 0.99, weight decay 3e-5, `PolyLRScheduler` 1e-2 exponent 0.9,
     its patch and batch; augmentations as far as KonfAI has them (KonfAI draws each independently, where torchvision
     picks one; KonfAI's `Brightness` is additive in image units, not ColorJitter's factor). A constant learning rate
     is `ConstantLR` (`Constant` resolves to a criterion scheduler and crashes). A network trained on generated
     images (SynthSR's BrainGenerator) fine-tunes on real pairs: say what cannot be reproduced.
   - `app.json`: as `wrap-method` step 5, the reference's `terminology`, inputs and outputs with their
     `volume_type` (drop an input the method never reads), `"inputs_evaluations"`, `"models"`, `"tta"`,
     `"mc_dropout": false`, the SPDX licence, `icon.png`, and a description that says what runs, at which pin, what
     is left out, and the numbers of step 10. Correct what the wrapped app's description gets wrong.
9. **When a stage differs, find it stage by stage**, with three recipes:
   - (a) a copy of the app whose network's first module is `Identity` and whose output is an `OutputLayerDataset`
     writing the network's input: compare it with the authors' preprocessed array;
   - (b) an `OutputLayerDataset` writing the label map on the network's grid, before the way back: compare it with
     the authors' map at that point;
   - (c) the authors' own function with one stage switched off (TotalSegmentator without its crop): what a stage the
     port leaves out costs. The report states it.
10. **Run it** on the largest case (`konfai-apps infer <App> -i image.nii.gz -o out --gpu 0`: it must fit 10 GB),
    **prove it** with both benches until both say OK or every failure is named, then **join** (`verify-method`).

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
  `full_precision_outputs = True` (otherwise a float output accumulates in float16); `in_channels` a key (the export
  takes its example input from it); inputs the method never reads dropped; settings keys of the model.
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

Met by the pilot; each is a KonfAI or KonfAI Edge pull request for Valentin to decide. A port that needs one keeps a
stage in `model.py` (or leaves the step out), says so, and is finished when the piece lands.

| piece | for | today |
|---|---|---|
| `Resample` grid rules: scipy zoom (corners, `round(n s/s')`), MONAI (voxel 0, `round((n-1)s/s'+1)`), `ceil` | nnU-Net/TotalSegmentator, MONAI bundles, SynthSR | custom stage, no Edge |
| `Resample` antialiasing, a separate inverse interpolation, B-spline | LWNet and most 2D pipelines | linear both ways, 0.3 % apart |
| `Patch` placement `spread` (nnU-Net's evenly spread steps) | every nnU-Net port | KonfAI's stride, a cyst's Dice 0.87 instead of 0.98 |
| crop to another group's labels with a margin in mm, behind a nested app | TotalSegmentator sub-tasks | crop left out |
| `Canonical` to the nearest axes without resampling | SynthSR, FreeSurfer-family tools | custom stage |
| least-squares scaling onto a group (beside `HistogramMatching`) | SynthSR | custom stage |
| `Standardize` over non-zero voxels | MONAI bundles | custom stage |
| Gaussian smoothing in mm (ITK's recursive Gaussian, halo locality) | Gaussian_Blur, ANTs' Rician model | custom stage |
| a whole-case window the compiler exports with dynamic shape; whole-volume networks without `patch_size` | SynthSR, both NLMs | not compilable |
| `InferenceStack` on 2D images | LWNet and every 2D app with copies | uncertainty fails |
| safetensors weights (#282), `--check` (#284) | every app | `.pt`; no check |
| KonfAI Edge runs an app without checkpoints; writes `InferenceStack.mha` only under `-uncertainty` | Otsu and every weightless app; apps with copies | refused; extra file |
| KonfAI Edge: CTFM_WholeBody on ULS23Lesions 001166_01_01_033_lesion_01 keeps 288 of KonfAI's 1455 liver voxels | CTFM | unexplained |

## The benches

Both run each method through the method contract or konfai-apps, as people run it, take the app from the local
folder `FIDOPT_APPS` (nothing is published to check it) and run on the remote machine, in
`/home/vorps/fidopt-agents/<slug>/` (never its `/tmp`, a quota shared with the campaign), on the CPU while the
campaign holds the GPU. The environment: `FIDOPT_KONFAI_PYTHON` (the konfai_app venv's Python by default; put the
branch KonfAI first on `PYTHONPATH` to run a port that needs it: check-app's first line says which KonfAI ran),
`FIDOPT_PORTABLE_PYTHON` (a Python whose KonfAI has `konfai.portable`, with `onnx` and `onnxscript`: the shared
`tools/portable-python`, which sets its own PYTHONPATH; never put its site on the reference's), `konfai-edge-apps`
(`tools/bin/`, `ORT_DYLIB_PATH` naming ONNX Runtime's library), `FIDOPT_EDGE_MEMORY_BUDGET` (`8G`; Edge's default is
4 GiB).

**`fidopt compare REFERENCE CANDIDATE --on DATASET [CASE ...]`** holds the outputs, as the methods wrote them:

| level | what runs | held to | limit |
|---|---|---|---|
| port | the candidate (`--candidate-args` for konfai-apps' options: `--tta 3`, `--set sigma=0.55`) | the reference; with `--repeat`, twice its own spread if larger | segmentation: 0.1 % of voxels apart and every structure over 1000 voxels at a Dice of 0.98; synthesis: relative L2 1e-3; registration: 99th percentile 0.1 mm |
| streaming (`--streaming`) | the candidate made to stream, then made to hold the case whole | each other | the same values; the report says whether it streamed, or why not |
| Edge (`--edge RUNNER --backend ort`) | the program compiled at the candidate's `--set` settings, run by `konfai-edge-apps` through the same run.sh | the candidate | the port's; a refused compile fails this level only |

`--keep DIR` keeps every output, `--reference-from DIR` reuses the reference's: iterate a port without rerunning its
reference. Every run's seconds and peak RAM and GPU memory are in the report.

**`fidopt check-app CANDIDATE --on DATASET CASE`** runs every feature on the case and reads what it wrote: app.json,
the configs, the weights, infer, eval, uncertainty, `--ensemble 1`, `--tta`, show, fine-tune one epoch then the tuned
app's inference, and the Edge program compiled and run once (`FIDOPT_EDGE_RUNNER`). `--out` keeps every command's log
in `<out>-logs/`.

Reading `compare`:
- **Voxels apart, nearly all on boundaries, every large structure above 0.98**: arithmetic; the port is faithful.
- **A share over the limit, still on boundaries**: often a resampling the port cannot reproduce yet (KonfAI's
  missing pieces); measure it by recipe (c) and name it. A thresholded thin structure (vessels) moves with any
  change of its input: LWNet's reference moves 0.21 % for one grey level, twice the limit. Report that sensitivity
  (rerun the reference on its input changed by one quantum); whether the limit should follow it is Valentin's call.
- **Voxels apart inside structures, or a large structure's Dice down**: a stage differs: A.9.
- **Streamed and whole apart**: a KonfAI bug, reported with the case. **The whole run out of memory and the streamed
  run present**: streaming doing its job.
- **Edge apart beyond the limit**: `DIVERGENCES.md` first; otherwise a KonfAI Edge bug, reported with the case.
  `autocast: true` runs float32 in the program.

## Open questions for Valentin

- How a joined method gets its authors' test-time copies: a method.json field passing konfai-apps options, or
  konfai-apps defaulting to `app.json`'s `"tta"`, or the copies inside the network behind a key (SynthSR's flip:
  the default kept and exported, `--tta` and uncertainty then n/a).
- Whether `compare`'s limits follow a reference's measured sensitivity (thin thresholded structures, context-
  dependent nnU-Net structures).
- Each row of "KonfAI's missing pieces".

## Report

To Valentin, and in `app.json`'s description: the form and why, the cases, at each level the voxels apart (on
boundaries, worst large structure) or the image and field distances, the reference's own spread, the peak GPU memory
against the reference's, whether each case streamed, `check-app`'s lines, what the port leaves out and what that
costs, the missing KonfAI pieces it waits on, and what the wrapped app's description gets wrong.

Never change the contract, the benches' limits, the compiler's admitted stages or the reference to make a port pass,
and never commit, publish or push without Valentin's word.
