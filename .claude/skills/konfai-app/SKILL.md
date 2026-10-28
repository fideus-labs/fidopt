---
name: konfai-app
description: Turn any method that is not KonfAI into a whole KonfAI app - every feature konfai-apps offers (inference that streams any case on any GPU, ensembles, test-time copies, evaluation, uncertainty, fine-tuning, --set, Slicer and the server, a KonfAI Edge program for native and in-browser runs) - by porting it into KonfAI's own terms, and prove it with fidopt compare (the outputs against the authors' tool) and fidopt check-app (every feature on a real case). Use when adding a method, porting or re-porting one, replacing a wrapped app (ExternalNet), making an app run out of core or in the browser, or when a wrapped app runs out of GPU memory.
---

# Make a method a whole KonfAI app

A method joins fidopt as a KonfAI app. An app that hands the case to the authors' code (`ExternalNet`, the
`wrap-method` skill) runs, but it is KonfAI in name only: their sliding window, their resampling, the whole case on
their terms. It does not stream (MONAI's wholeBody bundle inverts a 105-channel output on the GPU and fails half the
CTs of a 10 GB card), it cannot be compiled (`konfai.portable.compile_prediction` refuses a model that runs Python on
the case: the triage of 2026-10-28 found every fidopt app but CTFM_WholeBody refused), it cannot be fine-tuned, and no
`--set` reaches inside it. This skill makes the method a KonfAI app with everything that implies, and proves it.

## What a whole app is

| feature | what makes it | proved by |
|---|---|---|
| inference, the authors' result | the network a KonfAI module, its weights converted, every stage before and after it a KonfAI transform, the authors' defaults as the config's defaults | `fidopt compare` (port level) |
| any case on any GPU | KonfAI streams the windows: no stage holds the whole case | `fidopt compare --streaming`; peak GPU memory under 10 GB on the largest case |
| ensemble | each fold a checkpoint, `app.json` `"models"`, combined as the authors combine them (`combine`) | `fidopt check-app` (`--ensemble 1`), `compare` at the defaults |
| test-time copies | the authors' copies (nnU-Net's mirroring) as KonfAI augmentations of the prediction, `app.json` `"tta"` the most it allows | `check-app` (`--tta`), `compare --candidate-args "--tta N"` against the authors' copies |
| evaluation | `Evaluation.yml`: Dice per label (segmentation), MAE, PSNR, SSIM in a mask (synthesis), groups `Volume_0`, `Reference_0`, `Mask_0`; `app.json` `"inputs_evaluations"` | `check-app` (`eval`, finite scores against the case's truth) |
| uncertainty | `Uncertainty.yml` on the inference stack (`Variance`, `SegmentationDisagreement`), whenever the app stacks copies | `check-app` (`infer -uncertainty`, then `uncertainty`) |
| fine-tuning | `Config.yml`: the authors' training loss, patch, optimiser and schedule as documented, groups as Prediction.yml names them | `check-app` (`fine-tune` one epoch, then the new app's inference) |
| settings | every hyperparameter a config key of the model or a stage, `Annotated` with one line, the authors' value as default | `check-app` (`konfai-apps show`) |
| Slicer, the server, MCP | `app.json`: inputs and outputs with their `volume_type`, a segmentation's `terminology` (ids, names, colours), `display_name`, `short_description`, `description`, `license`, `task`, `icon.png` | `check-app` (`app.json`, every written label named) |
| KonfAI Edge | every stage in the compiler's `OP_MAP`, the model exportable to ONNX: `prediction.json` compiles and runs in `konfai-edge-apps` | `check-app` (compiles), `compare --edge` (runs, same result) |
| weights | published weights fetched by URL and SHA-256 in `convert.py`, converted once, shipped as `.safetensors` (KonfAI #282) | `check-app` (`weights`) |

## Choose the form, in this order

1. **A network, or networks with tensor stages between them** (U-Net, SegResNet, nnU-Net folds, a GAN generator, a
   registration network): **port it**, section A. Most methods are this.
2. **A registration by optimisation** (Demons, ConvexAdam, B-splines, SyN, FireANTs): **an IMPACT-Reg app**,
   section B. The algorithm missing from IMPACT-Reg or ITK-IMPACT is implemented there (ask Valentin first); an
   IMPACT app that misses parity gets ITK-IMPACT fixed, never swapped for the authors' code.
3. **An algorithm on tensors with no weights** (a threshold, a filter, an intensity rule): **a parameter-free KonfAI
   model**, section C.
4. **None of these** (a binary with no reimplementation, a TensorFlow package, a pipeline of external tools):
   `wrap-method`, as a stopgap. `check-app` will say which features it lacks; report them to Valentin with the rung
   that would close them (a torch reimplementation, an IMPACT-Reg engine), and never present it as a whole app.

What already exists, read before writing anything:
- **Ports done:** `fidopt-segmentation/CTFM_WholeBody` (compiles; does not stream yet, below),
  `VBoussot/TotalSegmentator-KonfAI` and `MRSegmentator-KonfAI` (`~/Documents/hf_bundles`: nnU-Net folds converted
  by `build.py`, ensembles, `Evaluation.yml`, `Uncertainty.yml`), `VBoussot/ImpactSynth` (every feature, fine-tuning
  included: the model of a complete app), `fidopt-segmentation/MONAI_WholeBody_Port` (a MONAI bundle stage by stage;
  its two custom transforms keep it from Edge).
- **KonfAI's model catalog** (`konfai/models/yaml/`, docs `reference/components/models.md`): SegResNet, DynUNet,
  PlainConvUNet, ResidualEncoderUNet, UNet, UNet++, AttentionUNet, VNet, UNETR... declarative graphs, each with its
  validation level (weight-exact against MONAI, nnU-Net, smp, torchvision).
- **The weight bridge:** `konfai.utils.pretrained.transfer_weights_by_execution_order` (layer by layer in execution
  order, refuses a mismatch) and `Model.pretrained_from` (the same, then the outputs compared within 1e-3).
- **The compiler** (`konfai/portable.py`, docs `usage/portable.md`; branches `feat/portable-*`,
  `fix/portable-weightless-apps`): `OP_MAP` is the list of stages a program holds; its warning table says what runs
  otherwise (`autocast` runs float32 in the program). **KonfAI Edge** (fideye, `konfai-edge/`, worktree
  `~/Documents/fideye-fidopt`, branch `krs/fidopt`; `DIVERGENCES.md` is the ledger of known differences):
  `konfai-edge-apps infer` takes konfai-apps' arguments on an app folder carrying `prediction.json`.
- **MONAI's window placement** (`feat/monai-windows`): `pad_value: edge`, the last window inside the volume,
  `patch_combine: Gaussian` with `min_weight`, `Resample` with `fill: edge`.
- **Config check** (`konfai <WORKFLOW> --check -c <file>`, #284) and **safetensors weights**
  (`konfai.utils.runtime.save_weights`, #282), once merged.

## A. Port a network

1. **Read the authors' inference, all of it**: their config (a MONAI bundle's `inference.json`, nnU-Net's
   `plans.json` and `dataset.json`, a package's `predict`), not their README. Write in `model.py`'s docstring the
   table every port carries, one line per stage, the authors' stage, then the KonfAI stage, with what each does:
   - orientation (RAS, LPS, the axis order the network was trained on);
   - spacing and the grid rule: how many voxels and where voxel 0 lands (MONAI keeps voxel 0's centre and takes
     `round((n - 1) s / s' + 1)` voxels; KonfAI's `Resample` aligns extents and takes `floor(n s / s')`), the
     interpolation, what is read past the image;
   - intensities: clip bounds, statistics over what (whole volume, non-zero voxels, a foreground mask, dataset-wide
     percentiles from the plans), scaling;
   - crops (a foreground crop, a body mask);
   - the window: size, overlap, placement of the last window, padding, blending (constant, Gaussian, its sigma and
     floor), precision (fp16 under autocast or not), test-time copies, the folds and how they are averaged (softmax
     or logits);
   - the output: argmax, the way back to the image's grid (labels by nearest neighbour after the argmax, or
     probabilities resampled before it: other maps), label merges, connected-component filters, label ids and names;
   - training, for `Config.yml`: loss, patch, batch, optimiser, learning rate and schedule, augmentations.
2. **Have the reference running** before writing the port: the authors' tool through its private adapter
   (`methods/<name>/run.sh`, `add-method` step 5) or the wrapped app. Run it on two or three cases of a dataset it
   belongs to, the largest it handles among them.
3. **The network**: the catalog graph weight-exact for the authors' architecture first (`classpath:
   default|SegResNet.yml`: declarative, every module named); otherwise a `network.Network` in `model.py` that builds
   the authors' module under one name. Never a module that reads the case's attributes (`accepts_attributes`).
4. **The weights**: `convert.py` beside `model.py`, run once: the published weights fetched by URL and checked by
   SHA-256, loaded into the authors' module, then into the KonfAI graph (by key under the network's name, or by
   `transfer_weights_by_execution_order` for a catalog graph), both run on one random input and their logits compared
   (1e-3 of the largest magnitude at most; a weight-exact pair gives far less on the CPU). Write the checkpoint as
   `.safetensors` once #282 is merged, `.pt` until then; one file per fold; `app.json` `"models"` names them. Say in
   the docstring where the weights come from, at which hash, under which licence.
5. **Every stage a built-in** of the compiler's `OP_MAP`: `Canonical`, `Permute`, `Flip`, `Resample`, `Clip`,
   `Standardize`, `Normalize`, `Padding`, `TensorCast`, `Softmax`, `Argmax`, `Mask`... A stage written in `model.py`
   (`model:Spacing`) runs in KonfAI and is refused by the compiler. When the authors' stage has no built-in (MONAI's
   Spacing grid, a normalisation over the non-zero voxels), the fix is an option of the built-in in KonfAI, with its
   program op and its KonfAI Edge op: a KonfAI pull request (ask Valentin), named in the app's notes until merged.
   Until then the custom stage may stand, said in `app.json`'s description as why the app has no Edge program. An
   intensity step inside the network (`ScaleIntensityRange` as a module, as CTFM does) exports with it and compiles.
6. **The windows and the output**: `Patch` (`patch_size`, `overlap`, `pad_value`), the output's `patch_combine`,
   `min_weight`, `reduction`, `autocast` as the authors do. A label map is reduced as labels (`reduction: Vote` after
   `Argmax`, so the inverse resample picks the nearest label); probabilities resampled before the argmax stay
   float32. **Streaming**: KonfAI streams a case when its windows are swept along the axis it writes slabs along,
   the first: order `patch_size` and the stages so that holds (CTFM's 96 x 160 x 160 after two flips is swept along
   another axis, so it is held whole: `compare --streaming` says so and why).
7. **The other configs**, each with the app's group names (`Volume_0`, `Reference_0`, `Mask_0`; the docs'
   `usage/packaging-apps.md`) and copied from the closest complete app:
   - `Evaluation.yml`: segmentation `Dice` (or `DiceSaveMap`) per label, synthesis `MAE`, `PSNR`, `SSIM` in the mask;
   - `Uncertainty.yml` when there are several folds or test-time copies;
   - `Config.yml`: the authors' training as step 1 wrote it down, so `konfai-apps fine-tune` continues from the
     converted weights;
   - test-time copies: the authors' copies as `augmentations` of the prediction, `app.json` `"tta"` their number;
   - `app.json`: as `wrap-method` step 5, the reference's `terminology` (the same ids and names; colours), the
     inputs and outputs with their `volume_type`, `"inputs_evaluations"`, `"models"`, `"tta"`, `"mc_dropout": false`,
     the SPDX licence, and a description that says what runs, at which pin, what is left out, and the numbers of
     step 9; `icon.png`.
8. **Run it** on the largest case: `konfai-apps infer <App> -i image.nii.gz -o out --gpu 0`. It must fit 10 GB.
9. **Prove it** with both benches (below) until both say OK, then **join** (`verify-method`): `method.json` names the
   app, the wrapped app or adapter stays the private reference, and the method's datasets are rerun.

## B. Registration through IMPACT-Reg

A registration app is a `Prediction.yml` whose model is an IMPACT-Reg engine
(`impact_reg_konfai.models.convexadam:RegistrationNet`, `elastix`, `fireants`), every hyperparameter a key
(`fidopt-registration/ConvexAdam_MIND`, `Elastix_BSpline`, `FireANTs_Greedy`). The authors' settings are the
defaults; a setting tuned for a family is a variant, never the main line. An engine IMPACT-Reg lacks is added to
IMPACT-Reg or ITK-IMPACT, on a branch, with Valentin. Evaluation and Edge follow IMPACT-Reg's (ConvexAdam's solver
exports to ONNX on `feat/konfai-rs-convexadam`; elastix runs as WebAssembly). Prove it with `fidopt check` (the
field's convention), `fidopt compare` against the adapter (with `--repeat`: optimisers rarely repeat themselves) and
`fidopt check-app`.

## C. A parameter-free model

The algorithm written in torch as a `network.Network` without parameters (the compiler exports it as it builds:
"compile a parameter-free model"), its settings keys of the model, its pre- and post-processing built-in stages.
`Config.yml` does not apply (nothing to train), nor `Uncertainty.yml`; everything else does. Held to the authors'
code with `fidopt compare`; an algorithm that cannot be written in tensors (a graph cut, a watershed in C) stays at
rung 4.

## The benches

Both run every method through the method contract or konfai-apps, as people run it. They take the app from the local
folder `FIDOPT_APPS` (nothing is published to check it) and run on the remote GPU machine, never beside the campaign
on the GPU. KonfAI Edge needs `FIDOPT_PORTABLE_PYTHON` (a Python whose KonfAI has `konfai.portable`, with `onnx` and
`onnxscript`), a `konfai-edge-apps` built from fideye's `konfai-edge` (with `--backend ort`, `ORT_DYLIB_PATH` names
ONNX Runtime's library) and `FIDOPT_EDGE_MEMORY_BUDGET` (the machine's budget, `12G`; Edge's default is 4 GiB).

**`fidopt compare REFERENCE CANDIDATE --on DATASET [CASE ...]`** holds the outputs, as the methods wrote them:

```
FIDOPT_APPS=~/Documents/fidopt-segmentation fidopt compare monai_wholebody konfai_segmentation@MONAI_WholeBody_Port \
    --on PancreasCT8_Seg 0041_0033 0039_0040 --gpu 0 --repeat --streaming \
    --edge konfai-edge-apps --backend ort --out compare.json
```

| level | what runs | held to | limit |
|---|---|---|---|
| port | the candidate (`--candidate-args` for konfai-apps' own options) | the reference; with `--repeat`, twice the reference's own spread if larger | segmentation: 0.1 % of voxels apart and every structure over 1000 voxels at a Dice of 0.98; synthesis: relative L2 1e-3; registration: 99th percentile 0.1 mm |
| streaming | the candidate made to stream every case it can, then made to hold it whole | each other | the same values; and the log says whether the case streamed, or why not |
| Edge | the compiled program, run by `konfai-edge-apps` through the same run.sh | the candidate | the port's |

Every run's seconds and peak RAM and GPU memory are in the report.

**`fidopt check-app CANDIDATE --on DATASET CASE`** runs every feature on the case and reads what it wrote: app.json,
the four configs (and `--check` where KonfAI has it), the weights, `infer` (on the image's grid, every label named,
finite), `eval` (against the case's truth in the app's ids), `uncertainty`, `--ensemble 1`, `--tta`, `show`,
`fine-tune` one epoch then the tuned app's inference, and the Edge compile. Each line ok, FAILED or n/a with why.

Reading `compare`:
- **Voxels apart, nearly all on boundaries, every large structure above 0.98, a share of the order of KonfAI's own
  fp16-against-fp32 gap** (0.0025 % on MRSegmentator in konfai-edge's README): arithmetic; the port is faithful.
- **Voxels apart inside structures, or a large structure's Dice down:** a stage differs. Find it stage by stage: the
  authors' tensor after each stage against KonfAI's on the same case (a `TRANSFORM` config with the same chain, or
  the stage called on the array). The usual causes: the resampled grid (size, origin, the voxel past the edge), the
  statistics' support, the last window's placement, the padding, blending before or after softmax, the inverse
  resample of probabilities against labels, a flip on an oblique or cropped volume.
- **Streamed and whole apart:** a stage is not local where KonfAI streams it: a KonfAI bug, reported with the case.
- **The whole run out of memory and the streamed run present:** streaming doing its job.
- **Edge apart beyond the limit:** `DIVERGENCES.md` first; an unlisted difference is a KonfAI Edge bug, reported
  with the case and the report (2026-10-28: CTFM_WholeBody on ULS23Lesions 001166_01_01_033_lesion_01, Edge on ONNX
  Runtime keeps 288 of the 1455 liver voxels KonfAI writes, aorta Dice 0.92). `autocast: true` runs float32 in the
  program: compare it with the port run in float32 to tell the two apart.

## Report

To Valentin, and in `app.json`'s description: the form (A, B, C or the stopgap and what it lacks), the cases, at each
level the voxels apart (on boundaries, worst large structure) or the image and field distances, the reference's own
spread when measured, the peak GPU memory against the reference's, whether each case streamed, `check-app`'s lines,
what the port leaves out, and the KonfAI or KonfAI Edge pull requests it waits on.

Never change the contract, the benches' limits, the compiler's admitted stages or the reference to make a port pass,
and never publish or push without Valentin's word: an app that does not reproduce its reference is not finished.
