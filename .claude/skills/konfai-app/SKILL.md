---
name: konfai-app
description: Turn any method that is not KonfAI into a whole KonfAI app - inference in bounded memory, ensembles, test-time copies, evaluation, uncertainty, fine-tuning, --set, Slicer, a KonfAI Edge program for native and web - by porting it into KonfAI's own terms, and prove it with fidopt compare (outputs against the authors' tool) and konfai-apps check (every feature of the app, run once). Use when adding, porting or re-porting a method, replacing a wrapped app (ExternalNet), or making an app stream or run in the browser.
---

# Make a method a whole KonfAI app

A wrapped app (`ExternalNet`, `wrap-method`) hands the case to the authors' code: it runs, but does not stream,
compile, fine-tune or take `--set`. A **port** rewrites the method in KonfAI's terms (network in `model.py`, every
stage before and after it a KonfAI transform, the authors' defaults as the config's) and proves it gives the authors'
result. Ports so far: the apps of `~/Documents/fidopt-segmentation` and `fidopt-synthesis`, each with a
`REPORT.md`; read the closest one first. Details live beside this file:

- [porting.md](porting.md): what to read in the authors' code, weights, stages, windows, postprocessing, configs.
- [missing-pieces.md](missing-pieces.md): what KonfAI lacks, what leaving it out costs.
- [benches.md](benches.md): running references, `compare` and `konfai-apps check`, reading their results.

## What a whole app is

| feature | made by | proved by |
|---|---|---|
| the authors' result | network + converted weights + built-in stages | `compare` (port level) |
| any case in 10 GB | no stage holds the whole case, or the case is first resampled to a fixed grid | `compare --streaming`; peak RAM and VRAM under 10 GB on the largest case, and the same peak on it grown twice, or grown twice and four times when the plan names no stage that holds the case: memory that grows with the case names the stage that holds it (benches.md) |
| ensemble, test-time copies | `app.json` `"models"`, `"tta"`; the authors' copies in method.json `"tta"` | `konfai-apps check` |
| evaluation, uncertainty | `Evaluation.yml`, `Uncertainty.yml` | `konfai-apps check` |
| fine-tuning | `Config.yml`, or `app.json` `"no_fine_tune": "<why>"` | `konfai-apps check` (one epoch) |
| settings, Slicer | hyperparameters as `Annotated` keys; `app.json` terminology, volume types, licence, `icon.png` drawn by [icon.py](icon.py) | `konfai-apps check` |
| KonfAI Edge, native and web | every stage in the compiler's `OP_MAP` or inside the network's graph, a fixed window, every graph op one Burn imports, no int64 or float64 tensor (WGSL has neither) | `compare --edge` on ONNX Runtime (native) and on Burn (`--backend burn-wgpu`: the browser's graphs and kernels, on the native GPU); the app run in a browser, under a page's memory (benches.md) |

## Choose the form (first yes decides)

1. **A trained network, any framework** (PyTorch, Keras `.h5`, TorchScript/bioimage.io, nnU-Net folds): **port it**
   (A below). Non-tensor postprocessing (NMS, clustering, components) does not change that: a Python stage.
2. **A cascade** (TotalSegmentator sub-tasks crop around another model's organs): port each model as its own app; the
   second's `app.json` `"needs"` the first, and its `Crop` reads that group (`source`, `labels`, `margin_mm`, `fill`).
3. **Registration by optimisation**: an IMPACT-Reg app (B).
4. **No weights**: read the source at the pinned version. Reads geometry (mm, spacing) → a KonfAI stage; otherwise a
   parameter-free torch model (C).
5. **No source at all**: `wrap-method` as a stopgap, saying which features are missing.

A bare `--set` name reaches the model's parameters only; a stage's key takes its full path from the config root
(`Predictor.Dataset.groups_src.Volume_0.groups_dest.Volume.transforms.model:SmoothingRecursiveGaussian.sigma=0.55`).
Apply every method.json `"set"` to the app's config with `konfai_apps.app_repository.apply_overrides` before trusting
it. **A variant with its own weights is its own app** (`"app"`, not `"set"`). A bool in `"set"` is `True`/`False`.

## Minimal code in KonfAI and KonfAI Edge

What a method needs is mostly its own; KonfAI and Edge already carry a lot. For each step, in order: (1) KonfAI's
built-ins, the gap measured by `compare`; (2) the method's own code in the app, in torch inside the network's
forward where it keeps the window's extents and needs no inverse (it exports with the network, see porting.md);
(3) a custom stage in `model.py`, and the app says "no KonfAI Edge" with the reason. KonfAI or Edge take only a
generic primitive several apps need, agreed with Valentin first.

## A. Port a network

1. **Read the authors' inference, all of it**, at the pinned version (their config, plans, checkpoint keys, predict
   code; for an archive, what the archive runs). Write in `model.py`'s docstring one line per stage: theirs → the
   KonfAI one. The checklist is in porting.md: reader, orientation, grid rule, intensities, crops, window
   placement and blending, test-time copies, output, training.
2. **Run the reference first** on 2-3 cases where it finds something (row with a finite `hd95`, data in the units it
   expects; `structures` only says the names match), including the largest, and **one at another spacing than the network's** if the port resamples. Twice
   (`--repeat`): many tools do not repeat themselves.
3. **The network**: KonfAI's catalog when it is weight-exact (nnU-Net: `konfai/models/python/segmentation/`),
   otherwise `model.py`. Never a module that reads the case's attributes. Several networks whose outputs are summed or
   averaged (FastSurfer's views) are one network with sub-modules, not `"models"`. Parts that each write their own
   classes into one map (TotalSegmentator's `total`: five nnU-Nets) are `"models"` with `combine: Concat`, `Argmax`
   per model and `MergeLabels`: KonfAI's own mechanism, no custom stage. A constant input that is not
   the image (a text prompt): compute it once in `convert.py`, as the authors' run does, and hold it as a buffer.
4. **The weights**: `convert.py` fetches by URL + SHA-256, loads, checks logits against the authors' network on
   an odd, non-square random input, or the window itself for a fixed-window network (0 to 2e-5 when faithful), and
   writes `.safetensors` with KonfAI's `save_weights` (the weights line of `konfai-apps check` reads no other format).
   A newer model may carry another licence (SynthSeg-robust 2.0: FreeSurfer's): outside fidopt's `METHOD_LICENCES`
   the method is shown apart, so the ranked one keeps its own app (`SynthSeg_v1`) and the new one is a variant.
5. **Stages**: built-ins of `OP_MAP` wherever one is exact; otherwise the method's own code in the app, as the
   section above orders it. A custom stage in `model.py` declares its `patch_locality`: it runs and streams, but
   the app has no Edge (missing-pieces.md). When a built-in comes close, measure both.
6. **Windows and output**: `patch_size`, `overlap`, `placement` (the authors'), `patch_combine` (`None` is not a mean), and **the authors' blend precision** (porting.md, Windows). Streaming happens only when the windows sweep axis 0.
7. **Configs**: `Evaluation.yml`, `Uncertainty.yml` (if copies), `Config.yml` (the authors' training), `app.json`
   (copy a port's; correct what the wrapped app's description gets wrong). Labels finer than the datasets' (a
   cortical parcellation) need `merges` in `fidopt/structures.json`; a merge may name merges.
8. **When a stage differs**, find it: (a) dump the network's input, (b) dump the map before the way back, (c) run
   the reference with the suspected stage switched to the port's and compare both ways.
9. **Bundle it**: `konfai-apps bundle <App> --out DIR --app-json app.json --config Prediction.yml Evaluation.yml ...
   --checkpoint <weights> --requirements requirements.txt --support-root . --support-file model.py=model.py`.
10. **Prove it** on the bundle, every line of the table: `compare` against the authors, `--streaming`, the memory at
    two sizes, `konfai-apps check`, `compare --edge` on ONNX Runtime and on Burn, the run in a browser. A line that fails is
    FAILED in `REPORT.md` with its cause and what fixing it takes; the app is whole when no line is.

## B. Registration through IMPACT-Reg

A `Prediction.yml` whose model is an IMPACT-Reg engine (`fidopt-registration/ConvexAdam_MIND`, `Elastix_BSpline`,
`FireANTs_Greedy`), every hyperparameter a key, the authors' settings as defaults. A missing engine goes into
IMPACT-Reg or ITK-IMPACT with Valentin; an IMPACT app off parity gets ITK-IMPACT fixed, never swapped for the authors'
code. Prove with `fidopt check`, `compare --repeat` against the authors' tool, `konfai-apps check`.

## C. A parameter-free model

The algorithm in torch, step by step as the authors' source does it (Otsu is 0 pixels apart because it copies NumPy's
bin edges): no parameters, `downsampling_factor()` returning `None`, `full_precision_outputs = True`. A whole-image
statistic needs one window holding the case (a fixed window larger than any case, padded with a sentinel). Export
tips in porting.md. No `Config.yml` or `Uncertainty.yml`.

## Report

`REPORT.md` in the app folder: form and why, cases, every bench line with its numbers, the reference's spread,
environment, peak RAM and VRAM at both sizes, Edge native and web, what the port leaves out and what recipe (c) says
it costs, the missing pieces it waits on, licences of weights and training data. REPORT.md and app.json are
published: no local paths, machine or branch names, or working notes (laptop, pilot, pre-release).

Never change the contract, the limits, the compiler or the reference to make a port pass. Never commit, publish or
push without Valentin's word. Open decisions go to Valentin, not into the skill.
