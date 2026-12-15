---
name: wrap-method
description: Wrap a registration, segmentation or synthesis method as a fidopt app, a KonfAI app bundle that runs the authors' code at a pinned version and writes its result in the benchmark's convention (a displacement field, a label map with its structures' names, a synthetic image), then check it with fidopt. Use when asked to add, port or wrap a method, tool or network for fidopt, whatever its task.
---

# Wrap a method as a fidopt app

**A wrapped app is a stopgap.** A method becomes a whole KonfAI app through `konfai-app` (a port, an IMPACT-Reg app, a
parameter-free model); wrap only what none of those can carry, and say which features the app lacks
(`fidopt check-app` lists them). This skill also holds the per-task contract and the templates every app uses.

The app is the public form of a method: what the site's "Run it" shows and what people run. A reference adapter, when
there is one, is a folder `<name>/` of `FIDOPT_METHODS` and stays private: it runs the authors' code untouched and the app is held to it
(step 9).

You produce one folder, the app, named like the method (`ANTs_SyN`, `TotalSegmentator`, `MyMethod`):

| file | what |
|---|---|
| `model.py` | the wrapper: an engine that calls the authors' code, and the KonfAI model that hands it the inputs: `RegistrationNet`, `SegmentationNet` or `SynthesisNet` |
| `baselines.py` | what every app shares, copied as is from `templates/baselines.py` (never edited) |
| `Prediction.yml` | KonfAI's prediction config: `classpath: model:<Task>Net` and the method's settings |
| `app.json` | what the app is, for people and for KonfAI's interfaces; a segmentation's `terminology` names its labels |
| `requirements.txt` | the authors' packages, pinned |

The templates are under `templates/<task>/`. The published apps are the examples: for registration
https://huggingface.co/fideus-labs/fidopt-registration (`ANTs_SyN` runs release binaries fetched by hash, `NiftyReg`
builds with cmake, `Deeds` with make, `Demons` imports a Python package, `UniGradICON` runs the authors' command,
`BrainMorph` builds its own torch environment with uv); for segmentation and synthesis, `fidopt-segmentation` and
`fidopt-synthesis`, and Valentin Boussot's own apps (https://huggingface.co/VBoussot/ImpactSeg,
TotalSegmentator-KonfAI, ImpactSynth: the same `app.json` and output conventions). Read the one closest to your
method before writing.

## The contract, by task

CONTRIBUTING.md ("The contract", "A segmentation method", "A synthesis method") holds the rules; in app form:

**Registration.** Inputs `Fixed`, `Moving` (images, already aligned: run the deformable stage only), `FixedMask`,
`MovingMask` (optional; KonfAI gives a mask of ones when none is given, and `Registration` turns that into `None`).
Output `DisplacementField`: on the fixed image's grid, one component per axis, in **millimetres along the world
axes (ITK, LPS)**, such that the fixed point `x` matches `x + u(x)` in the moving image. The engine returns it as a
float32 array `[D, k, j, i]` (components first, then the array axes in NumPy order).

**Segmentation.** Inputs `Volume` (one image) and `Mask` (optional, as above). Output `Segmentation`: the label map
on the image's grid, in the method's **own label ids**, each named in `app.json`'s `terminology`
(`{"1": {"name": "spleen", "color": "#4B79EA"}}`); use TotalSegmentator's names where it has the structure
(`kidney_right`, `lung_upper_lobe_left`): the benchmark matches names, with aliases and merges, never ids. The engine
returns `[1, k, j, i]`.

**Synthesis.** Inputs `Volume` (the image of the source modality) and `Mask` (optional). Output `Synthetic`: the image
of the target modality on the input's grid, in that modality's units (Hounsfield units for a CT), finite everywhere.
`app.json` says which modalities (`"modalities": ["mr", "ct"]`). The engine returns `[1, k, j, i]`.

In every task the method never sees any ground truth. Modalities, if the tool needs them, are read off the
intensities or given as settings.

## Wrap or port

A method that is **one network** (a U-Net, a SegResNet, a hypernetwork) is **ported**, by the skill `konfai-app`
(its steps, and `fidopt compare` and `fidopt check-app` to prove it): its weights converted once to
the KonfAI checkpoint (`convert.py` beside `model.py`, the published weights fetched by hash), the network defined in
`model.py` as a `network.Network`, its preprocessing as KonfAI transforms in `Prediction.yml` or as a module before
the network, its windows, overlap and blending in `Patch` and the output's `patch_combine`. KonfAI then streams the
case: a CT of any size fits (`VBoussot/TotalSegmentator-KonfAI`, `fidopt-segmentation/CTFM_WholeBody`). Hold the port
to the reference adapter voxel by voxel (write one, private, if the method has none: `add-method`, step 5) and name
what it leaves out (a foreground crop, a connected-component filter).
A **tool** that is not one network (ANTs, a pipeline of several networks and steps such as FastSurfer, a TensorFlow
package) is **wrapped**: its own code in an environment the app makes; a wrapper that runs a reference adapter's own
Python (its `run.sh` heredoc as `run.py`) gives the adapter's result by construction.

## Steps

1. **Learn the method before writing.** Its source and a pin (a commit, a release archive, a package version),
   its licence, its default settings and where they are documented, how it is called (a Python function, a
   command, a binary), what it needs (a GPU, masks, one modality, weights), what it writes and in which convention
   (voxels or millimetres, which axes, which grid; which label ids mean what; which units). Weights have a licence
   of their own: check it too. Code and weights under MIT, Apache-2.0, BSD, ISC, Zlib, CC0 or Unlicense: the method
   is ranked. Under another licence (non-commercial, share-alike, copyleft, custom) it can still join: `app.json`
   and `method.json` declare the real licence, and its results are shown apart, ranked nowhere. With no licence, or
   terms that forbid running it here, stop and report: the method cannot join.
2. **Fetch the authors' code at its pin, on first use**, with the helpers of `baselines.py`: `pinned_source`
   (a git checkout at a commit), `pinned_archive` (a release archive, checked by SHA-256, binaries kept
   executable), `built_source` (a checkout built once by cmake or make), `pinned_environment` (a virtual
   environment uv makes on its own Python, for pins that do not run on the host's), `fetch` (weights, checked by
   hash). Everything lands in `$BASELINES_KONFAI_CACHE` (default `~/.cache/baselines-konfai`). Never copy or
   modify the authors' code: wrap it.
3. **Write `model.py`** from `templates/<task>/model.py`. A registration engine's `__call__(fixed, moving,
   fixed_mask, moving_mask, device)`, a segmentation's or a synthesis's `__call__(image, mask, device)`, take
   SimpleITK images (masks `None` when absent, `device` the CUDA index or -1) and return the result in the
   contract. Bring the tool's output to it: a field in voxels along the index axes goes through
   `field_from_voxels`; a tool writing along RAS axes (NIfTI tools such as NiftyReg) needs its first two field
   components negated; a transform file is sampled on the fixed grid with `sitk.TransformToDisplacementField`;
   a map or an image on another grid is resampled onto the input's (labels with nearest neighbours, world vectors
   linearly); a tool that writes one file per structure is merged into one map, one id each. The authors' settings
   are the arguments of the net class, each `Annotated` with one line saying what it is, their defaults the
   authors' defaults.
4. **Write `Prediction.yml`** from `templates/<task>/Prediction.yml`: only `classpath`, the settings under the
   net class and `train_name` change (a segmentation with more than 255 labels casts its output to `int32`).
5. **Write `app.json`** from `templates/<task>/app.json`: what runs, at which pin, with which settings, how to cite;
   the mask input says whether the method uses it; `"license"` is the SPDX identifier of the authors' code; a
   segmentation lists every label it writes in `terminology`. `requirements.txt` lists the authors' packages at
   the versions the pin needs, plus `SimpleITK`.
6. **Bundle it** with KonfAI's command, never by hand: it validates `app.json` and records the files.
   ```
   konfai-apps bundle <App> --out /path/to/apps --app-json app.json --config Prediction.yml \
     --requirements requirements.txt --support-root . --support-file model.py=model.py \
     --support-file baselines.py=baselines.py
   ```
   Keep the source files apart from `--out`. `--support-file model.py=model.py`, not `--model-py`, which renames it
   `Model.py` while the config says `classpath: model:<Task>Net`. No `--checkpoint`: a wrapped app has no weights
   (`"models": []`; needs KonfAI `feat/bundle-weightless`).
7. **Run it** on a real case:
   `konfai-apps infer /path/to/apps/<App> -i fixed.nii.gz -i moving.nii.gz -o out --gpu 0` (registration), or
   `konfai-apps infer /path/to/apps/<App> -i image.nii.gz -o out --gpu 0` (omit `--gpu` for a CPU tool); the result
   is `out/**/DisplacementField.mha`, `Segmentation.mha` or `Synthetic.mha`.
8. **Check it.** With `FIDOPT_APPS=/path/to/apps`, an app runs by its name as `konfai_app@<App>`,
   `konfai_segmentation@<App>` or `konfai_synthesis@<App>`; once it has its method's folder (`methods/<name>/method.json`
   naming it, with title, summary, source, version, licence, paper; `FIDOPT_METHODS` names it until its pull request
   on the apps repository is merged), as that method:
   - registration: `fidopt check konfai_app@<App> --gpu 0`: the licence, and the field's convention on a
     synthetic pair with a known answer. A network trained on anatomy may not register a synthetic volume: check
     it on a real case instead, `fidopt check konfai_app@<App> --on <dataset> <case>`;
   - segmentation: `fidopt check konfai_segmentation@<App> --on <dataset> <case>`: the licence, then the map
     scored structure by structure against the case's truth (it must produce some, named so that they match);
   - synthesis: `fidopt check konfai_synthesis@<App> --on <dataset> <case>`: the licence, then the image against
     the real one, which must beat a constant image.
   The check must say OK.
9. **Compare with the reference adapter** when the method has one, or with the authors' tool run by hand on
   the same case: a field within the tool's run-to-run spread (run the authors' code twice to measure it), a label
   map identical to the tool's own (Dice 1 per structure, or within the tool's own nondeterminism), a synthetic
   image identical to the tool's own. Report the numbers.

Report what the app runs, its pin, its settings, its licence (ranked or shown apart), the check's output and the
comparison. Do not change the contract, the helpers or the admitted licences: those are the maintainers' decisions.
