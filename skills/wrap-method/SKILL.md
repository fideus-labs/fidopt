---
name: wrap-method
description: Wrap a registration, segmentation or synthesis method as a fidopt app, a KonfAI app bundle that runs the authors' code at a pinned version and writes its result in the benchmark's convention (a displacement field, a label map with its structures' names, a synthetic image), then check it with fidopt. Use when asked to add, port or wrap a method, tool or network for fidopt, whatever its task.
license: Apache-2.0
---

# Wrap a method as a fidopt app

**A wrapped app is a stopgap.** A method becomes a whole KonfAI app through KonfAI's `konfai-port` (a port, an IMPACT-Reg app, a
parameter-free model); wrap only what none of those can carry, and say which features the app lacks
(`konfai-apps check` lists them). This skill also holds the templates every app uses.

The app is the method: what fidopt runs, what the site's "Run it" shows and what people run. It is held to the results
of the authors' own code (step 9).

You produce one folder, the app, named like the method (`ANTs_SyN`, `TotalSegmentator`, `MyMethod`), with the files
`docs/add-method.md`, "The app", lists; a wrapped app has no weights. Its templates are under `templates/<task>/`
(`model.py`, `Prediction.yml`, `app.json`), beside `templates/baselines.py` and `templates/requirements.txt`. Read the
published app closest to your method (`docs/add-method.md` names them) before writing.

What an app is given and what it returns, task by task, is `docs/contract.md`: read your task's section first.

## Wrap or port

A method that is **one network** (a U-Net, a SegResNet, a hypernetwork) is **ported**, by KonfAI's skill
`konfai-port`, not wrapped. A **tool** that is not one network (ANTs, a pipeline of several networks and steps such as
FastSurfer, a TensorFlow package) is **wrapped**: its own code in an environment the app makes. `konfai-port` names
KonfAI's `ExternalNet` for a tool too; for fidopt, wrap it with these templates, which hand it the benchmark's contract.

## Steps

1. **Learn the method before writing.** Its source and a pin (a commit, a release archive, a package version),
   its licence, its default settings and where they are documented, how it is called (a Python function, a
   command, a binary), what it needs (a GPU, masks, one modality, weights), what it writes and in which convention
   (voxels or millimetres, which axes, which grid; which label ids mean what; which units). Weights have a licence
   of their own: check it too. The rule is PROTOCOL.md, section 5: `app.json` declares the real licence. With no
   licence, or terms that forbid running it here, stop and report: the method cannot join.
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
   segmentation lists every label it writes in `terminology`. Write `requirements.txt` from
   `templates/requirements.txt`: the authors' packages at the versions the pin needs, plus `SimpleITK`.
6. **Bundle it** with KonfAI's command, never by hand: it validates `app.json` and records the files. While you change
   the app, `FIDOPT_APPS` may name the source folder itself (step 8), unbundled; bundle it once, for the pull request.
   ```
   konfai-apps bundle <App> --out /path/to/apps --app-json app.json --config Prediction.yml \
     --requirements requirements.txt --support-root . --support-file model.py=model.py \
     --support-file baselines.py=baselines.py
   ```
   Keep the source files apart from `--out`. `--support-file model.py=model.py`, not `--model-py`, which renames it
   `Model.py` while the config says `classpath: model:<Task>Net`. No `--checkpoint`: a wrapped app has no weights
   (`"models": []`).
7. **Run it** on a real case:
   `konfai-apps infer /path/to/apps/<App> -i fixed.nii.gz -i moving.nii.gz -o out --gpu 0` (registration), or
   `konfai-apps infer /path/to/apps/<App> -i image.nii.gz -o out --gpu 0` (omit `--gpu` for a CPU tool); the result
   is `out/**/DisplacementField.mha`, `Segmentation.mha` or `Synthetic.mha`.
8. **Check it.** With `FIDOPT_APPS=/path/to/apps`, the app runs by its name, `<repository>:<App>`
   (only the folder's name counts: `fideus-labs/fidopt-<task>:<App>` for an app meant for the benchmark's own
   repository, any repository name of yours otherwise), its `app.json` saying
   what the benchmark must know of it (`docs/add-method.md`: what its weights saw, its device, source, version, paper):
   - registration: `fidopt check <repository>:<App>`, or, for a network trained on anatomy, which may not
     register a synthetic volume, `fidopt check <repository>:<App> --on <dataset> <case>`;
   - segmentation and synthesis: `fidopt check <repository>:<App> --on <dataset> <case>`.

   It prints the licence first. The check must say OK (exit 0); UNDECIDED and FAILED exit 1: how it decides is PROTOCOL.md, section 2, for a field, and
   `docs/contract.md` for a label map or a synthetic image.
9. **Compare with the authors' tool** run by hand on the same case, as step 5 of the `add-method` skill says, and
   report the numbers.

Report what the app runs, its pin, its settings, its licence (open, or marked beside its results), the check's output and the
comparison. Do not change the contract, the helpers or the admitted licences: those are the maintainers' decisions.
