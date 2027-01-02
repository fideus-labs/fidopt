---
name: wrap-method
description: Wrap a registration, segmentation or synthesis method as a fidopt app, a KonfAI app bundle that runs the authors' code at a pinned version and writes its result in the benchmark's convention (a displacement field, a label map with its structures' names, a synthetic image), then check it with fidopt. Use when asked to add, port or wrap a method, tool or network for fidopt, whatever its task.
license: Apache-2.0
---

# Wrap a method as a fidopt app

**A wrapped app is a stopgap.** A method becomes a whole KonfAI app through KonfAI's `konfai-port` (a port, an
IMPACT-Reg app, a parameter-free model), and **one network** (a U-Net, a SegResNet, a hypernetwork) is always ported.
Wrap only a **tool** none of those can carry (ANTs, a pipeline of several networks and steps such as FastSurfer, a
TensorFlow package): its own code, in an environment the app makes, through KonfAI's `ExternalNet`; these templates
hand it the benchmark's contract. Say which features the app lacks (`konfai-apps check` lists them).

The app is the method (PROTOCOL.md, section 4): it is held to the results of the authors' own code (step 9).

You produce one folder, the app, named like the method (`ANTs_SyN`, `TotalSegmentator`, `MyMethod`), with the files
`docs/app-folder.md` lists; a wrapped app has no weights. Its templates are under `templates/<task>/`
(`model.py`, `Prediction.yml`, `app.json`), beside `templates/requirements.txt`. Read the
published app closest to your method (`docs/app-folder.md` names them) before writing.

What an app is given and what it returns, task by task, is `docs/contract.md`: read your task's section first.

## Steps

1. **Learn the method before writing.** Its source and a pin (a commit, a release archive, a package version),
   its license, its default settings and where they are documented, how it is called (a Python function, a
   command, a binary), what it needs (a GPU, masks, one modality, weights), what it writes and in which convention
   (voxels or millimeters, which axes, which grid; which label ids mean what; which units). Its license, code and
   weights, decides whether it can join: `add-method`, step 1.
2. **Fetch the authors' code at its pin, on first use**, with KonfAI's `konfai_apps.pinned` (`pinned_source`, a checkout
   at a commit; `pinned_archive` and `fetch`, a release archive or weights checked by SHA-256). A checkout built once, or
   an environment on its own Python: as `NiftyReg` and `BrainMorph` of fidopt-registration do. Never copy or modify the
   authors' code: wrap it.
3. **Write `model.py`** from `templates/<task>/model.py`: its engine takes SimpleITK images and returns the result in
   the contract, and the template's comments say how to bring the tool's output to it (a field in voxels, along RAS
   axes or as a transform file; a label map or an image on another grid). A field on another grid is resampled
   linearly onto the fixed one, and a tool that writes one file per structure is merged into one map, one id each.
   The authors' settings are the arguments of the net class, each `Annotated` with one line saying what it is, their
   defaults the authors' defaults.
4. **Write `Prediction.yml`** from `templates/<task>/Prediction.yml`: only `classpath`, the settings under the
   net class and `train_name` change (a segmentation with more than 255 labels casts its output to `int32`). Then have KonfAI write the keys its version adds, or
   `konfai-apps check` refuses the file: `konfai PREDICTION --init -c Prediction.yml`, the `konfai` beside the
   `konfai-apps` that `fidopt setup` names at its end.
5. **Write `app.json`** from `templates/<task>/app.json`: what runs, at which pin, with which settings, how to cite;
   the mask input says whether the method uses it; `"license"` is the SPDX identifiers of the authors' code and of their weights, `"training_license"` that of the data
   the weights learned from (`NONE` when from none), `"learning"` how they learned (`docs/files.md`), `"dimensions"` the images it takes (`[3]`, `[2]`, `[2, 3]`); a
   segmentation lists every label it writes in `terminology`. Write `requirements.txt` from
   `templates/requirements.txt`: the authors' packages, each at its exact version, which no command checks, and `SimpleITK`, which only
   reads and writes the images here, as the environment has it.
6. **Bundle it** with KonfAI's command, never by hand: it validates `app.json` and records the files (while you change
   the app, `FIDOPT_APPS` may name its source folder: `docs/environment.md`). The command is in `docs/add-method.md`,
   "Describe it and bundle it". Keep the source files apart from `--out`. Pass `--support-file model.py=model.py`, not
   `--model-py`, which renames it `Model.py` while the config says `classpath: model:<Task>Net`. No `--checkpoint`: a
   wrapped app has no weights (`"models": []`). Then put the authors' `LICENSE` in the bundled folder, which
   `fidopt check` asks for.
7. **Run it** on a real case, with the `konfai-apps` that `fidopt setup` names at its end (it installs the app's packages where it runs):
   `konfai-apps infer bundled/<App> -i fixed.nii.gz -i moving.nii.gz -o out --gpu 0` (registration), or
   `konfai-apps infer bundled/<App> -i image.nii.gz -o out --gpu 0` (omit `--gpu` for a CPU tool). It takes a
   case's `.ome.zarr` stores as they are, and a 2D app a 2D image; the result
   is `out/**/DisplacementField.mha`, `Segmentation.mha` or `Synthetic.mha`.
8. **Check it.** With `FIDOPT_APPS=/path/to/bundled` (`docs/environment.md`), the app runs by its name,
   `<repository>:<App>` (`fideus-labs/fidopt-<task>:<App>` for an app meant for the benchmark's own repository), its
   `app.json` saying what the benchmark must know of it (`docs/files.md`: what its weights saw, its device,
   source, version, paper). Run `fidopt check <repository>:<App>`, with `--on <dataset> <case>` for a segmentation, a
   synthesis or a network trained on anatomy (`docs/add-method.md`, "Check it"). It prints the license first,
   and must end on OK; UNDECIDED means that this case does not tell: try another.
9. **Compare with the authors' tool** run by hand on the same case, as step 5 of the `add-method` skill says, and
   report the numbers.

Report what the app runs, its pin, its settings, its license (open, or marked beside its results), the check's output and the
comparison. Do not change the contract, the helpers or the admitted licenses: those are the maintainers' decisions.
