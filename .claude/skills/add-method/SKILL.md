---
name: add-method
description: Add a published method to fidopt for registration, segmentation or synthesis, from the candidate to the rows on the boards - its licence for code and weights, its training data against the test cases, a pinned install, the KonfAI app that runs it as its authors do and the private reference it is held to, the check, and the run. Use when asked to add, port, wrap, run or rerun a method, to find methods for a dataset or a task, or to prepare a campaign of methods.
---

# Add a method

fidopt has three parts. **Corpus**: the datasets (`add-dataset`). **Methods**: this skill, with `konfai-app` (the
method made a whole KonfAI app, the form every method takes in public), `wrap-method` (the per-task contract and
templates, and the stopgap for a tool nothing else can carry) and `verify-method` (the review before admission).
**Evaluation and boards**: `score-and-boards`. The methods part owns `fidopt/runners/` (the runners of the apps),
the apps repositories on Hugging Face (`fideus-labs/fidopt-registration`, `-segmentation`, `-synthesis`), where each
method is `methods/<name>/method.json` beside the apps, and the private reference adapters; it runs the methods, and
the rows it produces go to the corpus part, which reviews them and sends them with `fidopt publish` (their one copy is
on Hugging Face, never in Git).

**The app is public, the adapter is private.** People run a method through its KonfAI app, and the site and the
public docs show only the app. The adapter, a folder `<name>/` of `FIDOPT_METHODS` (`setup.sh`, `run.sh`,
`method.json`, `NOTES.md`), runs the authors' code untouched, outside KonfAI: it is the reference the app is held to,
never published, never linked from the site or the docs.

`docs/add-method.md` is the reference for the keys of `method.json`, `docs/contract.md` for the app contract per
task; an adapter's `run.sh` arguments are in `fidopt/run.py`'s docstring. This skill is the order of work and the rules. Read
the published app closest to your method first (`wrap-method` lists them), and for a reference adapter two of your
task among the campaign's: `ants` and `unigradicon` (registration), `txv_pspnet` and `fcbformer` (2D segmentation),
`dfcan` (synthesis, variants per dataset).

fidopt scores methods **as published**: the authors' code and weights, their settings, their preprocessing. It never
trains a method, tunes it on test cases, or gives it any ground truth (no box, click or first-frame mask taken from
the truth: such a method is "prompted" and does not enter the boards).

## The order of work

0. **Screen first.** Candidates come from `methods/screening.json` of the apps repository of their task, the
   screening of that task's published methods: each row with its code and weights licences, training data and
   verdict. A method not in it is added there first.
1. **Licence, code and weights.** Read both on their own pages: the repository's LICENSE and the weights' host (model
   card, release, Zenodo, figshare). Under MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC, Zlib, CC0-1.0 or
   Unlicense (open, commercial use allowed), the method is ranked. Under another licence (CC BY-NC, CC BY-SA, CC BY,
   GPL, a custom or research licence), or trained on data released for non-commercial use, it can still be added:
   `method.json` declares its real licence and its results are shown apart, ranked nowhere. With no licence, or terms
   that forbid running it here, stop and say why. Weights on Google Drive with no statement beside them are taken
   under the repository's licence; write that in NOTES.md.
2. **Training data against the test cases.** Name the datasets the weights were trained on. When one of them is in
   the corpus, the method may only be scored on cases it never saw: find its split (often in its code: a seed, a
   list, a sorted glob), check it against the descriptor's `cases`, and if they cross, ask the corpus part to draw
   the test cases from the method's test split (KvasirSEG and FCBFormer, BioSR and DFCAN). A method whose training
   covered the test cases is not run on that dataset: name it in `"trained_on"`.
3. **Pin everything.** A commit or a release of the code, exact package versions, weights checked by SHA-256 in the
   app (`baselines.py`'s helpers) and in the adapter's `setup.sh`. When the authors' environment no longer installs
   (old Python, old CUDA), make one with `uv venv -p <version>`; when their CUDA kernels do not build for the GPU, run
   their reference implementation on the CPU; when an old API is gone, map the names at import time. Never edit the
   authors' files: wrap them.
4. **The KonfAI app.** Every method takes this form, a whole KonfAI app made by `konfai-app` (a port of the network,
   an IMPACT-Reg app, a parameter-free model; `wrap-method` only as a stopgap, from its templates `model.py`,
   `Prediction.yml`, `app.json`, `requirements.txt`), proved by `fidopt compare` and `konfai-apps check`, named by its method's
   `methods/<name>/method.json` (`"app": "<repository>:<app>"`, `docs/add-method.md`; `FIDOPT_METHODS` names its folder
   until it is merged), and published in `fideus-labs/fidopt-registration`, `-segmentation` or `-synthesis` once
   Valentin agrees. It does what the authors'
   own script does (their resize, normalisation, threshold, test-time augmentation), calling their functions where it
   can; anything beyond it (bringing a map back to the image's grid, a label map from overlapping outputs, a field of
   view) is said in `app.json`. Labels are named with `fidopt/structures.json` (ask for a name it lacks); a model
   per dataset is a variant restricted by `"datasets"`. Its check must say OK: `fidopt check <name>`
   (registration: the convention on a synthetic pair, the moving image on its own grid) or `fidopt check <method>
   --on <dataset> <case>` (a network on anatomy, segmentation, synthesis).
5. **The reference adapter, private.** A folder `<name>/` of `FIDOPT_METHODS`: `setup.sh`, `run.sh`, `method.json`,
   `NOTES.md`, the authors' code untouched. Write one when the app must be checked against the authors' code: a network ported to
   KonfAI, or a wrapper that does not run the authors' own call by construction. Compare it with the authors' tool
   run by hand on one case (identical or within their own run-to-run spread), then the app with it on the same cases:
   the same field, the same label map, the same synthetic image, or within the tool's own nondeterminism. The numbers
   go in NOTES.md. A wrapper that runs the authors' command as the adapter would needs no adapter: compare it with
   the authors' tool directly. While its `method.json` says `"adapter": true`, `fidopt run` runs the adapter instead
   of the app (a method being moved to its app); the key goes once the app gives the adapter's result.
6. **Run** the test cases of every dataset it applies to, with rows in a scratch folder (`FIDOPT_RESULTS`), on a
   named machine (`--machine`), each job in a memory scope (`systemd-run --user --scope -p MemoryMax=40G`), GPU jobs
   one at a time under `flock /var/tmp/impact-reg-audit/gpu.lock`. Hand the rows to the corpus part with their path,
   the means, and anything a reader of the board should know.

## Reruns

A row records the build of its case (`built`): after a dataset is rebuilt, `fidopt run` runs its cases again by
itself, and so it does for a row without the key. A campaign of every method on every dataset, on a machine of its
own, is `campaign/` (its README): local to the machines that run it, with the adapters, outside the repository.

## Finish

Open a pull request on the apps repository of the method's task on Hugging Face (`hf upload ... --create-pr`): its
app folder `<App>/` and `methods/<name>/method.json`, the app's comparison numbers in its description, no AI
attribution. The reference adapter stays in its private folder (never its `venv`, `src` or weights).
