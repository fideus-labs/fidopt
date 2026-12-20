---
name: add-method
description: Add a published method to fidopt for registration, segmentation or synthesis, from the candidate to the rows on the boards - its licence for code and weights, its training data against the test cases, a pinned install, its port to a KonfAI app that gives the authors' results, the check, and the run. Use when asked to add, port, wrap, run or rerun a method, to find methods for a dataset or a task, or to prepare a campaign of methods.
license: Apache-2.0
---

# Add a method

fidopt has three parts. **Corpus**: the datasets (`add-dataset`). **Methods**: this skill, with KonfAI's own [`konfai-port`](https://github.com/fideus-labs/KonfAI/blob/main/.claude/skills/konfai-port/SKILL.md)
(the method ported to a whole KonfAI app, the only form a method takes), `wrap-method` (the per-task contract and
templates, and the stopgap for a tool nothing else can carry) and `verify-method` (the review before admission).
**Evaluation and boards**: `score-and-boards`. The methods part owns `fidopt/runners/` (the runners of the apps),
the apps repositories on Hugging Face (`fideus-labs/fidopt-registration`, `-segmentation`, `-synthesis`), where each
method is an app folder whose `app.json` says what the benchmark must know of it; it runs the methods, and
the rows it produces go to the corpus part, which reviews them and sends them with `fidopt publish` (their one copy is
on Hugging Face, never in Git).

**The app is the method.** A method is ported to KonfAI first, its app is proved to give the results of the authors' own
code, and only then does it come to fidopt, which runs the app and nothing else. The authors' code is run during the
port, to compare with; fidopt keeps no copy of it and no second way to run the method.

`docs/add-method.md` is the reference for what `app.json` says to the benchmark, `docs/contract.md` for the app contract per task. This
skill is the order of work and the rules. Read the published app closest to your method first (`wrap-method` lists
them).

fidopt scores methods **as published**, through their port: the authors' weights, their settings, their preprocessing, giving what their code gives. It never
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
   `app.json` declares its real licence, and its results are ranked with that licence marked beside them. With no licence, or terms
   that forbid running it here, stop and say why. Weights on Google Drive with no statement beside them are taken
   under the repository's licence; write that in the app's `REPORT.md`.
2. **Training data against the test cases.** Name the datasets the weights were trained on. When one of them is in
   the corpus, the method may only be scored on cases it never saw: find its split (often in its code: a seed, a
   list, a sorted glob), check it against the descriptor's `cases`, and if they cross, ask the corpus part to draw
   the test cases from the method's test split (KvasirSEG and FCBFormer, BioSR and DFCAN). A method whose training
   covered the test cases is not run on that dataset: name it in `"trained_on"`. The key is required, `[]` when the
   weights saw no test case: write it only once you have looked, and say in `REPORT.md` where you looked.
3. **Pin everything.** A commit or a release of the code, exact package versions, weights checked by SHA-256 in the
   app. When the authors' environment no longer installs
   (old Python, old CUDA), make one with `uv venv -p <version>`; when their CUDA kernels do not build for the GPU, run
   their reference implementation on the CPU; when an old API is gone, map the names at import time. Never edit the
   authors' files: call them.
4. **The KonfAI app, before anything in fidopt.** Every method is a whole KonfAI app made by `konfai-port`
   (a port of the network, an IMPACT-Reg app, a parameter-free model; `wrap-method` only as a stopgap, from its templates `model.py`,
   `Prediction.yml`, `app.json`, `requirements.txt`), proved by `konfai-apps compare` and `konfai-apps check`, its `app.json` saying what the
   benchmark must know of it (`docs/add-method.md`; `FIDOPT_APPS` names the folder of apps it is in until it is merged), and published in
   `fideus-labs/fidopt-registration`, `-segmentation` or `-synthesis` once Valentin agrees. The method's name is the
   app's, `<repository>:<App>`. It does what the authors'
   own script does (their resize, normalisation, threshold, test-time augmentation), calling their functions where it
   can; anything beyond it (bringing a map back to the image's grid, a label map from overlapping outputs, a field of
   view) is said in `app.json`. Labels are named with `fidopt/structures.json` (ask for a name it lacks); a model
   per dataset is an app or a preset restricted by `"datasets"`. Its check must say OK: `fidopt check <method>`
   (registration: the convention on a synthetic pair, the moving image on its own grid) or `fidopt check <method>
   --on <dataset> <case>` (a network on anatomy, segmentation, synthesis).
5. **The same results as the authors' code.** Run the authors' code untouched, at the pin, on the same cases as the app
   and hold one to the other with `konfai-apps compare` (`konfai-port`, "Prove it"): the same field, the same label map, the same synthetic image, or within what the
   authors' code changes from one run to the next (run it twice to know). The numbers go in the app's `REPORT.md`. An
   app that does not agree is not brought: find the stage that differs first.
   **Before and after.** On the same cases, measure the authors' code and the app the same way: the same machine, the
   GPU to itself, one warm-up run each, then the timed runs back to back, each command under the same measure
   (`/usr/bin/time -v` for the wall time and the peak RAM, `nvidia-smi --query-gpu=memory.used --format=csv -lms 100`
   for the peak VRAM). The table goes in `REPORT.md`: seconds a case, peak RAM, peak VRAM, before (the authors' code)
   and after (the app), with the machine and its GPU. It does not decide admission, agreement does; an app slower or
   heavier than the authors' code says why, and where the engine could close the gap.
6. **Run** the test cases of every dataset it applies to, with rows in a scratch folder (`FIDOPT_RESULTS`), on a
   named machine (`--machine`), each job in a memory scope (`systemd-run --user --scope -p MemoryMax=40G`), GPU jobs
   one at a time under `flock /var/tmp/impact-reg-audit/gpu.lock`. Hand the rows to the corpus part with their path,
   the means, and anything a reader of the board should know.

## Reruns

A row records the build of its case (`built`): after a dataset is rebuilt, `fidopt run` runs its cases again by
itself, and so it does for a row without the key. A campaign of every method on every dataset, on a machine of its
own, is `campaign/` (its README): local to the machines that run it, outside the repository.

## Finish

Open a pull request on the apps repository of the method's task on Hugging Face (`hf upload ... --create-pr`): its
app folder `<App>/`, its `app.json` as `docs/add-method.md` says, the app's comparison numbers in its description, no AI
attribution.
