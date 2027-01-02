---
name: add-method
description: Add a published method to fidopt for registration, segmentation or synthesis, from the candidate to the rows on the boards - its license for code and weights, its training data against the test cases, a pinned install, its port to a KonfAI app that gives the authors' results, the check, and the run. Use when asked to add, port, wrap, run or rerun a method, to find methods for a dataset or a task, or to prepare a campaign of methods.
license: Apache-2.0
---

# Add a method

This skill covers the methods' part of fidopt: `fidopt/runners/` (the runners of the apps) and the apps repositories on
Hugging Face (`fideus-labs/fidopt-registration`, `-segmentation`, `-synthesis`), each method an app folder whose
`app.json` says what the benchmark must know of it. With it work KonfAI's own
[`konfai-port`](https://github.com/fideus-labs/KonfAI/blob/main/.claude/skills/konfai-port/SKILL.md) (the method
ported to a whole KonfAI app, the only form a method takes), `wrap-method` (the templates, and the stopgap for a tool
nothing else can carry) and `verify-method` (the review before admission).

`docs/files.md` is the reference for what `app.json` says to the benchmark, `docs/app-folder.md` for what the folder
holds, `docs/contract.md` for the app contract per task, and PROTOCOL.md, section 4, for the rule that the app is the
method: fidopt runs the app and nothing else. This skill is the order of work and its rules. Read the published app
closest to your method first
(`docs/app-folder.md` lists them).

fidopt scores methods **as their authors run them**, published or not yet, through their port: the authors' weights, their settings, their preprocessing, giving what their code gives. It never
trains a method, tunes it on test cases, or gives it any ground truth (no box, click or first-frame mask taken from
the truth: such a method is "prompted", and is ranked on the boards of its protocol only).

## The order of work

0. **Screen first.** Candidates come from `methods/screening.json` of the apps repository of their task, the
   screening of that task's published methods: each row with its code and weights licenses, training data and
   verdict. It holds the methods fidopt does not have: one that comes in needs no row, and its row, when it has one,
   leaves with the pull request that brings its app.
1. **License, code and weights.** Read both on their own pages: the repository's LICENSE and the weights' host (model
   card, release, Zenodo, figshare). The rule is PROTOCOL.md, section 5: `app.json` declares the real license, and a
   license that is not among the open ones is marked beside the results. With no license, or terms that forbid running it here, stop and say why. Weights on Google Drive with no statement beside them are taken
   under the repository's license; write that in the pull request's description.
2. **Training data against the test cases.** Name the datasets the weights were trained on. When one of them is in
   the corpus, the method may only be scored on cases it never saw: find its split (often in its code: a seed, a
   list, a sorted glob), check it against the descriptor's `cases`, and if they cross, ask the maintainers (a
   discussion on the corpus repository) to draw the test cases from the method's test split (KvasirSEG and FCBFormer, BioSR and DFCAN). A method whose training
   covered the test cases is not run on that dataset: name it in `"trained_on"`. A corpus dataset may hold the same
   subjects as another (its descriptor's `shared_subjects` names them): check those too. The key is required, `[]` when the
   weights saw no test case: write it only once you have looked, and say in the pull request where you looked.
   Say in the same place how the method learned, `"learning"`, the first that fits: `training-free`, `pretrained features`
   (a network trained before gives what an optimization compares), `synthetic training` (images made from label maps),
   `unsupervised` (images alone), `supervised` (references too). Read it in the paper or the card, never guess: without
   the key the boards say "not declared". A preset that learned otherwise says its own.
3. **Pin everything.** A commit or a release of the code, exact package versions, weights checked by SHA-256 in the
   app. When the authors' environment no longer installs
   (old Python, old CUDA), make one with `uv venv -p <version>`; when their CUDA kernels do not build for the GPU, run
   their reference implementation on the CPU; when an old API is gone, map the names at import time. Never edit the
   authors' files: call them.
4. **The KonfAI app, before anything in fidopt.** Every method is a whole KonfAI app made by `konfai-port`
   (`wrap-method` only as a stopgap), proved by `konfai-apps compare` and `konfai-apps check`, its `app.json` saying what the
   benchmark must know of it (`docs/add-method.md`; `FIDOPT_APPS` names the folder of apps it is in until it is merged), and published in
   `fideus-labs/fidopt-registration`, `-segmentation` or `-synthesis` by a pull request the maintainers merge. The method's name is the
   app's, `<repository>:<App>`. It does what the authors'
   own script does (their resize, normalization, threshold, test-time augmentation), calling their functions where it
   can; anything beyond it (bringing a map back to the image's grid, a label map from overlapping outputs, a field of
   view) is said in `app.json`. Labels are named with the corpus's `structures.json` (ask for a name it lacks); a model
   per dataset, or one whose images must be prepared first (skull-stripped, say), is an app or a preset restricted by
   `"datasets"`. Its `fidopt check` must end on OK, run as
   `docs/add-method.md`, "Check it", says for its task, and the datasets it lists are those you meant.
   Bundle a network with `--onnx`, every time you bundle it: the method's page then runs it in the reader's browser too
   (`konfai-port`, "In the browser", with what it asks of the app and how to try it). An app that does not run there is
   taken all the same: the pull request says which of its classes keep it out.
5. **The same results as the authors' code.** Run the authors' code untouched, at the pin, on the same development cases as the
   app and hold one to the other with `konfai-apps compare` (`konfai-port`, "Prove it"), at its defaults, then at every
   preset and every setting the app offers, moved on both sides: the same field, the same label map
   (Dice 1 per structure), the same synthetic image, or within what the authors' code changes from one run to the next
   (run it twice to know). Then read both codes side by side, from the reader to the file written (`konfai-port`, "Every
   operation"): each step is theirs, or its difference is named with what it costs, also in an app that only calls their
   tool. The numbers and the differences go in the pull request. An app that does not agree is not brought: find the stage
   that differs first.
6. **Run**, a maintainer, the test cases of every dataset it applies to, once the app is merged and the tag of its
   repository moved (CONTRIBUTING.md, "For the maintainers"): `fidopt run <method> <dataset>` on a reference machine
   (`--machine`), the GPU to itself, then review the rows and send them with
   `fidopt publish`. After a dataset is rebuilt, `fidopt run` runs its cases again by itself (PROTOCOL.md, "What is
   kept").

## Finish

Open the pull request as `docs/add-method.md`, "Open the pull request", says.
