<p align="center">
  <img src="https://fidopt.io/logo.svg" width="180" alt="fidopt logo">
</p>

<h1 align="center">fidopt</h1>

<p align="center">
  <b>A frictionless research exchange for biomedical imaging.</b><br>
  Tune your registration, segmentation or synthesis method, or find the very best analysis method for your datasets.<br>
  Run it yourself, or let your agent query it.<br>
  The boards: <a href="https://fidopt.io">fidopt.io</a> · the documentation: <a href="https://docs.fidopt.io">docs.fidopt.io</a>
</p>

<p align="center">
  <a href="https://github.com/fideus-labs/fidopt/actions/workflows/tests.yml"><img src="https://github.com/fideus-labs/fidopt/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-0e1a42" alt="Apache 2.0"></a>
</p>

---

## The problem

To compare a new method with the state of the art, a researcher downloads a dozen datasets, writes the preprocessing,
picks the splits, reimplements the metrics, and runs the baselines, usually with less care than the new method gets.
Every paper does this again, and every paper does it a little differently. The result is well documented: in
registration, baselines are under-reported by several Dice points and conclusions flip with the evaluation set
([Jena et al., NeurIPS 2024](https://arxiv.org/abs/2408.05839)); in segmentation, most claimed improvements over
U-Net vanish once the baseline is configured properly
([Isensee et al., MICCAI 2024](https://arxiv.org/abs/2404.09556)); in synthesis, voxel-wise scores against a
registered reference reward the registration convention, and registration alone produces errors the size of a
winning challenge entry ([Boussot et al., 2026](https://arxiv.org/abs/2609.29387)). Challenges fix this for one task
and one round, on one dataset, then close, and what wins them is tuned to that dataset.

David Donoho calls this in-principle reproducibility: after careful reading, and past the steps a paper leaves out,
someone can eventually get roughly the same result, so results are doubted more often than they are built on
([Donoho, Harvard Data Science Review 2024](https://doi.org/10.1162/99608f92.b91339ef)). He credits the pace of
empirical machine learning to something stronger, frictionless reproducibility: three practices that come together as
open services, each artifact a line of code away. Data is shared. Code is shared, and the whole workflow re-executes.
Challenges fix a task and a metric, with a public leaderboard. Take one away and the effect is blocked: no common data,
no code to build on, or no defined task to improve on. Where a community adopts all three, a frictionless research
exchange forms: people bring code, data and results, take code, data and ideas, and the leaderboard tells everyone what
works. Biomedical imaging has all three practices, but rarely together, and rarely without friction.

This matters more now that experiments are run by agents. When reproducing a result takes no human effort, a script
can do all of it. An agent that develops a method should be able to ask a trusted service how good it is, and iterate,
the way a person submits to a challenge, but in a loop.

## What fidopt does

fidopt is built to be that exchange for biomedical image registration, segmentation and synthesis. It puts the three
practices in one place: a corpus built once, every method ported to a KonfAI app that gives its authors' results and
that anyone can run again, and
challenges that do not close, with one scorer and public leaderboards. It takes the whole evaluation off your hands and
keeps it the same for everyone.

- **One corpus, built once.** Datasets for registration, segmentation and synthesis, counted on
  [fidopt.io](https://fidopt.io/#/datasets), with official splits where they exist and a seeded draw elsewhere, a checksum for every file, no image in two datasets, and every pair aligned the same way for every
  method. You fetch cases; you do not prepare data.
- **Ground truth made by people.** Every main track is scored on labels or landmarks that experts drew, placed or
  checked. Labels produced by a network, and deformations we made ourselves, are ranked apart and say so.
- **One evaluation.** The same scorer for every method, computing the Learn2Reg metrics like the organisers' code
  (PROTOCOL.md says where it differs) and checked against their zero-displacement submission. You never reimplement a
  metric.
- **Baselines at their best.** Each baseline is a KonfAI app at a pinned version, held to its authors' own results and
  compared line by line with its official configuration. Authors are invited to check how their method runs.
- **A test apart, an open development set.** Development cases come with their ground truth, to iterate on as often as you
  like. The test cases and their ground truth are published with the corpus, as most providers publish theirs: keeping a
  method off the test cases is, as on any public dataset, its authors' part.
- **Every number traceable, everything in the open.** A result records the method version, the corpus checksums,
  the machine and the date; the protocol and the evaluation code are in this repository, each dataset's recipe beside
  its data on Hugging Face. Anything on a leaderboard can be questioned, and reproduced.
- **More methods, more datasets.** Since the pipeline is ours, you compare with every baseline on every dataset of
  the corpus in the time it used to take to set up one.
- **Tuning in plain sight.** Defaults compete with defaults; settings chosen for a task are a separate line, shown
  next to the board and never ranked with it. Across the datasets, how much a method owes to one dataset shows.
- **Methods you can reuse.** A method on the official board is a KonfAI app, published with its line: see below.

Not all the friction is gone: each dataset keeps its provider's licence and access terms. The published boards are at
[fidopt.io](https://fidopt.io).

## Three tasks, one set of contracts

| Task | A method receives | It returns | Scored against |
|---|---|---|---|
| Registration | a fixed and a moving image, their modalities, masks | a displacement field | landmarks and labels: TRE, Dice, HD95, folding |
| Segmentation | an image and its modality | a label map | labels drawn by people: Dice, surface distance |
| Synthesis | an image of one modality (MR, CBCT) | the image of another (CT) | the real image: MAE, SSIM, then segmentation and dose computed on the synthetic image |

Segmentation and synthesis reuse the registration machinery: the same descriptors, the same run contract, the same
boards.

## Publish your method, and let people use it

A method that enters the official board comes as a [KonfAI](https://github.com/fideus-labs/KonfAI) app: a
`Prediction.yml`, the weights, an `app.json`. We run it, score it, and, if its licence and its authors allow,
publish it next to its line. From there it runs wherever KonfAI runs, with the same command: the command line,
3D Slicer through SlicerKonfAI, and the browser on WebGPU through KonfAI's Rust engine. The exchange is also the
place where methods are found and used.

## For agents

Everything an agent needs is a command: list the problems (`fidopt datasets --json`), build the development cases, get
scored on them as often as needed (`fidopt run <method> <dataset> --dev`, `fidopt table <dataset> --dev --json`),
bring the method as a KonfAI app, which the maintainers run on the test cases once it is published, and read where
it stands next to the baselines; the `evaluate-method`
skill walks that loop. `fidopt table <dataset> --json` gives the board: the published scores, read from the [results'
one copy](https://huggingface.co/datasets/fideus-labs/fidopt-results) at its latest revision, with the agent's own
unpublished runs among them. Without fidopt, its Parquet tables read with pandas or DuckDB. Skills (`skills/`: [how to install them](https://docs.fidopt.io/skills.html)) follow fidopt's three parts. The corpus: `add-dataset` adds a
dataset, from its licence to its independent review; `correct-reference` proposes a correction of a reference. The methods: `add-method` adds a published method, from its
licences and training data to its rows; KonfAI's
[`konfai-port`](https://github.com/fideus-labs/KonfAI/blob/main/.claude/skills/konfai-port/SKILL.md) ports it and proves the port gives the authors' results; `wrap-method` makes an app of a tool that cannot be ported; `verify-method` reviews a method before it joins,
its licence, its convention, its pins, its settings against the authors' own. The evaluation: `score-and-boards`
changes a metric, the ranking or the site.

## The corpus

Every dataset is rebuilt from its provider's files and checked file by file (`fidopt verify`). Its test and
development case names are public in the
[partition manifest](https://huggingface.co/datasets/fideus-labs/fidopt/blob/main/partitions.json): leave them out of training,
along with the same subjects' other scans and their copies in other collections. Development cases are for tuning,
test cases for the final evaluation.

A dataset reserves 10% of its independent subjects for testing, at least 10 and at most 30, or keeps its provider's
released test split whole, and as many again for development. Images stay on their native grids: nothing is
resampled. Sources with a single subject are kept as
[examples](https://huggingface.co/datasets/fideus-labs/fidopt/tree/main/examples), outside the benchmark.

The corpus lives on Hugging Face, one repository a licence, never mixed: the datasets open to commercial use in
[fideus-labs/fidopt](https://huggingface.co/datasets/fideus-labs/fidopt), those for non-commercial research in
`fideus-labs/fidopt-restrictive`. Each dataset is a folder there: its descriptor, its licence (`LICENSE.md`), its
`prepare.py`, its checksums and its thumbnail, and its built cases, development and test, their ground truth included, to
download or to build again from the original downloads with `fidopt build`. Each dataset keeps its own licence: the
official board ranks the datasets open to commercial use, the research board every dataset. Tracks outside biomedical
imaging (scenes, plants) are kept as generic 2D registration problems and ranked apart. The datasets, track by track,
are listed on [fidopt.io](https://fidopt.io) and in the card of each repository.

## The baselines


Every baseline is a [KonfAI app](https://huggingface.co/fideus-labs/fidopt-registration), and the app is all there is:
what the benchmark runs is what you run. A method is first ported to KonfAI, at a pinned version (the network weights
checked against their hash), and joins once its app gives the same results as the authors' own code. Its settings are in
its `Prediction.yml`, what runs and how to cite it in its `app.json`.

The benchmark runs the port, not the authors' code (a tool that cannot be ported is called from inside its app,
under the same contract). Every method then has one contract: the same inputs, a result in
the same convention and on the same grid, read by the same scorer. Every method's time and memory are measured by one
engine, so they compare. KonfAI streams a volume by patches within the machine's memory, a gain in the engine speeds up
every method at once, and each app runs the same from the command line, in 3D Slicer or in a web browser, with no
environment of its own to install. The port is what lets a method be run by anyone, anywhere, and compared fairly.

Segmentation baselines are KonfAI apps too, their labels matched with each dataset's structures by name
([fidopt-segmentation](https://huggingface.co/fideus-labs/fidopt-segmentation)), and so are synthesis baselines
([fidopt-synthesis](https://huggingface.co/fideus-labs/fidopt-synthesis)). Every baseline, with its licence and its
line on the boards, is listed on [fidopt.io](https://fidopt.io).

A registration app runs with konfai-apps, which `pip install fidopt` installs,
`konfai-apps infer fideus-labs/fidopt-registration:ANTs_SyN -i fixed.nii.gz -i moving.nii.gz -o out`;
`fidopt run fideus-labs/fidopt-registration:ANTs_SyN <dataset>` runs it through the benchmark, as the boards' line of
that name: a method is named as `konfai-apps` names its app.

## Quick start

```bash
# fidopt brings torch with CUDA (about 6 GB); on a machine without a GPU, install the CPU build first:
#   pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install fidopt
# KonfAI and konfai-apps, which run every app, in their own venv (about 1.5 GB, its own torch;
# TORCH_INDEX=https://download.pytorch.org/whl/cpu before it without a GPU)
fidopt setup
# the datasets, and a leaderboard with the published rows
fidopt datasets --task registration
fidopt table L2R_ThoraxCBCT
# a method on images of yours
konfai-apps infer fideus-labs/fidopt-registration:ConvexAdam_MIND -i fixed.nii.gz -i moving.nii.gz -o out --gpu 0
# a dataset's test cases, as the corpus repository keeps them built, checked against their checksums
hf download fideus-labs/fidopt --repo-type dataset --include "L2R_ThoraxCBCT/test/*" --local-dir corpus
export FIDOPT_DATA=$PWD/corpus-test && mkdir -p $FIDOPT_DATA
ln -s "$PWD/corpus/L2R_ThoraxCBCT/test" "$FIDOPT_DATA/L2R_ThoraxCBCT"
fidopt verify L2R_ThoraxCBCT
# the same app on every test pair, scored as the boards' line; then its leaderboard, your rows among the published ones
fidopt run fideus-labs/fidopt-registration:ConvexAdam_MIND L2R_ThoraxCBCT
fidopt table L2R_ThoraxCBCT
```

To work on fidopt itself, a clone and `pixi install` give the environment `pixi.lock` holds; `pixi run serve` serves the
leaderboards on :8090.

Already have results? `fidopt score my_method L2R_ThoraxCBCT --dev --outputs /path/to/fields` scores them on the
development cases: fields, label maps or synthetic images, one file a case
([Evaluate your method](https://docs.fidopt.io/evaluate.html)). The rules behind every number are in
[the protocol](https://docs.fidopt.io/protocol.html).

## Get involved

- **Bring your method.** Ported to a KonfAI app and checked by one command, it runs on every leaderboard it
  applies to. See [Add a method](https://docs.fidopt.io/add-method.html).
- **Bring a dataset.** A public dataset with a ground truth people made is welcome, especially for anatomies and
  modalities the corpus lacks: a pull request on the corpus repository of its licence on Hugging Face
  ([Add a dataset](https://docs.fidopt.io/add-dataset.html)).
- **Wrote one of these methods?** Check how we run it in its app's `app.json` and `model.py` on Hugging Face.
  If it differs from how you would run it, tell us: we want every baseline at its best.
- **Spotted a problem?** Open an issue. Every number can be traced back, so every number can be questioned.

## Acknowledgements

This benchmark stands on the work of the teams who released the datasets and the methods it uses, credited in each
dataset's `dataset.json` and each method's `app.json` on Hugging Face, and on the Learn2Reg organisers' evaluation
code.

## Status and licence

The code is released under the
[Apache 2.0](LICENSE) licence; each dataset keeps its own. fidopt is developed by
[Fideus Labs](https://fideus.io), whose own methods compete under the same rules.
