<p align="center">
  <img src="https://fidopt.io/logo.svg" width="180" alt="fidopt logo">
</p>

<h1 align="center">fidopt</h1>

<p align="center">
  <b>A frictionless research exchange for biomedical imaging.</b><br>
  Tune your registration, segmentation or synthesis method, or find the very best analysis method for your datasets.<br>
  Run it yourself, or let your agent query it.<br>
  The boards: <a href="https://fidopt.io">fidopt.io</a> · the documentation: <a href="https://docs.fidopt.io">docs.fidopt.io</a> · the paper: <a href="https://arxiv.org/abs/2612.48856">arXiv:2612.48856</a>
</p>

<p align="center">
  <a href="https://github.com/fideus-labs/fidopt/actions/workflows/tests.yml"><img src="https://github.com/fideus-labs/fidopt/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-0e1a42" alt="Apache 2.0"></a>
</p>

---

fidopt compares methods of biomedical image registration, segmentation and synthesis on the same images, with the same
scorer. The leaderboards are at [fidopt.io](https://fidopt.io), and every method on them can be run on your own images
with one command.

## Quick start

```bash
# Python 3.11 or later. About 15 GB, the apps' environment included
# without a GPU, add: --extra-index-url https://download.pytorch.org/whl/cpu
pip install fidopt
# the environment the methods run in, apart from fidopt's
fidopt setup
export FIDOPT_DATA=$PWD/corpus
# the datasets, and the leaderboard of one
fidopt datasets --task registration
fidopt table L2R_HippocampusMR
# a method on the development cases, then their board (seconds a pair on a CPU)
fidopt get L2R_HippocampusMR
fidopt run fideus-labs/fidopt-registration:Demons L2R_HippocampusMR --dev
fidopt table L2R_HippocampusMR --dev
# once, on the test cases: the line the leaderboards score
fidopt get L2R_HippocampusMR --test
fidopt run fideus-labs/fidopt-registration:Demons L2R_HippocampusMR
```

Already have results? `fidopt score my_method L2R_HippocampusMR --dev --outputs /path/to/fields` scores them, one file a
case: [Evaluate your method](https://docs.fidopt.io/evaluate.html).

## What fidopt does

Every paper rebuilds the data, the splits, the metrics and the baselines, each a little differently, and conclusions
change with them
([registration](https://arxiv.org/abs/2408.05839), [segmentation](https://arxiv.org/abs/2404.09556),
[synthesis](https://arxiv.org/abs/2609.29387)). fidopt does it once, for everyone:

- **One corpus.** Datasets with official splits where they exist, a random draw elsewhere, and a checksum for every
  file.
- **Two sets of cases.** Development cases to tune a method on, as often as you like, and test cases to rank it on,
  once.
- **Ground truth made or checked by people** on the main leaderboards. The others are ranked apart.
- **One scorer**, the same for every method.
- **Methods at their best.** Each one runs as its authors run it, at a fixed version, and is held to their own results.
  Settings tuned for a dataset are shown, never ranked.
- **Results that can be traced.** Each one names its method's version, its data, its machine and its date, and can be
  run again.

The leaderboards stay open: methods and datasets keep joining, and ground truths are corrected. The rules behind every
number are in [the protocol](https://docs.fidopt.io/protocol.html).

## Three tasks

| Task | A method receives | It returns | Scored against |
|---|---|---|---|
| Registration | a fixed image, a moving one to bring onto it, their modalities, masks | a displacement field | landmarks and labels: TRE, Dice, HD95, folding |
| Segmentation | an image and its modality | a label map | labels drawn by people: Dice, surface distance |
| Synthesis | an image of one modality (MR, CBCT) | the image of another (CT) | the real image, inside the body: MAE, PSNR, SSIM |

## The corpus

The [datasets](https://fidopt.io/#/datasets) are on Hugging Face, one repository a license:
[fideus-labs/fidopt](https://huggingface.co/datasets/fideus-labs/fidopt) for those open to commercial use,
[fideus-labs/fidopt-restrictive](https://huggingface.co/datasets/fideus-labs/fidopt-restrictive) for the others. Each
dataset keeps its provider's license and access terms. Images stay on their native grids: nothing is resampled.

**Training a method?** Leave out the test and development cases, the same subjects' other scans, and their copies in
other collections. The names are public, for the [open
datasets](https://huggingface.co/datasets/fideus-labs/fidopt/blob/main/partitions.json) and the
[others](https://huggingface.co/datasets/fideus-labs/fidopt-restrictive/blob/main/partitions.json).

## The methods

Every [method](https://fidopt.io/#/methods) is a KonfAI app: a folder with its code, its settings and its weights, which
`konfai-apps` runs by name. What the benchmark runs is what you run, from the command line, in 3D Slicer or, for some,
in the browser. They are on Hugging Face, one repository a task:
[registration](https://huggingface.co/fideus-labs/fidopt-registration),
[segmentation](https://huggingface.co/fideus-labs/fidopt-segmentation) and
[synthesis](https://huggingface.co/fideus-labs/fidopt-synthesis). [Use a method on your
images](https://docs.fidopt.io/read.html#using-a-method).

## For agents

Everything an agent needs is a command, and `--json` gives its answer as data. The skills of this repository walk it
through each kind of work: [what each does, and how to install them](https://docs.fidopt.io/skills.html). Without
fidopt, the [scores'](https://huggingface.co/datasets/fideus-labs/fidopt-results) Parquet tables read with pandas or
DuckDB.

## Get involved

Bring a method, a dataset, a correction or a change to the code:
[Contributing](https://docs.fidopt.io/contributing.html) says where each goes. Wrote one of these methods? Check how we
run it in its app's `app.json` and `model.py` on Hugging Face, and tell us if you would run it otherwise.

To work on fidopt itself, a clone and `pixi install` (pixi 0.87 or later) give the environment `pixi.lock` holds. `pixi
run serve` serves the leaderboards on :8090 (without pixi, `fidopt site --help` says how).

## Citation

```bibtex
@misc{boussot2026fidopt,
  title = {{FidOpt}: A frictionless research exchange for biomedical imaging},
  author = {Boussot, Valentin and McCormick, Matthew},
  year = {2026},
  eprint = {2612.48856},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2612.48856}
}
```

Name the version and the date of the boards you read, and cite the authors of the datasets and of the methods.

## Acknowledgments and license

This benchmark stands on the work of the teams who released the datasets and the methods it uses, credited in each
dataset's `dataset.json` and each method's `app.json` on Hugging Face, and on the Learn2Reg organizers' evaluation code.

The code is released under the [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) license; each dataset keeps its
own. fidopt is developed by [Fideus Labs](https://fideus.io), whose own methods compete under the same rules.
