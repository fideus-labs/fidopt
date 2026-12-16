---
name: evaluate-method
description: Evaluate your own method on fidopt, for registration, segmentation or synthesis - find the datasets it applies to, build their development cases, run and score it on them as often as needed, compare its settings, then get a test line and read where it stands next to the baselines. Use when asked to benchmark, evaluate, score or rank a method on fidopt, to iterate on development cases, or to compare a method with the baselines.
---

# Evaluate a method on fidopt

The loop is a handful of commands. Development cases come with their truth: run on them as often as you like, and
choose settings there. The test cases give one line at the end, once the method is published; an agent never chooses anything on them. Every command has
`--help`; `--json` on `datasets` and `table` is for an agent to read.

```bash
git clone https://github.com/fideus-labs/fidopt && cd fidopt
# https://pixi.sh; then `pixi shell`, or `pixi run` before each command
pixi install
# KonfAI and konfai-apps, which run every app
fidopt/runners/konfai_app/setup.sh
# FIDOPT_WORK: a disk with room, not /tmp
export FIDOPT_DEV=/path/to/development FIDOPT_WORK=/path/to/scratch
```

## 1. Choose the datasets

```bash
# name, task, test and development cases, licence, title
fidopt datasets --task segmentation
# the same with anatomy, modalities, dimension and use
fidopt datasets --json
# where the baselines stand on a track (named in the descriptors, `"tracks"`)
fidopt table --track <track> --json
```

The dataset's `dataset.json` holds the rest (`<name>/dataset.json` on `fideus-labs/fidopt`, or
`fideus-labs/fidopt-restrictive` for a non-commercial one): where the data comes from (`origin`, `access`), its truth,
its licence. A method never runs on a dataset its weights saw (`trained_on` in its `method.json`).

## 2. Build the development cases, and the cases to train on

```bash
# its development cases, where the dataset fetches its own data
fidopt get <name>
# more development cases, on your machine only
fidopt get <name> --count 50
# the cases to train on, into $FIDOPT_TRAIN
fidopt get <name> --train --avoid avoid.txt
```

`fidopt get` works where the dataset's `prepare.py` fetches its own data (`source.fetch` in the descriptor); it prints
the licence you download the data under. It never builds a test case, so that none is tuned on. Elsewhere it says
where the data is, and the steps are by hand: the descriptor says where to download it, the docstring of the
dataset's `prepare.py`, beside its descriptor, how to call it. Then:

```bash
# into $FIDOPT_DEV/<name>
fidopt build <name> --from /path/to/prepared --dev
# more development cases
fidopt build <name> --from /path/to/prepared --dev --count 50
# the cases to train on
fidopt build <name> --from /path/to/prepared --train --avoid avoid.txt
# the descriptor's development cases against their checksums
fidopt verify --dev <name>
```

A dataset lists few development cases, the same for everyone. `--count N` brings them up to N on your machine, drawn
with the dataset's seed and never a test case; they are listed in `$FIDOPT_DEV/<name>/development.json`, the
descriptor untouched, and every `--dev` command takes them in. The board says how many were added, since lines on
different cases do not compare. The cases to train on are the provider's other cases: neither test nor development,
nor held out by the draw, nor in `--avoid`, the cases that share a subject with a test or development case, which
only a person can name (an empty file when none does).

The built cases can be downloaded instead, from the corpus repository of the dataset's licence: then
link `corpus/<name>/development` to `$FIDOPT_DEV/<name>`:
`hf download fideus-labs/fidopt --repo-type dataset --include "<name>/development/*" --local-dir corpus`.

## 3. Make the method runnable

A method runs as a KonfAI app named by its `method.json` ([Add a method](../../../docs/add-method.md)); KonfAI's
[`konfai-port`](https://github.com/fideus-labs/KonfAI/blob/main/.claude/skills/konfai-port/SKILL.md) skill ports one, `wrap-method` wraps a tool that cannot be ported. While they are not published, `FIDOPT_APPS=/path/to/apps` names the local folder that holds the
app, and `FIDOPT_METHODS=/path/to/methods` the one that holds `<method>/method.json`.

```bash
# its licence, then its convention on a synthetic pair
fidopt check <method> --gpu 0
# on a development case: a segmentation's or a synthesis's check
FIDOPT_DATA=$FIDOPT_DEV fidopt check <method> --on <dataset> <case> --gpu 0
```

## 4. Iterate on the development cases

```bash
# runs and scores every development case, then prints their board
fidopt run <method> <dataset> --dev
# a variant: its own settings ("set") in method.json
fidopt run <method>@<variant> <dataset> --dev
# results computed elsewhere, one <case>.nii.gz a case
fidopt score <name> <dataset> --outputs DIR --dev
# the development board: every method and variant run here
fidopt table <dataset> --dev --json
```

Each `--dev` run runs its cases again, so a changed method is scored as it is now. A result computed elsewhere is a
field, a label map in the dataset's label ids or a synthetic image, on the case's grid ("Results computed
elsewhere", `docs/evaluate.md`). Its rows go to
`$FIDOPT_DEV/results/<machine>/`, never among the benchmark's; `--machine <label>` keeps a version as a line of its
own. To compare settings on one dataset, give each one a variant in `method.json` and run them all; over a family of
registration datasets (`"family"` in their descriptors), `fidopt tune tries.json --family <family>` runs each setting and
ranks them, an app taking each pair as `--set`; `tries.json` names them, `{"default": {"method": "<method>"}, "fast":
{"method": "<method>", "set": ["iterations=50"]}}`.
`--scout PROVIDER[:MODEL]` adds KonfAI Scout's inspection of each output, the reports beside the rows
([Review results and references](../../../docs/review.md)).

## 5. Get a test line and read where it stands

**An agent never chooses anything on the test cases.** They are public with their truth, so nothing stops it: this
is a rule. Every `run` and `score` of the loop above takes `--dev`; never read a test case's score to choose anything.

The test line comes from two pull requests on Hugging Face. First the method: its app folder and
`methods/<method>/method.json` on the apps repository of its task (the `add-method` skill is the order of work). Once
it is merged, run the published method on the test cases once, as it is, and propose its rows on the scores'
repository; a maintainer runs a few of its cases again before publishing them as your line:

```bash
# the test cases, from the corpus repository of the dataset's licence (fidopt get builds none), each linked as
# $FIDOPT_DATA/<dataset>; fidopt verify checks them against the dataset's checksums
hf download fideus-labs/fidopt --repo-type dataset --include "<dataset>/test/*" --local-dir corpus
export FIDOPT_DATA=$PWD/data && mkdir -p data && ln -s ../corpus/<dataset>/test data/<dataset>
fidopt verify <dataset>
# in one shell, with none of FIDOPT_METHODS, FIDOPT_APPS and FIDOPT_RESULTS set
fidopt run <method> <dataset>
fidopt publish --pr
```

It is then read beside the others:

```bash
# the published lines, with this machine's own rows among them
fidopt table <dataset> --json
```

The published scores are read from `fideus-labs/fidopt-results` and `fideus-labs/fidopt-results-restrictive`, at
their latest revision: where they cannot be read, the board holds this machine's rows alone, says so, and
`fidopt table` exits 1.
