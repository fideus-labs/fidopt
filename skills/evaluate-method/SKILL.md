---
name: evaluate-method
description: Evaluate your own method on fidopt, for registration, segmentation or synthesis - find the datasets it applies to, build their development cases, run and score it on them as often as needed, compare its settings, then bring it and read where it stands next to the baselines. Use when asked to benchmark, evaluate, score or rank a method on fidopt, to iterate on development cases, or to compare a method with the baselines.
license: Apache-2.0
---

# Evaluate a method on fidopt

The loop is a handful of commands, on your machine: nothing is sent. Development cases come with their ground truth: run
on them as often as you like, and choose settings there. The test cases give one line at the end.

**Nothing is chosen on the test cases**, by a person or by an agent. They are public with their ground truth, so nothing
prevents it: this is a rule. Every `run` and `score` of the loop takes `--dev`; never read a test case's score to choose
anything.

**The shortest way, without an app:** compute your results your own way on the development cases, then `fidopt score`
scores them ("Results computed elsewhere", in `docs/evaluate.md`). Steps 1 and 2 are the same.

Every command has `--help`; `--json` on `datasets` and `table` is for an agent to read.

```bash
# about 15 GB with the methods' environment; without a GPU, less: add
#   --extra-index-url https://download.pytorch.org/whl/cpu
pip install fidopt
# the environment the methods run in, apart from fidopt's (not needed to score results of your own)
fidopt setup
# FIDOPT_WORK: a disk with room, not /tmp
export FIDOPT_DATA=/path/to/corpus FIDOPT_WORK=/path/to/scratch
```

## 1. Choose the datasets

```bash
# name, task, region and modalities, test and development cases, size of both, licence, title
fidopt datasets --task segmentation
# those whose labels hold a structure
fidopt datasets --task segmentation --structure spleen
# the same, with the dimension, the use and the tracks
fidopt datasets --json
# the tracks (groups of datasets), then where the baselines stand on one
fidopt table --track
fidopt table --track <track> --json
```

The dataset's `dataset.json` holds the rest (`<name>/dataset.json` on `fideus-labs/fidopt`, or
`fideus-labs/fidopt-restrictive` for a non-commercial one): where the data comes from (`origin`, `access`), its truth,
its licence. A method never runs on a dataset its weights saw (`trained_on` in its `app.json`). A segmentation that writes
some of a dataset's structures is scored on those, and ranked only among lines scored on the same ones: elsewhere it is
shown under the ranking, structure by structure beside the others ([the protocol](https://docs.fidopt.io/protocol.html), "Rank").

## 2. Build the development cases, and the cases to train on

```bash
# its development cases, as the corpus repository keeps them built (or fetched and built where it does not)
fidopt get <name>
# more development cases, on your machine only
fidopt get <name> --count 50
# the cases to train on, into $FIDOPT_DATA/<name>/train
fidopt get <name> --train --avoid avoid.txt
```

Cases go to `$FIDOPT_DATA/<name>/development/` and `train/`, the test cases (`fidopt get <name> --test`) to `test/`, as
the corpus repository lays them out. It never builds a test case. What else the repository does not hold, `fidopt get` builds where the dataset's
`prepare.py` fetches its own data (`source.fetch` in the descriptor), printing the licence you download the data under.
Elsewhere it says where the data is, and the steps are by hand: the descriptor says where to download it, the docstring of the
dataset's `prepare.py`, beside its descriptor, how to call it. Then:

```bash
# into $FIDOPT_DATA/<name>/development
fidopt build <name> --from /path/to/prepared --dev
# more development cases
fidopt build <name> --from /path/to/prepared --dev --count 50
# the cases to train on
fidopt build <name> --from /path/to/prepared --train --avoid avoid.txt
# the descriptor's development cases against their checksums
fidopt verify --dev <name>
```

A dataset lists few development cases, the same for everyone. `--count N` brings them up to N on your machine, drawn
with the dataset's seed and never a test case; they are listed in `$FIDOPT_DATA/<name>/development.json`, the
descriptor untouched, and every `--dev` command takes them in. The board says how many were added, since lines on
different cases do not compare. The cases to train on are the provider's other cases: neither test nor development,
nor held out by the draw, nor in `--avoid`, the cases that share a subject with a test or development case, which
only a person can name (an empty file when none does).

## 3. Make the method runnable

A method is a KonfAI app, named as `konfai-apps` names it, `<repository>:<App>`, its `app.json` saying what the
benchmark must know of it ([Add a method](https://docs.fidopt.io/add-method.html)); KonfAI's
[`konfai-port`](https://github.com/fideus-labs/KonfAI/blob/main/.claude/skills/konfai-port/SKILL.md) skill ports one, `wrap-method` wraps a tool that cannot be ported. While it is not published, `FIDOPT_APPS=/path/to/apps` names the local folder that holds the
app ([Environment variables](https://docs.fidopt.io/environment.html)).

```bash
# its licence, then a registration's convention on a synthetic pair
fidopt check <method>
# on a development case: a segmentation's or a synthesis's check
fidopt check <method> --on <dataset> <case>
```

Only OK passes ([Add a method](https://docs.fidopt.io/add-method.html), "Check and run"). It says the result is read right,
not that a port gives its authors' result: `konfai-apps compare` holds one to the other.

## 4. Iterate on the development cases

A registration pair is already aligned: run only the deformable stage, no search for the position. The published scores
are on the test cases, so on the development board you stand beside what was run here: run a published method there too.

```bash
# a published method of the dataset's task, to compare with (fidopt table <dataset> names them); of a registration, say
fidopt run fideus-labs/fidopt-registration:Demons <dataset> --dev
# runs and scores every development case, then prints their board
fidopt run <method> <dataset> --dev
# a preset of the app: its own settings ("presets" in app.json)
fidopt run <method>#<preset> <dataset> --dev
# another set of settings, a line of its own
fidopt run <method> <dataset> --dev --set iterations=50
# results computed elsewhere, one <case>.nii.gz a case
fidopt score <name> <dataset> --outputs DIR --dev
# the development board: every method and preset run here
fidopt table <dataset> --dev --json
# a segmentation's Dice on each structure, line by line
fidopt table <dataset> --dev --structures
```

Each `--dev` run runs its cases again, so a changed method is scored as it is now; `fidopt run --help` says where the
rows go; delete a method's file there to take it off the board, with the line of each of its settings. The first run also scores "no registration", or the source as
given, the line every other is read against. A rank is among the lines of the board, so a new line can move the others. To compare settings,
run each one with `--set NAME=VALUE`, a parameter of its model or a key of its config by its dotted path
(`konfai-apps show <app>` lists them with their defaults; an app of `FIDOPT_APPS` by its folder), then read the
development board, where every line is ranked.

## 5. Bring it and read where it stands

Bring the method as a pull request on Hugging Face, its app folder and its `app.json` saying what the benchmark must
know of it, on the apps repository of its task (the `add-method` skill is the order of work); once it is merged, the
maintainers run it on the test cases. To see where it would stand before,
run it on the test cases once, at the end, as it is (`fidopt run <method> <dataset>`): its rows stay on this machine.
They are read beside the published lines:

```bash
# the published lines, with this machine's own rows among them
fidopt table <dataset> --json
```

The published scores are read from `fideus-labs/fidopt-results` and `fideus-labs/fidopt-results-restrictive`, at
their latest revision: where they cannot be read, the board holds this machine's rows alone, says so, and
`fidopt table` exits 1.
