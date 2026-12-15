---
name: evaluate-method
description: Evaluate your own method on fidopt, for registration, segmentation or synthesis - find the datasets it applies to, build their development cases, run and score it on them as often as needed, compare its settings, then get a test line and read where it stands next to the baselines. Use when asked to benchmark, evaluate, score or rank a method on fidopt, to iterate on development cases, or to compare a method with the baselines.
---

# Evaluate a method on fidopt

The loop is a handful of commands. Development cases come with their truth: run on them as often as you like, and
choose settings there. The test cases give one line at the end; never choose anything on them. Every command has
`--help`; `--json` on `datasets` and `table` is for an agent to read.

```bash
git clone https://github.com/fideus-labs/fidopt && cd fidopt
pixi install                                         # https://pixi.sh; then `pixi shell`, or `pixi run` before each command
fidopt/runners/konfai_app/setup.sh                   # KonfAI and konfai-apps, which run every app
export FIDOPT_DEV=/path/to/development FIDOPT_WORK=/path/to/scratch   # FIDOPT_WORK: a disk with room, not /tmp
```

## 1. Choose the datasets

```bash
fidopt datasets --task segmentation                  # name, task, test and development cases, licence, title
fidopt datasets --json                               # the same with anatomy, modalities, dimension and use
fidopt table --track <track> --json                  # where the baselines stand on a track (named in the descriptors, `"tracks"`)
```

The dataset's `dataset.json` holds the rest (`<name>/dataset.json` on `fideus-labs/fidopt`, or
`fideus-labs/fidopt-restrictive` for a non-commercial one): where the data comes from (`origin`, `access`), its truth,
its licence. A method never runs on a dataset its weights saw (`trained_on` in its `method.json`).

## 2. Build the development cases, and the cases to train on

```bash
fidopt get <name>                                    # its development cases, where the dataset fetches its own data
fidopt get <name> --count 50                         # more development cases, on your machine only
fidopt get <name> --train --avoid avoid.txt          # the cases to train on, into $FIDOPT_TRAIN
```

`fidopt get` works where the dataset's `prepare.py` fetches its own data (`source.fetch` in the descriptor); it prints
the licence you download the data under. It never builds a test case: their truth stays hidden. Elsewhere it says
where the data is, and the steps are by hand: the descriptor says where to download it, the docstring of the
dataset's `prepare.py`, beside its descriptor, how to call it. Then:

```bash
fidopt build <name> --from /path/to/prepared --dev                        # into $FIDOPT_DEV/<name>
fidopt build <name> --from /path/to/prepared --dev --count 50             # more development cases
fidopt build <name> --from /path/to/prepared --train --avoid avoid.txt    # the cases to train on
fidopt verify --dev <name>                                # the descriptor's development cases against their checksums
```

A dataset lists few development cases, the same for everyone. `--count N` brings them up to N on your machine, drawn
with the dataset's seed and never a test case; they are listed in `$FIDOPT_DEV/<name>/development.json`, the
descriptor untouched, and every `--dev` command takes them in. The board says how many were added, since lines on
different cases do not compare. The cases to train on are the provider's other cases: neither test nor development,
nor held out by the draw, nor in `--avoid`, the cases that share a subject with a test or development case, which
only a person can name (an empty file when none does).

Members of Fideus Labs download the built cases instead, from the corpus repository of the dataset's licence, then
link `corpus/<name>/development` to `$FIDOPT_DEV/<name>`:
`hf download fideus-labs/fidopt --repo-type dataset --include "<name>/development/*" --local-dir corpus`.

## 3. Make the method runnable

A method runs as a KonfAI app named by its `method.json` (CONTRIBUTING.md, "Add a method"); the `wrap-method` skill
writes and checks one. While they are not published, `FIDOPT_APPS=/path/to/apps` names the local folder that holds the
app, and `FIDOPT_METHODS=/path/to/methods` the one that holds `<method>/method.json`.

```bash
fidopt check <method> --gpu 0                        # its licence, then its convention on a synthetic pair
FIDOPT_DATA=$FIDOPT_DEV fidopt check <method> --on <dataset> <case> --gpu 0  # on a development case: a segmentation's or a synthesis's check
```

## 4. Iterate on the development cases

```bash
fidopt run <method> <dataset> --dev                  # runs and scores every development case, then prints their board
fidopt run <method>@<variant> <dataset> --dev        # a variant: its own settings ("set") in method.json
fidopt score <name> <dataset> --outputs DIR --dev   # results computed elsewhere, one <case>.nii.gz a case
fidopt table <dataset> --dev --json                  # the development board: every method and variant run here
```

Each `--dev` run runs its cases again, so a changed method is scored as it is now. A result computed elsewhere is a
field, a label map in the dataset's label ids or a synthetic image, on the case's grid (CONTRIBUTING.md, "Score
results computed elsewhere"). Its rows go to
`$FIDOPT_DEV/results/<machine>/`, never among the benchmark's; `--machine <label>` keeps a version as a line of its
own. To compare settings on one dataset, give each one a variant in `method.json` and run them all; over a family of
registration datasets (`"family"` in their descriptors), `fidopt tune tries.json --family <family>` runs each setting and
ranks them, an app taking each pair as `--set`; `tries.json` names them, `{"default": {"method": "<method>"}, "fast":
{"method": "<method>", "set": ["iterations=50"]}}`.
`--scout PROVIDER[:MODEL]` adds KonfAI Scout's inspection of each output, the reports beside the rows
(CONTRIBUTING.md, "Inspect results with KonfAI Scout").

## 5. Get a test line and read where it stands

- **The official board.** The maintainers run the app on the test cases, measure its time and memory, and publish
  its line: open a pull request on the apps repository of its task on Hugging Face that adds the app folder and
  `methods/<method>/method.json` (the `add-method` skill is the order of work).
- **Results computed elsewhere**: `fidopt submit <method> <dataset> --outputs DIR --server URL` sends one result per
  test case, a field, a label map or a synthetic image, to a scoring server, which answers with the means; an account
  scores a dataset three times in 30 days. No public server is open yet.

```bash
fidopt table <dataset> --json                        # the published lines, with this machine's own rows among them
```

The published lines need a Hugging Face token of a Fideus Labs member (`HF_TOKEN`): without it the board holds this
machine's rows alone, and `fidopt table` exits 1.

The published scores are read from `fideus-labs/fidopt-results` and `fideus-labs/fidopt-results-restrictive`, at
their latest revision, private for now: without access, the board shows only this machine's rows and says so.
