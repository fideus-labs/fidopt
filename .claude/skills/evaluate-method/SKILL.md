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
python3 -m venv .venv && .venv/bin/pip install -e .
methods/konfai_app/setup.sh                          # KonfAI and konfai-apps, which run every app
export FIDOPT_DATA=/path/to/test FIDOPT_DEV=/path/to/development
```

## 1. Choose the datasets

```bash
fidopt datasets --task segmentation                  # name, task, test and development cases, licence, title
fidopt datasets --json                               # the same with anatomy, modalities, dimension and use
fidopt table --track <track> --json                  # where the baselines stand on a track of datasets/tracks.json
```

`datasets/<name>/dataset.json` holds the rest: where the data comes from (`origin`, `access`), its truth, its
licence. A method never runs on a dataset its weights saw (`trained_on` in its `method.json`).

## 2. Build the development cases

```bash
fidopt get <name> --dev                              # downloads, prepares and builds them, where the dataset allows it
fidopt get <name> --dev --development 50             # and more of them, on your machine only (below)
```

`fidopt get` works where the dataset's `prepare.py` fetches its own data (`source.fetch` in the descriptor); it prints
the licence you download the data under. Elsewhere it says where the data is, and the steps are by hand: the descriptor says where to download it, the docstring of `datasets/<name>/prepare.py`
how to call it on the development cases the descriptor lists (`development`). Then:

```bash
fidopt build <name> --from /path/to/prepared --dev   # into $FIDOPT_DEV/<name>
fidopt verify --dev <name>                           # every file against the recorded checksums
```

A dataset lists few development cases, the same for everyone. For more, on your machine only, prepare more of the
provider's cases into the same folder (never a test patient's other scans) and ask for a number, or let
`fidopt get --dev --development N` do both:

```bash
fidopt build <name> --from /path/to/prepared --dev --development 50   # drawn with the dataset's seed, never a test case
```

They are listed in `$FIDOPT_DEV/development.json`, and every `--dev` command takes them in; the board says how many
were added, since lines on different cases do not compare.

Members of Fideus Labs download the built copy instead, then link `corpus/<name>/development` to `$FIDOPT_DEV/<name>`:
`hf download fideus-labs/fidopt --repo-type dataset --include "<name>/development/*" --local-dir corpus`. The test
cases are built the same way without `--dev`, into `$FIDOPT_DATA`.

## 3. Make the method runnable

A method runs as a KonfAI app named by `methods/<method>/method.json` (CONTRIBUTING.md, "Add a method"); the
`wrap-method` skill writes and checks one. While the app is not published, `FIDOPT_APPS=/path/to/apps` names the
local folder that holds it.

```bash
fidopt check <method> --gpu 0                        # its licence, then its convention on a synthetic pair
fidopt check <method> --on <dataset> <case> --gpu 0  # on a real case: the check of a segmentation or a synthesis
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
registration datasets (`datasets/families.json`), `fidopt tune <method> --family <family> --try default=
--try fast="iterations=50"` runs each setting and ranks them, an app taking each pair as `--set`.
`--scout PROVIDER[:MODEL]` adds KonfAI Scout's inspection of each output, the reports beside the rows
(CONTRIBUTING.md, "Inspect results with KonfAI Scout").

## 5. Get a test line and read where it stands

- **The official board.** The maintainers run the app on the test cases, measure its time and memory, and publish
  its line: open a pull request that adds `methods/<method>/` (the `add-method` skill is the order of work).
- **Results computed elsewhere**: `fidopt submit <method> <dataset> --outputs DIR --server URL` sends one result per
  test case, a field, a label map or a synthetic image, to a scoring server, which answers with the means; an account
  scores a dataset three times in 30 days. No public server is open yet.

```bash
fidopt table <dataset> --json                        # the published lines, with this machine's own rows among them
```

The published scores are read from `fideus-labs/fidopt-results`, private for now: without access, the board shows
only this machine's rows and says so.
