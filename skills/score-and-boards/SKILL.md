---
name: score-and-boards
description: Change how fidopt scores registration, segmentation or synthesis, or how its boards and site show the results - a new metric, a change to an evaluation config, a new KonfAI criterion, the ranking and its uncertainty, the static site. Use when asked to add or fix a metric, to explain or check a score, to change the ranking, the tables or the leaderboards, or to build, serve or check the site.
license: Apache-2.0
---

# Scoring and boards

fidopt has three parts. **Corpus**: the datasets, their licences, truth and split (`add-dataset`).
**Methods**: porting and admitting a method (`konfai-port` in KonfAI, `add-method`, `verify-method`). **Evaluation and boards**: this skill.
It owns `fidopt/` (except what `add-dataset` names), the evaluations and the tracks' definitions in it, `tests/`, `fidopt/runners/`, README, PROTOCOL,
CONTRIBUTING, `docs/` and the site. It never edits the corpus repositories or the published
scores (`fidopt/published.py`, their one copy on Hugging Face): rescoring rows is the corpus's work (`add-dataset`).

PROTOCOL.md section 3 (scoring) and 5 (leaderboards) are the reference; this skill is the order of work.

## How a score is made

1. `fidopt run` (or `score`) stages each case for KonfAI: the method's output and the truth under group
   names (`evaluation.stage`, `stage_segmentation`, `stage_synthesis`).
2. KonfAI's evaluator runs `fidopt/evaluation/<task>.yml`. Its blocks (`streamed` in patches, `whole` on whole images,
   `groups` for derived images) name each criterion and its settings; `${labels}`, `${tolerance_mm}`, `${mask}`,
   `${dynamic_range}` are filled per dataset (`evaluation.configuration`). A criterion used twice takes an
   occurrence key (`TRE#2`, `SurfaceDice#2`).
3. KonfAI writes one report per run (`case`: `{OUTPUT:TARGET:Criterion[:label]: {case: value}}`).
   `evaluation.rows`, `rows_segmentation`, `rows_synthesis` rename its keys to the row's (`_KEYS`), and nothing else.
4. `tables.line` takes the mean of each metric over the test cases, a failed case counted as unregistered (or an
   empty map); `tables.ranked` ranks the complete lines and marks ties; `fidopt site` writes them into the page.

**Every value is KonfAI's.** A new measure, a percentile, a count, a mean that skips something: write it as a KonfAI
criterion (`konfai/metric/measure/`), in a pull request to KonfAI, never as arithmetic in `fidopt/`. Then pin the
merged commit in `pyproject.toml` for `konfai` and `konfai-apps` together, and run `pixi lock`.

## Add or change a metric

1. The KonfAI criterion, with its tests and its row in KonfAI's `docs/source/reference/components/losses-metrics.md`. KonfAI's commits are
   Conventional, imperative, under 72 characters; its pre-commit runs ruff, mypy and bandit.
2. `fidopt/evaluation/<task>.yml`: the criterion where it belongs, streamed when it can be cut into patches.
3. `fidopt/evaluation/__init__.py`: its key in `_KEYS` or in the rows function of its task.
4. `tables.METRICS` (title, +1 when higher is better); `tables.MAIN` if it can be a dataset's main measure;
   `tables.SHOWN` instead if it is shown and never ranked. The page's twin is `METRIC` in `fidopt/web/model.js`.
5. `tests/reference_scorer.py` computes it independently with SimpleITK and NumPy, and `tests/test_contracts.py`
   checks KonfAI's rows against it on a synthetic case.
6. PROTOCOL section 3: what it measures, on which voxels, its unit.

## Before changing the scorer

Gate it: score the same cases before and after, the zero field and random smooth fields on several datasets of each
task (scratch under `$FIDOPT_WORK`, GPU jobs one at a time), and compare every row value. A refactor must give
identical values (1e-12); a deliberate change must show only the values it meant to change, and the corpus then
rescores the stored rows. `fidopt table --parity` checks the Learn2Reg tasks against the organisers' own
zero-field values.

## The boards

- **Rank**: the mean of the ranks on every metric all complete lines share, minus the dataset's `unranked`. The zero
  field, a line failed on every case, an older run and a line with missing cases are shown, not ranked. A tier-2
  method (settings chosen for the task) follows the board, unranked.
- **Uncertainty**: each mean has its 95% t interval (`line["ci"]`); two neighbours are tied when a paired Wilcoxon test
  on the main measure does not separate them (`tables.separated`), and a tied line shows the places it could hold
  (`line["places"]`). Never remove this to make a board look decided.
- **Tracks** (defined in the descriptors of the datasets they rank, `"tracks"`) rank on admitted datasets only (open licence); the others are shown after
  them.
- `notes.json`, at the root of `fideus-labs/fidopt-results`, flags a line or takes a metric out of it.

## The site

`pixi run serve` writes `_build/site`, one page (the scripts of `fidopt/web/` inlined), and serves it on 127.0.0.1:8090. It also writes the pages that need no script in plain HTML at their routes (`OUT/dataset/<name>/index.html`, drawn by the
same scripts under node and set in `fidopt/web/page.html`), for agents and crawlers, with robots.txt, sitemap.xml and
llms.txt, and each of them in Markdown beside it (`index.md`, `fidopt/as_markdown.py`), which the site's Worker
(`fidopt/web/worker.mjs`, `wrangler.jsonc`) serves to a request with `Accept: text/markdown`. CI builds it as an artifact (`.github/workflows/website.yml`). A dataset's thumbnail is `<name>/thumb.webp` beside
its descriptor; a dataset without one shows its modalities. A method's picture is its app's own, `<app>/preview.webp` in the
app's repository, with `<app>/preview_input.webp` past the line; a method whose app has none shows its name. The
catalogue has one card a KonfAI app, a folder that holds its `app.json`: the configurations that run one app share its
card, which takes its name (`display_name`) and its presets from that `app.json`. A card opens its method over the
catalogue, and its page starts with the same box: its presets, its configurations and where to run each, in the
browser with KonfAI Edge, in a terminal, in Python or in 3D Slicer. After a change to the page, open it and look (the `agent-browser` skill) at a
dataset's page, a task's page and one of its leaderboards, in both themes and at phone width.
A correction of a reference is a pull request on the corpus, opened from the page under the reader's Hugging Face
account (`FIDOPT_HF_CLIENT_ID`; `docs/review.md`, "Correct a reference"; `fidopt corrections`).

## Finish

`pixi run python -m pytest -q tests` (each checkout has its own environment, `.pixi/`, with its own fidopt). Commits are Conventional and signed, without any AI attribution.
