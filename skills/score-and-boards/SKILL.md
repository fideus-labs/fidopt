---
name: score-and-boards
description: Change how fidopt scores registration, segmentation or synthesis, or how its boards and site show the results - a new metric, a change to an evaluation config, a new KonfAI criterion, the ranking and its uncertainty, the static site. Use when asked to add or fix a metric, to explain or check a score, to change the ranking, the tables or the leaderboards, or to build, serve or check the site.
license: Apache-2.0
---

# Scoring and boards

This skill covers the evaluation and its boards: `fidopt/` (except what `add-dataset` and `add-method` name), its
evaluations, `tests/`, README, PROTOCOL, CONTRIBUTING, `docs/` and the site. It never edits the corpus repositories or
the published scores (`fidopt/boards/published.py`, their one copy on Hugging Face): the maintainers score those again.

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
criterion (`konfai/metric/measure/`), in a pull request to KonfAI, never as arithmetic in `fidopt/`. Once
KonfAI releases it, take that version in `pyproject.toml` for `konfai` and `konfai-apps` together, and run `pixi lock`.

## Add or change a metric

1. The KonfAI criterion: one it has already (`docs/source/reference/components/losses-metrics.md` in KonfAI lists them), or
   a new one with its tests and its row in that list. KonfAI's commits are
   Conventional, imperative, under 72 characters; its pre-commit runs ruff, mypy and bandit.
2. `fidopt/evaluation/<task>.yml`: the criterion where it belongs, streamed when it can be cut into patches.
3. `fidopt/evaluation/__init__.py`: its key in `_KEYS` or in the rows function of its task.
4. `tables.METRICS` (title, +1 when higher is better); `tables.MAIN` if it can be a dataset's main measure;
   `tables.SHOWN` instead if it is shown and never ranked. `published.NUMBERS`, the measures of a row: its column in the
   results, the API and the cases on the site. The page's twins are `METRIC`, `MEANS` (its legend) and `SHOWN` (why it is
   not ranked) in `fidopt/web/model.js`; `fidopt/site/api.py` names the measures in words.
   A structure's measure has its place in the list `per_structure` holds for each, and is also averaged in
   `tables.on_own`, for a method that writes some structures only; one that a structure left out does not worsen, as
   HD95, is never ranked (`unranked` in `corpus.descriptor`).
5. `tests/test_contracts.py` checks KonfAI's rows on a synthetic case against an independent computation with SimpleITK
   and NumPy: `tests/reference_scorer.py` for a registration, the test's own for another task.
6. PROTOCOL section 3: what it measures, on which voxels, its unit.

## Before changing the scorer

Gate it: score the same cases before and after, on several datasets of each task (scratch under `$FIDOPT_WORK`, GPU jobs
one at a time), and compare every row value: `fidopt run identity <dataset> --dev`, and `fidopt score --dev` on random
smooth fields, on label maps or images made from the reference (moved by a voxel, a structure left out). Both score every
case again each time. A refactor must give identical values (1e-12); a deliberate change must show only the values it
meant to change. The published rows keep the old rule until the maintainers score them again: the pull request says how
many of them it touches. `fidopt table --parity` compares the published zero field of the Learn2Reg tasks with the
organizers' own: it scores nothing.

## The boards

How lines are ranked, tied, grouped in tracks and noted is PROTOCOL.md section 5. In the code, each mean's interval
is `line["ci"]`, the paired test between two lines `tables.separated`, and the places a tied line could hold
`line["places"]`. Never remove this to make a board look decided.

## The site

`pixi run serve` writes `_build/site` and serves it on 127.0.0.1:8090 (without pixi: `fidopt site --help`). What it
writes, for readers, agents and crawlers, and where each picture comes from is the docstring of `fidopt/site/__init__.py`. After
a change to the page, open it in a browser and look at a dataset's page, a task's page and one of its
leaderboards, in both themes and at phone width.

## Finish

`pixi run python -m pytest -q tests` (each checkout has its own environment, `.pixi/`, with its own fidopt): some ten minutes,
`test_contracts.py` for the scores and the boards, `test_site.py` for the page and the API, `test_docs.py` for the
documentation. Commits are Conventional and signed, as `AGENTS.md` says.
