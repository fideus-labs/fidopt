# Working in this repository

fidopt has three parts: the corpus, the methods, and the evaluation with its boards. This is where each lives.

## What lives where

**The data and the rows measured on it**, on Hugging Face:

- The corpus, one dataset repository a license: `fideus-labs/fidopt` (an open license) and
  `fideus-labs/fidopt-restrictive` (any other). What each holds: `docs/dataset-folder.md`, "On Hugging Face";
  nothing about a dataset is outside its folder. A structure `structures.json` lacks is added there first. The built
  corpus under `$FIDOPT_DATA`.
  The corrections readers open on it as pull requests: one that is accepted is merged, and the new reference
  versioned (`fidopt corrections`, `fidopt truth`). Skill: `add-dataset`.
- The scores, one dataset repository a license as the corpus: `fideus-labs/fidopt-results` and
  `fideus-labs/fidopt-results-restrictive`, with KonfAI Scout's reports under `scout/`. The campaign publishes
  each whole line as it ends, never one with a failed case, except those past the machine's memory or the hour a case has; `notes.json` and
  each reference machine's `<machine>/machine.json` are at the root of `fideus-labs/fidopt-results`.

**The methods, the code and what it publishes**:

- `fidopt/runners/` — the runners of the apps (`app.py` for the three tasks, `serve.py` for a prompted app), which run the
  methods. Skills: `add-method`, `wrap-method`, `verify-method`, and KonfAI's `konfai-port`.
- The apps on Hugging Face, `fideus-labs/fidopt-registration`, `fidopt-segmentation`, `fidopt-synthesis`: a method is
  an app, named as konfai-apps names it, and its `app.json` says what the benchmark must know of it. At the root of each, `apps.json` names the apps kept in other repositories, each at the commit that runs, and `methods/screening.json` is the
  screening of published methods.
- `fidopt/` — `corpus/` (the datasets: reading, building and correcting them), `run/` (running and checking a method),
  `evaluation/` (the scorer), `boards/` (the published rows and the tables), `site/` and `web/` (fidopt.io). A new module
  goes into one of them: only `cli.py` stays at the root. `tests/`.
  Skill: `score-and-boards`.
- `fideus-labs/fidopt-campaign`, a private repository: one command runs what is not published yet and publishes it.
- `skills/`, `README.md`, `CONTRIBUTING.md`, `PROTOCOL.md`, `docs/`.
- `fidfab/`, a git subtree of [fidfab](https://github.com/fideus-labs/fidfab), and `.fabro/workflows/`, which
  `.fabro/sync.sh` writes from it: neither is edited here, a change goes to fidfab and comes back with
  `git subtree pull`. `docker/`: the sandbox image its runs work in (`CONTRIBUTING.md`).

A change to an interface between the parts — the run contract, the row keys, the layout of a case — is written in
`docs/` or `PROTOCOL.md` before anything relies on it; what a descriptor, an `app.json` or another declared file says,
in `fidopt/contract.json`, which `fidopt lint` checks and the documentation shows.

## Git

- Work on a branch in a worktree of your own; bring it to `main` by fast-forward, or by a merge commit when `main`
  moved. Never rebase or rewrite `main`.
- Add files by path, never `git add -A` at the root: local folders that are not the repository's sit in the same tree.
- Commits: Conventional Commits; a maintainer's are signed (`-S`) as Valentin Boussot <valentin@fideus.io> or Matt McCormick <matt@fideus.io>, a contributor's carry their own name. A commit an agent writes
  ends with its co-author trailer (`Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` for Claude), and the description of a pull request it
  opens ends with `🤖 Generated with [Claude Code](https://claude.com/claude-code)`, or its own. Push `main` when Valentin or Matt says so.
- A fidfab run (`.fidfab/run.env` is there) has no signing key: it commits without `-S`, and whoever brings its branch
  to `main` signs its commits first (`git rebase --force-rebase -S origin/main`). Its plans stay in `.fidfab/`.
- A release: the new `version` of `pyproject.toml` on `main`, then the tag `v<version>` on that commit; `publish.yml`
  runs the tests, builds it and sends it to PyPI. Tag when Valentin or Matt says so.
- Tools' own folders (`.serena/`, `.venv`) stay out of the repository.

## Writing

Natural American English, plain, for people; no verbiage, no "in progress" notes in the public files. Reports, audits and
design notes are private: they do not enter this repository.
