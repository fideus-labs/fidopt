# Working in this repository

Two agents work here at once, in one clone, on one `main`. Each owns a part; nobody edits the other's.

## Who owns what

fidopt has three parts. **The corpus agent** owns the corpus; **the platform agent** owns the methods and the
evaluation.

**The corpus agent** owns the data and the rows measured on it:

- The corpus on Hugging Face, one dataset repository a licence: `fideus-labs/fidopt` (`"use": "open"`) and
  `fideus-labs/fidopt-restrictive` (`"use": "non-commercial"`). Each dataset's folder: its descriptor (`dataset.json`,
  including `truth.labels`, `spdx`, `use`, the draw, the layout), `LICENSE.md`, `prepare.py`, checksums, `alignment/`,
  `transforms/`, `thumb.webp` and its built cases, nothing about a dataset outside its folder (its tracks and family
  are in its descriptor); at the root of each repository, the card and `partitions.json` (`hf_card.py`), and of
  `fideus-labs/fidopt`, the screening lists and `truth_tools.json`. The built corpus under `$FIDOPT_DATA`.
  The corrections readers open on it as pull requests: it merges one it accepts and versions the new reference
  (`fidopt corrections`, `fidopt truth`). Skill: `add-dataset`.
- The scores, one dataset repository a licence as the corpus: `fideus-labs/fidopt-results` and
  `fideus-labs/fidopt-results-restrictive`, with KonfAI Scout's reports under `scout/`. It reviews the rows the
  methods part hands it and sends them with `fidopt publish`; `notes.json` and each reference machine's
  `<machine>/machine.json` are at the root of `fideus-labs/fidopt-results`.

**The platform agent** owns the methods, the code and what it publishes:

- `fidopt/runners/` — the runners of the apps (`konfai_app`, `konfai_segmentation`, `konfai_synthesis`); it runs the
  methods and hands their rows to the corpus agent. Skills: `add-method`, `wrap-method`, `verify-method`.
- The apps on Hugging Face, `fideus-labs/fidopt-registration`, `fidopt-segmentation`, `fidopt-synthesis`, and each
  method's `methods/<name>/method.json` there, with the screening of published methods (`methods/screening.json`).
- `fidopt/`, `evaluation/` — the tasks, the contracts, the scorer, the tables, the site; `tests/`; `campaign/`
  (local, not in the repository: the machines that run it keep it, with the reference adapters and the roadmap).
  Skill: `score-and-boards`.
- `fidopt/structures.json` — the vocabulary of structures (the corpus agent names labels with it, and asks for
  a name it lacks).
- `.claude/skills/` (except `add-dataset`), `README.md`, `CONTRIBUTING.md`, `PROTOCOL.md`, `docs/`.

A change to an interface between the two — a descriptor field, the run contract, the row keys, the layout of a
case — is written in `CONTRIBUTING.md` or `PROTOCOL.md` by the platform agent before the corpus agent relies on it.

## Git

- Work on a branch in a worktree of your own; bring it to `main` by fast-forward, or by a merge commit when `main`
  moved. Never rebase or rewrite `main`.
- Add files by path, never `git add -A` at the root: the other agent's uncommitted work sits in the same tree.
  Never commit, revert or stash files outside your part.
- Commits: Conventional Commits, signed (`-S`) as Valentin Boussot <valentin@fideus.io> or Matt McCormick <matt@fideus.io>. A commit an agent writes
  ends with its co-author trailer (`Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` for Claude), and the description of a pull request it
  opens ends with `🤖 Generated with [Claude Code](https://claude.com/claude-code)`, or its own. Push `main` when Valentin or Matt says so.
- Tools' own folders (`.serena/`, `.venv`) stay out of the repository.

## Writing

Natural English, plain, for people; no verbiage, no "in progress" notes in the public files. Reports, audits and
design notes are private: they do not enter this repository.
