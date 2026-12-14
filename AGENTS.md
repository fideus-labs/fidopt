# Working in this repository

Two agents work here at once, in one clone, on one `main`. Each owns a part; nobody edits the other's.

## Who owns what

fidopt has three parts. **The corpus agent** owns the corpus; **the platform agent** owns the methods and the
evaluation.

**The corpus agent** owns the data and the rows measured on it:

- `datasets/` — every descriptor (`dataset.json`, including `truth.labels`, `spdx`, `use`, the draw, the layout),
  the screening lists, `tracks.json`, checksums, `truth_tools.json`; the built corpus under `$FIDOPT_DATA`.
- The scores, whose one copy is `fideus-labs/fidopt-results` (dataset): it reviews the rows the methods part hands it
  and sends them with `fidopt publish`, which pins the revision in `results/published.json`. In Git, `results/` holds
  only that pin, `notes.json`, `machine.json`, and `fidlab.json`, the revisions of FidLab's repositories the site shows
  (`fideus-labs/fidlab-<task>`, moved by a pull request).
- The corpus on Hugging Face, `fideus-labs/fidopt` (dataset), and the corrections readers open on it as pull requests:
  it merges one it accepts and versions the new reference (`fidopt corrections`). Skill: `add-dataset`.

**The platform agent** owns the methods, the code and what it publishes:

- `methods/` — every adapter (`setup.sh`, `run.sh`, `NOTES.md`, `method.json`), the `konfai_*` glue included; it
  runs the methods and hands their rows to the corpus agent. Skills: `add-method`, `wrap-method`, `verify-method`.
- `fidopt/`, `evaluation/` — the tasks, the contracts, the scorer, the tables, the site; `tests/`; `campaign/`
  (local, not in the repository: ~/Documents/fidopt-local holds it, with the adapters and the roadmap).
  Skill: `score-and-boards`.
- `datasets/structures.json` — the vocabulary of structures (the corpus agent names labels with it, and asks for a
  name it lacks).
- `.claude/skills/` (except `add-dataset`), `README.md`, `CONTRIBUTING.md`, `PROTOCOL.md`, `docs/`.
- The apps on Hugging Face: `fideus-labs/fidopt-registration`, `fidopt-segmentation`, `fidopt-synthesis`.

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
