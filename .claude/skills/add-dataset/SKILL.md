---
name: add-dataset
description: Add, rebuild, fix or review a dataset of the fidopt corpus (registration, segmentation or synthesis), from its screening row to the commit and the private Hugging Face copy. Use for checking a dataset's licence, grading its ground truth, drawing its split, sorting a screening row, or reviewing a dataset before admission.
---

# Add a dataset

The corpus is the datasets fidopt scores methods on: their licences, ground truth, splits, screening lists and the
private copy on Hugging Face. It lives in `datasets/`. The corpus agent also reviews the result rows the platform hands
over and sends them with `fidopt publish` (their one copy is on Hugging Face, never in Git), and keeps the corpus parts of the docs: CONTRIBUTING's "Add a dataset", PROTOCOL's
section 1, README's corpus section, the Hugging Face card and the dataset pages of the site. The code (`fidopt/`,
`tests/`) and the methods belong to the platform: ask before changing them.

Before writing a dataset, read two committed ones of the same task: `WAWTACE` (segmentation), `AMOS_CTCT`
(registration with labels), `LiverDIRQA` (landmarks), `FIRE` (2D), `BraTS2021` (several MR sequences),
`SynthRAD_MRCT_Syn` (synthesis), `RibSeg_Seg` (derived). CONTRIBUTING.md lists every descriptor key.

## Rules

1. **Licence.** Read it on the deposit's own page; the deposit wins over the paper, and a deposit that contradicts
   itself follows its LICENSE file. Record it as `licence` (words), `spdx` (an SPDX expression, `LicenseRef-<terms>`
   for custom terms, `NOASSERTION` when none) and `use`: `open` (commercial use allowed), `non-commercial`, or `ask`
   (unclear, research-only, no redistribution, GPL). Only `open` datasets go on the official board, into a public
   release or a paid service; the research board ranks every dataset. `ask` and no-derivatives (`-ND`) datasets are
   never uploaded, not even to the private copy.
2. **No account, no form, no click-through.** If the data needs one, mark the row `needs an account` or
   `needs a request`, give the link, and stop.
3. **Truth.** A main board needs a truth made or checked by people (on both images for registration), dense enough
   (a median of ten landmark pairs a case, or labels covering the anatomy), with room left to improve. A dataset
   that misses this is ranked apart, never dropped: make a truth if needed (labels from `datasets/segment.py`,
   graded `automatic`; a known warp, graded `synthetic`).
4. **No image twice.** No subject in two datasets, nor in both the test and development cases of one. Search every
   descriptor and `prepare.py` for the source collection, its DOI and its subject ids. When another task would hold
   the same images, derive the dataset (`"from"`). Settle identity from metadata first (ids, demographics, headers).
   An image-based duplicate check counts only after it finds a known duplicate pair: report both numbers.
5. **Split.** Test: 10% of the independent subjects left after every exclusion, at least 10 and at most 30.
   Development: 10% of the rest, 10 to 30. Fewer than 20 subjects: 10 test cases, the rest for development. Draw with
   `fidopt draw` (seed 2026, strata when the data has several sources), one case a subject. A provider's released
   test split is taken whole, even past 30, and development then comes from its training split. Name every case left
   out of the pool, with its reason, in `draw.held_out`. Growing a split keeps the cases drawn first. A derived dataset
   keeps its source's split.
6. **Native images.** Nothing is resampled. A registration pair gets the least start that works, from intensities:
   as delivered (`"aligned": true`), `"image-centres"`, `"elastix-translation"`, then `"elastix-rigid"` only when a
   rotation is needed (`-centred` when one image is cut out of the other). The build writes it into the moving image's
   header, holds it against the truth and redoes it from the truth's translation where it is far
   (`alignment/checked.json`, PROTOCOL.md). No affine. Look at the overlay of each choice, and at how many starts were
   redone. A synthesis target lies
   on the source's grid voxel for voxel: the provider's alignment if it gives one, otherwise an IMPACT-Reg
   registration kept in `datasets/<Name>/transforms/` and graded `automatic`.
7. **`prepare.py`.** Turns the provider's files into one folder a case, nothing more. It has the one interface every
   dataset has (CONTRIBUTING.md, "Build"), written as the two usage lines of its docstring:
   `python prepare.py RAW OUT [CASE ...]` prepares the cases named, by default the descriptor's test and development
   cases, fetching those and no more into `RAW`; `python prepare.py --pool OUT` makes one empty folder for every case
   the provider holds. It builds any case `--pool` lists, not only the reserved ones, and a dataset that shares
   another's code has its own `prepare.py` that runs it. It fetches through `datasets/fetch.py`, reads archives by HTTP
   ranges, pins a version, commit, ETag or checksum for every file, and holds no local path and no secret. What a
   provider only gives by hand is read from `RAW`, the script saying which file to put there. Declare
   `"fetch": "RAW OUT"` under `source` once `fidopt get <Name> && fidopt verify --dev <Name>` passes on a clean machine.
   `tests/test_contracts.py` refuses a new script with another interface. A module beyond fidopt's dependencies goes
   into the `prepare` extra of pyproject.toml, imported only on the path that prepares cases.
   When the dataset holds subjects that another dataset tests, or several cases a subject, declare them under
   `shared_subjects` in the descriptor: `datasets`, those holding the same subjects under the same case names (each
   names the other back), and `cases`, a case mapped to the test case it shares a subject with (`"<dataset>/<case>"`).
8. **Descriptor.** Every fact from the dataset's own pages, cited in `origin`. Plain, short English: the description
   in one sentence, the split in two or three, each note a few lines on one point (where the truth falls short, how
   aligned the pairs start, what a reviewer found). No dates of decisions, no history of the build.
9. **Storage.** Builds are OME-Zarr. A test set over 20 GB stays on the reference machine.

## Steps

1. **Screen.** Find the row in `datasets/screening.json`, `screening_segmentation.json` or `screening_synthesis.json`.
2. **Check before downloading:** licence, access, truth, duplicates (rules 1 to 4). Write down each answer; stop if
   one fails.
3. **Write** `datasets/<Name>/dataset.json` and `prepare.py`.
4. **Download only the drawn cases** to a scratch folder on the reference machine (not `/tmp`). Keep 60 GB free.
   One or two streams to a host at a time; never retry a 403.
5. **Draw, build, verify:** `fidopt draw`, `fidopt build --record`, the same with `--dev`, `fidopt verify` with and
   without `--dev`. `fidopt verify` misses a case folder that is not there: check every case has its folder.
6. **Look at the built cases.** At least three test cases: one grid for image, mask and truth, plausible spacing,
   left and right right, labels named as in `datasets/structures.json`, landmarks inside the images, CT in Hounsfield
   units. Measure the start: `fidopt run identity` (registration), a constant image at the target's median
   (synthesis), TotalSegmentator on one case (segmentation). A baseline worse than doing nothing is a fault to explain.
7. **Review.** A reviewer who did not build the dataset checks it with `review.md`. Admit only READY or
   FIXED-AND-READY.
8. **Admit.** Put the dataset in exactly one track of `datasets/tracks.json` (and `families.json` if it shares a
   family), set its screening row to `in the corpus`, and regenerate `datasets/partitions.json`
   (`python datasets/partitions.py`). Run `tests/test_contracts.py tests/test_site.py` on a `git archive` of the
   commit.
9. **Commit and push.** Conventional Commits (`feat(datasets): ...`), signed, the body saying what the dataset is,
   its truth and its track. Merge `origin/main` before pushing; never rebase.
10. **Upload** with `python datasets/upload_hf.py <Name>`, then refresh the card with `python datasets/hf_card.py`
    from a clean checkout of `origin/main`.
11. **Clean up** the downloads and prepared cases once verified.

## On the reference machine

Run heavy steps one at a time in a capped scope:
`systemd-run --user --scope -q --slice=regbench-dev.slice -p MemoryMax=24G <command>`, with `OMP_NUM_THREADS=8`.
A job that must outlive the session runs as a unit (`systemd-run --user --unit=<name> ...`). GPU steps go inside
`flock /var/tmp/impact-reg-audit/gpu.lock`. Delete with literal paths, kill by exact PID, never `git stash`.
