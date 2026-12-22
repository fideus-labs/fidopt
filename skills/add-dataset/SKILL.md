---
name: add-dataset
description: Add, rebuild, fix or review a dataset of the fidopt corpus (registration, segmentation or synthesis), from its screening row to its pull request on the corpus repository of its licence on Hugging Face. Use for checking a dataset's licence, grading its ground truth, drawing its split, sorting a screening row, or reviewing a dataset before admission.
license: Apache-2.0
---

# Add a dataset

This skill covers the corpus, the datasets fidopt scores methods on (their licences, ground truth, splits, screening
lists and built cases, on Hugging Face as `docs/add-dataset.md`, "On Hugging Face", lays them out), and its parts of
the docs: `docs/add-dataset.md`, PROTOCOL's section 1, README's corpus section, the corpus repositories' cards and the
dataset pages of the site.

Work in a local copy of the dataset's folder, in a folder `FIDOPT_DATASETS` names (`docs/add-dataset.md`, "Build").
Of this skill's `scripts/`, `thumbs.py` and `leaderboard.py` write into the first `FIDOPT_DATASETS` folder too,
`hf_card.py` writes the card and the partition manifest of both corpus repositories, and `view_case.py` opens a built
case in 3D Slicer.

Before writing a dataset, read two published ones of the same task: `docs/add-dataset.md` names them, and lists every
descriptor key.

## Rules

1. **Licence.** Read every statement of terms on the images and on the labels: the deposit's page and its LICENSE
   file, the data paper, the challenge's page, registration and data use agreement, the provider's site, and the same
   for every collection the images were taken from. Of one holder, only its latest statement counts, looser or
   stricter; between holders (the dataset's authors, each collection it was taken from, a challenge run by others),
   the most restrictive wins. Record it as `licence` (words, naming the statements kept and their dates), `spdx` (as
   `docs/add-dataset.md` writes it) and `use`: `open` (every statement allows redistribution and commercial use),
   `non-commercial` (one forbids commercial use, none redistribution), or `ask` (one forbids derivatives or redistribution, requires an account, a registration or a signed agreement, or
   limits use to research without granting a licence; or none is stated, or the data is GPL). When only some cases
   come from a narrower source, those cases are dropped, not the dataset. Which board ranks the dataset and which
   repository holds it follow from its `use` (PROTOCOL.md, "Two boards"; `docs/add-dataset.md`, "On Hugging Face").
2. **No account, no form, no click-through.** If the data needs one, mark the row `needs an account` or
   `needs a request`, give the link, and stop.
3. **Truth.** The bar for a main board is PROTOCOL.md's "What a main leaderboard needs". A dataset that misses it is
   ranked apart, never dropped, with a truth made as that section says: labels from the corpus's `tools/segment.py`
   (`corpus.tool("segment")`), or a known warp, drawn again from its seed at every build and never stored, whose test
   cases only the maintainers build (`FIDOPT_WARP_SECRET`).
4. **No image twice.** No subject in two datasets, nor in both the test and development cases of one. Search every
   descriptor and `prepare.py` for the source collection, its DOI and its subject ids. When another task would hold
   the same images, derive the dataset (`"from"`). Settle identity from metadata first (ids, demographics, headers).
   An image-based duplicate check counts only after it finds a known duplicate pair: report both numbers.
5. **Split.** The rule is PROTOCOL.md's "The split". Draw with `fidopt draw` (seed 2026, strata when the data has
   several sources), one case a subject, and name every case left out of the pool, with its reason, in
   `draw.held_out`.
6. **Native images.** Nothing is resampled. A registration pair gets the least start that works, from intensities:
   as delivered (`"aligned": true`), `"image-centres"`, `"elastix-translation"`, then `"elastix-rigid"` only when a
   rotation is needed (`-centred` when one image is cut out of the other). The build writes it into the moving image's
   header, holds it against the truth and redoes it from the truth's translation where it is far
   (`alignment/checked.json`, PROTOCOL.md). No affine. Look at the overlay of each choice, and at how many starts were
   redone. A synthesis target lies
   on the source's grid voxel for voxel: the provider's alignment if it gives one, otherwise an IMPACT-Reg
   registration kept in `<Name>/transforms/` and graded `automatic`.
7. **`prepare.py`.** Turns the provider's files into one folder a case, nothing more, on the one interface every
   dataset has (`docs/add-dataset.md`, "The `prepare.py` interface": its usage lines, `"fetch"`, the `prepare`
   extra). It fetches through `fidopt.fetch` (`from fidopt.fetch import open_zip`), reads archives by HTTP ranges,
   pins a version, commit, ETag or checksum for every file, and holds no local path and no secret. What a provider
   only gives by hand is read from `RAW`, the script saying which file to put there.
   When the dataset holds subjects that another dataset tests, or several cases a subject, declare them under
   `shared_subjects` in the descriptor: `datasets`, those holding the same subjects under the same case names (each
   names the other back), and `cases`, a case mapped to the test case it shares a subject with (`"<dataset>/<case>"`).
8. **Descriptor.** Every fact from the dataset's own pages, cited in `origin`. Plain, short English: the description
   in one sentence, the split in two or three, each note a few lines on one point (where the truth falls short, how
   aligned the pairs start, what a reviewer found). No dates of decisions, no history of the build.
9. **Storage.** Builds are OME-Zarr. A test set over 20 GB is not uploaded: its cases are built where they are run.

## Steps

1. **Screen.** Find the row in `screening.json`, `screening_segmentation.json` or `screening_synthesis.json` (the
   root of `fideus-labs/fidopt`).
2. **Check before downloading:** licence, access, truth, duplicates (rules 1 to 4). Write down each answer; stop if
   one fails.
3. **Write** `<Name>/dataset.json` and `prepare.py` in a folder of `FIDOPT_DATASETS`.
4. **Download only the drawn cases** to a scratch folder (`FIDOPT_WORK`, not `/tmp`). Keep 60 GB free.
   One or two streams to a host at a time; never retry a 403.
5. **Draw, build, verify:** `fidopt draw`, `fidopt build --record`, the same with `--dev`, `fidopt verify` with and
   without `--dev`. `fidopt verify` misses a case folder that is not there: check every case has its folder.
6. **Look at the built cases.** At least three test cases: one grid for image, mask and truth, plausible spacing,
   left and right right where it can be told, label values against the descriptor and named as in
   `fidopt/structures.json`, landmarks inside the images, intensities in the stated unit (CT in Hounsfield units);
   render one overlay and look at it. Measure the start: `fidopt run identity` (registration), a constant image at
   the target's median (synthesis), TotalSegmentator on one case (segmentation). A baseline worse than doing nothing
   is a fault to explain.
7. **Review.** A reviewer who did not build the dataset checks it with `review.md`. Admit only READY or
   FIXED-AND-READY.
8. **Admit.** Give it its track and family in its descriptor, its thumbnail and its `LICENSE.md`, then lint it until
   it prints "nothing to fix", as `docs/add-dataset.md`, "Build", says. A dataset taken from a challenge whose
   leaderboard is public keeps it: `python skills/add-dataset/scripts/leaderboard.py <Name> <leaderboard URL>` writes
   `<Name>/leaderboards.json` (a Grand Challenge page; a board of another kind is written by hand in the same form, as
   `PROTOCOL.md` says).
9. **Pull request.** Open it on the corpus repository of its licence as `docs/add-dataset.md`, "On Hugging Face",
   says, its description saying what the dataset is, its truth and its track; the shared lists go in a pull request
   on `fideus-labs/fidopt`.
10. **Once merged**, a maintainer refreshes the cards with `python skills/add-dataset/scripts/hf_card.py`, which commits
   them to both corpus repositories.
11. **Clean up** the downloads and prepared cases once verified.

## Heavy steps

Run them one at a time, in a capped scope on Linux (`systemd-run --user --scope -p MemoryMax=24G <command>`, with
`OMP_NUM_THREADS=8`), and one GPU step at a time.
