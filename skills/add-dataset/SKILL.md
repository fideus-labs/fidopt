---
name: add-dataset
description: Add, rebuild, fix or review a dataset of the fidopt corpus (registration, segmentation or synthesis), from its screening row to its pull request on the corpus repository of its license on Hugging Face. Use for checking a dataset's license, grading its ground truth, drawing its split, sorting a screening row, or reviewing a dataset before admission.
license: Apache-2.0
---

# Add a dataset

This skill covers the corpus, the datasets fidopt scores methods on (their licenses, ground truth, splits, screening
lists and built cases, on Hugging Face as `docs/dataset-folder.md`, "On Hugging Face", lays them out), and its parts of
the docs: `docs/add-dataset.md`, `docs/dataset-folder.md`, PROTOCOL's section 1, README's corpus section, the corpus
repositories' cards and the dataset pages of the site.

Work in a local copy of the dataset's folder, in a folder `FIDOPT_DATASETS` names (`docs/dataset-folder.md`, "Draw and
build"). Of this skill's `scripts/`, `thumbs.py` and `leaderboard.py` write into the first `FIDOPT_DATASETS` folder too,
`hf_card.py` writes the card and the partition manifest of both corpus repositories, and `view_case.py` opens a built
case in 3D Slicer.

Before writing a dataset, read two published ones of the same task: `docs/add-dataset.md` names them, and
`fidopt/contract.json` lists every descriptor key.

## Rules

1. **License.** Read every statement of terms on the images and on the labels: the deposit's page and its LICENSE
   file, the data paper, the challenge's page, registration and data use agreement, the provider's site, and the same
   for every collection the images were taken from. Of one holder, only its latest statement counts, looser or
   stricter; between holders (the dataset's authors, each collection it was taken from, a challenge run by others),
   the most restrictive wins. Record it as `license`, an SPDX expression (`docs/dataset-folder.md`, "The descriptor"),
   and in `license_note` the statements kept and their dates where they differ. A license `licenses.json` does not
   list is added there with the use it leaves: `open` (redistribution and commercial use are allowed), `restricted`
   (commercial use is not, redistribution is), or `ask` (it forbids derivatives or redistribution, requires an
   account, a registration or a signed agreement, or limits use to research without granting a license; or none is
   stated). Read the usage policy of the archive or the site itself too: terms it sets on all it gives go once in
   `licenses.json`, under `archives`, and each of its collections is cited in `credit` with its DOI. When only some cases come from a narrower source, those
   cases are dropped, not the dataset. A deposit whose files name patients (file names, headers, logs, text burned into
   images) is left out whatever its license, and nothing of it is kept or sent. Which board ranks the dataset and
   which repository holds it follow from that use (PROTOCOL.md, "Two boards"; `docs/dataset-folder.md`, "On Hugging
   Face").
2. **No account, no form, no click-through.** If the data needs one, mark the row `needs an account` or
   `needs a request`, give the link, and stop.
3. **Truth.** The bar for a main board is PROTOCOL.md's "What a main leaderboard needs". A dataset that misses it is
   ranked apart, never dropped, with a truth made as that section says: labels from the corpus's `tools/segment.py`
   (`corpus.tool("segment")`), or a known warp, drawn again from its seed at every build and never stored, whose test
   cases only the maintainers build (`FIDOPT_WARP_SECRET`).
4. **One subject, one side.** A subject is never a test case and a development case, in one dataset or across two, and
   one that another dataset holds is declared (`shared_subjects`). Search every
   descriptor and `prepare.py` for the source collection, its DOI and its subject ids: this brings them all here in a minute and
   prints where, each beside its `dataset.json`:
   `python -c "from fidopt import corpus; [print(corpus.dataset_file(d, 'prepare.py')) for d in corpus.datasets()]"`. When another task would hold
   the same images, derive the dataset (`"from"`). Settle identity from metadata first (ids, demographics, headers).
   An image-based duplicate check counts only after it finds a known duplicate pair: report both numbers. Where the
   provider numbers no patient, make one sheet of every drawn case, test beside development, and look for one subject seen twice
   before the build; the images of each group found go in `draw.held_out`, all but one.
5. **Split.** The rule is PROTOCOL.md's "The split". Draw with `fidopt draw` (seed 2026, strata when the data has
   several sources), one case a subject (a provider that numbers no patient is taken, a note saying so), and name
   every case left out of the pool in `draw.held_out`, the reason in `split`.
6. **Native images.** Nothing is resampled. A registration pair gets the least start that works, as PROTOCOL.md's
   "Alignment" says (which holds the descriptor's values). Look at the overlay of each choice, and at how
   many starts the build redid from the truth (`alignment/checked.json`). A synthesis target lies
   on the source's grid voxel for voxel: the provider's alignment if it gives one, otherwise an IMPACT-Reg
   registration kept in `<Name>/transforms/` and graded `automatic`.
7. **`prepare.py`.** Turns the provider's files into one folder a case, nothing more, on the one interface every
   dataset has (`docs/dataset-folder.md`, "The `prepare.py` interface": its usage lines, `"fetch"`, the `prepare`
   extra). It fetches through `fidopt.corpus.fetch` (`pool`, `wanted`, `open_zip`), reads archives by HTTP ranges,
   pins a version, commit, ETag or checksum for every file, and holds no local path and no secret. What a provider
   only gives by hand is read from `RAW`, the script saying which file to put there.
   Subjects that another dataset tests, or several cases a subject, are declared (`shared_subjects`, on the page).
8. **Descriptor.** Every fact from the dataset's own pages, cited in `origin`. Plain, short English: the description
   in one sentence, the split in two or three, each note a few lines on one point (where the truth falls short, how
   aligned the pairs start, what a reviewer found). No dates of decisions, no history of the build.
9. **Storage.** Builds are OME-Zarr. A test set over 20 GB is not uploaded: its cases are built where they are run.

## Steps

`docs/add-dataset.md`, "The steps", gives them; what an agent adds to each:

1. **Screen** in the list of its task: `screening.json` (registration), `screening_segmentation.json` or
   `screening_synthesis.json`, at the root of `fideus-labs/fidopt`. A row has its neighbors' keys; its `status` is `in the corpus`
   (`dataset` names it), `to build` (nothing stands in the way), `truth to make`, `needs an account`, `needs a request`,
   `waits for a tool`, `same as` another row, or `left out`, with the `reason`.
2. **Before downloading:** license, access, truth, duplicates (rules 1 to 4). Write down each answer; stop if one fails.
3. **Download only the drawn cases** to a scratch folder (`FIDOPT_WORK`, not `/tmp`). Keep 60 GB free. One or two
   streams to a host at a time; never retry a 403.
4. **Look**, further than the page asks: one grid for image, mask and truth, plausible spacing, label values against the
   descriptor, named as the corpus's other datasets name them (`fidopt datasets --structure`), landmarks inside the images; render one overlay and look at it.
   A baseline worse than doing nothing is a fault to explain.
5. **Review.** A reviewer who did not build the dataset checks it with `review.md`. Admit only READY or
   FIXED-AND-READY.
6. **Leaderboards.** A dataset taken from a challenge whose leaderboard is public keeps it:
   `python skills/add-dataset/scripts/leaderboard.py <Name> <leaderboard URL>` writes `<Name>/leaderboards.json` (a
   Grand Challenge page; a board of another kind is written by hand in the same form, as `docs/dataset-folder.md` says).
7. **Pull request.** A change to the shared lists goes in one on `fideus-labs/fidopt`. Once merged, a maintainer
   refreshes the cards with `python skills/add-dataset/scripts/hf_card.py`, which commits them to both corpus repositories.
8. **Clean up** the downloads and prepared cases once verified.

## Heavy steps

Run them one at a time, in a capped scope on Linux (`systemd-run --user --scope -p MemoryMax=24G <command>`, with
`OMP_NUM_THREADS=8`), and one GPU step at a time.
