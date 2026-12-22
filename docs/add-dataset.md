# Add a dataset

The corpus's rules are in [the protocol](protocol.md), section 1, and in the `add-dataset` skill,
`skills/add-dataset/SKILL.md` (licence, ground truth, no image twice, the split, the review). This section is the
reference for the descriptor and the commands. Read a published dataset of the same task first: `WAWTACE`
(segmentation), `AMOS_CTCT` (registration with labels), `LiverDIRQA` (landmarks), `COph100` (2D), `BraTS2021`
(several MR sequences), `SynthRAD_MRCT_Syn` (synthesis), `RibSeg_Seg` (derived).

## The descriptor

`<name>/dataset.json`, in the corpus repository of the dataset's licence on Hugging Face (below):

| Key | What it holds |
|---|---|
| `title`, `description` | the dataset's name, and one sentence on what a case is |
| `task` | `registration` (the default), `segmentation` or `synthesis` |
| `modalities`, `anatomy` | `["ct", "ct"]`, `"lung"`; for synthesis, the source then the target |
| `origin` | the dataset's own pages, papers and code |
| `licence`, `spdx`, `use` | the licence in words, as an SPDX expression, and `open`, `non-commercial` or `ask` |
| `credit` | the creators and the citation the provider asks for, as its LICENSE.md gives them (an attribution licence asks it) |
| `cases`, `development` | the test and development case names |
| `draw` | how they were drawn: `seed`, `count`, `strata`, `held_out` (cases left out of the pool), and `name` when the draw was made under another dataset name |
| `split` | two or three sentences on how the cases were chosen |
| `truth` | what results are checked against (below) and its `quality`: `expert`, `semi-automatic`, `automatic`, `synthetic` or `provider` |
| `source` | `prepare` (the script) and `layout`: which file of a case folder is which image |
| `notes` | short facts a reader needs: where the ground truth falls short, how aligned the pairs start |
| `unofficial` | `true` while the maintainers have not accepted the dataset: it is shown tagged unofficial and ranked on the research board only. It leaves the descriptor when the pull request is merged ([Contributing](contributing.md)) |

The `layout` names a case folder's files:

- **Registration:** `fixed`, `moving`, and optionally `fixed_mask`, `moving_mask`, `fixed_labels`, `moving_labels`,
  `fixed_landmarks`, `moving_landmarks` (see `LiverDIRQA`).
- **Segmentation** (`"task": "segmentation"`): `image`, `labels`, and optionally `mask` (given to methods) and
  `ignore` (taken out of both the ground truth and the prediction before scoring, never given to methods).
- **Synthesis** (`"task": "synthesis"`): `image` (the source), `target` (the real image of the target modality, on the
  source's grid) and `mask`.

The `truth`:

- `labels`: label values to names, `{"1": "spleen", "2": "kidney_right"}`, with the names of
  `fidopt/structures.json` (TotalSegmentator's spelling where it has the structure). `labels_about` says in one
  sentence where they come from. Each structure is scored by name; the surface Dice uses `tolerance_mm`, one number or
  one a structure (1 mm by default).
- `landmarks`: what the points are. Landmark files are CSV in world coordinates (`x,y` in 2D).
- `target` (synthesis): what the target image is. `dynamic_range` sets the PSNR and SSIM range (CT's 4095 by
  default). `"geometry": true` on a CT target also reports TotalSegmentator's organs on the synthetic and real images,
  shown and never ranked.
- `other_labels`: a second label set, shown and never ranked: `{"<set>": ["<fixed file>", "<moving file>"]}`.

Optional keys:

- **Alignment.** `"aligned": true` when the provider delivers the pair aligned. Otherwise `"alignment"` is
  `"image-centres"`, `"elastix-translation"` or `"elastix-rigid"` (elastix on mutual information), with `-centred`
  when one image is cut out of the other. `"elastix-rigid-oriented"` is for 3D images in arbitrary orientation, such
  as two specimens: elastix rigid from each of the 24 axis-aligned rotations of the moving image, the run kept whose
  densest tenth of each body overlaps most. The build writes the start into the moving image's header; nothing is
  resampled. It then holds the start against the ground truth and redoes it from the ground truth's translation where it is far
  ([Protocol](protocol.md), "Alignment"); `<Name>/alignment/checked.json` keeps each pair's verdict. A row keeps the build of its
  case, so the rows of a redone pair no longer stand: a board leaves them out, its lines shown incomplete, and
  `fidopt publish` refuses them, until every method, `identity` included, is run on it again.
- **Derived datasets.** `"from": {"dataset": "AMOS_CTCT", "images": ["fixed", "moving"]}` makes each image of a
  registration pair a segmentation case, named `<pair>/<side>`, with no file copied; `"labels": "<set>"` takes the
  source's other label set. `"from": {"dataset": ..., "source": "moving", "target": "fixed"}` makes each pair a
  synthesis case. Cases, development cases, labels and licence follow the source unless the descriptor says otherwise.
  A derived dataset's folder holds its descriptor and its `LICENSE.md` alone, in the repository of its source.
- **Several images of one modality** (BraTS's T1, T1Gd, T2 and FLAIR): one vector image from `prepare.py`, its
  components named in `"channels"` from `t1`, `t1c`, `t1ir`, `t2`, `flair`, `pd`, `dwi`, `adc`. A method runs on it
  when it names channels the image holds, and is given those.
- **Two contrasts of one modality** (a T1 and a T2 MR): `"contrasts"`, fixed first. Methods that compare
  intensities directly are not run on them.
- **2D images:** `"dimension": 2` and `"unit"`, the unit of the provider's pixel size (`"µm"`, `"m"`), or `"px"`
  when it gives none. Images stay as delivered, colour included.
- **Images too large for memory** (whole slides, light-sheet volumes): `"large": true`. They are built block by
  block from a MetaImage, an uncompressed NIfTI or an OME-Zarr store, their axes the world axes.

`licence`, `spdx` and `use` record the most restrictive of the holders' latest statements (the `add-dataset` skill,
rule 1); which board ranks the dataset follows from them ([Protocol](protocol.md), "Two boards"). Images and
annotations under different licences join with `AND`: `"CC-BY-3.0 AND CC-BY-4.0"`. Other terms are
`"LicenseRef-<terms>"`, no stated licence `"NOASSERTION"`.

## The `prepare.py` interface

A `prepare.py` turns the provider's files into one folder a case. It has one interface, written as the two usage
lines of its docstring, so that one command can run any of them:

```bash
# the cases named, by default the descriptor's test and development cases
python prepare.py RAW OUT [CASE ...]
# every case the provider holds, one empty folder each, for the draw
python prepare.py --pool OUT
```

`RAW` is a folder the script keeps what it downloads in, and reads what a provider only gives by hand; `OUT` receives
one folder a case. It fetches the cases it is given and no more, and builds any case its pool lists, not only the
descriptor's: `--count` and `--train` ask for others. A dataset that shares another's code has its own `prepare.py`,
which runs that code on itself (found with `fidopt.corpus.folder("<name>") / "prepare.py"`). `"fetch": "RAW OUT"`,
under the descriptor's `source`, says that the script downloads its data itself, without an account.
`fidopt get <dataset>` then downloads, prepares and builds the dataset's development cases in one command; it never
builds a test case. Declare `"fetch"` once `fidopt get <dataset> && fidopt verify --dev <dataset>` passes on a clean machine.
A module a script needs beyond fidopt's own dependencies goes into the `prepare` extra of `pyproject.toml`
(`pip install 'fidopt[prepare]'`), and the script imports it only to prepare cases, so that `--pool` runs without it.

Where a dataset's labels are a further step, a third line, `python prepare.py --labels OUT [CASE ...]`, makes them on
the cases already in `OUT`, and `fidopt get` runs it.

## Build

Work in a local copy of the dataset's folder: `FIDOPT_DATASETS` names the folders that hold such copies
(`<folder>/<name>/dataset.json`, `prepare.py`), which win over the corpus on Hugging Face. `fidopt draw` writes the
cases into that descriptor, `fidopt build --record` the checksums beside it, and `fidopt build` the pairs' starts into
its `alignment/`. Then:

```bash
# the test cases, with the descriptor's seed
fidopt draw <name> --from /path/to/cases
# the development cases, the test cases unchanged
fidopt draw <name> --from /path/to/cases --development 10
# or from the provider's training split
fidopt draw <name> --from /path/to/training --development 10
# the test cases as OME-Zarr, and their checksums
fidopt build <name> --from /path/to/cases --record
# the development cases, into $FIDOPT_DATA/<name>/development
fidopt build <name> --from /path/to/cases --dev --record
# every file against the recorded checksums
fidopt verify <name> && fidopt verify --dev <name>
# the "no registration" line
fidopt run identity <name>
```

A network's labels differ by a few voxels from one machine to another. So for a dataset whose `truth.quality` grades
some ground truth `"automatic"`, `--dev --record` also writes `fingerprints_development.json`: each label count of those label
maps and of the masks made from them, and the rows of its automatic landmarks. `verify --dev` then accepts such a file
whose checksum differs when its fingerprint holds within the tolerance stated in `fidopt/build.py`; every other file
stays exact. Development cases taken from elsewhere grade their ground truth apart in `development_source.quality`, which
overrides `truth.quality` for them (`{"labels": "automatic", "mask": "automatic"}`: a network's labels and the masks a
script makes from them, where the test cases carry the provider's).

A dataset is whole in its folder: nothing outside it changes when it is added. Its descriptor defines the tracks whose
boards rank it, as the other datasets of the track do (`"tracks": {"lung-ct": {"title": "Lung CT, same patient"}}`,
with `"apart"`, the reason a track is shown apart, `"truth"` and `"task"` when it says them; or a track of its own),
and the family of datasets its development pairs are tuned with (`"family"`), if any.
`python skills/add-dataset/scripts/thumbs.py <name>` draws its thumbnail, `<name>/thumb.webp`. The card and the
partition manifest (`partitions.json`) of each repository are rewritten from the descriptors after a merge
(`hf_card.py`), never by hand. Before the pull request, `fidopt lint --fix <name>` writes its `LICENSE.md` from the descriptor
(the licence, its SPDX terms, the use it allows, the note on it, the source), and `fidopt lint <name>`, with
`FIDOPT_DATASETS` naming the local copy, checks what the folder must hold: the descriptor's fields, its licence, its
`LICENSE.md` and its `use`, its checksums, its
`prepare.py` on the one interface, a derived dataset beside its source, its tracks as their other datasets define them,
subjects shared both ways. It prints "nothing to fix" when all is well.

## Storage

`fidopt build` writes every image, mask and label map as one OME-Zarr store (NGFF 0.6, Zarr v3, lossless) and checks
it reads back as the same image. The image's direction is the store's transformation to the world. An app is given the
stores as they are, and returns NIfTI.

```text
$FIDOPT_DATA/<dataset>/<split>/<case>/      split: test, development or train
    fixed.ome.zarr, moving.ome.zarr            registration, CT in Hounsfield units
    fixed_mask.ome.zarr, moving_mask.ome.zarr  optional
    image.ome.zarr, mask.ome.zarr              segmentation and synthesis
    truth/                                     labels, landmarks (CSV), the
                                               synthesis target: read by the
                                               scorer only
```

To read a case outside fidopt, `fidopt.store.read(path)` gives it as a SimpleITK image, its geometry whole. An
OME-Zarr reader that ignores the transformation to the world (NGFF 0.6) misses the rotation: a result on that grid is
off the case's, and refused.

## On Hugging Face

The corpus is one dataset repository a licence, never mixed: `fideus-labs/fidopt` holds the datasets whose descriptor
says `"use": "open"`, `fideus-labs/fidopt-restrictive` those that say `"non-commercial"` or `"ask"`. A dataset whose
`use` is `ask` holds there its descriptor, `LICENSE.md`, `prepare.py` and checksums alone: its cases are never
uploaded, each user builds them. Each dataset is a folder `<name>/`: `dataset.json`, `LICENSE.md`, `prepare.py`, `checksums.json`,
`checksums_development.json`, `alignment/`, `transforms/` (how a synthesis target was registered to its source),
`provenance/`, `thumb.webp`, and its cases, `test/<case>/` and `development/<case>/`; a `PENDING.md` marks a split not
uploaded. At the root of each repository are its card and `partitions.json`, written from the descriptors; at the
root of `fideus-labs/fidopt`, the maintainers' surveys too (the screening lists, `truth_tools.json`). fidopt reads the
descriptors from there, without the cases.

The built cases can be downloaded instead of built from the original datasets: `fidopt get <dataset>` brings the
development cases into `$FIDOPT_DATA/<dataset>/development/`, `fidopt get <dataset> --test` the test cases into
`$FIDOPT_DATA/<dataset>/test/`, the repository's layout.

To propose a dataset, open a pull request on the corpus repository of its licence, never on this repository: its
folder, with the built cases copied into it as `test/` and `development/`, sent by
`hf upload fideus-labs/fidopt /path/to/<name> <name> --repo-type dataset --create-pr` (or `huggingface_hub`'s
`create_pr=True`), to `fideus-labs/fidopt-restrictive` for a non-commercial dataset. No check runs on it by itself:
the maintainers build and verify the dataset before they merge it.
