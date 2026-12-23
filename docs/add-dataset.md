# Add a dataset

## TLDR

```bash
cd /path/to/the/dataset
# the Hugging Face CLI, and your account for the pull request
curl -LsSf https://hf.co/cli/install.sh | bash
export PATH="$HOME/.local/bin:$PATH"
hf auth login
# fidopt's skills, for your agent
npx skills add -y fideus-labs/fidopt
```

Then start your agent there and ask:

```text
Use the add-dataset skill to add the dataset in this folder to
fidopt. It comes from <its page>. Check its licence first, and
show me the built cases before you open the pull request.
```

## What is welcome

A dataset is welcome when anyone may download its images, its licence lets others use them, and people made or checked what a result is
checked against. 2D images are taken as well as 3D ones.

## The order

1. **See that it is not there yet**, under another name or in a larger collection: search
   [the datasets](https://fidopt.io/#/datasets), and the lists of those already looked at, `screening*.json` at the root of
   [fideus-labs/fidopt](https://huggingface.co/datasets/fideus-labs/fidopt/tree/main), with the reason when one was
   left out.
2. **Read its licence**, on the images and on the annotations. No account, no form to sign: if it needs one, stop there.
3. **Read a published dataset like it**: `BUSBRA` (2D segmentation), `WAWTACE` (3D segmentation), `AMOS_CTCT`
   (registration with labels), `LiverDIRQA` (landmarks), `COph100` (2D registration), `BraTS2021` (several MR
   sequences), `SynthRAD_MRCT_Syn` (synthesis), `RibSeg_Seg` (made from another dataset). Each is a folder on Hugging Face.
4. **Write its folder** on your machine, `<name>/dataset.json` and `<name>/prepare.py`, and set `FIDOPT_DATASETS` to
   the folder that holds it ([below](#the-descriptor)).
5. **Draw** the test and development cases, **build** them and **verify** them ([Build](#build)).
6. **Look at them.** Three test cases at least: the annotations on the right image, left and right where they should
   be, the values in the stated unit, no patient's name on an image or in a file, and no annotation drawn on the image
   itself: a case that has one is left out. `python skills/add-dataset/scripts/view_case.py <name>`, from a clone of
   fidopt, opens a case; `fidopt site OUT` draws the dataset's page as fidopt.io would, without its images, which it
   reads from Hugging Face.
7. **Measure where a result starts**: `fidopt run identity <name>` for a registration or a synthesis (the source as
   given); for a segmentation, a published method that writes one of its structures (the dataset's page names those
   that apply), when there is one.
8. **Lint** until it says "nothing to fix", then **send** it as a pull request on Hugging Face, with a free account
   ([On Hugging Face](#on-hugging-face)). The maintainers check it, then accept it: [Contributing](contributing.md).

The rules behind each step are in [the protocol](protocol.md), section 1, and an agent can do the work with the
`add-dataset` [skill](skills.md).

## The descriptor

`<name>/dataset.json`. The name is the dataset's own, short, letters and digits (`BUSBRA`); a dataset made from another
adds its task (`AMOS_CTCT_Seg`). A whole one, for a 2D segmentation:

```json
{
  "title": "BUS-BRA, breast ultrasound tumours outlined by hand",
  "description": "A 2D breast ultrasound image of a biopsy-proven tumour, outlined by hand: one image a patient.",
  "task": "segmentation",
  "anatomy": "breast",
  "modalities": ["us"],
  "dimension": 2,
  "unit": "px",
  "origin": ["https://zenodo.org/records/8231412", "https://doi.org/10.1002/mp.16812"],
  "licence": "CC BY 4.0 (the Zenodo record)",
  "spdx": "CC-BY-4.0",
  "use": "open",
  "credit": "Gómez-Flores et al., BUS-BRA, Medical Physics 2024",
  "split": "30 test patients drawn with seed 2026 among the 1,064, and 30 development patients.",
  "draw": {"seed": 2026, "count": 30},
  "truth": {
    "labels": {"1": "breast_tumour"},
    "labels_about": "the tumour outlined by hand by a senior ultrasonographer",
    "tolerance_mm": 2,
    "quality": {"labels": "expert"}
  },
  "source": {"layout": {"image": "image.nii.gz", "labels": "labels.nii.gz"}},
  "notes": ["Patients. One image a patient, its first view."],
  "tracks": {"seg-breast-tumour-us-2d": {"title": "Breast tumours on ultrasound, 2D segmentation"}},
  "unofficial": true
}
```

`fidopt draw` adds `cases` and `development`.

| Key | What it holds |
|---|---|
| `title`, `description` | the dataset's name, and one sentence on what a case is |
| `task` | `registration` (the default), `segmentation` or `synthesis` |
| `modalities`, `anatomy` | `["ct", "ct"]`, `"lung"`; for synthesis, the source then the target ([the codes](contract.md)) |
| `setting` | for a registration: `same patient`, `inter-patient`, `atlas to subject` |
| `origin` | the dataset's own pages, papers and code |
| `licence`, `spdx`, `use` | the licence in words, as an SPDX expression, and `open`, `non-commercial` or `ask` |
| `licence_note` | what the statements of terms say, where they differ or leave a doubt |
| `credit` | the creators and the citation the provider asks for, as its LICENSE.md gives them (an attribution licence asks it) |
| `cases`, `development` | the test and development case names |
| `draw` | how they were drawn: `seed`, `count` (a tenth of the subjects, rounded, 10 to 30), `strata` (`{"site_a": ["a_*"], "site_b": ["p1", "p2"]}`: each source's cases, drawn in proportion: one by one, or by the beginning of their names where every case the provider has under it belongs there), `held_out` (the names left out of the pool, the reason in `split`), and `name` when the draw was made under another dataset name |
| `split` | two or three sentences on how the cases were chosen |
| `truth` | what results are checked against (below) and its `quality`: `expert`, `semi-automatic`, `automatic`, `synthetic` or `provider` |
| `source` | `layout`: which file of a case folder is which image |
| `notes` | short facts a reader needs: where the ground truth falls short, how aligned the pairs start |
| `unofficial` | `true` while the maintainers have not accepted the dataset: it is shown tagged unofficial and ranked on the research board only. It leaves the descriptor when the pull request is merged ([Contributing](contributing.md)) |

The `layout` names a case folder's files:

- **Registration:** `fixed`, `moving`, and optionally `fixed_mask`, `moving_mask`, `fixed_labels`, `moving_labels`,
  `fixed_landmarks`, `moving_landmarks` (see `LiverDIRQA`). Landmark files come with how they are written:
  `"landmarks": {"unit": "mm"}` for LPS world coordinates, or `{"unit": "voxel", "first_index": 0}`; `"skip_columns": 1`
  drops a leading column that is no coordinate. Row n of the fixed file and row n of the moving file are a pair.
- **Segmentation** (`"task": "segmentation"`): `image`, `labels`, and optionally `mask` (given to methods) and
  `ignore` (taken out of both the ground truth and the prediction before scoring, never given to methods).
- **Any:** `"hu_offset": -1024` is added to every image the layout names but a `target`: for CTs their provider stores
  without their Hounsfield offset.
- **Synthesis** (`"task": "synthesis"`): `image` (the source), `target` (the real image of the target modality, on the
  source's grid) and `mask`.

The `truth`:

- `labels`: label values to names, `{"1": "spleen", "2": "kidney_right"}`, with the names of the
  [vocabulary](https://huggingface.co/datasets/fideus-labs/fidopt/blob/main/structures.json)
  (TotalSegmentator's spelling where it has the structure); one it lacks is named the same way, and added there.
  `labels_about` says in one sentence where they come from. Each structure is scored by name. `tolerance_mm`, one
  number or one a structure (1 mm by default), is how far a contour may be and still count in the surface Dice: what
  two people who outline the structure differ by, when a paper says it; in pixels where the unit is `px`.
- `landmarks`: what the points are.
- `target` (synthesis): what the target image is. `dynamic_range` sets the PSNR and SSIM range (CT's 4095 by
  default). `"geometry": true` on a CT target also reports the organs a segmentation app finds on the synthetic and real images,
  shown and never ranked.
- `other_labels`: a second label set, shown and never ranked: `{"<set>": ["<fixed file>", "<moving file>"]}`.

Optional keys:

- **Alignment.** `"aligned": true` when the provider delivers the pair aligned. Otherwise `"aligned": false`, and `"alignment"` is
  `"image-centres"`, `"elastix-translation"` or `"elastix-rigid"`, the elastix ones with `-centred`, or
  `"elastix-rigid-oriented"` (3D only). [The protocol](protocol.md#alignment) says what each does, and how the build
  holds the start against the ground truth and redoes it. `<Name>/alignment/checked.json` keeps each pair's verdict. A start
  once made is kept: after an image changed, delete `alignment/` before the build. The rows of a
  redone pair no longer stand until every method, `identity` included, is run on it again ([Protocol](protocol.md),
  "What is kept").
- **Derived datasets.** `"from": {"dataset": "AMOS_CTCT", "images": ["fixed", "moving"]}` makes each image of a
  registration pair a segmentation case, named `<pair>/<side>`, with no file copied; `"labels": "<set>"` takes the
  source's other label set. `"from": {"dataset": ..., "source": "moving", "target": "fixed"}` makes each pair a
  synthesis case. Cases, development cases, labels, licence and `origin` follow the source unless the descriptor says otherwise.
  A derived dataset's folder holds its descriptor and its `LICENSE.md` alone, in the repository of its source.
- **Several images of one modality** (BraTS's T1, T1Gd, T2 and FLAIR): one vector image from `prepare.py`, its
  components named in `"channels"` from `t1`, `t1c`, `t1ir`, `t2`, `flair`, `pd`, `dwi`, `adc`. A method runs on it
  when it names channels the image holds, and is given those.
- **Two contrasts of one modality** (a T1 and a T2 MR): `"contrasts"`, fixed first. Methods that compare
  intensities directly are not run on them.
- **2D images:** `"dimension": 2` and `"unit"`, the unit of the provider's pixel size (`"µm"`, `"m"`), or `"px"`
  when it gives none. Images stay as delivered, colour included.
- **Subjects shared with another dataset:** `"shared_subjects"`: `"datasets"`, those that hold the same subjects under the
  same case names (each names the other), and `"cases"`, a case and the test case it shares a subject with
  (`{"p7": "OtherSet/p7"}`). The same images as another dataset's: `"copy_of"`, its name, and a track ranks one of the
  two.
- **Measures shown and not ranked:** `"unranked": ["hd95"]`.
- **A known deformation** applied to the moving image: `"warp"` ([the protocol](protocol.md)).
- **Development cases taken from elsewhere:** `"development_source"` (below, "Build").
- **For the maintainers:** `"official"`, a challenge's own way to score; `"showcase"`, a place among the home page's pictures.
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
one folder a case. `fidopt.fetch` holds what every script needs: `pool(cases)` answers `--pool` and ends, `wanted()` gives each
case asked for with its folder in `OUT`, and the sources are read by `open_zip` (a zip at an address, of which only the files
asked for are downloaded, refused when it is not of the `size` pinned), `open_tar`, `tcia_series`, `idc_file` and
`download_file`:

```python
cases = {...}  # all the provider holds
pool(cases)
for case, folder in wanted():
    ...  # write the case's files in folder
```

It fetches the cases it is given and no more, and builds any case its pool lists, not only the
descriptor's: `--count` and `--train` ask for others. A dataset that shares another's code has its own `prepare.py`,
which runs that code on itself (`fidopt.corpus.sibling("<name>")`); the script it reuses keeps its call of `pool` and its
loop under `if __name__ == "__main__":`. `"fetch": "RAW OUT"`,
under the descriptor's `source`, says that the script downloads its data itself, without an account.
`fidopt get <dataset>` then downloads, prepares and builds the dataset's development cases in one command; it never
builds a test case. Declare `"fetch"` once `fidopt get <dataset> && fidopt verify --dev <dataset>` passes on a clean machine.
A module a script needs beyond fidopt's own dependencies goes into the `prepare` extra of `pyproject.toml`
(`pip install 'fidopt[prepare]'`), and the script imports it only to prepare cases, so that `--pool` runs without it.

Where a dataset's labels are a further step, a third line, `python prepare.py --labels OUT [CASE ...]`, makes them on
the cases already in `OUT`, and `fidopt get` runs it.

## Build

The local copy that `FIDOPT_DATASETS` names wins over the corpus on Hugging Face. `fidopt draw` writes the
cases into that descriptor, `fidopt build --record` the checksums beside it, and `fidopt build` the pairs' starts into
its `alignment/`. Then:

```bash
# one empty folder a case, to draw from
python <name>/prepare.py --pool /path/to/pool
# the test cases, with the descriptor's seed
fidopt draw <name> --from /path/to/pool
# the development cases, the test cases unchanged
fidopt draw <name> --from /path/to/pool --development 10
# or from the provider's training split
fidopt draw <name> --from /path/to/training --development 10
# the files of the cases drawn
python <name>/prepare.py /path/to/raw /path/to/cases
# the test cases as OME-Zarr, and their checksums
fidopt build <name> --from /path/to/cases --record
# the development cases, into $FIDOPT_DATA/<name>/development
fidopt build <name> --from /path/to/cases --dev --record
# every file against the recorded checksums
fidopt verify <name> && fidopt verify --dev <name>
# a registration's "no registration" line, a synthesis's source as given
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
`python skills/add-dataset/scripts/thumbs.py <name>` draws its thumbnail, `<name>/thumb.webp`. Before the pull request, `fidopt lint --fix <name>` writes its `LICENSE.md` from the descriptor
(the licence, its SPDX terms, the use it allows, the note on it, the source), and `fidopt lint <name>`, with
`FIDOPT_DATASETS` naming the local copy, checks what the folder must hold: the descriptor's fields, its licence, its
`LICENSE.md` and its `use`, its checksums, its
`prepare.py` on the one interface, a derived dataset beside its source, its tracks as their other datasets define them,
subjects shared both ways. It prints "nothing to fix" when all is well.

## Storage

`fidopt build` writes every image, mask and label map as one OME-Zarr store, as [the protocol](protocol.md) says ("One
storage format"). An app is given the stores as they are, and returns NIfTI.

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
uploaded. At the root of each repository are its card and `partitions.json` (each dataset's test and development cases, and the bytes they take, which `fidopt datasets` shows), written after a merge (`hf_card.py`), never by hand; at the
root of `fideus-labs/fidopt`, the maintainers' surveys too (the screening lists, `truth_tools.json`) and the vocabulary of structures
(`structures.json`). fidopt reads the
descriptors from there, without the cases, and `fidopt get` the built cases.

A dataset is proposed as a pull request on the corpus repository of its licence, never on this repository. Copy the built
cases into its folder as `test/` and `development/`, then, with a free Hugging Face account:

```bash
hf auth login
# fideus-labs/fidopt-restrictive for a non-commercial dataset
hf upload fideus-labs/fidopt /path/to/<name> <name> --repo-type dataset --create-pr --commit-message "Add <name>"
```

The description says what the dataset is, who made its ground truth and how, its licence, and the track it joins. From
there it goes through three stages, brought, checked and accepted, as [Contributing](contributing.md) says.
