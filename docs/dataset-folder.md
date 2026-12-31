# A dataset's folder

What the folder of a dataset holds, and how its cases are built. This is the reference behind [Add a
dataset](add-dataset.md).

| In the folder | What it is |
|---|---|
| `dataset.json` | [the descriptor](#the-descriptor): what the dataset is, its cases, its ground truth |
| `prepare.py` | [turns the provider's files into cases](#the-preparepy-interface) |
| `LICENSE.md` | the license, written from the descriptor by `fidopt lint --fix` |
| `test/<case>/`, `development/<case>/` | [the built cases](#storage) |
| `checksums.json`, `checksums_development.json` | the checksum of every built file |
| `alignment/` | [the start of each pair](#the-start-of-a-pair), for a registration |
| `transforms/` | how a synthesis's target was registered to its source |
| `provenance/` | where its files come from |
| `leaderboards.json` | [the challenge's own leaderboards](#a-challenges-own-leaderboards), when it has some |
| `thumb.webp` | its picture, drawn by `python skills/add-dataset/scripts/thumbs.py <name>` |

A dataset is whole in its folder: nothing outside it changes when it is added.

## The descriptor

[What each file says](files.md) lists every key of `dataset.json`. What a table cannot say:

**Labels** take the name the corpus already gives the structure, TotalSegmentator's where it has it: `fidopt datasets
--structure spleen` finds the datasets that hold one. `structures.json`, at the corpus's root, holds the names that mean
the same and the groups (`kidneys`): add yours there when it needs either. Each structure is scored by name, so one
misspelled is scored against nothing.

**Tracks** are the leaderboards the dataset is ranked in, with others of the same kind of problem. Write the track as
its other datasets do (`"tracks": {"lung-ct": {"title": "Lung CT, same patient"}}`), with `"apart"` (the reason a track
is shown apart), `"truth"` and `"task"` when they say them, or give one of its own. `"family"` names the datasets its
development pairs are tuned with, if any.

**Several images of one modality** (BraTS's T1, T1Gd, T2 and FLAIR) are one vector image from `prepare.py`, its
components named in `channels`. A 2D image stays as delivered, color included.

**The license** is the most restrictive of the holders' latest statements, as an SPDX expression. Images and annotations
under different licenses join with `AND`: `"CC-BY-3.0 AND CC-BY-4.0"`. Other terms are `"LicenseRef-<terms>"`.

- A license that `licenses.json`, at the root of `fideus-labs/fidopt`, does not list is added there, with its name, its
  text and the use it leaves. That use says [which board](protocol.md#two-boards) ranks the dataset and which repository
  holds it.
- An archive that sets terms on all it gives is listed there too, under `archives`: its name, how its datasets are named
  (`doi`, `page`) and its `terms`. The page and the `LICENSE.md` of each dataset that comes from it then say them.

### Derived datasets

A dataset may be made from another, with no file copied. Its folder holds its descriptor and its `LICENSE.md` alone, in
the repository of its source.

| In the descriptor | Each case |
|---|---|
| `"from": {"dataset": "AMOS_CTCT", "images": ["fixed", "moving"]}` | an image of a registration pair, to segment, named `<pair>/<side>` |
| the same, with `"labels": "<set>"` | the same, with the source's other label set |
| `"from": {"dataset": ..., "source": "moving", "target": "fixed"}` | a pair, for a synthesis |

Cases, development cases, labels, license, `origin`, region and unit follow the source unless the descriptor says
otherwise.

## The `prepare.py` interface

A `prepare.py` turns the provider's files into one folder a case. Every one has the same interface, so that one command
can run any of them. Its docstring holds these two usage lines as they are here, four spaces before each:

```python
"""What it prepares, from where.

    python prepare.py RAW OUT [CASE ...]  the cases named, by default the descriptor's test and development cases
    python prepare.py --pool OUT          every case the provider holds, one empty folder each, for the draw
"""
```

`RAW` is a folder the script keeps what it downloads in, and reads what a provider only gives by hand. `OUT` receives
one folder a case. The script fetches the cases it is given and no more, and builds any case its pool lists, not only
the descriptor's.

`fidopt.corpus.fetch` holds what every script needs:

```python
from fidopt.corpus.fetch import pool, wanted

cases = {...}  # all the provider holds
pool(cases)    # answers --pool, and ends
for case, folder in wanted():
    ...  # write the case's files in folder
```

| To read | Use |
|---|---|
| a zip at an address | `open_zip`: only the files asked for are downloaded, and a zip that is not of the `size` pinned is refused |
| a tar | `open_tar` |
| a series of TCIA, a file of the Imaging Data Commons | `tcia_series`, `idc_file` |
| any other file | `download_file` |

- **Fetched in one command.** `"fetch": "RAW OUT"`, under the descriptor's `source`, says that the script downloads its
  data itself, without an account. `fidopt get <dataset>` then downloads, prepares and builds the development cases. It
  never builds a test case. Declare it once `fidopt get <dataset> && fidopt verify --dev <dataset>` passes on a clean
  machine.
- **Its modules.** One beyond fidopt's own dependencies goes into the `prepare` extra of `pyproject.toml`
  (`pip install 'fidopt[prepare]'`). The script imports it only to prepare cases, so that `--pool` runs without it.
- **Labels made in a further step.** A third line of the docstring, `python prepare.py --labels OUT [CASE ...]`, makes
  them on the cases already in `OUT`, and `fidopt get` runs it.
- **Code shared with another dataset.** Each has its own `prepare.py`, which runs the other's code on itself
  (`fidopt.corpus.sibling("<name>")`). The script reused keeps its call of `pool` and its loop under
  `if __name__ == "__main__":`.

## Draw and build

The commands are in [Add a dataset](add-dataset.md#the-steps). The local copy that `FIDOPT_DATASETS` names wins over the
corpus on Hugging Face, and the commands write into it: `fidopt draw` the cases, `fidopt build --record` the checksums,
`fidopt build` the start of each pair.

- **The draw** follows [the split](protocol.md#the-split). Name the cases left out of the pool in the draw's `held_out`,
  and the reason in `split`: it can then be done again. A dataset whose strata, replayed, no longer give its cases back
  keeps its draw's seed and count, without its strata.
- **What the build refuses**: a file cut short, a 4D image, landmark files whose rows do not pair.
- **What it cannot settle** it says after the case, on a line that starts with `look:` (a mask its own header places off
  its image, an empty label map, values that are no number): read each one before you go on.
- **`--record` with `--case`** writes the checksums of the cases built and leaves the others'.
- **`fidopt lint`** checks the folder's files, never the images.
- **`fidopt site OUT`**, from a clone of fidopt, draws the dataset's page as fidopt.io would, without its images, which
  the site reads from Hugging Face.

### The start of a pair

A registration pair that is not delivered aligned gets a start, held against the ground truth and redone where it is off
([the protocol](protocol.md#alignment)). `<name>/alignment/checked.json` keeps each pair's verdict.

- **How elastix computes it.** On Mattes mutual information inside each image's body: above -500 HU for a CT, above half
  of Otsu's threshold otherwise. It starts from a few positions (the bodies' centers of mass, the images' centers, the
  ends of the bodies, the peak of the cross-correlation), on images reduced to at most 512 pixels an axis. The run kept
  has the best overlap of the bodies, weighted by their normalized mutual information.
- **A start once made is kept.** After an image changed, delete `alignment/` before the build. The rows of a redone pair
  no longer stand until every method, `identity` included, is run on it again.

### Labels made by a network

A network's labels differ by a few pixels from one machine to another. So for a dataset whose `truth.quality` grades
some ground truth `"automatic"`, `--dev --record` also writes `fingerprints_development.json`: each label count of those
label maps and of the masks made from them, and the rows of its automatic landmarks. `verify --dev` accepts such a file
whose checksum differs when its fingerprint holds within the tolerance stated in `fidopt/corpus/build.py`. Every other
file stays exact.

Development cases taken from elsewhere grade their ground truth apart, in `development_source.quality`, which overrides
`truth.quality` for them: `{"labels": "automatic", "mask": "automatic"}`, say, for a network's labels and the masks a
script makes from them, where the test cases carry the provider's.

## Storage

`fidopt build` writes every image, mask and label map as one OME-Zarr store (NGFF 0.6, Zarr v3, sharded, lossless),
named after what it holds. Landmarks stay CSV. An app is given the stores as they are, and returns NIfTI.

```text
$FIDOPT_DATA/<dataset>/<split>/<case>/      split: test, development or train
    fixed.ome.zarr, moving.ome.zarr            registration, CT in Hounsfield units
    fixed_mask.ome.zarr, moving_mask.ome.zarr  optional
    image.ome.zarr, mask.ome.zarr              segmentation and synthesis
    truth/                                     labels, landmarks (CSV), the
                                               synthesis target: read by the
                                               scorer only
```

- **Level 0** is the image as built: its pixels, type and channels untouched, a channel axis first when there are
  several.
- **Coarser levels** halve each axis, down to one chunk (64 pixels a side in 3D, 512 in 2D): the mean of each block for
  an image, the most frequent label for a mask or a label map. They are for viewing. Nothing is scored on them, except
  on a dataset too large for memory.
- **The geometry** is whole in the format's own terms: each level's spacing and origin, then one transformation to the
  world (ITK's axes, LPS) that turns the image about its origin, for the half of the corpus whose axes are not the
  world's.

To read a case outside fidopt, `fidopt.corpus.store.read(path)` gives it as a SimpleITK image, its geometry whole. An
OME-Zarr reader that ignores the transformation to the world misses the rotation: a result on that grid is off the
case's, and refused.

## On Hugging Face

The corpus is one dataset repository a license, never mixed. `licenses.json` says the use each license leaves:

| Use | Repository | What the folder holds there |
|---|---|---|
| `open` | `fideus-labs/fidopt` | all of it |
| `restricted` | `fideus-labs/fidopt-restrictive` | all of it |
| `ask` | `fideus-labs/fidopt-restrictive` | its descriptor, `LICENSE.md`, `prepare.py` and checksums alone: its cases are never uploaded, each user builds them |

At the root of each repository are its card and `partitions.json` (each dataset's test and development cases, and the
bytes they take, which `fidopt datasets` shows). Both are written after a merge (`hf_card.py`), never by hand. At the
root of `fideus-labs/fidopt` are also the vocabularies of structures (`structures.json`) and of licenses
(`licenses.json`), and the maintainers' surveys: the screening lists (`screening*.json`) and `truth_tools.json`.

fidopt reads the descriptors from there, without the cases, and `fidopt get` the built cases.

## A challenge's own leaderboards

`leaderboards.json`, in the folder of a dataset taken from a challenge, holds each of the challenge's leaderboards as
the challenge shows it. The website shows them under the dataset's, [never ranked with
it](protocol.md#notes-time-and-the-challenges-own-leaderboards).

It is a list of boards, each `{"title", "url", "columns", "rows"}` with `"fetched"` (the day it was read) or `"source"`
(the paper of a table its organizers published), and an optional `"on"` and `"note"`. A cell is its text, or `{"text",
"url"}` for a link. `skills/add-dataset/scripts/leaderboard.py` reads a Grand Challenge one.
