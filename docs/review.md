# Correct a reference

## TLDR

```bash
cd /path/to/the/correction/folder
# the Hugging Face CLI, and your account for the pull request
curl -LsSf https://hf.co/cli/install.sh | bash
export PATH="$HOME/.local/bin:$PATH"
hf auth login
# fidopt's skills, for your agent
npx skills add -y fideus-labs/fidopt
```

Then start your agent there and ask:

```text
Use the correct-reference skill to propose <file> as a
correction of <dataset>, case <case>: <what is wrong>. Show me
the correction before you open the pull request.
```

## When a reference is wrong

A low score has two possible causes: the method's result is wrong, or the reference it is checked against (the ground
truth) is. If you find a wrong reference, send a corrected one, or only say what is wrong.

## From the site

1. **Open the case.** At the bottom of the dataset's page, *Correct a case*; or, in the viewer, *Correct it* under the images.
2. **Take its files.** The buttons give the image and its reference as `.nii.gz`, landmarks as `.csv`.
3. **Correct the file** in the tool you like. Change only what is wrong: every other voxel or point stays as it is.
4. **Choose the corrected file.** The page checks it before anything is sent, and says what it changes, structure by structure.
5. **Say what is wrong, and where**, then send. It becomes a pull request on Hugging Face under your own account (free).
   Where the page cannot sign you in, it gives the three steps to open it there.

No corrected file? A link under what you wrote opens a discussion that starts with it.

The maintainers answer on Hugging Face, which e-mails you. No score changes before they accept the correction.

## What the file must be

| Task | What you send |
|---|---|
| Segmentation | `labels`: the label map, on the grid of the one it replaces, in the dataset's label ids |
| Registration | `landmarks`: the two files `fixed_landmarks.csv` and `moving_landmarks.csv`, one row a point, the same point on the same row of both; `x,y,z` (`x,y` in 2D), no header, in millimeters (or the dataset's unit), in LPS, as ITK writes them. Or `fixed_labels` or `moving_labels`: the label map of that image, on its grid |
| Synthesis | `mask`: where the target must not be scored (the body changed between the two acquisitions, or the target is off the source). Or `target`: the target registered again to the source, on its grid |

In **3D Slicer**, load the label map as a segmentation and export it with the image as its reference volume. When a segment
is deleted, Slicer numbers the others again: if the page says that a structure you did not touch has changed, this is why.
Slicer shows points in RAS; export them in LPS.

A dataset made from another one (the organs of a registration pair, for one) shares its reference: the form names the
datasets a correction counts for.

## From Python

For an image too large for a browser, or many cases. A test case comes with `fidopt get <dataset> --test`; its files are OME-Zarr stores:

```python
import SimpleITK as sitk
from fidopt import store
from fidopt.corpus import cases

case = cases("AMOS_CTCT_Seg", ["pair_0192_0193/fixed"])[0]
sitk.WriteImage(store.read(case.image), "image.nii.gz")
sitk.WriteImage(store.read(case.truth_labels), "labels.nii.gz")
```

The `correct-reference` [skill](skills.md) has the script that opens the pull request.

## What the pull request holds

One folder, `corrections/<dataset>/<case>/<id>/`: the corrected file or files as sent, and `correction.json`:

| Key | What it says |
|---|---|
| `dataset`, `case` | the case corrected |
| `what` | what is corrected: a name of the table above |
| `replaces` | the corpus's file it corrects, when the site sends it |
| `note` | what is wrong, in the reader's words |
| `by` | the reader's Hugging Face name |
| `files` | the files beside it |

It goes to the corpus repository of the dataset's license, `fideus-labs/fidopt` or `fideus-labs/fidopt-restrictive`,
never on `main`. The dataset's page lists it: open, accepted (merged) or not accepted (closed).

## For the maintainers: accept one

`fidopt corrections` lists the open ones, without a Hugging Face login. A pull request is a reader's data: read every file at
the commit its branch points at, and check it against the case and its reference before using it.
`fidopt corrections <address of the pull request>` says what its label maps change, structure by structure, and the slices
they empty: more than its note says is a reason to look, or to refuse.

To accept it, merge the pull request, then build the case again with the corrected file and version the reference:

```bash
# every test case of the dataset that holds the file, for its checksums
fidopt get <dataset> --test
# then a local copy of its folder on Hugging Face, which the next commands write to
export FIDOPT_DATASETS=/path/to/datasets
# once, for a reference that has no version yet: its state before the correction
fidopt truth <dataset> --what "as released"
# the case as prepare.py makes it, the corrected file in place of its own: only this case is scored again
fidopt build <dataset> --from /path/to/cases --case <case> --record
fidopt truth <dataset> --what "the stomach of pair_0192_0193" --correction <address of the pull request>
```

Send the case, then the folder, to the corpus repository:

```bash
# fideus-labs/fidopt-restrictive for a dataset whose license is not open; one that is not redistributed
# (`ask` in licenses.json) sends its folder alone, never a case
hf upload fideus-labs/fidopt $FIDOPT_DATA/<dataset>/test/<case> <dataset>/test/<case> --type dataset
hf upload fideus-labs/fidopt $FIDOPT_DATASETS/<dataset> <dataset> --type dataset
```

A dataset made from another one (`"from"` in its descriptor) has no case to build: build the one it comes from, and give
both their versions, with the two `fidopt truth` lines. [The protocol](protocol.md) says what follows for the rows and the
leaderboard ("The ground truth's versions", and "Leaderboards"). A correction not accepted is closed with the reason.
