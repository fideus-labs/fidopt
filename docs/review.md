# Correct a reference

## TLDR

```bash
cd /path/to/the/correction/folder
# the Hugging Face CLI, and your account for the pull request
curl -LsSf https://hf.co/cli/install.sh | bash
export PATH="$HOME/.local/bin:$PATH"
hf auth login
# fidopt's skills, for your agent (needs Node.js)
npx skills add -y fideus-labs/fidopt
```

Then start your agent there (Claude Code, Codex) and ask:

```text
Use the correct-reference skill to propose <file> as a
correction of <dataset>, case <case>: <what is wrong>. Show me
the correction before you open the pull request.
```

## When a reference is wrong

A low score has two possible causes: the method's result is wrong, or the reference it is checked against (the ground
truth) is. If you find a wrong reference, send a corrected one, or only say what is wrong.

No score changes before the maintainers accept the correction. They answer on Hugging Face, which e-mails you.

## From the site

You need a browser and a free Hugging Face account.

1. **Open the case.** Choose the dataset among [the datasets](https://fidopt.io/#/datasets). At the bottom of its page
   is *Correct a case*. Or, in the viewer, *Correct it* under the images.
2. **Correct it.** Draw in the page ([the tools](#draw-it-in-your-browser)), or take the files, correct them in the tool
   you like and choose the corrected one, under *Corrected in another tool*. Change only what is wrong.
3. **Read what it changes.** The page checks the file before anything is sent, and says what it changes, structure by structure.
4. **Say what is wrong, and where**, then send. It becomes a pull request on Hugging Face under your own account. Where
   the page cannot sign you in, it gives the three steps to open it there.

**No corrected file?** A link at the bottom of the form opens a discussion that starts with what you wrote.

### Draw it in your browser

The case opens at its full resolution, its reference under the pen. Nothing leaves your machine until you send it, and
what you drew is kept in this browser until then.

| Tool | What it does |
|---|---|
| Brush, erase | draws or erases the structure chosen, as wide as you set |
| Outline | fills the area you draw around |
| Grow | takes the pixels alike around the pointer: scroll to take more or fewer, click to keep them |
| Model adds, model removes | click on a part that is missing, or that is too much: a model draws it. Only the part you point at changes |

The models run on your machine's GPU, and the first click downloads the one you use. nnInteractive draws any structure,
IMPACT-Seg-Lesion lesions; SAM 2.1 and SAM-Med3D are there too. Some are for non-commercial use: the page of each
method gives its license. A 2D image has no model.

For a synthesis, you mark where the synthetic image must not be compared with the real one. Landmarks are not drawn
here: send their files.

### Correct it in another tool

| Task | What you send |
|---|---|
| Segmentation | `labels`: the label map, on the grid of the one it replaces, in the dataset's label ids |
| Registration, by points | `landmarks`: two files, `fixed_landmarks.csv` and `moving_landmarks.csv`, one row a point, the same point on the same row of both. `x,y,z` (`x,y` in 2D), no header, in millimeters (or the dataset's unit), in LPS, as ITK writes them |
| Registration, by labels | `fixed_labels` or `moving_labels`: the label map of that image, on its grid |
| Synthesis | `mask`: where the synthetic image must not be compared with the real one (the body changed between the two scans, or the real image is misplaced). Or `target`: the real image registered again to the source, on its grid |

In **3D Slicer**, load the label map as a segmentation and export it with the image as its reference volume.

- When a segment is deleted, Slicer numbers the others again: if the page says that a structure you did not touch has
  changed, this is why.
- Slicer shows points in RAS: export them in LPS.

A dataset made from another one (the organs of a registration pair, for one) shares its reference: the form names the
datasets a correction counts for.

## Where to look

The [Contribute](https://fidopt.io/#/contribute) page lists places where the reference may be wrong. KonfAI Scout, a
vision model, found them as it read the methods' results, and it can be mistaken. Each has a picture: the reference in
orange, the result in cyan, the place in yellow. *Whole slice* shows where it is in the body.

- *Repair* opens the case there, to be drawn on. *Look* only shows it.
- *Report* shows what KonfAI Scout concluded on that result.
- Under each remark, say whether it is right: *Yes*, *No*, or that the result is wrong rather than the reference. Your
  answers stay in your browser until you send them, and KonfAI Scout is improved from them.

*Judge its remarks* asks about one at a time, which suits a phone. You can also practice, on label maps the page
damages, and take a place nobody has corrected: it earns 10 to 50 points once the maintainers merge your correction.

## From Python

For an image too large for a browser, or many cases. The files of a case are OME-Zarr stores: write them as `.nii.gz`,
correct them, then send them.

```bash
pip install fidopt
export FIDOPT_DATA=/path/to/corpus
fidopt get AMOS_CTCT_Seg --test
```

```python
import SimpleITK as sitk
from fidopt.corpus import store, cases

case = cases("AMOS_CTCT_Seg", ["pair_0192_0193/fixed"])[0]
sitk.WriteImage(store.read(case.image), "image.nii.gz")
sitk.WriteImage(store.read(case.truth_labels), "labels.nii.gz")
# of a pair: case.fixed, case.moving, case.labels and case.landmarks (the fixed image's, then the moving one's);
# of a synthesis: case.image, case.target
```

The [`correct-reference` skill](https://github.com/fideus-labs/fidopt/blob/main/skills/correct-reference/SKILL.md) has
the script that opens the pull request. [The TLDR](#tldr) has an agent do it.

### What the pull request holds

The site and the skill write it. One folder, `corrections/<dataset>/<case>/<id>/`, on the corpus repository of the
dataset's license (`fideus-labs/fidopt` or `fideus-labs/fidopt-restrictive`), never on `main`. It holds the corrected files
as sent, and `correction.json`:

| Key | What it says |
|---|---|
| `dataset`, `case` | the case corrected |
| `what` | what is corrected: a name of [the table above](#correct-it-in-another-tool) |
| `replaces` | the corpus's file it corrects, when the site sends it |
| `helped` | the models that helped to draw it in the page, when some did |
| `severity` | how grave KonfAI Scout says the error is, when the correction answers one of its remarks: what it earns |
| `note` | what is wrong, in the reader's words |
| `by` | the reader's Hugging Face name |
| `files` | the files beside it |

The dataset's page lists it: open, accepted (merged) or not accepted (closed, with the reason). How the maintainers
accept one is in [Contributing](contributing.md#accept-a-correction).
