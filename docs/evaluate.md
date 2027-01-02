# Evaluate your method

## TLDR

```bash
cd /path/to/your/method
# fidopt's skills, for your agent (needs Node.js)
npx skills add -y fideus-labs/fidopt
```

Then start your agent there (Claude Code, Codex) and ask:

```text
Use the evaluate-method skill to evaluate the method in this
folder on fidopt's development cases. Choose the datasets it
applies to, and show me where it stands next to the baselines.
```

## How it works

fidopt scores your method on your machine, with the scorer of the leaderboards. Nothing is sent, and you need no Hugging
Face account.

- **Development cases** come with their ground truth. Run on them as often as you like, and choose your settings there.
- **Test cases** are what the leaderboards score. Run on them once, at the end, and choose nothing on them. They are
  public with their ground truth, so nothing prevents it: this is a rule, for a person as for an agent.

There are two ways: score results you computed your own way, or [run your method as an app](#run-your-method-as-an-app),
which measures its time and memory too.

Without a terminal, a dataset's page saves its development cases and scores a segmentation's label maps, under "Try your
own method", with the same numbers.

(results-computed-elsewhere)=
## Score your own results

### 1. Install fidopt

```bash
# Python 3.11 or later. Without a GPU, add:
#   --extra-index-url https://download.pytorch.org/whl/cpu
pip install fidopt
# where the cases go, and a scratch folder with room, not /tmp
export FIDOPT_DATA=/path/to/corpus FIDOPT_WORK=/path/to/scratch
```

### 2. Get a dataset's development cases

```bash
# the datasets whose labels hold a structure: name, region, cases, size, license
fidopt datasets --task segmentation --structure spleen
# the development cases of one of them (200 MB)
fidopt get MSD_Spleen
```

### 3. Write one result a case

```python
import os
import SimpleITK as sitk
from fidopt.corpus import store, present, descriptor, development_cases

dataset = "MSD_Spleen"
print(descriptor(dataset)["truth"]["labels"])  # the ids to write: {'1': 'spleen'}
os.makedirs("maps", exist_ok=True)
for case in present(dataset, development_cases(dataset)):
    image = store.read(case.image)  # a SimpleITK image, in Hounsfield units for a CT
    labels = my_method(image)       # yours: a label map on the image's grid
    sitk.WriteImage(labels, f"maps/{case.slug}.nii.gz")
```

`case.slug` is the case's name as a file's: a case `<pair>/<side>` is written `<pair>__<side>`. [The other
tasks](#results-of-the-other-tasks).

### 4. Score them

```bash
fidopt score my_method MSD_Spleen --outputs maps --dev
```

Every case is scored again each time. A segmentation is scored on the structures its maps hold: one it misses on a case
counts 0, one it never writes is left out ([the rule](protocol.md#segmentation)).

### 5. Read the table

`fidopt score` ends with it, and `fidopt table MSD_Spleen --dev` prints it again. Here, a simple threshold:

```text
MSD_Spleen: MSD Spleen (10 development cases)
method     machine      cases failed  rank      Dice  Surface Dice   HD95 mm
my_method  submitted    10/10      0   1.0     0.0767        0.0581  176.2953
```

- **Dice** and **surface Dice** go from 0 to 1, 1 is perfect. **HD95** is a distance, 0 is perfect. [What each
  says](read.md#read-a-score).
- **rank** is the place among the methods run on this machine. The published scores are on the test cases: to compare
  here, score another method on the development cases too.
- **submitted** says that the results were computed elsewhere: their time and memory are not known.
- `--structures` adds the Dice of each structure, and `--json` gives the table as data.

(on-the-test-cases)=
### 6. Once, on the test cases

```bash
fidopt get MSD_Spleen --test
# the same loop over present(dataset), with no list: the test cases. Write them into another folder
fidopt score my_method MSD_Spleen --outputs maps_test
# your line, among the published ones
fidopt table MSD_Spleen
```

The line is for your eyes only: the leaderboards hold what the maintainers run. Its rows are in `results/submitted/` of
the folder you run from, those of `--dev` in `$FIDOPT_DATA/results/submitted/`.

### Results of the other tasks

One file a case, `<case>.nii.gz`:

| Task | The file holds | `case` gives | To check by hand |
|---|---|---|---|
| Segmentation | the label map, in the dataset's label ids, on the image's grid | `case.image` | `case.truth_labels` |
| Registration | the displacement field on the fixed image's grid, in the dataset's unit: millimeters unless its page says otherwise ([its convention](protocol.md#2-the-field-and-its-convention)) | `case.fixed`, `case.moving` | `case.labels`, `case.landmarks`: the fixed image's file, then the moving one's |
| Synthesis | the synthetic image, in the target modality's units, on the source image's grid | `case.image`, `case.mask` | `case.target` |

A field that moves nothing, for every pair of a registration dataset:

```python
import os
import SimpleITK as sitk
from fidopt.corpus import store, present, development_cases

os.makedirs("fields", exist_ok=True)
for case in present("L2R_HippocampusMR", development_cases("L2R_HippocampusMR")):
    fixed = store.read(case.fixed)
    field = sitk.Image(fixed.GetSize(), sitk.sitkVectorFloat32, fixed.GetDimension())
    field.CopyInformation(fixed)
    sitk.WriteImage(field, f"fields/{case.slug}.nii.gz")
```

```bash
fidopt score my_method L2R_HippocampusMR --outputs fields --dev
# Learn2Reg displacements, in pixels along the index axes
fidopt score my_method L2R_HippocampusMR --outputs disp --voxels --dev
```

## Run your method as an app

An app is a folder that KonfAI runs by its name. fidopt then runs the method itself, on every case, and measures its
time and memory. [Add a method](add-method.md#the-path) says how to make one. `FIDOPT_APPS` names the folder that holds
it while it is not published.

```bash
# the environment the apps run in, apart from fidopt's (about 15 GB with fidopt's own)
fidopt setup
export FIDOPT_APPS=/path/to/apps
# your app, run and scored on every development case
fidopt run me/my-apps:MyMethod MSD_Spleen --dev
# another set of settings, a line of its own (konfai-apps show <the app's folder> lists them)
fidopt run me/my-apps:MyMethod MSD_Spleen --dev --set iterations=50
# a published method, to compare with: fidopt table MSD_Spleen names them
fidopt run fideus-labs/fidopt-segmentation:MONAI_WholeBody MSD_Spleen --dev
# the development board: every method and setting run here
fidopt table MSD_Spleen --dev
# once, at the end, on the test cases
fidopt get MSD_Spleen --test
fidopt run me/my-apps:MyMethod MSD_Spleen
fidopt table MSD_Spleen
```

- **A `--dev` run** runs its cases again, so a method you changed is scored as it is now.
- **The line to beat.** On a registration or a synthesis, the first run also scores `identity`: the images left as they
  are.
- **A registration pair is already aligned**: run only your deformable stage.
- **A dataset its weights saw** is one the method is never run on (`trained_on` in its `app.json`).
- **To take a method off the development board**, delete its file, whose place `fidopt run --help` gives.

To have it ranked with the others, [propose it](add-method.md#propose-it): the maintainers then run it on the test
cases.

## More cases, to tune or to train on

```bash
# more development cases, on your machine only
fidopt get <name> --count 50
# the cases to train on: neither test nor development
fidopt get <name> --train --avoid avoid.txt
```

- **`--count N`** draws more development cases, with the dataset's seed and never a test case. Every `--dev` command
  takes them in, and the board says how many were added: lines on different cases do not compare.
- **`--avoid`** names the cases that share a subject with a test or a development case, which only a person can tell.
  The file is empty when there are none.
- **Where fidopt cannot fetch the data itself**, it says where to download it. Prepare it with the dataset's
  `prepare.py`, whose docstring says how, then give the folder to `fidopt build <name> --from /path/to/prepared`, with
  `--dev` or `--train`.
