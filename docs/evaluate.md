# Evaluate a method on fidopt

## TLDR

```bash
cd /path/to/your/method
# fidopt's skills, for your agent
npx skills add -y fideus-labs/fidopt
```

Then start your agent there and ask:

```text
Use the evaluate-method skill to evaluate the method in this
folder on fidopt's development cases. Choose the datasets it
applies to, and show me where it stands next to the baselines.
```

This needs no Hugging Face account. Bringing the method to fidopt does: [Add a method](add-method.md).

## The loop

```{include} ../skills/evaluate-method/SKILL.md
:start-after: Evaluate a method on fidopt
:relative-docs: ../../docs/
```

## Results computed elsewhere

Put one result per case in a folder, named `<case>.nii.gz` (a case `<pair>/<side>` as `<pair>__<side>`): for
registration a field, as [the run contract](contract.md) describes it; for segmentation a label map in the dataset's
label ids (`truth.labels` of its descriptor), scored on the structures the maps hold; for synthesis the synthetic image, in the target modality's units. A
label map and a synthetic image are on the case image's grid.

A case's images are OME-Zarr stores; `fidopt.store.read` gives one as a SimpleITK image, its grid with it. A zero field
for every development pair of a registration dataset, say:

```python
import os, SimpleITK as sitk
from fidopt import store
from fidopt.corpus import present, development_cases
os.makedirs("fields", exist_ok=True)
for case in present("L2R_HippocampusMR", development_cases("L2R_HippocampusMR")):
    fixed = store.read(case.fixed)
    field = sitk.Image(fixed.GetSize(), sitk.sitkVectorFloat32, fixed.GetDimension())
    field.CopyInformation(fixed)
    sitk.WriteImage(field, f"fields/{case.slug}.nii.gz")
```

For a segmentation or a synthesis, the image a method reads is `case.image`, and its result is on that image's grid;
a synthesis's real image is `case.target`, and its mask `case.mask`.

```bash
# fields, in millimetres
fidopt score my_method L2R_ThoraxCBCT --outputs /path/to/fields --dev
# Learn2Reg displacements, in voxels
fidopt score my_method L2R_ThoraxCBCT --outputs /path/to/disp --voxels --dev
# label maps
fidopt score my_method ACDC_Seg --outputs /path/to/maps --dev
# synthetic images
fidopt score my_method SynthRAD_BrainMRCT_Syn --outputs /path/to/images --dev
```

`fidopt score` reads the ground truth of the cases from your copy of the corpus and scores every case again each time, as
often as needed. The rows go to `$FIDOPT_DATA/results/submitted/` with `--dev`; without it, to `results/submitted/`,
the test cases scored, a line for your own eyes ([Protocol](protocol.md), "The test ground truth").
They show accuracy only: time and memory are measured only when the benchmark runs the method itself. On a large
dataset a field is in millimetres, on a grid that covers the fixed image.

## Cases that share a subject with a test case

A case that shares a subject with a test case, of this dataset or of another holding the same subjects (the
descriptor's `shared_subjects`), is given by `--count` and `--train` with a loud warning, and `--skip-shared` leaves
it out; `run` and `score` warn too when such cases are on the machine.
