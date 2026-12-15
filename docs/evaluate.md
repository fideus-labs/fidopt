```{include} ../.claude/skills/evaluate-method/SKILL.md
:start-line: 4
:relative-docs: ../../../docs/
```

## Results computed elsewhere

Put one result per case in a folder, named `<case>.nii.gz` (a case `<pair>/<side>` as `<pair>__<side>`): for
registration a field, as [the run contract](contract.md) describes it; for segmentation a label map in the dataset's
label ids (`truth.labels` of its descriptor); for synthesis the synthetic image, in the target modality's units. A
label map and a synthetic image are on the case image's grid.

```bash
# fields, in millimetres
fidopt score my_method L2R_ThoraxCBCT --outputs /path/to/fields --dev
# Learn2Reg displacements, in voxels
fidopt score my_method L2R_ThoraxCBCT --outputs /path/to/disp --voxels --dev
# label maps
fidopt score my_method ACDC_Seg --outputs /path/to/maps --dev
```

`fidopt score` reads the truth of the cases from your copy of the corpus and scores every case again each time, as
often as needed. The rows go to `$FIDOPT_DEV/results/submitted/` with `--dev`; without it, to `results/submitted/`,
the test cases scored against a truth you built yourself, a line for your own eyes: a test line is the server's.
They show accuracy only: time and memory are measured only when the benchmark runs the method itself. On a large
dataset a field is in millimetres, on a grid that covers the fixed image.

`fidopt submit my_method <dataset> --outputs DIR --server URL` sends the same files to a scoring server that holds
the truth of the test cases and answers with the line, never a case's score: a field within 0.01 mm, a label map and
a synthetic image without loss. An account scores a dataset three times in 30 days. No public server is open yet.

## Cases that share a subject with a test case

A case that shares a subject with a test case, of this dataset or of another holding the same subjects (the
descriptor's `shared_subjects`), is given by `--count` and `--train` with a loud warning, and `--skip-shared` leaves
it out; `run`, `score` and `submit` warn too when such cases are on the machine.
