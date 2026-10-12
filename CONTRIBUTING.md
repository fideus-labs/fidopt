# Contributing

## Add a method

Create `methods/<name>/` with three files:

- `setup.sh` installs the tool next to the script, at a pinned version: a release, a commit, exact pip versions.
- `run.sh` registers one pair (the contract is below).
- `method.json` describes it:

  ```json
  {"title": "My method", "summary": "One sentence on what runs.", "device": "gpu",
   "source": "https://...", "version": "1.2.3", "licence": "MIT", "paper": "Author et al., Venue 2025"}
  ```

  `"modalities"` and `"anatomy"` restrict it to the datasets it is made for, and `"dimensions": [2, 3]` says it takes
  2D datasets too (3D only by default).

Then check its output and run it:

```bash
imbench check <name> --gpu 0             # the field convention, on a synthetic pair
imbench run <name> <dataset>             # rows in results/<machine>/<name>/<dataset>.json
```

### The contract

```
run.sh FIXED MOVING OUTDIR FIXED_MODALITY MOVING_MODALITY [FIXED_MASK] [MOVING_MASK]
```

- **Input.** Two NIfTI images, their modalities (`ct`, `cbct`, `fluorescence`, `fundus`, `microct`, `mr`, `pet`, `spect`, `us`, `xray`, `photo`, `chlorophyll`) and the masks the dataset allows. The pair
  is already aligned, rigidly for one patient and by an affine transform between two subjects, so run only your
  deformable stage. A method never sees the ground truth. On a 2D dataset the images are 2D, as the provider
  delivers them: a colour or multiband image is one vector a pixel. If your tool reads one value a pixel, convert in
  `run.sh` and say how there (the ANTs and Demons adapters take the mean of the components); if it reads several, give
  it the components (the greedy and NiftyReg adapters).
- **Output.** `OUTDIR/DVF.nii.gz`, a float32 image on the fixed image's grid with one component per dimension (3, or 2
  on a 2D dataset). Each voxel holds the displacement `u` in millimetres (in the dataset's unit on a 2D dataset)
  along the world axes (ITK, LPS): the fixed point `x` matches `x + u(x)` in the moving image. This is what
  `sitk.DisplacementFieldTransform` and ANTs read.
- **Failure.** A non-zero exit, a missing or invalid field, or a timeout is recorded and scored as no registration.
- **Images too large for memory.** On a large dataset (whole slides, light-sheet volumes) `run.sh` is given each image
  and mask at its finest level within `"max_voxels"` (`method.json`, 2^24 voxels by default) and `"max_side"` voxels
  along any axis (a tool's own limit: 2048 for NiftyReg) as NIfTI, or, with `"ome_zarr": true`, the multiscale OME-Zarr
  stores themselves, to read the level it can hold. It writes
  `OUTDIR/DVF.nii.gz` on a grid of its choice, along the fixed image's axes, that covers the fixed image: the grid of
  the level it read does.

Every tool writes its displacement field its own way, and a field read the wrong way still gives a believable score.
`imbench check` catches this before any run: it shifts a test image by a known amount, asks the method to register
it back, and checks that the field finds that shift. For a network that only works on real anatomy, use a real case:
`imbench check <name> --on <dataset> <case>`.

### Tuned settings

Defaults compete with defaults. Settings chosen for a task, by a challenge's organisers or by the authors for their
entry, go in a variant `<name>@<configuration>`, declared under `"variants"` in `method.json` with its source and
the datasets it was configured for (see `methods/corrfield/method.json`). Variants are shown next to the
leaderboard and never ranked in it.

To tune your own settings, use the development pairs, never the test pairs:

```bash
imbench build <dataset> --from /path/to/cases --dev      # into $IMBENCH_DEV
imbench tune <name> --family lung-ct --try a="..." --try b="..."
```

Each setting reaches `run.sh` as `$IMBENCH_SETTINGS`. The families are in `datasets/families.json`.

## Score fields computed elsewhere

Put one field per test case in a folder, named `<case>.nii.gz`:

```bash
imbench score my_method Lung250M --fields /path/to/fields            # the format above, in millimetres
imbench score my_method L2R_OASIS --fields /path/to/disp --voxels    # Learn2Reg displacements, in voxels
```

The rows go to `results/submitted/`. They show accuracy only: time and memory are measured only when the benchmark
runs the method itself. On a large dataset a field is in millimetres, on a grid that covers the fixed image.

## Add a dataset

1. Write `datasets/<name>/dataset.json`: what the dataset is, its modalities, its licence, where its ground truth
   comes from and how good it is, and `source.layout`, which file of a case folder is the fixed image, the moving
   image, a mask, labels or landmarks (see `datasets/POPI/dataset.json`). If the pairs are not aligned, set
   `"aligned": false` and say how the corpus aligns them in `"alignment"`. A second label map, shown and never
   ranked, goes in `"other_labels": {"<set>": ["<fixed file>", "<moving file>"]}`. Two contrasts of one modality (a T1
   and a T2 MR) are named in `"contrasts"`, fixed first: a method that compares intensities is not run on them. A
   dataset of 2D images says `"dimension": 2` and its unit, `"unit"`: the unit of the provider's pixel size (`"µm"`,
   `"m"`), or `"px"` when it gives none, the spacing then 1 (see `datasets/FIRE/dataset.json`). Its images stay as
   delivered, in colour if they come in colour, and its landmarks are `x,y`.
2. If the provider's files need it, add a `prepare.py` that turns the archive into one folder per case.
3. Without an official split, name the development cases (`"development"`) and the draw (`"draw"`), then:

   ```bash
   imbench draw <name> --from /path/to/cases                     # the test cases, from the descriptor's seed
   imbench draw <name> --from /path/to/cases --development 10    # then ten development cases, the test cases unchanged
   imbench build <name> --from /path/to/cases --record           # the corpus and its checksums
   imbench build <name> --from /path/to/cases --dev --record     # the development pairs, into $IMBENCH_DEV
   imbench run identity <name>                                   # the "no registration" line
   ```

4. Add it to a track in `datasets/tracks.json`.

The corpus is not hosted publicly. Each user builds it from the original datasets, and `imbench verify` checks it.
Members of Fideus Labs can download the private copy instead
(`huggingface-cli download fideus-labs/ImagingBenchmarks --repo-type dataset --local-dir corpus`); it holds the test
pairs only, and the development pairs are built from the original datasets (`imbench build <name> --dev`):

```
$IMBENCH_DATA/<dataset>/<case>/
    fixed.nii.gz, moving.nii.gz              the pair, CT in Hounsfield units
    fixed_mask.nii.gz, moving_mask.nii.gz    optional
    truth/                                   labels and landmarks, read only by the scorer
```

Images too large for memory (whole slides, light-sheet volumes) take `"large": true` in the descriptor: they are built
as multiscale OME-Zarr stores, with the same names and `.ome.zarr` in place of `.nii.gz`, read by blocks from a
MetaImage, an uncompressed NIfTI or an OME-Zarr store (other formats are read whole); their axes must be the world axes
and their masks on their image's grid.

## Before a pull request

```bash
python tests/test_contracts.py
```
