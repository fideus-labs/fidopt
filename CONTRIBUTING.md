# Contributing

## Add a method

A method joins as a KonfAI app: one folder that runs the authors' code at a pinned version and writes its result in
the benchmark's convention. The same app is what people run, from `konfai-apps`, 3D Slicer or a server, so the line on
the board and the tool in their hands are one thing.

| file | what |
|---|---|
| `model.py` | the wrapper: an engine that calls the authors' code, and the KonfAI model that hands it the inputs: `RegistrationNet`, `SegmentationNet` or `SynthesisNet` |
| `baselines.py` | what every app shares, copied as it is from the templates |
| `Prediction.yml` | KonfAI's prediction config: `classpath: model:<Task>Net` and the method's settings |
| `app.json` | what the app is and how to cite it; a segmentation's `terminology` names its labels |
| `requirements.txt` | the authors' packages, pinned |

The templates are under `.claude/skills/wrap-method/templates/<task>/`. The published apps are the examples:
[fidopt-registration](https://huggingface.co/fideus-labs/fidopt-registration),
[fidopt-segmentation](https://huggingface.co/fideus-labs/fidopt-segmentation) and
[fidopt-synthesis](https://huggingface.co/fideus-labs/fidopt-synthesis) (private for now: ask us for access), and
Valentin Boussot's apps ([ImpactSeg](https://huggingface.co/VBoussot/ImpactSeg),
[TotalSegmentator-KonfAI](https://huggingface.co/VBoussot/TotalSegmentator-KonfAI),
[ImpactSynth](https://huggingface.co/VBoussot/ImpactSynth)).

The method is then a folder of its own, `methods/<name>/` of the apps repository of its task on Hugging Face
(`fideus-labs/fidopt-registration`, `fidopt-segmentation` or `fidopt-synthesis`), beside the apps themselves
(`<App>/app.json`). Its `method.json` names the app and says what runs:

```json
{"title": "My method", "summary": "One sentence on what runs.", "app": "me/my-apps:MyMethod", "device": "gpu",
 "source": "https://...", "version": "1.2.3", "licence": "MIT", "paper": "Author et al., Venue 2025"}
```

- **Licence.** An SPDX identifier among the open ones the benchmark admits: MIT, Apache-2.0, BSD-2-Clause,
  BSD-3-Clause, ISC, Zlib, CC0-1.0, Unlicense, for the code and for the weights. A method under another licence
  (non-commercial, share-alike, copyleft, custom) can be run: its results are shown apart, ranked nowhere. A method
  with no licence, or whose terms forbid running it here, is not added.
- **Where it runs.** `"modalities"` and `"anatomy"` restrict it to the datasets it is made for, and
  `"dimensions": [2, 3]` says it takes 2D datasets too (3D only by default). A method names the channels it reads in
  `"channels"`, in its order (`["t1", "t1c", "t2", "flair"]`, or `["t1"]`): it runs on the datasets whose
  `"channels"` hold all of them and is given those, in that order, one channel as a single image. A method without
  the key, or naming one channel, runs on single-image datasets.
  `"monomodal": true` keeps a method that compares intensities directly off pairs of two modalities or two contrasts;
  `"masks": "required"` runs it only on the datasets that give masks. A segmentation method names the structures it
  writes in `"structures"`: it runs where the dataset's truth holds at least one of them (names matched as in
  scoring).
- **What it saw.** `"trained_on"` lists the datasets whose cases its weights saw: it is never run on them.
- **Which app.** `"app"` is `<repository>:<app>` on Hugging Face (`"fideus-labs/fidopt-registration:ANTs_SyN"`,
  `"VBoussot/ImpactSynth:MR"`), `{variant}` standing for the variant's name where each variant is a preset
  (`"VBoussot/ImpactReg:{variant}"`); `"set"` gives it settings, passed as `--set NAME=VALUE` (`["masks=true"]`), and
  `"tta"` the test-time copies its authors run (`3`), which konfai-apps runs none of unless told. A variant may name
  its own app and settings, or `"app": null` where no app runs it.
- **Tuned settings.** `"tier": 2` marks settings chosen for a task (below). `"board": false` runs a method and keeps
  its rows without showing them. `"unofficial": true` shows a method that was brought and is not accepted yet, after
  the ranked lines ("What is brought").

An agent can do this for you: the `wrap-method` skill (`.claude/skills/`) writes the app from a template per task and
checks it, `add-method` is the order of work, from the licence of the code and the weights and the training data
against the test cases to the run, and `verify-method` reviews a method the way a maintainer does.

Then check it and run it, with `FIDOPT_APPS=/path/to/apps` (a folder named like the app inside) while the app is not
published yet, and `FIDOPT_METHODS=/path/to/methods` (a folder holding `<name>/method.json`) while the method's folder
is not:

```bash
fidopt check my_method --gpu 0                        # the licence, then the field convention on a synthetic pair
fidopt check my_method --on <dataset> <case> --gpu 0  # on a real case, for a network trained on anatomy
fidopt run my_method <dataset>                        # rows in results/<machine>/my_method/<dataset>.json
fidopt table <dataset>                                # your line beside the published ones (--json for an agent)
```

Before it has a folder, an app of fidopt's repository of its task runs by its name: `fidopt check konfai_app@<App>`
(registration), `konfai_segmentation@<App>`, `konfai_synthesis@<App>`.

To propose the method, open a pull request on the apps repository of its task on Hugging Face, never on this
repository: its app folder `<App>/` and `methods/<name>/method.json`. `hf upload` with `--create-pr`, or
`huggingface_hub`'s `create_pr=True`, opens one. No check runs on it by itself: the maintainers run `fidopt check-app`
and `fidopt check` before they merge it.

Your rows stay on your machine; Git ignores them. The published scores' one copy is on Hugging Face (PROTOCOL.md,
"What is kept"), and `fidopt publish` is how the maintainers add to it. Beside the rows, `<dataset>.evaluation.yml` is how they were scored: the `Evaluation.yml` KonfAI ran, every default
resolved, the scratch folder written `$WORK`. It is rewritten by every run that scores rows.

### The contract

**Registration.** Inputs `Fixed`, `Moving` and, when the dataset gives them, `FixedMask`, `MovingMask` (KonfAI gives
a mask of ones when none is given, which `Registration` turns into `None`). Output `DisplacementField`.

- **Input.** The two images (the benchmark writes them from the corpus's OME-Zarr stores) and the masks the dataset
  allows; their modalities (`ct`, `cbct`, `fluorescence`, `fundus`, `microct`, `mr`, `pet`, `spect`, `us`, `xray`,
  `photo`, `shg`, `brightfield`, `chlorophyll`, `optical`, `sar`, `em`), if the tool needs them, are read off the
  intensities or given as settings. The pair is already aligned, rigidly for one patient and by an affine transform
  between two subjects, so run only your deformable stage. The exception is a dataset scored as a rigid registration
  (`"registration": "rigid"` in its descriptor): its images are left where their provider put them, and it is run
  only by a method whose `method.json` says `"rigid": true`, a preset that runs its rigid stage alone and writes that
  transform as the field. A method never sees the ground truth. On a 2D dataset the images are 2D, as the provider
  delivers them: a colour or multiband image is one vector a pixel. If your tool reads one value a pixel, convert in
  the app and say how in `app.json` (ANTs and Demons are given the mean of the components here); if it reads several,
  give it the components (greedy, NiftyReg).
- **Output.** On the fixed image's grid, one component per dimension (3, or 2 on a 2D dataset). Each voxel holds the
  displacement `u` in millimetres (in the dataset's unit on a 2D dataset) along the world axes (ITK, LPS): the fixed
  point `x` matches `x + u(x)` in the moving image. This is what `sitk.DisplacementFieldTransform` and ANTs read. The
  engine returns it as a float32 array `[D, k, j, i]` (components first, then the array axes in NumPy order); an app
  that writes a transform (`Transform.h5`) has it sampled on the fixed grid.
- **Failure.** An error, a missing or invalid field, or a timeout is recorded and scored as no registration.
- **Images too large for memory.** On a large dataset (whole slides, light-sheet volumes) the app is given each image
  and mask at its finest level within `"max_voxels"` (`method.json`, 2^24 voxels by default) and returns its field on
  that level's grid, which covers the fixed image.

Every tool writes its displacement field its own way, and a field read the wrong way still gives a believable score.
`fidopt check` catches this before any run: it shifts a test image by a known amount, asks the method to register
it back, and checks that the field finds that shift. For a network that only works on real anatomy, use a real case:
`fidopt check <method> --on <dataset> <case>`.

**Segmentation.** Inputs `Volume` (one image; on a dataset with `"channels"`, a vector image, one component per
channel in the descriptor's order) and `Mask` (the mask a dataset gives, when it gives one and `app.json` declares a
second input). Output `Segmentation`.

- **Output.** The label map on the image's grid, in the method's own label ids, each named in `app.json`'s
  `terminology` (`{"1": {"name": "spleen", "color": "#4B79EA"}}`). The benchmark matches the names with the dataset's
  (`fidopt/structures.json`: aliases and merges, `kidneys` being `kidney_left` and `kidney_right`; TotalSegmentator's
  spelling where it has the structure) and scores every structure the case's truth holds among those the method
  writes (its `"structures"`): one of them it does not produce on a case counts 0, one it writes where the truth has
  none is a false positive at 0, the dataset's structures it never writes are left out, and the line says its
  coverage and how many it produced. The engine returns `[1, k, j, i]`.
- **Failure.** An error, a missing or invalid map, or a timeout is recorded and scored as an empty map.

`fidopt check <method> --on <dataset> <case>` scores the method on one case, structure by structure.

**Synthesis.** Inputs `Volume` (the image of the source modality; a source of several channels is a vector image, as
for a segmentation) and `Mask` (as above). Output `Synthetic`; `app.json` names the two modalities
(`"modalities": ["mr", "ct"]`).

- **Output.** The synthetic image of the target modality on the input's grid, in that modality's units (Hounsfield
  units for a CT), finite everywhere. The engine returns `[1, k, j, i]`.
- **Scoring.** Inside the body (the dataset's mask, or the real image's Otsu body): the mean absolute error, the PSNR
  and the SSIM against the real image of the target modality, as SynthRAD scores them. A failed case is recorded
  with its error.

`fidopt check <method> --on <dataset> <case>` scores the method on one case against an image that knows
nothing, a constant at the real image's median.

### Tuned settings

Defaults compete with defaults. Settings chosen for a task, by a challenge's organisers or by the authors for their
entry, go in a variant of their own whose `"set"` passes them to the app, with `"tier": 2`, its source and the
datasets it was configured for (`"datasets"`). Variants are shown next to the leaderboard and never ranked in it.

Tune your own settings on the development pairs, never on the test pairs: `fidopt build <dataset> --from
/path/to/cases --dev` builds them into `$FIDOPT_DEV`.

## Inspect results with KonfAI Scout

`fidopt run METHOD DATASET --scout PROVIDER[:MODEL]`, and the same flags on `fidopt tune`, hand each scored output to
KonfAI Scout (KonfAI's `konfai-scout`) while it is still on disk: a vision model looks at the case slice by slice, zooms
on what looks off, measures regions with KonfAI Eval and writes down localised defects with their evidence. The
inspection goes the way the method ran, through its KonfAI app: `konfai-apps inspect`, by the runner the apps are run
with (the venv of `fidopt/runners/konfai_app`, or `FIDOPT_APP_RUNNER`), which holds `konfai-scout`. A method without an app (an
adapter, a method still in development, results computed elsewhere) goes to Scout's own command line, `konfai-scout
inspect`, in the same environment; fidopt installs nothing for either. Scout judges blind (its default), the model told neither the case's
name nor the method. A case's truth goes to Scout only when it is a
development case, one of its dataset's development pairs or a case read from `$FIDOPT_DEV`, and never when it is one of
the dataset's test cases: a test case is inspected on its images and the method's output alone. The reports land beside
the rows under `results/<machine>/<method>/<dataset>.scout/<case>/` (`report.json`, `report.md`, the evidence images)
with `counts.json`, the report exported at the `counts` level: the verdict and the observations counted by kind, defect
and severity. The rows and the published scores do not change. `fidopt publish` sends the reports with the rows, to
`scout/` of the results' dataset, laid out the same; the paths of this machine a report names are cut to file names, or written from `~`.
A published report shows the slices Scout looked at, and no test case's reference, which Scout is never handed; the
site shows the reports of the openly licensed datasets, and those of another dataset in a local build only (one given
`$FIDOPT_WORK`), as its thumbnails. `--scout scout` reads with Scout's own model on this machine, on the GPU of the
run, which needs 24 GB, served by vLLM, which must be on the `PATH` (`uv tool install vllm==0.33.0`, in an environment
of its own), and reads at the `standard` depth only; images leave the machine only under `--scout-allow-cloud`; `--scout openai --scout-base-url
http://localhost:11434/v1` uses a local model of yours, `--scout mock` runs the loop with no model at all.
`--scout-depth quick`, `standard` or `deep` sets how far an inspection looks.

Beside each report, `judge/` holds what a person needs to say whether Scout is right, for every error it stands behind:
its place drawn three ways with its box, the whole slice it lies in, and the region around it at the image's own
resolution, drawn by `fidopt/scout_readers.py` in the environment that holds Scout, from the files Scout was handed:
a test case's without its truth, so that none of it shows a test case's reference. The site shows them, the published ones and this machine's, where they improve something: a method's page shows the remarks that
blame its results, and a dataset's page ends with its truth, its versions and the remarks that blame it (no page of
its own: "Contribute" lists those Scout flags, then the challenges'). On either, a reader judges one remark at a time, without
being told the method or the dataset it is not on, and a workbench opens where the region is looked at and a
reference retouched (a segmentation) or a target marked where it is off its source (a synthesis).
`fidopt site OUT --serve PORT`, the local host #25 had removed and that the judging and the retouching need, keeps
the readers' votes in `OUT/votes.jsonl`; on fidopt.io, a static host, a reader's answers stay in their browser. With
`--assist METHOD`, a prompted method ("Segmentation from prompts" in `PROTOCOL.md`) draws on the workbench from a
reader's clicks or from the box of Scout's remark, in the session it is scored in.

On the judging card, "Open the whole case in 3D" opens a remark's whole case in the site's viewer, without saying
whose result it is. The local `--serve` hands the viewer the case's own files, the NIfTI ones the report names; a
host without them says so.

### Corrections of a reference

A correction is a pull request on the corpus's dataset on Hugging Face, `fideus-labs/fidopt`, opened by the reader under
their own Hugging Face account: the workbench's retouch or mask, or a file the reader made in their own tool, sent from
the truth at the bottom of the dataset's page, the case chosen there. The page signs the reader in with Hugging Face in the browser (OAuth with PKCE,
the app whose client id `FIDOPT_HF_CLIENT_ID` gives the site's build; its token stays in the tab and goes to
huggingface.co alone) and opens one commit as a pull request, never on `main`, that adds
`corrections/<dataset>/<case>/<id>/`: `correction.json` (the dataset, the case, the structure, the kind: `retouch`,
`mask` or `file`, the remark of Scout it answers, the reader's note and Hugging Face name, the files beside it; for a
retouch, `base`, the revision of the published results whose region the reader drew on), and the correction:
`<kind>.json` and `<kind>.bin` for the workbench's region (where it sits, and its labels, 16 bits a voxel), or the file
as sent. What is drawn waits in the tab while the reader signs in. A build without a client id says what to upload,
under which name, and where, for the reader to open the pull request on Hugging Face. The dataset's page and the case's list the corpus's correction pull requests: open, accepted
(merged) or not accepted (closed).

`fidopt corrections` lists the open ones with your own Hugging Face login, and `fidopt corrections --apply PR FILE`
puts a pull request's retouch back in its reference (a mask on the source's grid) as an image on the case's grid, from
the report of the result it was drawn on, this machine's or a published one (`--truth` when that report names no
reference). A pull request is a reader's data: every file of it is read at the one commit its branch points at, and its
region is checked to lie in its image. A retouch writes only the voxels its reader changed against the region at its
`base`, so that a correction accepted since keeps its own; one without a `base`, or whose region cannot be read there,
is refused. Accepting a correction is
merging its pull request on Hugging Face and versioning the new reference in the corpus: `fidopt truth DATASET --what
"..." --correction URL` adds a version to the dataset's truth, a UUIDv7 (PROTOCOL.md, "The truth's versions"). The
scores that follow are the corpus's to rescore, each row recording the version it was scored against; the leaderboard
moves to the new version once rows are scored against it. Nothing changes before.

### What is brought

A method or a dataset is brought as an issue on this repository, labelled `brought` and `method` or `dataset`: opened
with the repository's templates ("Bring a method", "Bring a dataset", which the site's "Contribute" and "Submit" pages
link). From there everything is decided on GitHub, by who maintains the repository: the site holds no maintainer's
list and no decision of its own.

1. **Brought.** The issue is open. Nothing runs yet.
2. **Unofficial**, the label `unofficial`. A maintainer has read what was brought and checked that it runs: for a
   method, its `method.json` with `"unofficial": true`, `fidopt check METHOD`, then `fidopt run` on the datasets it
   applies to and `fidopt publish`; for a dataset, its descriptor with `"unofficial": true` and `fidopt build`. Its
   results are on the site, tagged unofficial: a method's lines follow the ranked ones and are ranked nowhere, a
   dataset is ranked on the research board only. A method is somebody else's code: it is read before it is run, and
   run as every method is, without network and without the annotations.
3. **Accepted**, the label `accepted`. `"unofficial"` leaves the file: the method is ranked, the dataset joins the
   official board when its licence admits it. An issue closed without that label is **rejected**, and says why.

## Score results computed elsewhere

Put one result per case in a folder, named `<case>.nii.gz` (a case `<pair>/<side>` as `<pair>__<side>`): for
registration a field, in the format above; for segmentation a label map in the dataset's label ids (`truth.labels`
of its descriptor); for synthesis the synthetic image, in the target modality's units. A label map and a synthetic
image are on the case image's grid.

```bash
fidopt score my_method L2R_ThoraxCBCT --outputs /path/to/fields --dev          # fields, in millimetres
fidopt score my_method L2R_ThoraxCBCT --outputs /path/to/disp --voxels --dev   # Learn2Reg displacements, in voxels
fidopt score my_method ACDC_Seg --outputs /path/to/maps --dev                  # label maps
```

`fidopt score` reads the truth of the cases from your copy of the corpus and scores every case again each time, as
often as needed. The rows go to `$FIDOPT_DEV/results/submitted/` with `--dev`; without it, to `results/submitted/`,
the test cases scored against a truth you built yourself, a line for your own eyes: a test line is the server's
(below). They show accuracy only: time
and memory are measured only when the benchmark runs the method itself. On a large dataset a field is in
millimetres, on a grid that covers the fixed image.

A `prepare.py` has one interface, so that one command can run any of them:

```bash
python prepare.py RAW OUT [CASE ...]   # the cases named, by default the descriptor's test and development cases
python prepare.py --pool OUT           # every case the provider holds, one empty folder each, for the draw
```

`RAW` is a folder the script keeps what it downloads in, and reads what a provider only gives by hand; `OUT` receives
one folder a case. It fetches the cases it is given and no more, and builds any case its pool lists, not only the
descriptor's: `--count` and `--train` ask for others. A dataset that shares another's code has its own `prepare.py`,
which runs that code on itself. `"fetch": "RAW OUT"`, under the descriptor's `source`, says that the script
downloads its data itself, without an account.
`fidopt get <dataset>` then downloads, prepares and builds the dataset's development cases in one command, never a test
case. Declare `"fetch"` once `fidopt get <dataset> && fidopt verify --dev <dataset>` passes on a clean machine.
A module a script needs beyond fidopt's own dependencies goes into the `prepare` extra (`pip install
'fidopt[prepare]'`), and the script imports it only to prepare cases, so that `--pool` runs without it.

The development cases a descriptor lists are few, and the same for everyone. `--count N`, on `fidopt build --dev`
and on `fidopt get`, brings them up to N on your machine, drawn from the provider's cases as `fidopt draw` draws them
and never a test case. They are listed in `$FIDOPT_DEV/<dataset>/development.json`, not in the repository, and
`run --dev`, `score --dev`, `table --dev` and `tune` take them in. `--train --avoid FILE`, on either command, builds
the cases a method may train on into `$FIDOPT_TRAIN`: neither test nor development, nor held out by the draw, nor in
FILE, the cases that share a subject with a test or development case, which only a person can name. A case that
shares a subject with a test case, of this dataset or of another holding the same subjects (the descriptor's
`shared_subjects`), is given with a loud warning, and `--skip-shared` leaves it out; `run`, `score` and `submit`
warn too when such cases are on the machine.

`fidopt submit my_method <dataset> --outputs DIR --server URL` sends the same files to a scoring server that holds
the truth of the test cases and answers with the line, never a case's score: a field within 0.01 mm, a label map and
a synthetic image without loss. An account scores a dataset three times in 30 days. No public server is open yet.


## Add a dataset

The corpus's rules (licence, ground truth, no image twice, the split, the review) are in the `add-dataset` skill,
`.claude/skills/add-dataset/SKILL.md`. This section is the reference for the descriptor and the commands. Read a
published dataset of the same task first: `WAWTACE` (segmentation), `AMOS_CTCT` (registration with labels),
`LiverDIRQA` (landmarks), `FIRE` (2D), `BraTS2021` (several MR sequences), `SynthRAD_MRCT_Syn` (synthesis).

### The descriptor

`<name>/dataset.json`, in the corpus repository of the dataset's licence on Hugging Face (below):

| Key | What it holds |
|---|---|
| `title`, `description` | the dataset's name, and one sentence on what a case is |
| `task` | `registration` (the default), `segmentation` or `synthesis` |
| `modalities`, `anatomy` | `["ct", "ct"]`, `"lung"`; for synthesis, the source then the target |
| `origin` | the dataset's own pages, papers and code |
| `licence`, `spdx`, `use` | the licence in words, as an SPDX expression, and `open`, `non-commercial` or `ask` |
| `cases`, `development` | the test and development case names |
| `draw` | how they were drawn: `seed`, `count`, `strata`, `held_out` (cases left out of the pool), and `name` when the draw was made under another dataset name |
| `split` | two or three sentences on how the cases were chosen |
| `truth` | what results are checked against (below) and its `quality`: `expert`, `semi-automatic`, `automatic`, `synthetic` or `provider` |
| `source` | `prepare` (the script) and `layout`: which file of a case folder is which image |
| `notes` | short facts a reader needs: where the truth falls short, how aligned the pairs start |

The `layout` names a case folder's files:

- **Registration:** `fixed`, `moving`, and optionally `fixed_mask`, `moving_mask`, `fixed_labels`, `moving_labels`,
  `fixed_landmarks`, `moving_landmarks` (see `POPI`).
- **Segmentation** (`"task": "segmentation"`): `image`, `labels`, and optionally `mask` (given to methods) and
  `ignore` (taken out of both the truth and the prediction before scoring, never given to methods).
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
  resampled. It then holds the start against the truth and redoes it from the truth's translation where it is far
  (PROTOCOL.md, "Alignment"); `<Name>/alignment/checked.json` keeps each pair's verdict. A row keeps the build of its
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

The licence: the official board, a public release and a paid service take only datasets whose every part allows
commercial use; the research board takes every dataset (`LICENCES` in `fidopt/corpus.py`: CC0, PDDL, CC BY, CC BY-SA, ODC-By, ODbL, MIT, Apache-2.0, BSD).
Images and annotations under different licences join with `AND`: `"CC-BY-3.0 AND CC-BY-4.0"`. Other terms are
`"LicenseRef-<terms>"`, no stated licence `"NOASSERTION"`.

### Build

A `prepare.py` turns the provider's files into one folder a case. Where its labels are a further step, a third line,
`python prepare.py --labels OUT [CASE ...]`, makes them on the cases already in `OUT`, and `fidopt get` runs it.

Work in a local copy of the dataset's folder: `FIDOPT_DATASETS` names the folders that hold such copies
(`<folder>/<name>/dataset.json`, `prepare.py`), which win over the corpus on Hugging Face. `fidopt draw` writes the
cases into that descriptor, `fidopt build --record` the checksums beside it, and `fidopt build` the pairs' starts into
its `alignment/`. Then:

```bash
fidopt draw <name> --from /path/to/cases                      # the test cases, with the descriptor's seed
fidopt draw <name> --from /path/to/cases --development 10     # the development cases, the test cases unchanged
fidopt draw <name> --from /path/to/training --development 10  # or from the provider's training split
fidopt build <name> --from /path/to/cases --record            # the test cases as OME-Zarr, and their checksums
fidopt build <name> --from /path/to/cases --dev --record      # the development cases, into $FIDOPT_DEV
fidopt verify <name> && fidopt verify --dev <name>            # every file against the recorded checksums
fidopt run identity <name>                                    # the "no registration" line
```

A network's labels differ by a few voxels from one machine to another. So for a dataset whose `truth.quality` grades
some truth `"automatic"`, `--dev --record` also writes `fingerprints_development.json`: each label count of those label
maps and of the masks made from them, and the rows of its automatic landmarks. `verify --dev` then accepts such a file
whose checksum differs when its fingerprint holds within the tolerance stated in `fidopt/build.py`; every other file
stays exact. Development cases taken from elsewhere grade their truth apart in `development_source.quality`, which
overrides `truth.quality` for them (`{"labels": "automatic", "mask": "automatic"}`: a network's labels and the masks a
script makes from them, where the test cases carry the provider's).

A dataset is whole in its folder: nothing outside it changes when it is added. Its descriptor defines the tracks whose
boards rank it, as the other datasets of the track do (`"tracks": {"lung-ct": {"title": "Lung CT, same patient"}}`,
with `"apart"`, the reason a track is shown apart, `"truth"` and `"task"` when it says them), and the family its
development pairs tune (`"family"`), if any.
`python .claude/skills/add-dataset/scripts/thumbs.py <name>` draws its thumbnail, `<name>/thumb.webp`. The card and the
partition manifest (`partitions.json`) of each repository are rewritten from the descriptors after a merge
(`hf_card.py`), never by hand. Before the pull request, `fidopt lint --fix <name>` writes its `LICENSE.md` from the descriptor
(the licence, its SPDX terms, the use it allows, the note on it, the source), and `fidopt lint <name>`, with
`FIDOPT_DATASETS` naming the local copy, checks what the folder must hold: the descriptor's fields, its licence, its
`LICENSE.md` and its `use`, its checksums, its
`prepare.py` on the one interface, a derived dataset beside its source, its tracks as their other datasets define them,
subjects shared both ways. It prints nothing when all is well.

### Storage

`fidopt build` writes every image, mask and label map as one OME-Zarr store (NGFF 0.5, Zarr v3, lossless) and checks
it reads back as the same image. NGFF 0.5 has no rotation, so the full geometry is also kept in the store's `konfai`
attribute. Methods are still given NIfTI and return NIfTI.

```
$FIDOPT_DATA/<dataset>/<case>/
    fixed.ome.zarr, moving.ome.zarr              registration, CT in Hounsfield units
    fixed_mask.ome.zarr, moving_mask.ome.zarr    optional
    image.ome.zarr, mask.ome.zarr                segmentation and synthesis
    truth/                                       labels, landmarks (CSV), the synthesis target: read by the scorer only
```

To read a case outside fidopt, `fidopt.store.read(path)` gives it as a SimpleITK image, its geometry whole. An
OME-Zarr reader alone gets the voxels and the spacing but not the rotation, which the `konfai` attribute holds: a
result on that grid is off the case's, and refused. `fidopt build --nifti` writes NIfTI instead of OME-Zarr.

### On Hugging Face

The corpus is one dataset repository a licence, never mixed: `fideus-labs/fidopt` holds the datasets whose descriptor
says `"use": "open"`, `fideus-labs/fidopt-restrictive` those that say `"non-commercial"`. A dataset whose `use` is
`ask` is published in neither. Each dataset is a folder `<name>/`: `dataset.json`, `LICENSE.md`, `prepare.py`, `checksums.json`,
`checksums_development.json`, `alignment/`, `transforms/` (how a synthesis target was registered to its source),
`provenance/`, `thumb.webp`, and its cases, `test/<case>/` and `development/<case>/`; a `PENDING.md` marks a split not
uploaded. A derived dataset has its descriptor and its `LICENSE.md` alone, in the repository of its source. Nothing about a dataset lies outside
its folder. At the root of each repository are its card and `partitions.json`, written from the descriptors; at the
root of `fideus-labs/fidopt`, the maintainers' surveys too (the screening lists, `truth_tools.json`). fidopt reads the
descriptors from there, without the cases.

The cases are built by each user from the original datasets. Members of Fideus Labs can download them instead:
`hf download fideus-labs/fidopt --repo-type dataset --local-dir corpus`. Link a split into `$FIDOPT_DATA/<dataset>` or
`$FIDOPT_DEV/<dataset>` to use it.

To propose a dataset, open a pull request on the corpus repository of its licence, never on this repository: its
folder, with the built cases copied into it as `test/` and `development/`, sent by
`hf upload fideus-labs/fidopt /path/to/<name> <name> --repo-type dataset --create-pr` (or `huggingface_hub`'s
`create_pr=True`). No check runs on it by itself: the maintainers build and verify the dataset before they merge it.

## Where fidopt reads and writes

| Variable | What it names |
|---|---|
| `FIDOPT_DATA` | the built corpus: the test cases, with their truth |
| `FIDOPT_DEV` | the development cases (`fidopt get`, `--dev`), and their rows under `results/` |
| `FIDOPT_TRAIN` | the cases a method may train on (`--train`) |
| `FIDOPT_WORK` | scratch: downloads being prepared, a run's outputs and logs, the evaluation's workspace; the system's temporary folder unless set, often too small for 3D datasets |
| `FIDOPT_RESULTS` | the rows `fidopt run` writes, `results/` of the repository unless set |
| `FIDOPT_MACHINE` | the machine a run's rows are filed under, `results/<machine>/`; the hostname unless set |
| `FIDOPT_DATASETS` | folders holding local copies of corpus folders (a dataset being added or changed), separated like `PATH`; they win over Hugging Face |
| `FIDOPT_METHODS` | folders holding methods' folders (`<name>/method.json`, a method being added), separated like `PATH`; they win over Hugging Face |
| `FIDOPT_ANTS` | an ANTs release folder (`bin/`, `lib/`), for the builds whose start ANTs computes |
| `FIDOPT_APPS` | a folder of apps, run instead of the published app of the same name |
| `FIDOPT_RESULT_IMAGES` | a folder `fidopt run` writes each result's image into, for the site's viewer |
| `FIDOPT_SERVER` | the scoring server's own folder (`fidopt server`) |
| `HF_TOKEN` | a Hugging Face token of a Fideus Labs member: the corpus's repositories, the published scores (`fideus-labs/fidopt-results`, `fidopt-results-restrictive`) and the apps of `fideus-labs/fidopt-*` are private; without it, the boards hold your own rows alone |

## Before a pull request

A change to fidopt's code is a pull request on this repository; a dataset or a method is one on Hugging Face (above).
Before the first:

```bash
pixi run test
```
