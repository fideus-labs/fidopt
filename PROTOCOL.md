# Protocol

The rules behind every number on [fidopt.io](https://fidopt.io).

## In short

- **Two sets of cases.** Methods are tuned on development cases and ranked on test cases. Both are public, with their
  ground truth: the reference a result is checked against.
- **The split.** A provider's test split is kept. Without one, 10% of the subjects are drawn at random, 10 to 30, and a
  subject is never on both sides.
- **People's ground truth first.** The main leaderboards need a ground truth that people made or checked. The other
  datasets are ranked apart.
- **The same start for all.** The two images of a registration are aligned before any method runs.
- **Methods at their authors' defaults.** The maintainers run each one as a KonfAI app at a pinned version. Settings
  tuned for a task are shown, never ranked.
- **One scorer for everyone**: [registration](#registration), [segmentation](#segmentation), [synthesis](#synthesis).
- **A failure counts** as if the method had done nothing: no registration, or an empty label map.
- **The rank** is the mean of a method's ranks on each measure. Two methods are tied when a paired test on their cases
  does not find the upper one better.
- **Two boards.** The official board ranks the datasets open to commercial use, the research board every dataset. A
  method whose license is not open is ranked, and marked.

Words used below:

| Word | Meaning |
|---|---|
| case | an image to segment, a pair of images to register, or a source image to synthesize from |
| pair | the two images of a registration: the *fixed* one stays, the *moving* one is brought onto it |
| descriptor | a dataset's `dataset.json`: its cases, its license, its ground truth ([its keys](docs/files.md)) |
| line | a method on a leaderboard: its means over the test cases, on one machine |
| row | a method's result on one case |
| board | a leaderboard, of one dataset or of a track |
| track | datasets of the same kind of problem, ranked together |
| zero field | no registration: the moving image left where it starts |

## 1. The corpus

### What a dataset holds

A dataset is a list of cases for one task, each with its ground truth. It names test cases, which the leaderboards
score, and development cases, which `fidopt run --dev` scores apart: no published board holds them. Training data is not
part of the benchmark.

- **Kept apart.** A method gets the images, their modalities and the masks, never the ground truth. A label map that is
  scored is never handed over as a mask.
- **As the provider gives it.** Nothing is resampled. A wrong header or an intensity offset is corrected, and said.
- **Checked.** Every file has a recorded checksum (`fidopt verify`). Two results compare only on the same checksums.
- **Units.** A CT is in Hounsfield units, a mask is binary on its image's grid, and a landmark is `x,y,z` in millimeters
  in the world frame (ITK, LPS).

How the files are stored is in [A dataset's folder](docs/dataset-folder.md#storage).

### The split

| Cases | How many | Which |
|---|---|---|
| Test, when the provider releases a test split with its ground truth | all of it, even past 30 | that split (a challenge's validation pairs, for one) |
| Test, otherwise | 10% of the independent subjects left after every exclusion, 10 to 30 | drawn with the dataset's seed |
| Development | 10% of what is left, 10 to 30 | the last ones of the same order, or the provider's training split |
| A dataset of fewer than 20 subjects | 10 test cases, the rest for development | drawn the same way |

**The draw** can be done again (`fidopt draw`): the eligible cases are sorted on `sha256("<seed>:<dataset>:<case>")`,
and the first ones are taken from each stratum in proportion.

- Subjects that must be paired are sorted the same way, then paired two by two.
- A split that grows keeps the cases drawn first.
- Cases left out of the pool are named, the reason in the dataset's `split`.

### One subject, one side

A subject may be in several datasets, across the three tasks. It is never a test case in one and a development case in
another, nor both in the same dataset.

- The descriptor names the subjects a dataset shares with others (`"shared_subjects"`).
- When another task needs the same images, the dataset is derived (`"from"`), not copied: it takes its source's cases
  and split.
- An overlap kept on purpose, such as a challenge's pairs beside the dataset they come from, is named (`"copy_of"`), and
  a track ranks one of the two only.

### The test ground truth

Everything is public on Hugging Face, test cases and their ground truth included, as most providers publish theirs.
Where a license forbids sharing the cases, they are rebuilt from the provider's download. Anyone can score a method on
them, but a published line is always a run by the maintainers, on a reference machine.

That a method never saw a test case's ground truth rests on its authors, as on any public dataset:

- Each method says what its weights saw (`"trained_on"` in its `app.json`, shown on its page). It is not run on those
  datasets, nor on any test case until it says so.
- What counts is what was trained to give the method's result. A frozen network that it only reads features from is not
  counted, whatever images that network learned from.
- So that no test case is tuned on by accident, `fidopt get` builds development and training cases only, and brings the
  test cases already built. An agent that follows fidopt's skills runs them once, at the end, and chooses nothing on
  them.

### Where the ground truth comes from

Each part of a ground truth is graded in the descriptor (`"truth"`), with its limits:

| Grade | The ground truth is |
|---|---|
| `expert` | drawn or placed by people |
| `semi-automatic` | found by a program, then checked by people |
| `automatic` | the output of a program |
| `synthetic` | a known deformation applied to the image |
| `provider` | as its provider released it |

The corpus says who made a ground truth and what it does not measure. It never publishes what would let a method learn
it, such as the generator of a synthetic deformation. When you read a leaderboard:

- **Labels from a segmentation network** are not manual annotations. Where a dataset also has landmarks placed by
  people, its label metrics are shown and not ranked (`unranked`).
- **Semi-automatic landmarks** were carried to the other image by a registration: methods close to it may be favored.
- **Automatic keypoints** are not a ground truth. A metric that is a method's own output is taken out of that method's
  line.
- **A synthesis's real image** was often brought into place by a registration (`truth.target` says which), whose errors
  the scores then hold. A method trained on pairs aligned by the same registration may be favored. So may the
  maintainers' own ImpactSynth, trained on pairs aligned with IMPACT-Reg, on the datasets the corpus aligned with it.

### What a main leaderboard needs

- **People** made or checked the ground truth, on both images (`expert` or `semi-automatic`).
- **It is dense enough** to separate methods: a median of ten landmark pairs a case, or labels that cover the anatomy.
- **It leaves room**: no registration scores a Dice under 0.8, or a landmark error several times the ground truth's own.

A dataset that misses one of these is ranked apart, never dropped, on a ground truth the corpus makes and grades:

- **Labels from a public segmentation network** (`automatic`). The development cases' maps come from the network's
  KonfAI port. They are checked by the pixel count of each label, within 2%, since a port does not give the same bytes
  on every machine. The test cases' maps were made earlier by the authors' own tools. They stay as recorded until they
  are made again with the port, and the rows on them scored again. In registration, [whole organs](#whole-organs) alone
  are kept where that leaves every test case at least five. Elsewhere all of them count, and the dataset's page says how
  many are cut. The five are counted on the images, never on a method's scores.
- **A known deformation** (`"warp"`, graded `synthetic`), for two images aligned by construction, such as two contrasts
  of one session. The moving side goes through a smooth, one-to-one deformation drawn from the case's seed. Its labels
  follow, and landmark pairs are drawn inside the body. A development case's seed is public. A test case's deformation
  is also drawn with a secret of the maintainers', so that nobody can draw it again and read the answer: its test cases
  come built from Hugging Face, and the dataset must let its cases be passed on.

The datasets examined and left out are listed with their reasons, in `screening*.json` at the root of the corpus.

A case may carry a second label map (`"other_labels"`: tumors under treatment, a network's organs beside what people
outlined). It is scored under the set's name (`dice_<set>`) and never ranked, but for one:

- **`organs`**, what a public segmentation network outlines on both images, counts next to the labels people made or
  checked. One organ outlined by hand says little of the rest of the image. The two Dice are
  [one measure between them](#rank), half each.
  [Whole organs](#whole-organs) alone count, without the structures people outlined: both are taken out when the maps
  are made.
- A method that registers on that network's own features is scored by its own network: its line is to be read with that
  in mind.

### Whole organs

An organ a scan cuts is left out of both images: its overlap would tell where the scan stops. It is cut when it comes
within 1.5 mm, a pixel of the network, of a face of either image, or of the blank a scanner leaves inside the image, such
as the corners around a CBCT's cylinder. That blank is the value most pixels of a face hold, as far as it goes on from that
face.

### The ground truth's versions

A ground truth changes when a correction is accepted. Each published state is a version, with its date and what changed:
the dataset's page lists them, and each row says which one it was scored against. A ground truth with no version listed
is in its first state, the provider's release.

A new version changes only the cases it corrects. They are run again, and the rows of the others still hold.

### Alignment

Two scans of the same person can lie far apart in their files. So a pair that its provider does not deliver aligned gets
a *start*, computed once, the same for every method. It is written into the moving image's header alone, its mask,
labels and landmarks following. A header holds a translation or a rotation: every deformation, breathing included, is
left to the methods.

The start is the least that works, computed from the intensities (`"alignment"` in the descriptor):

| `"alignment"` | The start | Used for |
|---|---|---|
| `provider` | as delivered | images that already sit together |
| `image-centres` | the two images' centers put together, nothing optimized | ultrasound, or images centered on their organ by their acquisition |
| `elastix-translation` | a translation | images shifted from each other |
| `elastix-rigid` | a translation and a rotation | only when a rotation is needed |
| `elastix-translation-centred`, `elastix-rigid-centred` | the same, from the two centers alone | one image that is a part cut out of the other |
| `elastix-rigid-oriented` | the best of 24 runs, one from each axis-aligned rotation: the one whose densest tenth of each body overlaps most | two specimens in arbitrary orientation |

**Each start is checked once against the ground truth.** elastix can slide a spine by a few vertebrae, and a method
would then be measured on a bad start.

1. The points are the landmarks when a pair has ten or more, else the centroids of the labels that both images hold
   whole, when there are three or more. A pair with fewer points is not checked: they cannot tell a failed start from
   the deformation itself.
2. The start has failed when it leaves the points more than 10 farther apart (in the dataset's unit, mm on most) and
   more than 1.5 times as far as their least-squares translation does.
3. It is then redone: elastix rigid, from that translation alone. The ground truth only takes elastix out of the wrong
   place, and the rotation comes from the intensities.
4. Where elastix drifts as far again, the translation is kept.

A start helped by the annotations leaks some of the ground truth into the pair. So it is used only there, and said:
`<name>/alignment/checked.json` gives each pair's points, distances and transform, and `fidopt table` counts the starts
redone.

**A rigid task** (`"rigid": true`) is the exception. Its images stay where their provider put them, since aligning them
would leave nothing to measure. Only methods that can run a rigid stage alone are run on it, in a track of its own.

### 2D images

A 2D dataset (`"dimension": 2`) keeps its images as delivered, color included, with `x,y` landmarks. Its unit is the
provider's pixel size (micrometers for a slide, meters for a satellite image), or the pixel when none is given (`"px"`),
and every distance is in that unit. A method runs on it when its `app.json` lists 2D.

### One storage format

Every image, mask and label map is an OME-Zarr store, lossless: it reads back as the image it was written from, pixel
for pixel, its geometry included. Landmarks are CSV files. [The details](docs/dataset-folder.md#storage).

## 2. The field and its convention

A registration method returns a displacement field: the `DisplacementField` of its app, which the runner writes as
`OUTDIR/DVF.mha`. It is a float32 image on the fixed grid with one component per dimension, 3, or 2 on a 2D dataset.
It holds the displacement `u` in the dataset's unit (millimeters unless it says otherwise) along the world (ITK, LPS)
axes, such that the fixed point `x` matches `x + u(x)` in the moving image.

`fidopt score` also reads Learn2Reg displacements, in pixels along the index axes (`--voxels`).

**The convention is checked once**, before a method joins the benchmark or when what writes its field changes: a wrong
sign or axis order gives a plausible wrong score. `fidopt check` reads the field as written, then under each usual
mistake, on a pair whose answer is known. A method joins on an OK, and FAILED stops it
([how it decides](docs/contract.md#how-a-fields-convention-is-checked)).

## 3. Scoring

KonfAI's evaluator scores every method. `fidopt/evaluation/<task>.yml` holds the evaluation, one block per kind of
ground truth, filled with the values of the dataset's descriptor.

### Registration

Distances are in the dataset's unit, millimeters unless it says otherwise.

| Metric | Definition |
|---|---|
| Dice | The overlap of the fixed labels and the moving ones, warped by nearest neighbor as ITK resamples: a point mapped more than half a pixel outside the moving image is background. Mean over the labels the descriptor names (`truth.labels`) that both maps hold. **A label the warp erased counts 0**, or a field that loses structures would be rewarded (`labels_lost` counts them). |
| HD95 | The larger of the two 95th percentiles of the distances between the two contours (a label's pixels with a face neighbor outside it). Mean over the labels the warp kept. When it erased them all, the diagonal of the grid, as BraTS scores an empty prediction. |
| TRE | `‖x + u(x) − y‖` over the landmark pairs `(x, y)`, with `u` read at `x` as ITK's `DisplacementFieldTransform` reads it (linear). Mean and 95th percentile. |
| rTRE | The TRE over the length of the fixed image's diagonal, as ANHIR has it: it compares datasets of other units and sizes. Shown, never ranked: it is the TRE again. |
| SDlogJ | How irregular the field is: the standard deviation of `log(clip(det J + 3, 1e-9, 1e9))`, `J` the Jacobian of `x + u(x)`, 2 pixels cropped on each side (the `+ 3` is Learn2Reg's). Also inside the body, and inside the fixed mask when there is one. |
| folds | The fraction of pixels with `det J ≤ 0`, over the whole field and inside the body (the Otsu foreground of the fixed image). |

**Against Learn2Reg.** Where Learn2Reg defines a metric, it is computed like the organizers' code
([MDL-UzL/L2R](https://github.com/MDL-UzL/L2R), `evaluation/`), except in three places:

| | fidopt | Learn2Reg |
|---|---|---|
| the field at a landmark | linear, as ITK does | a cubic B-spline |
| a point mapped up to half a pixel past the moving image's last pixel center | takes that pixel's label, as ITK resamples | background |
| HD95 | percentiles of the distances between contour pixels | `surface-distance`'s, weighted by the area of each surface element |

`fidopt table --parity` compares the zero field with the organizers' own zero-displacement submission, on each dataset
taken from the challenge. Every listed metric matches within 1e-4 but HD95, which the check leaves out.

### Segmentation

A segmentation is scored structure by structure, matched by name. The dataset names its labels, the method names its
own, and they meet through the
[vocabulary](https://huggingface.co/datasets/fideus-labs/fidopt/blob/main/structures.json): `oesophagus` is `esophagus`,
and `kidneys` is `kidney_left` and `kidney_right` together.

For each structure the dataset names, three measures are computed: the Dice, the HD95 and the surface Dice, at the
dataset's tolerance (`truth.tolerance_mm`, one for all or one a structure, 1 mm unless it says otherwise).

| On a case, a structure | Dice and surface Dice | HD95 |
|---|---|---|
| is in the ground truth, and the method, which writes it on this dataset, misses it here | 0 | none, left out of the mean |
| is in the ground truth, and the method never writes it | left out of the mean; the line says how many structures the method writes, out of those the cases hold | left out |
| is written by the method, and the ground truth does not hold it | 0, a false positive, as Metrics Reloaded has it | none, left out |
| is written by the method, and the dataset lists it as shown by the image but not annotated | left out | left out |
| is in neither | left out | left out |

- **What a method writes** is what its `app.json` names (`terminology`). For maps computed elsewhere (`fidopt score`),
  it is every structure that at least one of its maps holds.
- **The line's score** is the mean over the structures so scored. The line also says how many of the ground truth's
  structures the method produced.
- **Not annotated.** A ground truth may leave out a structure its image shows, such as a vertebra the edge of the field
  cuts. The dataset names it, case by case (`truth.not_annotated`), and a method that writes it there is not charged for
  it. The candidates are the structures at least two published methods wrote where the ground truth has none, and one is
  kept once seen on the image. So the list is not complete: a structure only one method finds, or none, still counts
  as a false positive. Only test cases were looked at.
- **HD95 is shown, never ranked**: a structure missed has no distance, and would otherwise help the line.
- **A failed case** is an empty map.

A method that writes a part of the structures is ranked [only among lines scored on the same ones](#rank).

### Synthesis

The synthetic image is compared with the real image of the target modality, inside the body: the dataset's mask, or the
real image's Otsu body.

| Metric | Definition |
|---|---|
| MAE | The mean absolute error, in the target's units. |
| PSNR | At the descriptor's dynamic range. |
| SSIM | scikit-image's, at the same range: a uniform window 7 pixels wide, both images set to 0 outside the mask, averaged over the mask's pixels at least 3 from the image's border. |

- **Against SynthRAD.** The MAE is the challenge's. The PSNR and the SSIM do not compare with its own: it first clips
  both images to a fixed range of Hounsfield units and, for the SSIM, shifts them to start at 0. Here the values are
  taken as they are.
- **The floor** is `identity`, the source image as given, in its own units (the first sequence of a source that has
  several). It is on every synthesis board and, unlike the zero field, it is ranked: a method has to beat it.
- **A failed case** has no stand-in: the line is incomplete, shown and not ranked, until the case is produced.
- **The anatomy**, where a dataset with a CT target asks for it (`truth.geometry`): a segmentation app segments the
  synthetic and the real image, and the Dice and HD95 of its structures are shown, never ranked, the reference being a
  program's reading of the real image.

How the real image was brought onto the source image's grid is the dataset's own: its transforms are kept beside its
descriptor (`<name>/transforms/`).

### A failed case

A case with no result, an invalid one or a timeout is recorded with its error, and scored as a challenge scores a
missing submission:

| Task | A failed case counts as |
|---|---|
| Registration | the unregistered pair, except for its regularity, or the failure would be rewarded: it takes the worst SDlogJ of the line's own cases, and its folds are left out. When the unregistered pair has no row, the line is incomplete. |
| Segmentation | an empty map |
| Synthesis | nothing stands in for it: the line is incomplete |

A run with no result on any case it was asked for records nothing: it says what failed, and the rows it had stay.

A case the machine cannot hold, in GPU memory or in RAM, or that is not done in an hour (3,600 s, model loading
included) is a limit of the method, not an accident of the run. It is recorded, published and shown as failed, even when
every case is one.

### Time and memory

| Measure | What it is |
|---|---|
| time | the wall time of the method's run, model loading included |
| memory | the peak RAM of its processes, and their peak GPU memory |

- An app's first run on a machine fetches its code, weights and environment: it is run once untimed, before the timed
  cases.
- A method has its GPU to itself. It waits until no other process computes on it, and a run another process interrupts
  is run again. A program that draws on the GPU (a desktop, a browser) is not waited for.
- A CPU method runs on a stated number of threads, on the card of its machine (`<machine>/machine.json` of the scores).
- A method that runs out of GPU memory or of RAM fails the case. It never falls back to the CPU, nor to a coarser copy of
  the image.
- What starts the app's Python in its place (`FIDOPT_APP_PYTHON`: a sandbox, say) is left out: the time before the app
  starts, and its own RAM. The peak GPU memory is that of all the processes.
- A development run or a check, whose times are never published, shares the GPU.

### What is kept

One row a test case, with its scores, its cost and what was run: [its columns](docs/results-format.md#the-rows). The
rows are published on Hugging Face, in the results repository of the dataset's license, and the boards read their latest
revision.

- **A run's rows stay on its machine**, in `results/<machine>/<method>/<dataset>.json`, read over the published ones. A
  maintainer's `fidopt publish` sends each whole line: no case missing, and none failed but at a
  [limit of the method](#a-failed-case).
- **A row is stale** when its case was rebuilt since: it is on no board, `fidopt publish` refuses it, and the next
  `fidopt run` runs the case again.
- **A row of an earlier version of its app** stays on the board until its case runs again.

### Images too large for memory

A large dataset (`"large": true`: whole slides, light-sheet volumes) is built, aligned and warped block by block, its
axes the world axes.

- **What a method gets.** Each image and mask at full resolution, as on any other dataset, the same for every method. One
  that cannot hold them [fails the case](#a-failed-case).
- **What it returns.** A field on the fixed image's grid. A coarser grid is read too, along the fixed image's axes, when
  it covers the fixed image: every fixed pixel center has a nearest pixel in the field. The zero field is on the coarsest
  level.
- **Landmarks** are scored at full resolution: the field is read at each fixed landmark from its world coordinates,
  keeping its edge values out to the edges of its pixels, as ITK reads it.
- **Labels** are scored at one reduced level, the same for every method: the finest level of the label maps within 2^26
  pixels, recorded in the row (`labels_level`). The moving labels are warped through the field read at each pixel of it.
- **Regularity** is that of the field on its own grid, with the fixed image's body and mask brought onto it.

### Segmentation from prompts

A prompted method segments one lesion at a time from what a person gives it, then corrects its mask from clicks. The
benchmark gives every method the same prompts, those of the CVPR 2025 challenge on interactive 3D segmentation
(SEGFM3D):

| Protocol | First prompt | Then |
|---|---|---|
| `box` | a box around the lesion | five corrective clicks, one at a time |
| `click` | one click inside the lesion | five corrective clicks, one at a time |

The app says which it takes (`"protocols"` in its `app.json`). How the prompts are drawn, and which lesions are
prompted, is in [the run contract](docs/contract.md#the-prompts).

The scores are the challenge's measures, computed at every step: each lesion's Dice, and its surface Dice at the
dataset's tolerance, 0 when the Dice is 0.2 or less. A case's value is the mean over its lesions, and a case without one
enters no mean.

| Measure | What it is |
|---|---|
| `dice_first` | the first mask's Dice |
| `dice_auc`, `sdice_auc` | the areas under the Dice and surface Dice curves over the five corrections (trapezoids, at most 4) |
| Dice, surface Dice | those of the last step |

- A step that fails counts as an empty mask.
- A method that takes no correction (`"corrections": false`) runs the first step alone, and that mask is scored at every
  step.
- The time of a step is the method's, its model loaded once for the whole run (`load_seconds`, recorded apart). A case's
  memory is that of its steps, the load's peak left out.
- **Boards.** A prompted method is given information drawn from the ground truth. So it is ranked on the board of its
  protocol only, one a protocol and a dataset, never on the dataset's automatic board. Its rows are named
  `<dataset>.<protocol>`.

## 4. How methods run

### One KonfAI app

Each method runs as a KonfAI app at a pinned version, every setting at its authors' default. The app is a port of the
method to KonfAI or, for a tool that cannot be ported, an app that calls it.

**It is held to its authors' results.** The port is compared with the authors' own code, at the same version and
settings: the defaults first, then every setting and preset the app offers. Both codes are also read side by side, one
operation after the other: equal results on a few cases do not show a step that only other images need. The method joins
once the results agree within that code's run-to-run spread and every operation is theirs, or its difference is stated.
From then on the app is the method, and the benchmark runs nothing else. A protocol the authors document for one
modality or anatomy is a method of its own.

**Why a port.** Every method gets the same inputs and returns the same kind of result, one engine measures its time and
memory, a segmentation or a synthesis of a large image fits since KonfAI reads it by patches, and the app you run is the
one that was ranked: from the command line, in 3D Slicer or in a browser.

### The command that runs it

`fidopt run` starts an app with the command its page gives you, on one fixed route:

| What it runs on | Command |
|---|---|
| a pair of volumes, and a pair of 2D images for IMPACT-Reg's own presets | `konfai-reg register` |
| any other pair of 2D images, an image to segment or to synthesize | `konfai-apps infer` |

**A registration method holds its pair whole** (`--out-of-core whole`, and `--no-downsample` in 2D). Nothing cuts the
pair, coarsens it or reads it piece by piece to make it fit. A pair the machine cannot hold is a
[failed case](#a-failed-case): the limit is the method's, and its line shows it.

**IMPACT-Reg's own presets run out of core** (`--out-of-core sampled`), since that is part of the method: each pair on
the grids it is given, read from files box by box. They run so on every pair, 2D or 3D, the small ones included.

A line is one method on every case, so its route never depends on the size of a pair nor on the memory left on the GPU.

### Defaults are ranked, tuned settings are shown

The boards rank each tool's defaults: one setting for every dataset, which development cases may have chosen. Settings
chosen for a task, by a challenge's organizers, by the authors for their entry, or by anyone who names the cases they
tuned on, are a preset of the app (`<app>#<preset>`, `"tuned": true`, with its datasets and its source). It is shown
next to those datasets' leaderboards and never ranked. A preset tuned on a dataset's test cases is not shown on that
dataset.

### Deformable stage only

Since every pair starts aligned ([Alignment](#alignment)), a registration method runs its deformable stage alone, as the
literature runs it on aligned pairs. A network that its authors run with its own affine stage by default keeps it.

### Same inputs

A method gets the images, their modalities and the dataset's masks ([the run contract](docs/contract.md)). It is not run
on a modality it does not take (`"modalities"` in its `app.json`), nor on a 2D dataset unless it names 2D in
`"dimensions"`. A 2D color image is given as it is: a method whose tool reads one value a pixel converts it, one whose
tool reads several passes them on, and its description says so.

## 5. Leaderboards

### Two boards

Every dataset is built and scored the same way. Its license decides which board ranks it:

| Board | Ranks |
|---|---|
| Official | the datasets whose license is open and allows commercial use, once the maintainers have accepted them |
| Research | every dataset, each shown with its terms: non-commercial, no-derivatives, research-only, or no license stated |

- **What a license leaves** is in `licenses.json`, at the root of `fideus-labs/fidopt`: `open`, `restricted` or `ask`.
  Every part of a dataset's license must be `open` for the official board. A public release of the corpus and a paid
  service hold only those datasets.
- **A dataset's license** is the most restrictive of its holders' latest statements: the deposit, the data paper, the
  challenge, and every collection its images came from.
- **`ask`** stands for no-derivatives terms, no license, or terms that forbid redistribution or ask each user to
  register. Such a dataset is published without its cases, which each user builds, and its scores without result images.
- **A new dataset** carries `"unofficial": true` until the maintainers accept it, and stays off the official board until
  then.

### Rank

A dataset's leaderboard has one line per method and machine: the mean of each metric over the test cases, failures
counted, with the number of failures, the mean time and the peak GPU memory.

1. **Ranks.** Each complete line is ranked on every metric all complete lines share: Dice, surface Dice, HD95, TRE,
   SDlogJ, MAE, PSNR and SSIM. Higher is better for the overlaps, the PSNR and the SSIM, lower for the rest. Left out:
   what the dataset lists as `unranked`, and a segmentation's HD95.
2. **Mean.** A line's rank is the mean of those ranks. Equal values share their mean rank, and a missing value ranks
   last. Where a dataset has both, the Dice of people's labels and the one of a network's `organs` weigh half a measure
   each.
3. **Place.** Lines are ordered by that mean. Lines of equal rank share a place, the better on the main measure shown
   first.

A method measured on several machines is ranked once, on its complete line with the fewest failures, the latest among
equals.

Shown and not ranked:

| Line | Why |
|---|---|
| that misses cases, or has a failed case with nothing to stand in for it | it is not whole |
| that failed on every case | it has no result, and the site leaves it out, unless each is past a [limit of the method](#a-failed-case) |
| the zero field | it is the reference: its perfect smoothness would put it above methods that register |
| whose main measure is the zero field's on every case | it is the zero field under another name |
| whose mean main measure does not beat the zero field's (its Dice, or its TRE on a dataset without labels) | it would rank on the smoothness of a field that barely moves |
| of a segmentation that does not write the structures the board ranks | it is scored on other structures |
| of tuned settings | [defaults are ranked](#defaults-are-ranked-tuned-settings-are-shown) |

- **The structures a segmentation board ranks** are all those the cases hold when a line writes them all, else the
  largest set some line writes (of two as large, the one more lines write).
- **A synthesis board** ranks the source as given too, on the test and the development cases. Without that floor, it
  ranks no line: a method far below it would pass for the best of the rest.
- **One version of the ground truth.** A leaderboard compares rows scored against one version: the newest that some row
  was scored against. A newer one waits for the corpus to be scored again, and the dataset's page says which one is
  ranked.

### Ties

Many datasets have ten test cases, so many ranks are noise, and the boards say so.

- **The interval** beside each mean is its 95% t interval over the cases.
- **Two lines are tied** when a paired Wilcoxon signed-rank test on their ranks case by case (two-sided, 5%) does not
  find the upper one better. A line's rank on a case is its mean rank there, on the same measures. The two need
  not be neighbors.
- **The places a line could hold**, such as `1–4`, go from the first to the last of its own and those of the lines it is
  tied with. A line between them can be told from it.
- **The order and the test read two things**: the ranks of the means, and the ranks case by case. Where the cases favor
  the lower line, the two are shown as tied.
- **Under six cases** the test cannot reach 5%: every line is tied with all the others.
- **What the test does not correct.** Each pair of lines is tested at 5%, whatever their number, and two pairs of images
  of one patient count as two cases.

A leaderboard of several datasets shows, beside each mean place, the mean of those places, low and high. It is in the
spirit of challengeR's rank ranges (Wiesenfarth et al., 2021), without its bootstrap.

### Tracks

A track ranks the methods that are ranked on every one of its datasets, by their mean place: on a dataset, one more than
the number of lines ranked above. The datasets' descriptors define it (`"tracks"`), and it holds one task. There is no
ranking across tracks.

- **Apart.** A track whose labels come from a network (`"truth": "automatic"`), or marked `"apart"` with its reason, is
  shown apart.
- **On the official board** a track ranks on the datasets whose license admits them, and names the others above the
  ranking. On the research board it ranks on all of them, each one not admitted showing why.
- **Your own choice.** The site also ranks the datasets of one task that a reader picks, by the same rule. That ranking
  is the reader's, not one of the benchmark's leaderboards.

### Methods under a license that is not open

Every method is ranked, whatever its license. The license is marked beside the line when `licenses.json` does not call
it `open` (non-commercial, research only, custom), for the code, the weights, or the data the weights learned from
(`"training_license"`). A part of that data whose terms nobody could establish (`NOASSERTION`) marks nothing: the method's page
says it.

A method with no license, or whose terms forbid running it here, is not added.

### Worse than no registration

Each score is shown with its change from the unregistered pair. A baseline below that pair is looked into before its
line is trusted: a wrong reading of the field, a wrong input or a missing step of the authors' preprocessing is fixed,
and the cases run again.

What remains is a real result, the method's own moved image matching the scorer's reading of its field, and the
dataset's notes say why when it is known. On pairs that come rigidly aligned, these can break what was already right: a
single-modality similarity on a multimodal pair, a network outside its training data, a weakly regularized deformation.
A method made for one organ is below it on labels of the whole field of view.

### Notes, time, and the challenges' own leaderboards

- **Notes** (`notes.json`, at the root of `fideus-labs/fidopt-results`) flag a result that needs a look, or take a
  metric out of a line when its ground truth is the method's own output.
- **Time is not ranked.** A line's time and memory are those of the machine it ran on, which the board names: they
  compare between lines of one machine only.
- **A challenge's own leaderboard** is shown under the dataset taken from it, as the level of the challenge, never
  ranked with fidopt's: its cases and its entries are the challenge's, some tuned on the task
  ([its file](docs/dataset-folder.md#a-challenges-own-leaderboards)).
