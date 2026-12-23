# Protocol

The rules behind every number: what is in the corpus, how a field is scored, how each method runs and how results
are ranked.

## 1. The corpus

**Three tasks, test cases only.** Each dataset (`<name>/dataset.json`, in the corpus repository of its licence on
Hugging Face: `fideus-labs/fidopt` for the open ones, `fideus-labs/fidopt-restrictive` for the non-commercial ones) is
a list of test cases for one task: a registration pair (fixed and moving image), a segmentation image, or a synthesis
pair (source and target). Each case has a ground truth. A dataset also names development cases for tuning:
`fidopt run --dev` scores them, apart from the benchmark's rows, and no published board holds them. Training data is
not part of the benchmark. CT is in Hounsfield units, masks are binary on their image's grid, and landmarks are `x,y,z` in
millimetres in the world (ITK, LPS) frame.

**The ground truth's versions.** A ground truth changes: a correction the corpus accepts, a dataset seeded with its leaders' results
or with annotations that readers audit. Each published state of a dataset's ground truth is a version, named by a UUIDv7
(RFC 9562: unique, and in the order it was made), listed in `dataset.json` under `truth.versions`, oldest first, each
with its date, what changed and the correction pull requests it takes; the last is the current one (`fidopt truth
DATASET --what ...` adds one, in the commit that records the new ground truth's checksums). A ground truth listed with no version has
one, its first state: the provider's release. A new version changes the build of the cases it corrects, which are run
again; a row of a case it left as it was holds for it too, and the next run says so.

**What a method reads and what scores it are kept apart.** A method gets the images, the modalities and the masks,
never `truth/`. A label map that is scored is never handed over as a mask.

**Built, then checked.** The dataset's `prepare.py` turns the provider's files into one folder a case and changes
nothing else. `fidopt build` writes the cases, and `fidopt verify` compares every file with the checksums recorded
beside the descriptor. Two results are comparable only on the same checksums.

**One storage format.** Every image, mask and label map is an OME-Zarr store (NGFF 0.6, Zarr v3, sharded, lossless),
named after what it holds (`fixed.ome.zarr`, `truth/fixed_labels.ome.zarr`). Landmarks stay CSV.

- Level 0 is the image as built: its voxels, type and channels untouched, a channel axis first when there are
  several.
- Coarser levels halve each axis, down to one chunk (64 voxels a side in 3D, 512 in 2D): the mean of each block for
  an image, the most frequent label for a mask or a label map. They are for viewing; nothing is scored on them,
  except on a large dataset.
- The geometry is whole in the format's own terms: each level's spacing and origin, then one transformation to the
  world that turns the image about its origin, for the half of the corpus whose axes are not the world's. The world's
  axes are ITK's (LPS). A reader of the format places the image without knowing fidopt.

A store reads back as the image it was written from, voxel for voxel and to the last digit of its geometry: the build
checks it. An app is handed the stores as they are (section 2).

**2D datasets** (`"dimension": 2`) keep their images as delivered, colour included, with `x,y` landmarks. Their unit
is the provider's pixel size (micrometres for a slide, metres for a satellite image) or the pixel when none is given
(`"px"`), and every distance is in that unit. The landmark error is also given relative to the fixed image's diagonal
(rTRE, section 3), so that datasets of different units compare. A method runs on them when its `app.json` lists 2D.

**Images too large for memory** (`"large": true`: whole slides, light-sheet volumes) are built, aligned, warped and
downsampled block by block, their axes the world axes.

**The split.** A dataset's test cases are 10% of its independent subjects left after every exclusion, at least 10
and at most 30, drawn by sorting the eligible cases on `sha256("<seed>:<dataset>:<case>")` and taking the first ones
from each stratum in proportion (`"draw"` in the descriptor; `fidopt draw` reproduces it). When the provider releases
a test split with its ground truth, that split is taken whole, even past 30 (a challenge's validation pairs, for one).
The development cases are 10% of what is left, 10 to 30: the last ones of the same seeded order, or the provider's
training split. A dataset of fewer than 20 subjects has 10 test cases and the rest for development. Cases left out of
a pool are named in the draw's `held_out`, the reason in `split`, so the draw stays reproducible. Growing a split keeps the
cases drawn first. A dataset whose strata, replayed, no longer give its cases back holds them as a fixed list: its
descriptor keeps the draw's seed and count without its strata. Where subjects must be paired, they are sorted the same
way and paired two by two. Development checksums are recorded too (`checksums_development.json`), and
`fidopt run --dev --set` tries settings on them.

**The test ground truth.** Everything is public: the test cases and the development cases are on Hugging Face with their ground truth,
as most providers publish theirs, and anyone can score a method on them. Where a dataset's licence forbids sharing its
cases, they are rebuilt from the provider's download. A line on the boards is a run of the method's KonfAI app on
the test cases by the maintainers, on a reference machine: nobody else's rows are published. That a method never saw a test case's ground truth rests on its authors, as on
any public dataset. Each must say what its weights saw (`"trained_on"` in its `app.json`, shown on its page): it is
not run on those datasets, nor on any test case until it says so. What counts is what was trained to give the method's
result: a frozen network it only reads features from, as a registration may compare two images on a segmentation
network's features, is not counted, whatever images that network learned from. `fidopt get` builds development and training cases
only (the test cases it brings come built from the corpus repository), so that none is tuned on by accident, and an agent that follows fidopt's skills runs the test cases once, at
the end, and never chooses anything on them.

**One subject, one side.** A subject may be in several datasets, across the three tasks, and keeps the same side in all of
them: never a test case in one and a development case in another, nor both in the same dataset. Each descriptor names the
subjects it shares with others (`"shared_subjects"`). When another task needs the same images, the dataset is derived (`"from"`) instead of copied: it takes its
source's cases and split. An overlap kept on purpose, such as a challenge's pairs kept beside the dataset they were
taken from, is named in the descriptor (`"copy_of"`), and a track ranks one of the two only.

**Where the ground truth comes from** is in each descriptor (`"truth"`), graded `expert`, `semi-automatic`, `automatic`,
`synthetic` or `provider`, with its limits. The corpus says who made a ground truth and what it does not measure, but never
publishes what would let a method learn it (the generator of a synthetic deformation). When reading a leaderboard:

- Labels from a segmentation network are not manual annotations. Where a dataset also has landmarks placed by
  people, its label metrics are `unranked`: shown, not used to rank.
- Landmarks found by a program, carried to the other image by a registration and checked by people are
  `semi-automatic`: methods close to that registration may be favoured.
- Automatic keypoints are not a ground truth. When a metric is a method's own output, the scores' `notes.json` takes it out
  of that method's line.
- A synthesis is compared voxel by voxel with a real image, often brought into place by a registration (`truth.target`
  says which), whose errors its scores then hold. A method trained on pairs aligned by the same registration may have
  learned those errors and be favoured: so may the maintainers' own ImpactSynth, trained on pairs aligned with
  IMPACT-Reg, on the datasets the corpus aligned with it.

**What a main leaderboard needs.** The ground truth is made or checked by people on both images (`expert` or
`semi-automatic`), dense enough to separate methods (a median of ten landmark pairs a case, or labels covering the
anatomy), and leaves room (no registration under a Dice of 0.8, or a landmark error several times the ground truth's own).
A dataset that misses a check is ranked apart, never dropped: the corpus makes it a ground truth instead and grades it.

- Labels from a public segmentation network run on the images: graded `automatic`. Those the corpus makes itself
  (`tools/segment.py` of the corpus) are, for the development cases, the maps of the network's KonfAI port, checked by the voxel
  count of each label within 2% and not by their bytes, since the port does not give the same bytes on every
  machine. The test cases' maps were made earlier by the authors' own tools and are kept as recorded until they are made again with the port, the rows on them scored again.
- A known deformation (`"warp"`) for two images aligned by construction, such as two contrasts of one session: the
  moving side goes through a smooth, one-to-one deformation drawn from the case's seed, the same at every build;
  labels follow it and landmark pairs are drawn inside the body. A test case's deformation is drawn with a secret of
  the maintainers' too, so that nobody can draw it again and read the answer from it: its test cases come built from
  Hugging Face, and such a dataset must let its cases be passed on. A development case's is drawn from the public seed
  alone. The ground truth is exact but the deformation is ours: graded `synthetic`. How it is drawn is
  in fidopt/build.py.

The datasets examined and left out are listed with their reasons in the screening lists (`screening*.json` at the root of the corpus).

**Other label sets.** A case may carry a second label map (`"other_labels"`: tumours under treatment, a network's
organs next to expert landmarks). It is scored under the set's name (`dice_<set>`) and never ranked.

### Alignment

**Native images, one start for every method.** Nothing is resampled: a method gets the provider's voxels. A pair its
provider does not deliver aligned gets a start, computed once and written into the moving image's header alone (its
origin and direction moved; its mask, labels and landmarks follow). A header holds a translation or a rotation, never
an affine: every deformation, breathing included, is left to the methods.

**The least start that works, from the intensities** (`"alignment"` in the descriptor):

- as delivered (`"aligned": true`), when the images already sit together;
- `"image-centres"`, the two images' centres put together, nothing optimised: ultrasound, or images centred on their
  organ by their acquisition;
- `"elastix-translation"`;
- `"elastix-rigid"`, only when a rotation is needed; `-centred` when one image is a part cut out of the other,
  `-oriented` for two specimens in arbitrary orientation (run from each of the 24 axis-aligned rotations, the run
  kept whose densest tenth of each body overlaps most).

elastix runs on Mattes mutual information inside each image's body (above -500 HU for a CT, above half of Otsu's
threshold otherwise), from a few starts (the bodies' centres of mass, the images' centres, the ends of the bodies, the
peak of the cross-correlation), on images reduced to at most 512 voxels an axis, and keeps the run with the best
overlap of the bodies weighted by their normalised mutual information.

**Checked against the ground truth, redone where it fails.** A start from the intensities can fail: elastix slides a spine
by a few vertebrae, or matches the wrong ends of two fields of view of different lengths, and a method then measures how
it survives a bad start rather than how it deforms. Each start is held once against the ground truth when the pair is built:
the mean distance it leaves between the points the ground truth pairs (the landmarks when a pair has ten or more, else the
centroids of the labels both images hold whole when there are three or more) against the distance left by the
least-squares translation of those points. When the start leaves them more than 10 farther apart, in the dataset's
unit (mm on most), and more than 1.5 times as far, it is redone: elastix rigid, from that translation alone, so that the ground truth only
takes elastix out of the wrong basin and the rotation comes from the intensities (a rotation fitted to the points
would take in their deformation, breathing for one, or the differences between two bodies). Where elastix drifts as
far again, the translation is kept. A start helped by the annotations leaks some of the ground truth into the pair, so it is
used only there, and the pair says so: `<name>/alignment/checked.json` gives each pair's points, the
distances, which start was kept and its transform, and `fidopt table` counts the starts redone from the ground truth. A pair
with fewer points is not checked: one or two points cannot tell a failed start from the deformation itself.

A dataset may be a rigid task instead (`"registration": "rigid"`): its images do not overlap as delivered, so
aligning them would leave nothing to measure. Only methods that can run a rigid stage alone are run on it, in a track
of its own.

**Frames and headers.** Where a provider's files carry a wrong header or an intensity offset, `prepare.py` fixes it
and says so.

## 2. The field and its convention

A method returns its field, the `DisplacementField` of its app, which the runner writes as `OUTDIR/DVF.nii.gz`: a float32 image on the fixed grid with one component per dimension (3, or 2 on a
2D dataset), the displacement `u` in millimetres (in the dataset's unit on a 2D dataset) along the world (ITK, LPS)
axes, such that the fixed point `x` matches `x + u(x)` in the moving image.
`fidopt score` also reads Learn2Reg displacements (voxels along the index axes, `--voxels`).

On a large dataset a method reads the level of the images it can hold and returns its field on a grid of its choice,
coarser, along the fixed image's axes, that covers the fixed image: every fixed voxel centre has a nearest voxel in the
field. A method is given each image and mask at its finest level within 2^24
voxels, and within `"max_side"` along any axis when its `app.json` names the longest axis its tool takes, as NIfTI, and returns its field on that level's grid. The zero field is on the coarsest level.

A wrong sign or axis order gives a plausible wrong score, so the convention is checked for every method:

- `fidopt check <method>` registers a synthetic volume shifted by a known translation, on an oblique, axis-permuted,
  anisotropic grid, with the moving image once on the fixed grid and once on another. OK: the field as written
  recovers the translation within 1 mm and, read in voxels or with a wrong sign, component order, frame, direction or spacing, it
  misses it by more than 2.5 mm. FAILED: a wrong reading recovers the translation within 1 mm, closer than the field as
  written by more than 0.5 mm. Anything else is undecided: a field that does not recover the translation says nothing of its
  convention, and `--on` a real case decides. A method that takes 2D is also checked on a 2D colour image, three 8-bit components a
  pixel, on a grid of 0.7 by 2.5 mm whose index axes are turned by 215 degrees: the method's conversion to one value
  a pixel, where it makes one, is checked with it.
- `fidopt check <method> --on <dataset> <case>` uses the real scorer on a corpus case. OK: the field as written beats
  every wrong reading and the zero field, by more than 0.01 of Dice or 0.5 mm of landmark error. FAILED: a wrong
  reading beats it by as much; so do voxels, a direction or a spacing forgotten, which may change nothing on that grid and hold
  back no OK. Anything else is undecided: the field moved too little to tell, and another case may.
  This is the check for networks trained on anatomy. Undecided, like FAILED, does not pass.

## 3. Scoring

One evaluation for every method, run by KonfAI's evaluator. `fidopt/evaluation/<task>.yml` holds it, one block per kind of
ground truth; a dataset takes the blocks its ground truth has, filled with the values of its descriptor, and the file KonfAI
resolves from them is kept with the rows it scored (`scores/evaluations.parquet`, below). Where
Learn2Reg defines a metric, it is computed like the organisers' code
([MDL-UzL/L2R](https://github.com/MDL-UzL/L2R), `evaluation/`), except in three places: KonfAI reads the field at a
landmark linearly, as ITK does, where that code takes a cubic B-spline; a point mapped up to half a voxel past the
moving image's last voxel centre takes that voxel's label, as ITK resamples, where that code makes it background; and
HD95 is KonfAI's, the percentiles of the distances between contour voxels, where that code takes `surface-distance`'s,
weighted by the area of each surface element.

| metric | definition |
|---|---|
| Dice | Moving labels warped by nearest neighbour, as ITK resamples: a point mapped more than half a voxel outside the moving image is background. Mean over the labels the descriptor names (`truth.labels`) present in both the fixed and the moving map, as the organisers' code scores. **A label the warp erased counts 0**, otherwise a field that loses structures would be rewarded (`labels_lost` counts them). |
| HD95 | KonfAI's `HD95`: the larger of the two 95th percentiles of the distances between the two maps' contours (a label's voxels with a face neighbour outside it), in mm (the dataset's unit on a 2D dataset), mean over the labels the warp kept. A pair whose warp erased every label takes the distance KonfAI gives an erased label, the diagonal of the grid, as BraTS scores an empty prediction. |
| TRE | `‖x + u(x) − y‖` in mm (the dataset's unit on a 2D dataset) over the landmark pairs `(x, y)`, with `u` read at `x` as ITK's `DisplacementFieldTransform` reads it (linear, from the voxels around `x`). Mean and 95th percentile. |
| rTRE | The TRE over the length of the fixed image's diagonal, as ANHIR relates its landmark errors, without a unit: it compares datasets of other units and sizes. Shown, never ranked: it is the TRE again. |
| SDlogJ | Standard deviation of `log(clip(det J + 3, 1e-9, 1e9))`, `J` the Jacobian of `x + u(x)`, 2 voxels cropped on each side (the `+ 3` is Learn2Reg's). Also inside the body and inside the fixed mask when there is one. |
| folds | Fraction of voxels with `det J ≤ 0`, over the whole field and inside the body (the Otsu foreground of the fixed image). |
| time, memory | Wall time of the method's run including model loading, peak RAM of its process tree, peak GPU memory of its processes. An app's first run on a machine, which fetches its code, weights and environment, is run once untimed before the timed cases. A case runs with its GPU to itself: it waits until no other process is on the GPU, and a run another process interrupts is run again. A development run or a check, whose times are never published, shares the GPU. |

**On a large dataset** the landmarks are scored at full resolution: the field is read at each fixed landmark from its
world coordinates, keeping its edge values out to the edges of its voxels as ITK reads it. The labels are scored at a
reduced level, the same for every method whatever its grid: the finest level of the label maps within 2^26 voxels,
recorded in the row (`labels_level`), the moving labels warped through the field read at each voxel of that level. The
regularity is that of the field on its own grid, with the fixed image's body and mask brought onto it.

**What is kept.** One row per test case: the metrics, time and memory,
the method's version, fidopt's version, the date, `truth`, the version of the ground truth it was scored against (none: the
first), and `built`, the digest of the case as it was built; when an app ran,
the commit of its Hugging Face repository (`app_revision`) and KonfAI's version. A row whose `built` is missing or
differs from the case's digest is stale: the case was rebuilt since, the row is on no board, `fidopt publish` refuses
it, and the next `fidopt run` runs the case again. The rows' one copy is the Hugging Face dataset
[fideus-labs/fidopt-results](https://huggingface.co/datasets/fideus-labs/fidopt-results), a Parquet table per task
(`scores/<task>.parquet`), and `fideus-labs/fidopt-results-restrictive` for the datasets under non-commercial terms: a
dataset's rows are in the repository of its licence, as its data is. The boards read their latest revision. A run's
rows stay in `results/<machine>/<method>/<dataset>.json` on the machine that ran it, read over the published ones,
until a maintainer's `fidopt publish` sends each whole line, no case missing or failed, to its dataset's repository. The result itself is kept for the site's
viewer, as `docs/results-format.md` says; nothing on a large dataset.

**A failure is a row.** A case with no field, an invalid field, or a timeout is recorded with its error and counts as
the unregistered pair, as a challenge scores a missing submission, except for its regularity: the zero field's would
reward the failure, so the case takes the worst SDlogJ of the line's own cases, and its folds are left out. A failed
case whose unregistered pair has no row leaves the line incomplete. A run with no result on any case it was asked
for records nothing: it says what failed, and the rows it had stay as they were.

**Two boards.** Every dataset is built and scored the same way; the licence decides which board ranks it. The
official board, a public release of the corpus and a paid service hold only the datasets whose licence is open and
allows commercial use (`"spdx"` in the descriptor, every part of it one of those `licences.json` lists at the root of `fideus-labs/fidopt`). A
dataset's licence is the most restrictive of its holders' latest statements: the deposit, the data paper, the
challenge and every collection its images came from. A dataset under no-derivatives terms, with no licence, or whose
terms forbid redistribution or ask each user to register (`"use": "ask"`) keeps its descriptor in
`fideus-labs/fidopt-restrictive` without its cases, each user building them, and its scores without result images.
A dataset brought to the benchmark carries `"unofficial": true` until the maintainers accept it, and stays off the
official board until then. The research board ranks every dataset, each shown with its terms, including
those under non-commercial, no-derivatives or research-only terms or with no licence stated: their ground truth is no
weaker, their terms are.

**The partition follows the image.** One image may serve several tasks (a segmentation or a synthesis dataset takes
its cases from a registration dataset's pairs); an image of a test pair is a test case in every task, an image of a
development pair a development case, never the reverse.

**A segmentation is scored by structure, by name.** The dataset names its labels; the method writes its own
labels and their names; the two meet through
the [vocabulary](https://huggingface.co/datasets/fideus-labs/fidopt/blob/main/structures.json) (one name for `oesophagus` and
`esophagus`; `kidneys` made of `kidney_left` and `kidney_right`, `lungs` of `lung_left` and `lung_right`). Dice, HD95 and the surface Dice (at the descriptor's
`truth.tolerance_mm`, one for all or one a structure, 1 mm unless it says otherwise) are computed for every structure the dataset names, with
KonfAI's criteria as for registration. A structure the case's ground truth holds and the method
does not produce scores a Dice of 0 and no distance; one the ground truth lacks is left out of the case's mean, unless the
method writes it there, a false positive that scores 0 (Metrics Reloaded's rule). A method is scored on the
structures it writes, as its `app.json` names them (`terminology`), or, for maps computed elsewhere, those one of them holds
at least: the dataset's structures it never writes (a
sub-task that writes the glands of a head and neck set, not its 24 other structures) are left out of its score, not
counted at 0, and its line says its coverage, how many of the structures the cases hold it writes. The line's Dice is the
mean over the structures so scored, and the line says how many of the ground truth's structures the method produced. Its
HD95 is the mean over the structures it produced: shown, never ranked, since a structure left out has no distance and
would otherwise help the line. A failed case is an empty map.

**A synthesis is scored inside the body.** The synthetic image against the real image of the target modality, where the
dataset's mask (or the real image's Otsu body) is: the mean absolute error in the target's units, the PSNR and the SSIM
at the descriptor's dynamic range, with KonfAI's criteria. The SSIM is scikit-image's (a uniform window 7 voxels wide),
both images set to 0 outside the mask, averaged over the mask's voxels at least 3 from the image's border. The mean
absolute error is SynthRAD's; the PSNR and the SSIM do not compare with the challenge's, which first clips both images
to a fixed range of Hounsfield units and, for the SSIM, shifts them to start at 0: here the values are taken as they
are. How the real image was brought onto the source image's grid is the dataset's own: its transforms are kept beside
its descriptor (`<name>/transforms/`). No image stands in for a failed case: the line is incomplete, shown and not
ranked, until the case is produced. On every synthesis, `identity`, the source as given in its own units (of a source of
several sequences, the first), is the floor a method has to beat, across modalities too: a CBCT as it is against its CT,
an MR against a CT. Unlike the zero field, it is ranked. A dataset whose target is a CT may ask for the anatomy kept
(`truth.geometry`): the segmentation app the vocabulary names (`reader`) segments the synthetic and the
real image, and the Dice and HD95 of its structures are shown beside the line, never ranked, the reference being a
program's reading of the real image.

**Parity with Learn2Reg.** `fidopt table --parity` compares the zero field on each dataset taken from the challenge
with the organisers' own zero-displacement submission (`<name>/official_zero.json` in the dataset's folder). Every
listed metric matches within 1e-4 but HD95, which KonfAI computes its own way (above) and the check leaves out.

**The challenge's own leaderboards.** `<name>/leaderboards.json`, in the folder of a dataset taken from a challenge,
holds each of the challenge's leaderboards as the challenge shows it: its title, its address, its columns and its rows,
read from its public page (`skills/add-dataset/scripts/leaderboard.py` reads a Grand Challenge one), or a table its
organisers published, with its source: a list of boards, each `{"title", "url", "platform", "columns", "rows"}` with
`"fetched"` (the day it was read) or `"source"` (the paper), and an optional `"on"` and `"note"`; a cell is its text, or
`{"text", "url"}` for a link. Their cases and their entries are the challenge's, some tuned on the task. The
website shows them under the dataset's leaderboard as the level of the challenge, never ranked with it.

### Segmentation from prompts

A prompted method segments one lesion at a time from what a person gives it, then corrects its mask from clicks. The
benchmark fixes what the method is given and when; the app says which of these protocols it takes (`"protocols"` in
its `app.json`) and takes of a prompt what its interface takes, never more.

**The protocols** are those of the CVPR 2025 challenge on interactive 3D segmentation (SEGFM3D), as its organisers'
evaluation code draws them ([JunMa11/CVPR-MedSegFMCompetition](https://github.com/JunMa11/CVPR-MedSegFMCompetition)
at 748e862, `get_boxes.py` and `CVPR25_iter_eval.py`), with lesions as targets:

| protocol | first prompt |
|---|---|
| `box` | a 2D box on the lesion's middle slice along the image's third axis (the median of the slices it lies on), widened by 0 to 5 pixels at the scale of a 256-pixel slice, with the lesion's first and last slice |
| `click` | one click on the voxel of the lesion farthest from its edge |

Every method is handed the same box and takes of it what its interface takes, as in the challenge: some take the 2D
box on the middle slice alone, the others also the lesion's first and last slice (`"box"` in `app.json`). They are
ranked on one board: the methods on it do not start from the same information.

Then five corrective clicks, one a step and a lesion: in the largest 26-connected component of the voxels the method's
last mask of that lesion gets wrong, on the voxel farthest from that component's edge, in voxels (ties drawn with seed
42). It is positive where the lesion was missed, negative where the mask spills over; a lesion whose mask is right
gets none. A method that takes no correction (`"corrections": false`) runs the first step alone, and its first mask
is scored at every step. `fidopt/prompted.py` draws the boxes and the clicks, and `tests/test_prompted.py` holds them
to the organisers' code. A box's random margin is drawn per lesion from a seed of its own, so that it does not depend
on the order cases are run in.

**A target** is a 26-connected component of one of the dataset's lesion structures, of at least 0.1 mL; two lesions
that touch are one. A case gives ten targets at most: a patient with more lesions gives ten of them, drawn from a seed
of the case's own, so that one patient's lesions do not outweigh the other patients'. Not prompted: a lesion split
into sub-regions (the BraTS sets: the target a person prompts is the whole tumour, a structure they do not name), and
multiple sclerosis lesions, too many a patient to prompt one by one. Each target is segmented from its own prompts
alone.

**Scored at every step** by KonfAI's evaluator, with the challenge's measures: each target's Dice and its surface Dice
at the dataset's tolerance (`truth.tolerance_mm`), the surface Dice 0 when the Dice is 0.2 or less. A case without a
target enters no mean; any other's value is the mean over its targets: the first mask's Dice (`dice_first`), the areas under the Dice and surface Dice curves over
the five corrections (`dice_auc`, `sdice_auc`: the trapezoids, at most 4), and the last step's Dice and surface Dice.
A step that fails counts as an empty mask. The time of a step is the method's, its model loaded once for the whole
run (`load_seconds`, recorded apart).

**Rows and boards.** A prompted method's rows on a dataset are kept by protocol,
`results/<machine>/<method>/<dataset>.<protocol>.json`, and published under that name (`<dataset>.<protocol>` in the
`dataset` column of `scores/segmentation.parquet`). It is given information drawn from the ground truth: it is ranked on the board of its
protocol only, one board a protocol and a dataset, against the methods given the same prompts, never on the dataset's
automatic board.

## 4. How methods run

**One KonfAI app, with the authors' defaults.** Each method runs as a KonfAI app at a pinned version, with every
setting at its authors' default: a port of the method to KonfAI, or, for a tool that cannot be ported, an app that
calls it. The port comes first: its results are compared with those of the authors' own code, at the same version and
settings, and the method joins once they agree within that code's run-to-run spread. From then on the app is the
method, and the benchmark runs nothing else. A protocol the authors document for one modality or anatomy is a method of
its own.

**Why a port.** One contract for every method: the same inputs, a result in the same convention and on the same grid,
read by the same scorer, with no glue of its own. One engine measures every method's time and memory.
KonfAI streams a volume by patches within the machine's memory, so a large image fits; a gain in the engine speeds up
every method at once; and each app runs the same from the command line, in 3D Slicer
or in a web browser, with no environment of its own to install. Agreement with the authors' code is what makes the
port the method; the port is what makes it runnable by anyone and comparable with every other.

**Two tiers.** Tier 1 compares each tool's defaults. Tier 2 holds settings chosen for a task, by a challenge's
organisers, by the authors for their entry, or by anyone who names the cases they tuned on. A tier 2 line is a
preset of the method's app (`<app>#<preset>`, declared in its `app.json` with its datasets and source), shown next to
those datasets' leaderboards and never ranked with tier 1. A default is one setting for every dataset: chosen on
development cases, it stays tier 1. A preset tuned on a dataset's test cases is not shown on
that dataset.

**Deformable stage only, from the same alignment.** Since every pair is aligned (section 1), no method runs its own
rigid or affine stage: each runs its deformable stage alone, as the literature runs it on aligned pairs.

**Same inputs.** The pair, the modality of each image and the dataset's masks ([the contract](docs/contract.md)). A method
is not run on a modality it does not take (`"modalities"` in its `app.json`), nor on a 2D dataset unless it names 2D in
`"dimensions"`. A 2D colour image is given as it is: a method whose tool reads one value a pixel converts it, one
whose tool reads several passes them on, and its description says so.

**One job at a time.** A GPU method runs alone on its GPU; CPU methods run on a stated number of threads
(its card, `<machine>/machine.json` of the scores). A machine's rows are written to its folder of `results/`, named
by `--machine`, else `$FIDOPT_MACHINE`, else the hostname. A method that runs out of
GPU memory fails the case, never falls back to the CPU.

**Held to the authors' own configuration.** A method is compared with its authors' published script, not with a
description of it. What a method is (its version, its licence, its device, a summary of its settings, its presets and
their sources) is in the `app.json` of its app on Hugging Face, the method's name being the app's
(`<repository>:<App>`, `#<preset>` for one of its presets); its page on the site shows it.

## 5. Leaderboards

- **A dataset's leaderboard** has one line per method and machine: the mean of each metric over the test cases, with
  failures counted as unregistered, the number of failures, the mean time and the peak GPU memory. It compares rows
  scored against one version of the ground truth: the newest some row was scored against. A version no row has been scored
  against yet waits for the corpus to rescore; the dataset's page says which version its leaderboard ranks.
- **Rank.** A complete line is ranked on every metric all complete lines share (Dice, surface Dice, HD95, TRE,
  SDlogJ, MAE, PSNR, SSIM; higher overlaps, PSNR and SSIM, lower distances, errors and SDlogJ), except those the
  dataset lists as `unranked` and a segmentation's HD95. Its rank is the mean of those ranks; equal values share
  their mean rank, and a missing value ranks last. A line that misses cases is shown but not ranked; so is a line with
  a failed case whose unregistered pair has no row. The zero field is the reference and is not ranked, since its
  perfect smoothness would put it above methods that actually register; nor is a line that failed on every case,
  which amounts to the zero field, nor one whose main measure is the zero field's on every case (the zero field under
  another name), nor one whose mean main measure does not beat the zero field's (its Dice, or its TRE on a dataset
  without labels): shown and marked, it would otherwise rank on the smoothness of a field that barely moves. A synthesis's source as given is ranked, on the test and the development boards, and a
  synthesis's test board without it ranks no line: a method far below that floor would pass for the best of the rest. A segmentation line
  is ranked only among lines scored on the same structures: all those the cases hold when a line writes them all, else the
  largest set some line writes (of two as large, the one more lines write). A method
  measured on several machines is ranked once, on its complete line with the fewest failures, the latest among
  equals.
- **Uncertainty.** A dataset has ten test cases, so many ranks are noise, and the boards say so instead of hiding it.
  Each mean carries its 95% t interval over the cases. Two lines, neighbours or not, are tied when a paired Wilcoxon
  signed-rank test on their cases (two-sided, 5%) does not find the upper one better on the dataset's main measure
  (the first of Dice, TRE, HD95, MAE, PSNR and SSIM it ranks); a line is shown with the places it could hold, its own
  and those of every line it is tied with. Lines of equal rank share a place, the better on the main measure shown
  first. Under six cases the test cannot reach 5%: every line is tied with all the others. A leaderboard of several datasets shows beside each mean place the mean of those places, low and high, in the spirit of challengeR's rank ranges (Wiesenfarth et al., 2021) without
  its bootstrap.
- **Methods under a licence that is not open.** Every method is ranked, whatever its licence. One whose code or
  weights are under another licence than those `admitted_licences` lists in `methods/screening.json` of the apps
  repository of its task (non-commercial, share-alike, copyleft, custom), or none declared, or whose weights learnt from data that could not join the official
  board, has that licence marked beside its line. A method with no licence, or whose terms forbid running it here, is
  not added. This is the licence rule; the guides and skills point here.
- **A track's leaderboard** (defined in the descriptors of the datasets it ranks, `"tracks"`, the same in each)
  ranks the methods ranked on every dataset of the track by their
  mean place, a method's place on a dataset being one more than the number of lines ranked above it. There is no ranking across tracks, and a track names its task (`"task"`, registration unless it says
  otherwise). Tracks marked `"truth": "automatic"` hold datasets whose labels come from a network, and are shown
  apart; so is a track marked `"apart"` with its reason, its ground truth
  keeping its grade. On the official board a track ranks on the datasets whose licence admits them ("Two boards"), the
  others named above the ranking; on the research board it ranks on all its datasets, each one not admitted showing why. The site also lets a reader rank a choice of
  datasets of one task together, their favorites or what a filter leaves: that ranking is the reader's choice, by the
  same rule, and not one of the benchmark's leaderboards.
- **Worse than no registration.** Each score is shown with its change from the unregistered pair, and a baseline is
  expected to improve on it. A baseline below that pair is looked into before its line is trusted: a wrong reading of
  the field, a wrong input or a missing step of the authors' preprocessing is fixed and the cases run again. What
  remains is a real result, the method's own moved image matching the scorer's reading of its field, and the dataset's
  notes say why when the cause is known: on pairs that come rigidly aligned, a single-modality similarity on a
  multimodal pair, a network outside its training data or a weakly regularised deformation can break what was already
  right, and a method made for one organ is below it on labels of the whole field of view.
- **Notes** (`notes.json`, at the root of `fideus-labs/fidopt-results`) flag a result that needs a look, or remove a metric from a line when its
  ground truth is the method's own output.
- **Time is not ranked.** A line's time and memory are those of the machine it ran on, which the board names: they
  compare between lines of one machine only. A timing table would need every method on one idle reference machine.
