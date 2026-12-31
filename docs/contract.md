# The run contract

What a method's app is given and what it returns, task by task. `fidopt check` holds an app to it before any run
([Add a method](add-method.md)).

| Task | Inputs | Output |
|---|---|---|
| [Registration](#registration) | `Fixed`, `Moving`, and `FixedMask`, `MovingMask` | `DisplacementField` |
| [Segmentation](#segmentation) | `Volume`, and `Mask` | `Segmentation` |
| [Synthesis](#synthesis) | `Volume`, and `Mask` | `Synthetic` |
| [Segmentation from prompts](#segmentation-from-prompts) | `Volume`, `Prompt`, and `Previous` | `Segmentation` |

- **Images** are the corpus's OME-Zarr stores, as they are. Of a dataset too large for memory, they are a reduced level,
  as NIfTI ([the protocol](protocol.md#images-too-large-for-memory)).
- **Masks** are given when the dataset has them and `app.json` declares the input. An app never sees the ground truth.
- **A failure** is an error, a missing or invalid output, or a timeout: it is recorded, and
  [scored](protocol.md#a-failed-case).

## Registration

**Given.** The pair is already [aligned](protocol.md#alignment): run only your deformable stage. There are two
exceptions:

- a network keeps the affine stage its authors run by default;
- a dataset scored as a rigid registration (`"rigid": true` in its descriptor) has its images left where their provider
  put them. It is run only by a method whose `app.json` says `"rigid": true`: a preset that runs its rigid stage alone,
  and writes that transform as the field.

Without a mask, KonfAI gives one of ones, which `ExternalNet` hands on as `None`. On a 2D dataset the images are 2D, a
color or multiband one a vector a pixel: the app converts it or passes the components on ([the
protocol](protocol.md#same-inputs)).

The modalities, if the tool needs them, are read off the intensities or given as settings: `ct`, `cbct`, `fluorescence`,
`fundus`, `microct`, `mr`, `pet`, `spect`, `us`, `xray`, `photo`, `dermoscopy`, `endoscopy`, `microscopy`, `histology`,
`brightfield`, `shg`, `em`, `chlorophyll`, `optical`, `sar`.

**Returned.** The field in [the benchmark's convention](protocol.md#2-the-field-and-its-convention), the one
`sitk.DisplacementFieldTransform` and ANTs read. The engine returns it as a float32 array `[D, k, j, i]`: components
first, then the array axes in NumPy order. An app that writes a transform (`Transform.h5`) has it sampled on the fixed
grid.

### How a field's convention is checked

`fidopt check` reads the field as written, then under each usual mistake: a wrong sign, component order, frame,
direction or spacing, or a field in pixels.

| Verdict | `fidopt check <method>`, on a synthetic pair | `--on <dataset> <case>`, on a real case |
|---|---|---|
| OK | as written, the field lands at least twice as close to the known translation as under a mistake, and no other order or signs of its components lands closer | as written, it beats the zero field (no registration) and the field negated, reversed or in another frame, by more than 0.01 of Dice or 0.5 mm of landmark error |
| FAILED | under a mistake, it lands at least twice as close as it does as written, and closer than half the translation | a mistake beats the field as written by as much |
| UNDECIDED | anything else: the method hardly recovered the translation | anything else: the field moved too little to tell, and another case may |

- **The synthetic pair** is a volume shifted by a known translation, on an oblique, axis-permuted, anisotropic grid,
  with the moving image once on the fixed grid and once on another. A method that takes 2D is also checked on a 2D color
  image, three 8-bit components a pixel, on a grid of 0.7 by 2.5 mm whose axes are turned by 215 degrees: its conversion
  to one value a pixel, where it makes one, is checked with it.
- **The real case** goes through the real scorer. It is the check for networks trained on anatomy. Some mistakes may
  change nothing on one case: a field in pixels, a direction or a spacing forgotten, one component negated, two swapped.
  They can fail a field, and hold back no OK, which then names them: another case may tell.

## Segmentation

**Given.** One image. On a dataset with `"channels"`, it is a vector image, one component per channel the method names
in its `app.json`, in the method's order.

**Returned.** The label map on the image's grid, in the method's own label ids. `app.json` names each one in
`terminology`:

```json
"terminology": {"1": {"name": "spleen", "color": "#4B79EA"}}
```

The names are the [vocabulary](https://huggingface.co/datasets/fideus-labs/fidopt/blob/main/structures.json)'s,
TotalSegmentator's spelling where it has the structure (`kidney_right`, `lung_upper_lobe_left`). The benchmark matches
names, never ids, and scores them [structure by structure](protocol.md#segmentation). The engine returns `[1, k, j, i]`.

**Checked** on one case, `fidopt check <method> --on <dataset> <case>`. OK when its map overlaps the
reference on each structure it writes that the case holds. FAILED when none of its structures is named as one of the
dataset's. UNDECIDED when it misses one: its ids, its axes, or this case alone.

## Synthesis

**Given.** The image of the source modality, a vector image when the source has several channels. `app.json` names the
two modalities (`"modalities": ["mr", "ct"]`).

**Returned.** The synthetic image of the target modality on the input's grid, in that modality's units (Hounsfield units
for a CT), finite everywhere. It is scored [inside the body](protocol.md#synthesis). The engine returns `[1, k, j, i]`.

**Checked** on one case, `fidopt check <method> --on <dataset> <case>`, against a constant image at the real image's
median. OK when its mean absolute error is at least 5% lower, UNDECIDED otherwise.

## Segmentation from prompts

A prompted app segments one lesion at a time, from a box or a click, then corrects its mask. Its `app.json` names the
protocols it takes (`"protocols": ["box", "click"]`).

| Input | What it is |
|---|---|
| `Volume` (`VOLUME`) | the image |
| `Prompt` (`FIDUCIALS`) | the points |
| `Previous` (`SEGMENTATION`, not required) | the app's last mask, for an app that corrects it, read from the session (`from_output` in its `Prediction.yml`) |

It returns `Segmentation`, one lesion's mask on the image's grid. `MedSAM2`, in
[fidopt-segmentation](https://huggingface.co/fideus-labs/fidopt-segmentation), is one to start from. A network that
takes the prompts itself is a `konfai.network.prompted.PromptedNet`, whose docstring says how.

### The prompts

They are those of the CVPR 2025 challenge on interactive 3D segmentation, as its organizers' code draws them
([JunMa11/CVPR-MedSegFMCompetition](https://github.com/JunMa11/CVPR-MedSegFMCompetition) at 748e862, `get_boxes.py` and
`CVPR25_iter_eval.py`). `fidopt/run/prompted.py` draws them, and `tests/test_prompted.py` holds them to that code.

| Prompt | How it is drawn |
|---|---|
| the box | on the lesion's middle slice along the image's third axis (the median of the slices it lies on), widened by 0 to 5 pixels at the scale of a 256-pixel slice, with the lesion's first and last slice. Its margin has a seed of its own for each lesion |
| the first click | on the pixel of the lesion farthest from its edge |
| five corrective clicks, one a step | in the largest 26-connected component of the pixels the last mask of that lesion gets wrong, on the one farthest from its edge, in pixels (ties drawn with seed 42). Positive where the lesion was missed, negative where the mask spills over, none when the mask is right |

- **How they are given.** Points in mm on the LPS axes, as ITK reads an image, each labeled with its kind: `box` for
  each of the box's two opposite corners, then `positive` or `negative` for each click, in their order.
- **What your app takes.** Its `app.json` says whether it takes the box over the lesion's slices or on the middle slice
  alone
  (`"box"`), and whether it takes corrective clicks (`"corrections"`).
- **One board.** The methods given the box are ranked together, though they do not start from the same information.

A lesion prompted is a 26-connected component of one of the dataset's lesion structures, of at least 0.1 mL: two that
touch are one. A case gives ten at most, drawn from its own seed, so that one patient does not outweigh the others. Each
is segmented from its own prompts alone. Not prompted: a lesion split into sub-regions (the BraTS sets, where a person
prompts the whole tumor), and multiple sclerosis lesions, too many a patient to prompt one by one.

### The session

The runner (`fidopt/runners/serve.py`) keeps the app open from one step to the next (`KonfAIApp.session`): its model is
loaded once, the case's image held once, each lesion is a case of its own, and each output is written where a click
changed it. What the network makes of the image alone, it keeps with `konfai.network.prompted.of_image`. Settings may
take the case's `{modality}` (`CT`, `MR`, `PET`). An app that stops is started again for the next case.

**Checked** on one case, `fidopt check <method> --on <dataset> <case>`: the session of each protocol is run, and the
Dice of every step printed. OK when every step answers and the last mask overlaps the lesion, FAILED when a step
gives no mask, UNDECIDED when the last one misses the lesion.
