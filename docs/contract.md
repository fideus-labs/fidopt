# The run contract

What a method's app is given and what it returns, task by task. `fidopt check` holds an app to it before any run
([Add a method](add-method.md)). An error, a missing or invalid output or a timeout is recorded, and scored as no
registration, an empty map or an empty mask; a synthesis has nothing to stand in for it.

## Registration

Inputs `Fixed`, `Moving` and, when the dataset gives them, `FixedMask`, `MovingMask` (KonfAI gives
a mask of ones when none is given, which `ExternalNet` hands on as `None`). Output `DisplacementField`.

- **Input.** The two images (the corpus's OME-Zarr stores; of a large case, a level of them as NIfTI) and, when the app
  declares inputs for them, the dataset's masks; their modalities (`ct`, `cbct`, `fluorescence`, `fundus`, `microct`, `mr`, `pet`, `spect`, `us`, `xray`,
  `photo`, `dermoscopy`, `endoscopy`, `microscopy`, `histology`, `brightfield`, `shg`, `em`, `chlorophyll`, `optical`, `sar`), if the tool needs them, are read off the
  intensities or given as settings. The pair is already aligned ([the protocol](protocol.md#alignment)), so run only
  your deformable stage. Two exceptions: a network keeps the affine stage its authors run by default; and a dataset scored as a rigid registration (`"rigid": true` in its
  descriptor) has its images left where their provider put them, and it is run only by a method whose `app.json` says `"rigid": true`, a preset that runs its rigid stage alone and writes that
  transform as the field. A method never sees the ground truth. On a 2D dataset the images are 2D, as the provider
  delivers them, a color or multiband image one vector a pixel: the app converts it or passes the components on as
  [the protocol](protocol.md) says ("Same inputs").
- **Output.** The field in the convention of [the protocol](protocol.md#2-the-field-and-its-convention), which
  `sitk.DisplacementFieldTransform` and ANTs read. The engine returns it as a float32 array `[D, k, j, i]`
  (components first, then the array axes in NumPy order); an app that writes a transform (`Transform.h5`) has it
  sampled on the fixed grid.
- **Images too large for memory.** On a large dataset (whole slides, light-sheet volumes) the app is given each image
  and mask at a reduced level and returns its field on that level's grid, as
  [the protocol](protocol.md#2-the-field-and-its-convention) says.

`fidopt check <method>` holds the field's convention before any run, on a synthetic pair; for a network that only
works on real anatomy, `fidopt check <method> --on <dataset> <case>` does, on a real case. How each decides is
[the protocol](protocol.md#2-the-field-and-its-convention)'s.

## Segmentation

Inputs `Volume` (one image; on a dataset with `"channels"`, a vector image, one component per
channel the method names in its `app.json`, in the method's order) and `Mask` (the mask a dataset gives, when it gives one and `app.json` declares a
second input). Output `Segmentation`.

- **Output.** The label map on the image's grid, in the method's own label ids, each named in `app.json`'s
  `terminology` (`{"1": {"name": "spleen", "color": "#4B79EA"}}`) as the
  [vocabulary](https://huggingface.co/datasets/fideus-labs/fidopt/blob/main/structures.json) names it,
  TotalSegmentator's spelling where it has the structure (`kidney_right`, `lung_upper_lobe_left`). The benchmark
  matches names, never ids, and scores them as [the protocol](protocol.md) says ("A segmentation is scored by
  structure, by name"). The engine returns `[1, k, j, i]`.

`fidopt check <method> --on <dataset> <case>` scores the method on one case, structure by structure: OK when its map
overlaps the reference on each structure it writes that the case holds, FAILED when none of its structures is named as one of the
dataset's, UNDECIDED when it misses one: its ids, its axes, or this case alone.

## Segmentation from prompts

A prompted app (`PROTOCOL.md`, "Segmentation from prompts") names the protocols it takes in its `app.json`
(`"protocols": ["box", "click"]`). Inputs `Volume` (`VOLUME`, the image), then `Prompt` (`FIDUCIALS`), and, for an app
that corrects its last mask, `Previous` (`SEGMENTATION`, not required), which it reads from the session
(`from_output` in its `Prediction.yml`). Output `Segmentation`: one target's mask on the image's grid. `MedSAM2`, in
[fidopt-segmentation](https://huggingface.co/fideus-labs/fidopt-segmentation), is one to start from; a network that takes
the prompts itself is a `konfai.network.prompted.PromptedNet`, whose docstring says how.

- **One session a run.** The runner (`fidopt/runners/serve.py`) keeps the app open from one step to the next
  (`KonfAIApp.session`): its model loaded once, the case's image held once, each target a case of its own from one
  step to the next, and each output written where a click changed it. What the network makes of the image alone, it
  keeps with `konfai.network.prompted.of_image`.
- **The prompts** are points in mm on the LPS axes, as ITK reads an image, each labeled with its kind: `box` for each of the box's two opposite corners,
  then `positive` or `negative` for each click, in their order. Which box the app is given, and whether it is given
  corrective clicks, its `app.json` says (`"box"`, `"corrections"`: [Add a method](add-method.md)).
- **Settings** may take the case's `{modality}` (`CT`, `MR`, `PET`).
- **An app that stops** is started again for the next case.

`fidopt check <method> --on <dataset> <case>` runs the session of each protocol on one case and prints the Dice of
every step: OK when every step answers and the last mask overlaps the target, FAILED when a step gives no mask, UNDECIDED
when the last one misses the target.

## Synthesis

Inputs `Volume` (the image of the source modality; a source of several channels is a vector image, as
for a segmentation) and `Mask` (as above). Output `Synthetic`; `app.json` names the two modalities
(`"modalities": ["mr", "ct"]`).

- **Output.** The synthetic image of the target modality on the input's grid, in that modality's units (Hounsfield
  units for a CT), finite everywhere. The engine returns `[1, k, j, i]`.
- **Its score** is [the protocol](protocol.md)'s ("A synthesis is scored inside the body").

`fidopt check <method> --on <dataset> <case>` scores the method on one case against an image that knows
nothing, a constant at the real image's median: OK when its mean absolute error is at least 5 % lower, UNDECIDED otherwise.
