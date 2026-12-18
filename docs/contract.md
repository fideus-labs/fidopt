# The run contract

What a method's app is given and what it returns, task by task. `fidopt check` holds an app to it before any run
([Add a method](add-method.md)).

## Registration

Inputs `Fixed`, `Moving` and, when the dataset gives them, `FixedMask`, `MovingMask` (KonfAI gives
a mask of ones when none is given, which `Registration` turns into `None`). Output `DisplacementField`.

- **Input.** The two images (the benchmark writes them from the corpus's OME-Zarr stores) and the masks the dataset
  allows; their modalities (`ct`, `cbct`, `fluorescence`, `fundus`, `microct`, `mr`, `pet`, `spect`, `us`, `xray`,
  `photo`, `shg`, `brightfield`, `chlorophyll`, `optical`, `sar`, `em`), if the tool needs them, are read off the
  intensities or given as settings. The pair is already aligned, rigidly for one patient and by an affine transform
  between two subjects, so run only your deformable stage. The exception is a dataset scored as a rigid registration
  (`"registration": "rigid"` in its descriptor): its images are left where their provider put them, and it is run
  only by a method whose `app.json` says `"rigid": true`, a preset that runs its rigid stage alone and writes that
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
  and mask at its finest level within 2^24 voxels and returns its field on
  that level's grid, which covers the fixed image.

Every tool writes its displacement field its own way, and a field read the wrong way still gives a believable score.
`fidopt check` catches this before any run: it shifts a test image by a known amount, asks the method to register
it back, and checks that the field finds that shift. For a network that only works on real anatomy, use a real case:
`fidopt check <method> --on <dataset> <case>`.

## Segmentation

Inputs `Volume` (one image; on a dataset with `"channels"`, a vector image, one component per
channel the method names in its `app.json`, in the method's order) and `Mask` (the mask a dataset gives, when it gives one and `app.json` declares a
second input). Output `Segmentation`.

- **Output.** The label map on the image's grid, in the method's own label ids, each named in `app.json`'s
  `terminology` (`{"1": {"name": "spleen", "color": "#4B79EA"}}`). The benchmark matches the names with the dataset's
  (`fidopt/structures.json`: aliases and merges, `kidneys` being `kidney_left` and `kidney_right`; TotalSegmentator's
  spelling where it has the structure) and scores every structure the case's ground truth holds among those the method
  writes (its `"structures"`): one of them it does not produce on a case counts 0, one it writes where the ground truth has
  none is a false positive at 0, the dataset's structures it never writes are left out, and the line says its
  coverage and how many it produced. The engine returns `[1, k, j, i]`.
- **Failure.** An error, a missing or invalid map, or a timeout is recorded and scored as an empty map.

`fidopt check <method> --on <dataset> <case>` scores the method on one case, structure by structure.

## Segmentation from prompts

A prompted app (`PROTOCOL.md`, "Segmentation from prompts") names the protocols it takes in its `app.json`
(`"protocols": ["box", "click"]`). Inputs `Volume` (`VOLUME`, the image), then `Prompt` (`FIDUCIALS`), and, for an app
that corrects its last mask, `Previous` (`SEGMENTATION`, not required), which it reads from the session
(`from_output` in its `Prediction.yml`). Output `Segmentation`: one target's mask on the image's grid.

- **One session a run.** The runner (`fidopt/runners/konfai_prompted`) keeps the app open from one step to the next
  (`KonfAIApp.session`): its model loaded once, the case's image held once, each target a case of its own from one
  step to the next, and each output written where a click changed it. What the network makes of the image alone, it
  keeps with `konfai.network.prompted.of_image`.
- **The prompts** are physical points, each labelled with its kind: `box` for each of the box's two opposite corners,
  then `positive` or `negative` for each click, in their order. `"box"` says which box the app takes of the
  protocol's: `"volume"` (the default), the middle slice's box over the lesion's slices, or `"slice"`, on that middle
  slice alone.
- **Corrections.** An app that takes no corrective click says `"corrections": false`: it is given the first prompt
  alone, and its first mask is scored at every step.
- **Settings** may take the case's `{modality}` (`CT`, `MR`, `PET`).
- **Failure.** An error, a missing mask or a timeout scores the step as an empty mask; an app that stops is started
  again for the next case.

`fidopt check <method> --on <dataset> <case>` runs the session of each protocol on one case and prints the Dice of
every step.

## Synthesis

Inputs `Volume` (the image of the source modality; a source of several channels is a vector image, as
for a segmentation) and `Mask` (as above). Output `Synthetic`; `app.json` names the two modalities
(`"modalities": ["mr", "ct"]`).

- **Output.** The synthetic image of the target modality on the input's grid, in that modality's units (Hounsfield
  units for a CT), finite everywhere. The engine returns `[1, k, j, i]`.
- **Scoring.** Inside the body (the dataset's mask, or the real image's Otsu body): the mean absolute error, the PSNR
  and the SSIM against the real image of the target modality, as SynthRAD scores them. A failed case is recorded
  with its error.

`fidopt check <method> --on <dataset> <case>` scores the method on one case against an image that knows
nothing, a constant at the real image's median.
