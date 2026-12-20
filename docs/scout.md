# Inspect results with KonfAI Scout

A low score has two possible causes: the method's result is wrong, or the reference it is checked against is. KonfAI
Scout, a vision model, reads results and writes down where one looks wrong and which side it blames. Readers then say
on the site whether Scout is right, and a reference found wrong is [corrected](review.md) by a pull request on the
corpus.

## Inspect results

`fidopt run METHOD DATASET --scout PROVIDER[:MODEL]`, and the same flags on `fidopt tune`, hand each scored output to
KonfAI Scout (KonfAI's `konfai-scout`) while it is still on disk: a vision model looks at the case slice by slice,
zooms on what looks off, measures regions with KonfAI Eval and writes down localised defects with their evidence.

- **Through the method's app.** The inspection goes the way the method ran, through its KonfAI app: `konfai-apps
  inspect`, by the runner the apps are run with (the venv of `fidopt/runners/konfai_app`, or `FIDOPT_APP_RUNNER`),
  which holds `konfai-scout`. A method without an app (a method still in development, results computed
  elsewhere) goes to Scout's own command line, `konfai-scout inspect`, in the same environment; fidopt installs
  nothing for either.
- **Blind.** Scout judges blind (its default), the model told neither the case's name nor the method.
- **Never a test case's ground truth.** A case's ground truth goes to Scout only when it is a development case, one of its
  dataset's development pairs or a case under `$FIDOPT_DATA/<dataset>/development` or `train`, and never when it is one of the dataset's test cases:
  a test case is inspected on its images and the method's output alone.

| Flag | What it does |
|---|---|
| `--scout scout` | reads with Scout's own model on this machine, on the GPU of the run, which needs 24 GB, served by vLLM, which must be on the `PATH` (`uv tool install vllm==0.33.0`, in an environment of its own); at the `standard` depth only |
| `--scout openai --scout-base-url http://localhost:11434/v1` | uses a local model of yours |
| `--scout mock` | runs the loop with no model at all |
| `--scout-allow-cloud` | lets images leave the machine, which they do under this flag only |
| `--scout-depth quick`, `standard` or `deep` | sets how far an inspection looks |

### The reports

The reports land beside the rows under `results/<machine>/<method>/<dataset>.scout/<case>/` (`report.json`,
`report.md`, the evidence images) with `counts.json`, the report exported at the `counts` level: the verdict and the
observations counted by kind, defect and severity. The rows and the published scores do not change.

Beside each report, `judge/` holds what a person needs to say whether Scout is right, for every error it stands
behind: its place drawn three ways with its box, the whole slice it lies in, and the region around it at the image's
own resolution, drawn by `fidopt/scout_readers.py` in the environment that holds Scout, from the files Scout was
handed: a test case's without its ground truth, so that none of it shows a test case's reference.

`fidopt publish` sends the reports with the rows, to `scout/` of the results' dataset, laid out the same; the paths
of this machine a report names are cut to file names, or written from `~`. A published report shows the slices Scout
looked at, and no test case's reference, which Scout is never handed. The site shows the reports of the openly
licensed datasets, and those of another dataset in a local build only (one given `$FIDOPT_WORK`), as its thumbnails.

## Judge a remark on the site

The site shows the remarks, the published ones and this machine's, where they improve something: a method's page
shows the remarks that blame its results, and a dataset's page ends with its ground truth, its versions and the remarks that
blame it. "Contribute" lists the datasets Scout flags, then the challenges'.

- **One remark at a time.** A reader judges it before being told whose it is: a dataset's page does not name the
  method until they answer, and a method's page does not name the dataset.
- **The workbench.** It opens on the remark's region, at the image's own resolution: a reference is retouched there
  (a segmentation), or a target marked where it is off its source (a synthesis).
- **The whole image.** On the judging card and on the workbench, "Open the whole image" opens the remark's case in
  the site's viewer, on the remark's place; from the card, without saying whose result it is.

`fidopt site OUT --serve PORT` is that local host. It keeps the readers' votes in `OUT/votes.jsonl`; on fidopt.io, a
static host, a reader's answers stay in their browser. With `--assist METHOD`, a prompted method ("Segmentation from
prompts" in the [Protocol](protocol.md)) draws on the workbench from a reader's clicks or from the box of Scout's
remark, in the session it is scored in.

## Correct a reference from a remark

The workbench's retouch or mask is sent as a [correction](review.md), like a file: what is drawn waits in the tab
while the reader signs in. Its `correction.json` has the kind `retouch` or `mask`, the remark of Scout it answers and,
for a retouch, `base`, the revision of the published results whose region the reader drew on; beside it, `<kind>.json`
and `<kind>.bin` hold the workbench's region (where it sits, and its labels, 16 bits a voxel).

`fidopt corrections --apply PR FILE` puts a pull request's retouch back in its reference (a mask on the source's grid)
as an image on the case's grid, from the report of the result it was drawn on, this machine's or a published one
(`--truth` when that report names no reference). Its region is checked to lie in its image. A retouch writes only the
voxels its reader changed against the region at its `base`, so that a correction accepted since keeps its own; one
without a `base`, or whose region cannot be read there, is refused.
