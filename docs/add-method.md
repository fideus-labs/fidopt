# Add a method

A method joins as a KonfAI app: one folder that runs the authors' code at a pinned version and writes its result in
the benchmark's convention. The same app is what people run, from `konfai-apps`, 3D Slicer or a server, so the line on
the board and the tool in their hands are one thing. What the app is given and what it returns is
[the run contract](contract.md) of its task.

## The app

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
[fidopt-synthesis](https://huggingface.co/fideus-labs/fidopt-synthesis).

An agent can do this for you: the `wrap-method` skill (`.claude/skills/`) writes the app from a template per task and
checks it, `add-method` is the order of work, from the licence of the code and the weights and the training data
against the test cases to the run, and `verify-method` reviews a method the way a maintainer does.

## The method's folder

The method is a folder of its own, `methods/<name>/` of the apps repository of its task on Hugging Face
(`fideus-labs/fidopt-registration`, `fidopt-segmentation` or `fidopt-synthesis`), beside the apps themselves
(`<App>/app.json`). Its `method.json` names the app and says what runs:

```json
{
  "title": "My method",
  "summary": "One sentence on what runs.",
  "app": "me/my-apps:MyMethod",
  "device": "gpu",
  "source": "https://...",
  "version": "1.2.3",
  "licence": "MIT",
  "paper": "Author et al., Venue 2025"
}
```

| Key | What it says |
|---|---|
| `licence` | An SPDX identifier, for the code and for the weights. The open ones the benchmark admits: MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC, Zlib, CC0-1.0, Unlicense. A method under another licence (non-commercial, share-alike, copyleft, custom) can be run: its results are shown apart, ranked nowhere. A method with no licence, or whose terms forbid running it here, is not added. |
| `app` | `<repository>:<app>` on Hugging Face (`"fideus-labs/fidopt-registration:ANTs_SyN"`), `{variant}` standing for the variant's name where each variant is a preset (`"me/my-apps:{variant}"`). A variant may name its own app and settings, or `"app": null` where no app runs it. |
| `set` | Settings given to the app, passed as `--set NAME=VALUE` (`["masks=true"]`). |
| `tta` | The test-time copies its authors run (`3`), which konfai-apps runs none of unless told. |
| `modalities`, `anatomy` | Restrict it to the datasets it is made for. |
| `dimensions` | `[2, 3]` says it takes 2D datasets too (3D only by default). |
| `channels` | The channels it reads, in its order (`["t1", "t1c", "t2", "flair"]`, or `["t1"]`): it runs on the datasets whose `"channels"` hold all of them and is given those, in that order, one channel as a single image. A method without the key, or naming one channel, runs on single-image datasets. |
| `monomodal` | `true` keeps a method that compares intensities directly off pairs of two modalities or two contrasts. |
| `masks` | `"required"` runs it only on the datasets that give masks. |
| `structures` | The structures a segmentation method writes: it runs where the dataset's truth holds at least one of them (names matched as in scoring). |
| `rigid` | `true` says it can run its rigid stage alone: a dataset scored as a rigid registration is run only by such a method ([the run contract](contract.md)). |
| `max_voxels` | The size of the level a large image is given at, 2^24 voxels by default. |
| `trained_on` | The datasets whose cases its weights saw: it is never run on them. |
| `tier` | `2` marks settings chosen for a task (below). |
| `board` | `false` runs a method and keeps its rows without showing them. |
| `unofficial` | `true` shows a method that was brought and is not accepted yet, after the ranked lines ([Contributing](contributing.md)). |

## Check and run

Check the method and run it, with `FIDOPT_APPS=/path/to/apps` (a folder named like the app inside) while the app is not
published yet, and `FIDOPT_METHODS=/path/to/methods` (a folder holding `<name>/method.json`) while the method's folder
is not:

```bash
# the licence, then the field convention on a synthetic pair
fidopt check my_method --gpu 0
# on a real case, for a network trained on anatomy
fidopt check my_method --on <dataset> <case> --gpu 0
# rows in results/<machine>/my_method/<dataset>.json
fidopt run my_method <dataset>
# your line beside the published ones (--json for an agent)
fidopt table <dataset>
```

Before it has a folder, an app of fidopt's repository of its task runs by its name: `fidopt check konfai_app@<App>`
(registration), `konfai_segmentation@<App>`, `konfai_synthesis@<App>`.

Your rows stay on your machine; Git ignores them. The published scores' one copy is on Hugging Face
([Protocol](protocol.md), "What is kept"), and `fidopt publish` is how the maintainers add to it. Beside the rows,
`<dataset>.evaluation.yml` is how they were scored: the `Evaluation.yml` KonfAI ran, every default resolved, the
scratch folder written `$WORK`. It is rewritten by every run that scores rows.

## Tuned settings

Defaults compete with defaults. Settings chosen for a task, by a challenge's organisers or by the authors for their
entry, go in a variant of their own whose `"set"` passes them to the app, with `"tier": 2`, its source and the
datasets it was configured for (`"datasets"`). Variants are shown next to the leaderboard and never ranked in it.

Tune your own settings on the development pairs, never on the test pairs: `fidopt build <dataset> --from
/path/to/cases --dev` builds them into `$FIDOPT_DEV` ([Evaluate your method](evaluate.md)).

## Propose it

To propose the method, open a pull request on the apps repository of its task on Hugging Face, never on this
repository: its app folder `<App>/` and `methods/<name>/method.json`. `hf upload` with `--create-pr`, or
`huggingface_hub`'s `create_pr=True`, opens one. No check runs on it by itself: the maintainers run `konfai-apps check`
and `fidopt check` before they merge it.

From there the pull request goes through three stages, brought, unofficial, accepted: [Contributing](contributing.md).
