# Add a method

A method joins as a KonfAI app: one folder that runs the method at a pinned version and writes its result in
the benchmark's convention. The same app is what people run, from `konfai-apps`, 3D Slicer or a server, so the line on
the board and the tool in their hands are one thing. What the app is given and what it returns is
[the run contract](contract.md) of its task.

## The order

1. **Port it to KonfAI.** The network, its weights and every step before and after it become a KonfAI app. A tool that
   cannot be ported (a compiled program, a pipeline of several packages) becomes an app that calls it.
2. **Check that the app gives the authors' results.** Run the authors' own code and the app on the same cases, at the
   same version and settings, and hold one to the other with `konfai-apps compare`: the same field, label map or image, within what the authors' code changes from one run to
   the next. The numbers go in the pull request.
3. **Check the app.** `konfai-apps check` runs each of its features once.
4. **Bring it to fidopt**, which runs the app and nothing else.

## The app

| file | what |
|---|---|
| `model.py` | the network, or the engine that calls a tool and the KonfAI model that hands it the inputs (`RegistrationNet`, `SegmentationNet` or `SynthesisNet`) |
| the weights | a port's, converted once to a `.safetensors` file |
| `baselines.py` | for an app that calls a tool: the helpers those apps share, copied as they are from the templates |
| `Prediction.yml` | KonfAI's prediction config: the model, the steps before and after it, the method's settings |
| `app.json` | what the app is and how to cite it; a segmentation's `terminology` names its labels |
| `requirements.txt` | the packages it needs, pinned |
| `preview.webp` | its picture, a real result on a transparent ground, as KonfAI's packaging guide describes it (with `preview_input.webp` for a registration or a synthesis): the method's card and page show it |

The templates of an app that calls a tool are under `skills/wrap-method/templates/<task>/`. The published apps
are the examples: [fidopt-registration](https://huggingface.co/fideus-labs/fidopt-registration),
[fidopt-segmentation](https://huggingface.co/fideus-labs/fidopt-segmentation) and
[fidopt-synthesis](https://huggingface.co/fideus-labs/fidopt-synthesis).

An agent can do this for you (`skills/`): KonfAI's
[`konfai-port`](https://github.com/fideus-labs/KonfAI/blob/main/.claude/skills/konfai-port/SKILL.md) skill ports a method and proves it against the authors' code, `wrap-method` writes the app of a tool that cannot be ported, `add-method` is the order of work, from
the licence of the code and the weights and the training data against the test cases to the run, and `verify-method`
reviews a method the way a maintainer does.

## What the app says to the benchmark

The method is the app. Its name on the boards is the name `konfai-apps` runs it by, `<repository>:<App>`
(`fideus-labs/fidopt-registration:ANTs_SyN`), followed by `#<preset>` for one of its presets; `@<revision>` after the
repository names one of its revisions (`me/my-apps@v2:MyMethod`).

Everything the benchmark knows of it is in its `app.json`. Its title, its description, its licence, its task, the
structures a segmentation writes and its test-time copies are read where KonfAI keeps them (`display_name`,
`short_description`, `license`, `task`, `terminology`, `tta`); the rest is written beside them, each fact under its
own name:

```json
{
  "display_name": "My method",
  "short_description": "One sentence on what runs.",
  "license": "MIT",
  "task": "registration",
  "trained_on": [],
  "device": "gpu",
  "source": "https://...",
  "version": "1.2.3",
  "paper": "Author et al., Venue 2025"
}
```

| Key | What it says |
|---|---|
| `license` | An SPDX identifier, for the code and for the weights; where they are under different licences, both joined by `AND` (`"MIT AND Apache-2.0"`), or in words where one has none (`"Apache-2.0 (code); weights: no licence stated"`). The open ones the benchmark admits: MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC, Zlib, CC0-1.0, Unlicense. A method under another licence (non-commercial, share-alike, copyleft, custom) is ranked all the same, its licence marked beside its results. A method with no licence, or whose terms forbid running it here, is not added. |
| `trained_on` | Required. The datasets on whose test cases it cannot be judged, its weights having seen them: it is never run there. `[]` says its weights saw no test case of the corpus, as for a method without weights. Without the key, `fidopt check` fails and `fidopt run` takes development cases only. |
| `tta` | The test-time copies it is run with. |
| `device` | Required. `"gpu"` or `"cpu"`: what it is run on. An app of the repository that does not say it is not a method of the benchmark. |
| `source`, `version`, `paper` | The authors' code, the version of it the app runs, and what to cite. |
| `training_licence` | The licence of the data its weights learnt from, an SPDX expression, its parts joined by `AND` (`CC-BY-NC-4.0`). Weights learnt from data that could not join the official board are ranked all the same, that licence marked beside their results. |
| `set` | Settings the benchmark gives the app at every run, as `konfai-apps` takes them (`["masks=true"]`). `{registration}`, `{fixed_modality}` and `{moving_modality}` stand for the pair's. |
| `modalities` | The modalities it takes (`["ct", "mr"]`); for a synthesis, its source and its target (`["mr", "ct"]`). It runs on the datasets of those. |
| `anatomy` | The regions it is made for (`["brain"]`), where nothing else says it: it runs on the datasets of those. |
| `dimensions` | `[2, 3]` says it takes 2D datasets too (3D only by default). |
| `channels` | The channels it reads, in its order (`["t1", "t1c", "t2", "flair"]`, or `["t1"]`): it runs on the datasets whose `"channels"` hold all of them and is given those, in that order, one channel as a single image. A method without the key, or naming one channel, runs on single-image datasets. |
| `monomodal` | `true` keeps a method that compares intensities directly off pairs of two modalities or two contrasts. |
| `rigid` | `true` says it can run its rigid stage alone: a dataset scored as a rigid registration is run only by such a method ([the run contract](contract.md)). |
| `max_side` | The longest axis its tool takes: a large image is given at a level within it. |
| `datasets` | The only datasets it is run on, where it was configured for them. |
| `tier` | `2` marks settings chosen for a task (below). |
| `presets_only` | `true` where the app is run through its presets only. |
| `protocols` | A segmentation app that takes prompts: the protocols it takes (`["box", "click"]`, [the protocol](protocol.md)). It runs on the datasets with lesions, under each of them, and is ranked on their boards only. |
| `box` | Which box a prompted app takes of the protocol's: `"volume"` (the default, the middle slice's box over the lesion's slices) or `"slice"` (on the middle slice alone). |
| `corrections` | `false` for a prompted app that takes no corrective click: its first mask is scored at every step. |

A segmentation runs where the dataset's ground truth holds at least one of the structures its `terminology` names (names
matched as in scoring); a prompted one, where it holds lesions. A registration whose `FixedMask` input is required runs only on the datasets that give masks.

## Presets

A preset of the app (`"presets"` in its `app.json`, a description and the settings it gives) is a method of its own,
`<repository>:<App>#<preset>`, shown on the app's card and page. It is described as the app is, changed by what the
preset itself says (any key of the table above, and `"masks": "required"` or `"structures"` for a preset that needs
masks or writes some of the app's structures only):

```json
{
  "trained_on": [],
  "presets": {
    "challenge": {
      "description": "The organisers' settings.",
      "set": ["iterations=200"],
      "tier": 2,
      "datasets": ["SomeDataset"],
      "source": "https://..."
    }
  }
}
```

A preset's `"set"` is the settings `konfai-apps` runs it with, whoever runs it; the app's own `"set"`, in the table
above, is what the benchmark adds at every run.

Defaults compete with defaults. Settings chosen for a task, by a challenge's organisers or by the authors for their
entry, go in a preset of their own with `"tier": 2`, its source and the datasets it was configured for
(`"datasets"`). Such a preset is shown next to the leaderboard and never ranked in it.

Tune your own settings on the development pairs, never on the test pairs: `fidopt build <dataset> --from
/path/to/cases --dev` builds them into `$FIDOPT_DEV` ([Evaluate your method](evaluate.md)).

## Check and run

Check the method and run it, with `FIDOPT_APPS=/path/to/apps` (a folder named like the app inside) while the app is not
published yet:

```bash
# the licence, the training data it declares, then the field convention on a synthetic pair
fidopt check me/my-apps:MyMethod --gpu 0
# on a real case, for a network trained on anatomy
fidopt check me/my-apps:MyMethod --on <dataset> <case> --gpu 0
# rows in results/<machine>/me--my-apps--MyMethod/<dataset>.json
fidopt run me/my-apps:MyMethod <dataset>
# your line beside the published ones (--json for an agent)
fidopt table <dataset>
```

Any KonfAI app of the task runs this way, by its name. In the name of a folder or of a page, the `/`, `:` and `#` of
a method's name are written `--`.

Your rows stay on your machine; Git ignores them. The published scores' one copy is on Hugging Face
([Protocol](protocol.md), "What is kept"); once your method is published, `fidopt publish --pr` proposes your rows
there ("Propose your results", below). Beside the rows,
`<dataset>.evaluation.yml` is how they were scored: the `Evaluation.yml` KonfAI ran, every default resolved, the
scratch folder written `$WORK`. It is rewritten by every run that scores rows.

## Propose it

To propose the method, open a pull request on the apps repository of its task on Hugging Face
(`fideus-labs/fidopt-registration`, `fidopt-segmentation` or `fidopt-synthesis`), never on this repository: its app
folder `<App>/`, its `app.json` saying what the benchmark must know of it. An app that stays in a repository of your own is proposed
by its name, added to `apps.json` at the root of the task's repository, the list of the apps kept elsewhere.
`hf upload` with `--create-pr`, or `huggingface_hub`'s `create_pr=True`, opens a pull request. No check runs on it by
itself: the maintainers run `konfai-apps check` and `fidopt check` before they merge it.

From there the pull request goes through three stages, brought, checked, accepted: [Contributing](contributing.md).

## Propose your results

Once the method's pull request is merged, its results on the test cases are a second pull request, on the scores'
repository of each dataset's licence (`fideus-labs/fidopt-results`, `-restrictive`):

```bash
# the published method, on the test cases (HF_TOKEN)
fidopt run me/my-apps:MyMethod <dataset>
# one pull request on each scores' repository, with this machine's rows
fidopt publish --pr
```

Rows of a method that is not published, or run with `FIDOPT_APPS` or `FIDOPT_RESULTS` set, are
refused. A maintainer runs a few of its cases again, drawn at random, with `fidopt publish --accept <pull request>`:
when each gives its row within a GPU's run-to-run spread, your rows are published as the line of
`<account>:<machine>` and the pull request is closed with the cases that were run; otherwise nothing is published.
