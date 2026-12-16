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

The templates of an app that calls a tool are under `.claude/skills/wrap-method/templates/<task>/`. The published apps
are the examples: [fidopt-registration](https://huggingface.co/fideus-labs/fidopt-registration),
[fidopt-segmentation](https://huggingface.co/fideus-labs/fidopt-segmentation) and
[fidopt-synthesis](https://huggingface.co/fideus-labs/fidopt-synthesis).

An agent can do this for you (`.claude/skills/`): KonfAI's
[`konfai-port`](https://github.com/fideus-labs/KonfAI/blob/main/.claude/skills/konfai-port/SKILL.md) skill ports a method and proves it against the authors' code, `wrap-method` writes the app of a tool that cannot be ported, `add-method` is the order of work, from
the licence of the code and the weights and the training data against the test cases to the run, and `verify-method`
reviews a method the way a maintainer does.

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
  "trained_on": [],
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
| `trained_on` | Required. The datasets on whose test cases it cannot be judged, its weights having seen them: it is never run there. `[]` says its weights saw no test case of the corpus, as for a method without weights. Without the key, `fidopt check` fails and `fidopt run` takes development cases only. |
| `tier` | `2` marks settings chosen for a task (below). |
| `board` | `false` runs a method and keeps its rows without showing them. |
| `unofficial` | `true` shows a method that was brought and is not accepted yet, after the ranked lines ([Contributing](contributing.md)). |

## Check and run

Check the method and run it, with `FIDOPT_APPS=/path/to/apps` (a folder named like the app inside) while the app is not
published yet, and `FIDOPT_METHODS=/path/to/methods` (a folder holding `<name>/method.json`) while the method's folder
is not:

```bash
# the licence, the training data it declares, then the field convention on a synthetic pair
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
([Protocol](protocol.md), "What is kept"); once your method is published, `fidopt publish --pr` proposes your rows
there ("Propose your results", below). Beside the rows,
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

## Propose your results

Once the method's pull request is merged, its results on the test cases are a second pull request, on the scores'
repository of each dataset's licence (`fideus-labs/fidopt-results`, `-restrictive`):

```bash
# the published method, on the test cases (HF_TOKEN)
fidopt run my_method <dataset>
# one pull request on each scores' repository, with this machine's rows
fidopt publish --pr
```

Rows of a method that is not published are refused, and so is a pull request opened with `FIDOPT_METHODS`,
`FIDOPT_APPS` or `FIDOPT_RESULTS` set: run and propose in one shell with none of them set, since `fidopt publish
--pr` sees its own environment, not the run's. A maintainer runs a few of its cases again, drawn at random, with
`fidopt publish --accept <pull request>`: when each gives its row within a GPU's run-to-run spread (2% of each
score, or 0.5 mm of TRE, 1 mm of HD95, about a voxel, and 0.01 of a score near zero), your rows are published as the
line of `<account>:<machine>` and the pull request is closed with the cases that were run; otherwise nothing is
published.
