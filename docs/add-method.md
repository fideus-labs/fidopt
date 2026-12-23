# Add a method

## TLDR

```bash
cd /path/to/the/method
# the Hugging Face CLI, and your account for the pull request
curl -LsSf https://hf.co/cli/install.sh | bash
export PATH="$HOME/.local/bin:$PATH"
hf auth login
# fidopt's skills, for your agent
npx skills add -y fideus-labs/fidopt
```

Then start your agent there and ask:

```text
Use the add-method skill to add the method in this folder to
fidopt. Show me the checks and the comparison with the authors'
code before you open the pull request.
```

## What a method is

A method joins as a KonfAI app: one folder that runs the method at a pinned version and writes its result in
the benchmark's convention. The same app is what people run, from `konfai-apps`, 3D Slicer or a server, so the line on
the board and the tool in their hands are one thing. What the app is given and what it returns is
[the run contract](contract.md) of its task.

A method of your own is welcome before its paper: its app holds its code and its weights, public, under a licence you
state. Leave `source` and `paper` out of its `app.json` until they exist. To know first how it does, on your machine and
without an app, see [Evaluate your method](evaluate.md).

## The order

1. **Port it to KonfAI.** The network, its weights and every step before and after it become a KonfAI app. A tool that
   cannot be ported (a compiled program, a pipeline of several packages) becomes an app that calls it, and so does a
   method in Python that has no network (`Demons`).
2. **Check that the app gives the authors' results** (for a method of your own, your code's), as [the protocol](protocol.md) asks (section 4): `konfai-apps
   compare` holds it to the authors' own code on the same cases (the `add-method` skill, step 5, says how). The
   numbers go in the pull request.
3. **Check the app.** `konfai-apps check` runs each of its features once.
4. **Bring it to fidopt**, which runs the app and nothing else.

## The app

| file | what |
|---|---|
| `model.py` | the network, or the engine that calls a tool and the KonfAI model that hands it the inputs (`RegistrationNet`, `SegmentationNet` or `SynthesisNet`) |
| the weights | a port's, converted once to a `.safetensors` file |
| `baselines.py` | for an app that calls a tool: the helpers those apps share, copied as they are from the templates, never edited |
| `Prediction.yml` | KonfAI's prediction config: the model, the steps before and after it, the method's settings |
| `app.json` | what the app is and how to cite it; a segmentation's `terminology` names its labels |
| `requirements.txt` | the packages it needs, pinned: konfai-apps installs them on first use into the environment they run in: the apps' own, with `fidopt run` and with the `konfai-apps` that `fidopt setup` names at its end |
| `preview.webp` | optional, its picture: a real result on a transparent ground, as the published apps' are (`ANTs_SyN/preview.webp` in fidopt-registration), with `preview_input.webp` for a registration or a synthesis, 800 pixels high, put in the bundled folder by hand: the method's card and page show it |

The templates of an app that calls a tool are in the repository, under
[skills/wrap-method/templates](https://github.com/fideus-labs/fidopt/tree/main/skills/wrap-method/templates), a folder a
task, with `baselines.py` and `requirements.txt` beside them. The published apps are the examples:
[fidopt-registration](https://huggingface.co/fideus-labs/fidopt-registration) (`ANTs_SyN` runs release binaries
fetched by hash, `NiftyReg` builds with cmake, `Deeds` with make, `Demons` imports a Python package, `UniGradICON`
runs the authors' command, `BrainMorph` builds its own torch environment with uv),
[fidopt-segmentation](https://huggingface.co/fideus-labs/fidopt-segmentation) (`MONAI_WholeBody` is a port of a MONAI bundle),
[fidopt-synthesis](https://huggingface.co/fideus-labs/fidopt-synthesis), and Valentin Boussot's own apps
([VBoussot/TotalSegmentator-KonfAI](https://huggingface.co/VBoussot/TotalSegmentator-KonfAI),
`VBoussot/ImpactSynth`: the same `app.json` and output conventions).

An agent can do this for you: [the skills](skills.md).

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

Most apps need no more than these. Every key:

| Key | What it says |
|---|---|
| `license` | Required. An SPDX identifier, for the code and for the weights; where they are under different licences, both joined by `AND` (`"MIT AND Apache-2.0"`), or in words where one has none (`"Apache-2.0 (code); weights: no licence stated"`). What it changes on the boards: [the protocol](protocol.md), section 5. |
| `trained_on` | Required. The datasets on whose test cases it cannot be judged, its weights having seen them: it is never run there. `[]` says its weights saw no test case of the corpus, as for a method without weights. Without the key, `fidopt check` fails and `fidopt run` takes development cases only. |
| `tta` | The test-time copies it is run with. |
| `edge` | The KonfAI Edge element that runs it in the browser with no graph (`"impact-reg"`), read on the repository's main branch, which a browser runs; an app whose folder holds the graph that `konfai-apps bundle --onnx` writes needs none. |
| `device` | Required. `"gpu"` or `"cpu"`: what it is run on. An app of the repository that does not say it is not a method of the benchmark. |
| `source`, `version`, `paper` | The authors' code, the version of it the app runs, and what to cite. |
| `training_licence` | The licence of the data its weights learnt from, an SPDX expression, its parts joined by `AND` (`CC-BY-NC-4.0`), marked beside its results where it is not open ([the protocol](protocol.md), section 5). |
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
| `corrections` | `false` for a prompted app that takes no corrective click ([the protocol](protocol.md), "Segmentation from prompts"). |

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

Settings chosen for a task, by a challenge's organisers or by the authors for their entry, go in a preset of their own
with `"tier": 2`, its source and the datasets it was configured for (`"datasets"`): [the protocol](protocol.md), "Two
tiers".

Tune your own settings on the development pairs, never on the test pairs: `fidopt get <dataset>` brings them into
`$FIDOPT_DATA/<dataset>/development` ([Evaluate your method](evaluate.md)).

## Check and run

Check the method and run it, with `FIDOPT_APPS=/path/to/apps` (a folder named like the app inside, as
[the environment variables](environment.md) say) while the app is not published yet. Its rows keep a digest of that
folder (`apps`): run again when the app changes, never published:

```bash
# the licence, the training data it declares, then a registration's field convention on a synthetic pair
fidopt check me/my-apps:MyMethod
# on a development case: the check of a segmentation, a synthesis, or a network trained on anatomy
fidopt check me/my-apps:MyMethod --on <dataset> <case>
# on the development cases, as often as needed: scored, then ranked beside your other runs
fidopt run me/my-apps:MyMethod <dataset> --dev
# on the test cases, once it is settled: rows in results/<machine>/me--my-apps--MyMethod/<dataset>.json
fidopt run me/my-apps:MyMethod <dataset>
# your rows beside the published ones, on this machine only (--json for an agent)
fidopt table <dataset>
```

`fidopt check` ends with one verdict: OK (exit 0); UNDECIDED (exit 1: the field did not tell its
convention, check it `--on` a real case); FAILED (exit 1: a wrong reading fits better, or no result). Only OK passes.
It says the result is read right, not that a port gives its authors' result: `konfai-apps compare` holds one to the other.
[The run contract](contract.md) says how each check decides, task by task. `konfai-apps show <app>` lists the
settings `--set` takes, with their defaults; for an app of `FIDOPT_APPS`, give it the app's folder. When a case fails, the run
names its log, and `fidopt run` exits with an error once the other cases are scored and written.

Any KonfAI app of the task runs this way, by its name. In the name of a folder or of a page, the `/`, `:` and `#` of
a method's name are written `--`.

Your rows stay on your machine, and Git ignores them ([Protocol](protocol.md), "What is kept"). Beside the rows,
`<dataset>.evaluation.yml` is how they were scored: the `Evaluation.yml` KonfAI ran, every default resolved, the
scratch folder written `$WORK`, the one a synthesis's real organs are staged in `$ORGANS`. It is rewritten by every run that scores rows.

## Propose it

A method is proposed as a pull request on the apps repository of its task on Hugging Face
(`fideus-labs/fidopt-registration`, `fidopt-segmentation` or `fidopt-synthesis`), never on this repository. It takes a
free Hugging Face account. `konfai-apps` is the one `fidopt setup` names at its end, in the apps' own
environment: the one `pip` installed with fidopt would put the app's packages among fidopt's.

```bash
# the app as one folder: one --support-file for each Python file it imports (baselines.py when it calls a tool),
# and --checkpoint net.safetensors when it has weights
konfai-apps bundle MyMethod --out bundled --app-json app.json --config Prediction.yml --requirements requirements.txt \
  --support-root . --support-file model.py=model.py --support-file baselines.py=baselines.py
konfai-apps check bundled/MyMethod
hf auth login
# the list of the published methods looked at: add its row, with the keys of the others, when it has none
# (a method of your own, not published yet, needs none: skip this line)
hf download fideus-labs/fidopt-registration methods/screening.json --local-dir bundled
hf upload fideus-labs/fidopt-registration bundled . --exclude "**/__pycache__/*" --create-pr --commit-message "Add MyMethod"
```

The description of the pull request gives how the app compares with the authors' code, and where you looked for the
test cases in its training data. An app that stays in a repository of your own is proposed by its name, added
to `apps.json` at the root of the task's repository. From there it goes through three stages, brought, checked and
accepted, as [Contributing](contributing.md) says.
