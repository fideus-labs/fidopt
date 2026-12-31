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

Without an agent: `pip install fidopt`, `fidopt setup`, then the steps of this page in order, down to
[Propose it](#propose-it).

## What a method is

A method joins as a KonfAI app: one folder that runs the method at a pinned version and writes its result in
the benchmark's convention. The same app is what people run, from `konfai-apps`, 3D Slicer or a server, so the line on
the board and the tool in their hands are one thing. What the app is given and what it returns is
[the run contract](contract.md) of its task.

A method of your own is welcome before its paper: its app holds its code and its weights, public, under a license you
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
| the weights | a port's, converted once to a `.safetensors` file by a script of the repository: `convert.py` in the app's folder, or one in `tools/` for a family of apps |
| `model.onnx`, `manifest.json` | optional, the network for a browser, written by `konfai-apps bundle --onnx` (with `model.train.onnx` when the app has a `Config.yml`): with them the method's page runs it with nothing to install, when every other step is one of KonfAI's ([`konfai-port`](https://github.com/fideus-labs/KonfAI/blob/main/.claude/skills/konfai-port/SKILL.md), "In the browser") |
| `Prediction.yml` | KonfAI's prediction config: the model, the steps before and after it, the method's settings |
| `app.json` | what the app is and how to cite it; a segmentation's `terminology` names its labels |
| `requirements.txt` | the packages it needs, pinned: konfai-apps installs them on first use into the environment they run in: the apps' own, with `fidopt run` and with the `konfai-apps` that `fidopt setup` names at its end |
| `LICENSE` | the text of its license, with its holder's own copyright line, for an app that holds code or weights: in its folder, by hand after the bundle, or at its repository's root. `fidopt check` refuses one without it |
| `NOTICE`, `REPORT.md` | for a port, put in its folder by hand: the authors' code and weights it comes from, at which version and under which license; how it compares with the authors' code (`konfai-port`, "Report") |
| `preview.webp` | optional, its picture on a development case, under 100 KB, with a row in "Pictures" of the repository's `README.md` that names the scan and its license: a real result on a transparent ground, as the published apps' are (`ANTs_SyN/preview.webp` in fidopt-registration), with `preview_input.webp` for a registration or a synthesis, 800 pixels high, put in the bundled folder by hand: the method's card and page show it |

The templates of an app that calls a tool are in the repository, under
[skills/wrap-method/templates](https://github.com/fideus-labs/fidopt/tree/main/skills/wrap-method/templates), a folder a
task, with `requirements.txt` beside them. The published apps are the examples:
[fidopt-registration](https://huggingface.co/fideus-labs/fidopt-registration) (`ANTs_SyN` runs release binaries
fetched by hash, `NiftyReg` builds with cmake, `Deeds` with make, `Demons` imports a Python package, `UniGradICON`
runs the authors' command, `BrainMorph` builds its own torch environment with uv),
[fidopt-segmentation](https://huggingface.co/fideus-labs/fidopt-segmentation) (`MONAI_WholeBody` is a port of a MONAI bundle),
[fidopt-synthesis](https://huggingface.co/fideus-labs/fidopt-synthesis), and Valentin Boussot's own apps
([VBoussot/TotalSegmentator-KonfAI](https://huggingface.co/VBoussot/TotalSegmentator-KonfAI),
`VBoussot/ImpactSynth`: the same `app.json` and output conventions).

## What the app says to the benchmark

The method is the app. Its name on the boards is the name `konfai-apps` runs it by, `<repository>:<App>`
(`fideus-labs/fidopt-registration:ANTs_SyN`), followed by `#<preset>` for one of its presets; `@<revision>` after the
repository names one of its revisions (`me/my-apps@v2:MyMethod`).

Everything the benchmark knows of it is in its `app.json`. Its title, its description, its license, its task, the
structures a segmentation writes and its test-time copies are read where KonfAI keeps them (`display_name`,
`short_description`, `description`, `license`, `task`, `terminology`, `tta`); the rest is written beside them, each fact
under its own name. The page shows the short description under the title and opens the other under "Read more", with
its `<b>`, `<i>`, `<cite>`, `<code>`, `<br>` and https links.

```json
{
  "display_name": "My method",
  "short_description": "Aligns two brain MRs, with My method.",
  "description": "What it does.<br><br><b>How it works.</b> ...<br><br><b>Before you run it.</b> ...<br><br><b>What you get.</b> ...<br><br><b>How to cite:</b><br><cite>...</cite>",
  "license": "MIT",
  "task": "registration",
  "trained_on": [],
  "training_license": "CC-BY-4.0",
  "device": "gpu",
  "dimensions": [3],
  "source": "https://...",
  "version": "1.2.3",
  "paper": "Author et al., Venue 2025"
}
```

Every method's texts follow one format, for a reader who does not know the method. The short description is one sentence
that begins with what it does (Aligns, Outlines, Turns) and ends with the method. The description has five parts, in
this order, each of a few short sentences:

1. what it does, on which images, and whose method it is;
2. **How it works.** the steps in plain words, and what its weights learned from;
3. **Before you run it.** what the images must be, the settings to choose, the memory or the GPU it needs, what its license
   forbids, and when its result is wrong or empty;
4. **What you get.** the output, on which grid, with the number of each structure when there are few;
5. **How to cite:** the publications.

What only a developer needs (checksums, the steps' parameters, the comparison with the authors' code) goes in the app's
`REPORT.md`.

Most apps need no more than these, beside what every KonfAI app says (`description`, `tta`, `mc_dropout`, `models`,
`inputs`, `outputs`): the `wrap-method` skill's templates hold a whole file for each task. `training_license` is the license of the data the method learned from, `NONE` when
it learned from none. [What each file says](files.md) lists every key.

`related` lists other publications and pages that help understand the method, beside the `paper` to cite. They are shown
on its page:

```json
"related": [
  {"title": "Author et al., An earlier method, 2023", "url": "https://doi.org/...", "note": "the network it starts from"}
]
```

A segmentation runs where the dataset's ground truth holds at least one of the structures its `terminology` names (names
matched as in scoring); a prompted one, where it holds lesions. A registration whose `FixedMask` input is required runs only on the datasets that give masks.

## Presets

A preset of the app (`"presets"` in its `app.json`, a description and the settings it gives) is a method of its own,
`<repository>:<App>#<preset>`, shown on the app's card and page. It is described as the app is, changed by what the
preset itself says ([its keys](files.md)):

```json
{
  "trained_on": [],
  "presets": {
    "challenge": {
      "description": "The organizers' settings.",
      "set": ["iterations=200"],
      "tuned": true,
      "datasets": ["SomeDataset"],
      "source": "https://..."
    }
  }
}
```

A preset's `"set"` is the settings `konfai-apps` runs it with, whoever runs it; the app's own `"set"` is what the benchmark adds at every run.

Settings chosen for a task, by a challenge's organizers or by the authors for their entry, go in a preset of their own
with `"tuned": true`, its source and the datasets it was configured for (`"datasets"`): [the protocol](protocol.md),
"Defaults are ranked".

## Check and run

Check the method and run it, with `FIDOPT_APPS=/path/to/apps` (a folder named like the app inside, as
[the environment variables](environment.md) say) while the app is not published yet. Its rows keep a digest of that
folder (`apps`): run again when the app changes, never published:

```bash
# the license, the training data it declares, the datasets it will run on, then a registration's field convention
# on a synthetic pair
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

`fidopt check` ends with one verdict, or one a protocol for a prompted method: OK (exit 0); UNDECIDED (exit 0: this did not tell, check it `--on` another case);
FAILED (exit 1: a wrong reading fits better, or no result). A method joins on an OK, a prompted one on an OK under each of its protocols.
It is run once, before the method joins fidopt or when what writes its result changes.
The datasets it lists are those your `app.json` lets it run on, a segmentation's with how many of the truth's structures
it writes. One that is missing, or counted short, is a fact to look at again: `modalities`, `anatomy`, `channels`, or a
name of `terminology`.
The verdict says the result is read right, not that a port gives its authors' result: `konfai-apps compare` holds one to the other.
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
konfai PREDICTION --init -c Prediction.yml   # every default written in it: the check asks for them
# the app as one folder: one --support-file for each Python file of yours, --checkpoint net.safetensors
# when it has weights, and --onnx for a network that is to run in the browser
# (it needs konfai[export], installed by the pip of that same environment)
konfai-apps bundle MyMethod --out bundled --app-json app.json --config Prediction.yml --requirements requirements.txt \
  --support-root . --support-file model.py=model.py
konfai-apps check bundled/MyMethod   # with -i CASE for an app whose input is not one gray volume
hf auth login
hf upload fideus-labs/fidopt-registration bundled . --exclude "**/__pycache__/*" --create-pr --commit-message "Add MyMethod" \
  --commit-description "$(cat description.md)"
```

A published method that the pull request takes off the screening list goes with it: `methods/screening.json` without its row,
put beside the app in `bundled`.

The description of the pull request gives how the app compares with the authors' code, and where you looked for the
test cases in its training data. To change it afterwards, upload again with `--revision refs/pr/<n>` in place of
`--create-pr`. An app that stays in a repository of your own is proposed by its name and
the commit to run, added to `apps.json` at the root of the task's repository:

```json
{"me/my-apps:MyMethod": "72e2a784b114dc45d8236a074314470157d45dcb"}
```

fidopt runs that commit, whatever your repository becomes: a new version is a new pull request, which changes the commit. From there it goes through three stages, brought, checked and
accepted, as [Contributing](contributing.md) says.

Until then you run it on your own images with `konfai-apps infer`.
