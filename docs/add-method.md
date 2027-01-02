# Add a method

## TLDR

```bash
cd /path/to/the/method
# the Hugging Face CLI, and your account for the pull request
curl -LsSf https://hf.co/cli/install.sh | bash
export PATH="$HOME/.local/bin:$PATH"
hf auth login
# fidopt's skills, for your agent (needs Node.js)
npx skills add -y fideus-labs/fidopt
npx skills add -y fideus-labs/KonfAI --skill konfai-port
```

Then start your agent there (Claude Code, Codex) and ask:

```text
Use the add-method skill to add the method in this folder to
fidopt. Show me the checks and the comparison with the authors'
code before you open the pull request.
```

## How a method joins

A method joins fidopt as a KonfAI app: one folder that runs it at a fixed version. The app that is ranked is the app
people then run on their own images. You make it on your machine, then propose it as a pull request on Hugging Face.

To know first how your method does, without an app, [score your own results](evaluate.md).

## Before you start

| | What to know |
|---|---|
| **License** | The code and the weights need one, and its terms must allow running the method here. One that is not open (non-commercial, research only) is ranked all the same, and marked. |
| **Training data** | A method is never run on a dataset whose test cases its weights saw. You name those datasets, and say where you looked. |
| **Settings** | The method is ranked with its authors' defaults. Settings tuned for one task are shown, never ranked. |
| **Prompts** | A method that needs a click or a box is ranked apart, [with the others like it](protocol.md#segmentation-from-prompts). |
| **Weights** | In `.safetensors`: a format that can run code (`.pt`, `.pkl`) is refused. |
| **What it takes** | Porting the method to KonfAI is most of the work. About 15 GB of disk, a GPU if your method needs one, and a free Hugging Face account. |
| **What comes next** | The maintainers read the app, then run it on the test cases themselves: they publish no result of yours. [From a pull request to the leaderboards](contributing.md#from-a-pull-request-to-the-leaderboards). |

A method of your own is welcome before its paper: leave `source` and `paper` out of its `app.json` until they exist. Its
code and its weights are public once you propose it.

## The path

### 1. Install

```bash
# Python 3.11 or later
pip install fidopt
# the environment the methods run in, apart from fidopt's
fidopt setup
# its konfai-apps, the one to use below: another would put your app's packages among fidopt's
alias konfai-apps="$(python -c 'import fidopt; print(fidopt.__path__[0])')/runners/venv/bin/konfai-apps"
```

### 2. Port it to KonfAI

[KonfAI](https://konfai.readthedocs.io) runs a method from a YAML file, `Prediction.yml`: the network, the steps before
and after it, the windows a large image is cut into. The port puts the authors' method in those terms.

| Your method is | Do this |
|---|---|
| a network in PyTorch or MONAI | bring in the network and its weights: [Adopt KonfAI](https://konfai.readthedocs.io/en/latest/usage/adopting-konfai.html) |
| a tool that cannot be ported: a compiled program, a pipeline of several packages, an algorithm in Python without a network | write a short `model.py` that calls it: [Run code you already have](https://konfai.readthedocs.io/en/latest/usage/adopting-konfai.html#run-code-you-already-have), from [fidopt's template](https://github.com/fideus-labs/fidopt/tree/main/skills/wrap-method/templates) of your task |

What the app is given and what it returns is [the run contract](contract.md) of its task. Published apps to read first:

| App | What it shows |
|---|---|
| [Gaussian_Blur](https://huggingface.co/fideus-labs/fidopt-synthesis/tree/main/Gaussian_Blur) | the smallest one: a `Prediction.yml` and a `model.py` of a few lines, no weights |
| [MONAI_WholeBody](https://huggingface.co/fideus-labs/fidopt-segmentation/tree/main/MONAI_WholeBody) | a network ported with no Python. Its `REPORT.md` gives each step of the authors' code beside its step in KonfAI |
| [Demons](https://huggingface.co/fideus-labs/fidopt-registration/tree/main/Demons) | a registration that calls a Python package |

### 3. Compare it with the authors' code

Run the authors' code untouched on a few cases, then your app on the same ones:

```bash
# a registration takes two images: -i fixed.nii.gz -i moving.nii.gz
konfai-apps infer ./MyMethod -i case.nii.gz -o out
# Synthetic.mha for a synthesis, DisplacementField.mha for a registration
konfai-apps compare "$(find out -name Segmentation.mha)" authors/case.nii.gz
```

The two must agree within what the authors' code changes from one run to the next: `--again` takes its second run. Do it
with the defaults, then with every setting and preset the app offers. For a
method of your own, "the authors' code" is yours. The numbers go in the pull request.

### 4. Describe it and bundle it

Everything fidopt knows of a method is in its `app.json`. A whole one, for a segmentation of the spleen:

```json
{
  "display_name": "My method",
  "short_description": "Outlines the spleen on a CT, with My method.",
  "description": "What it does.<br><br><b>How it works.</b> ...<br><br><b>Before you run it.</b> ...<br><br><b>What you get.</b> ...<br><br><b>How to cite:</b><br><cite>...</cite>",
  "license": "MIT",
  "training_license": "CC-BY-4.0",
  "learning": "supervised",
  "task": "segmentation",
  "trained_on": [],
  "source": "https://github.com/me/mymethod",
  "version": "1.2.3",
  "paper": "Author et al., Venue 2025, doi:10.1234/abcd",
  "device": "gpu",
  "modalities": ["ct"],
  "dimensions": [3],
  "tta": 0,
  "mc_dropout": 0,
  "models": ["net.safetensors"],
  "inputs": {"Volume": {"display_name": "Image (CT)", "volume_type": "VOLUME", "required": true}},
  "outputs": {"Segmentation": {"display_name": "Segmentation", "volume_type": "SEGMENTATION", "required": true}},
  "terminology": {"1": {"name": "spleen", "color": "#4B79EA"}}
}
```

The two descriptions follow [one format](app-folder.md#its-text), the same for every method.

`trained_on` names the fidopt datasets whose test cases the weights saw, `[]` when there are none. `training_license`
is the license of the data they learned from, `NONE` when they learned from none. `learning` is how they learned, one
of five words the leaderboards show under the name: [which one](files.md). [The other keys](files.md), and [what else
the folder may hold](app-folder.md).

```bash
# every default written in it: the check asks for them
konfai PREDICTION --init -c Prediction.yml
# one --support-file for each Python file of yours; no --checkpoint for an app without weights
konfai-apps bundle MyMethod --out bundled --app-json app.json --config Prediction.yml --requirements requirements.txt \
  --support-root . --support-file model.py=model.py --checkpoint net.safetensors
# the text of the license, for an app that holds code or weights
cp LICENSE bundled/MyMethod/
```

(check-and-run)=
### 5. Check it

Two commands check two things. Run both:

| Command | What it answers |
|---|---|
| `konfai-apps check` | Does every feature of the app run: prediction, evaluation, uncertainty, fine-tuning? |
| `fidopt check` | Does fidopt read its result right: its license, the field's convention, the structures' names, the units? |

Neither says that the app gives the authors' result: `konfai-apps compare` does.

```bash
# with -i CASE for an app whose input is not one gray volume
konfai-apps check bundled/MyMethod
# the folder that holds your app: fidopt takes it from there until it is published
export FIDOPT_APPS=$PWD/bundled FIDOPT_DATA=$PWD/corpus
# a registration, on a synthetic pair
fidopt check me/my-apps:MyMethod
# a segmentation, a synthesis, or a registration network trained on anatomy, on a development case
fidopt get MSD_Spleen
fidopt check me/my-apps:MyMethod --on MSD_Spleen spleen_46
```

`fidopt check` ends with one verdict, or one per protocol for a prompted method. A method joins on an OK, and a prompted
one on an OK under every protocol:

| Verdict | Exit | What it means |
|---|---|---|
| OK | 0 | the result is read right |
| UNDECIDED | 0 | this case did not tell: check it `--on` another one |
| FAILED | 1 | a wrong reading fits better, or there is no result |

It also lists the datasets your `app.json` lets it run on, a segmentation's with how many of the truth's structures it
writes. One that is missing, or counted short, is a fact to look at again: `modalities`, `anatomy`, `channels`, or a
name of `terminology`.

[The run contract](contract.md) says how each check decides. When a case fails, the command names its log.

### 6. Run it on the development cases

```bash
# as often as you like: scored, then ranked beside your other runs
fidopt run me/my-apps:MyMethod MSD_Spleen --dev
```

[Evaluate your method](evaluate.md#run-your-method-as-an-app) has the whole loop: other settings, other methods to
compare with, the test cases once at the end. Your rows stay on your machine and are never published.

(propose-it)=
### 7. Open the pull request

It goes on the apps repository of the task on Hugging Face: `fideus-labs/fidopt-registration`, `fidopt-segmentation` or
`fidopt-synthesis`.

```bash
hf auth login
hf upload fideus-labs/fidopt-segmentation bundled . --exclude "**/__pycache__/*" --create-pr --commit-message "Add MyMethod" \
  --commit-description "$(cat description.md)"
```

Its description gives how the app compares with the authors' code, and where you looked for the test cases in its
training data. To change it afterwards, upload again with `--revision refs/pr/<n>` in place of `--create-pr`. A method
that was on the screening list leaves it in the same pull request: `methods/screening.json` without its row, put beside
the app in `bundled`.

**To keep the app in a repository of your own**, publish it there (`konfai-apps publish bundled/MyMethod me/my-apps`),
then propose its name and the commit to run, added to `apps.json` at the root of the task's repository:

```json
{"me/my-apps:MyMethod": "72e2a784b114dc45d8236a074314470157d45dcb"}
```

fidopt runs that commit, whatever your repository becomes. A new version is a new pull request, which changes the
commit.

(presets)=
## In detail

[An app's folder](app-folder.md) is the reference: every file, [the name of a method](app-folder.md#its-name),
[presets](app-folder.md#presets), [its picture](app-folder.md#its-picture) and [running it in a
browser](app-folder.md#in-a-browser), which is optional.
