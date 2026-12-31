# An app's folder

What the folder of a method holds, and what it may add. This is the reference behind [Add a method](add-method.md).

| File | What it is |
|---|---|
| `Prediction.yml` | KonfAI's prediction config: the model, the steps before and after it, the method's settings |
| `app.json` | what the app is and how to cite it, [every key](files.md) |
| `model.py` | the network, or the engine that calls a tool and the KonfAI model that hands it the inputs (`RegistrationNet`, `SegmentationNet` or `SynthesisNet`). None when the network is one of KonfAI's |
| the weights | `.safetensors` files, converted once by a script of the repository: `convert.py` in the app's folder, or one in `tools/` for a family of apps |
| `requirements.txt` | the packages it needs, pinned: konfai-apps installs them on first use, in the apps' own environment |
| `LICENSE` | the text of its license, with its holder's own copyright line, for an app that holds code or weights: in its folder, put by hand after the bundle, or at its repository's root. `fidopt check` refuses an app without it |
| `NOTICE`, `REPORT.md` | for a port, put in its folder by hand: the authors' code and weights it comes from, at which version and under which license; how it compares with the authors' code (`konfai-port`, "Report") |
| `preview.webp` | optional, [its picture](#its-picture) |
| `model.onnx`, `manifest.json` | optional, [its network for a browser](#in-a-browser) |

`konfai-apps bundle` writes the folder. `--support-file model.py=model.py` keeps the file's name, which the config uses
(`classpath: model:SegmentationNet`): `--model-py` would rename it `Model.py`.

## Its name

A method is named as `konfai-apps` runs it, on the boards and in every command:

| Name | What it is |
|---|---|
| `fideus-labs/fidopt-registration:ANTs_SyN` | `<repository>:<App>` |
| `fideus-labs/fidopt-registration:CorrField#l2r` | one of its presets |
| `me/my-apps@v2:MyMethod` | a revision of its repository |

In the name of a folder or of a page, the `/`, `:` and `#` are written `--`.

## What its page shows

Its title, its description, its license, its task, the structures a segmentation writes and its test-time copies are
read where KonfAI keeps them (`display_name`, `short_description`, `description`, `license`, `task`, `terminology`,
`tta`). The page shows the short description under the title and opens the other under "Read more", with its `<b>`,
`<i>`, `<cite>`, `<code>`, `<br>` and https links.

`paper` is what to cite, shown under the method's name; an arXiv number (`arXiv:2612.48856`) or a DOI (`doi:10.…`) in it
becomes a link. `related` lists other publications and pages that help understand the method:

```json
"related": [
  {"title": "Author et al., An earlier method, 2023", "url": "https://doi.org/...", "note": "the network it starts from"}
]
```

### Its text

Every method's text follows one format, for a reader who does not know the method. The short description is one sentence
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

### Its picture

`preview.webp` is a real result on a development case, on a transparent ground, 800 pixels high and under 100 KB, as the
published apps' are (`ANTs_SyN/preview.webp` in fidopt-registration). A row in "Pictures" of the repository's `README.md`
names the scan and its license. A registration or a synthesis adds `preview_input.webp`. Put them in
the bundled folder by hand: the method's card and page show them.

## Where it runs

fidopt runs a method on the datasets its `app.json` fits:

- **Modalities and dimensions**: those it names (`modalities`, `dimensions`).
- **A segmentation** runs where the ground truth holds at least one of the structures its `terminology` names, matched
  as in [the scoring](protocol.md#segmentation). A prompted one runs where it holds lesions.
- **A registration whose `FixedMask` input is required** runs only on the datasets that give masks.
- **`trained_on`** names the datasets it is never run on.

## Presets

A preset is another set of settings of the same app, and a method of its own: `<repository>:<App>#<preset>`, shown on
the app's card and page. It is described as the app is, changed by [what the preset itself says](files.md):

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

- `"set"` is the settings `konfai-apps` runs it with, whoever runs it. The app's own `"set"` is what the benchmark adds
  at every run.
- `konfai-apps show <app>` lists the settings, with their defaults. For an app that is not published, give it the app's
  folder.
- Settings chosen for a task, by a challenge's organizers or by the authors for their entry, go in a preset with
  `"tuned": true`, its source and the datasets it was configured for (`"datasets"`): it is [shown, never
  ranked](protocol.md#defaults-are-ranked-tuned-settings-are-shown).

## In a browser

**This is optional.** No check asks for it, and a method that does not run in a browser is accepted and ranked all the
same.

With `--onnx`, `konfai-apps bundle` also writes the network for a browser: `model.onnx` and `manifest.json`, and
`model.train.onnx` when the app has a `Config.yml`. The method's page then runs it with nothing to install, when every
other step is one of KonfAI's. It needs `konfai[export]`, installed by the pip of the apps' environment. KonfAI's
[`konfai-port`](https://github.com/fideus-labs/KonfAI/blob/main/.claude/skills/konfai-port/SKILL.md) skill, "In the
browser", says what it asks of the app and how to try it.

## Published apps to read

| App | How it runs its method |
|---|---|
| `ANTs_SyN` | release binaries, fetched by hash |
| `NiftyReg`, `Deeds` | a program built with cmake, with make |
| `Demons` | a Python package |
| `UniGradICON` | the authors' command |
| `BrainMorph` | its own torch environment, built with uv |
| `MONAI_WholeBody` | a port of a MONAI bundle |

They are in [fidopt-registration](https://huggingface.co/fideus-labs/fidopt-registration),
[fidopt-segmentation](https://huggingface.co/fideus-labs/fidopt-segmentation) and
[fidopt-synthesis](https://huggingface.co/fideus-labs/fidopt-synthesis). Valentin Boussot's own apps follow the same
conventions
([VBoussot/TotalSegmentator-KonfAI](https://huggingface.co/VBoussot/TotalSegmentator-KonfAI), `VBoussot/ImpactSynth`).
