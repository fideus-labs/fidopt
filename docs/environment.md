# Environment variables

## What you may set

| Variable | What it names |
|---|---|
| `FIDOPT_DATA` | the built corpus, laid out as the corpus repositories hold it: `<dataset>/test/`, `<dataset>/development/`, `<dataset>/train/` (the cases a method may train on), one folder a case; the rows of `--dev` runs under `results/`, the real CTs' organs a synthesis is scored on under `organs/` |
| `FIDOPT_WORK` | scratch: downloads being prepared, a run's outputs and logs, the evaluation's workspace; the system's temporary folder unless set, often too small for 3D datasets |
| `FIDOPT_APPS` | a folder of apps (`<App>/app.json`, a method being added or changed), run instead of the published app of the same name: only the folder's name counts, and the repository before `:` is yours to choose and names the rows. The folder may be the app's source, unbundled, while you change it; bundle it once, for the pull request |
| `TORCH_INDEX` | the index `fidopt setup` installs torch from: PyPI, whose torch is the CUDA build, on a machine with an NVIDIA GPU, PyTorch's CPU index elsewhere, unless set; a driver too old for PyPI's CUDA takes an older one (`https://download.pytorch.org/whl/cu130`), fidopt's own torch being first a version that index holds |
| `HF_HUB_OFFLINE` | `1` on a machine without network: a run takes an app at the commit its last fetch into this Hugging Face cache took, where it fetches the app from Hugging Face before its first case otherwise |
| `HF_TOKEN` | your Hugging Face token, where an account is needed: `fidopt publish`; `fidopt corrections` reads without one |

## For contributors and maintainers

| Variable | What it names |
|---|---|
| `FIDOPT_RESULTS` | the rows `fidopt run` writes, `results/` of the current folder unless set; once set, those rows stand alone: `fidopt table` reads no published row beside them, and `fidopt publish` refuses them |
| `FIDOPT_MACHINE` | the machine a run's rows are filed under, `results/<machine>/`; the hostname unless set |
| `FIDOPT_DATASETS` | folders holding local copies of corpus folders (a dataset being added or changed), separated like `PATH`; they win over Hugging Face |
| `FIDOPT_CONTAINER` | a Docker image an app of `FIDOPT_APPS` runs in, for code this machine should not run itself (an agent's): no network, a read-only system, only its inputs and its work folder mounted; the image's `FIDOPT_APP_PYTHON` runs it: build one where fidopt is installed and `fidopt setup` was run, that variable naming the Python it made |
| `FIDOPT_WARP_SECRET` | the maintainers' secret a test case's known warp is drawn with (`fidopt build`): without it, the test cases of a dataset with a known warp are not built, they come built from Hugging Face |
| `FIDOPT_RESULT_IMAGES` | a folder `fidopt run` writes each result's image into, for the site's viewer: the test cases' only, never with `--dev` |
| `FIDOPT_APP_PYTHON` | the Python the apps run in, with KonfAI, konfai-apps and impact-reg-konfai: the one `fidopt setup` makes (`fidopt/runners/venv`, about 6 GB that `pip uninstall fidopt` leaves: delete the folder) unless set, started in [the apps' sandbox](#the-apps-sandbox). Set, it is run as it is, without that sandbox. It may be a launcher of that Python (a sandbox of yours, say), whose start and RAM are then left out of a run's: the app is known by its arguments and timed from the start of its process, so the launcher passes them unchanged, has others of its own, and starts the app as another process, as a script does without `exec` |
| `FIDOPT_APP_RUNNER` | the command that runs an app, with its own arguments; another runner of konfai-apps' interface, its `infer` and `download` (`konfai-edge-apps`), which then runs the pairs of volumes too, each whole. Unless set, the `konfai-apps` and the `impact-reg-konfai` beside that Python, [each for what it runs](protocol.md#the-command-that-runs-it) |
| `FIDOPT_HF_CLIENT_ID` | the Hugging Face OAuth app a reader opens a correction with, read when the site is built (`fidopt site`); without it the site says what to upload by hand |

## The apps' sandbox

A method is code from Hugging Face that installs its own requirements. `fidopt run` and `fidopt check` start every one,
the benchmark's own included, in [Fence](https://github.com/fencesandbox/fence), which `fidopt setup` brings:

- **Files:** an app reads the system, the apps' environment and the images it is given; it writes the run's folder, that
  environment and the apps' cache (`~/.cache/fidopt/apps`). All the apps share these two: one may replace a package another
  uses, and `fidopt setup` puts KonfAI's back. Your files, the other runs and the truth beside an image are not there.
- **Network:** Hugging Face, GitHub, PyPI, PyTorch and Google Drive, nothing else.
- **Credentials:** none is passed on. An app of a private repository runs from a folder (`FIDOPT_APPS`).

It needs Linux on x86-64, with `bubblewrap` and `socat` (`sudo apt install bubblewrap socat`). Where a machine keeps programs
from making a sandbox (most containers, some Ubuntu), and on macOS and Windows, a method does not run until you name its
Python yourself, `FIDOPT_APP_PYTHON=<fidopt>/runners/venv/bin/python`: it then has your files and tokens in its reach.
