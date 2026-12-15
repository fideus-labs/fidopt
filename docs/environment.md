# Environment variables

## Where fidopt reads and writes

| Variable | What it names |
|---|---|
| `FIDOPT_DATA` | the built corpus: the test cases, with their truth |
| `FIDOPT_DEV` | the development cases (`fidopt get`, `--dev`), and their rows under `results/` |
| `FIDOPT_TRAIN` | the cases a method may train on (`--train`) |
| `FIDOPT_WORK` | scratch: downloads being prepared, a run's outputs and logs, the evaluation's workspace; the system's temporary folder unless set, often too small for 3D datasets |
| `FIDOPT_RESULTS` | the rows `fidopt run` writes, `results/` of the repository unless set |
| `FIDOPT_MACHINE` | the machine a run's rows are filed under, `results/<machine>/`; the hostname unless set |
| `FIDOPT_DATASETS` | folders holding local copies of corpus folders (a dataset being added or changed), separated like `PATH`; they win over Hugging Face |
| `FIDOPT_METHODS` | folders holding methods' folders (`<name>/method.json`, a method being added), separated like `PATH`; they win over Hugging Face |
| `FIDOPT_ANTS` | an ANTs release folder (`bin/`, `lib/`), for the builds whose start ANTs computes |
| `FIDOPT_APPS` | a folder of apps, run instead of the published app of the same name |
| `FIDOPT_RESULT_IMAGES` | a folder `fidopt run` writes each result's image into, for the site's viewer |
| `FIDOPT_SERVER` | the scoring server's own folder (`fidopt server`) |
| `HF_TOKEN` | a Hugging Face token of a Fideus Labs member: the corpus's repositories, the published scores (`fideus-labs/fidopt-results`, `fidopt-results-restrictive`) and the apps of `fideus-labs/fidopt-*` are private; without it, the boards hold your own rows alone |

## The tools fidopt calls

| Variable | What it names |
|---|---|
| `FIDOPT_APP_RUNNER`, `FIDOPT_APP_PYTHON` | the `konfai-apps` that runs every app and the Python beside it; those of `fidopt/runners/konfai_app/venv` unless set |
| `FIDOPT_KONFAI_PYTHON` | the Python whose KonfAI `fidopt check-app` checks an app with; the same venv's unless set |
| `FIDOPT_PORTABLE_PYTHON` | a Python whose KonfAI has `konfai.portable`, to compile an app's portable program (`fidopt check-app`, `fidopt compare --edge`) |
| `FIDOPT_EDGE_RUNNER` | `konfai-edge-apps`, which `fidopt check-app` runs that program with |
| `FIDOPT_HF_CLIENT_ID` | the Hugging Face OAuth app a reader opens a correction with, read when the site is built (`fidopt site`); without it the site says what to upload by hand |
