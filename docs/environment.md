# Environment variables

## Where fidopt reads and writes

| Variable | What it names |
|---|---|
| `FIDOPT_DATA` | the built corpus: the test cases, with their ground truth |
| `FIDOPT_DEV` | the development cases (`fidopt get`, `--dev`), and their rows under `results/` |
| `FIDOPT_TRAIN` | the cases a method may train on (`--train`) |
| `FIDOPT_WORK` | scratch: downloads being prepared, a run's outputs and logs, the evaluation's workspace; the system's temporary folder unless set, often too small for 3D datasets |
| `FIDOPT_RESULTS` | the rows `fidopt run` writes, `results/` of the current folder unless set; once set, those rows stand alone: `fidopt table` reads no published row beside them, and `fidopt publish` refuses them |
| `FIDOPT_MACHINE` | the machine a run's rows are filed under, `results/<machine>/`; the hostname unless set |
| `FIDOPT_DATASETS` | folders holding local copies of corpus folders (a dataset being added or changed), separated like `PATH`; they win over Hugging Face |
| `FIDOPT_ANTS` | an ANTs release folder (`bin/`, `lib/`), for the builds whose start ANTs computes |
| `FIDOPT_APPS` | a folder of apps (`<App>/app.json`, a method being added or changed), run instead of the published app of the same name |
| `FIDOPT_WARP_SECRET` | the maintainers' secret a test case's known warp is drawn with (`fidopt build`): without it, the test cases of a dataset with a known warp are not built, they come built from Hugging Face |
| `FIDOPT_RESULT_IMAGES` | a folder `fidopt run` writes each result's image into, for the site's viewer |
| `HF_TOKEN` | your Hugging Face token, where an account is needed: `fidopt corrections`, `fidopt publish` |

## The tools fidopt calls

| Variable | What it names |
|---|---|
| `FIDOPT_APP_RUNNER`, `FIDOPT_APP_PYTHON` | the `konfai-apps` that runs every app and the Python beside it; those of `fidopt/runners/konfai_app/venv` unless set |
| `TORCH_INDEX` | the index `fidopt setup` installs torch from: CUDA 13's unless set, `https://download.pytorch.org/whl/cpu` on a machine without a GPU |
| `FIDOPT_HF_CLIENT_ID` | the Hugging Face OAuth app a reader opens a correction with, read when the site is built (`fidopt site`); without it the site says what to upload by hand |
