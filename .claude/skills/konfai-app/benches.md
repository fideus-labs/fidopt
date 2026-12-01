# The benches

Both take the app from `FIDOPT_APPS` (nothing published) and run on this machine, in a work folder of your own with
`TMPDIR` and the caches in it: `--gpu cpu` unless the GPU is idle and the run would take hours (the default is the CPU
only when `CUDA_VISIBLE_DEVICES` is empty). Environment: `FIDOPT_KONFAI_PYTHON` (branch KonfAI first on PYTHONPATH when a
port needs it), `FIDOPT_PORTABLE_PYTHON` (the konfai_app venv's python), `FIDOPT_EDGE_RUNNER` (`konfai-edge-apps`, KonfAI Edge's runner),
`FIDOPT_EDGE_ARGS="--backend ort"`, `ORT_DYLIB_PATH`, `FIDOPT_KONFAI_APPS`, `KONFAI_APPS_INSTALL_REQUIREMENTS=0`,
`FIDOPT_EDGE_MEMORY_BUDGET=8G`. On PYTHONPATH (`uv pip install --target`): `jsonschema` for check-app's config lines,
`onnx onnxscript` for the compiler; the konfai_app venv has none of them. `konfai-edge-apps` builds with the `apps` and `predict` features. With `HF_HOME` moved, set `HF_TOKEN`: results
and apps are private. An app is named `konfai_segmentation@<App>` or `konfai_synthesis@<App>`, a variant
`<method>@<variant>`.

## References

- Too big for the disk: layer the venv. `python -m venv --without-pip` at
  `$HOME/.cache/baselines-konfai/<name>-<version>/venv`, a `.pth` to the konfai_app venv's site-packages, the
  authors' package `pip install --no-deps --target`, then the dependencies their imports still miss (diff their
  `environment.txt` against `pip freeze`; nnU-Net's trainer discovery imports matplotlib, seaborn, sklearn, pandas,
  monai), `touch venv/.ready`. REPORT.md says which versions ran.
- One reference at a time: `compare --reference-only --keep`, delete its environment, next.
- A wrapped app imports `konfai.network.external` (#274), only on `~/Documents/KonfAI-external`: run `--reference-only
  --keep` with that branch first on PYTHONPATH, then the port with its own and `--reference-from`.
- A wrapped app may refuse the CPU (MedicalSAM3: `device < 0: raise`): its reference waits for an idle GPU, and a CPU
  candidate is held to a GPU run.
- A wrapped app with `pinned_environment` under `--tmp-dir` builds a new 7 GB venv per run (its hash holds the run's
  path): run its `run.py` in an existing venv and write `DIR/<case>/reference.npz` (`values=`) for `--reference-from`.
- MONAI on CPU: override `{"checkpointloader#map_location": "@device", "dataloader#num_workers": 0}`. Scripts calling
  nnU-Net need an `if __name__ == "__main__"` guard.
- Never put a port's extra site on PYTHONPATH for a reference run (it leaks into the pinned environment).
- Memory: no 6G cap on references (TotalSegmentator 10-30 GB). A port's cap needs `MemorySwapMax=0` too, or it
  swaps. On the CPU: `--no-fine-tune` for any large network or volume, `--timeout` of 4 h for 0.5-0.75 mm volumes;
  the fine-tune line is then still to prove, on a GPU. "Under 10 GB" is measured on a 10 GB GPU (`ssh gpu`, an RTX
  3080) on the corpus's largest case, at the batch KonfAI picks.
- A monkeypatch never reaches nnU-Net's workers (Python 3.14 forkserver): patch through `sitecustomize.py`
  (`.konfai-app-pilot/tssub/work/varsite/`).
- Disk: `--tmp-dir` copies the app with weights; KonfAI decompresses into `$HOME/.cache/konfai/decompressed/`. The
  campaign may rebuild a shared venv mid-run: copy what you need.
- Recipe (c) for nnU-Net: the plans' `resampling_fn_data_kwargs.order` and a patched
  `compute_steps_for_sliding_window` (`.konfai-app-pilot/nnsyn/work/refvar.sh`); TotalSegmentator without its crop
  (`.konfai-app-pilot/nnunet/work/ts_variant.py`). Their outputs go to `--reference-from`.

## `fidopt compare REFERENCE CANDIDATE --on DATASET [CASE ...]`

| level | runs | held to | limit |
|---|---|---|---|
| port | candidate (`--candidate-args "--tta 3"`) | reference (`--repeat`: twice its spread if larger) | seg: 0.1 % voxels apart, structures > 1000 voxels at Dice 0.98; synthesis: relative L2 1e-3; registration: p99 0.1 mm |
| `--streaming` | candidate streamed, then whole | each other | same |
| `--edge RUNNER` | compiled program | candidate | same; a refusal names stages outside `OP_MAP` |

`--edge` with `--candidate-args "--set ..."` fails, the runner refuses the setting: bench Edge from a copy of the app
with the setting in its Prediction.yml. Edge is held to the port: against the authors, compute it from the kept maps.

Options go after the cases (`--on DS CASE --streaming`). `--keep DIR`, `--reference-from DIR`, `--reference-only`, `--instances` (match instances by overlap). Two
empty maps are n/a.

## `fidopt check-app CANDIDATE --on DATASET CASE`

Every feature once: app.json, configs, weights, infer, eval (one finite score), uncertainty, `--ensemble 1`, `--tta`,
show, fine-tune one epoch, Edge compile and run. `--out` is written after every line; logs in `<out>-logs/`. A killed
command says "killed (memory)".

## Reading the results

- Few voxels apart, on boundaries, large structures > 0.98: faithful.
- Over the limit but on boundaries: usually a missing piece; attribute it with recipe (c). Thin structures move with
  any input change: measure the reference's sensitivity.
- Apart inside structures: a stage differs; find it (A.8).
- Float 1e-4 apart, Edge closer than the port: `full_precision_outputs` missing.
- Streamed vs whole apart: KonfAI bug, report it. Edge apart: `DIVERGENCES.md`, else an Edge bug.
- An Edge refusal names the first blocker only: export the network alone to see the rest.
- Timings on a contended CPU vary 2-3×: peak RAM is the reliable number.

Not yet in the benches: `--reference-variant`, a sensitivity jitter, "one window, nothing to stream", "the network
exports alone", per-run memory caps, a final verdict line after `--reference-only` (it says "kept" and exits 0 when every run failed: read `error` in the
JSON), the head of a candidate's error.
