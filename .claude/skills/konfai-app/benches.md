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
  3080) on the corpus's largest case, at the batch KonfAI picks. Fine-tuning on a larger card: cap the process at
  9.69 GiB (`torch.cuda.set_per_process_memory_fraction` in a `sitecustomize.py`, which leaves out the CUDA context:
  read the run's peak in `nvidia-smi` too); a config whose patch axes are all
  fixed exits 75 on an out-of-memory, `--batch-size` is the user's way, and REPORT.md says which batch fits.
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

## Memory that does not grow with the case

Peak RAM and VRAM on the largest case, then on it grown twice: under 10 GB, and the same peak (within 10 % or
0.5 GiB) on both, or on it grown twice and four times when the plan names no stage that holds the case (step 4). RAM
is measure.py's `cgroup_peak_gib`, the scope's exact peak, page cache included (`null` outside a cgroup v2 scope of its
own); its sums (`rss_sum_gib`, `anon_sum_gib`, `file_sum_gib`) are polled every 0.25 s, lower bounds that tell a
mapped input apart. VRAM is `vram_gib`, polled too. Scripts beside this file, from the repository's root:
`M=.claude/skills/konfai-app/memcheck`.

1. **Grow it**: `python $M/grow.py CASE grown.nii.gz s` writes the case and its mirror end to end along the axis KonfAI
   sweeps (after `Canonical`, the body's long axis), same spacing, origin and direction; `pads` adds air instead, for an app
   that crops to an organ (a mirror doubles the organ). Grow a mask with its image.
2. **Run both on a 10 GB card**: `python $M/measure.py RUN.json -- konfai-apps infer APP -i CASE -o out --tmp-dir tmp --gpu 0`,
   in a scope (`systemd-run --user --scope -p MemoryMax=48G -p MemorySwapMax=0`). On a larger card, as KonfAI sizes
   its batch and patches from the free memory: `PYTHONPATH=$M/sim10g:$PYTHONPATH` (NVML and torch report a 10240 MiB
   card), `CUDA_DEVICE_ORDER=PCI_BUS_ID` (so that `--gpu 0` and NVML's index name the same card on a host with several) and
   `PYTORCH_CUDA_ALLOC_CONF=per_process_memory_fraction:<9.69 GiB over the card>`.
3. **Read it**: the RAM each added voxel costs. A stage that holds the case names itself in the log ("materialized
   whole", "read whole once", "takes the whole-volume path"). When the pair grows, run it again with
   `KONFAI_STREAM_WORTH_THRESHOLD=0`: flat then, it is KonfAI's choice to accumulate a small case whole; still
   growing, a stage holds the case. For a cascade, run the app it `needs` alone on the same pair.
4. **Grown four times** before naming a stage: KonfAI sizes its batch and its reads to the memory it is given, so a
   peak can rise from one size to two and stop there (total_6mm: 3.6, 4.9, 4.9 GiB of RAM at 1, 2 and 4 times, its
   VRAM rising only with the batch up to the card). A peak that stops is bounded when the plan (`Plan.json`: every
   stage's locality, an undeclared one as whole) names no stage that holds the case: such a stage can sit under a
   larger peak until the case outgrows it (the whole-case replay of a handed `Crop` under TotalSegmentator's window).

Bounded along the slices is not yet bounded: the streamed window holds whole planes (TotalSegmentator, CTFM_WholeBody:
over 10 GB of RAM at a 512 x 512 plane); grow the plane once too.

## KonfAI Edge on the web

A browser runs the Burn backend: each model's ONNX is imported by burn-onnx when the runtime is built, then cubecl's
kernels run it on WebGPU in wasm32. `--backend burn-wgpu` runs the same import and kernels on the native GPU: the
bench of every app; one browser run proves the wasm path.

1. **Build a runner** with the app's models baked, in a worktree and a target directory of your own: compile the
   programs (`fidopt.compare.compile_edge`, byte for byte what `compare --edge` compiles), stage them
   (`konfai-edge/scripts/engine_dir.py stage <prediction.json> <App> --models konfai-edge/models --out staged`: each
   model as `<App>_<stem>.onnx`, so several apps share a build), `cargo build --config forks.toml --release --features
   apps,burn-wgpu,<the readers' feature> --bin konfai-edge-apps --bin konfai-edge-program` (8 min the first time, 2-3
   after; `cargo check` triages in a minute). The weights are safetensors and travel in the compiled program: nothing
   goes beside the binaries.
2. **Bench it**: `compare --edge edge-burn.sh --backend burn-wgpu` (the wrapper stages the compiled program as the
   build named its models); again with `--backend "burn-wgpu --precision float32"` when the
   runner says its models run in F16 (Chrome grants no `shader-f16` here: a browser runs float32).
3. **No 64-bit tensor**: `grep -c 'DType::I64\|DType::F64' target/release/build/konfai-edge-*/out/models/<App>_*.rs`
   is 0. WGSL has neither, and Vulkan passes them: MONAI_BraTS's channel index and ANTs_Denoise's float64 run natively
   and fail in Chrome.
4. **The page's memory**: `konfai-edge-program --program prediction.json --root <root> --plan --capabilities page.json`
   on the app's largest case (a 4 GiB address space, a 3 GiB budget), the root holding `Dataset/P000/Volume_0.nii.gz`.
5. **One browser run**: the runtime's demo harness (`konfai-edge/demo`: `./build.sh`, `npm ci`, `npm run build`), then
   `xvfb-run -a node tests/browser.mjs runs.json out` with `"gpu": "hardware"`, the map held to the port's
   (`browser_vs.py`). Chrome's software adapter is too slow to finish a case.

## Reading the results

- Few voxels apart, on boundaries, large structures > 0.98: faithful.
- Over the limit but on boundaries: usually a missing piece; attribute it with recipe (c). Thin structures move with
  any input change: measure the reference's sensitivity.
- Apart inside structures: a stage differs; find it (A.8).
- Float 1e-4 apart, Edge closer than the port: `full_precision_outputs` missing.
- Streamed vs whole apart: KonfAI bug, report it. Edge apart: `DIVERGENCES.md`, else an Edge bug.
- An Edge refusal names the first blocker only: export the network alone to see the rest.
- Timings on a contended CPU vary 2-3×: peak RAM is the reliable number.
- Two runs of one port on a shared GPU, in two processes, can be 1e-5 apart (CTFM 6e-5): run the A/B back to back
  before blaming a change.
- A port running TF32 on the GPU moves boundaries: hold Edge to the port on the CPU (CTFM: 1360 voxels against the
  GPU port, 2 against the CPU one).

Not yet in the benches: `--reference-variant`, a sensitivity jitter, "one window, nothing to stream", "the network
exports alone", per-run memory caps, a final verdict line after `--reference-only` (it says "kept" and exits 0 when every run failed: read `error` in the
JSON), the head of a candidate's error.
