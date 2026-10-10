# anatomix + ConvexAdam baseline (the ICLR'25 pipeline of the authors)

`run.sh FIXED MOVING OUTDIR FIXED_MODALITY MOVING_MODALITY [FIXED_MASK] [MOVING_MASK]` writes
`OUTDIR/DVF.nii.gz`, the fixed->moving displacement field on the fixed grid (vector float32, LPS mm, a fixed point
x corresponds to x + u(x) in the moving image). GPU when `CUDA_VISIBLE_DEVICES` shows one, CPU otherwise.

## What it runs

anatomix (Dey et al., ICLR 2025, MIT license) features in ConvexAdam: the paper's registration pipeline, kept in the
repository under `anatomix/registration/registration_backend/convexadam/`. `adapter.py` calls that package's own
`convex_adam()`, the function its command-line script `run_convex_adam_with_network_feats.py` calls, with the
script's defaults. Nothing of the authors' code is modified or re-implemented: the adapter only prepares the two
images, calls `convex_adam()`, and converts the displacement it writes (`disp_*.nii.gz`). (Without a GPU, a runtime
shim neutralizes the backend's hard-coded `.cuda()`; see Environment.)

Note: at this commit the repository's *general-purpose* registration CLI is `anatomix-register.py`, a FireANTs
backend (anatomix-dev-vit + MIND-SSC features, local CC), and its README lists the ConvexAdam tutorial as
"(legacy ICLR'25)". This baseline is the ConvexAdam one. It is neither that FireANTs CLI nor IMPACT-Reg's
FireANTs_Anatomix preset.

## Files

| File | Role |
|---|---|
| `run.sh` | benchmark entry point: sets `HF_HOME=hf_home`, `HF_HUB_OFFLINE=1`, `PYTHONPATH=src`, runs `adapter.py` |
| `adapter.py` | same-grid resampling, even padding, `convex_adam()`, DVF conversion; `adapter.py --selftest` checks the conversion |
| `imbench check anatomix_convexadam --on <dataset> <case>` | convention proof on a real case: the scorer under wrong readings of the field |
| `setup.sh` | rebuilds everything from scratch: clone at the commit, venv from `requirements.txt`, weights, selftest (tested in an empty folder: 2 min with a warm pip cache, bit-identical DVF) |
| `requirements.txt` | pinned (`pip freeze` of the venv) with the cu130 extra index |
| `src/` | `git clone https://github.com/neel-dey/anatomix`, checked out at the commit below, unmodified |
| `venv/`, `hf_home/` | created by `setup.sh` |

## Provenance

- Code: github.com/neel-dey/anatomix, commit `4c86aeeca5e4bf712d9e5775a01fadb37b30c13a` (main, 2026-09-19,
  "Reduce registration vRAM consumption by 3X; Add multi-GPU support (#24)"). Not pip-installed: `src/` is on
  `PYTHONPATH`, which imports the same modules as the README's `pip install -e .`, without writing into the clone.
- Weights: the official `anatomix` checkpoint (the ICLR'25 16-channel, 4-level U-Net, 6M parameters), loaded by the
  pipeline's own `load_from_hf("anatomix")` (`hf_variant='anatomix'`, as in the README's ConvexAdam command and the
  notebook). Hugging Face `neeldey/anatomix`, revision `842cfe93e634ade096cc6a6bb14309a760c2a8cc` (2026-07-20),
  file `anatomix.pth`, sha256 `1365d7b6e44d3d9b8b5e69f1b04dba1d6dd74920ae432aa4e53632f217aad1b9`, byte-identical to
  the repository's `model-weights/anatomix.pth`. `setup.sh` downloads that revision into `hf_home/`, checks the
  sha256 and points `refs/main` at it; `run.sh` runs offline, so a later upload is never picked up.

## Settings: one fixed setting for every dataset

| Parameter | Value | Source |
|---|---|---|
| backbone | `hf_variant='anatomix'` | README ConvexAdam command `--hf_variant anatomix`; notebook; the CLI requires one of `--hf_variant`/`--ckpt_path` |
| `lambda_weight` (diffusion regularization, Adam stage) | 0.75 | CLI default |
| `grid_sp` (convex stage grid) | 2 | CLI default |
| `disp_hw` (discrete search half-width, in `grid_sp` cells) | 1 | CLI default |
| `selected_niter` (Adam iterations) | 80 | CLI default |
| `selected_smooth` | 0 (no post-smoothing) | CLI default |
| `grid_sp_adam` | 2 | CLI default |
| `ic` (inverse consistency, 15 iterations) | on | CLI default (`--no-ic` not given) |
| Adam learning rate | 1 | hard-coded in `convex_adam()` |
| network feature scale | 0.1 | `convex_adam()` default `downscale_feat_scalar`; paper App. B.4.2 |
| MIND-SSC | radius 1, dilation 2 | hard-coded in `merge_features()` |
| sliding window | 128^3, batch 2, overlap 0.8, gaussian, sigma 0.25 | hard-coded in `extract_features()`; paper App. B.4 |
| masks | not used | CLI default (`--use_mask` is an opt-in flag); see Masks |
| CT intensity window | [-450, 450] HU on `ct` images | README/notebook ConvexAdam commands (`--fixed_minclip -450 --fixed_maxclip 450` on the CT); the paper clips every CT it uses to this window (App. B.4.4, B.5) |

These CLI defaults are exactly the notebook's settings for Learn2Reg AbdomenMRCT, which it says were found by grid
search on subject 0001, adding that "the ConvexAdam solver needs its hyperparameters tuned per dataset"; the paper
grid-searched `grid_sp_adam`, `lambda`, `grid_sp` and `disp_hw` per dataset (App. A.2). They are used unchanged here.

### Intensity handling (what the pipeline does, per modality)

- Network input: optional clip, then global min-max to [0, 1] (`extract_features()`/`minmax()`).
  `ct`: clipped to [-450, 450] first. `cbct`, `mr`, `us`, `microscopy`: no clip (the CLI default). CBCT is not
  clipped because it is not HU-calibrated in several datasets (SynthRAD CBCT spans 0..3000).
- MIND-SSC is computed on the raw intensities (no clip, no normalization), as `merge_features()` does.
- 12 MIND-SSC + 16 anatomix channels (x 0.1) are concatenated; both stages compare them by SSD.

### Masks

Ignored, and `run.sh` says so in its log. The script's default registers without masks. The paper's L2RAb protocol
and the README's AbdomenMRCT command do pass `--use_mask` with the challenge ROI masks, but the masks the benchmark
hands over are ground-truth label maps for HippocampusMR, AbdomenCTCT, AMOS_CTCT and OASIS (`fixed_mask =
fixed_labels`): using them would feed the evaluated labels to the registration (the pipeline multiplies the network
features by the masks). Effect on the one case measured: see Validation.

## Geometry and the displacement convention

1. Both images are read with SimpleITK as float32; the moving one is resampled onto the fixed grid with the identity
   transform (linear, outside = the moving image's minimum). Identity resampling keeps physical positions, so the
   field found on the fixed grid stays valid for the original moving image. (No-op when the grids already match.)
2. Arrays are taken in ITK index order (i, j, k), which is also what nibabel returns, padded by one edge voxel at the
   far end of every odd axis (`grid_sp = grid_sp_adam = 2` need even sizes: with odd ones the stride-2 pooling drops
   the last slice and the coarse-to-fine interpolation shifts the field by up to a voxel), and written as NIfTI with
   an identity affine. The pipeline only uses the voxel arrays; geometry stays with the fixed SimpleITK image.
3. `convex_adam()` writes `disp_*.nii.gz`, (I, J, K, 3), components along (i, j, k), in voxels, fixed -> moving
   (the notebook: "the displacement in voxels to the moving voxel it samples from").
4. Conversion (`to_itk_dvf`): `u(x) = R diag(s) d(i, j, k)` with `d = disp * n / (n - 1)` per axis (n = padded size),
   cropped back to the fixed size; R = fixed direction cosines, s = fixed spacing. The factor n / (n - 1) is how
   `convex_adam()` itself applies the field when it warps its moved image and labels
   (`grid_sample(grid1 + disp / (n - 1) * 2, align_corners=False)`); it changes the result by less than 0.2 Dice
   points (table below).

Proof:

- `adapter.py --selftest` (also run by `setup.sh`): on an oblique (rotated), anisotropic (0.7/1.3/2.1 mm), odd-sized
  (21x18x15) grid with a random smooth displacement, SimpleITK resampling with our DVF equals the verbatim
  `convex_adam()` warp to 8.9e-7 (3229 interior voxels). Each deliberately broken conversion fails it (max error 0.20
  to 0.95 vs a 1e-4 tolerance): no n/(n-1) factor, no direction cosines, no spacing, negated field, reversed
  components.
- On real cases (measured once with a script that compared against the authors' own warp; `imbench check
  anatomix_convexadam --on <dataset> <case>` is the scorer-side check here): `convex_adam()` also warps the moving labels itself (`warp_seg=True`), and the
  benchmark's own `resample_like()` + `dice()` score our DVF and wrong variants of it. Only the chosen conversion
  reproduces the authors' warped labels voxel for voxel on both cases:

| DVF variant | HippocampusMR pair_0201_0260 Dice | same label as authors' warp (foreground) | AbdomenMRCT case_0001 Dice | same label as authors' warp (foreground) |
|---|---|---|---|---|
| before registration | 0.5063 | | 0.5629 | |
| **chosen (`to_itk_dvf`)** | **0.8179** | **100.0000 %** | **0.8718** | **100.0000 %** |
| negated | 0.2055 | 12.5 % | 0.3573 | 32.2 % |
| components reversed (k, j, i) | 0.6145 | 52.5 % | 0.5907 | 47.9 % |
| no direction cosines | 0.6468 | 57.6 % | 0.4095 | 39.9 % |
| no spacing (voxels taken as mm) | 0.8179 (1 mm grid) | 100 % | 0.7203 | 67.8 % |
| spatial axes transposed | 0.7614 | 78.6 % | (grid not cubic) | |
| raw `disp`, no n/(n-1) | 0.8167 | 98.2 % | 0.8714 | 99.4 % |

Both grids have direction diag(-1, -1, 1), so the direction handling is exercised; AbdomenMRCT (2 mm) exercises the
spacing. The authors' own Dice print for these warps is 0.81794 (HippocampusMR, identical to the benchmark's) and
0.65386 on AbdomenMRCT, where scikit-learn's macro F1 also counts label 4, absent from the moving CT labels
(0.8718 x 3/4).

Check: `imbench check anatomix_convexadam --on HippocampusMR <case> --gpu 0`.

## Validation through the benchmark's scorer (CPU, nice 19, 4 threads)

`imbench run anatomix_convexadam <dataset> --gpu cpu`:

| Dataset, case | dice_avant | dice_apres | sim_avant | sim_apres | jacobiens_negatifs | plis_corps | seconds (CPU) | ram_mo |
|---|---|---|---|---|---|---|---|---|
| HippocampusMR pair_0201_0260 (64^3, 1 mm) | 0.5063 | 0.8179 | -0.0645 (NCC) | 0.4690 | 0.056 % | 0 | 13.5 | 2635 |
| AbdomenMRCT case_0001 (192x160x192, 2 mm; CT->MR) | 0.5629 | 0.8718 | 0.2597 (MI) | 0.8237 | 1.67 % | 0.26 % | 486 | 5889 |

The HippocampusMR row was re-run with the final adapter (same numbers; the scorer, updated meanwhile, now also gives
hd95_apres 1.41 mm and sdlogj 0.074).

AbdomenMRCT case_0001 is Learn2Reg subject 0001 (checked against the challenge zip), the subject the default
hyperparameters were tuned on; the authors report 0.876 on it (MR->CT, masked). Their 8-pair result is mean 0.756,
median 0.854 (README, notebook). Sensitivity of this case to the two judgment calls:

| AbdomenMRCT case_0001 | dice_apres | jacobiens_negatifs |
|---|---|---|
| **as delivered: CT window, no masks** | **0.8718** | **1.67 %** |
| no CT window (the bare CLI default) | 0.8555 | 1.46 % |
| CT window + masks (the paper's L2RAb protocol, `--use_mask` with the challenge ROI masks) | 0.8800 | 0.43 % |

Runs are deterministic on the CPU (two runs gave the same 0.8718197). The CPU
timings above come from a machine under heavy load from other jobs (load average about 45 on 24 cores) and
say nothing about GPU cost.

## Environment

- System Python 3.14.4, `python3 -m venv`; everything the ConvexAdam path needs has cp314 wheels, so no uv/older
  Python was needed.
- Key pins: torch 2.13.0+cu130 (the README's torch pin, CUDA 13 build), monai 1.6.1, numpy 2.5.3, nibabel 5.4.2,
  scipy 1.18.1, scikit-learn 1.9.1, huggingface_hub 2.0.0, SimpleITK 2.5.6 (the adapter's I/O). Installed as in the
  notebook's minimal list (numpy nibabel monai scikit-learn scipy huggingface_hub) plus SimpleITK; torchvision,
  matplotlib and the FireANTs extras are not used by this path and not installed.
- scipy: the backend imports `scipy.ndimage.filters`, deprecated and due to disappear in SciPy 2.0; the pin keeps it.
- CPU fallback (only when no GPU is visible): the backend hard-codes `.cuda()`/`torch.cuda.synchronize()` and two
  `.half()` tensors (the discrete displacement mesh and the inverse-consistency scale); `adapter.py` makes the first
  two no-ops and keeps the half tensors float32, because PyTorch's CPU `avg_pool3d` has no half kernel. With a GPU
  the authors' code runs untouched (half precision included), so GPU and CPU results can differ slightly.
- If `CUDA_VISIBLE_DEVICES` names a GPU that torch cannot use (e.g. a driver too old for the cu130 wheels), the
  adapter exits with an error instead of silently timing a CPU run. The log starts with the device used.

## What could make the comparison unfair or fail

1. **Hyperparameters from one AbdomenMRCT subject.** The authors tune ConvexAdam per dataset; here their L2RAb
   optimum is used everywhere. The discrete stage only searches +-2 voxels (`disp_hw` 1 x `grid_sp` 2), there is no
   pyramid and no affine stage, only 80 Adam steps at half resolution: the pipeline assumes affinely pre-aligned pairs
   (as in Learn2Reg). Large motions (4DCT inhale/exhale, unaligned inter-subject pairs, CBCT set-up shifts) are likely
   out of reach, which says more about the default setting than about the features.
2. **Voxel space, no isotropic resampling.** Search range, regularization and MIND neighbourhoods are in voxels, so on
   1x1x3 mm SynthRAD grids the search is +-6 mm through-plane and +-2 mm in-plane; the network sees anisotropic
   voxels as they are (its FireANTs CLI has `--isotropic-features`, this path does not).
3. **Memory: everything at native resolution on the GPU, no tiling or chunking.** The notebook quotes about 4 GB for
   192x160x192 (5.9 M voxels), i.e. roughly 0.7 KB per fixed voxel (28 feature channels for both images, MIND
   intermediates, sliding-window buffers). Estimated on a 24 GB RTX 3090: AMOS_CTCT (768x768x90, 53 M voxels),
   EMPIRE10 (418x368x323, 50 M), LungDIRQA (420x312x537, 70 M) and POPI (512x512x161, 42 M) should run out of
   memory; ThoraxCBCT (390x280x300, 33 M) is borderline; SynthRAD MRCT (up to 28 M) and Lung250M (19 M) should fit.
   These are extrapolations, not measurements (no GPU was used). A CUDA OOM ends as an error row; there is no CPU
   fallback and no downsampling.
4. **2D and multi-channel images are not supported** (3D scalar volumes only, as the network): COMULISSHGBF
   (834x834x1, RGB moving) and COMULIS3DCLEM (2-channel moving) exit at once with a clear message.
5. **The CT window assumes HU.** LungCT_L2R and LungDIRQA are declared `ct` but are not in HU (air ~ 0, soft tissue
   ~ 1000): there the window keeps air and lung and flattens everything denser (with a 1024 offset it acts as
   [-1474, -574] HU).
   Any HU-based handling (uniGradICON's clamp too) has the same problem on these two datasets. On lung CT in HU,
   [-450, 450] flattens the parenchyma but keeps the vessels; the MIND channels see the raw intensities.
6. **No masks.** More folding, mostly outside the body, than with the paper's masked protocol (AbdomenMRCT
   case_0001: 1.67 % negative Jacobians overall and 0.26 % inside the body, against 0.43 % with masks; the paper
   reports 0.22 % on L2RAb) and 0.8 Dice points less on that case.
7. **Timing.** `seconds` covers Python start-up, model loading (per case) and NIfTI I/O, including the gzipped
   displacement and moved image `convex_adam()` always writes (about 8 s of gzip per 6 M-voxel case here, scaling
   with the volume). GPU runs use cuDNN / `grid_sample` atomics, so they are not bit-reproducible. The cu130 wheels
   need an NVIDIA driver >= 580 on the rented machine (sm_86 is supported).
8. Direction: the benchmark registers CT->MR on AbdomenMRCT (the paper MR->CT); the pipeline is the same, the CT
   window follows the CT image.

## Out of GPU memory

On the largest pairs (AMOS, ThoraxCBCT, POPI, RESECT, some SynthRAD 2025 MR/CT) the pipeline needs more than 24 GB of
GPU memory. The adapter then runs the same pipeline again on the CPU, through the shim described above: the
algorithm and its settings do not change, only the device (and the two `.half()` tensors stay float32), so these
cases take longer and their time is a CPU time. Before 2026-10-09 such a case was a failure, scored as no
registration.
