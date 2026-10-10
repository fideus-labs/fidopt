# FireANTs baseline (the library used alone, as in its tutorial)

`imbench run fireants <dataset>` runs `run.sh FIXED MOVING OUTDIR FIXED_MOD MOVING_MOD [FMASK] [MMASK]`,
which writes `OUTDIR/DVF.nii.gz`: the fixed->moving displacement on the fixed grid, float32, 3 components, mm, ITK/LPS
world axes (a fixed point x maps to x + u(x) in the moving image, what `sitk.DisplacementFieldTransform` expects).

Purpose: the comparison of costs between FireANTs used alone and the FireANTs engine of IMPACT-Reg, on the same torch
(2.12.1+cu130). It is not one of the benchmark's accuracy baselines.

## Files

| file | what |
|---|---|
| `run.sh` | the adapter (bash + embedded Python run with `venv/bin/python`) |
| `setup.sh` | recreates `venv/` from `requirements.txt`, installs the fireants wheel, then runs the self-check (GPU) |
| `requirements.txt` | `pip freeze` of the venv without fireants (torch from the cu130 index) |
| `imbench check <method>` | self-check of the DVF convention on an oblique, anisotropic synthetic case (the same for every method) |
| `imbench check <method> --on <dataset> <case>` | the real scorer under wrong conventions, on one case of the corpus |
| `venv/` | python 3.14, fireants 1.5.0 from PyPI (https://github.com/rohitrango/FireANTs, Apache-2.0, tag `v1.5.0`, commit `f0d53d00143667dab8844dde155cd2d9036f49c8`), torch 2.12.1+cu130, SimpleITK 2.5.6; 5.4 GB |

fireants 1.5.0 pins `simpleitk==2.2.1`, which has no Python 3.14 wheel: the wheel is installed with `--no-deps` and its
other dependencies unpinned. The fused operations (`fireants_fused_ops`, compiled separately) are not installed: the
library falls back to its plain torch implementation, as a `pip install fireants` user gets.

## Method and the one fixed setting

`tutorials/tutorial1_basic_usage.py` of the repository, argument for argument:

| stage | settings (the tutorial's) |
|---|---|
| `AffineRegistration` | scales 4, 2, 1; 200, 100, 50 iterations; Adam, learning rate 3e-3; local cross-correlation, kernel 5 |
| `GreedyRegistration` | scales 4, 2, 1; 200, 100, 25 iterations; Adam, learning rate 0.5; local cross-correlation, kernel 5; compositive update; `smooth_grad_sigma` 1 (`smooth_warp_sigma` at its default 0.5); initialised with the affine |

Intensity: none. Masks and modalities: ignored, the tutorial uses neither. `FIREANTS_DEFORMABLE=syn` runs
`SyNRegistration` with the same arguments instead of `GreedyRegistration` (the plan names SyN, the tutorial runs
greedy: the default follows the tutorial). Device: the GPU when one is visible, else the CPU.

Grids: FireANTs works in physical space, so oblique, anisotropic and different grids are passed as they are.

## Conversion to the benchmark's DVF, and its proof

None by hand: `reg.save_as_ants_transforms()` is the library's own export. It composes the affine and the warp into one
displacement field in physical space on the fixed grid, in the ANTs/ITK convention. The adapter only casts it to float32.

Proof 1, the real scorer (`imbench check fireants --on <dataset> <case> --gpu 0`):

| case | chosen | negated | components reversed | negated + reversed | RAS axes | zero field |
|---|---|---|---|---|---|---|
| HippocampusMR pair_0201_0260 | **0.807** | 0.187 | 0.366 | 0.522 | 0.648 | 0.506 |
| AbdomenCTCT pair_0001_0004 | **0.378** | 0.137 | 0.267 | 0.174 | 0.160 | 0.205 |
| AbdomenMRCT case_0001 | 0.362 | 0.135 | 0.397 | 0.260 | 0.172 | 0.563 |

On the MR/CT case the registration itself fails (below the zero field, see the risks): that row proves nothing either
way; the two same-modality rows and proof 2 fix the convention.

Proof 2, `imbench check fireants`: oblique, axis-permuted direction, spacing (0.7, 1.1, 2.5) mm, moving
shifted by t = (5, -3, 1.5) mm in LPS. Median u = (4.99, -3.00, 1.49) with the moving on the fixed grid and
(4.98, -2.96, 1.51) with the moving on an axis-aligned 1 mm grid: 0.02 and 0.04 mm from t. Wrong readings miss t by
12.0 mm (negated), 5.0 (components reversed), 11.7 (RAS axes), 8.4 (direction ignored), 8.6 (spacing reversed),
2.9 (spacing ignored).

## Validation through the benchmark's scorer (laptop GPU, RTX PRO 5000 24 GB)

| dataset, cases | Dice before -> after | negative Jacobians | SDlogJ | seconds | peak VRAM | peak RAM |
|---|---|---|---|---|---|---|
| HippocampusMR, first 10 | 0.601 -> 0.770 (0.592-0.815) | 0 % | 0.103 | 8.0 | 0.5 GB | 2.7 GB |
| AbdomenCTCT pair_0001_0004 | 0.205 -> 0.379 | 0 % | 0.092 | 20 | 1.9 GB | 3.0 GB |
| AbdomenMRCT case_0001 | 0.563 -> 0.375 | 0 % | 0.115 | 16 | 1.5 GB | 3.0 GB |

These timings were taken while other jobs
ran: not the timings of the comparison.

Published FireANTs numbers (arXiv 2404.01249: Klein brain datasets, EMPIRE10, NLST, Learn2Reg AbdomenMRCT): still to
retrieve from the paper's tables; its runs use per-dataset settings, not the tutorial's.

## What could make the comparison unfair, or fail

1. The tutorial's settings are for a same-modality brain pair. On MR/CT (AbdomenMRCT case_0001) local cross-correlation
   with an affine started from identity makes the alignment worse than no registration (0.375 from 0.563). The library
   has a mutual-information loss (`loss_type="mi"`), which the tutorial does not use.
2. `seconds` includes the Python and torch start-up (several seconds, a large share on small volumes).
3. No fused operations, on either side: IMPACT-Reg runs without them (equal or lower
   Dice with them, no speed-up on 24 pairs), so both sides of the comparison are the plain torch path.
4. Whole-volume optimisation on the GPU, no tiling: the largest volumes may not fit (not measured).
5. Not bitwise reproducible on the GPU (not checked beyond the self-check).

## Environment

`setup.sh` = `python3 -m venv --clear venv` + `pip install -r requirements.txt` + `pip install --no-deps
fireants==1.5.0` + `imbench check <method>` (GPU: take the GPU lock around it). Not yet re-run from scratch.
