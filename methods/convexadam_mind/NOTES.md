# ConvexAdam-MIND baseline (the authors' code)

`imbench run convexadam_mind <dataset>` runs `run.sh FIXED MOVING OUTDIR FIXED_MOD MOVING_MOD [FMASK] [MMASK]`,
which writes `OUTDIR/DVF.nii.gz`: the fixed->moving displacement on the fixed grid, float32, 3 components, mm, ITK/LPS
world axes (a fixed point x maps to x + u(x) in the moving image, what `sitk.DisplacementFieldTransform` expects).

## Files

| file | what |
|---|---|
| `run.sh` | the adapter (bash + embedded Python run with `venv/bin/python`) |
| `imbench check convexadam_mind` | self-check of the voxel -> world conversion on an oblique, anisotropic synthetic case |
| `setup.sh` | recreates `src/` (clone at the pinned commit) and `venv/` from scratch, then runs the self-check |
| `requirements.txt` | full `pip freeze` of the venv (torch from the cu130 index) |
| `src/` | https://github.com/multimodallearning/convexAdam (Apache-2.0), commit `b229e52e44b114e2040a503334c92269750c16b2` (main, 2025-11-17); the MIND code last changed in `a7100db` (2024-12-19). Imported from `src/src` via `sys.path`, not pip-installed. |
| `venv/` | python 3.14.4 (system `python3 -m venv`), torch 2.14.0+cu130; no uv needed |

## Method and the one fixed setting

`run.sh` calls `convexAdam.convex_adam_MIND.convex_adam_pt(fixed, moving)` with every argument left at its default: the
same defaults as the repo CLI (`python src/convexAdam/convex_adam_MIND.py -f -m`, argparse lines 255-266) and the PyPI
package. Pipeline: MIND-SSC features -> SSD cost volume on a coarse grid -> coupled convex optimisation, forward and
backward, made inverse consistent -> Adam instance optimisation with diffusion regularisation and B-spline-like
smoothing. No per-dataset tuning.

| parameter | value | source (`src/src/convexAdam/…`) |
|---|---|---|
| `mind_r`, `mind_d` (MIND-SSC radius, dilation) | 1, 2 voxels, both stages | `convex_adam_MIND.py:67-68` |
| `grid_sp` (grid of the convex stage) | 6 voxels | `:70` |
| `disp_hw` (discrete search half-width) | 4 coarse voxels -> 9^3 = 729 labels, capture range +-24 voxels | `:71` |
| `ic` (inverse consistency) | True, 15 iterations | `:75`, `:139` |
| coupled-convex coupling weights | 0.003, 0.01, 0.03, 0.1, 0.3, 1 | `convex_adam_utils.py:98` |
| cost-volume box filter | 2 x avg_pool 3^3 | `convex_adam_utils.py:85` |
| `lambda_weight` (diffusion weight, Adam) | 1.25 | `:69` |
| `grid_sp_adam` | 2 voxels | `:74` |
| `selected_niter` (Adam iterations), lr | 80, lr = 1 | `:72`, `:158` |
| B-spline-like smoothing of the Adam grid | 3 x avg_pool 3^3 | `:166` |
| similarity | SSD of the 12 MIND channels (x12 in Adam) | `:124`, `:176` |
| `selected_smooth` (final smoothing) | 0 (none) | `:73` |
| `use_mask` | False | `:76` |
| `dtype` | float16 on GPU (default); the code itself switches to float32 on CPU | `:79`, `:89-91` |
| device | cuda if visible, else cpu (default argument) | `:81` |

Intensity: none. The official MIND pipeline feeds raw intensities (`nib.load().get_fdata()`, cast to float32) to
MIND-SSC, which normalises itself by its local variance; there is no clipping or rescaling in `convex_adam()` or the L2R
MIND scripts. The adapter does the same (SimpleITK read, float32). Modalities are ignored.

Masks: ignored, because the default is `use_mask=False`. (With `use_mask=True` the code fills the image outside the mask
by nearest-neighbour extrapolation before MIND; the 2021 Lung CT script and the self-configuring runs use that.)

Grids: when the moving grid differs from the fixed one (size, spacing, origin or direction), the moving is resampled
onto the fixed grid with the repo's own `convex_adam_utils.resample_moving_to_fixed` (identity transform, linear,
0 outside). Identity resampling keeps physical positions, so the field stays valid for the original moving image.

Array order: the images are handed over in ITK index order (i, j, k), i.e. exactly the array `nibabel.get_fdata()` gives
the repo CLI and the L2R scripts for a NIfTI file (checked equal on a HippocampusMR case). This matters because the
method is not exactly symmetric under axis permutations (floored coarse grid, slice loop), so the L2R setup is
reproduced as is. SimpleITK instead of nibabel only adds .mha support and oblique directions.

Guards (fail with a clear message instead of a silent garbage field): 3D scalar images only, >= 12 voxels per fixed
axis (grid_sp = 6 needs at least 2 coarse cells), finite output.

## Conversion to the benchmark's DVF, and its proof

ConvexAdam returns `disp[i, j, k, c]`, float64: the displacement along array axis c in voxels, fixed -> moving (the
moving is sampled at x + u: the Adam loss samples the moving features at `grid0 + disp`, the repo's `apply_convex`
warps with `map_coordinates(moving, identity + disp)`, and the repo test `test_convex_adam_translation` expects u = -10
for a moving shifted by -10). With the arrays in (i, j, k) order:

    u_LPS(p) = Direction @ diag(spacing) @ disp(p)          (run.sh: disp @ (Direction @ diag(spacing)).T)

written as a vector image in (k, j, i, 3) array order with `CopyInformation(fixed)`. For a fixed voxel p at
x = O + D S p, x + u = O + D S (p + disp): the physical position of the matched moving voxel.

Proof 1, the real scorer. The field of each validation case was re-scored with the scorer's own warp (nearest neighbour)
and Dice, under wrong conventions (`imbench check convexadam_mind --on <dataset> <case>`):

| case | chosen | negated | components reversed (z,y,x) | negated + reversed | direction ignored | zero field |
|---|---|---|---|---|---|---|
| HippocampusMR pair_0201_0260 | **0.831** | 0.205 | 0.373 | 0.531 | 0.640 | 0.506 |
| AbdomenCTCT pair_0001_0004 | **0.428** | 0.132 | 0.204 | 0.190 | 0.129 | 0.205 |
| AbdomenMRCT case_0001 | **0.756** | 0.411 | 0.601 | 0.465 | 0.390 | 0.563 |

Only the chosen convention improves on the zero field. These datasets all have direction diag(-1,-1,1), isotropic
spacing and equal grids, so they cannot catch a transposed direction or a spacing-order error; proof 2 does.

Proof 2, `imbench check convexadam_mind`: a smooth random volume with an oblique, axis-permuted direction (30 deg rotation about
(1,2,3) times a cyclic permutation), spacing (0.7, 1.1, 2.5) mm and an arbitrary origin; the moving is the same volume
shifted by t = (5, -3, 1.5) mm in LPS. Median u over the central region: (4.83, -3.21, 1.35) with the moving on the
fixed grid, (4.81, -3.15, 1.36) with the moving on an axis-aligned 1 mm grid (the resampling path): 0.28-0.31 mm from t
(5 % of |t|, of the order of the implementation's (n-1)/n underestimate, 0.23 mm expected here, see risks). The same
field read with a wrong convention misses t by 12.0 (negated), 4.9 (components reversed), 8.4 (direction ignored),
8.1 (spacing reversed) and 2.8 mm (spacing ignored). The check exits non-zero if the chosen error exceeds 1 mm or any
wrong reading comes within 2.5 mm.

## Validation through the benchmark's scorer (CPU, float32, 4 threads, nice 19, a GPU timing job running meanwhile)

| dataset, case | dice_avant -> dice_apres | sim_avant -> sim_apres | jacobiens_negatifs / plis_corps | seconds | peak RAM |
|---|---|---|---|---|---|
| HippocampusMR pair_0201_0260 (64^3, 1 mm) | 0.506 -> 0.831 | NCC -0.064 -> 0.540 | 0.048 % / 0.007 % | 4.9 | 1.2 GB |
| AbdomenCTCT pair_0001_0004 (192x160x256, 2 mm; all cases have this size) | 0.205 -> 0.428 | NCC 0.166 -> 0.166 | 0.85 % / 0.11 % | 71 | 3.0 GB |
| AbdomenMRCT case_0001 (192x160x192, 2 mm) | 0.563 -> 0.756 | MI 0.260 -> 0.776 | 2.7 % / 0.22 % | 54 | 2.5 GB |

HippocampusMR, first 10 cases (`--cases 10`): Dice 0.601 -> 0.740 on average (per case 0.585-0.831), negative
Jacobians 0.05 % (at most 0.2 %), 7.3 s per case. The first case above is the best of the ten.

The CPU run is deterministic: a direct run of `run.sh`
reproduced each bench Dice to 4 decimals.

Published ConvexAdam numbers, and whether they are comparable (most Dice numbers in the papers use nnU-Net features):

- AbdomenCTCT: ConvexAdam without labels (MIND) 45 % Dice on 8 test labels vs 69 % with nnU-Net features trained on
  13 labels (Hering et al., Learn2Reg, IEEE TMI 2023, arXiv 2112.04489, Sec. V-B); ConvexAdam "80 iterations" 50.2 %
  from 30.9 % on the same abdomen CT, 13 organs, 42 test pairs (VoxelOpt, MICCAI 2025, arXiv 2506.19975, Table 1).
  0.43 from 0.20 on one pair: in range.
- AbdomenMRCT: ConvexAdam with MIND won L2R 2021 Task 1, Dice 0.75 from 0.33 on the test set, with task-tuned settings
  and a TPS step (Siebert et al., arXiv 2112.03053; Hering et al. Table VI). 0.756 from 0.563 on one case: in range.
  (TMI 2025 reports 85 with nnU-Net features trained on AMOS: not comparable.)
- HippocampusMR: the published ConvexAdam numbers (L2R 2020 0.84 from 0.55; TMI 2025 85) use nnU-Net features, so
  there is no published MIND-only number; the unsupervised MIND-based L2R 2020 entries reached 0.72-0.78 (corrField,
  NiftyReg with MIND, PDD-Net). 0.740 over 10 pairs sits in that range.

## Task-specific settings the authors documented (not used; the adapter runs the defaults everywhere)

Repository scripts (Learn2Reg 2021 submissions):

- Abdomen MR-CT 2021 (`l2r_2021_convexAdam_task1_docker.py`): MIND r1 d2, grid_sp 4, disp_hw 8 (64 mm capture range),
  IC, Adam grid 3, lambda 0.6, 40 iterations, then a thin-plate-spline fit on 4096 points of the fixed mask and
  3 x avg_pool 3 smoothing.
- Lung CT 2021 (`..._task2_docker.py`): MIND r1 d2 on mask-filled images, grid_sp 4, disp_hw 6, IC, Adam grid 2,
  lambda 0.65, 50 iterations, 3 x avg_pool 3 smoothing.
- OASIS 2021 (`..._task3_docker.py`): nnU-Net features, not MIND; grid_sp 2, disp_hw 3, lambda 1.25, 100 iterations.
- CuRIOUS 2020 (`l2r_2020_convexAdam_CuRIOUS.py`): MIND r3 d3, grid_sp 6, disp_hw 6.

Self-configuring ConvexAdam (Siebert et al., IEEE TMI 44(2):738-748, 2025, doi 10.1109/TMI.2024.3462248, open access
CC BY; code in `self_configuring/`): a random search per task over disp_hw {2..7}, grid_sp {2..5}, convex MIND r, d
{1,2,3}, Adam MIND r, d {1,2}, adam_grid_sp {1..4}, gauss sigma, lambda {0.4..1.6}, iterations {60..120},
post-smoothing {0..3}, ranked on validation data. Table I, selected settings:

| task (features) | disp_hw | grid_sp | convex MIND r/d | Adam MIND r/d | adam_grid_sp | sigma | lambda | iters | smooth |
|---|---|---|---|---|---|---|---|---|---|
| CuRIOUS (MIND) | not printed | 5 | 2/3 | 2/2 | 3 | 2.2 | 1.0 | 60 | 1 |
| LungCT (MIND) | not printed | 3 | 3/2 | 1/2 | 2 | 2.5 | 0.6 | 60 | 3 |
| NLST (MIND) | not printed | 4 | 2/2 | 1/2 | 2 | 1.3 | 1.2 | 60 | 3 |
| HippocampusMR (nnU-Net) | 3 | 2 | - | - | 2 | 1.3 | 1.6 | 60 | 0 |
| AbdomenCTCT (nnU-Net) | 4 | 4 | - | - | 3 | 1.0 | 0.6 | 80 | 0 |
| AbdomenMRCT (nnU-Net) | 6 | 5 | - | - | 3 | 1.0 | 1.6 | 60 | 0 |
| OASIS (nnU-Net) | 2 | 2 | - | - | 2 | 1.3 | 1.6 | 60 | 1 |

Fig. 3 gives the best single MIND convex setting over tasks: mind_r 2, mind_d 2, grid_sp 5, disp_hw 5; the discussion
recommends disp_hw x grid_sp >= 20 voxels and MIND r = d = 3 for the convex step. Nothing is documented for ThoraxCBCT.

## Environment

`setup.sh` = clone + `git checkout b229e52…` + `python3 -m venv --clear venv` + `pip install -r requirements.txt`.
Main pins: torch 2.14.0+cu130, triton 3.8.0, nvidia-cudnn-cu13 9.24.0.43, nvidia-cublas
13.1.1.3, numpy 2.5.3, scipy 1.18.1, SimpleITK 2.5.6, nibabel 5.4.2 (full list in requirements.txt). Python 3.14 works
with all of them. scikit-learn is in the package's `install_requires` but never imported, so it is not installed.
`setup.sh` was tested from scratch in a temporary folder: fresh clone at the commit, `pip freeze` identical to
requirements.txt, self-check OK, 94 s with a warm pip cache (the venv is 5.8 GB).

## What could make the comparison unfair, or fail

1. One default setting everywhere, against published ConvexAdam numbers that come from per-task self-configuration and,
   for inter-patient tasks, nnU-Net features. Expect the MIND default to sit well below the leaderboard ConvexAdam there
   (AbdomenCTCT 45-50 % vs 69-80 %).
2. Everything is in voxels: capture range +-24 voxels, MIND radius 1 / dilation 2 voxels, isotropic pooling and
   regularisation. On anisotropic data (SynthRAD 1x1x2.5-3 mm, AMOS 0.57x0.57x5 mm, POPI 1.17x1.17x2 mm, LungCT_L2R
   1.75x1.25x1.75 mm) search and smoothing are anisotropic in mm; on fine grids (ReMIND2Reg 0.5 mm, EMPIRE10 and
   LungDIRQA ~0.7 mm) the capture range shrinks to +-12-17 mm. The Learn2Reg data the defaults were made for are 1-2 mm
   isotropic. The repo's SimpleITK examples (tests, `convex_adam_translation.py`) resample to 1 mm isotropic first; the
   adapter follows the default CLI and does not. If wanted: resample with `resample_img`, run, map the field back.
3. Implementation details kept as is: a size not divisible by grid_sp = 6 (or 2) is covered by a floored coarse grid
   stretched to the full size; the Adam stage normalises displacements by (n-1)/2 but samples with align_corners=False,
   so the returned field is (n-1)/n of what was matched (n = size/2 per axis): about 3 % short on 64^3, 1 % on abdomen.
4. GPU runs use float16 features and cost volume and cast the output to float16 (official default); this validation ran
   float32 on CPU, so GPU numbers can differ slightly and are not bitwise reproducible.
5. Rejected with a clear error (the official code is 3D scalar only): 2D images (COMULISSHGBF 834x834x1) and
   multi-channel moving images stored as 5D (COMULIS3DCLEM moving 32x256x256x1x2, COMULISSHGBF moving x1x3). Running
   them would need a channel reduction, which is not part of the method.
6. Memory: no tiling. On the device the peak is the full-resolution 12-channel MIND-SSC in float32 (before the fp16
   cast), roughly 150-200 bytes per voxel (estimate, not measured on GPU); measured CPU RSS was about 380 bytes per
   voxel (3.0 GB for AbdomenCTCT's 7.9 M voxels). Largest volumes here: LungDIRQA 420x312x537 = 70 M voxels (~14 GB on
   the GPU, ~25 GB RAM on CPU), AMOS 768x768x90, EMPIRE10 418x368x323, POPI 512x512x161. They should fit a 24 GB RTX 3090
   but LungDIRQA is tight.
7. Resampling fills 0 outside the moving field of view (repo helper). For CT, 0 HU is not air, so datasets with
   different moving grids (AMOS, EMPIRE10, LungDIRQA) can get an artificial edge at the moving FOV border.
8. No folding control beyond the diffusion term: AbdomenMRCT had 2.7 % negative Jacobians overall (0.22 % in the body).
9. Masks (AbdomenMRCT ROI, lung masks) are ignored because the default ignores them, although some authors' task runs
   used them.
10. `seconds` covers the whole run.sh, including the Python, torch and package import (2.5 s measured)
    and the float64 field conversion and writing.

## convexadam_mind@l2r2021-lungct: the authors' Learn2Reg 2021 LungCT entry (tier 2)

`imbench run convexadam_mind@l2r2021-lungct L2R_LungCT` follows the authors' script
`src/l2r_2021_convexAdam_task2_docker.py` step by step, with the package's own `MINDSSC` and `coupled_convex` (the
script's are the same functions, compared line by line). The script cannot be imported: it runs on load, with the
authors' paths and one image size. What it does that the default line does not:

| | default | the 2021 LungCT entry |
|---|---|---|
| images | as they are | outside the eroded lung mask, the nearest value inside it |
| convex stage | grid 6, 9^3 displacements, cost filtered twice, inverse consistency | grid 4, 13^3 displacements, cost filtered once, no inverse consistency |
| Adam stage | 80 steps, diffusion weight 1.25 | 50 steps, diffusion weight 0.65 |
| field | as optimised | smoothed three times, stored at half resolution, read back by a quadratic spline as the 2021 evaluation did |

It needs both lung masks. On the three validation pairs: 2.01 mm (1.67, 2.62, 1.74) and an SDlogJ of 0.065 in the
lungs, for 3.68 mm and 0.086 with the defaults; the challenge's ConvexAdam row is 1.79 mm and 0.06 on its test set,
whose pairs start at 10.2 mm for 14.6 here. `imbench check convexadam_mind@l2r2021-lungct --on L2R_LungCT
0001_0000_0001_0001`: 1.67 mm as written, 9 to 40 mm under every wrong reading, 20.2 mm for the zero field.

Not ported: the AbdomenMRCT script (it runs on the authors' cropped and resized copies of the images, which are not
published) and the OASIS script (it registers nnU-Net segmentations trained on the task's labels).
