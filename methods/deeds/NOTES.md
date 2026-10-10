# deeds baseline (the author's code)

`imbench run deeds <dataset>` runs `run.sh FIXED MOVING OUTDIR FIXED_MOD MOVING_MOD [FMASK] [MMASK]`,
which writes `OUTDIR/DVF.nii.gz`: the fixed->moving displacement on the fixed grid, float32, 3 components, mm, ITK/LPS
world axes (a fixed point x maps to x + u(x) in the moving image, what `sitk.DisplacementFieldTransform` expects).

## Files

| file | what |
|---|---|
| `run.sh` | the adapter (bash + embedded Python run with `venv/bin/python`) |
| `setup.sh` | recreates `src/` (clone at the pinned commit, `make`) and `venv/` from scratch, then runs the self-check |
| `requirements.txt` | the three pins of the I/O venv (numpy, scipy, SimpleITK) |
| `imbench check <method>` | self-check of the DVF convention on an oblique, anisotropic synthetic case (the same for every method) |
| `imbench check <method> --on <dataset> <case>` | the real scorer under wrong conventions, on one case of the corpus |
| `src/` | https://github.com/mattiaspaul/deedsBCV (MIT), commit `00b46539aa03d23988a241173d8f1f6c0c68dc6a` (master, 2025-09-09); `linearBCV`, `deedsBCV`, `applyBCVfloat` built by the repo Makefile (`-O3 -fopenmp -mavx2 -msse4.2`) |

## Method and the one fixed setting

The tool's deformable stage, every option left at its default. `linearBCV`, its affine stage, is not run: every
pair of the corpus is rigidly aligned.

    deedsBCV  -F fixed.nii.gz -M moving.nii.gz -O deeds

| stage | defaults (from the sources' usage text) |
|---|---|
| `linearBCV` | affine (12 parameters), block matching on MIND-SSC, 4 levels, grid 7x6x5x4, search radius 5x4x3x2, quantisation 4x3x2x1 |
| `deedsBCV` | dense discrete displacement search on MIND-SSC, regularised on a minimum spanning tree, symmetric (forward and backward, made consistent), 5 levels, grid 8x7x6x5x4, search radius 8x7x6x5x4, quantisation 5x4x3x2x1 (capture range +-40 voxels at the first level), alpha 1.6 |

Intensity: none (MIND-SSC; the code adds 1024 to both images, which MIND ignores). Masks and modalities: ignored, deeds
takes neither. No per-dataset tuning. Threads: OpenMP, `OMP_NUM_THREADS`.

Grids: deeds reads two arrays of one size and ignores the geometry; everything is in voxels. A moving image on another
grid is resampled onto the fixed grid first (identity, linear, the moving minimum outside). Identity resampling keeps
physical positions, so the field stays valid for the original moving image.

Guard: 3D scalar images, at least 16 voxels per fixed axis (grid 8), finite output.

## Conversion to the benchmark's DVF, and its proof

`deedsBCV` writes the displacement at its last grid level only (`_displacements.dat`, a quarter of the resolution) and
the affine matrix separately; its own tools compose and upsample them when warping. The adapter does not re-implement
that: it warps the three index ramps (i, j, k) with the author's `applyBCVfloat` (affine + upsampled displacement,
trilinear). The result is the moving index T(p) each fixed voxel p maps to, hence

    u_LPS(p) = Direction @ diag(spacing) @ (T(p) - p)

deeds clamps its sampling to the image, so T is clamped too: where the transform points outside the moving image the
field stops at the border, exactly what deeds' own warp does.

Proof 1, the real scorer (`imbench check deeds --on <dataset> <case>`): the label Dice with the scorer's own warp,
for the field as written and for wrong readings of it.

| case | chosen | negated | components reversed | negated + reversed | RAS axes | zero field |
|---|---|---|---|---|---|---|
| HippocampusMR pair_0201_0260 | **0.821** | 0.194 | 0.368 | 0.509 | 0.600 | 0.506 |
| AbdomenCTCT pair_0001_0004 | **0.438** | 0.119 | 0.219 | 0.190 | 0.115 | 0.205 |
| AbdomenMRCT case_0001 | **0.840** | 0.333 | 0.627 | 0.410 | 0.394 | 0.563 |

Proof 2, `imbench check deeds`: oblique, axis-permuted direction, spacing (0.7, 1.1, 2.5) mm, moving shifted
by t = (5, -3, 1.5) mm in LPS. Median u = (5.16, -3.60, 1.19) with the moving on the fixed grid and (5.21, -3.58, 1.20)
with the moving on an axis-aligned 1 mm grid: 0.70 and 0.68 mm from t (a discrete search on voxels up to 2.5 mm).
Wrong readings miss t by 12.4 mm (negated), 5.3 (components reversed), 12.1 (RAS axes), 8.9 (direction ignored),
7.9 (spacing reversed), 2.6 (spacing ignored).

## Validation through the benchmark's scorer (CPU, 8 threads)

| dataset, cases | Dice before -> after | negative Jacobians / in the body | SDlogJ | seconds | peak RAM |
|---|---|---|---|---|---|
| HippocampusMR, first 10 | 0.601 -> 0.737 (0.577-0.821) | 0.029 % / 0.027 % | 0.076 | 1.5 | 0.2 GB |
| AbdomenCTCT pair_0001_0004 | 0.205 -> 0.438 | 0.062 % / 0 % | 0.111 | 39 | 1.6 GB |
| AbdomenMRCT case_0001 | 0.563 -> 0.840 | 0.112 % / 0 % | 0.158 | 29 | 1.2 GB |
| Lung250M case_012, 013, 014 | 0.090 -> 0.755 (vessels); TRE 12.2 -> 1.68 mm | 0.015 % / 0.017 % | 0.064 | 112-209 | 2.7-4.7 GB |

Published deeds numbers:

- AbdomenCTCT: Learn2Reg 2020 Task 3, "Dice > 50 % for 13 small labels" on the test set (repository README). Here
  0.438 from 0.205 on one pair (ConvexAdam-MIND 0.428, NiftyReg 0.376 on the same pair): in range.
- Abdomen MR-CT, inter-patient (README, CHAOS MR to BCV CT, 4 organs): 63.6 % from 26.7 %. AbdomenMRCT here is
  intra-patient, where the README expects "much higher performance": 0.840 from 0.563 on one case.
- Lung250M-4B (its README, manual landmarks of the test cases): TRE 1.53 mm from 16.25 (corrField 1.45).
  Here 1.83, 1.44 and 1.76 mm on three cases, against the corrField correspondences the prepared cases carry (not
  the manual landmarks): in range.
- HippocampusMR: no published deeds row found; the unsupervised MIND-based Learn2Reg entries reached 0.72-0.78
  (corrField, NiftyReg, PDD-Net). Here 0.737 on 10 pairs.
- OncoReg / ThoraxCBCT (organisers' baseline): rank score 0.537. LUMIR: deedsBCV is one of the organisers' baselines.

## What could make the comparison unfair, or fail

1. One default setting everywhere, in voxels: grid, search range (+-40 voxels at the first level) and regularisation
   follow the voxel size, anisotropic on thick slices. The README recommends c3d to preprocess the images; the adapter
   runs the fixed grid as it is.
2. The displacement is piecewise trilinear on a 4-voxel grid and clamped at the image border (see above): a moving
   point outside the field of view is not represented.
3. Resampling fills the moving minimum outside the moving field of view (deeds has no helper of its own for this).
4. Memory: about 200 bytes per voxel measured (1.6 GB for AbdomenCTCT's 7.9 M voxels) in deeds itself; the adapter
   adds the ramps and the float64 field. The largest lung volumes (LungDIRQA, 70 M voxels) should need about 14 GB
   (estimate).
5. deeds was built for CT (the +1024 offset, the abdominal evaluation); MIND-SSC makes it run on MR and MR/CT.
6. `seconds` covers the whole run.sh: the NIfTI rewrite, both tools, three `applyBCVfloat` runs and the conversion.
7. Deterministic: two setups from scratch gave the same self-check values.

## Environment

`setup.sh` = clone + `git checkout 00b4653…` + `make linear deeds applyFloat` + `python3 -m venv --clear venv` +
`pip install -r requirements.txt` + `imbench check <method>`. Needs g++ with OpenMP, zlib headers and an AVX2 CPU.
Tested from scratch in a temporary folder (0.5 GB).
