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

Grids: deeds reads two arrays of one size and ignores the geometry; its grid, search radius and regularisation are
counted in voxels. Its README asks for scans with thick slices to be resampled ("the method does not take anisotropic
voxel spacing into account"), and the author's own abdominal CT evaluation resampled every scan to an isotropic 2.2 mm
(Xu et al., IEEE TBME 2016, the comparison the README cites). So an anisotropic fixed image (largest spacing above 1.01
times the smallest) is resampled first onto an isotropic grid over the same extent with about the same number of
voxels: spacing = the geometric mean of the three spacings (0.65 x 0.65 x 5.0 mm becomes 1.28 mm, 3 x 1 x 1 mm 1.44 mm),
linear, the fixed minimum outside. The moving image is then resampled onto that grid (identity, linear, the moving
minimum outside); identity resampling keeps physical positions, so the field stays valid for the original moving
image. The field computed there is resampled onto the fixed grid (linear: it holds world vectors). An isotropic fixed
image runs on its own grid, as before.

Guard: 3D scalar images, at least 16 voxels per fixed axis (grid 8), finite output.

## Conversion to the benchmark's DVF, and its proof

`deedsBCV` writes the displacement at its last grid level only (`_displacements.dat`: three float32 blocks u, v, w on
the control grid, in voxels; u along the image's second axis j, v along the first i, w along the third k). Its
`applyBCV` tools upsample them to every voxel (`upsampleDeformationsCL`: voxel p samples the control grid at
p x n1 / n, trilinear, indices clamped to the grid) and sample the moving image at p + d(p). The adapter reads that file
and does the same upsampling in numpy, so d(p) is deeds' own, and

    u_LPS(p) = Direction @ diag(spacing) @ d(p)

Where d(p) points outside the moving image the field points outside too, and the scorer counts that point as
background, as for every method; deeds' own warp would repeat the border voxel there. Until 2026-10-10 the adapter got
the same field by warping the three index ramps with `applyBCVfloat`, which clamps its sampling: identical inside, but
stopped at the border near the edges (0.2 % of the body voxels on SynthRAD_BrainMRCT brain_1BB072, same Dice there), and
three more full-resolution passes. On the 10 SynthRAD2025_HN_MRCT cases the two give the same Dice within 0.035 a case
(mean 0.539 here, 0.543 with the ramps).

Proof 1, the real scorer (`imbench check deeds --on <dataset> <case>`): the label Dice with the scorer's own warp,
for the field as written and for wrong readings of it.

| case | chosen | negated | components reversed | negated + reversed | RAS axes | zero field |
|---|---|---|---|---|---|---|
| L2R_HippocampusMR 0201_0000_0260_0000 | **0.828** | 0.184 | 0.361 | 0.504 | 0.611 | 0.506 |
| L2R_AbdomenCTCT 0001_0000_0004_0000 | **0.428** | 0.123 | 0.212 | 0.200 | 0.110 | 0.205 |
| L2R_AbdomenMRCT 0006_0000_0006_0001 | **0.854** | 0.020 | 0.235 | 0.112 | 0.276 | 0.247 |
| SynthRAD2025_HN_MRCT HN_1HNA124 (1 x 1 x 3 mm, resampled) | **0.729** | 0.503 | 0.710 | 0.516 | 0.506 | 0.635 |

(2026-10-10, current adapter. The first three rows with the ramp adapter gave 0.821, 0.438 and, on an older
AbdomenMRCT case, 0.840.)

Proof 2, `imbench check deeds`: oblique, axis-permuted direction, spacing (0.7, 1.1, 2.5) mm, moving shifted
by t = (5, -3, 1.5) mm in LPS (an anisotropic grid, so the resampled path). Median u = (4.99, -3.07, 1.44) with the
moving on the fixed grid and (4.89, -3.15, 1.26) with the moving on an axis-aligned 1 mm grid: 0.09 and 0.30 mm from t
(before 2026-10-10, on the anisotropic grid itself: 0.70 and 0.68 mm). Wrong readings miss t by 12.1 mm (negated),
5.0 (components reversed), 11.7 (RAS axes), 8.5 (direction ignored), 8.5 (spacing reversed), 2.9 (spacing ignored).

## Validation through the benchmark's scorer (CPU, 8 threads)

Measured with the adapter before 2026-10-10 (ramps, the fixed grid as it is); the change and its numbers are in the
next section.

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

## Change of 2026-10-10: the isotropic grid, and the field read from deeds' own file

Why. The rows of 2026-10-09 (`vast-rtx-3090-ryzen-5900x`) fell below no registration on AMOS_CTCT (HD95), on
SynthRAD2025_HN_MRCT and on SynthRAD_BrainMRCT. Both convention checks pass and no linear stage runs, so the field and
`linearBCV` are not the cause. AMOS_CTCT has 5 mm slices and 0.45-0.78 mm pixels: deeds, counting in voxels, searched
+-26 mm in-plane but +-200 mm across slices at its first level, on a 5 x 5 x 40 mm control grid; pair_0133_0134 went
from Dice 0.160 to 0.083 and HD95 33 to 83 mm, and the liver, spleen and kidneys gained Dice but lost HD95 (pieces
carried far away). The README's advice for thick slices fixes it, so the adapter now applies it (see Grids). The field
is now read from `_displacements.dat` instead of warping ramps (see the conversion): it removes the border clamp, which
also showed as folding (negative Jacobians on SynthRAD_BrainMRCT 2.57 % -> 0.002 %, the Dice unchanged).

Rows on all the test cases (laptop, 8 threads; identity / before / after, means over the cases):

| dataset | metric | identity | before (vast) | after |
|---|---|---|---|---|
| AMOS_CTCT | Dice, HD95 mm | 0.256, 36.5 | 0.335, 39.0 | **0.481, 27.9** |
| | negative Jacobians (body) | | 10.3 % (3.7 %) | 0.80 % (0.44 %) |
| SynthRAD2025_HN_MRCT | Dice, HD95 mm | 0.533, 14.8 | 0.525, 15.7 | **0.539**, 15.6 |
| SynthRAD_BrainMRCT | Dice, HD95 mm | 0.789, 4.69 | 0.780, 5.49 | 0.780, 5.49 |
| L2R_LungCT (where it worked) | TRE mm | 14.64 | 2.96 (laptop) | 2.79 |
| AbdomenDIRQA (where it worked; 9 cases) | TRE mm | 7.43 | 2.43 | 2.17 |
| LiverDIRQA (where it worked) | TRE mm | 2.38 | 1.41 | 1.15 |

AbdomenDIRQA case21 needs more than the 20 GB this laptop run allowed (22.6 GB on the rented machine before the change;
the isotropic grid keeps the voxel count), so its mean is over the 9 other cases.

Two lines stay under no registration, both from the datasets' truth (reported, not tuned away):

- SynthRAD2025_HN_MRCT HD95. The labels deeds erases lie in slices where both images are blank padding (CT at or below
  -500 HU and MR at 0 over the whole slice): on HN_1HNC001 labels 4, 5 and 20 lie 89 %, 94 % and 100 % in such slices,
  on HN_1HNC005 labels 4, 6 and 20 entirely. No image content can place them; identity keeps them by construction.
- SynthRAD_BrainMRCT. No method of the board beats no registration (best: deeds 0.780, ConvexAdam 0.769): the pairs
  come rigidly aligned by the provider and the labels are a network's. The HD95 loss is one case, brain_1BB072, where a
  681-voxel stray piece of label 14 in the moving labels (the network's) moves past the 95th percentile (4.4 -> 118 mm
  for that label).

## What could make the comparison unfair, or fail

1. One default setting everywhere, in voxels: grid, search range (+-40 voxels at the first level) and regularisation
   follow the voxel size. On the isotropic grid of the adapter the capture range is 40 x the geometric-mean spacing
   (about 50 mm on AMOS_CTCT, 58 mm on the 1 x 1 x 3 mm SynthRAD 2025 sets); the README's own example resamples to
   2 mm (80 mm).
2. The displacement is piecewise trilinear on a 4-voxel grid of the (isotropic) registration grid; on an anisotropic
   fixed image it is resampled once more, linearly, onto the fixed grid.
3. Resampling fills the moving minimum outside the moving field of view (deeds has no helper of its own for this).
4. Memory: about 200 bytes per voxel measured (1.6 GB for AbdomenCTCT's 7.9 M voxels) in deeds itself; the isotropic
   grid keeps the voxel count within a few percent. The largest lung volumes (LungDIRQA, 70 M voxels) should need
   about 14 GB (estimate).
5. deeds was built for CT (the +1024 offset, the abdominal evaluation); MIND-SSC makes it run on MR and MR/CT.
6. `seconds` covers the whole run.sh: the resampling and NIfTI rewrite, `deedsBCV` and the conversion.
7. Deterministic: two setups from scratch gave the same self-check values.

## Environment

`setup.sh` = clone + `git checkout 00b4653…` + `make linear deeds applyFloat` + `python3 -m venv --clear venv` +
`pip install -r requirements.txt` + `imbench check <method>`. Needs g++ with OpenMP, zlib headers and an AVX2 CPU.
Tested from scratch in a temporary folder (0.5 GB).
