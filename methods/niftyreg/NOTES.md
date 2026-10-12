# NiftyReg baseline (the authors' code)

`imbench run niftyreg <dataset>` runs `run.sh FIXED MOVING OUTDIR FIXED_MOD MOVING_MOD [FMASK] [MMASK]`,
which writes `OUTDIR/DVF.nii.gz`: the fixed->moving displacement on the fixed grid, float32, 3 components, mm, ITK/LPS
world axes (a fixed point x maps to x + u(x) in the moving image, what `sitk.DisplacementFieldTransform` expects).

## Files

| file | what |
|---|---|
| `run.sh` | the adapter (bash + embedded Python run with `venv/bin/python`) |
| `setup.sh` | recreates `src/` (clone at the pinned tag), `build/`, `install/` and `venv/` from scratch, then runs the self-check |
| `requirements.txt` | the three pins of the I/O venv (numpy, scipy, SimpleITK) |
| `imbench check <method>` | self-check of the DVF convention on an oblique, anisotropic synthetic case (the same for every method) |
| `imbench check <method> --on <dataset> <case>` | the real scorer under wrong conventions, on one case of the corpus |
| `src/` | https://github.com/KCL-BMEIS/niftyreg (BSD-3), tag `v2.0.0`, commit `ee6a92d71263a4b1eb29b829fdeb3961d26d8a13` (2025-11-21); not 2.1.x, see Version below |
| `install/bin/` | `reg_aladin`, `reg_f3d`, `reg_transform`: CPU build (OpenMP, no CUDA, no OpenCL), Release |

## Method and the one fixed setting

The tool's deformable stage, every option left at its default. `reg_aladin`, its rigid and affine stage, is not run:
every pair of the corpus is rigidly aligned.

    reg_f3d    -ref F -flo M -cpp cpp.nii.gz
    reg_transform -ref F -disp cpp.nii.gz disp.nii.gz

| stage | defaults (from `-h` of the built binaries) |
|---|---|
| `reg_aladin` | symmetric block matching, rigid then affine (12 DoF), 3 levels, 5 trimmed-least-squares iterations per level, image centres aligned first |
| `reg_f3d` | cubic B-spline free-form deformation, final control-point spacing 5 voxels, NMI with 64 bins, bending energy 0.001, first-order penalty 0.01, Jacobian log penalty 0, 3 levels, 150 iterations at the final level, conjugate gradient |

Intensity: none (NMI on the raw intensities). Masks: ignored, because the default pipeline takes none (`-rmask` exists).
Modalities: ignored. No per-dataset tuning. Threads: OpenMP, `OMP_NUM_THREADS`.

Grids: NiftyReg works in world space with the NIfTI sform, so a moving image on another grid, oblique or anisotropic,
is passed as is. The adapter only rewrites both images as float32 NIfTI (NiftyReg reads NIfTI only; `.mha` inputs).

Guard: 3D scalar images only (the 2D and multi-channel COMULIS cases are refused), finite output.

## Conversion to the benchmark's DVF, and its proof

`reg_transform -disp` writes the displacement of the composed transform (affine + B-spline) on the reference grid, in mm
along the NIfTI world axes (RAS), reference -> floating. LPS = RAS with x and y negated, hence

    u_LPS = diag(-1, -1, 1) @ u_RAS

and nothing else (same grid, same direction: the field is read with SimpleITK and gets `CopyInformation(fixed)`).

Proof 1, the real scorer (`imbench check niftyreg --on <dataset> <case>`): the label Dice with the scorer's own warp,
for the field as written and for wrong readings of it.

| case | chosen | negated | components reversed | negated + reversed | RAS axes | zero field |
|---|---|---|---|---|---|---|
| L2R_HippocampusMR 0201_0000_0260_0000 | **0.817** | 0.185 | 0.384 | 0.486 | 0.612 | 0.506 |
| L2R_AbdomenCTCT 0001_0000_0004_0000 | **0.282** | 0.155 | 0.232 | 0.161 | 0.132 | 0.205 |
| L2R_AbdomenMRCT 0006_0000_0006_0001 | **0.463** | 0.079 | 0.327 | 0.144 | 0.185 | 0.247 |

(2.0.0, 2026-10-10. With 2.1.2 the first two gave 0.825 and 0.376, and an older AbdomenMRCT case 0.785.) NiftyReg's own
warped image (`-res`) also equals the moving image warped through the adapter's field: median difference 0 on
SynthRAD_BrainMRCT brain_1BA014 and 2 HU in the body on LiverDIRQA case13 (0.02 % of the body voxels above 100 HU),
while with the field negated the 99th percentile of the difference is 1070 and 1130 HU.

"RAS axes" is the field without the sign change: on these datasets (direction diag(-1,-1,1)) it is clearly wrong.

Proof 2, `imbench check niftyreg`: oblique, axis-permuted direction, spacing (0.7, 1.1, 2.5) mm, moving
shifted by t = (5, -3, 1.5) mm in LPS. Median u = (5.01, -3.03, 1.49) with the moving on the fixed grid and
(5.00, -3.02, 1.50) with the moving on an axis-aligned 1 mm grid: 0.03 and 0.02 mm from t (2.0.0; 0.04 with 2.1.2).
Wrong readings miss t by 12.1 mm (negated), 5.0 (components reversed), 11.7 (RAS axes), 8.4 (direction ignored),
8.6 (spacing reversed), 2.9 (spacing ignored).

**2D** (2026-10-12). `reg_f3d` registers a 2D pair as it is, with a 2D control-point grid, and `reg_transform -disp`
writes a 2D displacement; in 2D the sign change is diag(-1, -1). NMI reads one value a pixel: a colour or multiband
image (a fundus photograph) is registered as the mean of its components. `imbench check niftyreg` on the 2D colour
pair (spacing 0.7 x 2.5 mm, index axes turned by 215 degrees, t = (5, -3) mm): 0.08 mm from t on the fixed grid,
0.02 mm on another grid; every wrong reading misses by 3.4 mm or more.

NiftyReg 2.0.0 refuses an image with a side above 2048 voxels: `reg_tools_kernelConvolution`, which smooths the
pyramid and the gradient, stops with "This function does not support images with dimensions larger than 2048"
(`reg-lib/cpu/_reg_tools.cpp`). Every FIRE photograph is 2912 pixels wide, and every case failed so. Such an image is
now registered on its own grid coarsened evenly to a side of 2048 (linear resampling, no smoothing first), and the
field goes back onto the fixed grid by linear interpolation, as the corrField adapter does with its voxel budget. A
FIRE pair is thus registered at 1.42 pixels a voxel: a cost of resolution the other tools do not pay. Its FIRE line
was worse than no registration (10.5 px against 9.9), for reasons that are not the size, and is withheld until
that is understood: a baseline worse than no registration is a fault to find, not a result.

## Validation through the benchmark's scorer (CPU, 8 threads)

Measured with 2.1.2, before the version change below.

| dataset, cases | Dice before -> after | negative Jacobians / in the body | SDlogJ | seconds | peak RAM |
|---|---|---|---|---|---|
| HippocampusMR, first 10 | 0.601 -> 0.757 (0.577-0.825) | 0.025 % / 0.016 % | 0.142 | 3.1 | 0.2 GB |
| AbdomenCTCT pair_0001_0004 | 0.205 -> 0.376 | 0.028 % / 0.017 % | 0.158 | 64 | 0.9 GB |
| AbdomenMRCT case_0001 | 0.563 -> 0.785 | 0.069 % / 0.022 % | 0.220 | 42 | 0.7 GB |

Published NiftyReg numbers (Hering et al., Learn2Reg, IEEE TMI 2023, arXiv 2112.04489, test sets, read from the ar5iv
HTML tables; the organisers' NiftyReg entries were configured per task, some with MIND):

- HippocampusMR: 0.76 from 0.55. Here 0.757 from 0.601 on 10 validation pairs: retrieved.
- AbdomenCTCT: 0.45 from 0.28. Here 0.376 from 0.205 on one pair (ConvexAdam-MIND: 0.428 on the same pair): in range.
- AbdomenMRCT: 0.65 from 0.33. Here 0.785 from 0.563 on one case, which starts much closer: in range.
- OASIS 0.73 from 0.56, LungCT TRE 2.70 mm from 10.24, CuRIOUS TRE 4.09 mm from 6.38: not run here yet.
- OncoReg / ThoraxCBCT (organisers' baseline): rank score 0.577. ReMIND2Reg 2024: NiftyReg, the organisers' baseline,
  ranked first.

## Version: 2.0.0, not 2.1.x (2026-10-10)

The rows of 2026-10-09, made with 2.1.2, fell below no registration on AFIDs, AMOS_CTCT, L2R_AbdomenCTCT (HD95),
LiverDIRQA and SynthRAD_MRCT, and on the laptop's SynthRAD_BrainMRCT (Dice 0.789 -> 0.421) among others. The field is
right (both checks, and the `-res` comparison above) and no linear stage runs. The version is the cause. Bisected
between 2.0.0 and 2.1.2 with the defaults on SynthRAD_BrainMRCT brain_1BA014 (Dice 0.826 unregistered):

| build | 1.5.77 | 2.0.0 | 7c2c4cb4 | b3e765c3 | d518b8ac | 24392104 | bd9ffd65 | 2.1.2 |
|---|---|---|---|---|---|---|---|---|
| Dice | 0.639 | 0.639 | 0.646 | 0.637 | 0.637 | 0.641 | **0.345** | 0.345 |

Commit bd9ffd65 (2026-08-07, "fix discovered discrepancies: velocity field, be and le", first released in 2.1.0)
rewrote the bending-energy and linear-energy gradients to match the values the objective reports: they are now divided
by the control grid's voxel count with its three components (three times the node count) and taken over the interior
nodes only, so the bending-energy gradient is 2/3 and the linear-energy one about 1/3 of what every earlier release
applied. The default weights (`-be 0.001 -le 0.01`) did not change, so from 2.1.0 the same defaults regularise much
less: on brain_1BA014 the first level runs to its cap of 600 iterations where 1.5.77 converges after 369, the bending
energy entering the last level is 6 times larger, and the deformation follows noise and contrast differences (swirls
inside the liver on LiverDIRQA, collapsed ventricles on brain MR/CT). Those defaults, and every published NiftyReg
result, come from the earlier behaviour; 2.0.0 is the last release with it and gives the same results as 1.5.77 on
the cases tried (brain_1BA014 0.639 both; L2R_AbdomenCTCT 0001_0000_0019_0000 Dice 0.247 and HD95 60.0 both). The
adapter pins 2.0.0.

All the test cases (identity / 2.1.2, the 2026-10-09 rows / 2.0.0; laptop, 8 threads):

| dataset | metric | identity | 2.1.2 | 2.0.0 |
|---|---|---|---|---|
| AFIDs | TRE mm | 2.92 | 3.05 | **2.61** |
| SynthRAD_MRCT | Dice, HD95 mm | 0.683, 13.5 | 0.584, 16.6 | **0.684, 13.2** |
| L2R_AbdomenCTCT | Dice, HD95 mm | 0.259, 40.2 | 0.384, 43.3 | **0.331, 38.5** |
| AMOS_CTCT | Dice, HD95 mm | 0.256, 36.5 | 0.264, 49.2 | 0.256, 58.1 |
| LiverDIRQA | TRE mm | 2.38 | 5.93 | 3.96 |
| L2R_NLST (where it worked) | TRE mm | 9.70 | 3.54 | 2.92 |
| AbdomenDIRQA (where it worked) | TRE mm | 7.43 | 3.38 | 3.53 |
| L2R_LungCT (where it worked) | TRE mm | 14.64 | 2.99 (laptop) | 3.84 |

The fields are also far more regular with 2.0.0 (L2R_AbdomenCTCT SDlogJ 0.229 -> 0.099, negative Jacobians 5.4 % ->
0.12 %; L2R_LungCT SDlogJ 0.176 -> 0.053). The price is capture range where the motion is large: L2R_LungCT, whose
validation pairs start 14.6 mm apart, loses 0.85 mm, and AbdomenDIRQA is better on 7 of its 10 cases but worse on
case09 (3.9 -> 6.2 mm), hence the mean.

Still below no registration with the defaults, not fixed:

- AMOS_CTCT. On its 0.45-0.78 x 5 mm grids the 5-voxel control spacing is about 3 x 3 x 25 mm, most images carry
  scanner padding at -2048 HU (up to 68 % of the voxels, -5798 on one), and the fields fold (SDlogJ above 1 on 6 of the
  10 cases, up to 25 % negative Jacobians). Clipping the padding to -1024 HU does not fix it (2.1.2: up to 40 %).
- LiverDIRQA. The pairs are aligned on liver landmarks alone, not the rest of the body; NMI with 64 bins over the whole
  CT range (about 60 HU a bin) does not see the liver vessels, so the liver follows the body's deformation. Tried on
  case13 and case16 (TRE 1.64 and 2.15 unregistered) with 2.1.2: `-be 0.01` 8.1 and 8.9, `-ln 5` 6.9 and 8.7, CT
  thresholds -1000 to 1500 HU 6.4 and 8.0, `--lncc -5` 5.6 and 8.3; case13 only: `-smooR 1 -smooF 1` 8.5, `-sx -10`
  8.3, the first two levels only 6.8, each image clipped to its 2-98 % range 6.6; with 2.0.0, CT clipped at 500 HU
  (the authors' upper threshold for abdominal CT, Xu et al., IEEE TBME 2016) 2.5 and 4.1.

Found on the way: `--mindssc` never moves (the line search stalls at a zero step on every level; 1.5.77, 2.0.0 and
2.1.2 alike), `-jl 0.1` crashed 2.1.2 (segmentation fault) on LiverDIRQA case13 and case16 (2.0.0 ran it on a
Hippocampus pair), and all three versions threshold the floating image with the reference's thresholds (`_reg_base.cpp`:
`reg_thresholdImage(floatingPyramid[l], referenceThresholdLow[0], referenceThresholdUp[0])`), so `--fLwTh`/`--fUpTh`
have no effect of their own. The Learn2Reg organisers' NiftyReg (MIND-SSC with a Jacobian penalty) cannot be rebuilt
from this code.

## What could make the comparison unfair, or fail

1. One default setting everywhere. The published NiftyReg rows are tuned per task (similarity, spacing, masks); the
   NMI default is weak on lung CT (sliding motion, no mask) and on MR/ultrasound.
2. The control-point spacing is 5 voxels of the fixed image, whatever the voxel size: coarse in mm on thick slices,
   fine in-plane (AMOS_CTCT: about 3 x 3 x 25 mm, where the fields fold).
3. No folding control by default (`-jl 0`): 0.03-0.07 % negative Jacobians on the abdomen cases.
4. CPU only here. The repository has a CUDA platform (`USE_CUDA`), not built: timings are CPU timings (8 threads).
5. Memory: about 110 bytes per fixed voxel measured (0.9 GB for AbdomenCTCT's 7.9 M voxels), so the largest lung
   volumes (LungDIRQA, 70 M voxels) should need about 8 GB (estimate).
6. `seconds` covers the whole run.sh, including the float32 NIfTI rewrite of both images and the field conversion.
7. Deterministic: two setups from scratch gave the same self-check values.

## Environment

`setup.sh` = clone + `git checkout ee6a92d…` + cmake Release build into `install/` + `python3 -m venv --clear venv` +
`pip install -r requirements.txt` + `imbench check <method>`. Tested from scratch in a temporary folder (0.6 GB) with
2.1.2; 2.0.0 was built with the same clone, checkout and cmake steps (2026-10-10, cmake 4.2, g++ 15), the venv kept.
