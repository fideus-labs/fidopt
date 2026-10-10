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
| `src/` | https://github.com/KCL-BMEIS/niftyreg (BSD-3), tag `v2.1.2`, commit `79a17622608fda35dcce9c65560c834009e8743c` (2026-09-22) |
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
| HippocampusMR pair_0201_0260 | **0.825** | 0.193 | 0.355 | 0.504 | 0.575 | 0.506 |
| AbdomenCTCT pair_0001_0004 | **0.376** | 0.100 | 0.219 | 0.157 | 0.115 | 0.205 |
| AbdomenMRCT case_0001 | **0.785** | 0.347 | 0.615 | 0.428 | 0.448 | 0.563 |

"RAS axes" is the field without the sign change: on these datasets (direction diag(-1,-1,1)) it is clearly wrong.

Proof 2, `imbench check niftyreg`: oblique, axis-permuted direction, spacing (0.7, 1.1, 2.5) mm, moving
shifted by t = (5, -3, 1.5) mm in LPS. Median u = (5.01, -3.04, 1.49) with the moving on the fixed grid and
(5.01, -3.04, 1.50) with the moving on an axis-aligned 1 mm grid: 0.04 mm from t. Wrong readings miss t by 12.1 mm
(negated), 5.0 (components reversed), 11.7 (RAS axes), 8.4 (direction ignored), 8.7 (spacing reversed), 2.9 (spacing
ignored).

## Validation through the benchmark's scorer (CPU, 8 threads)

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

## What could make the comparison unfair, or fail

1. One default setting everywhere. The published NiftyReg rows are tuned per task (similarity, spacing, masks); the
   NMI default is weak on lung CT (sliding motion, no mask) and on MR/ultrasound.
2. The control-point spacing is 5 voxels of the fixed image, whatever the voxel size: coarse in mm on thick slices.
3. No folding control by default (`-jl 0`): 0.03-0.07 % negative Jacobians on the abdomen cases.
4. CPU only here. The repository has a CUDA platform (`USE_CUDA`), not built: timings are CPU timings (8 threads).
5. Memory: about 110 bytes per fixed voxel measured (0.9 GB for AbdomenCTCT's 7.9 M voxels), so the largest lung
   volumes (LungDIRQA, 70 M voxels) should need about 8 GB (estimate).
6. `seconds` covers the whole run.sh, including the float32 NIfTI rewrite of both images and the field conversion.
7. Deterministic: two setups from scratch gave the same self-check values.

## Environment

`setup.sh` = clone + `git checkout 79a1762…` + cmake Release build into `install/` + `python3 -m venv --clear venv` +
`pip install -r requirements.txt` + `imbench check <method>`. Tested from scratch in a temporary folder (0.6 GB).
