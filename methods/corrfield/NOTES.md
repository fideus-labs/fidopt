# corrField baseline (the authors' code), lung datasets only

`imbench run corrfield <dataset>` runs `run.sh FIXED MOVING OUTDIR FIXED_MOD MOVING_MOD FMASK [MMASK]`,
which writes `OUTDIR/DVF.nii.gz`: the fixed->moving displacement on the fixed grid, float32, 3 components, mm, ITK/LPS
world axes (a fixed point x maps to x + u(x) in the moving image, what `sitk.DisplacementFieldTransform` expects).

## Files

| file | what |
|---|---|
| `run.sh` | the adapter (bash + embedded Python run with `venv/bin/python`); calls the authors' CLI |
| `setup.sh` | recreates `src/` (clone at the pinned commit), links `venv/`, then runs the self-check (GPU) |
| `venv` | a link to `../convexadam_mind/venv` (torch 2.14.0+cu130, nibabel, numpy, SimpleITK, scipy): same needs, no second 5.8 GB venv |
| `imbench check <method>` | self-check of the DVF convention on an oblique, anisotropic synthetic case (the same for every method) |
| `imbench check <method> --on <dataset> <case>` | the real scorer under wrong conventions, on one case of the corpus |
| `src/` | https://github.com/multimodallearning/Lung250M-4B (Apache-2.0), commit `53598ca8f64b13aeb774bc6e6ace486f78d73688` (main, 2024-01-25); corrField is `src/corrfield/` |

## Method and the one fixed setting

`python src/corrfield/corrfield.py -F fixed -M moving -m mask -O out`, every option left at its default: Foerstner
keypoints inside the eroded fixed mask, MIND-SSC features, a dense discrete displacement search per keypoint, belief
propagation on a minimum spanning tree of the keypoints, forward and backward (symmetric), two stages, then a
thin-plate-spline interpolation of the keypoint displacements to a dense field.

| parameter | default |
|---|---|
| `alpha` (regularisation) | 2.5 |
| `beta` (intensity weighting of the graph edges) | 150 |
| `gamma` (soft correspondence scaling) | 5 |
| `delta`, `sigma1` (MIND step, MIND sigma) | 1, 1 |
| `sigma` (Foerstner) | 1.4 |
| `lambd` (thin-plate-spline regularisation) | 0: the field interpolates the keypoint displacements exactly |
| `search_radius` L | 16x8 |
| `length` N (non-maximum suppression cube) | 6x3 |
| `quantisation` Q | 2x1 voxels: capture range +-32 voxels, then +-8 |
| `patch_radius` R | 3x2 |
| `transform` T | nxn (non-rigid, twice; no rigid stage) |

The fixed mask is mandatory: keypoints are taken inside it, so the method is meant for the lungs with a lung mask. The
adapter refuses a missing mask and a mask that is not binary (some layouts name the image itself as the mask). The
moving mask and the modalities are ignored. GPU only: the authors' code is written for `cuda:0`.

Grids: corrField reads arrays of one size and no geometry, in voxels. Its settings are in voxels too, chosen for the
authors' grids: Lung250M-4B resamples every scan to 1 mm (`data_curation/process_empire.py`, `process_copd.py`), and
the Learn2Reg lung tasks come at 1.5 to 1.75 mm. So the adapter runs corrField on the fixed grid with every axis finer
than 1 mm brought to 1 mm (same origin and direction; linear for the images, each image's minimum outside; nearest for
the mask, 0 outside), and resamples the field back onto the fixed grid (linear, the nearest value past the last sample).
Lung250M-4B also crops each scan to the lungs; the adapter does not, so a whole chest at a wide field of view that still
has more than 50 M voxels at 1 mm is coarsened evenly to 50 M voxels (about 21 GB of VRAM). Lung250M, the Learn2Reg
sets and ThoraxCBCT (1 mm or coarser) run on their own grid as before; POPI's in-plane 0.78 and 0.98 mm, LUNA25's 0.56
to 0.74 mm and LungDIRQA's 0.63 to 0.89 mm go to 1 mm, LungDIRQA case30 to 1.16 mm (2026-10-10, see the end of this
file). A moving image or a mask on another grid is resampled onto that grid the same way. Images go to the CLI as
NIfTI in ITK index order (i, j, k), what `nibabel.get_fdata()` gives it.

## Conversion to the benchmark's DVF, and its proof

The CLI saves `flow[0, i, j, k, c]`: the displacement along array axis c in voxels, fixed -> moving (the moving is
sampled at identity + flow). As for ConvexAdam:

    u_LPS(p) = Direction @ diag(spacing) @ flow(p)

Proof 1, the authors' own correspondences. The landmarks of the prepared Lung250M cases are the corrField
correspondences the authors ship with the dataset (4 600 to 7 600 per case). Through the benchmark's scorer, the adapter's field maps
them with a mean error of 0.03, 0.02 and 0.16 mm (from 12.8, 12.7 and 11.2 mm) on case_012, case_013, case_014: the
adapter reproduces the authors' run, and the conversion is right to a few hundredths of a millimetre.

Proof 2, the real scorer under wrong conventions (`imbench check corrfield --on LungCT_L2R case_001 --gpu 0`, Dice
of the TotalSegmentator labels, mostly outside the lungs, so a weak test): chosen 0.183, zero field 0.174, negated
0.073, components reversed 0.146, negated + reversed 0.077, RAS axes 0.087.

Proof 3, `imbench check corrfield` (a mask of ones): oblique, axis-permuted direction, spacing
(0.7, 1.1, 2.5) mm, moving shifted by t = (5, -3, 1.5) mm in LPS. Median u = (5.17, -3.44, 1.20) on the fixed grid and
(5.20, -3.43, 1.19) with the moving on an axis-aligned 1 mm grid: 0.56 and 0.57 mm from t, with the 0.7 mm axis run at
1 mm (0.58 and 0.53 mm before that change). Wrong readings miss t by 12.3 mm (negated), 5.3 (components reversed),
12.1 (RAS axes), 8.9 (direction ignored), 7.9 (spacing reversed), 2.6 (spacing ignored).

## Validation through the benchmark's scorer (laptop GPU, RTX PRO 5000 24 GB)

| dataset, cases | TRE before -> after | Dice (vessels) before -> after | negative Jacobians | SDlogJ | seconds | peak VRAM | peak RAM |
|---|---|---|---|---|---|---|---|
| Lung250M case_012, 013, 014 | 12.2 -> 0.07 mm (its own correspondences) | 0.089 -> 0.766 | 0.001 % | 0.048 | 25-47 | 7.5-10.6 GB | 2.6 GB |

Published corrField numbers:

- Lung250M-4B (repository README, manual landmarks of the test cases): TRE 1.45 mm from 16.25 (deeds 1.53,
  Voxelmorph++ with instance optimisation 2.26). The prepared cases here carry the automatic correspondences, not the
  manual landmarks, so this number is not retrievable with them.
- Learn2Reg LungCT (Hering et al., IEEE TMI 2023, test): TRE 1.75 mm from 10.24 (ConvexAdam 1.79, MEVIS 1.68); the
  leaderboard row read on 2026-10-04: corrfield 1.85.
- Learn2Reg AbdomenMRCT 0.76, AbdomenCTCT 0.49, HippocampusMR 0.72, CuRIOUS TRE 2.84 mm (same paper): task-specific
  masks and settings, not what this adapter runs.

## What could make the comparison unfair, or fail

1. Lung250M's landmark TRE is circular for corrField (it is scored against its own output) and favours every
   MIND-based method. corrField must not be ranked on that TRE; the vessel Dice of Lung250M and the manual landmarks of
   the other lung sets are independent.
2. It needs a lung mask of the fixed image, and is only as good as that mask: the keypoints are taken inside it, the
   rest of the field is extrapolated. LungCT_L2R, NLST and Lung250M ship one; LungDIRQA and POPI get the lung lobes of
   TotalSegmentator run on each image. LungDIRQA's were wrong until the corpus rebuilt them (see the end of this file).
3. Outside the mask the field is a thin-plate-spline extrapolation of the lung keypoints: organ Dice outside the lungs
   barely moves (LungCT_L2R case_001: 0.174 -> 0.183).
4. Everything is in voxels (search +-32 then +-8 voxels, patches, MIND step): the capture range in mm follows the voxel
   size (at least 1 mm, see Grids), anisotropic on thick slices.
5. GPU only, no tiling: 7.5-10.6 GB of VRAM on Lung250M volumes. At their own 0.7 mm, LungDIRQA's 512 x 512 scans
   (95 to 129 M voxels) ran out of 24 GB, every one of them; on the adapter's grid (Grids) they take 15 to 20 GB.
6. Run-to-run reproducibility on the GPU was not checked beyond the self-check, which gave the same values twice.
7. `seconds` covers the whole run.sh: Python and torch start-up, the NIfTI rewrite, the CLI, the conversion.

## Environment

`setup.sh` = clone + checkout `53598ca…` + link `venv` to `../convexadam_mind/venv` + `imbench check <method>` (GPU:
take the GPU lock around it). The authors' environment pins torch 1.10 and Python 3.9; the code runs unchanged on torch
2.14 and Python 3.14, with deprecation warnings only (`torch.meshgrid` without `indexing`).

## corrfield@l2r: the Learn2Reg organisers' baseline (tier 2)

`imbench run corrfield@l2r <dataset>` runs the organisers' own copy of corrField (`src_l2r/`,
https://github.com/MDL-UzL/L2R at `88475095`, `examples/basic_docker_examples/corrfield`) called as their
`run_corrfield.py` calls it:

    corrfield(fix, fix_mask, mov, 2.5, 150, 5, 1, 3, 0, 1, 1.4, 0.8, True, [16,8], [6,3], [2,1], [3,2], ['n','n'])

Against the default line: MIND sigma 0.8 for 1, the two stages composed where the Lung250M-4B copy adds them, the
backward matching on the moving image's intensities. The code imports `scipy.ndimage.interpolation`, a module SciPy
no longer has: the adapter aliases it to `scipy.ndimage` and changes nothing else.

Proofs. `imbench check corrfield@l2r`: 0.6 mm as written, 5 to 12 mm under every wrong reading. On the ten NLST
validation pairs its field lands on the task's public keypoints within 0.006 mm on every pair (2000 to 2500 keypoints
a pair): the keypoints are this baseline's output, and the run here is the organisers'.

| dataset | default line | `@l2r` | the challenge's row |
|---|---|---|---|
| L2R_LungCT, 3 validation pairs | 2.14 mm, SDlogJ in the lungs 0.056 | 2.12 mm, 0.055 | 1.75 mm, 0.05 on the test set |
| the ten NLST pairs with Lung250M's manual landmarks | 2.08 mm, 0.034 | 2.06 mm, 0.033 | 1.64 mm, 0.038 on the test set, other landmarks |

Outside the lungs the organisers' composition leaves large displacements at the volume's borders (SDlogJ of 4.0 over
the whole image, 21 % of folds): the challenge measures inside the lung mask, where the field is as smooth as the
default line's.

## LungDIRQA, and the grid rule (2026-10-10)

The first LungDIRQA line was worse than no registration: TRE 9.41 mm against 6.02, five of ten cases without a field.
Two causes, neither in corrField's settings:

1. The five cases on 512 x 512 grids (case19, 22, 25, 26, 30: 95 to 129 M voxels at 0.63 to 0.89 mm) failed on the
   RTX 3090: they do not fit 24 GB of VRAM (case19 rerun on the laptop's GPU: 21 GB in use when the CLI's first
   MIND-SSC call asked for 5 GB more). The Lung250M-4B scans corrField was set for are 13 to 23 M voxels: 1 mm, cropped
   to the lungs.
2. The corpus's lung masks were wrong (TotalSegmentator run on the raw files, which store HU + 1024, without the
   descriptor's offset): 4 to 2771 mL of lung an image instead of 3 to 8.5 L, Dice 0.00 to 0.53 with the lungs. corrField
   takes its keypoints inside the fixed mask and extrapolates the rest: case05, 09 and 17 ended farther than they
   started, and with a 12 mL mask (case19) the CLI ran past its 1800 s limit. A dataset fault: the corpus remade the
   masks and labels on HU on 2026-10-11.

The adapter now runs corrField at 1 mm or coarser (Grids, above) and, past 50 M voxels at 1 mm, coarser still (only
LungDIRQA case30, 78 M voxels at 1 mm, run at 1.16 mm). On the rebuilt LungDIRQA (laptop GPU): TRE 0.745 mm on all ten
cases against 6.02 without registration, every case closer (the worst, case25: 4.64 -> 1.50 mm), 15 to 19 GB of VRAM
on the 512 x 512 scans; Dice 0.330 against 0.271 (unranked). What the change does elsewhere:

| dataset | grid | TRE before -> after the change (identity) |
|---|---|---|
| L2R_NLST, 10 cases | unchanged (1.5 mm) | 0.4168 -> 0.4169 mm (9.70), every case within 0.0005 mm; `@l2r` still lands on its own keypoints (0.004 mm on 0101) |
| Lung250M, L2R_LungCT, L2R_ThoraxCBCT | unchanged (1 mm or coarser) | the same code path as before |
| POPI, 3 cases | gt 0.78 and ng 0.98 mm in-plane -> 1 mm; mm2 unchanged | 1.061 -> 1.074 mm (9.49): gt 0.82 -> 0.83, ng 1.24 -> 1.27, mm2 1.12 -> 1.12; Dice (unranked) 0.576 -> 0.569 |
| LUNA25 (no line yet) | 0.56 to 0.74 mm in-plane -> 1 mm | at their own grid 33 to 74 M voxels, several at or past 24 GB |

Where corrField fits at the native grid, the native grid is a few hundredths of a millimetre better (POPI above;
LungDIRQA case09 with the rebuilt fixed mask: 0.61 mm native, 0.64 mm at 1 mm), but at 47 to 59 M voxels the native runs
take 23 to 24 GB (the RTX 3090 rows of LungDIRQA's EMPIRE10 cases), and four of those five cases failed at the native
grid on the laptop's GPU, shared with another process.
`imbench check corrfield` passes through the new path (Proof 3).
