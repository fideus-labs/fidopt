# ANTs SyN baseline (the Learn2Reg organisers' configuration, on the official binaries)

`imbench run ants <dataset>` runs `run.sh FIXED MOVING OUTDIR FIXED_MOD MOVING_MOD [FMASK] [MMASK]`,
which writes `OUTDIR/DVF.nii.gz`: the fixed->moving displacement on the fixed grid, float32, 3 components (2 in 2D), mm, ITK/LPS
world axes (a fixed point x maps to x + u(x) in the moving image, what `sitk.DisplacementFieldTransform` expects).

## Files

| file | what |
|---|---|
| `run.sh` | the adapter: two ANTs commands, and the I/O venv to read the image's dimension and to average a colour image's components |
| `setup.sh` | downloads the release binaries (sha256 checked), creates `venv/` for the self-check, then runs it |
| `requirements.txt` | the three pins of the self-check venv (numpy, scipy, SimpleITK) |
| `ants-2.6.5/` | ANTs 2.6.5 (`2.6.5-gfdce4d2`, compiled 2026-01-14), the `ants-2.6.5-ubuntu-24.04-X64-gcc.zip` asset of https://github.com/ANTsX/ANTs/releases/tag/v2.6.5 (Apache-2.0), sha256 `9f6a2c8881d6c94ea17171c0502e55cb898ad9afd50e4e23fde9a8c0997aa04b` |

## The configuration, and where it comes from

The Learn2Reg 2024 organisers' ANTs baseline for LUMIR
(https://github.com/JHU-MedImage-Reg/LUMIR_L2R, "SyN (ATNs)/Infer_SyN.py") is
`ants.registration(fixed, moving, "antsRegistrationSyN[so]", syn_metric="CC", reg_iterations=(200, 200, 200))`. For
that transform ANTsPy ignores both keyword arguments and builds one antsRegistration command (ANTsPy's
`ants/registration/registration.py`). ANTsPy has no wheel for Python 3.14, so `run.sh` writes that command out:

    antsRegistration --dimensionality 3 -r Identity --output out --transform SyN[0.2,3,0] --metric CC[F,M,1,2]
      --convergence [100x70x50x20,1e-6,10] --shrink-factors 8x4x2x1 --smoothing-sigmas 3x2x1x0vox -x [NA,NA]
      --random-seed 1 --float 1 --write-composite-transform 0
    antsApplyTransforms -d 3 -r F -t out<n>Warp.nii.gz -o DisplacementField[DVF.nii.gz] --float 1

SyN alone from the identity: every pair of the corpus is already aligned. Cross-correlation of radius 2 whatever the
modalities, no intensity winsorisation, single precision. `--random-seed` is the one setting added; threads come from
`OMP_NUM_THREADS` through `ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS`.

**Until 2026-10-09 the adapter ran `antsRegistrationSyN.sh -t so`**, the script ANTsPy recreates. It differs from the
organisers' call in three settings: double precision, intensities winsorised at [0.005, 0.995], and for an image with
a side above 256 voxels a five-level schedule (100x100x70x50x20 at shrink 10x6x4x2x1). Checked on three pairs, the two
give the same result within ANTs' own run-to-run spread (two runs of one AbdomenCTCT pair differ by 0.008 of Dice):

| pair | script: Dice, landmark error, time, memory | organisers' call |
|---|---|---|
| L2R_OASIS 0395_0000_0396_0000 | 0.8053, 213 s | 0.8060, 220 s |
| L2R_OASIS 0396_0000_0397_0000 | 0.7448, 217 s | 0.7453, 226 s |
| L2R_ThoraxCBCT 0011_0001_0011_0000 (390 x 280 x 300) | 0.616, 5.18 mm, 1267 s, 17.6 GB | 0.610, 5.18 mm, 1186 s, 8.8 GB |

So the rows already computed with the script are kept, and the time is not a matter of configuration: SyN with a
cross-correlation window of 5 x 5 x 5 voxels at full resolution, on the CPU, costs in proportion to the voxels, about
4 minutes for a brain of 7 M voxels and 20 to 30 for a CBCT or an ultrasound volume of 30 M (FireANTs runs the same
algorithm on a GPU in under a minute).

Grids: ANTs works in physical space (ITK), so oblique, anisotropic and different grids are passed as they are, `.mha`
included.

## Conversion to the benchmark's DVF, and its proof

None by hand: `antsApplyTransforms -o DisplacementField[...]` composes ANTs' two forward transforms (the SyN warp, then
the affine) into one displacement field on the fixed grid, in ITK's own convention (mm, LPS, fixed -> moving), and
`--float 1` writes it in float32.

Proof 1, the real scorer (`imbench check ants --on <dataset> <case>`): the label Dice with the scorer's own
warp, for the field as written and for wrong readings of it.

| case | chosen | negated | components reversed | negated + reversed | RAS axes | zero field |
|---|---|---|---|---|---|---|
| HippocampusMR pair_0201_0260 | **0.818** | 0.188 | 0.376 | 0.480 | 0.617 | 0.506 |
| AbdomenCTCT pair_0001_0004 | **0.387** | 0.136 | 0.145 | 0.176 | 0.131 | 0.205 |
| AbdomenMRCT case_0001 | **0.781** | 0.357 | 0.606 | 0.422 | 0.429 | 0.563 |

Proof 2, `imbench check ants`: oblique, axis-permuted direction, spacing (0.7, 1.1, 2.5) mm, moving
shifted by t = (5, -3, 1.5) mm in LPS. Median u = (5.00, -3.00, 1.50) with the moving on the fixed grid and
(4.99, -3.02, 1.50) with the moving on an axis-aligned 1 mm grid: 0.00 and 0.02 mm from t. Wrong readings miss t by
12.0 mm (negated), 4.9 (components reversed), 11.7 (RAS axes), 8.4 (direction ignored), 8.7 (spacing reversed),
2.9 (spacing ignored).

**2D** (2026-10-12). A 2D pair runs the same two commands with `--dimensionality 2` and `-d 2`. SyN's metric reads
one value a pixel: a colour or multiband image (a fundus photograph) is first written as the mean of its components,
where ANTs alone would read ITK's luminance without saying so. `imbench check ants` on the 2D colour pair (spacing
0.7 x 2.5 mm, index axes turned by 215 degrees, t = (5, -3) mm): 0.05 mm from t on the fixed grid, 0.12 mm on another
grid; every wrong reading misses by 3.4 mm or more.

## Validation through the benchmark's scorer (CPU, 8 threads)

| dataset, cases | Dice before -> after | negative Jacobians / in the body | SDlogJ | seconds | peak RAM |
|---|---|---|---|---|---|
| HippocampusMR, first 10 | 0.601 -> 0.756 (0.572-0.819) | 0 % / 0 % | 0.067 | 7.7 | 0.2 GB |
| AbdomenCTCT pair_0001_0004 | 0.205 -> 0.395 | 0 % / 0 % | 0.066 | 303 | 4.6 GB |
| AbdomenMRCT case_0001 | 0.563 -> 0.781 | 0 % / 0 % | 0.099 | 289 | 3.5 GB |

Two runs of the same AbdomenCTCT pair gave 0.387 and 0.395: multi-threaded ANTs is not bitwise reproducible, even with a fixed seed.

Published ANTs numbers:

- Inter-patient abdominal CT (Xu et al., IEEE TBME 2016, quoted in the deeds README): ANTS-MI 38.0 % spleen, 63.5 %
  liver, 12.9 % pancreas, below NiftyReg and deeds on every organ. Here 0.395 on one AbdomenCTCT pair, between
  NiftyReg (0.376) and deeds (0.438) on the same pair.
- AbdomenMRCT (anatomix, ICLR 2025, arXiv 2411.02372): ANTs with mutual information, about 0.48 median Dice (read from
  a figure through the paper's HTML; their ANTs was tuned by hand on validation pairs and is not this script).
- HippocampusMR: no published ANTs row found; here 0.756 on 10 pairs, level with NiftyReg (0.757; published 0.76).
- EMPIRE10 (FireANTs, arXiv 2404.01249): ANTs takes 6 h 14 min per case in their setting. LUMIR: ANTs SyN is one of
  the organisers' baselines.

## What could make the comparison unfair, or fail

1. One default setting everywhere. Papers that compare to "ANTs SyN" use many variants (SyNOnly with mean squares,
   SyNCC, mutual information for multimodal pairs, hand-tuned iterations); this is the documented default script.
2. The SyN stage uses cross-correlation whatever the modalities: it is not the multimodal recipe (MR/CT, CBCT/CT).
3. The initial alignment is by intensity centre of mass: a zero-mean volume starts wrong (the first synthetic volume
   of the self-check, since made non-negative). The CT cases above, in HU, registered normally.
4. Runtime: about 5 min for an abdominal pair on 8 threads, against 30-60 s for deeds and NiftyReg; the large lung
   volumes will take much longer (EMPIRE10: hours in the FireANTs paper). CPU only.
5. Memory: in single precision about 270 bytes per voxel (8.8 GB for 33 M voxels); the script's double precision took
   twice that.
6. Rejected: 2D images and multi-channel moving images (`-d 3` on a scalar pair).
7. `seconds` covers both commands. The binaries are the Ubuntu 24.04 build (glibc 2.39).

## Environment

`setup.sh` = download the release zip + sha256 check + unzip into `ants-2.6.5/` + `python3 -m venv --clear venv` +
`pip install -r requirements.txt` + `imbench check <method>` (about 2 min on 8 threads). `run.sh` puts
`ants-2.6.5/bin` on `PATH` and `ants-2.6.5/lib` on `LD_LIBRARY_PATH`.
