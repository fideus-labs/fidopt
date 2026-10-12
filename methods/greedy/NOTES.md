# greedy baseline

`run.sh FIXED MOVING OUTDIR FIXED_MODALITY MOVING_MODALITY [FIXED_MASK] [MOVING_MASK]` writes `OUTDIR/DVF.nii.gz`.

## What it runs

greedy (Paul Yushkevich, PICSL, University of Pennsylvania; the registration engine of ITK-SNAP), from the authors'
wheel `picsl_greedy` 1.4.0.3, which carries the binary. The command is the deformable step of greedy's Quick Start as
first written (docs/quick_start.rst at abef638, 2019): `greedy -d 3 -m NCC 2x2x2 -i fixed moving -n 100x50x10 -o warp`,
with every other option at its default (smoothing 1.732 and 0.7071 voxels, step 1). The Quick Start runs it after an
affine step (`-it affine.mat`) and also writes an inverse warp (`-oinv`); the corpus's pairs are already aligned, so the
deformable step runs alone, as for every method, and no inverse is needed.

## Why not the Quick Start's current command

Since docs commit 9c23204 (2021-03-29, the current greedy.readthedocs.io) the Quick Start's deformable command is
`greedy -d 3 -m WNCC 2x2x2 -i fixed moving -it affine.mat -o warp -oinv inverse_warp -sv -n 100x50x10`: weighted NCC
and the stationary velocity (log-Demons) mode. Both commands were run on ten datasets (2026-10-10, means over the test
pairs; the 2019 numbers of the first six are the published rows, which a local re-run of Hippocampus and Mindboggle
repeats within 0.002 of Dice):

| dataset (pairs) | metric | no registration | 2019 command | 2021 command |
|---|---|---|---|---|
| L2R_HippocampusMR (60) | Dice / HD95 mm | 0.568 / 3.68 | **0.750 / 3.04** | 0.733 / 3.32 |
| Mindboggle101 (10) | Dice / HD95 mm | 0.343 / 6.53 | **0.576** / 5.73 | 0.541 / 5.72 |
| LungDIRQA (5 of 10) | landmark error mm | 7.95 | **3.02** | 3.11 |
| POPI (3) | landmark error mm | 9.49 | 1.63 | **1.10** |
| AMOS_CTCT (10) | Dice / HD95 mm | 0.256 / 36.5 | **0.323 / 34.95** | 0.318 / 34.99 |
| LiverDIRQA (10) | landmark error mm | 2.38 | 1.21 | **1.10** |
| L2R_ThoraxCBCT (6) | Dice / landmark error mm | 0.345 / 10.75 | 0.588 / **5.01** | 0.588 / 5.09 |
| SynthRAD_CBCTCT (10) | Dice / HD95 mm | 0.796 / 8.52 | 0.858 / 7.01 | **0.861 / 6.64** |
| SynthRAD2025_CBCTCT (10) | Dice / HD95 mm | 0.648 / 10.26 | **0.738 / 9.34** | 0.735 / 9.50 |
| SynthRAD_BrainCBCTCT (10) | Dice / HD95 mm | 0.581 / 12.07 | **0.614 / 11.57** | 0.610 / 11.68 |

Both beat no registration everywhere. The 2021 command is better on POPI and LiverDIRQA, worse on the two brain MR
datasets, and level elsewhere. It folds more (up to 3e-3 of the voxels, against 1e-4 at most; its SDlogJ is lower on
MR, higher on most CT) and takes 1.7 times the memory: on LungDIRQA one pair passed 32 GB, and by the same ratio the
four pairs left would have needed 30 to 41 GB, against 24 GB at most for the 2019 command. It is not better overall,
so the 2019 command stays.

## One intensity space

greedy runs on pairs of one intensity space only (`"monomodal": true` in method.json): CT/CT, CT/CBCT and MR/MR, a
CBCT counting as a CT on another scale. Its reference (docs/reference.rst) has three metrics: SSD, for one modality on
one scale; NCC, "robust to noise and intensity differences"; and NMI, for intensity spaces that are "very different,
e.g., registering T1-MRI to T2-MRI", which "does not work very well for deformable registration, better for
affine/rigid".

Until 2026-10-10 every pair of two modality names went to NMI, and greedy did worse than no registration on seven
datasets, all of two modalities. A CBCT is a CT on another scale (the SynthRAD pelvis CBCTs start at 0 where the CT
starts at -1024), which NCC tolerates, so those pairs now use NCC:

| dataset (pairs) | metric | no registration | NMI, before | NCC, after |
|---|---|---|---|---|
| SynthRAD_CBCTCT (10) | Dice / HD95 mm | 0.796 / 8.52 | 0.722 / 12.32 | **0.858 / 7.01** |
| SynthRAD2025_HN_CBCTCT (10) | Dice / HD95 mm | 0.683 / 6.75 | 0.636 / 8.15 | **0.745 / 6.31** |
| L2R_ThoraxCBCT (6) | Dice / HD95 mm / landmark error mm | 0.345 / 57.9 / 10.75 | 0.572 / 52.3 / 5.32 | **0.588** / 56.1 / **5.01** |
| SynthRAD2025_CBCTCT (10) | Dice / HD95 mm | 0.648 / 10.26 | 0.703 / 9.79 | **0.738 / 9.34** |
| SynthRAD_BrainCBCTCT (10) | Dice / HD95 mm | 0.581 / 12.07 | 0.585 / 11.32 | **0.614** / 11.57 |

On MR/CT and US/MR pairs nothing greedy's documentation offers did better than no registration, so greedy is not run
there:

| dataset (pairs) | metric | no registration | NMI | NMI, `-sv` | NMI, `-e 0.5` | NMI on the dataset's masks |
|---|---|---|---|---|---|---|
| SynthRAD_BrainMRCT (10) | Dice | 0.789 | 0.704 | 0.770 | 0.762 | 0.659 |
| muRegPro (10) | landmark error mm | 5.28 | 6.55 | 5.59 | 5.42 | no mask (`-sv -e 0.5`: 5.31) |
| RESECT (first 4) | landmark error mm | 5.02 | 6.48 | | | 6.63 |

## The field

greedy writes its warp as an ITK displacement image on the fixed grid, in mm along the LPS axes: it is the
benchmark's field as it is. It rounds the saved warp to 0.1 voxel (`-wp`, default 0.1): the few folded voxels in its
rows come from that rounding (`-wp 0` gives none on three Hippocampus pairs, with the same Dice and SDlogJ).

`imbench check greedy` (2026-10-11): 0.03 mm on the fixed grid, 0.11 mm on another grid; every wrong reading misses by
2.9 mm or more. On a real pair (`--on L2R_ThoraxCBCT 0011_0001_0011_0000`) the field as written gives a Dice of 0.577,
every wrong reading 0.42 or less, no registration 0.263.

**2D** (2026-10-12). A 2D pair runs the same command with `Greedy2D`, `-d 2` and a 2x2 window. greedy reads a colour
or multiband image as the multi-component image it is: its metrics weigh and sum the components
(`MultiComponentImageMetricBase`), so no conversion is made. `imbench check greedy` on the 2D colour pair (spacing
0.7 x 2.5 mm, index axes turned by 215 degrees, t = (5, -3) mm): 0.08 mm from t on the fixed grid, 0.03 mm on another
grid; every wrong reading misses by 3.4 mm or more.

No official citation is given by the tool; the reference its users cite is Yushkevich et al., Alzheimer's & Dementia
12(7S), 2016 (IC-P-174).
