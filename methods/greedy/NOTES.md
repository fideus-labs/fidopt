# greedy baseline

`run.sh FIXED MOVING OUTDIR FIXED_MODALITY MOVING_MODALITY [FIXED_MASK] [MOVING_MASK]` writes `OUTDIR/DVF.nii.gz`.

## What it runs

greedy (Paul Yushkevich, PICSL, University of Pennsylvania; the registration engine of ITK-SNAP), from the authors'
wheel `picsl_greedy` 1.4.0.3, which carries the binary. The command is the deformable step of greedy's Quick Start
(greedy.readthedocs.io): `greedy -d 3 -m NCC 2x2x2 -i fixed moving -n 100x50x10 -o warp`, with every other option at
its default (smoothing 1.732 and 0.7071 voxels, step 1). The Quick Start runs it after an affine step; the corpus's
pairs are already aligned, so the deformable step runs alone, as for every method. Across two modalities the metric
is NMI, which greedy's documentation gives for that case; the window of NCC assumes one modality.

greedy writes its warp as an ITK displacement image on the fixed grid, in mm along the LPS axes: it is the
benchmark's field as it is. `imbench check greedy` (2026-10-09): 0.05 mm on the fixed grid, 0.11 mm on another grid;
every wrong reading misses by 2.9 mm or more.

No official citation is given by the tool; the reference its users cite is Yushkevich et al., Alzheimer's & Dementia
12(7S), 2016 (IC-P-174).
