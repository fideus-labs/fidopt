# Demons baseline

`run.sh FIXED MOVING OUTDIR FIXED_MODALITY MOVING_MODALITY [FIXED_MASK] [MOVING_MASK]` writes `OUTDIR/DVF.nii.gz`.

## What it runs

ITK's `FastSymmetricForcesDemonsRegistrationFilter` through SimpleITK 2.5.6, exactly as SimpleITK's own Demons
notebook runs it (`Python/66_Registration_Demons.ipynb` of InsightSoftwareConsortium/SimpleITK-Notebooks, commit
190ad08, Apache-2.0): 20 iterations, the displacement field smoothed with a standard deviation of 2, a pyramid shrunk
by 4 then 2 and smoothed by 8 then 4 mm, then the full resolution. The notebook's two functions,
`smooth_and_resample` and `multiscale_demons`, are copied in `run.sh` verbatim (docstrings left out). That notebook
registers POPI lung CT, a dataset of this corpus: its settings are the tutorial's, not tuned on our test pairs.

Demons drives the deformation by the difference of intensities, so it is run on pairs of one modality only
(`"monomodal": true` in method.json): CT/CT and MR/MR. The moving image is brought onto the fixed grid as it is before
the filter, which expects one grid, as the notebook's images share one.

`imbench check demons` (2026-10-09): 0.18 mm on the fixed grid, 0.38 mm on another grid; every wrong reading misses by
2.8 mm or more.
