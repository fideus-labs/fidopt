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
(`"monomodal": true` in method.json): CT/CT and MR/MR, not CBCT (`"modalities"`). The moving image is brought onto the
fixed grid as it is before the filter, which expects one grid, as the notebook's images share one.

On MR pairs, the moving image's histogram is first matched to the fixed one's, as SimpleITK's two Demons examples do
(`Examples/DemonsRegistration1` and `2` of SimpleITK/SimpleITK, commit 9b49b9c): `HistogramMatchingImageFilter` with
1024 levels, 7 match points and the threshold at the mean intensity. Their documentation gives the reason: Demons
assumes "that the intensities of homologous points are equal", and matching "is relevant for registration of MR images
where the assumption is not valid. For other imaging modalities where the assumption is valid, such as CT, this step
is not necessary." CT pairs run without it, as in the notebook.

## Before and after the histogram matching (2026-10-10)

Until 2026-10-10 the MR images were compared on their own scales. In one Mindboggle-101 pair one image reaches 1.5
million and the other 500, and Demons did worse than no registration on four of the six MR datasets. Means over all the
test pairs:

| dataset (pairs) | metric | no registration | before | after |
|---|---|---|---|---|
| Mindboggle101 (10) | Dice / HD95 mm | 0.343 / 6.53 | 0.153 / 14.29 | **0.415 / 6.22** |
| L2R_HippocampusMR (60) | Dice / HD95 mm | 0.568 / 3.68 | 0.460 / 4.95 | **0.674 / 3.49** |
| BraTSReg (10) | landmark error mm | 6.36 | 6.47 | **4.91** |
| AFIDs (10) | landmark error mm | 2.92 | 3.23 | 3.43 |
| L2R_OASIS (19) | Dice / HD95 mm | 0.572 / 3.83 | 0.739 / 2.55 | **0.742 / 2.50** |
| LUMIR (10) | Dice / HD95 mm | 0.467 / – | 0.540 / 4.44 | **0.590 / 3.93** |

LUMIR has no "no registration" line yet; its Dice there is the one each row records before registration. The fields
are smoother too (SDlogJ 0.064 before, 0.022 after on Mindboggle101), and no label is lost. CT pairs run the same code
as before.

## Still worse than no registration: AFIDs and LiverDIRQA

On both, "no registration" is already the least-squares linear fit on the landmarks that are scored (PROTOCOL.md,
section 1), and the two images do not show the same anatomy at the same intensity, even after histogram matching:

- AFIDs pairs are whole heads of two subjects, scalp and neck included, some at 7 T. One global histogram cannot make
  up for a thicker scalp or a 7 T intensity bias. On one pair (sub-C027_sub-C033) matching even pulls the brain's
  intensities towards the scalp's: 2.5 mm without it, 6.3 mm with it.
- LiverDIRQA pairs are contrast-enhanced CTs of one patient, 12 to 1499 days apart. The stomach holds contrast in one
  scan and gas in the other, and the liver is not enhanced the same way. On case13 the coarsest level of the pyramid
  alone already leaves 5.6 mm, against 1.6 mm without registration. Matching the CT histograms as well brings the mean
  error from 4.50 to 3.67 mm, still above the 2.38 mm left without registration, so CT keeps the notebook's setting.

Other baselines do better than no registration on both (greedy 2.28 and 1.21 mm, deeds 2.24 and 1.41 mm).

## Checks

`imbench check demons` (2026-10-10, with the histogram matching, since the check passes two MR images): 0.53 mm on
the fixed grid, 0.42 mm on another grid; every wrong reading misses by 2.6 mm or more.

**2D** (2026-10-12). The notebook's code runs in 2D as it is. Demons compares one value a pixel: a colour or
multiband image is registered as the mean of its components. `imbench check demons` on the 2D colour pair (spacing
0.7 x 2.5 mm, index axes turned by 215 degrees, t = (5, -3) mm): 0.07 mm from t on the fixed grid, 0.09 mm on another
grid; every wrong reading misses by 3.4 mm or more. The modalities stay CT and MR, so it does not run on fundus
photographs: their illumination, colour and contrast change from one photograph to the next (FIRE's paper), which
Demons' equal-intensity assumption does not survive without an intensity matching nobody has written for them.
