# BrainMorph baseline

`run.sh FIXED MOVING OUTDIR FIXED_MODALITY MOVING_MODALITY [FIXED_MASK] [MOVING_MASK]` writes `OUTDIR/DVF.nii.gz`.

## What it runs

BrainMorph (Wang et al., MELBA 2025), a keypoint network trained on more than 100,000 brain MR images, called as the
LUMIR organisers call it in Learn2Reg 2024 (`LUMIR_L2R/BrainMorph/infer_BrainMorph.py`): `scripts/register.py
--num_keypoints 512 --variant H --list_of_aligns tps_0`, the largest model and thin-plate splines through the keypoints
with no regularisation. The H model was dropped from the authors' later commits, so the repository is checked out at
the commit of that date (106b029, 2024-05-23), with its dependencies at versions of that date; keymorph imports
scikit-image, h5py and PyYAML without declaring them, and they are added. Brain MR only (method.json).

## The field

BrainMorph brings each image to RAS, 1 mm and a centred 256^3 box (torchio `ToCanonical`, `Resample(1)`,
`CropOrPad`). `run.sh` puts both images on one such box around the fixed image first, so those transforms change
nothing, reads the saved `grid_sample` grid of the fixed box as moving voxel indices (axes reversed, align_corners),
turns it into millimetres along LPS, and resamples it onto the fixed grid.

Checked on Mindboggle-101 HLN-12-10_NKI-TRT-20-12 (2026-10-09, on the CPU): the moving image sampled through that
reading of the grid matches BrainMorph's own aligned image (correlation 0.9992; 0.73 without the axis reversal), and
every wrong reading of the written field scores lower (Dice 0.33 to 0.35). On that affine-aligned pair BrainMorph itself
gains little: image correlation with the fixed image 0.877 before, 0.886 after; Dice 0.373 against 0.377 unregistered.
The LUMIR organisers list BrainMorph among their baselines but publish no row for it.
