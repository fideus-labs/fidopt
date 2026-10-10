# SynthMorph baseline

`run.sh FIXED MOVING OUTDIR FIXED_MODALITY MOVING_MODALITY [FIXED_MASK] [MOVING_MASK]` writes `OUTDIR/DVF.nii.gz`.

## What it runs

FreeSurfer's `mri_synthmorph register` (Hoffmann et al.), at freesurfer commit 21b31bf (the last change to
`mri_synthmorph/`, 2026-02-23), with its defaults: regularisation 0.5, 7 integration steps, extent 256. The model is
`deform` alone, the deformable model of the joint one: every pair of the corpus is aligned already, and the tool's
help says the deformable model "assumes prior affine alignment". The network was trained on synthetic brain images, so
the method runs on brain MR only (`anatomy`, `modalities` in method.json).

## Installation

`setup.sh` rebuilds what the official image `freesurfer/synthmorph` holds, from its `Dockerfile.gpu`, without a
container tool (a rented GPU is often a container already): the script and its `synthmorph` package from FreeSurfer's
repository; the weights `synthmorph.deform.3.h5` (3.5 GB) from FreeSurfer's git-annex web store, checked against the
SHA256 in their annex key; TensorFlow 2.17.0 (the image's base) and the Dockerfile's pinned commits of pystrum, neurite,
surfa and voxelmorph, on Python 3.12 through uv, since TensorFlow 2.17 has no wheel for a newer Python.

## The field

SynthMorph saves "the transform from moving to fixed" as a displacement field on the fixed grid with three frames of
shifts along the RAS axes; `run.sh` negates the first two to read them along LPS. A network trained on brains has no
reason to register a synthetic volume, so the convention is proven on a real case:
`imbench check synthmorph --on Mindboggle101 HLN-12-10_NKI-TRT-20-12` (2026-10-09): Dice 0.524 as written, 0.377 for
the zero field, 0.288 to 0.400 under every wrong reading.
