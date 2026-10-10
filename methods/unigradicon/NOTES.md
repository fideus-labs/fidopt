# uniGradICON and multiGradICON

Validated 2026-09-29: every run reproduces the authors' own Learn2Reg board submissions case by case (Dice within about 0.01, NLST TRE within 0.03 mm, SDlogJ within 0.02); see validation/compare_boards.txt (compare_boards.py).

## Files

| file | role |
|---|---|
| `unigradicon/run.sh` | the adapter, for both models: `run.sh FIXED MOVING OUTDIR FIXED_MODALITY MOVING_MODALITY [FIXED_MASK] [MOVING_MASK]` |
| `multigradicon/run.sh` | `UGI_MODEL=multigradicon` + `unigradicon/run.sh` |
| `unigradicon/setup.sh` | recreates `venv/` from `requirements.txt`, downloads both weight files, checks their sha256 |
| `unigradicon/requirements.txt` | pip freeze of the validated venv, with the PyTorch cu130 index as extra index |
| `unigradicon/network_weights/{unigradicon1.0,multigradicon1.0}/Step_2_final.trch` | official release assets (280 MB each) |
| `unigradicon/venv/` | Python 3.14.4 venv, 7.9 GB (torch + CUDA 13 wheels) |

## Convention proof

`imbench check unigradicon` (and `multigradicon`) passes with the moving image on the fixed grid (0.06 mm from the
known translation) and fails with it on the other grid of the synthetic pair. The networks take each image in its own
voxel frame, and that grid is rotated and axis-permuted against the fixed one, which no training pair is: it is a limit
of the method on such a pair, not a wrong convention. Their proof is the real case,
`imbench check unigradicon --on OASIS <case>` (an oblique, axis-permuted direction): on `_0046_MR1__0047_MR1` the
field as written gives a Dice of 0.780, the zero field 0.579, every wrong reading less.
In the benchmark these methods are only given pairs on one grid: the three datasets whose images came on different
grids are those the corpus aligns rigidly, which brings the moving image onto the fixed grid.

## Lung protocol (decided 2026-10-04)

On lung CT pairs both models also run with `UGI_MASKS=1` (the methods `unigradicon_lungmask` and
`multigradicon_lungmask`): each image is multiplied by its lung mask, as in the authors' Learn2Reg lung submissions
(NLST without instance optimisation: 1.26 mm with masks, 2.81 mm without; board 1.25 mm). Where a dataset has no lung
mask, the corpus holds the TotalSegmentator lung lobes of each image. Everywhere else: the CLI's default, no mask.
The settings of every method are summarised in `../../PROTOCOL.md`.
