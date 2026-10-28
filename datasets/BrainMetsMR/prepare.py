"""Pretreat-MetsToBrain-Masks: one folder a patient, from TCIA (doi.org/10.7937/6be1-r748).

    python prepare.py RAW OUT [BraTS-MET-nnnnn-000 ...]

RAW holds the collection's patient folders as its Aspera package delivers them (BraTS-MET-nnnnn-000/
BraTS-MET-nnnnn-000-<sequence>.nii.gz, version 1 of 2023-12-19): "Download" on the collection page is an IBM Aspera
faspex public link, no account, which Aspera Connect or IBM's free ascp receives, whole (1.7 GB) or one file at a time;
the package's Pretreat-MetsToBrain-Masks.sums holds the MD5 of every file. TCIA's NBIA API does not hold this
collection. A patient has five files: its T1 before contrast (t1n), its post-contrast T1 (t1c), its T2 (t2w), its FLAIR
(t2f) and its segmentation (seg).

For every patient, or the ones named, OUT/<patient> receives image.nii, the four sequences as one image of four
components a voxel in the order of the descriptor's channels, t1, t1c, t2, flair (the files t1n, t1c, t2w, t2f), their
values and pixel type untouched, and seg.nii.gz, the segmentation copied byte for byte. The provider registered every
series to the SRI24 atlas, resampled it to 1 mm and skull-stripped it, so the four sequences and the mask lie on one
grid (240 x 240 x 155) under one header, which the script checks; a patient whose mask holds no lesion would be left
out (none of the 200 is). image.nii is written uncompressed: fidopt build compresses it the same way every time.

Needs SimpleITK.
"""
import shutil
import sys
from pathlib import Path

import SimpleITK as sitk

SEQUENCES = ("t1n", "t1c", "t2w", "t2f")  # the channels t1, t1c, t2, flair, in this order

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
for patient in sys.argv[3:] or sorted(p.name for p in raw.glob("BraTS-MET-*") if p.is_dir()):
    images = [sitk.ReadImage(str(raw / patient / f"{patient}-{q}.nii.gz")) for q in SEQUENCES]
    mask = sitk.ReadImage(str(raw / patient / f"{patient}-seg.nii.gz"))
    assert all(i.IsSameImageGeometryAs(mask) and i.GetPixelID() == images[0].GetPixelID() for i in images), \
        f"{patient}: the sequences and the mask are not on one grid, or not of one pixel type"
    if not sitk.GetArrayViewFromImage(mask).any():
        print(patient, "left out: no lesion in its mask", flush=True)
        continue
    (out / patient).mkdir(parents=True, exist_ok=True)
    image = sitk.Compose(images)
    image.CopyInformation(images[0])
    sitk.WriteImage(image, str(out / patient / "image.nii"))
    shutil.copyfile(raw / patient / f"{patient}-seg.nii.gz", out / patient / "seg.nii.gz")
    print(patient, flush=True)
