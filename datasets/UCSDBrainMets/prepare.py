"""UCSD-BMETS-Longitudinal: one folder a patient, from TCIA (doi.org/10.7937/5ejb-9g94).

    python prepare.py RAW OUT [BMETSnnnn ...]

RAW holds the dataset's examination folders (BMETSnnnn_YY/BMETSnnnn_YY-<sequence>.nii.gz), from the collection's
Aspera package ("Download" on the collection page: an IBM Aspera public link, no account, which Aspera Connect or IBM's
free ascp fetches, one file at a time if need be). Only the T1c and the segmentation of the first two timepoints are
read. A patient's pair is its first timepoint (fixed) and its second (moving), every patient has both; all of them, or
the ones named. The files are copied as they are: the provider already registered every series to the first
timepoint's T1c and resampled it onto that image's grid, so the two images and their segmentations share one grid.
The segmentations (fixed_seg, moving_seg) are the other label set "lesion", shown and never ranked.

The brain structures that complete the labels are made afterwards by labels.py.
"""
import shutil
import sys
from pathlib import Path

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
patients = sys.argv[3:] or sorted({p.name[:9] for p in raw.glob("BMETS*_02")})
for patient in patients:
    folder = out / patient
    folder.mkdir(parents=True, exist_ok=True)
    for side, timepoint in (("fixed", "01"), ("moving", "02")):
        for sequence in ("t1c", "seg"):
            shutil.copyfile(raw / f"{patient}_{timepoint}" / f"{patient}_{timepoint}-{sequence}.nii.gz", folder / f"{side}_{sequence}.nii.gz")
    print(patient, flush=True)
