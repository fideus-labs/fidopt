"""Mindboggle-101: one folder a pair of subjects, from the dataset's volume archives (osf.io/9ahyp, release 3).

    python prepare.py FOLDER OUT      FOLDER holds NKI-RS-22_volumes/, NKI-TRT-20_volumes/, MMRR-21_volumes/, Extra-18_volumes/

The pair is the skull-stripped brains of two subjects, each in its own space, with the manual cortical labels (DKT31
protocol, 62 regions). A subject enters one pair only. 73 of the 101 subjects are used:

- the 20 of OASIS-TRT-20 stay out: they are OASIS-1 subjects, which the Learn2Reg OASIS task trains on;
- NKI-TRT-20-5 and NKI-TRT-20-14 stay out: the same two people as NKI-RS-22-3 and NKI-RS-22-14;
- of Extra-18 only the twelve HLN-12 subjects are kept (the others are a template, twins and repeat scans).

The subjects are put in the order of sha256("2026:Mindboggle101:<subject>") and paired two by two in that order.

The dataset also gives every brain in MNI152 space. Those files are not used: for 14 of these subjects the label
volume there does not sit on its image (the left superior frontal gyrus lies at the back, on the right). The files
in each subject's own space are sound, which is checked here for every subject before it is written.
"""
import hashlib
import shutil
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

source, out = Path(sys.argv[1]), Path(sys.argv[2])


def sound(labels: sitk.Image) -> bool:
    """The left hemisphere on the patient's left, the frontal lobe at the front, the parietal lobe at the top (LPS)."""
    values = sitk.GetArrayViewFromImage(labels)
    centre = lambda ids: np.array(labels.TransformContinuousIndexToPhysicalPoint(np.argwhere(np.isin(values, ids)).mean(0)[::-1].tolist()))
    return (centre(range(1000, 2000))[0] > centre(range(2000, 3000))[0] and centre((1028, 2028))[1] < centre((1011, 2011))[1]
            and centre((1029, 2029))[2] > centre((1009, 2009))[2])


subjects = [p for group in ("NKI-RS-22", "NKI-TRT-20", "MMRR-21", "Extra-18") for p in (source / f"{group}_volumes").iterdir()
            if p.name.startswith(("NKI-RS-22-", "NKI-TRT-20-", "MMRR-21-", "HLN-12-")) and p.name not in ("NKI-TRT-20-5", "NKI-TRT-20-14")]
subjects.sort(key=lambda p: hashlib.sha256(f"2026:Mindboggle101:{p.name}".encode()).hexdigest())
for fixed, moving in zip(subjects[::2], subjects[1::2]):
    folder = out / f"{fixed.name}_{moving.name}"
    folder.mkdir(parents=True, exist_ok=True)
    for side, subject in (("fixed", fixed), ("moving", moving)):
        labels = sitk.Cast(sitk.ReadImage(str(subject / "labels.DKT31.manual.nii.gz")), sitk.sitkUInt16)  # stored as floats
        if not sound(labels):
            raise SystemExit(f"{subject.name}: the labels are not where the anatomy puts them")
        shutil.copyfile(subject / "t1weighted_brain.nii.gz", folder / f"{side}.nii.gz")
        sitk.WriteImage(labels, str(folder / f"{side}_labels.nii.gz"), True)
    print(folder.name, flush=True)
