"""UltraCortex: one folder a pair of subjects, from the dataset's derivatives on OpenNeuro (ds005216, version 1.1.0).

    python prepare.py FOLDER OUT      FOLDER holds derivatives/skullstrips/ and derivatives/manual_segmentation/ of
                                      ds005216 (openneuro.org, or s3://openneuro.org/ds005216/ without an account)

The pair is the skull-stripped 9.4 T T1 of two subjects (the dataset's SynthStrip derivative), each in its own space,
with the manual segmentation of each one: the cerebral cortex and white matter of each hemisphere (labels 2, 3, 41,
42). Only the 12 subjects that have a manual segmentation are used, each with its first session, the one segmented;
a subject enters one pair only, so 12 subjects make six pairs. The files are copied as they are.

The subjects are put in the order of sha256("2026:UltraCortex:<subject>") and paired two by two in that order.
"""
import hashlib
import shutil
import sys
from pathlib import Path

source, out = Path(sys.argv[1]) / "derivatives", Path(sys.argv[2])

subjects = sorted((p.name.split("_")[0] for p in (source / "manual_segmentation").glob("sub-*_ses-1_seg.nii")),
                  key=lambda s: hashlib.sha256(f"2026:UltraCortex:{s}".encode()).hexdigest())
for fixed, moving in zip(subjects[::2], subjects[1::2]):
    folder = out / f"{fixed}_{moving}"
    folder.mkdir(parents=True, exist_ok=True)
    for side, subject in (("fixed", fixed), ("moving", moving)):
        shutil.copyfile(source / "skullstrips" / f"{subject}_ses-1_skullstrip.nii", folder / f"{side}_skullstrip.nii")
        shutil.copyfile(source / "manual_segmentation" / f"{subject}_ses-1_seg.nii", folder / f"{side}_seg.nii")
    print(folder.name, flush=True)
