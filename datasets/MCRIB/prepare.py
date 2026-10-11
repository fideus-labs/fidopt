"""M-CRIB: one folder a pair of neonates, from the atlas's OSF projects (CC BY 4.0).

    python prepare.py FOLDER OUT      FOLDER holds M-CRIB_2.0/ and M-CRIB-WM/, with the files as OSF names them:
                                      from osf.io/4vthr (M-CRIB 2.0), M-CRIB_P01_T2.nii.gz ... (folder "M-CRIB
                                      preprocessed T2") and M-CRIB_2-0_P01_parc.nii.gz ... ("M-CRIB 2.0
                                      parcellations"); from osf.io/mnwv9 (M-CRIB-WM), M-CRIB-WM_P01_parc_smallrange.nii.gz
                                      ... ("M-CRIB-WM parcellations")

The pair is the T2 of two term neonates as the authors preprocessed it (bias corrected, skull-stripped, aligned on the
AC-PC line, resampled to 0.63 mm), each in its own space, with the manual M-CRIB 2.0 parcellation of each (94 regions,
FreeSurfer's numbering) and its manual M-CRIB-WM white matter parcellation (54 regions, numbered 94 to 147: the other
label set "wm", shown and never ranked). All three are on the image's grid. The images and the M-CRIB 2.0 labels are
copied as they are. The white matter labels are written as 8-bit; P01's file also holds 2 voxels of 192, the corpus
callosum of M-CRIB 2.0 in the other numbering, which are set to background.

The ten subjects are put in the order of sha256("2026:MCRIB:<subject>") and paired two by two in that order: five
pairs, each subject in one.
"""
import hashlib
import shutil
import sys
from pathlib import Path

import SimpleITK as sitk

source, out = Path(sys.argv[1]), Path(sys.argv[2])

subjects = sorted((f"P{i:02d}" for i in range(1, 11)), key=lambda s: hashlib.sha256(f"2026:MCRIB:{s}".encode()).hexdigest())
for fixed, moving in zip(subjects[::2], subjects[1::2]):
    folder = out / f"{fixed}_{moving}"
    folder.mkdir(parents=True, exist_ok=True)
    for side, subject in (("fixed", fixed), ("moving", moving)):
        shutil.copyfile(source / "M-CRIB_2.0" / f"M-CRIB_{subject}_T2.nii.gz", folder / f"{side}_T2.nii.gz")
        shutil.copyfile(source / "M-CRIB_2.0" / f"M-CRIB_2-0_{subject}_parc.nii.gz", folder / f"{side}_labels.nii.gz")
        wm = sitk.ReadImage(str(source / "M-CRIB-WM" / f"M-CRIB-WM_{subject}_parc_smallrange.nii.gz"))
        sitk.WriteImage(sitk.Cast(sitk.Mask(wm, (wm >= 94) & (wm <= 147)), sitk.sitkUInt8), str(folder / f"{side}_wm.nii.gz"), True)
    print(folder.name, flush=True)
