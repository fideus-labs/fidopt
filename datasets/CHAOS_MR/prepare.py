"""CHAOS MR: one folder a patient, from the training archive (CHAOS_Train_Sets.zip of zenodo.org/records/3431873).

    python prepare.py CHAOS_Train_Sets.zip OUT

Each of the 20 training patients had a T1-DUAL (in-phase and opposed-phase echoes of one acquisition) and a T2-SPIR
series in one study, on a 1.5 T Philips scanner. The in-phase T1 is the fixed image, the T2-SPIR the moving one. The
liver, the right and left kidneys and the spleen were drawn on each sequence, one PNG a slice (Ground/, named after its
DICOM file), and the T1-DUAL drawing serves both of its echoes.

- Images: the series as read, written as NIfTI, nothing else changed.
- Labels: each sequence's PNG slices, stacked in the order of its DICOM slices on its grid, the grey levels of the
  archive's NOTES_PLEASE_READ.txt mapped to 1 liver (55 to 70), 2 right kidney (110 to 135), 3 left kidney (175 to 200)
  and 4 spleen (240 to 255).

The 20 test patients have no labels in the archive and are left out. Needs SimpleITK and numpy.
"""
import re
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

ORGANS = ((55, 70), (110, 135), (175, 200), (240, 255))  # liver, right kidney, left kidney, spleen
SERIES = {"fixed_T1_InPhase": "T1DUAL/DICOM_anon/InPhase", "moving_T2SPIR": "T2SPIR/DICOM_anon"}

archive, out = zipfile.ZipFile(sys.argv[1]), Path(sys.argv[2])
patients = sorted({int(m[1]) for m in (re.match(r"Train_Sets/MR/(\d+)/", n) for n in archive.namelist()) if m})
with tempfile.TemporaryDirectory() as tmp:
    for patient in patients:
        archive.extractall(tmp, [n for n in archive.namelist() if n.startswith(f"Train_Sets/MR/{patient}/")])
        folder, case = Path(tmp) / "Train_Sets" / "MR" / str(patient), out / f"case{patient:02d}"
        case.mkdir(parents=True, exist_ok=True)
        for name, series in SERIES.items():
            files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(folder / series))  # sorted along the slice normal
            image = sitk.ReadImage(files)
            sitk.WriteImage(image, str(case / f"{name}.nii.gz"), True)
            ground = folder / series.split("/")[0] / "Ground"
            grey = np.stack([sitk.GetArrayFromImage(sitk.ReadImage(str(ground / (Path(f).stem + ".png")))) for f in files])
            labels = np.zeros(grey.shape, np.uint8)
            for value, (low, high) in enumerate(ORGANS, 1):
                labels[(grey >= low) & (grey <= high)] = value
            result = sitk.GetImageFromArray(labels)
            result.CopyInformation(image)
            sitk.WriteImage(result, str(case / f"{name.split('_')[0]}_labels.nii.gz"), True)
        print(case.name, flush=True)
