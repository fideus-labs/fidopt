"""CHAOS MR: one folder a patient, from the training archive (CHAOS_Train_Sets.zip of zenodo.org/records/3431873,
version 1.03, 890,771,694 bytes), read by HTTP ranges.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Each of the 20 training patients had a T1-DUAL (in-phase and opposed-phase echoes of one acquisition) and a T2-SPIR
series in one study, on a 1.5 T Philips scanner. The in-phase T1 is the fixed image, the T2-SPIR the moving one. The
liver, the right and left kidneys and the spleen were drawn on each sequence, one PNG a slice (Ground/, named after its
DICOM file), and the T1-DUAL drawing serves both of its echoes.

- Images: the series as read, written as NIfTI, nothing else changed.
- Labels: each sequence's PNG slices, stacked in the order of its DICOM slices on its grid, the grey levels of the
  archive's NOTES_PLEASE_READ.txt mapped to 1 liver (55 to 70), 2 right kidney (110 to 135), 3 left kidney (175 to 200)
  and 4 spleen (240 to 255).

The pool is the 20 training patients of MR, case<NN> after the archive's folder Train_Sets/MR/<N>: the 20 test patients
have no labels in the archive and are left out. Only the members of the patients asked for are downloaded, into RAW,
and zipfile checks each one's CRC. Needs SimpleITK, numpy and requests.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL = "https://zenodo.org/api/records/3431873/files/CHAOS_Train_Sets.zip/content"
SIZE = 890771694

ORGANS = ((55, 70), (110, 135), (175, 200), (240, 255))  # liver, right kidney, left kidney, spleen
SERIES = {"fixed_T1_InPhase": "T1DUAL/DICOM_anon/InPhase", "moving_T2SPIR": "T2SPIR/DICOM_anon"}

archive = open_zip(URL)
if archive.fp.raw.size != SIZE:
    raise SystemExit("CHAOS_Train_Sets.zip is not the archive pinned")
patients = sorted({int(m[1]) for m in (re.match(r"Train_Sets/MR/(\d+)/", n) for n in archive.namelist()) if m})
if sys.argv[1] == "--pool":
    for patient in patients:
        (Path(sys.argv[2]) / f"case{patient:02d}").mkdir(parents=True, exist_ok=True)
    sys.exit()
raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((Path(__file__).resolve().parent / "dataset.json").read_text())
for patient in (int(name.removeprefix("case")) for name in sys.argv[3:] or info["cases"] + info["development"]):
    archive.extractall(raw, [n for n in archive.namelist() if n.startswith(f"Train_Sets/MR/{patient}/")])
    folder, case = raw / "Train_Sets" / "MR" / str(patient), out / f"case{patient:02d}"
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
