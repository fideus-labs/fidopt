"""CHAOS CT (zenodo.org/records/3431873, version 1.03, CC BY-NC-SA 4.0): one folder a patient, its portal venous CT
and the liver drawn on it, from the training archive.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

RAW/CHAOS_Train_Sets.zip (891 MB) is downloaded from the record when it is not there, and checked against its MD5
either way; --pool reads only its member list, by HTTP range requests. It holds the MR part too, which CHAOS_MR reads.
Its CT part holds the 20 training patients, Train_Sets/CT/<n>/DICOM_anon/ (one DICOM file a slice, i<k>,0000b.dcm or
IMG-<series>-<k+1>.dcm) and Ground/liver_GT_<k>.png, the liver on the k-th DICOM file in name order (any value above
0). A case is patient n, named case<nn>; the pool is the 20. The 20 test patients' labels are withheld and their
archive is not read.

- image.nii.gz: the series as read (slices in the order of ImagePositionPatient), Hounsfield units as stored.
- labels.nii.gz: 1 where the PNG of each slice is above 0, the PNGs stacked in the order of their DICOM slices.

Needs SimpleITK, numpy and requests.
"""
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import download_file, open_zip

URL = "https://zenodo.org/api/records/3431873/files/CHAOS_Train_Sets.zip/content"
MD5 = "df21053002a1cc86df918a87da3b2c19"

pool = sys.argv[1] == "--pool"
out = Path(sys.argv[2])
archive = open_zip(URL if pool else download_file(Path(sys.argv[1]) / "CHAOS_Train_Sets.zip", URL, MD5))
patients = sorted({int(m[1]) for m in (re.match(r"Train_Sets/CT/(\d+)/", n) for n in archive.namelist()) if m})
assert len(patients) == 20, "the archive changed"
if pool:
    for patient in patients:
        (out / f"case{patient:02d}").mkdir(parents=True, exist_ok=True)
    sys.exit()

info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for case in sys.argv[3:] or info["cases"] + info["development"]:
    patient, folder = int(case[4:]), out / case
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive.extractall(tmp, [n for n in archive.namelist() if n.startswith(f"Train_Sets/CT/{patient}/")])
        source = Path(tmp) / "Train_Sets" / "CT" / str(patient)
        files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(source / "DICOM_anon"))  # sorted along the slice normal
        ct = sitk.ReadImage(files)
        sitk.WriteImage(ct, str(folder / "image.nii.gz"), True)
        rank = {name: k for k, name in enumerate(sorted(p.name for p in (source / "DICOM_anon").iterdir()))}
        ground = [source / "Ground" / f"liver_GT_{rank[Path(f).name]:03d}.png" for f in files]
        liver = np.stack([sitk.GetArrayFromImage(sitk.ReadImage(str(g))) for g in ground]) > 0
    labels = sitk.GetImageFromArray(liver.astype(np.uint8))
    labels.CopyInformation(ct)
    sitk.WriteImage(labels, str(folder / "labels.nii.gz"), True)
    print(case, ct.GetSize(), np.round(ct.GetSpacing(), 3).tolist(), f"liver {liver.sum() * np.prod(ct.GetSpacing()) / 1000:.0f} mL,",
          f"{np.median(sitk.GetArrayViewFromImage(ct)[liver]):.0f} HU inside", flush=True)
