"""Pancreas-CT with eight organs: one folder a pair of patients, from the collection's DICOM files
(doi.org/10.7937/K9/TCIA.2016.tNB1kqBU) and the multi-organ labels of Gibson et al. (zenodo.org/records/1169361).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

RAW receives each patient's CT series from TCIA's NBIA API, which needs no account, one folder a series (its UID from
the API's listing of the collection), and the record's label_tciapancreasct_multiorgan.tar.gz (version 1.0, 8,502,694
bytes), downloaded whole and checked against its MD5; the label file of each patient prepared is unpacked beside it,
label_tcia_multiorgan/label<patient>.nii.gz. It needs pydicom, SimpleITK and requests.

The labels exist for 43 of the collection's patients. Patient 0025 is left out: TCIA removed it in version 2 of the
collection, as the same scan as patient 0002, cropped otherwise. The 42 others are put in the order of
sha256("2026:PancreasCT8:PANCREAS_<patient>") and paired two by two in that order; a case is named
<fixed patient>_<moving patient>. The pool is these 21 pairs.

The CT is written as read, in Hounsfield units and 16 bits, with the geometry of its DICOM files. Each label file is
the same volume as its CT (the DICOM files were made from the NIfTI volumes with ITK, and the label files carry the same
grid, which is checked): its values are written unchanged as 8 bits on the CT's grid (1 spleen, 3 left kidney,
4 gallbladder, 5 oesophagus, 6 liver, 7 stomach, 11 pancreas, 14 duodenum).
"""
import hashlib
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import TCIA, download_file, tcia_series  # noqa: E402

LABELS = "https://zenodo.org/api/records/1169361/files/label_tciapancreasct_multiorgan.tar.gz/content"
LABELS_MD5 = "f27695d2f91c1642cfa077d1e768e6af"
SUBJECTS = ["0002", "0003", "0004", "0005", "0006", "0007", "0008", "0009", "0010", "0011", "0012", "0013", "0014", "0016",
            "0017", "0018", "0019", "0020", "0021", "0022", "0024", "0026", "0027", "0028", "0029", "0030", "0031", "0032",
            "0033", "0034", "0035", "0038", "0039", "0040", "0041", "0042", "0043", "0044", "0045", "0046", "0047", "0048"]
order = sorted(SUBJECTS, key=lambda p: hashlib.sha256(f"2026:PancreasCT8:PANCREAS_{p}".encode()).hexdigest())
PAIRS = [f"{fixed}_{moving}" for fixed, moving in zip(order[::2], order[1::2])]

if sys.argv[1] == "--pool":
    for case in PAIRS:
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
with urllib.request.urlopen(f"{TCIA}getSeries?Collection=Pancreas-CT&format=json", timeout=600) as response:
    series = {item["PatientID"].removeprefix("PANCREAS_"): item["SeriesInstanceUID"] for item in json.load(response)}
labels = tarfile.open(download_file(raw / "label_tciapancreasct_multiorgan.tar.gz", LABELS, LABELS_MD5))

for case in sys.argv[3:] or info["cases"] + info["development"]:
    if case not in PAIRS:
        raise SystemExit(f"{case}: not a case of this dataset (--pool)")
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    for side, patient in zip(("fixed", "moving"), case.split("_")):
        files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(tcia_series(raw, series[patient])))
        z = np.array([float(pydicom.dcmread(f, stop_before_pixels=True).ImagePositionPatient[2]) for f in files])
        assert np.allclose(np.diff(z), np.diff(z)[0], atol=1e-3), f"{patient}: uneven slices"
        image = sitk.ReadImage(files, sitk.sitkInt16)
        labels.extract(f"label_tcia_multiorgan/label{patient}.nii.gz", raw, filter="data")
        label = sitk.ReadImage(str(raw / "label_tcia_multiorgan" / f"label{patient}.nii.gz"))
        assert label.GetSize() == image.GetSize() and np.allclose(label.GetOrigin(), image.GetOrigin(), atol=1e-3) \
            and np.allclose(label.GetSpacing(), image.GetSpacing(), atol=1e-3) \
            and np.allclose(label.GetDirection(), image.GetDirection()), f"{patient}: the labels are not on the CT's grid"
        label = sitk.Cast(label, sitk.sitkUInt8)
        label.CopyInformation(image)
        sitk.WriteImage(image, str(folder / f"{side}_CT.nii.gz"), True)
        sitk.WriteImage(label, str(folder / f"{side}_labels.nii.gz"), True)
    print(case, flush=True)
