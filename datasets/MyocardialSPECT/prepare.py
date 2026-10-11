"""Myocardial perfusion scintigraphy image database (PhysioNet, version 1.0.0): one folder a pair of patients.

    python prepare.py SOURCE OUT [PAIR ...]

SOURCE is the dataset's folder (DICOM/, NIfTI/ and SHA256SUMS.txt, from the ZIP of
physionet.org/content/myocardial-perfusion-spect/1.0.0/), or its URL
(https://physionet.org/files/myocardial-perfusion-spect/1.0.0), from which only the first 16 KB of each DICOM file
(its header) and the files of the pairs asked for are read (all 40 by default). Uses pydicom.

A scan is one DICOM file, a whole reconstructed volume, named here by the last 8 digits of its file name; its mask
is the NIfTI file of the same name (label 1 the left ventricular wall). The patient is the DICOM's Patient ID: 81
patients for the 103 files. Each patient gives one scan: the rest scan, supine, that has a mask (image ID 'ReconRest',
or 'ReconRest-1' where only that one has a mask). The stress and prone scans of nine patients are not used. The only
scan of one patient (69603225) has no mask, so 80 patients are paired; no other scan is left out.

The patients are put in the order of sha256("2026:MyocardialSPECT:<scan>") and paired two by two in that order, the
first the fixed image. The files are copied as they are: fixed_SPECT.dcm and fixed_labels.nii.gz, moving_SPECT.dcm
and moving_labels.nii.gz. The builder reads the DICOM with SimpleITK, on the mask's grid. Two masks differ from the
others, in pairs not among the cases: the one the provider named _mask.gz (scan 75814772) is a .nii.gz like the
others; the one of scan 91257990 covers 21 x 22 x 21 voxels around the heart, on a grid of its own.
"""
import hashlib
import io
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

import pydicom

source, out = sys.argv[1].rstrip("/"), Path(sys.argv[2])


def read(name: str, size: int = -1) -> bytes:
    if not source.startswith("http"):
        with open(f"{source}/{name}", "rb") as stream:
            return stream.read(size)
    request = urllib.request.Request(f"{source}/{name}", headers={"Range": f"bytes=0-{size - 1}"} if size > 0 else {})
    with urllib.request.urlopen(request, timeout=600) as response:
        return response.read()


files = [line.split()[1] for line in read("SHA256SUMS.txt").decode().splitlines()]
masks = {Path(f).name.split("_mask")[0]: f for f in files if f.startswith("NIfTI/")}
rest = defaultdict(list)  # Patient ID: [(image ID, DICOM file)], the rest scans with a mask
for f in files:
    if f.startswith("DICOM/") and Path(f).stem in masks:
        header = pydicom.dcmread(io.BytesIO(read(f, 1 << 14)), stop_before_pixels=True, force=True)
        if header[0x0054, 0x0400].value in ("ReconRest", "ReconRest-1"):
            rest[header.PatientID].append((header[0x0054, 0x0400].value, f))
scans = {Path(f).stem[-8:]: f for f in (min(found)[1] for found in rest.values())}
order = sorted(scans, key=lambda scan: hashlib.sha256(f"2026:MyocardialSPECT:{scan}".encode()).hexdigest())
pairs = {f"{fixed}_{moving}": (fixed, moving) for fixed, moving in zip(order[::2], order[1::2])}
for pair in sys.argv[3:] or pairs:
    folder = out / pair
    folder.mkdir(parents=True, exist_ok=True)
    for side, scan in zip(("fixed", "moving"), pairs[pair]):
        (folder / f"{side}_SPECT.dcm").write_bytes(read(scans[scan]))
        (folder / f"{side}_labels.nii.gz").write_bytes(read(masks[Path(scans[scan]).stem]))
    print(pair, flush=True)
