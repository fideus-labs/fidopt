"""CT Colonography (ACRIN 6664): one folder a patient, the prone CT (fixed) and the supine CT (moving), from TCIA.

    python prepare.py RAW OUT CASE ...

CASE is a TCIA patient ID (1.3.6.1.4.1.9328.50.4.0040 or CTC-3097916992). The series come from the NBIA API, which
needs no account, one folder a series in RAW. A patient's series are told apart by the DICOM Patient Position of one
image of each (HFP or FFP prone, HFS or FFS supine; scouts and decubitus series are skipped), since their descriptions
are often empty; where a position was scanned twice, the series with the lower number is taken. The CT is written as
NIfTI on its own grid, in 16 bits, the Hounsfield units as read. One change: the corners outside the reconstructed
circle, which some scans fill with -2048 or -3024, become air (-1024), as on the others, so that every case reads the
same outside the body; no tissue reads below -1024. The labels are made afterwards on both images by TotalSegmentator:

    TOTALSEG/venv/bin/python ../segment.py total OUT fixed_CT.nii.gz moving_CT.nii.gz CASE ...

The pool of the draw is the 54 patients whose polyp spreadsheets (TCIA-CTC-large-10-mm-polyps.xls and
TCIA-CTC-6-to-9-mm-polyps.xls on the collection page) give a polyp slice number in both positions and who have a prone
and a supine series: 1.3.6.1.4.1.9328.50.4.0345, the 55th, has a prone series only. A series that misses slices is
refused, since read as one grid it would be stretched: the supine series of 1.3.6.1.4.1.9328.50.4.0518 holds 484 of its
570 slices on NBIA (gaps of 7, 29 and 35 mm), so that patient stays in the pool of the draw and is never a development
case (regbench draw --development 10 --avoid). Needs pydicom and SimpleITK.
"""
import io
import json
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import pydicom
import SimpleITK as sitk

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1/"
raw, out = Path(sys.argv[1]), Path(sys.argv[2])


def get(query: str, **parameters):
    with urllib.request.urlopen(f"{API}{query}?{urllib.parse.urlencode(parameters)}", timeout=600) as response:
        return response.read()


def header(uid: str) -> pydicom.Dataset:
    sops = json.loads(get("getSOPInstanceUIDs", SeriesInstanceUID=uid, format="json"))
    image = get("getSingleImage", SeriesInstanceUID=uid, SOPInstanceUID=sops[0]["SOPInstanceUID"])
    return pydicom.dcmread(io.BytesIO(image), stop_before_pixels=True)


def series(uid: str) -> Path:
    folder = raw / uid
    if not folder.exists():
        zipfile.ZipFile(io.BytesIO(get("getImage", SeriesInstanceUID=uid))).extractall((raw / f"{uid}.part"))
        (raw / f"{uid}.part").rename(folder)
    return folder


for patient in sys.argv[3:]:
    found = {}
    listing = json.loads(get("getSeries", Collection="CT COLONOGRAPHY", PatientID=patient, Modality="CT", format="json"))
    for item in sorted(listing, key=lambda item: item.get("SeriesNumber", 0)):
        if item["ImageCount"] > 100:
            position = header(item["SeriesInstanceUID"]).get("PatientPosition", "")[2:]  # HFP -> P, FFS -> S, HFDR -> DR
            found.setdefault({"P": "fixed", "S": "moving"}.get(position), item["SeriesInstanceUID"])
    assert "fixed" in found and "moving" in found, (patient, "no prone and supine pair")
    folder = out / patient
    folder.mkdir(parents=True, exist_ok=True)
    for side in ("fixed", "moving"):
        uid = found[side]
        files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(series(uid)), uid)
        z = sorted(float(pydicom.dcmread(f, stop_before_pixels=True).ImagePositionPatient[2]) for f in files)
        steps = [b - a for a, b in zip(z, z[1:])]
        assert max(steps) < 1.5 * min(steps), (patient, side, "the series misses slices")
        ct = sitk.Maximum(sitk.ReadImage(files), -1024)  # outside the reconstructed circle: air
        values = sitk.MinimumMaximumImageFilter()
        values.Execute(ct)
        assert values.GetMaximum() <= 32767, (patient, side)
        sitk.WriteImage(sitk.Cast(ct, sitk.sitkInt16), str(folder / f"{side}_CT.nii.gz"), True)
        print(patient, side, uid, ct.GetSize(), ct.GetSpacing(), flush=True)
