"""CT Colonography (ACRIN 6664): one folder a patient, the prone CT (fixed) and the supine CT (moving), from TCIA.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases
    python prepare.py --labels OUT [CASE ...]   then their labels, by ../segment.py

CASE is a TCIA patient ID (1.3.6.1.4.1.9328.50.4.0040 or CTC-3097916992). The series come from the NBIA API, which
needs no account, one folder a series in RAW. A patient's series are told apart by the DICOM Patient Position of one
image of each (HFP or FFP prone, HFS or FFS supine; scouts and decubitus series are skipped), since their descriptions
are often empty; where a position was scanned twice, the series with the lower number is taken. The CT is written as
NIfTI on its own grid, in 16 bits, the Hounsfield units as read. One change: the corners outside the reconstructed
circle, which some scans fill with -2048 or -3024, become air (-1024), as on the others, so that every case reads the
same outside the body; no tissue reads below -1024. The labels are TotalSegmentator's (task total) on both images, made
by the third line through ../segment.py, its KonfAI app.

The pool (POOL) is the 54 patients whose polyp spreadsheets (TCIA-CTC-large-10-mm-polyps.xls and
TCIA-CTC-6-to-9-mm-polyps.xls on the collection page) give a polyp slice number in both positions and who have a prone
and a supine series: 1.3.6.1.4.1.9328.50.4.0345, the 55th, has a prone series only. A series that misses slices is
refused, since read as one grid it would be stretched: the supine series of 1.3.6.1.4.1.9328.50.4.0518 holds 484 of its
570 slices on NBIA (gaps of 7, 29 and 35 mm), so that patient stays in the pool, held out of the draw (the test cases
are the same without it) and never a development case (draw.held_out). Needs pydicom, SimpleITK and requests.
"""
import io
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import pydicom
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import tcia_series

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1/"
POOL = [f"1.3.6.1.4.1.9328.50.4.{n}" for n in (
    "0011 0040 0080 0104 0136 0152 0154 0156 0175 0216 0233 0259 0264 0269 0290 0331 0347 0434 0455 0490 0495 0516 "
    "0518 0633 0635 0639 0651 0655 0660 0671 0684 0699").split()] + [f"CTC-{n}" for n in (
    "1038654821 1050546075 1230993957 1555607816 1639466381 1823912394 1968343337 2394053080 2414824407 2531578342 "
    "3097916992 3105759107 3105782108 3174825007 3184713093 3195907751 3304961391 4720202687 5440088338 6234351055 "
    "7657031778 8337000787").split()]

if sys.argv[1] == "--labels":
    from segment import labels
    labels(Path(__file__).resolve().parent, "total", {"fixed": "fixed_CT.nii.gz", "moving": "moving_CT.nii.gz"})
    sys.exit()
if sys.argv[1] == "--pool":
    for name in POOL:
        (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    sys.exit()
raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())


def get(query: str, **parameters):
    with urllib.request.urlopen(f"{API}{query}?{urllib.parse.urlencode(parameters)}", timeout=600) as response:
        return response.read()


def header(uid: str) -> pydicom.Dataset:
    sops = json.loads(get("getSOPInstanceUIDs", SeriesInstanceUID=uid, format="json"))
    image = get("getSingleImage", SeriesInstanceUID=uid, SOPInstanceUID=sops[0]["SOPInstanceUID"])
    return pydicom.dcmread(io.BytesIO(image), stop_before_pixels=True)


for patient in sys.argv[3:] or info["cases"] + info["development"]:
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
        files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(tcia_series(raw, uid)), uid)
        z = sorted(float(pydicom.dcmread(f, stop_before_pixels=True).ImagePositionPatient[2]) for f in files)
        steps = [b - a for a, b in zip(z, z[1:])]
        assert max(steps) < 1.5 * min(steps), (patient, side, "the series misses slices")
        ct = sitk.Maximum(sitk.ReadImage(files), -1024)  # outside the reconstructed circle: air
        values = sitk.MinimumMaximumImageFilter()
        values.Execute(ct)
        assert values.GetMaximum() <= 32767, (patient, side)
        sitk.WriteImage(sitk.Cast(ct, sitk.sitkInt16), str(folder / f"{side}_CT.nii.gz"), True)
        print(patient, side, uid, ct.GetSize(), ct.GetSpacing(), flush=True)
