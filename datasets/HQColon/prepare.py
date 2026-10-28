"""HQColon: one folder a patient, the supine CT (fixed) and the prone CT (moving) from TCIA's CT COLONOGRAPHY
collection, each with the dataset's mask of the whole colon.

    python prepare.py MASKS.zip META RAW OUT CASE ...

MASKS.zip is gas-and-fluid-filled-colon-segmentation.zip and META is meta-data.json, both from the OSF project
(doi.org/10.17605/OSF.IO/8TKPM; https://osf.io/download/d4sc3/ and https://osf.io/download/8w6q7/). META holds one
JSON object a line, one a mask: the SeriesInstanceUID of the CT it was drawn on ("InstanceUID"), the position
("supine" or "prone") and the mask's file (colon_XXX.mha). CASE is a TCIA patient ID (1.3.6.1.4.1.9328.50.4.0081 or
CTC-5401799343). Its CT series come from the NBIA API, which needs no account, one folder a series in RAW; the masks'
series are those of the patient whose SeriesInstanceUID META names. Where a position holds two masks, the series with
the lower number is taken, the lower UID on a tie: 1.3.6.1.4.1.9328.50.4.0102 has two prone series segmented (5 and
its second reconstruction 6), and 1.3.6.1.4.1.9328.50.4.0746 is on TCIA twice, as two identical studies, both
segmented.

The CT is written as NIfTI on its own grid, in 16 bits, the Hounsfield units as read, as CTColonography/prepare.py
does: the corners outside the reconstructed circle, which some scans fill with -2048 or -3024, become air (-1024),
and a series that misses slices is refused, since read as one grid it would be stretched. The mask (1 the colon, 0
elsewhere) is checked to lie on its CT's grid (same size, origin, spacing and direction) and written as it is, as
NIfTI: fixed_colon.nii.gz and moving_colon.nii.gz.

The pool of the draw is the 113 patients whose masks hold both positions, less the three that CTColonography uses
(1.3.6.1.4.1.9328.50.4.0080, 1.3.6.1.4.1.9328.50.4.0490 and CTC-3174825007, development cases there), so that no
image is in both datasets: 110 patients.

The other label set "organs" is TotalSegmentator's (task total) on each image, written next to these files
afterwards by datasets/segment.py:

    TOTALSEG/venv/bin/python ../segment.py total OUT fixed_CT.nii.gz moving_CT.nii.gz CASE ...
    python prepare.py --labels OUT CASE ...

--labels takes the network's colon out of both maps, since the dataset's own mask is the truth.

Needs pydicom, SimpleITK and requests.
"""
import json
import sys
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import pydicom
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import tcia_series

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1/"
COLON = 20  # TotalSegmentator's colon (task total)


def get(query: str, **parameters):
    with urllib.request.urlopen(f"{API}{query}?{urllib.parse.urlencode(parameters)}", timeout=600) as response:
        return response.read()


def prepare(masks: zipfile.ZipFile, meta: dict, raw: Path, out: Path, patient: str) -> None:
    listing = json.loads(get("getSeries", Collection="CT COLONOGRAPHY", PatientID=patient, Modality="CT", format="json"))
    found = {}
    for item in sorted(listing, key=lambda item: (item.get("SeriesNumber", 0), item["SeriesInstanceUID"])):
        if item["SeriesInstanceUID"] in meta:
            position, mask = meta[item["SeriesInstanceUID"]]
            found.setdefault({"supine": "fixed", "prone": "moving"}[position], (item["SeriesInstanceUID"], mask))
    assert "fixed" in found and "moving" in found, (patient, "no supine and prone pair")
    folder = out / patient
    folder.mkdir(parents=True, exist_ok=True)
    for side, (uid, mask) in found.items():
        files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(tcia_series(raw, uid)), uid)
        z = sorted(float(pydicom.dcmread(f, stop_before_pixels=True).ImagePositionPatient[2]) for f in files)
        steps = [b - a for a, b in zip(z, z[1:])]
        assert max(steps) < 1.5 * min(steps), (patient, side, "the series misses slices")
        ct = sitk.Maximum(sitk.ReadImage(files), -1024)  # outside the reconstructed circle: air
        values = sitk.MinimumMaximumImageFilter()
        values.Execute(ct)
        assert values.GetMaximum() <= 32767, (patient, side)
        sitk.WriteImage(sitk.Cast(ct, sitk.sitkInt16), str(folder / f"{side}_CT.nii.gz"), True)
        with tempfile.NamedTemporaryFile(suffix=".mha") as copy:
            copy.write(masks.read(f"Segmentation Air and Fluid/{mask}"))
            copy.flush()
            colon = sitk.ReadImage(copy.name)
        assert colon.GetSize() == ct.GetSize(), (patient, side, mask, "not on the CT's grid")
        for a, b in ((colon.GetOrigin(), ct.GetOrigin()), (colon.GetSpacing(), ct.GetSpacing()), (colon.GetDirection(), ct.GetDirection())):
            assert max(abs(x - y) for x, y in zip(a, b)) < 1e-3, (patient, side, mask, "not on the CT's grid")
        sitk.WriteImage(colon, str(folder / f"{side}_colon.nii.gz"), True)
        print(patient, side, uid, mask, ct.GetSize(), ct.GetSpacing(), flush=True)


def labels(out: Path, patient: str) -> None:
    """The network's colon taken out of both maps."""
    for side in ("fixed", "moving"):
        path = out / patient / f"{side}_labels.nii.gz"
        sitk.WriteImage(sitk.ChangeLabel(sitk.ReadImage(str(path)), {COLON: 0}), str(path), True)


if __name__ == "__main__":
    if sys.argv[1] == "--labels":
        for case in sys.argv[3:]:
            labels(Path(sys.argv[2]), case)
    else:
        rows = [json.loads(line) for line in Path(sys.argv[2]).read_text().splitlines() if line.strip()]
        meta = {row["InstanceUID"]: (row["Position"], row["nnunet_label_file"]) for row in rows}
        with zipfile.ZipFile(sys.argv[1]) as masks:
            for case in sys.argv[5:]:
                prepare(masks, meta, Path(sys.argv[3]), Path(sys.argv[4]), case)
