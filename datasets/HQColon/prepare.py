"""HQColon: one folder a patient, the supine CT (fixed) and the prone CT (moving) from TCIA's CT COLONOGRAPHY
collection, each with the dataset's mask of the whole colon.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases
    python prepare.py --labels OUT [CASE ...]   then their organ labels, by ../segment.py, the colon taken out

The masks come from the OSF project (doi.org/10.17605/OSF.IO/8TKPM), version 1 of each file, each checked against the
MD5 OSF gives (MASKS and META below): gas-and-fluid-filled-colon-segmentation.zip, downloaded whole into RAW, and
meta-data.json, read as it is. META holds one JSON object a line, one a mask: the SeriesInstanceUID of the CT it was
drawn on ("InstanceUID"), the position ("supine" or "prone") and the mask's file (colon_XXX.mha). CASE is a TCIA
patient ID (1.3.6.1.4.1.9328.50.4.0081 or CTC-5401799343). Its CT series come from the NBIA API, which needs no
account, one folder a series in RAW; the masks' series are those of the patient whose SeriesInstanceUID META names.
Where a position holds two masks, the series with the lower number is taken, the lower UID on a tie:
1.3.6.1.4.1.9328.50.4.0102 has two prone series segmented (5 and its second reconstruction 6), and
1.3.6.1.4.1.9328.50.4.0746 is on TCIA twice, as two identical studies, both segmented.

The CT is written as NIfTI on its own grid, in 16 bits, the Hounsfield units as read, as CTColonography/prepare.py
does: the corners outside the reconstructed circle, which some scans fill with -2048 or -3024, become air (-1024),
and a series that misses slices is refused, since read as one grid it would be stretched. The mask (1 the colon, 0
elsewhere) is checked to lie on its CT's grid (same size, origin, spacing and direction) and written as it is, as
NIfTI: fixed_colon.nii.gz and moving_colon.nii.gz.

The pool of the draw is the 113 patients whose masks hold both positions, less the three that CTColonography uses
(1.3.6.1.4.1.9328.50.4.0080, 1.3.6.1.4.1.9328.50.4.0490 and CTC-3174825007, development cases there), so that no
image is in both datasets: 110 patients, which --pool lists from META and the collection's series.

The other label set "organs" is TotalSegmentator's (task total) on each image, written next to these files by --labels
through ../segment.py, its KonfAI app. --labels then takes the network's colon out of both maps, since the dataset's own
mask is the truth.

Needs pydicom, SimpleITK and requests.
"""
import hashlib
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
from fetch import _session, download_file, tcia_series

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1/"
COLON = 20  # TotalSegmentator's colon (task total)
MASKS = ("https://osf.io/download/d4sc3/", "5b3f62882caffc78672bf0f4ed8ff7c5")  # 214,537,517 bytes
META = ("https://osf.io/download/8w6q7/", "0756c880e84798cf3b183a8c89616938")
SHARED = {"1.3.6.1.4.1.9328.50.4.0080", "1.3.6.1.4.1.9328.50.4.0490", "CTC-3174825007"}  # CTColonography's


def masks_of() -> dict:
    """META: the SeriesInstanceUID of a mask's CT -> (position, mask file)."""
    reply = _session().get(META[0], timeout=600)
    reply.raise_for_status()
    assert hashlib.md5(reply.content).hexdigest() == META[1], "meta-data.json is not the file pinned"
    rows = [json.loads(line) for line in reply.content.decode().splitlines() if line.strip()]
    return {row["InstanceUID"]: (row["Position"], row["nnunet_label_file"]) for row in rows}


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
        from segment import labels as organs
        out, cases = organs(Path(__file__).resolve().parent, "total",
                            {"fixed": "fixed_CT.nii.gz", "moving": "moving_CT.nii.gz"})
        for case in cases:
            labels(out, case)
    elif sys.argv[1] == "--pool":
        meta, positions = masks_of(), {}
        for item in json.loads(get("getSeries", Collection="CT COLONOGRAPHY", Modality="CT", format="json")):
            if item["SeriesInstanceUID"] in meta:
                positions.setdefault(item["PatientID"], set()).add(meta[item["SeriesInstanceUID"]][0])
        for patient, held in positions.items():
            if held == {"supine", "prone"} and patient not in SHARED:
                (Path(sys.argv[2]) / patient).mkdir(parents=True, exist_ok=True)
    else:
        raw, out, meta = Path(sys.argv[1]), Path(sys.argv[2]), masks_of()
        info = json.loads((Path(__file__).resolve().parent / "dataset.json").read_text())
        with zipfile.ZipFile(download_file(raw / "gas-and-fluid-filled-colon-segmentation.zip", *MASKS)) as masks:
            for case in sys.argv[3:] or info["cases"] + info["development"]:
                prepare(masks, meta, raw, out, case)
