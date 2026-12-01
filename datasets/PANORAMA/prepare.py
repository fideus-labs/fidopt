"""PANORAMA, public training and development set (four Zenodo records and github.com/DIAGNijmegen/panorama_labels,
CC BY-NC 4.0): one folder a study, the contrast CT and its manual PDAC mask.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The CTs are <patient>_<study>_0000.nii.gz in four zips of 46 to 49 GB (batch_1.zip to batch_4.zip, 2,238 studies), read
by HTTP ranges, member by member, nothing written to RAW. The labels repository, pinned to a commit, gives one map a
study, in manual_labels/ (482) or automatic_labels/ (1,756): 1 the PDAC lesion, 2 veins, 3 arteries, 4 pancreas
parenchyma, 5 pancreatic duct, 6 common bile duct. In manual_labels/ only label 1 was drawn by people; 2 to 6 are the
provider's network's in every file. clinical_information.xlsx names each study's patient, diagnosis (PDAC or non-PDAC)
and the reference standard ("level": MSD_dataset and NIH_dataset for the 194 decathlon and 80 NIH Pancreas-CT patients).

The pool: the PDAC studies whose lesion is manual, of the provider's own patients (Radboud and Groningen), the
decathlon's and NIH's left out so that no scan is in two datasets of the corpus (MSD_Pancreas, PancreasCT8 and
SAROSBodyCT hold some of them); one study a patient, the first. Left out (LEFT_OUT): the two studies whose CT and
manual map disagree on the slice spacing (100028_00001, 8 mm in the CT and 4.8 mm in the map; 100936_00001, 0.754 and
0.5 mm), found by comparing the headers of all 381 studies of the pool: which of the two is right is not known.

- image.nii.gz: the zip's member as delivered.
- labels.nii.gz: 1 where the manual map is 1, 0 elsewhere, on the CT's header (the grids checked to agree to a
  hundredth of a millimetre). The network's structures 2 to 6 are not kept.

Needs SimpleITK, numpy and requests.
"""
import io
import json
import re
import sys
import tempfile
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session, open_zip

LABELS = "https://raw.githubusercontent.com/DIAGNijmegen/panorama_labels/bf1d6ba3230f6b093e7ea959a4bf5e2eba2e3665/"
LEFT_OUT = {"100028_00001", "100936_00001"}
BATCHES = {1: 13715870, 2: 13742336, 3: 11034011, 4: 10999754}
session = _session()


def get(url: str) -> bytes:
    reply = session.get(url, timeout=600)
    reply.raise_for_status()
    return reply.content


def clinical() -> list[dict]:
    """clinical_information.xlsx's rows as {column: value}, read with the standard library."""
    book, ns = zipfile.ZipFile(io.BytesIO(get(LABELS + "clinical_information.xlsx"))), "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    strings = ["".join(t.text or "" for t in si.iter(ns + "t")) for si in ET.fromstring(book.read("xl/sharedStrings.xml")).iter(ns + "si")]
    rows = []
    for row in ET.fromstring(book.read("xl/worksheets/sheet1.xml")).iter(ns + "row"):
        cells = {}
        for c in row.iter(ns + "c"):
            v = c.find(ns + "v")
            if v is not None:
                cells[re.sub(r"\d", "", c.get("r"))] = strings[int(v.text)] if c.get("t") == "s" else v.text
        rows.append(cells)
    header = rows[0]
    return [{header[k]: v for k, v in r.items()} for r in rows[1:]]


def read(content: bytes) -> sitk.Image:
    with tempfile.NamedTemporaryFile(suffix=".nii.gz") as file:
        file.write(content), file.flush()
        return sitk.ReadImage(file.name)


if sys.argv[1] == "--pool":
    rows = clinical()
    assert len(rows) == 2238, "the table changed"
    tree = json.loads(get("https://api.github.com/repos/DIAGNijmegen/panorama_labels/git/trees/"
                          "bf1d6ba3230f6b093e7ea959a4bf5e2eba2e3665?recursive=1"))["tree"]
    manual = {Path(t["path"]).name.removesuffix(".nii.gz") for t in tree if t["path"].startswith("manual_labels/")}
    first = {}
    for r in sorted(rows, key=lambda r: r["PANORAMA_study_id"]):
        if r["label"] == "PDAC" and r["PANORAMA_study_id"] in manual and r["level"] not in ("MSD_dataset", "NIH_dataset"):
            first.setdefault(r["PANORAMA_patient_id"], r["PANORAMA_study_id"])
    for study in set(first.values()) - LEFT_OUT:
        (Path(sys.argv[2]) / study).mkdir(parents=True, exist_ok=True)
    sys.exit()

info = json.loads((Path(__file__).parent / "dataset.json").read_text())
members = {}  # study: (zip, member)
for k, record in BATCHES.items():
    archive = open_zip(f"https://zenodo.org/api/records/{record}/files/batch_{k}.zip/content")
    members.update({Path(m).name.removesuffix("_0000.nii.gz"): (archive, m) for m in archive.namelist() if m.endswith("_0000.nii.gz")})
assert len(members) == 2238, "the deposit changed"
for case in sys.argv[3:] or info["cases"] + info["development"]:
    folder = Path(sys.argv[2]) / case
    folder.mkdir(parents=True, exist_ok=True)
    archive, member = members[case]
    (folder / "image.nii.gz").write_bytes(archive.read(member))
    ct, drawn = sitk.ReadImage(str(folder / "image.nii.gz")), read(get(LABELS + f"manual_labels/{case}.nii.gz"))
    assert ct.GetSize() == drawn.GetSize() and np.allclose(ct.GetOrigin(), drawn.GetOrigin(), atol=1e-2) and \
        np.allclose(ct.GetSpacing(), drawn.GetSpacing(), atol=1e-2) and np.allclose(ct.GetDirection(), drawn.GetDirection(), atol=1e-3), case
    lesion = sitk.GetImageFromArray((sitk.GetArrayViewFromImage(drawn) == 1).astype(np.uint8))
    lesion.CopyInformation(ct)
    sitk.WriteImage(lesion, str(folder / "labels.nii.gz"), True)
    ml = np.count_nonzero(sitk.GetArrayViewFromImage(lesion)) * np.prod(ct.GetSpacing()) / 1000
    print(case, ct.GetSize(), np.round(ct.GetSpacing(), 3).tolist(), sitk.GetPixelIDValueAsString(ct.GetPixelID()), f"{ml:.1f} mL", flush=True)
