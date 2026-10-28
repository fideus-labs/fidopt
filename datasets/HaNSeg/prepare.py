"""HaN-Seg (zenodo.org/records/7442914, version 1.0, CC BY-NC-ND 4.0): one folder a patient, its planning CT and its
organs at risk as one label map.

    python prepare.py --pool OUT                  one empty folder a case, for fidopt draw
    python prepare.py OUT [CASE ...]              the cases named, by default the descriptor's test and development cases
    HANSEG_ZIP=HaN-Seg.zip python prepare.py ...  the same from a local copy of the zip, whole or holding at least
                                                  the members read (Zenodo serves each connection at about 80 KB/s)

The deposit is one zip of 4.9 GB (MD5 c3d3070de3034933a63031b73b9cf0fc): HaN-Seg/set_1/case_NN/ holds the CT
(case_NN_IMG_CT.nrrd), the T1 MR (case_NN_IMG_MR_T1.nrrd, on its own grid, not registered to the CT) and one binary
mask an organ at risk on the CT's grid (case_NN_OAR_<name>.seg.nrrd). Only a case's CT and masks are read from the
zip, by HTTP range requests of 8 MB (about 120 MB a case); the MR is not used.

- ct.nrrd: the deposit's file byte for byte, in Hounsfield units (clipped at 3000 by the provider).
- labels.nii.gz: the 30 masks as one label map, the values of LABELS (the masks do not overlap; the script checks).

case_19 is left out of the pool: its optic chiasm has no mask and its brainstem, optic nerves and pituitary gland are
marked partial in the deposit's OAR_data.csv.

Needs SimpleITK, numpy and requests.
"""
import io
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import Remote

DEPOSIT = "https://zenodo.org/api/records/7442914/files/HaN-Seg.zip/content"
LABELS = ["A_Carotid_L", "A_Carotid_R", "Arytenoid", "Bone_Mandible", "Brainstem", "BuccalMucosa", "Cavity_Oral",
          "Cochlea_L", "Cochlea_R", "Cricopharyngeus", "Esophagus_S", "Eye_AL", "Eye_AR", "Eye_PL", "Eye_PR",
          "Glnd_Lacrimal_L", "Glnd_Lacrimal_R", "Glnd_Submand_L", "Glnd_Submand_R", "Glnd_Thyroid", "Glottis",
          "Larynx_SG", "Lips", "OpticChiasm", "OpticNrv_L", "OpticNrv_R", "Parotid_L", "Parotid_R", "Pituitary",
          "SpinalCord"]  # label i + 1, the deposit's names
LEFT_OUT = {"case_19"}

SIZE = 4938848306  # the record's file, MD5 c3d3070de3034933a63031b73b9cf0fc; zipfile checks each member's CRC
if local := os.environ.get("HANSEG_ZIP"):
    assert os.path.getsize(local) == SIZE, "not the deposit's zip"
    deposit = zipfile.ZipFile(local)
else:
    assert Remote(DEPOSIT).size == SIZE, "the deposit changed"
    deposit = zipfile.ZipFile(io.BufferedReader(Remote(DEPOSIT), 1 << 23))  # 8 MB a request: a CT in a few
cases = sorted({m.split("/")[2] for m in deposit.namelist() if m.startswith("HaN-Seg/set_1/case_")})
assert len(cases) == 42, "the deposit changed"

if sys.argv[1] == "--pool":
    for case in sorted(set(cases) - LEFT_OUT):
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for case in sys.argv[2:] or info["cases"] + info["development"]:
    folder, member = Path(sys.argv[1]) / case, f"HaN-Seg/set_1/{case}/{case}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "ct.nrrd").write_bytes(deposit.read(f"{member}_IMG_CT.nrrd"))
    ct = sitk.ReadImage(str(folder / "ct.nrrd"))
    labels = np.zeros(ct.GetSize()[::-1], np.uint8)
    for value, name in enumerate(LABELS, 1):
        with tempfile.NamedTemporaryFile(suffix=".nrrd") as file:
            file.write(deposit.read(f"{member}_OAR_{name}.seg.nrrd")), file.flush()
            mask = sitk.ReadImage(file.name)
        assert mask.IsSameImageGeometryAs(ct), f"{case} {name}: not on the CT's grid"
        inside = sitk.GetArrayViewFromImage(mask) > 0
        assert not labels[inside].any(), f"{case} {name}: overlaps another organ"
        labels[inside] = value
    out = sitk.GetImageFromArray(labels)
    out.CopyInformation(ct)
    sitk.WriteImage(out, str(folder / "labels.nii.gz"), True)
    print(case, ct.GetSize(), np.round(ct.GetSpacing(), 3).tolist(), len(np.unique(labels)) - 1, "organs", flush=True)
