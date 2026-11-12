"""BONBID-HIE (zenodo.org/records/10602767, version 3 of the record, CC BY-NC-ND 2.5): one folder a patient, the
skull-stripped ADC map and its lesion mask.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The record holds BONBID2023_Train.zip (85 patients), BONBID2023_Val.zip (4) and BONBID2023_Test.zip (44). The test
archive is encrypted with a password the organisers have not published, so it is not read: the pool is the 89 patients
of the other two. A patient, MGHNICU_<n>, has one visit: 1ADC_ss/<patient>-VISIT_01-ADC_ss.mha,
2Z_ADC/Zmap_<patient>-VISIT_01-ADC_smooth2mm_clipped10.mha and 3LABEL/<patient>-VISIT_01_lesion.mha. Only the members
asked for are read, by HTTP range requests, after the record is checked to list the archives pinned below; nothing is
written to RAW.

- image.mha: the ADC map as delivered, 32-bit floats in the scanner's unit (10^-6 mm^2/s), zero outside the brain.
- labels.nii.gz: 1 where the lesion mask is not 0, as 8-bit integers under the ADC's header; five masks
  (MGHNICU_234, 331, 336, 358, 359) carry that header rounded, at most 1 µm and 7e-5 in the direction off.

The Z_ADC maps (each ADC compared with the provider's normal atlas) and the clinical tables are not read. Needs
SimpleITK, numpy and requests.
"""
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session, open_zip

RECORD = "https://zenodo.org/api/records/10602767"
ARCHIVES = {"BONBID2023_Train.zip": "md5:109174ed5e83bed8c219dad098e2480c",
            "BONBID2023_Val.zip": "md5:56f51365ecfed8c23e57491984d3a382"}

listed = {f["key"]: f["checksum"] for f in _session().get(RECORD, timeout=300).json()["files"]}
assert all(listed.get(name) == md5 for name, md5 in ARCHIVES.items()), "the record changed"
members = {}  # patient: {kind: (archive, member)}
for name in ARCHIVES:
    archive = open_zip(f"{RECORD}/files/{name}/content")
    for member in archive.namelist():
        if not member.startswith("__MACOSX") and (found := re.search(r"(1ADC_ss|3LABEL)/.*(MGHNICU_\d+)-VISIT_01", member)):
            members.setdefault(found[2], {})[found[1]] = (archive, member)
assert len(members) == 89 and all(len(m) == 2 for m in members.values()), "the archives changed"

if sys.argv[1] == "--pool":
    for case in members:
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for case in sys.argv[3:] or info["cases"] + info["development"]:
    folder = Path(sys.argv[2]) / case
    folder.mkdir(parents=True, exist_ok=True)
    archive, member = members[case]["1ADC_ss"]
    (folder / "image.mha").write_bytes(archive.read(member))
    adc = sitk.ReadImage(str(folder / "image.mha"))
    archive, member = members[case]["3LABEL"]
    with tempfile.NamedTemporaryFile(suffix=".mha") as file:
        file.write(archive.read(member)), file.flush()
        mask = sitk.ReadImage(file.name)
    assert mask.GetSize() == adc.GetSize() and np.allclose(mask.GetOrigin(), adc.GetOrigin(), atol=1e-2) and \
        np.allclose(mask.GetDirection(), adc.GetDirection(), atol=1e-3), case
    labels = sitk.GetImageFromArray((sitk.GetArrayViewFromImage(mask) != 0).astype(np.uint8))
    labels.CopyInformation(adc)
    sitk.WriteImage(labels, str(folder / "labels.nii.gz"), True)
    ml = np.count_nonzero(sitk.GetArrayViewFromImage(labels)) * np.prod(adc.GetSpacing()) / 1000
    print(case, adc.GetSize(), np.round(adc.GetSpacing(), 3).tolist(), f"{ml:.2f} mL", flush=True)
