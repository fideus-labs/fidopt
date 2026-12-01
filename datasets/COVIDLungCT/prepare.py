"""COVID-19 CT Lung and Infection: one folder a scan, from two archives of zenodo.org/records/3757476 (version 1.0),
read by HTTP ranges: COVID-19-CT-Seg_20cases.zip (the 20 scans, 1,105,395,143 bytes) and Lung_and_Infection_Mask.zip
(their label maps, 11,714,838 bytes).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Only the scans asked for are downloaded, nothing to RAW, and zipfile checks each one's CRC.

Both archives hold one <case>.nii.gz a scan: coronacases_001 to coronacases_010 and ten from Radiopaedia,
radiopaedia_<case>_<study>_<series>. Two Radiopaedia patients have two scans: case 10 two series of one study
(85902_1, 6 mm slices, and 85902_3, 1 mm) and case 29 two studies two days apart (86490_1 and 86491_1). A patient is
one case, its first scan, so radiopaedia_10_85902_3 and radiopaedia_29_86491_1 are not used: the pool is the 18 others.

The scan is copied byte for byte as CT.nii.gz (the Coronacases scans in Hounsfield units, the Radiopaedia scans in
8 bits, as delivered) and its label map as labels.nii.gz (1 left lung, 2 right lung, 3 infection, written over the
lungs). Nothing is changed. Needs requests.
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL = "https://zenodo.org/api/records/3757476/files/{}/content"
SIZES = {"COVID-19-CT-Seg_20cases.zip": 1105395143, "Lung_and_Infection_Mask.zip": 11714838}
SECOND = {"radiopaedia_10_85902_3", "radiopaedia_29_86491_1"}  # a patient's second scan, not used

images, labels = (open_zip(URL.format(name)) for name in SIZES)
for name, archive in zip(SIZES, (images, labels)):
    if archive.fp.raw.size != SIZES[name]:
        raise SystemExit(f"{name} is not the archive pinned")
if sys.argv[1] == "--pool":
    for case in {item.removesuffix(".nii.gz") for item in labels.namelist()} - SECOND:
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

out = Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for case in sys.argv[3:] or info["cases"] + info["development"]:
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    for source, name in ((images, "CT.nii.gz"), (labels, "labels.nii.gz")):
        with source.open(f"{case}.nii.gz") as data, open(folder / name, "wb") as target:
            shutil.copyfileobj(data, target, 1 << 24)
    print(case, flush=True)
