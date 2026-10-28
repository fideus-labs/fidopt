"""COVID-19 CT Lung and Infection: one folder a scan, from two archives of zenodo.org/records/3757476:
COVID-19-CT-Seg_20cases.zip (the 20 scans, 1.1 GB) and Lung_and_Infection_Mask.zip (their label maps, 12 MB).

    python prepare.py IMAGES LABELS OUT [<case> ...]

IMAGES and LABELS are the archives, or their links (https://zenodo.org/api/records/3757476/files/COVID-19-CT-Seg_20cases.zip/content
and .../Lung_and_Infection_Mask.zip/content), which are then read in place by HTTP range requests: only the scans
asked for are downloaded. The cases are the descriptor's test and development cases, or the ones named.

Both archives hold one <case>.nii.gz a scan: coronacases_001 to coronacases_010 and ten from Radiopaedia,
radiopaedia_<case>_<study>_<series>. Two Radiopaedia patients have two scans: case 10 two series of one study
(85902_1, 6 mm slices, and 85902_3, 1 mm) and case 29 two studies two days apart (86490_1 and 86491_1). A patient is
one case, its first scan, so radiopaedia_10_85902_3 and radiopaedia_29_86491_1 are not used: 18 cases.

The scan is copied byte for byte as CT.nii.gz (the Coronacases scans in Hounsfield units, the Radiopaedia scans in
8 bits, as delivered) and its label map as labels.nii.gz (1 left lung, 2 right lung, 3 infection, written over the
lungs). Nothing is changed. Standard library only, and requests for the links.
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

images, labels, out = open_zip(sys.argv[1]), open_zip(sys.argv[2]), Path(sys.argv[3])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for case in sys.argv[4:] or info["cases"] + info["development"]:
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    for source, name in ((images, "CT.nii.gz"), (labels, "labels.nii.gz")):
        with source.open(f"{case}.nii.gz") as data, open(folder / name, "wb") as target:
            shutil.copyfileobj(data, target, 1 << 24)
    print(case, flush=True)
