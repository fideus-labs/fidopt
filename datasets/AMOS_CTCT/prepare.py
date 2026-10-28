"""AMOS 2022, CT part: one folder a pair of patients, from the dataset's archive (amos22.zip of zenodo.org/records/7262581),
read by HTTP ranges when given its URL.

    python prepare.py ARCHIVE OUT [PAIR ...]

ARCHIVE is amos22.zip or its URL (https://zenodo.org/api/records/7262581/files/amos22.zip/content). A pair
pair_<fixed>_<moving> is two labelled CT scans of imagesTr or imagesVa (ids below 500), each with its label map of 15
organs (labelsTr, labelsVa); the pairs are the descriptor's test and development cases, or the ones named. The files
are copied as they are in the archive.
"""
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

info = json.loads((Path(__file__).resolve().parent / "dataset.json").read_text())
archive, out = open_zip(sys.argv[1]), Path(sys.argv[2])
members = {}  # id: (image, labels) in the archive
for item in archive.namelist():
    match = re.fullmatch(r"amos22/labels(Tr|Va)/amos_(\d{4})\.nii\.gz", item)
    if match and int(match[2]) < 500:
        members[match[2]] = (f"amos22/images{match[1]}/amos_{match[2]}.nii.gz", item)
for name in sys.argv[3:] or info["cases"] + info["development"]:
    fixed, moving = re.fullmatch(r"pair_(\d{4})_(\d{4})", name).groups()
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    for side, scan in (("fixed", fixed), ("moving", moving)):
        for item, file in zip(members[scan], (f"{side}_CT.nii.gz", f"{side}_labels.nii.gz")):
            with archive.open(item) as source, open(folder / file, "wb") as target:
                shutil.copyfileobj(source, target, 1 << 24)
    print(name, flush=True)
