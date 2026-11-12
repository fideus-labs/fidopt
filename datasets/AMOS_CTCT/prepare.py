"""AMOS 2022, CT part: one folder a pair of patients, from the dataset's archive (amos22.zip of zenodo.org/records/7262581,
24,234,336,519 bytes), read by HTTP ranges.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A pair pair_<fixed>_<moving> is two labelled CT scans of imagesTr or imagesVa (ids below 500), each with its label map
of 15 organs (labelsTr, labelsVa). The pool is the 60 pairs the draw was made from: the first 120 labelled CT scans of
imagesTr, two by two in id order (pair_0001_0004 to pair_0199_0212). Only the members of the pairs asked for are
downloaded, nothing to RAW, and zipfile checks each one's CRC. The files are copied as they are in the archive.
"""
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL = "https://zenodo.org/api/records/7262581/files/amos22.zip/content"
SIZE = 24234336519

archive = open_zip(URL)
if archive.fp.raw.size != SIZE:
    raise SystemExit("amos22.zip is not the archive pinned")
members = {}  # id: (image, labels) in the archive
for item in archive.namelist():
    match = re.fullmatch(r"amos22/labels(Tr|Va)/amos_(\d{4})\.nii\.gz", item)
    if match and int(match[2]) < 500:
        members[match[2]] = (f"amos22/images{match[1]}/amos_{match[2]}.nii.gz", item)
if sys.argv[1] == "--pool":
    scans = sorted(scan for scan, (image, _) in members.items() if "/imagesTr/" in image)[:120]
    for fixed, moving in zip(scans[0::2], scans[1::2]):
        (Path(sys.argv[2]) / f"pair_{fixed}_{moving}").mkdir(parents=True, exist_ok=True)
    sys.exit()

info = json.loads((Path(__file__).resolve().parent / "dataset.json").read_text())
out = Path(sys.argv[2])
for name in sys.argv[3:] or info["cases"] + info["development"]:
    fixed, moving = re.fullmatch(r"pair_(\d{4})_(\d{4})", name).groups()
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    for side, scan in (("fixed", fixed), ("moving", moving)):
        for item, file in zip(members[scan], (f"{side}_CT.nii.gz", f"{side}_labels.nii.gz")):
            with archive.open(item) as source, open(folder / file, "wb") as target:
                shutil.copyfileobj(source, target, 1 << 24)
    print(name, flush=True)
