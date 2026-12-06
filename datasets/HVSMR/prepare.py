"""HVSMR-2.0: one folder a scan, from the provider's cropped release (figshare item 25226366, cropped.zip,
462,255,997 bytes, md5 9bae3a69eaea7fdcdac253cd5dc324e2, https://ndownloader.figshare.com/files/44561792).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Each scan pat<n> gives pat<n>/image.nii.gz (pat<n>_cropped.nii.gz, the image cropped around the heart, not
normalised), pat<n>/labels.nii.gz (pat<n>_cropped_seg.nii.gz, the eight structures) and pat<n>/ignore.nii.gz
(pat<n>_cropped_seg_endpoints.nii.gz), copied byte for byte. The endpoints file is nonzero on the optional zones of
the vessels only, each voxel the label of the structure whose zone it is: it holds 3, 5, 6, 7 and 8 (left atrium,
aorta, pulmonary artery, venae cavae), never the ventricles or the right atrium, which have no optional zone; each
value lies at the ends of its own structure (the aorta's below its lowest slice, the superior vena cava's over its
top quarter, the pulmonary veins' inside the left atrium) and never on another structure's label, on its image's
grid. As it is, it is the region the provider's protocol takes out of both maps before scoring.

The zip holds the three files of all 60 scans, one scan a patient; none is dropped: the pool is the 60, from its
member list. It is read from its URL by HTTP ranges, without an account, only the members of the cases asked for, and
nothing is kept in RAW: its size is checked against the one pinned (the MD5 is figshare's, not checked) and zipfile
checks each member's CRC. Needs requests.
"""
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL, SIZE = "https://ndownloader.figshare.com/files/44561792", 462255997
NAMES = {"cropped": "image.nii.gz", "cropped_seg": "labels.nii.gz", "cropped_seg_endpoints": "ignore.nii.gz"}

archive = open_zip(URL, expires=5)  # figshare's signed links last 10 s
if archive.fp.raw.size != SIZE:
    raise SystemExit(f"{URL} is not the archive pinned")
members = {}  # scan -> [(member, file)]
for item in archive.namelist():
    match = re.fullmatch(r"cropped/(pat\d+)_(cropped(?:_seg(?:_endpoints)?)?)\.nii\.gz", item)
    if match:
        members.setdefault(match[1], []).append((item, NAMES[match[2]]))
if sys.argv[1] == "--pool":
    for scan in members:
        (Path(sys.argv[2]) / scan).mkdir(parents=True, exist_ok=True)
    sys.exit()

out = Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
for scan in sys.argv[3:] or info["cases"] + info["development"]:
    (out / scan).mkdir(parents=True, exist_ok=True)
    for item, file in members[scan]:
        with archive.open(item) as source, open(out / scan / file, "wb") as target:
            shutil.copyfileobj(source, target, 1 << 24)
    print(scan, flush=True)
