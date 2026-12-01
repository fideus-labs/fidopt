"""ISLES 2022: one folder a case, from the training set (ISLES-2022.zip of zenodo.org/records/7153326, version 2.3,
1,692,717,470 bytes), read by HTTP ranges.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Only the members of the cases asked for are downloaded, nothing to RAW, and zipfile checks each one's CRC. A case is
named as the dataset names its patient, strokecase0001 to strokecase0250, without the "sub-" of BIDS. Uses the standard
library and requests.

The image is the diffusion-weighted image at b=1000 (dwi.nii.gz) and the label map the dataset's mask of the stroke
lesions, 1 inside, on the grid of that image (msk.nii.gz), both copied as they are. The ADC map and the FLAIR, which
the annotators also read, the scanners' JSON files and the snapshots are left out: a case holds one image. Three cases
(strokecase0150, strokecase0151, strokecase0170) have an empty mask, no infarct having been found: the pool, the other
247, leaves them out as the draw did (dataset.json); named, they are prepared like the others.
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL = "https://zenodo.org/api/records/7153326/files/ISLES-2022.zip/content"
SIZE = 1692717470
FILES = {"dwi.nii.gz": "ISLES-2022/sub-{0}/ses-0001/dwi/sub-{0}_ses-0001_dwi.nii.gz",
         "msk.nii.gz": "ISLES-2022/derivatives/sub-{0}/ses-0001/sub-{0}_ses-0001_msk.nii.gz"}
EMPTY = {"strokecase0150", "strokecase0151", "strokecase0170"}  # an empty mask

archive = open_zip(URL)
if archive.fp.raw.size != SIZE:
    raise SystemExit("ISLES-2022.zip is not the archive pinned")
if sys.argv[1] == "--pool":
    for case in {name.split("/")[1][len("sub-"):] for name in archive.namelist() if name.startswith("ISLES-2022/sub-")} - EMPTY:
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

info = json.loads((Path(__file__).resolve().parent / "dataset.json").read_text())
out = Path(sys.argv[2])
for case in sys.argv[3:] or info["cases"] + info["development"]:
    (out / case).mkdir(parents=True, exist_ok=True)
    for name, member in FILES.items():
        with archive.open(member.format(case)) as stream, open(out / case / name, "wb") as target:
            shutil.copyfileobj(stream, target, 1 << 24)
    print(case, flush=True)
