"""FLARE22's labelled training set (zenodo.org/records/7860267, version 1.0, CC BY 4.0, its AbdomenCT-1K labels for
research only): one folder a case, its CT and its 13 organ labels.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The record holds one zip, FLARE22Train.zip (1,480,326,483 bytes, md5 f6b1a257deb8ad98eb901328b0762cc4): 50 CTs,
FLARE22Train/images/FLARE22_Tr_<nnnn>_0000.nii.gz (22 to 36 MB), and their label maps, labels/FLARE22_Tr_<nnnn>.nii.gz
(0.3 to 0.6 MB). A case is named as the deposit names it (FLARE22_Tr_0001). Only its two members are read from the zip,
by HTTP range requests, and nothing is written to RAW. The zip's directory (each file's name, CRC-32 and size) is pinned
by its SHA-256, and zipfile checks each member against its CRC-32 as it reads it.

- image.nii.gz: the deposit's CT as delivered, the decathlon's Task07 file (FLARE22_Tr_0001 is pancreas_001), in
  Hounsfield units.
- labels.nii.gz: the deposit's label map as delivered, 1 to 13 in the challenge's numbering (dataset.json), on the
  CT's grid.

Needs requests.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

ARCHIVE = "https://zenodo.org/api/records/7860267/files/FLARE22Train.zip/content"
DIRECTORY = "be5a112930293140b16cab178c0335c3a8dda15e6be2f205fa19e087441bf3e9"  # of the "<name> <crc32> <size>" lines, sorted

archive = open_zip(ARCHIVE)
files = [member for member in archive.infolist() if not member.is_dir()]
listing = "\n".join(sorted(f"{member.filename} {member.CRC:08x} {member.file_size}" for member in files))
if hashlib.sha256(listing.encode()).hexdigest() != DIRECTORY:
    raise OSError(f"{ARCHIVE}: not the pinned version 1.0")
cases = sorted(Path(member.filename).name.removesuffix(".nii.gz") for member in files if "/labels/" in member.filename)

if sys.argv[1] == "--pool":
    for case in cases:
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for case in sys.argv[3:] or info["cases"] + info["development"]:
    if case not in cases:
        raise SystemExit(f"{case}: not a case of the deposit")
    folder = Path(sys.argv[2]) / case
    folder.mkdir(parents=True, exist_ok=True)
    for member, name in ((f"FLARE22Train/images/{case}_0000.nii.gz", "image.nii.gz"), (f"FLARE22Train/labels/{case}.nii.gz", "labels.nii.gz")):
        with archive.open(member) as data, open(folder / name, "wb") as copy:
            shutil.copyfileobj(data, copy, 1 << 24)
    print(case, flush=True)
