"""AMOS 2022, MR part: one folder a pair of patients, from the dataset's archive (amos22.zip of zenodo.org/records/7262581),
read by HTTP ranges when given its URL.

    python prepare.py ARCHIVE OUT [PAIR ...]

ARCHIVE is amos22.zip or its URL (https://zenodo.org/api/records/7262581/files/amos22.zip/content); the pairs are all
28, or the ones named.

The labelled MR scans that are public are the 40 of imagesTr and the 20 of imagesVa (ids 500 and above; the 40 test
scans keep their labels hidden), each with its label map of 15 organs in labelsTr or labelsVa. A field of view that
stops above the pelvis leaves out the bladder and the prostate or uterus.

Four scans stay out, so that a patient enters one pair only. The archive's metadata (labeled_data_meta_0000_0599.csv,
on the same record) gives amos_0517, amos_0518 and amos_0522 one birth date and sex, scanned on three days, and the
same to amos_0530 and amos_0532, and to amos_0592 and amos_0594, each two scanned on one day. The lowest id of each
patient is kept.

The 56 scans are put in the order of sha256("2026:AMOS_MRMR:<id>") and paired two by two in that order, the first of
a pair being the fixed image. The files are copied as they are in the archive.
"""
import hashlib
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

REPEATS = {518, 522, 532, 594}  # second and third scans of a patient, by the archive's metadata

archive, out = open_zip(sys.argv[1]), Path(sys.argv[2])
scans = {}  # id: (image, labels) in the archive
for item in archive.namelist():
    match = re.fullmatch(r"amos22/labels(Tr|Va)/amos_(\d{4})\.nii\.gz", item)
    if match and int(match[2]) >= 500 and int(match[2]) not in REPEATS:
        scans[match[2]] = (f"amos22/images{match[1]}/amos_{match[2]}.nii.gz", item)
order = sorted(scans, key=lambda i: hashlib.sha256(f"2026:AMOS_MRMR:{i}".encode()).hexdigest())
for fixed, moving in zip(order[::2], order[1::2]):
    if sys.argv[3:] and f"pair_{fixed}_{moving}" not in sys.argv[3:]:
        continue
    folder = out / f"pair_{fixed}_{moving}"
    folder.mkdir(parents=True, exist_ok=True)
    for side, scan in (("fixed", fixed), ("moving", moving)):
        for item, name in zip(scans[scan], (f"{side}_MR.nii.gz", f"{side}_labels.nii.gz")):
            with archive.open(item) as source, open(folder / name, "wb") as target:
                shutil.copyfileobj(source, target, 1 << 24)
    print(folder.name, flush=True)
