"""T2-weighted Kidney MRI: one folder a subject, from the dataset's two archives (Healthy_Control.zip, 76,955,226 bytes,
and CKD.zip, 83,338,533 bytes, of zenodo.org/records/5153568, version v1.0.0), read by HTTP ranges.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Only the members of the subjects asked for are downloaded, nothing to RAW, and zipfile checks each one's CRC. The pool
is the 60 subjects. Needs requests.

The archives hold a scan and its mask a file each, <subject>_T2W.nii.gz and <subject>_T2W_mask.nii.gz, for the 60
subjects of subject_information.csv: HC_01 to HC_30, healthy volunteers, and CKD_01 to CKD_30, patients with chronic
kidney disease. The ten subjects scanned five times in one session, HC_26 to HC_30 and CKD_26 to CKD_30, have
<subject>_T2W_1 to _5 instead: they keep their first scan, so that a subject is one case. The scan and its mask are
copied byte for byte as T2W.nii.gz and T2W_mask.nii.gz; nothing is changed (the masks of some subjects are stored as
floats, 0.0 and 1.0, which the scorer reads as labels).
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL = "https://zenodo.org/api/records/5153568/files/{}.zip/content"
SIZES = {"Healthy_Control": 76955226, "CKD": 83338533}

scans = {}  # subject: its archive and the member of its first scan
for name, size in SIZES.items():
    archive = open_zip(URL.format(name))
    if archive.fp.raw.size != size:
        raise SystemExit(f"{name}.zip is not the archive pinned")
    for member in archive.namelist():
        if member.endswith(("_T2W.nii.gz", "_T2W_1.nii.gz")):
            scans[member.split("_T2W")[0]] = archive, member
if sys.argv[1] == "--pool":
    for subject in scans:
        (Path(sys.argv[2]) / subject).mkdir(parents=True, exist_ok=True)
    sys.exit()

info = json.loads((Path(__file__).resolve().parent / "dataset.json").read_text())
out = Path(sys.argv[2])
for subject in sys.argv[3:] or info["cases"] + info["development"]:
    archive, scan = scans[subject]
    (out / subject).mkdir(parents=True, exist_ok=True)
    for member, file in ((scan, "T2W.nii.gz"), (scan.replace(".nii.gz", "_mask.nii.gz"), "T2W_mask.nii.gz")):
        with archive.open(member) as source, open(out / subject / file, "wb") as target:
            shutil.copyfileobj(source, target, 1 << 24)
    print(subject, flush=True)
