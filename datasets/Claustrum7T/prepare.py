"""Claustrum 7T (github.com/navonacalarco/Claustrum, CC BY 4.0): one folder a volunteer, the brain-masked 7 T MP2RAGE
image and the claustrum on each side as drawn by hand.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The repository, read at commit ff1e624, holds two Maastricht 7 T sets of ten volunteers in Git LFS:
MRI/data/<set>/sub-<nn>_acq-MP2RAGE_run-1_mod-UNI_rr-moco_mag_res_dePadded_defaced_MPRAGEised_brain.nii.gz and
MRI/segmentations/<set>/sub-<nn>_segmentation_manual.nii.gz, <set> 0p7 (0.7 mm) or 1p0 (1.0 mm). Each file is fetched
from GitHub's LFS store and checked against the SHA-256 its pointer at that commit names, straight to OUT, nothing to
RAW. A case is <set>_sub-<nn>; the pool is the 20. The 0.5 mm set's segmentations lie on an average of three runs that
the repository does not hold: it is not used.

- image.nii.gz: the image byte for byte.
- labels.nii.gz: the segmentation byte for byte, 1 the left claustrum, 2 the right.

Needs requests.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import requests

COMMIT = "ff1e62461c09b5208e9a8aa9764a51d0dd41e359"
IMAGE = "MRI/data/{}/{}_acq-MP2RAGE_run-1_mod-UNI_rr-moco_mag_res_dePadded_defaced_MPRAGEised_brain.nii.gz"
LABELS = "MRI/segmentations/{}/{}_segmentation_manual.nii.gz"


def fetch(path: str) -> bytes:
    pointer = requests.get(f"https://raw.githubusercontent.com/navonacalarco/Claustrum/{COMMIT}/{path}", timeout=60).text
    sha256 = re.search(r"oid sha256:([0-9a-f]{64})", pointer)[1]
    content = requests.get(f"https://media.githubusercontent.com/media/navonacalarco/Claustrum/{COMMIT}/{path}", timeout=600).content
    assert hashlib.sha256(content).hexdigest() == sha256, f"{path}: not the file of commit {COMMIT[:7]}"
    return content


cases = [f"{s}_sub-{n:02d}" for s in ("0p7", "1p0") for n in range(1, 11)]
if sys.argv[1] == "--pool":
    for case in cases:
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for case in sys.argv[3:] or info["cases"] + info["development"]:
    folder = Path(sys.argv[2]) / case
    folder.mkdir(parents=True, exist_ok=True)
    resolution, subject = case.split("_")
    (folder / "image.nii.gz").write_bytes(fetch(IMAGE.format(resolution, subject)))
    (folder / "labels.nii.gz").write_bytes(fetch(LABELS.format(resolution, subject)))
    print(case, flush=True)
