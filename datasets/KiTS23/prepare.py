"""KiTS23 (CC BY-NC-SA 4.0): one folder a case, the preoperative CT and its kidneys, tumours and cysts, from the
challenge's imaging repository on Hugging Face (datasets/neheller/KiTS-Challenge-Imaging, not gated), read at the
commit pinned below.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The repository holds the 489 training cases of KiTS23, images/case_<n>.nii.gz and segmentations/case_<n>.nii.gz
(0 background, 1 kidney, 2 tumour, 3 cyst), each file checked here against the SHA-256 the repository's listing
gives, and downloaded into the case's folder of OUT, nothing to RAW. Each case is a patient's most recent
contrast-enhanced preoperative CT, corticomedullary or nephrogenic.

- image.nii.gz: the repository's image byte for byte, in Hounsfield units;
- labels.nii.gz: the repository's segmentation byte for byte, on the image's grid.

Cases 00000 to 00209 are KiTS19's training set, TCIA's C4KC-KiTS, which KiTSCT, SAROSBodyCT and AorticTreeCTA hold:
they are not in the pool, which is the other 279. Needs requests.
"""
import hashlib
import json
import sys
from pathlib import Path

import requests

REPOSITORY = "https://huggingface.co/datasets/neheller/KiTS-Challenge-Imaging"
COMMIT = "65f1f295873a326230153c7e1de0c7dba10f0b29"

listing = {}
for folder in ("images", "segmentations"):
    reply = requests.get(f"https://huggingface.co/api/datasets/neheller/KiTS-Challenge-Imaging/tree/{COMMIT}/{folder}?limit=1000", timeout=600)
    reply.raise_for_status()
    listing.update({item["path"]: item["lfs"]["oid"] for item in reply.json()})
cases = sorted({Path(path).name[:-len(".nii.gz")] for path in listing} - {f"case_{n:05d}" for n in range(210)})
assert len(listing) == 978 and len(cases) == 279, "the repository changed"

if sys.argv[1] == "--pool":
    for case in cases:
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

info = json.loads((Path(__file__).parent / "dataset.json").read_text())
out = Path(sys.argv[2])
for case in sys.argv[3:] or info["cases"] + info["development"]:
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    for source, target in (("images", "image.nii.gz"), ("segmentations", "labels.nii.gz")):
        path, digest = f"{source}/{case}.nii.gz", hashlib.sha256()
        with requests.get(f"{REPOSITORY}/resolve/{COMMIT}/{path}", stream=True, timeout=600) as reply, open(folder / target, "wb") as file:
            reply.raise_for_status()
            for chunk in reply.iter_content(1 << 22):
                file.write(chunk)
                digest.update(chunk)
        if digest.hexdigest() != listing[path]:
            raise SystemExit(f"{path}: not the file of commit {COMMIT}")
    print(case, flush=True)
