"""Lung250M-4B: one folder a pair, from the dataset's public share (cloud.imi.uni-luebeck.de/s/s64fqbPpXNexBPP, no
account), read file by file through its WebDAV address.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A pair's files are downloaded whole, nothing to RAW, once one WebDAV listing finds the folders read with the ETags
pinned (ETAGS: a folder's changes with anything in it). The pool is the 99 pairs whose images the share holds
(imagesTr, imagesTs) but 054 to 056, below. Needs torch, to read the dataset's landmark file, numpy and requests.

The share's lms_validation.pth holds, for 27 pairs, the landmarks its authors placed by hand: one row a point, the
voxel index (x, y, z, from 0) in image _1 then in image _2. Twelve of those pairs enter the corpus:

    094, 097        TCIA-Ventilation
    114 to 123      TCIA-NLST: the scans of Learn2Reg NLST's ten validation pairs, here with manual landmarks

The others stay out: 054 to 056 are Learn2Reg LungCT's validation pairs (L2R_LungCT scores them), 002 and 008 are
EMPIRE10 scans and 104 to 113 DIR-Lab COPDgene scans, which the share does not hold.

The development pairs (the descriptor's) are training pairs of the share: their correspondences are corrField's
(corrfieldTr/<case>.csv, the same columns), automatic, not placed by hand.
"""
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session

SHARE = "https://cloud.imi.uni-luebeck.de/public.php/dav/files/s64fqbPpXNexBPP/"
ETAGS = {"imagesTr/": "648eb81211570", "imagesTs/": "648eb7ed32da8", "masksTr/": "64898262ed638",
         "masksTs/": "648981f5d9bed", "corrfieldTr/": "6489d77746db6",
         "lms_validation.pth": "7756a9cbd765541b0032c2b9f8dc7717"}
CASES = (94, 97, *range(114, 124))
POOL = [n for n in range(12, 124) if not 54 <= n <= 56 and not 104 <= n <= 113]

if sys.argv[1] == "--pool":
    for case in POOL:
        (Path(sys.argv[2]) / f"case_{case:03d}").mkdir(parents=True, exist_ok=True)
    sys.exit()

session, out = _session(), Path(sys.argv[2])
listing = session.request("PROPFIND", SHARE, headers={"Depth": "1", "X-Requested-With": "XMLHttpRequest"}, timeout=600)
listing.raise_for_status()
found = re.findall(r"/s64fqbPpXNexBPP/([^<]*)</d:href>.*?<d:getetag>&quot;(\w+)&quot;", listing.text, re.S)
if not ETAGS.items() <= set(found):
    raise SystemExit("the share changed since its ETags were pinned")


def get(path: str) -> bytes:
    reply = session.get(SHARE + path, timeout=600)
    reply.raise_for_status()
    return reply.content


info = json.loads((Path(__file__).parent / "dataset.json").read_text())
landmarks = torch.load(io.BytesIO(get("lms_validation.pth")), map_location="cpu", weights_only=False)
for name in sys.argv[3:] or info["cases"] + info["development"]:
    manual = int(name[5:]) in CASES
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    for side, index in (("fixed", 1), ("moving", 2)):
        for kind, file in (("images", "CT"), ("masks", "lungmask")):
            data = get(f"{kind}{'Ts' if manual else 'Tr'}/{name}_{index}.nii.gz")
            (folder / f"{side}_{file}.nii.gz").write_bytes(data)
    points = landmarks[str(int(name[5:]))].numpy() if manual else np.loadtxt(io.BytesIO(get(f"corrfieldTr/{name}.csv")), delimiter=",")
    np.savetxt(folder / "fixed_landmarks.csv", points[:, :3], fmt="%.6f", delimiter=",")
    np.savetxt(folder / "moving_landmarks.csv", points[:, 3:], fmt="%.6f", delimiter=",")
    print(folder.name, len(points), "landmarks" if manual else "automatic correspondences", flush=True)
