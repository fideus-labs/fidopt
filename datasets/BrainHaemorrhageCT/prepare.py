"""BHSD, brain haemorrhage segmentation: one folder a head CT, from the authors' Hugging Face deposit Wendy-Fly/BHSD
(once WuBiao/BHSD), label_192.zip at the revision pinned (1,446,135,083 bytes), and their split, dataset.json in
github.com/White65534/BHSD at the commit pinned (checked by SHA-256).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The pool is the provider's split, its test cases then its training cases (the development cases' pool). The archive
is read by HTTP ranges, only the members asked for, nothing to RAW; its size is checked against the one pinned and
zipfile checks each member's CRC. A case, named as the provider names it (ID_<patient>_ID_<study> of the RSNA
Intracranial Hemorrhage Detection data), gets image.nii.gz (label_192/images/<case>.nii.gz) and labels.nii.gz
(label_192/ground truths/<case>.nii.gz), both byte for byte: the CT in Hounsfield units in 32-bit floats, with the
scanner's padding around the reconstructed circle (-2048 or -3024) kept, and the label map on its grid, 1 epidural,
2 intraparenchymal, 3 intraventricular, 4 subarachnoid, 5 subdural. A case stops with an error when the label map is
not on the image's grid or holds another value. Needs SimpleITK, numpy and requests.
"""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

ARCHIVE = ("https://huggingface.co/datasets/Wendy-Fly/BHSD/resolve/e4751a31843ad7667b4459eaf3fd9698e6793beb/label_192.zip",
           1446135083)
SPLIT = ("https://raw.githubusercontent.com/White65534/BHSD/2c134161a06edcf0edd98aae8addc5cb8af88aae/dataset.json",
         "7ad46d8d827ab995a318e8a2a9701ffd94ac4a0ccc1fae5a5e3e02d778981595")

data = urllib.request.urlopen(SPLIT[0], timeout=300).read()
if hashlib.sha256(data).hexdigest() != SPLIT[1]:
    raise SystemExit("dataset.json is not the file pinned")
split = json.loads(data)
splits = {"test": [Path(p).name.removesuffix(".nii.gz") for p in split["test"]],
          "train": [Path(p["image"]).name.removesuffix(".nii.gz") for p in split["training"]]}
if sys.argv[1] == "--pool":
    for name in splits["test"] + splits["train"]:
        (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    sys.exit()

archive = open_zip(ARCHIVE[0], expires=600)  # the Hub answers with a signed link that expires
if archive.fp.raw.size != ARCHIVE[1]:
    raise SystemExit("label_192.zip is not the archive pinned")
out = Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for name in sys.argv[3:] or info["cases"] + info["development"]:
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "image.nii.gz").write_bytes(archive.read(f"label_192/images/{name}.nii.gz"))
    (folder / "labels.nii.gz").write_bytes(archive.read(f"label_192/ground truths/{name}.nii.gz"))
    image, labels = (sitk.ReadImage(str(folder / f"{f}.nii.gz")) for f in ("image", "labels"))
    same = image.GetSize() == labels.GetSize() and np.allclose(image.GetOrigin(), labels.GetOrigin(), atol=1e-3) and \
        np.allclose(image.GetSpacing(), labels.GetSpacing(), atol=1e-4) and np.allclose(image.GetDirection(), labels.GetDirection(), atol=1e-4)
    values = set(np.unique(sitk.GetArrayViewFromImage(labels)).tolist())
    if not same or not values <= {0, 1, 2, 3, 4, 5}:
        raise SystemExit(f"{name}: the label map is not on the image's grid or holds {sorted(values)}")
    print(name, sorted(values), flush=True)
