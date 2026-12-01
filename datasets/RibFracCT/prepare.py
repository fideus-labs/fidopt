"""RibFrac (CC BY-NC 4.0): one folder a patient, the chest-abdomen CT and its rib fractures, from the training and
tuning sets of the RibFrac challenge on Zenodo (records 3893508 and 3893498, the two parts of the training set, and
3893496, the tuning set, version v1.0).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Each record holds a zip of CTs (<patient>-image.nii.gz), a zip of label maps (<patient>-label.nii.gz, one value a
fracture) and a CSV giving each value's type (1 displaced, 2 non-displaced, 3 buckle, 4 segmental, -1 a fracture of
unknown type, 0 background). Only the members asked for are read from the zips, by HTTP ranges (about 110 MB a CT),
nothing to RAW.

- image.nii.gz: the deposit's CT byte for byte, in Hounsfield units;
- labels.nii.gz: 1 where the label map holds a fracture, whatever its type, on the CT's grid.

The 160 CTs of the test set have no public labels and are not read. The pool is the 480 patients of the 500 labelled
ones whose CSV lists at least one fracture (20 of the tuning set list none). Needs SimpleITK, numpy and requests.
"""
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np
import requests
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL = "https://zenodo.org/api/records/{}/files/{}/content"
PARTS = [("3893508", "ribfrac-train-images-1.zip", "ribfrac-train-labels-1.zip", "ribfrac-train-info-1.csv", "Part1/"),
         ("3893498", "ribfrac-train-images-2.zip", "ribfrac-train-labels-2.zip", "ribfrac-train-info-2.csv", "Part2/"),
         ("3893496", "ribfrac-val-images.zip", "ribfrac-val-labels.zip", "ribfrac-val-info.csv", "")]
SIZES = {"ribfrac-train-images-1.zip": 36605667168, "ribfrac-train-images-2.zip": 14562971473, "ribfrac-val-images.zip": 8729000113}

codes, where = {}, {}  # patient: its label codes; patient: its part
for part in PARTS:
    reply = requests.get(URL.format(part[0], part[3]), timeout=600)
    reply.raise_for_status()
    for row in csv.DictReader(io.StringIO(reply.text)):
        codes.setdefault(row["public_id"], {})[int(row["label_id"])] = int(row["label_code"])
        where[row["public_id"]] = part
cases = sorted((p for p, c in codes.items() if any(v != 0 for v in c.values())), key=lambda p: int(p[len("RibFrac"):]))
assert len(codes) == 500 and len(cases) == 480, "the deposit changed"

if sys.argv[1] == "--pool":
    for case in cases:
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

archives = {}
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
out = Path(sys.argv[2])
for case in sys.argv[3:] or info["cases"] + info["development"]:
    record, images, labels, _, prefix = where[case]
    for name in (images, labels):
        if name not in archives:
            archives[name] = open_zip(URL.format(record, name))
            assert SIZES.get(name, archives[name].fp.raw.size) == archives[name].fp.raw.size, "the deposit changed"
    prefix = prefix or images[:-len(".zip")] + "/"
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "image.nii.gz").write_bytes(archives[images].read(f"{prefix}{case}-image.nii.gz"))
    (folder / "fractures.nii.gz").write_bytes(archives[labels].read(f"{prefix.replace('images', 'labels')}{case}-label.nii.gz"))
    ct, fractures = sitk.ReadImage(str(folder / "image.nii.gz")), sitk.ReadImage(str(folder / "fractures.nii.gz"))
    (folder / "fractures.nii.gz").unlink()
    values = sitk.GetArrayViewFromImage(fractures)
    found = set(np.unique(values).tolist())
    assert found <= set(codes[case]), (case, "values the CSV does not list", sorted(found - set(codes[case])))
    assert fractures.GetSize() == ct.GetSize() and np.allclose(fractures.GetOrigin(), ct.GetOrigin(), atol=1e-3), (case, "off the CT's grid")
    mask = sitk.GetImageFromArray((values > 0).astype(np.uint8))
    mask.CopyInformation(ct)
    sitk.WriteImage(mask, str(folder / "labels.nii.gz"), True)
    print(case, ct.GetSize(), np.round(ct.GetSpacing(), 3).tolist(), f"{len(found) - 1} fractures",
          f"{(values > 0).sum() * np.prod(ct.GetSpacing()) / 1000:.2f} mL", flush=True)
