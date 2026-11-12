"""PENGWIN 2026, femur part: one folder a CT of a proximal femoral fracture, from the training archives of tasks 1
and 2 of the PENGWIN 2026 challenge on Zenodo (record 19732767, version v1): PENGWIN26_task1_2_train_part3.zip
(subjects 251 to 335, 4.9 GB) and PENGWIN26_task1_2_train_part4.zip (336 to 420, 4.3 GB).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The pool is the 170 femur subjects, 251 to 420. Only the members asked for are read from the archives, by HTTP ranges
(40 to 120 MB a case), nothing written to RAW. Each subject folder holds image.mha, the CT cut to one side of the body
around the hip and thigh, and label.mha, one value a fragment of the femur, 151 to 200. For each case:

- CT.mha: the provider's image.mha byte for byte, in Hounsfield units (stored as 16- or 32-bit integers, 32- or
  64-bit floats, all integer-valued);
- labels.nii.gz: 1 where label.mha holds a femur fragment (151 to 200), on the CT's grid: the fragments merged into
  one bone, as PENGWIN's anatomy scores merge them.

The pelvic subjects of the same archives (001 to 200) are not read. Uses SimpleITK and numpy, and requests.
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL = "https://zenodo.org/api/records/19732767/files/{}/content"
PARTS = {3: range(251, 336), 4: range(336, 421)}  # the femur subjects of each archive (the record's README.md)
SIZES = {3: 4904345444, 4: 4303523011}  # the archives of version v1 (md5 9faab115... and a3f58363...)

if sys.argv[1] == "--pool":
    for part in PARTS.values():
        for n in part:
            (Path(sys.argv[2]) / f"{n:03d}").mkdir(parents=True, exist_ok=True)
    sys.exit()

archives = {}
for part in PARTS:
    archives[part] = open_zip(URL.format(f"PENGWIN26_task1_2_train_part{part}.zip"))
    assert archives[part].fp.raw.size == SIZES[part], "the deposit changed"
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
out = Path(sys.argv[2])
for case in sys.argv[3:] or info["cases"] + info["development"]:
    part = next(p for p, ids in PARTS.items() if int(case) in ids)
    member = f"PENGWIN26_task1_2_train_part{part}/{case}/"
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    with archives[part].open(member + "image.mha") as stream, open(folder / "CT.mha", "wb") as file:
        shutil.copyfileobj(stream, file, 1 << 24)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        fragments = sitk.ReadImage(archives[part].extract(member + "label.mha", tmp))
    values = sitk.GetArrayViewFromImage(fragments)
    found = set(np.unique(values).tolist()) - {0}
    assert found and all(151 <= v <= 200 for v in found), f"{case}: labels {sorted(found)} outside the femur's 151 to 200"
    femur = sitk.GetImageFromArray((values > 0).astype(np.uint8))
    femur.CopyInformation(fragments)
    sitk.WriteImage(femur, str(folder / "labels.nii.gz"), True)
    print(case, fragments.GetSize(), f"{len(found)} fragments", flush=True)
