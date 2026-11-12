"""MRM NeAt mouse brain atlas (github.com/dama-lab/mouse-brain-atlas, GPL-3.0): one folder a mouse, its T2-weighted
MR and its 37 labelled structures.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The repository's NeAt folder, read at commit 61d2e01, holds Ma et al.'s single-specimen atlases re-oriented and bias
corrected, the left and right sides split and the fourth ventricle added: in_vivo/ (10 mice, 9.4 T, 0.1 mm, Ma 2008)
and ex_vivo/ (10 fixed, excised brains, 17.6 T, 0.047 mm, Ma 2005), each a template/<id>.nii.gz and a label/<id>.nii.gz.
A case is invivo_<id> or exvivo_<id>; the pool is the 20 (MICE). The files are read from the repository at that
commit, a label file held in RAW while it is read.

- image.nii.gz: the template file byte for byte.
- labels.nii.gz: the label file's values (0 to 40, whole numbers) as 8-bit integers on the same grid.

Needs SimpleITK, numpy and requests.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import requests
import SimpleITK as sitk

RAW = "https://raw.githubusercontent.com/dama-lab/mouse-brain-atlas/61d2e0155fc8a0cb77a21fdd7156436574083178/NeAt/{}/{}/{}.nii.gz"
MICE = {"invivo": ("in_vivo", ["A0", *(f"A{k}" for k in range(2, 10)), "A11"]), "exvivo": ("ex_vivo", [f"A{k}" for k in range(10)])}

if sys.argv[1] == "--pool":
    for prefix, (_, mice) in MICE.items():
        for mouse in mice:
            (Path(sys.argv[2]) / f"{prefix}_{mouse}").mkdir(parents=True, exist_ok=True)
    sys.exit()

raw = Path(sys.argv[1])
raw.mkdir(parents=True, exist_ok=True)
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for case in sys.argv[3:] or info["cases"] + info["development"]:
    prefix, mouse = case.split("_")
    folder = Path(sys.argv[2]) / case
    folder.mkdir(parents=True, exist_ok=True)
    for kind in ("template", "label"):
        reply = requests.get(RAW.format(MICE[prefix][0], kind, mouse), timeout=300)
        reply.raise_for_status()
        if kind == "template":
            (folder / "image.nii.gz").write_bytes(reply.content)
            continue
        with tempfile.NamedTemporaryFile(suffix=".nii.gz", dir=raw) as file:
            file.write(reply.content), file.flush()
            label = sitk.ReadImage(file.name)
        values = sitk.GetArrayFromImage(label)
        assert np.array_equal(values, np.round(values)) and 0 <= values.min() and values.max() <= 40, case
        labels = sitk.GetImageFromArray(values.astype(np.uint8))
        labels.CopyInformation(label)
        sitk.WriteImage(labels, str(folder / "labels.nii.gz"), True)
    print(case, label.GetSize(), np.round(label.GetSpacing(), 3).tolist(), sorted(np.unique(values).astype(int).tolist())[-1], flush=True)
