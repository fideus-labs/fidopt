"""CirrMRI600+ (osf.io/cuk24, CC BY-NC 4.0): one folder a patient with liver cirrhosis, a T2-weighted abdominal MR and
its liver mask.

    python prepare.py --pool OUT [--train]   one empty folder a case of the provider's test (or training) split, for fidopt draw
    python prepare.py OUT [CASE ...]         the cases named, by default the descriptor's test and development cases

The deposit's Cirrhosis_T2_3D.zip (version 1, 1,896,990,525 bytes) holds 318 T2-weighted scans, one a patient, in the
provider's split: Cirrhosis_T2_3D/{train,valid,test}_{images,masks}/<patient>.nii.gz (256, 31 and 31 scans). Only
the members of a case are read, by HTTP range requests. A case is named after its patient (58). The T1-weighted
scans (Cirrhosis_T1_3D.zip), of the same patients, and the healthy subjects are not used.

- image.nii.gz: the deposit's image byte for byte.
- labels.nii.gz: the deposit's mask, 1 the liver, byte for byte.

Needs SimpleITK, numpy and requests.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

T2 = "https://files.osf.io/v1/resources/cuk24/providers/osfstorage/672992cad3e5ca0f86f74146?version=1"

deposit = open_zip(T2, expires=50)  # OSF answers with a signed link that lives 60 s
assert deposit.fp.raw.size == 1896990525, "the deposit changed"
split = {}  # patient: its member's split
for member in deposit.namelist():
    if found := re.fullmatch(r"Cirrhosis_T2_3D/(train|valid|test)_masks/(\d+)\.nii\.gz", member):
        split[found[2]] = found[1]
assert len(split) == 318, "the deposit changed"

if sys.argv[1] == "--pool":
    for case in [p for p, s in split.items() if s == ("train" if "--train" in sys.argv else "test")]:
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for case in sys.argv[2:] or info["cases"] + info["development"]:
    folder = Path(sys.argv[1]) / case
    folder.mkdir(parents=True, exist_ok=True)
    for kind, name in (("images", "image.nii.gz"), ("masks", "labels.nii.gz")):
        (folder / name).write_bytes(deposit.read(f"Cirrhosis_T2_3D/{split[case]}_{kind}/{case}.nii.gz"))
    image, labels = (sitk.ReadImage(str(folder / f)) for f in ("image.nii.gz", "labels.nii.gz"))
    values = np.unique(sitk.GetArrayViewFromImage(labels))
    assert set(values.tolist()) <= {0, 1} and values.max() == 1, (case, values)
    assert image.GetSize() == labels.GetSize() and np.allclose(image.GetSpacing(), labels.GetSpacing(), atol=1e-4) and \
        np.allclose(image.GetOrigin(), labels.GetOrigin(), atol=1e-2) and np.allclose(image.GetDirection(), labels.GetDirection(), atol=1e-4), case
    ml = np.count_nonzero(sitk.GetArrayViewFromImage(labels)) * np.prod(image.GetSpacing()) / 1000
    print(case, split[case], image.GetSize(), np.round(image.GetSpacing(), 3).tolist(), f"{ml:.0f} mL", flush=True)
