"""PanSegData (osf.io/kysnj, CC BY-NC 4.0): one folder a T2-weighted abdominal MR, the image and its pancreas mask.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The deposit's t2.zip (version 1, 1,551,270,735 bytes) holds 382 T2-weighted scans in nnU-Net's layout,
t2/imagesTr/<centre>_<nnnn>_0000.nii.gz and t2/labelsTr/<centre>_<nnnn>.nii.gz (centres AHN, MCA, MCF, NWU, NYU), one
a participant, the pool: only the members of a case are read, by HTTP range requests, nothing to RAW. A case is named
as the deposit names it (NYU_0001). The T1-weighted scans (t1.zip), of the same participants, are not used.

- image.nii.gz: the deposit's image byte for byte.
- labels.nii.gz: the deposit's mask, 1 the pancreas, byte for byte; it lies on the image's grid.

Needs SimpleITK, numpy and requests.
"""
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

T2 = "https://files.osf.io/v1/resources/kysnj/providers/osfstorage/664ccfd6ffd640214c7a0ec6?version=1"

deposit = open_zip(T2, expires=50)  # OSF answers with a signed link that lives 60 s
assert deposit.fp.raw.size == 1551270735, "the deposit changed"  # BufferedReader over fetch.Remote
cases = sorted(re.fullmatch(r"t2/labelsTr/(\w+)\.nii\.gz", m)[1] for m in deposit.namelist() if m.startswith("t2/labelsTr/") and m.endswith(".nii.gz"))
assert len(cases) == 382, "the deposit changed"

if sys.argv[1] == "--pool":
    for case in cases:
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for case in sys.argv[3:] or info["cases"] + info["development"]:
    folder = Path(sys.argv[2]) / case
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "image.nii.gz").write_bytes(deposit.read(f"t2/imagesTr/{case}_0000.nii.gz"))
    (folder / "labels.nii.gz").write_bytes(deposit.read(f"t2/labelsTr/{case}.nii.gz"))
    image, labels = (sitk.ReadImage(str(folder / f)) for f in ("image.nii.gz", "labels.nii.gz"))
    values = np.unique(sitk.GetArrayViewFromImage(labels))
    assert set(values.tolist()) <= {0, 1} and values.max() == 1, (case, values)
    assert image.GetSize() == labels.GetSize() and np.allclose(image.GetSpacing(), labels.GetSpacing(), atol=1e-4) and \
        np.allclose(image.GetOrigin(), labels.GetOrigin(), atol=1e-2) and np.allclose(image.GetDirection(), labels.GetDirection(), atol=1e-4), case
    ml = np.count_nonzero(sitk.GetArrayViewFromImage(labels)) * np.prod(image.GetSpacing()) / 1000
    print(case, image.GetSize(), np.round(image.GetSpacing(), 3).tolist(), f"{ml:.1f} mL", flush=True)
