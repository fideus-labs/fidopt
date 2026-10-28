"""MSLesSeg, multiple sclerosis lesions: one folder a patient, from figshare (doi.org/10.6084/m9.figshare.27919209).

    python prepare.py SOURCE OUT [P54 ...]

SOURCE is "MSLesSeg Dataset.zip" of the record (1.47 GB, md5 cb30cfb13b0981443c300a5e51dd91cd), its URL
(https://ndownloader.figshare.com/files/52771814), from which only the patients asked for are read (HTTP range
requests, about 3 MB a patient), or the folder that holds the archive unpacked (its "MSLesSeg Dataset" folder, as
datasets/MSLesSeg/prepare.py reads it). A patient keeps the dataset's name, P1 to P75; by default the descriptor's test
and development patients. Needs SimpleITK, and requests for the URL.

The provider registered every series to MNI152 (FSL's flirt, 12 degrees of freedom, onto MNI152_T1_1mm) and
skull-stripped it (bet), and the lesions were drawn on that registered FLAIR. Two files of a patient's visit are copied
byte for byte: the FLAIR (test/<patient>/<patient>_FLAIR.nii.gz, or train/<patient>/T1/<patient>_T1_FLAIR.nii.gz) as
FLAIR.nii.gz and its lesion mask (the same name ending in _MASK, 1 inside) as MASK.nii.gz; the script checks that the two
share one grid and that the mask holds a lesion. The visit's T1 and T2, registered to MNI152 each on its own, are left
out: a case holds one image.

Only the patients with one visit are read: the 22 test patients (P54 to P75) and the 28 training patients with one
visit. The 25 training patients with two visits or more are the registration dataset MSLesSeg's: they are refused.
"""
import json
import shutil
import sys
from pathlib import Path

import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

source, out = sys.argv[1], Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
if Path(source).is_dir():  # the archive unpacked
    names = [str(p.relative_to(Path(source).parent)) + "/" * p.is_dir() for p in Path(source).rglob("*")]
    member = lambda name: open(Path(source).parent / name, "rb")
else:
    archive = open_zip(source)
    names, member = archive.namelist(), archive.open
for patient in sys.argv[3:] or info["cases"] + info["development"]:
    visits = {n.split("/")[3] for n in names if n.startswith(f"MSLesSeg Dataset/train/{patient}/") and n.count("/") > 3}
    if len(visits) > 1:
        raise SystemExit(f"{patient}: {len(visits)} visits, a patient of the registration dataset MSLesSeg")
    stem = f"MSLesSeg Dataset/train/{patient}/T1/{patient}_T1" if visits else f"MSLesSeg Dataset/test/{patient}/{patient}"
    (out / patient).mkdir(parents=True, exist_ok=True)
    for name in ("FLAIR", "MASK"):
        with member(f"{stem}_{name}.nii.gz") as stream, open(out / patient / f"{name}.nii.gz", "wb") as copy:
            shutil.copyfileobj(stream, copy, 1 << 24)
    image, mask = (sitk.ReadImage(str(out / patient / f"{name}.nii.gz")) for name in ("FLAIR", "MASK"))
    assert image.IsSameImageGeometryAs(mask) and sitk.GetArrayFromImage(mask).any(), f"{patient}: the mask is off its image's grid, or empty"
    print(patient, flush=True)
