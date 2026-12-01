"""MSLesSeg, multiple sclerosis lesions: one folder a patient, from figshare (doi.org/10.6084/m9.figshare.27919209).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

"MSLesSeg Dataset.zip" of the record (1,473,284,755 bytes, md5 cb30cfb13b0981443c300a5e51dd91cd) is read from its URL
(https://ndownloader.figshare.com/files/52771814), without an account, only the patients asked for (HTTP range
requests, about 3 MB a patient), nothing kept in RAW: its size is checked against the one pinned (the MD5 is
figshare's, not checked) and zipfile checks each member's CRC. A patient keeps the dataset's name, P1 to P75. Needs
SimpleITK and requests.

The provider registered every series to MNI152 (FSL's flirt, 12 degrees of freedom, onto MNI152_T1_1mm) and
skull-stripped it (bet), and the lesions were drawn on that registered FLAIR. Two files of a patient's visit are copied
byte for byte: the FLAIR (test/<patient>/<patient>_FLAIR.nii.gz, or train/<patient>/T1/<patient>_T1_FLAIR.nii.gz) as
FLAIR.nii.gz and its lesion mask (the same name ending in _MASK, 1 inside) as MASK.nii.gz; the script checks that the two
share one grid and that the mask holds a lesion. The visit's T1 and T2, registered to MNI152 each on its own, are left
out: a case holds one image.

Only the patients with one visit are read, the pool, listed from the archive's members: the 22 test patients (P54 to
P75) and the 28 training patients with one visit. The 25 training patients with two visits or more are the
registration dataset MSLesSeg's: they are refused.
"""
import json
import shutil
import sys
from pathlib import Path

import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL, SIZE = "https://ndownloader.figshare.com/files/52771814", 1473284755

archive = open_zip(URL, expires=5)  # figshare's signed links last 10 s
if archive.fp.raw.size != SIZE:
    raise SystemExit(f"{URL} is not the archive pinned")
names = archive.namelist()


def visits(patient: str) -> set[str]:
    """The patient's visits in train/, none for a test patient."""
    return {n.split("/")[3] for n in names if n.startswith(f"MSLesSeg Dataset/train/{patient}/") and n.count("/") > 3}


if sys.argv[1] == "--pool":
    for patient in {n.split("/")[2] for n in names if n.startswith(("MSLesSeg Dataset/train/", "MSLesSeg Dataset/test/"))}:
        if len(visits(patient)) <= 1:
            (Path(sys.argv[2]) / patient).mkdir(parents=True, exist_ok=True)
    sys.exit()

out = Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
for patient in sys.argv[3:] or info["cases"] + info["development"]:
    seen = visits(patient)
    if len(seen) > 1:
        raise SystemExit(f"{patient}: {len(seen)} visits, a patient of the registration dataset MSLesSeg")
    stem = f"MSLesSeg Dataset/train/{patient}/T1/{patient}_T1" if seen else f"MSLesSeg Dataset/test/{patient}/{patient}"
    (out / patient).mkdir(parents=True, exist_ok=True)
    for name in ("FLAIR", "MASK"):
        with archive.open(f"{stem}_{name}.nii.gz") as stream, open(out / patient / f"{name}.nii.gz", "wb") as copy:
            shutil.copyfileobj(stream, copy, 1 << 24)
    image, mask = (sitk.ReadImage(str(out / patient / f"{name}.nii.gz")) for name in ("FLAIR", "MASK"))
    assert image.IsSameImageGeometryAs(mask) and sitk.GetArrayFromImage(mask).any(), f"{patient}: the mask is off its image's grid, or empty"
    print(patient, flush=True)
