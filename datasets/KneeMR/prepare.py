"""OAIZIB-CM: one folder a pair of subjects, from the dataset's four archives (imagesTr, imagesTs, labelsTr,
labelsTs .zip of huggingface.co/datasets/YongchengYAO/OAIZIB-CM at the revision pinned, no account, the same files as
zenodo.org/records/14934086), read by HTTP ranges.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The pool is the 253 pairs below. Only the files of the subjects asked for are read out of the archives (about 25 MB a
subject), not the 12.6 GB of the dataset, nothing to RAW: the archives' sizes are checked against the ones pinned and
zipfile checks each member's CRC.

The pair is the sagittal 3D DESS MR of the right knee of two subjects of the Osteoarthritis Initiative at baseline,
each on its own grid, with the dataset's labels: 1 femur, 2 femoral cartilage, 3 tibia, 4 medial and 5 lateral tibial
cartilage. All 507 subjects are right knees (KneeSide 1 in info/subInfo_*.xlsx, "right" in kneeSideInfo.csv), so no
image is flipped. The subjects are put in the order of sha256("2026:KneeMR:<subject>") and paired two by two in that
order; a subject enters one pair only, and the last of the 507 stays out. A pair is named by its two subjects' numbers,
fixed first (oaizib_017 and oaizib_358 make 017_358).

The files are copied byte for byte, renamed fixed.nii.gz, fixed_labels.nii.gz, moving.nii.gz and
moving_labels.nii.gz. A pair stops with an error when a label map is not on its image's grid, lacks one of the five
labels, or does not sit where a right knee puts it (the femur above the tibia, the medial tibial cartilage on the
patient's left of the lateral one). Uses SimpleITK and requests.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL = "https://huggingface.co/datasets/YongchengYAO/OAIZIB-CM/resolve/d2af7abff1e9bb85212bdd70e11d60bbb21939fa/{}.zip"
SIZES = {"imagesTr": 10032464145, "imagesTs": 2544663978, "labelsTr": 57538129, "labelsTs": 14122969}

archives = {name: open_zip(URL.format(name), expires=600) for name in SIZES}  # the Hub answers with a signed link that expires
if any(archives[name].fp.raw.size != size for name, size in SIZES.items()):
    raise SystemExit("the archives are not the ones pinned")
members = {}  # subject -> (image member, labels member)
for split in ("Tr", "Ts"):
    for member in archives[f"labels{split}"].namelist():
        if member.endswith(".nii.gz"):
            subject = Path(member).name[:-len(".nii.gz")]
            members[subject] = (f"images{split}", f"images{split}/{subject}_0000.nii.gz"), (f"labels{split}", member)


def grid(path: Path) -> np.ndarray:
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    return np.concatenate([reader.GetSize(), reader.GetOrigin(), reader.GetSpacing(), reader.GetDirection()])


def sound(path: Path) -> bool:
    """The five labels, the femur above the tibia, the medial tibial cartilage on the patient's left (LPS +x) of the
    lateral one, as in a right knee."""
    shapes = sitk.LabelShapeStatisticsImageFilter()
    shapes.Execute(sitk.ReadImage(str(path)))
    if sorted(shapes.GetLabels()) != [1, 2, 3, 4, 5]:
        return False
    centre = {k: shapes.GetCentroid(k) for k in shapes.GetLabels()}
    return centre[1][2] > centre[3][2] and centre[4][0] > centre[5][0]


subjects = sorted(members, key=lambda s: hashlib.sha256(f"2026:KneeMR:{s}".encode()).hexdigest())
pairs = {f"{f[-3:]}_{m[-3:]}": (f, m) for f, m in zip(subjects[::2], subjects[1::2])}
if sys.argv[1] == "--pool":
    for name in pairs:
        (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    sys.exit()

out = Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for name in sys.argv[3:] or info["cases"] + info["development"]:
    (out / name).mkdir(parents=True, exist_ok=True)
    for side, subject in zip(("fixed", "moving"), pairs[name]):
        (images, image), (labels, label) = members[subject]
        for zipped, member, file in ((images, image, f"{side}.nii.gz"), (labels, label, f"{side}_labels.nii.gz")):
            with archives[zipped].open(member) as stream, open(out / name / file, "wb") as copy:
                shutil.copyfileobj(stream, copy, 1 << 22)
        if not np.allclose(grid(out / name / f"{side}_labels.nii.gz"), grid(out / name / f"{side}.nii.gz"), atol=1e-3):
            raise SystemExit(f"{subject}: the labels are not on the image's grid")
        if not sound(out / name / f"{side}_labels.nii.gz"):
            raise SystemExit(f"{subject}: the labels are not where a right knee puts them")
    print(name, "written", flush=True)
