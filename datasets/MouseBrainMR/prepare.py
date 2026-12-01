"""MMB-MRI: one folder a pair of mice, from Science Data Bank (doi:10.57760/sciencedb.nb.00057, version V1, CC BY 4.0),
read file by file without an account.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The files and their ids come from the record's file tree (Science Data Bank's getAllUrl, version V1), and each file is
read from china.scidb.cn/download?fileId=<id> straight into OUT, nothing to RAW. The pool is the 23 pairs, listed from
the file tree alone. Uses SimpleITK, numpy and requests.

Only cohort_47mouse is used: the 47 mice whose 50-region labels were corrected by hand (the 28 of cohort_28mouse carry
atlas-mapped labels only). A pair is the T2-weighted image of two mice (images/T2.nii, copied as it is) with the label
map of each (labels/label_50regions.nii.gz, on the image's grid, stored as 64-bit floats: written as 8-bit integers,
every value checked to be a whole number from 0 to 50). The mice are put in the order of
sha256("2026:MouseBrainMR:<case_id>") and paired two by two in that order, the first fixed: 23 pairs, each mouse in
one pair only, the last mouse in none. A pair is named <fixed>_<moving>.

21 regions come once a side (SIDES, by the label map's own numbering) and 8 once for the brain. Every label map is
checked before it is written: its 50 regions present, its grid the image's, and each region named left on the left of
its counterpart named right (the larger LPS x), where the image's header and the left and right numbering of the
Dorr atlas both put it.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
import requests
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import Remote

TREE = "https://www.scidb.cn/api/sdb-filetree-service/getAllUrl?dataSetId=ce6faef5c96046fab55b9db6ee112793&version=V1"
FILE = "https://china.scidb.cn/download?fileId="
COHORT = "/V1/dataset_by_case/cohort_47mouse"
SIDES = {1: 30, 2: 31, 4: 33, 9: 37, 10: 38, 11: 39, 16: 41, 17: 42, 19: 44, 21: 45, 23: 47,  # left label: right label
         32: 3, 34: 5, 35: 6, 36: 7, 40: 15, 43: 18, 46: 22, 48: 25, 49: 27, 50: 29}

files = {}  # path in the record: file id
for url in requests.get(TREE, timeout=300).text.split():
    query = parse_qs(urlsplit(url).query)
    files[query["path"][0]] = query["fileId"][0]
mice = sorted({path.split("/")[4] for path in files if path.startswith(COHORT + "/")},
              key=lambda mouse: hashlib.sha256(f"2026:MouseBrainMR:{mouse}".encode()).hexdigest())
pairs = {f"{a}_{b}": (a, b) for a, b in zip(mice[::2], mice[1::2])}
if sys.argv[1] == "--pool":
    for name in pairs:
        (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    sys.exit()
out = Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())


def fetch(path: str, target: Path) -> Path:
    with Remote(FILE + files[path]) as remote, open(target, "wb") as stream:
        shutil.copyfileobj(remote, stream, 1 << 24)
    return target


for name in sys.argv[3:] or info["cases"] + info["development"]:
    if name not in pairs:
        raise SystemExit(f"{name}: not a pair")
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    for side, mouse in zip(("fixed", "moving"), pairs[name]):
        image = fetch(f"{COHORT}/{mouse}/images/T2.nii", folder / f"{side}_T2.nii")
        path = fetch(f"{COHORT}/{mouse}/labels/label_50regions.nii.gz", folder / f"{side}_labels.nii.gz")
        labels = sitk.ReadImage(str(path))
        values = sitk.GetArrayViewFromImage(labels)
        if not (np.array_equal(values, np.round(values)) and values.min() == 0 and values.max() == 50):
            raise SystemExit(f"{mouse}: the label map holds values other than 0 to 50")
        labels = sitk.Cast(labels, sitk.sitkUInt8)
        reader = sitk.ImageFileReader()
        reader.SetFileName(str(image))
        reader.ReadImageInformation()
        if labels.GetSize() != reader.GetSize() or not all(np.allclose(a, b, atol=1e-6) for a, b in (
                (labels.GetSpacing(), reader.GetSpacing()), (labels.GetOrigin(), reader.GetOrigin()), (labels.GetDirection(), reader.GetDirection()))):
            raise SystemExit(f"{mouse}: the label map is not on the image's grid")
        shapes = sitk.LabelShapeStatisticsImageFilter()
        shapes.Execute(labels)
        x = {k: shapes.GetCentroid(k)[0] for k in shapes.GetLabels()}
        if sorted(x) != list(range(1, 51)) or not all(x[left] > x[right] for left, right in SIDES.items()):
            raise SystemExit(f"{mouse}: a region is missing or on the other side")
        sitk.WriteImage(labels, str(path), True)
    print(name, flush=True)
