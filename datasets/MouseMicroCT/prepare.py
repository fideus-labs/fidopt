"""Rosenhain mouse micro-CT: one folder a mouse, from the two archives of figshare collection 4224377
(1_nativeCTdata.zip of article 7058615, 2_contrast-enhancedCTdata_modified.zip of article 7058618).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The two archives (4,495,345,483 and 4,363,017,681 bytes, https://ndownloader.figshare.com/files/12981293 and
https://ndownloader.figshare.com/files/13329248) are read from figshare by HTTP range requests, without an account, only
the scans asked for, nothing to RAW: their sizes are checked against the ones pinned and zipfile checks each member's
CRC. A case is native_M01 to native_M20 or contrast_M01 to contrast_M08; the pool is the 28. Uses SimpleITK, numpy and
requests.

A case is one mouse: its first scan is the fixed image and its last the moving one, in the order of the time each folder
is named after (<mouse>_<time>, -001h to 240h). Of a scan it keeps the 0.28 mm image, the grid the organs were drawn on
(CT280, in Hounsfield units, copied as it is), and the organ map on that grid: Organ, or Organ1 where a second evaluator's
Organ2 exists (the scans of native M01 to M05 and 39 contrast-enhanced scans); Organ_280 or Organ1_280 in the
contrast-enhanced set. The class numbers of a map change from scan to scan and the .cls file next to it names them: the
map is renumbered by those names, one numbering for the dataset (LABELS). The tumour class goes to a map of its own (1,
the other label set "tumour"), empty on the native mice, whose maps hold none, and so does the part of the thigh muscle
(1, the set "thigh"), empty where the map has none. The mask is the class 1 of the provider's Bed map, the mouse without
the cassette and its fiducials, checked to hold the organs; three native Bed maps (M01 072h, M02 024h, M03 002h) are on a
0.07 mm grid over the same field and are brought onto the image's by nearest neighbour. Contrast-enhanced M09 and M10,
scanned once, have no pair.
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

LABELS = {"Liver": 1, "Heart": 2, "Lung": 3, "Trachea": 4, "Spleen": 5, "Kidneys": 6, "Stomach": 7, "Intestine": 8,
          "Bladder": 9, "Bone": 10}  # the liver first: the corpus aligns a pair on the centres of label 1
APART = {"Tumor": "tumour", "Muscle": "thigh"}  # a set of their own, label 1
ROOTS = {"native": "1_nativeCTdata", "contrast": "2_contrast-enhancedCTdata"}
ARCHIVES = {"native": ("https://ndownloader.figshare.com/files/12981293", 4495345483),
            "contrast": ("https://ndownloader.figshare.com/files/13329248", 4363017681)}  # figshare file, size
sitk.ProcessObject_SetGlobalWarningDisplay(False)  # ITK warns that Analyze is deprecated on every file it reads


def classes(cls: str) -> dict[int, str]:
    fields = dict(line.split("=", 1) for line in cls.splitlines() if "=" in line)
    return dict(zip(map(int, fields["ClassIndices"].split("|")), fields["ClassNames"].strip().split("|")))


def extract(zip_, member: str, target: Path) -> Path:
    with zip_.open(member) as stream, open(target, "wb") as out:
        shutil.copyfileobj(stream, out, 1 << 24)
    return target


def scan(zip_, folder: str, side: str, out: Path, names: set[str]) -> str:
    """One scan into the case folder: the image, the organ labels, the other sets and the body mask."""
    for suffix in (".hdr", ".img"):
        extract(zip_, f"{folder}/CT280{suffix}", out / f"{side}_CT{suffix}")
    organ = next(f"{folder}/{n}" for n in ("Organ1", "Organ", "Organ1_280", "Organ_280") if f"{folder}/{n}.hdr" in names)
    bed = next(f"{folder}/{n}" for n in ("Bed", "Bed ") if f"{folder}/{n}.hdr" in names)
    with tempfile.TemporaryDirectory() as tmp:
        for member in (organ, bed):
            for suffix in (".hdr", ".img"):
                extract(zip_, member + suffix, Path(tmp) / (Path(member).name.strip() + suffix))
        organs = sitk.ReadImage(f"{tmp}/{Path(organ).name}.hdr")
        body = sitk.ReadImage(f"{tmp}/Bed.hdr")
    found = classes(zip_.read(organ + ".cls").decode("latin-1"))
    array = sitk.GetArrayFromImage(organs)
    assert organs.GetSize() == sitk.ReadImage(str(out / f"{side}_CT.hdr")).GetSize(), folder
    if body.GetSize() != organs.GetSize():  # three native Bed maps are on a 0.07 mm grid over the same field
        body = sitk.Resample(body, organs, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
    assert set(found.values()) - {"unclassified"} <= LABELS.keys() | APART.keys(), (folder, found)
    labels, apart = np.zeros_like(array), {name: np.zeros_like(array) for name in APART.values()}
    for index, name in found.items():
        if name in LABELS:
            labels[array == index] = LABELS[name]
        elif name in APART:
            apart[APART[name]][array == index] = 1
    inside = sitk.GetArrayViewFromImage(body)[array > 0] == 1
    assert inside.mean() > 0.98, f"{folder}: Bed class 1 holds {inside.mean():.3f} of the organs"
    for name, values in (("labels", labels), *apart.items(), ("body", sitk.GetArrayViewFromImage(body) == 1)):
        image = sitk.GetImageFromArray(values.astype(np.uint8))
        image.CopyInformation(organs)
        sitk.WriteImage(image, str(out / f"{side}_{name}.nii.gz"), True)
    return f"{Path(folder).name} ({Path(organ).name}: {', '.join(sorted(n for n in found.values() if n != 'unclassified'))})"


POOL = [f"native_M{i:02d}" for i in range(1, 21)] + [f"contrast_M{i:02d}" for i in range(1, 9)]
if sys.argv[1] == "--pool":
    for name in POOL:
        (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    sys.exit()

out = Path(sys.argv[2])
zips = {}
for kind, (url, size) in ARCHIVES.items():
    zips[kind] = open_zip(url, expires=5)  # figshare's signed links last 10 s
    if zips[kind].fp.raw.size != size:
        raise SystemExit(f"{url} is not the archive pinned")
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
for case in sys.argv[3:] or info["cases"] + info["development"]:
    kind, mouse = case.split("_")
    zip_, names = zips[kind], set(zips[kind].namelist())
    folders = {n.split("/")[1] for n in names if n.startswith(f"{ROOTS[kind]}/{mouse}_")}
    first, *_, last = sorted(folders, key=lambda f: float(f.split("_")[1].rstrip("h")))  # -001h, 0.25h, 002h, ...
    (out / case).mkdir(parents=True, exist_ok=True)
    print(case, "fixed", scan(zip_, f"{ROOTS[kind]}/{first}", "fixed", out / case, names),
          "moving", scan(zip_, f"{ROOTS[kind]}/{last}", "moving", out / case, names), flush=True)
