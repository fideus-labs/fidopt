"""VerSe: one folder a pair of patients, from the dataset's six archives (s3.bonescreen.de/public/VerSe-complete, linked
from github.com/anjany/verse; the subject-based release of osf.io/nqjyw and osf.io/t98fz), read by HTTP ranges.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The archives are dataset-verse19training.zip, dataset-verse19validation.zip, dataset-verse19test.zip (VerSe 2019) and
dataset-verse20training.zip, dataset-verse20validation.zip, dataset-verse20test.zip (VerSe 2020), their sizes pinned.
Only the files of a pair's two patients are read (their CT, vertebra mask and centroids), into RAW under their paths in
the archive (dataset-verse19training/..., dataset-01training/...); zipfile checks each one's CRC, and a file already
there is not read again. The pool is the 113 pairs of POOL: which pairs hold five vertebrae whole in common reads every
patient's mask, so the list is written here rather than redrawn from the archives.

The pair is the spine CT of two patients of one release, each on its own grid, with the dataset's vertebra masks and
the centroids of the vertebral bodies. The patients of a release are put in the order of sha256("2026:VerSe:<subject>")
and paired two by two in that order; a patient enters one pair only. The 18 patients of VerSe 2019 with two or three
image series (sub-verse400 to sub-verse417, files named split-...) stay out.

A pair is kept when the two hold at least five vertebrae whole in common: a centroid in both files, and a mask that
touches no face of either image (the centroid of a vertebra the field of view cuts is that of its visible part). The
landmarks are the centroids of those vertebrae as the dataset gives them, in voxels from 0 along the image's axes, one
row a vertebra with its label first.

The scans of two patients come with unrelated origins, up to metres apart. The moving image and its mask are moved by
the translation that puts the mean of the moving landmarks onto the mean of the fixed ones, written in their header:
the voxels and the grid are kept, and so is the orientation the scanners give (the two spines' axes are within 15
degrees of each other on every pair). A least-squares rigid on the centroids, which lie along one curve, turns one
spine around its axis instead (more than 20 degrees on 47 of the 113 pairs).

The masks are written as unsigned integers (140 of them are stored as floats); nothing else is changed. Uses SimpleITK
and requests.
"""
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL = "https://s3.bonescreen.de/public/VerSe-complete/dataset-{}.zip"
POOL = (  # the 113 pairs that hold five vertebrae whole in common
    "sub-gl003_sub-gl348", "sub-gl016_sub-verse549", "sub-gl047_sub-verse587", "sub-gl217_sub-gl247",
    "sub-gl428_sub-verse573", "sub-verse004_sub-verse082", "sub-verse007_sub-verse122", "sub-verse008_sub-verse089",
    "sub-verse031_sub-verse038", "sub-verse033_sub-verse276", "sub-verse034_sub-verse018",
    "sub-verse043_sub-verse040", "sub-verse054_sub-verse009", "sub-verse056_sub-verse020",
    "sub-verse058_sub-verse085", "sub-verse060_sub-verse022", "sub-verse061_sub-verse016",
    "sub-verse063_sub-verse015", "sub-verse068_sub-verse104", "sub-verse070_sub-verse023",
    "sub-verse072_sub-verse264", "sub-verse076_sub-verse102", "sub-verse080_sub-verse088",
    "sub-verse092_sub-verse096", "sub-verse093_sub-verse130", "sub-verse097_sub-verse041",
    "sub-verse101_sub-verse141", "sub-verse108_sub-verse073", "sub-verse111_sub-verse144",
    "sub-verse112_sub-verse151", "sub-verse124_sub-verse078", "sub-verse135_sub-verse067",
    "sub-verse137_sub-verse091", "sub-verse139_sub-verse149", "sub-verse145_sub-verse095",
    "sub-verse150_sub-verse269", "sub-verse154_sub-verse260", "sub-verse254_sub-verse055",
    "sub-verse500_sub-verse754", "sub-verse505_sub-verse642", "sub-verse506_sub-verse820",
    "sub-verse517_sub-verse801", "sub-verse518_sub-verse560", "sub-verse522_sub-verse809",
    "sub-verse526_sub-verse803", "sub-verse530_sub-verse555", "sub-verse531_sub-verse578",
    "sub-verse532_sub-verse540", "sub-verse533_sub-verse708", "sub-verse535_sub-verse640",
    "sub-verse536_sub-verse597", "sub-verse541_sub-verse537", "sub-verse542_sub-verse755",
    "sub-verse545_sub-verse701", "sub-verse547_sub-verse604", "sub-verse551_sub-verse508", "sub-verse559_sub-gl492",
    "sub-verse563_sub-verse503", "sub-verse570_sub-verse572", "sub-verse571_sub-verse613",
    "sub-verse580_sub-verse534", "sub-verse581_sub-verse582", "sub-verse585_sub-verse524",
    "sub-verse588_sub-verse766", "sub-verse591_sub-verse529", "sub-verse592_sub-verse825",
    "sub-verse593_sub-verse815", "sub-verse594_sub-verse569", "sub-verse596_sub-verse558",
    "sub-verse599_sub-verse833", "sub-verse600_sub-verse821", "sub-verse601_sub-verse818",
    "sub-verse602_sub-verse811", "sub-verse612_sub-verse702", "sub-verse615_sub-verse700",
    "sub-verse618_sub-verse553", "sub-verse619_sub-verse586", "sub-verse620_sub-gl146", "sub-verse621_sub-gl279",
    "sub-verse623_sub-verse561", "sub-verse627_sub-verse510", "sub-verse629_sub-verse806",
    "sub-verse635_sub-verse577", "sub-verse636_sub-verse753", "sub-verse644_sub-verse546",
    "sub-verse646_sub-verse626", "sub-verse647_sub-verse607", "sub-verse649_sub-verse719",
    "sub-verse704_sub-verse550", "sub-verse706_sub-verse614", "sub-verse711_sub-verse576",
    "sub-verse714_sub-verse514", "sub-verse715_sub-verse502", "sub-verse716_sub-verse565",
    "sub-verse717_sub-verse554", "sub-verse756_sub-verse631", "sub-verse757_sub-verse751", "sub-verse758_sub-gl479",
    "sub-verse759_sub-verse718", "sub-verse761_sub-verse509", "sub-verse762_sub-verse752",
    "sub-verse765_sub-verse584", "sub-verse768_sub-verse557", "sub-verse769_sub-verse590",
    "sub-verse802_sub-verse823", "sub-verse807_sub-verse512", "sub-verse810_sub-verse750",
    "sub-verse814_sub-verse539", "sub-verse816_sub-verse707", "sub-verse817_sub-verse705",
    "sub-verse824_sub-verse513", "sub-verse826_sub-verse519", "sub-verse835_sub-verse521"
)
RELEASES = ({"verse19training": 6991481921, "verse19validation": 2162900394, "verse19test": 3099555838},
            {"verse20training": 11514076813, "verse20validation": 13145255888, "verse20test": 14019537771})


def extract(raw: Path, archive, member: str) -> Path:
    path = raw / member
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        with archive.open(member) as source, open(part, "wb") as target:
            shutil.copyfileobj(source, target, 1 << 24)
        part.rename(path)
    return path


def frame(path: Path) -> sitk.ImageFileReader:
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    return reader


def world(frame: sitk.ImageFileReader, index: list[float]) -> np.ndarray:
    return np.array(frame.GetOrigin()) + np.reshape(frame.GetDirection(), (3, 3)) @ (np.array(frame.GetSpacing()) * index)


def whole(centroids: Path, mask: Path) -> dict[int, list[float]]:
    """The centroids of the vertebrae whose mask touches no face of the image."""
    points = {d["label"]: [d["X"], d["Y"], d["Z"]] for d in json.loads(centroids.read_text())[1:]}
    image = sitk.ReadImage(str(mask))  # held: the view below does not keep the image alive
    labels = sitk.GetArrayViewFromImage(image)
    cut = {int(v) for axis in range(3) for side in (0, -1) for v in np.unique(np.take(labels, side, axis))}
    return {k: p for k, p in points.items() if k not in cut}


info = json.loads((Path(__file__).parent / "dataset.json").read_text())
if sys.argv[1] == "--pool":
    for name in POOL:
        (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
pairs = {}  # name: (archive, centroids, mask, CT) of the fixed patient and of the moving one
for release in RELEASES:
    found = {}  # subject: (archive, centroids, mask, CT) of each set of centroids it has
    for name, size in release.items():
        archive = open_zip(URL.format(name))
        if archive.fp.raw.size != size:
            raise SystemExit(f"dataset-{name}.zip is not the archive pinned")
        for item in archive.namelist():
            if match := re.fullmatch(r"(dataset-[^/]+)/derivatives/([^/]+)/([^/]+)_seg-subreg_ctd\.json", item):
                folder, subject, prefix = match.groups()
                mask = item.replace("_seg-subreg_ctd.json", "_seg-vert_msk.nii.gz")
                found.setdefault(subject, []).append((archive, item, mask, f"{folder}/rawdata/{subject}/{prefix}_ct.nii.gz"))
    subjects = sorted((s for s, sets in found.items() if len(sets) == 1),
                      key=lambda s: hashlib.sha256(f"2026:VerSe:{s}".encode()).hexdigest())
    for fixed, moving in zip(subjects[::2], subjects[1::2]):
        pairs[f"{fixed}_{moving}"] = found[fixed][0], found[moving][0]

for name in sys.argv[3:] or info["cases"] + info["development"]:
    sides = {side: [extract(raw, archive, member) for member in members]
             for side, (archive, *members) in zip(("fixed", "moving"), pairs[name])}
    points = {side: whole(centroids, mask) for side, (centroids, mask, _) in sides.items()}
    shared = sorted(points["fixed"].keys() & points["moving"].keys())
    if len(shared) < 5:
        raise SystemExit(f"{name}: fewer than five vertebrae whole in both scans")
    print(name, len(shared), flush=True)
    frames = {side: frame(ct) for side, (_, _, ct) in sides.items()}
    centre = {side: np.mean([world(frames[side], points[side][k]) for k in shared], 0) for side in sides}
    (out / name).mkdir(parents=True, exist_ok=True)
    for side, (_, mask, ct) in sides.items():
        origin = (np.array(frames[side].GetOrigin()) + (centre["fixed"] - centre[side])).tolist()
        if side == "fixed":
            shutil.copyfile(ct, out / name / "fixed_CT.nii.gz")
        else:
            image = sitk.ReadImage(str(ct))
            image.SetOrigin(origin)
            sitk.WriteImage(image, str(out / name / "moving_CT.nii.gz"), True)
        labels = sitk.ReadImage(str(mask))
        values = sitk.GetArrayViewFromImage(labels)
        if labels.GetSize() != frames[side].GetSize() or not (values == np.round(values)).all() or values.min() < 0 or values.max() > 255:
            raise SystemExit(f"{mask.name}: not vertebra labels on the CT's grid")
        labels = sitk.Cast(labels, sitk.sitkUInt8)
        labels.SetOrigin(origin), labels.SetSpacing(frames[side].GetSpacing()), labels.SetDirection(frames[side].GetDirection())
        sitk.WriteImage(labels, str(out / name / f"{side}_labels.nii.gz"), True)
        np.savetxt(out / name / f"{side}_landmarks.csv", [[k, *points[side][k]] for k in shared], fmt="%.10g",
                   delimiter=",", header="label,x,y,z", comments="")
