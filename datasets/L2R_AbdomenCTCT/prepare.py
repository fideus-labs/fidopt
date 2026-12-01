"""Learn2Reg 2020 Task 3, AbdomenCTCT: one folder a pair of abdominal CT, from the task's archive on the organisers'
cloud, shared without an account and read by HTTP ranges.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The archive is AbdomenCTCT.zip (release 1.1, 1,120,998,674 bytes, cloud.imi.uni-luebeck.de/s/32WaSRaTnFk2JeT, linked
from learn2reg.grand-challenge.org/Datasets/). This script is also the reader of the other Learn2Reg tasks, whose
prepare.py run standard() on their own archive (TASKS): L2R_AbdomenMRCT, L2R_HippocampusMR, L2R_LungCT, L2R_NLST,
L2R_OASIS and L2R_ThoraxCBCT, which writes its cases itself.

A case is a pair of the task's training images (imagesTr; imagesTs has no labels). The test cases are the pairs of the
task's JSON's registration_val, named <fixed>_<moving> by their number and modality (0001_0000_0004_0000). The
development pairs are made as the descriptor's development_source says: for a task whose validation pairs join two
subjects, the training subjects in no validation pair, put in the order of sha256("2026:<dataset>:<subject>") and
paired two by two, the first fixed; for a task whose validation pairs join two scans of one subject, every other
subject's scans, paired as the validation pairs are. The pool is the validation pairs and every development pair
that rule makes: here the 45 validation pairs and the 10 pairs of the 20 other subjects.

OUT/<case>/ gets the files the descriptor's layout names (source.layout for a test case, development_source.layout
for a development pair when it has one), each a member of the archive copied byte for byte: the images from
imagesTr, the masks from masksTr, the labels from labelsTr, the points from keypointsTr (a file named *keypoints*)
or landmarksTr. Only the archive's directory, its JSON and the members asked for are read; nothing goes to RAW, and
zipfile checks each member's CRC-32. Needs requests.
"""
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

CLOUD = "https://cloud.imi.uni-luebeck.de/public.php/dav/files/"
TASKS = {  # dataset: its task, the archive's share and size, and how a development pair is named
    "L2R_AbdomenCTCT": ("AbdomenCTCT", "32WaSRaTnFk2JeT", 1120998674, "{a}_{b}_{c}_{d}"),
    "L2R_AbdomenMRCT": ("AbdomenMRCT", "yiQZfo43YBBg7zL", 1916666413, "case_{a}"),
    "L2R_HippocampusMR": ("HippocampusMR", "gPN6bzJ4xf7HzG8", 56436269, "{a}_{b}_{c}_{d}"),
    "L2R_LungCT": ("LungCT", "o7LyCbJCie8fQ3B", 558599705, "{a}_{b}_{c}_{d}"),
    "L2R_NLST": ("NLST", "pERQBNyEFNLY8gR", 11711484071, "{a}_{b}_{c}_{d}"),
    "L2R_OASIS": ("OASIS", "xcZrLSQYtK68em8", 1444971437, "{a}_{b}_{c}_{d}"),
    "L2R_ThoraxCBCT": ("ThoraxCBCT", "L5Z3j7WzqCkADAb", 3186180707, "ThoraxCBCT_{a}_{b}"),
}
LEFT_OUT = {"L2R_NLST": {"0033"}}  # subjects imagesTr holds but the task's JSON does not: NLST's "faulty case #33"


def archive(dataset: str):
    task, share, size, _ = TASKS[dataset]
    files = open_zip(CLOUD + share)
    if files.fp.raw.size != size:
        raise SystemExit(f"{CLOUD + share}: not the {task} archive pinned")
    return files


def pairs(dataset: str, files) -> dict[str, tuple[str, str, bool]]:
    """{case: (fixed scan, moving scan, a validation pair)}, a scan named as imagesTr names it (OASIS_0395_0000)."""
    task, _, _, named = TASKS[dataset]
    stem = lambda path: Path(path).name.removesuffix(".nii.gz")
    scans = {stem(n) for n in files.namelist() if re.fullmatch(rf"{task}/imagesTr/{task}_\d{{4}}_\d{{4}}\.nii\.gz", n)}
    scans = {s for s in scans if s[-9:-5] not in LEFT_OUT.get(dataset, ())}
    with files.open(f"{task}/{task}_dataset.json") as source:
        validation = [(stem(p["fixed"]), stem(p["moving"])) for p in json.load(source)["registration_val"]]
    used = {scan for pair in validation for scan in pair}
    if validation[0][0][-9:-5] != validation[0][1][-9:-5]:  # two subjects a pair
        rest = sorted(scans - used, key=lambda s: hashlib.sha256(f"2026:{dataset}:{s[-9:-5]}".encode()).hexdigest())
        development = list(zip(rest[::2], rest[1::2]))
    else:  # two scans of one subject a pair
        kinds = sorted({(f[-4:], m[-4:]) for f, m in validation})
        development = [(f"{s}_{x}", f"{s}_{y}") for s in sorted({s[:-5] for s in scans}) for x, y in kinds
                       if {f"{s}_{x}", f"{s}_{y}"} <= scans and (f"{s}_{x}", f"{s}_{y}") not in validation]
    name = lambda f, m, form: form.format(a=f[-9:-5], b=f[-4:], c=m[-9:-5], d=m[-4:])
    return {**{name(f, m, "{a}_{b}_{c}_{d}"): (f, m, True) for f, m in validation},
            **{name(f, m, named): (f, m, False) for f, m in development}}


def copy(files, member: str, path: Path) -> None:
    with files.open(member) as source, open(path, "wb") as target:
        shutil.copyfileobj(source, target, 1 << 24)


def write(files, layout: dict, fixed: str, moving: str, validation: bool, folder: Path) -> None:
    """The files the layout names, each its member of the archive: an image of imagesTr, a mask of masksTr, labels of
    labelsTr, points of keypointsTr (a file named *keypoints*) or landmarksTr. A mask made from labels is the
    builder's."""
    task = fixed[:-10]
    for role, file in layout.items():
        side, _, kind = role.partition("_")
        if side in ("fixed", "moving") and isinstance(file, str):
            source = {"": "images", "mask": "masks", "labels": "labels",
                      "landmarks": "keypoints" if "keypoints" in file else "landmarks"}[kind]
            scan = fixed if side == "fixed" else moving
            copy(files, f"{task}/{source}Tr/{scan}{'.csv' if kind == 'landmarks' else '.nii.gz'}", folder / file)


def standard(dataset: str, write_case=write) -> None:
    """The docstring's two lines on the dataset's task, sys.argv after the script. ``write_case``: a task whose files
    are not all in its archive (ThoraxCBCT) writes a case itself."""
    files = archive(dataset)
    pool = pairs(dataset, files)
    if sys.argv[1] == "--pool":
        for case in pool:
            (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
        return
    out = Path(sys.argv[2])
    info = json.loads((Path(__file__).resolve().parents[1] / dataset / "dataset.json").read_text())
    cases = sys.argv[3:] or info["cases"] + info["development"]
    if unknown := sorted(set(cases) - set(pool)):
        raise SystemExit(f"not a case of the pool: {unknown}")
    for case in cases:
        fixed, moving, validation = pool[case]
        layout = (not validation and info.get("development_source", {}).get("layout")) or info["source"]["layout"]
        (out / case).mkdir(parents=True, exist_ok=True)
        write_case(files, layout, fixed, moving, validation, out / case)
        print(case, flush=True)


if __name__ == "__main__":
    standard("L2R_AbdomenCTCT")
