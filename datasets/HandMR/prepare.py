"""PIANO hand MRI, part 1: one folder a pair of volumes of one person's right hand in two poses, from the dataset's
three archives on Google Drive (no account), linked from github.com/reyuwei/PIANO_mri_data ("MRI Dataset Part 1 (50
vols)"): piano_raw_mri.zip, piano_mri_bonemask.zip and piano_mri_joints.zip.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

An archive found in RAW under its own name is read there; otherwise only the members asked for are read from Drive by
HTTP range requests, its size checked against the one pinned (DRIVE): a pair's two volumes, 3 to 30 MB each, out of
the image archive (769 MB). The pool is the twelve pairs. Uses SimpleITK and numpy, and requests for Drive.

The release does not say which volumes show the same person, nor in which pose. The corpus grouped the 50 volumes by
their bones, which do not change with the pose: each bone's surface fitted rigidly onto the same bone of the other
volume, the correlation of the two images around the second and third metacarpals and around eight bones taken one by
one, the lengths between the joints, and a look at the bones where these left a doubt (the descriptor's notes give the
numbers). SUBJECTS holds the twelve people found in two volumes or more, each under the name of the pair made of them;
the 13 volumes left out match no other volume clearly enough. A pair is two volumes of one person, the first two of that
person's volumes in the order of sha256("2026:HandMR:<volume>"): each person is in one pair only. The fixed one is the
volume whose grid holds more of the other's joints once the pair is aligned (the least-squares rigid on the joint pairs,
the corpus's alignment): the moving image is resampled onto the fixed grid, and a joint outside it shows a method
nothing to find. The seeded order decides a tie. A pair is named by its two volumes, fixed first (00003 and 00004 make
03_04).

Each volume is copied byte for byte: the T1 image (raw_mri/<volume>.nii), its bone mask (mri_pianomask/<volume>_bone.nii,
1 every bone of the hand) and its 25 joints (joints/<volume>_joints.txt, x y z in mm in ITK's LPS frame, numbered as
the repository's figure piano_joint_id.png), written fixed.nii, fixed_labels.nii, fixed_joints.txt and moving.nii,
moving_labels.nii, moving_joints.txt. A pair stops with an error when a mask is not on its image's grid, a joint file
does not hold 25 points or its fixed volume is not the one its name gives.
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

DRIVE = {"piano_raw_mri.zip": ("1KPEIu4FetGbLwzfKoHk4sSHEim29ox-8", 768765289),
         "piano_mri_bonemask.zip": ("1SQppuej7C7JugeiPh4JK00yuIkOW60Wz", 4101403),
         "piano_mri_joints.zip": ("1imikru7d64WdoR5Mt5vuU7mMqFQ0tVr_", 22750)}  # archive: (Drive id, bytes)
FILES = {"": ("piano_raw_mri.zip", "raw_mri/{}.nii"), "_labels": ("piano_mri_bonemask.zip", "mri_pianomask/{}_bone.nii"),
         "_joints": ("piano_mri_joints.zip", "joints/{}_joints.txt")}  # file suffix: (archive, member)
SUBJECTS = {"03_04": ["00002", "00003", "00004"], "08_07": ["00006", "00007", "00008", "00009", "00010"],
            "14_15": ["00014", "00015"], "16_25": ["00016", "00025"], "17_18": ["00017", "00018"],
            "22_20": ["00019", "00020", "00021", "00022", "00023"], "32_29": ["00029", "00030", "00031", "00032"],
            "34_33": ["00033", "00034"], "44_43": ["00043", "00044"],
            "37_39": ["00036", "00037", "00038", "00039", "00040"], "42_41": ["00041", "00042"],
            "48_49": ["00048", "00049", "00050"]}  # pair: the person's volumes


def archive(raw: Path, name: str):
    if (raw / name).exists():
        return open_zip(raw / name)
    drive, size = DRIVE[name]
    files = open_zip(f"https://drive.usercontent.google.com/download?id={drive}&export=download&confirm=t")
    if files.fp.raw.size != size:
        raise SystemExit(f"{name} is not the archive pinned")
    return files


def grid(path: Path) -> list:
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    return [reader.GetSize()] + [np.round(v, 4).tolist() for v in (reader.GetOrigin(), reader.GetSpacing(), reader.GetDirection())]


def hidden(folder: Path, a: str, b: str) -> int:
    """How many of b's joints fall outside a's grid once b is aligned onto a by the least-squares rigid transform on
    the joint pairs (Kabsch, y ~ r x + t)."""
    x, y = (np.loadtxt(folder / f"{v}_joints.txt") for v in (a, b))
    u, _, vt = np.linalg.svd((x - x.mean(0)).T @ (y - y.mean(0)))
    r = vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(folder / f"{a}.nii"))
    reader.ReadImageInformation()
    back = (y - y.mean(0)) @ r + x.mean(0)  # r^T (y - t): b's joints in a's frame
    index = (back - reader.GetOrigin()) @ np.array(reader.GetDirection()).reshape(3, 3) / reader.GetSpacing()
    return int((~((index > -0.5) & (index < np.array(reader.GetSize()) - 0.5)).all(1)).sum())


if sys.argv[1] == "--pool":
    for name in SUBJECTS:
        (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
zips = {name: archive(raw, name) for name in DRIVE}
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for case in sys.argv[3:] or info["cases"] + info["development"]:
    a, b = sorted(SUBJECTS[case], key=lambda v: hashlib.sha256(f"2026:HandMR:{v}".encode()).hexdigest())[:2]
    work = out / f"{a}_{b}"
    work.mkdir(parents=True, exist_ok=True)
    for volume in (a, b):
        for suffix, (zip_name, member) in FILES.items():
            with zips[zip_name].open(member.format(volume)) as stream, open(work / f"{volume}{suffix}.{'txt' if suffix == '_joints' else 'nii'}", "wb") as copy:
                shutil.copyfileobj(stream, copy, 1 << 24)
        assert grid(work / f"{volume}.nii") == grid(work / f"{volume}_labels.nii"), f"{volume}: mask off its image's grid"
        assert np.loadtxt(work / f"{volume}_joints.txt").shape == (25, 3), f"{volume}: not 25 joints"
    fixed, moving = (b, a) if hidden(work, b, a) < hidden(work, a, b) else (a, b)
    name = f"{fixed[-2:]}_{moving[-2:]}"
    assert name == case, f"{case}: its joints make it {name}"
    (out / name).mkdir(exist_ok=True)
    for side, volume in (("fixed", fixed), ("moving", moving)):
        for path in work.glob(f"{volume}*"):
            path.replace(out / name / path.name.replace(volume, side))
    work.rmdir()
    print(name, "written:", hidden(out / name, "fixed", "moving"), "moving joints outside the fixed grid once aligned", flush=True)
