"""Liver 3D US-CT: one folder a patient, from the training data of 3D SA-LoIFM (3DSA-LoIFM-TrainingData.zip of
huggingface.co/datasets/hbcfx/Liver-3DUS-CT-registration at the revision pinned, 6,843,843,690 bytes, not gated, no
account), read by HTTP ranges.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Only the members of the cases asked for are downloaded, nothing to RAW, and zipfile checks each one's CRC. The pool is
the 24 of POOL, one a patient (below). Uses SimpleITK, numpy and requests.

A case is one 3D ultrasound sweep of the liver (fixed) and the patient's CT (moving), with the archive's masks (1 the
liver, 2 the gallbladder, 3 the liver vessels) and landmarks (MITK point sets, paired in order, x,y,z in mm in each
image's LPS world). The sweep is the archive's original one (caseNN_US). Its mask and landmarks come only on the copy
the provider turned by an average probe pose (caseNN_US_ap: the sweep resampled through P = H2S_h Pose_k, k and h from
the pos and h2s lists of train_input_info.json, which hold the 42 cases in order; its data list leaves case34 out):
the landmarks are turned back through P, the mask is resampled back onto the sweep's grid (nearest neighbour). The
sweep's own mask is where it recorded something: values above 0, the dark voxels it encloses filled (some lumens hold
a landmark). The CT and its mask are copied as they are.

The CT comes in the scanner's frame, the sweep in its own. The provider gives the rigid transform of its automatic
vessel-based registration (caseNN_C2U.tfm, a point of the sweep to the CT): the sweep, its masks and its landmarks are
put in the CT's frame through it, by their header only (that step resamples nothing). On case34 it misses every
landmark pair by 11 to 35 mm, and the provider leaves case34 out of its training list: there the least-squares rigid
on the case's landmark pairs replaces it.

Pairs that the provider's transform holds within 0.5 mm are left out: the sweep's point was left where the transform
put the CT's (26 pairs within 0.006 mm, three at 0.1 to 0.3 mm), so they would score that transform and nothing else.

The 42 sweeps come from 24 patients: sweeps that share a CT file are one patient, and case13's CT is another series of
case11's patient (their liver masks overlap at Dice 0.99 in the scanner frame). The pool is one sweep a patient, the one
with the most landmark pairs left (the lowest number on a tie). No sweep is dropped for its files.
"""
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL = ("https://huggingface.co/datasets/hbcfx/Liver-3DUS-CT-registration/resolve/6c56dfe1a5cc130e39dc640e0e567222fd972e03/"
       "3DSA-LoIFM-TrainingData.zip")
SIZE = 6843843690

POOL = ["case02", "case03", "case07", "case09", "case11", "case14", "case15", "case19", "case21", "case23", "case24",
        "case25", "case28", "case29", "case31", "case32", "case34", "case35", "case37", "case38", "case39", "case40",
        "case41", "case42"]
CASES = [f"case{i:02d}" for i in range(43) if i != 30]  # the archive's 42 cases, the order of pos and h2s
ROOT = "3DSA-LoIFM-TrainingData/"


def points(name: str) -> np.ndarray:
    return np.array(re.findall(rb"<x>([^<]+)</x>\s*<y>([^<]+)</y>\s*<z>([^<]+)</z>", archive.read(ROOT + name)), float)


def rigid(name: str) -> tuple[np.ndarray, np.ndarray]:
    """An ITK transform file's matrix and translation: x -> matrix x + translation (the provider's are centred on 0)."""
    text = archive.read(ROOT + name).decode()
    values = np.array(re.search(r"^Parameters: (.+)$", text, re.M)[1].split(), float)
    assert not np.any(np.array(re.search(r"^FixedParameters: (.+)$", text, re.M)[1].split(), float))
    return values[:9].reshape(3, 3), values[9:]


def kabsch(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rotation and translation that bring the points x closest to the points y."""
    cx, cy = x.mean(0), y.mean(0)
    u, _, vt = np.linalg.svd((x - cx).T @ (y - cy))
    r = vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    return r, cy - r @ cx


def place(image: sitk.Image, matrix: np.ndarray, translation: np.ndarray) -> sitk.Image:
    """The image moved by x -> matrix x + translation, through its header only."""
    image.SetOrigin((matrix @ image.GetOrigin() + translation).tolist())
    image.SetDirection((matrix @ np.array(image.GetDirection()).reshape(3, 3)).ravel().tolist())
    return image


if sys.argv[1] == "--pool":
    for case in POOL:
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

out = Path(sys.argv[2])
archive = open_zip(URL, expires=600)  # the Hub answers with a signed link that expires
if archive.fp.raw.size != SIZE:
    raise SystemExit("3DSA-LoIFM-TrainingData.zip is not the archive pinned")
info = json.loads(archive.read(ROOT + "train_input_info.json"))
assert len(info["pos"]) == len(info["h2s"]) == len(CASES)
turns = {c: rigid(f"H2S{h}.tfm")[0] @ rigid(f"Pose{k}.tfm")[0] for c, k, h in zip(CASES, info["pos"], info["h2s"])}
descriptor = json.loads((Path(__file__).parent / "dataset.json").read_text())
for case in sys.argv[3:] or descriptor["cases"] + descriptor["development"]:
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    for member, name in (("US", "fixed_US"), ("US_mask_ap", "US_mask_ap"), ("CT", "moving_CT"), ("CT_mask", "moving_labels")):
        with archive.open(f"{ROOT}{case}_{member}.nii.gz") as stream, open(folder / f"{name}.nii.gz", "wb") as target:
            shutil.copyfileobj(stream, target, 1 << 24)
    turn = turns[case]  # a point of US_ap -> the same point of the sweep
    us, ct = points(f"{case}_US_ap.mps") @ turn.T, points(f"{case}_CT.mps")
    matrix, translation = rigid(f"{case}_C2U.tfm")
    held = np.linalg.norm(us @ matrix.T + translation - ct, axis=1) < 0.5
    us, ct = us[~held], ct[~held]
    if case == "case34":
        matrix, translation = kabsch(us, ct)
    sweep = sitk.ReadImage(str(folder / "fixed_US.nii.gz"))
    back = sitk.AffineTransform(3)
    back.SetMatrix(turn.T.ravel().tolist())  # a point of the sweep -> the same point of US_ap
    labels = sitk.Resample(sitk.ReadImage(str(folder / "US_mask_ap.nii.gz")), sweep, back, sitk.sitkNearestNeighbor, 0)
    (folder / "US_mask_ap.nii.gz").unlink()
    field = sitk.BinaryFillhole(sitk.Cast(sweep > 0, sitk.sitkUInt8))  # dark voxels inside the field, lumens among them
    for image, name in ((sweep, "fixed_US"), (labels, "fixed_labels"), (field, "fixed_mask")):
        sitk.WriteImage(place(image, matrix, translation), str(folder / f"{name}.nii.gz"), True)
    np.savetxt(folder / "fixed_landmarks.csv", us @ matrix.T + translation, fmt="%.6f", delimiter=",")
    np.savetxt(folder / "moving_landmarks.csv", ct, fmt="%.6f", delimiter=",")
    error = np.linalg.norm(us @ matrix.T + translation - ct, axis=1)
    print(case, f"{len(ct)} landmark pairs ({held.sum()} left out), {error.mean():.2f} mm apart", flush=True)
