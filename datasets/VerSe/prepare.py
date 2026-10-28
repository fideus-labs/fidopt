"""VerSe: one folder a pair of patients, from the dataset's six archives (s3.bonescreen.de/public/VerSe-complete, linked
from github.com/anjany/verse; the subject-based release of osf.io/nqjyw and osf.io/t98fz).

    python prepare.py FOLDER OUT [PAIR ...]     FOLDER holds the six archives unpacked: dataset-verse19training/,
                                               dataset-verse19validation/, dataset-verse19test/ (VerSe 2019) and
                                               dataset-01training/, dataset-02validation/, dataset-03test/ (VerSe 2020)

Every pair with a ground truth is printed with its number of landmarks and written, or only the PAIRs named;
`--list` writes none.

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

The masks are written as unsigned integers (140 of them are stored as floats); nothing else is changed. Uses SimpleITK.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

RELEASES = (("dataset-verse19training", "dataset-verse19validation", "dataset-verse19test"),
            ("dataset-01training", "dataset-02validation", "dataset-03test"))
source, out, only = Path(sys.argv[1]), Path(sys.argv[2]), set(sys.argv[3:])


def files(subject: Path) -> tuple[Path, Path, Path]:
    """The subject's centroids, vertebra mask and CT."""
    centroids = next(subject.glob("*_seg-subreg_ctd.json"))
    prefix = centroids.name.removesuffix("_seg-subreg_ctd.json")
    return centroids, subject / f"{prefix}_seg-vert_msk.nii.gz", subject.parents[1] / "rawdata" / subject.name / f"{prefix}_ct.nii.gz"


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


for folders in RELEASES:
    subjects = [s for name in folders for s in (source / name / "derivatives").iterdir()
                if s.is_dir() and len(list(s.glob("*_seg-subreg_ctd.json"))) == 1]
    subjects.sort(key=lambda s: hashlib.sha256(f"2026:VerSe:{s.name}".encode()).hexdigest())
    for fixed, moving in zip(subjects[::2], subjects[1::2]):
        sides = {"fixed": files(fixed), "moving": files(moving)}
        points = {side: whole(centroids, mask) for side, (centroids, mask, _) in sides.items()}
        shared = sorted(points["fixed"].keys() & points["moving"].keys())
        if len(shared) < 5:
            continue
        name = f"{fixed.name}_{moving.name}"
        print(name, len(shared), flush=True)
        if only and name not in only:
            continue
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
