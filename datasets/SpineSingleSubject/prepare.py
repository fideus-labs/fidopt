"""Spine-generic single subject: one folder a pair of scans of the same man on two scanners, from the dataset's
git-annex repository (github.com/spine-generic/data-single-subject; doi.org/10.5281/zenodo.4299147), at the commit
dc0a1771 of 2025-11-03. The disc labels came in 2023 and 2024 (pull request #30), after the last release, r20211115:

    git clone https://github.com/spine-generic/data-single-subject FOLDER && git -C FOLDER annex init
    git -C FOLDER checkout dc0a1771e8a7fb3bbf07d53a84fb7f56de623fed
    python prepare.py FOLDER OUT [PAIR ...]

Every pair is printed, and the PAIRs named are written, by default the descriptor's test and development cases;
`--list` writes none. The files of a pair written are fetched first with `git annex get` (git-annex 8 or later on the
PATH; from the repository's 'computecanada-public' remote, no account), 25 to 70 MB a pair, not the 1 GB of the
dataset.

The man was scanned on 19 scanners; 15 of his sagittal 3D T1w scans have disc labels
(derivatives/labels/<scan>/anat/<scan>_T1w_labels-disc-manual), one voxel a disc at its posterior tip, valued by its
level as the Spinal Cord Toolbox numbers them (1 the top of C1, 2 between C1 and C2, 3 the C2/C3 disc, and so on
down). The 4 others (chiba750, juntendoAchieva, perform, tokyo750w) have none and stay out. The 15 scans are put in
the order of sha256("2026:SpineSingleSubject:<scan>") and paired two by two in that order, the first one fixed: a scan
enters one pair only, so they make 7 pairs and the last scan (sub-juntendoPrisma) stays out.

The images are the T1w as delivered, renamed fixed_T1w.nii.gz and moving_T1w.nii.gz. The landmarks are the disc points
of the levels both scans hold, in mm (LPS) through the label file's own header, one row a disc with its level first:
the label files sit on the T1w reoriented (the first axis flipped, and resampled to 1 mm for juntendo750w), not on the
T1w's own grid. The pair is not moved here: imbench build aligns it (dataset.json, "alignment").

A pair stops with an error when a level is marked twice or a disc point falls outside its T1w. Uses SimpleITK.
"""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

source, out = Path(sys.argv[1]), Path(sys.argv[2])
only = [a for a in sys.argv[3:] if a != "--list"]


def files(scan: str) -> tuple[Path, Path]:
    return (source / scan / "anat" / f"{scan}_T1w.nii.gz",
            source / "derivatives" / "labels" / scan / "anat" / f"{scan}_T1w_labels-disc-manual.nii.gz")


def discs(path: Path, image: Path) -> dict[int, list[float]]:
    labels = sitk.ReadImage(str(path))
    values = sitk.GetArrayFromImage(labels)
    levels = values[values > 0].tolist()
    if len(levels) != len(set(levels)):
        raise SystemExit(f"{path.name}: a level is marked twice")
    points = {int(values[tuple(k)]): list(labels.TransformIndexToPhysicalPoint(k[::-1].tolist())) for k in np.argwhere(values > 0)}
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(image))
    reader.ReadImageInformation()
    grid = sitk.Image([1, 1, 1], sitk.sitkUInt8)
    grid.SetOrigin(reader.GetOrigin()), grid.SetSpacing(reader.GetSpacing()), grid.SetDirection(reader.GetDirection())
    for level, point in points.items():
        index = np.array(grid.TransformPhysicalPointToContinuousIndex(point))
        if (index < -0.5).any() or (index > np.array(reader.GetSize()) - 0.5).any():
            raise SystemExit(f"{path.name}: disc {level} falls outside {image.name}")
    return points


scans = sorted(p.name for p in (source / "derivatives" / "labels").glob("sub-*") if files(p.name)[1].exists())
scans.sort(key=lambda s: hashlib.sha256(f"2026:SpineSingleSubject:{s}".encode()).hexdigest())
pairs = list(zip(scans[::2], scans[1::2]))
print(*(f"{f}_{m}" for f, m in pairs), sep="\n")
if "--list" in sys.argv:
    sys.exit()
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
wanted = set(only or info["cases"] + info["development"])
for fixed, moving in pairs:
    name = f"{fixed}_{moving}"
    if name not in wanted:
        continue
    subprocess.run(["git", "annex", "get", "--quiet", *(str(p.relative_to(source)) for s in (fixed, moving) for p in files(s))],
                   cwd=source, check=True)
    points = {side: discs(files(scan)[1], files(scan)[0]) for side, scan in (("fixed", fixed), ("moving", moving))}
    shared = sorted(points["fixed"].keys() & points["moving"].keys())
    (out / name).mkdir(parents=True, exist_ok=True)
    for side, scan in (("fixed", fixed), ("moving", moving)):
        shutil.copyfile(files(scan)[0], out / name / f"{side}_T1w.nii.gz")
        np.savetxt(out / name / f"{side}_landmarks.csv", [[k, *points[side][k]] for k in shared],
                   fmt="%.10g", delimiter=",", header="level,x,y,z", comments="")
    print(name, "written,", len(shared), "discs", flush=True)
