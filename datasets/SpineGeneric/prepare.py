"""Spine-generic multi-subject: one folder a pair of subjects of one site, from the dataset's git-annex repository
(github.com/spine-generic/data-multi-subject; the releases of doi.org/10.5281/zenodo.4299140 come from it), at its
release r20250310:

    git clone https://github.com/spine-generic/data-multi-subject FOLDER && git -C FOLDER annex init
    git -C FOLDER checkout 3a809f9f537eac284e36724be14b6936827703ff     # the tag r20250310
    python prepare.py FOLDER OUT [PAIR ...]

That release, not a later commit: on 2025-03-13 (pull request #178) the T2w cord masks of the 203 healthy subjects
were replaced by a network's output (contrast-agnostic v3.1) checked by eye and not corrected. In r20250310 every T2w
cord mask is a network's output (sct_deepseg_sc) corrected by hand.

Every pair is printed, and the PAIRs named are written, by default the descriptor's test and development cases;
`--list` writes none. The files of a pair written are fetched first with `git annex get` (git-annex 8 or later on the
PATH; from the repository's 'computecanada-public' remote, no account), about 30 MB a pair, not the 26 GB of the
dataset.

The pair is the sagittal 3D T2w MR of the cervical spine of two subjects scanned at one site (institution_id in
participants.tsv: one scanner), each on its own grid, with two of the dataset's T2w derivatives: the spinal cord mask
(derivatives/labels/<subject>/anat/<subject>_T2w_label-SC_seg) and the disc labels (..._T2w_label-discs_dlabel), one
voxel a disc at its posterior tip, valued by its level as the Spinal Cord Toolbox numbers them (1 the top of C1, 2
between C1 and C2, 3 the C2/C3 disc, and so on down). The subjects of a site are put in the order of
sha256("2026:SpineGeneric:<subject>") and paired two by two in that order; a subject enters one pair only, and at a
site with an odd number of subjects the last one stays out.

The landmarks are the disc points of the levels both subjects hold, in mm (LPS) through the label file's own header,
one row a disc with its level first. The fixed image and its cord mask are copied as they are, renamed fixed_T2w.nii.gz
and fixed_labels.nii.gz.

The two subjects' scans come in unrelated scanner frames, their discs 12 to 82 mm apart. The moving image, its cord
mask and its landmarks are moved by the translation that puts the mean of the moving disc points onto the mean of the
fixed ones, written in their header (moving_T2w.nii.gz, moving_labels.nii.gz): the voxels and the grid are kept, and so
is the orientation the scanners give. A least-squares rigid on the discs, which lie along one curve in one sagittal
slice, turns one spine around its own axis instead (46 and 50 degrees on two of the 13 pairs built).

A pair stops with an error when a mask is not on its image's grid or a level is marked twice. Uses SimpleITK.
"""
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import SimpleITK as sitk

source, out = Path(sys.argv[1]), Path(sys.argv[2])
only = [a for a in sys.argv[3:] if a != "--list"]


def files(subject: str) -> tuple[Path, Path, Path]:
    labels = source / "derivatives" / "labels" / subject / "anat"
    return (source / subject / "anat" / f"{subject}_T2w.nii.gz", labels / f"{subject}_T2w_label-SC_seg.nii.gz",
            labels / f"{subject}_T2w_label-discs_dlabel.nii.gz")


def grid(path: Path) -> np.ndarray:
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    return np.concatenate([reader.GetSize(), reader.GetOrigin(), reader.GetSpacing(), reader.GetDirection()])


def discs(path: Path) -> dict[int, list[float]]:
    image = sitk.ReadImage(str(path))
    values = sitk.GetArrayFromImage(image)
    levels = values[values > 0].tolist()
    if len(levels) != len(set(levels)):
        raise SystemExit(f"{path.name}: a level is marked twice")
    return {int(values[tuple(k)]): list(image.TransformIndexToPhysicalPoint(k[::-1].tolist())) for k in np.argwhere(values > 0)}


sites = defaultdict(list)
with open(source / "participants.tsv") as table:
    for row in csv.DictReader(table, delimiter="\t"):
        sites[row["institution_id"]].append(row["participant_id"])
pairs = []
for subjects in sites.values():
    subjects.sort(key=lambda s: hashlib.sha256(f"2026:SpineGeneric:{s}".encode()).hexdigest())
    pairs += zip(subjects[::2], subjects[1::2])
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
    points = {side: discs(files(subject)[2]) for side, subject in (("fixed", fixed), ("moving", moving))}
    shared = sorted(points["fixed"].keys() & points["moving"].keys())
    shift = np.mean([points["fixed"][k] for k in shared], 0) - np.mean([points["moving"][k] for k in shared], 0)
    (out / name).mkdir(parents=True, exist_ok=True)
    for side, subject in (("fixed", fixed), ("moving", moving)):
        image, cord, _ = files(subject)
        if not np.allclose(grid(cord), grid(image), atol=1e-3):
            raise SystemExit(f"{subject}: the cord mask is not on its image's grid")
        offset = shift if side == "moving" else np.zeros(3)
        for path, file in ((image, f"{side}_T2w.nii.gz"), (cord, f"{side}_labels.nii.gz")):
            if side == "fixed":
                shutil.copyfile(path, out / name / file)
            else:
                volume = sitk.ReadImage(str(path))
                volume.SetOrigin((np.array(volume.GetOrigin()) + offset).tolist())
                sitk.WriteImage(volume, str(out / name / file), True)
        np.savetxt(out / name / f"{side}_landmarks.csv", [[k, *(np.array(points[side][k]) + offset)] for k in shared],
                   fmt="%.10g", delimiter=",", header="level,x,y,z", comments="")
    print(name, "written,", len(shared), "discs, moved by", np.round(shift, 1), flush=True)
