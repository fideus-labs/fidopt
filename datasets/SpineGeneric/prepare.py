"""Spine-generic multi-subject: one folder a pair of subjects of one site, from the dataset's git-annex repository
(github.com/spine-generic/data-multi-subject; the releases of doi.org/10.5281/zenodo.4299140 come from it), at its
release r20250310 (commit 3a809f9f537eac284e36724be14b6936827703ff).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

That release, not a later commit: on 2025-03-13 (pull request #178) the T2w cord masks of the 203 healthy subjects
were replaced by a network's output (contrast-agnostic v3.1) checked by eye and not corrected. In r20250310 every T2w
cord mask is a network's output (sct_deepseg_sc) corrected by hand.

participants.tsv and each file's git-annex key are read from the repository at that commit, and the file from the
repository's 'computecanada-public' remote (object-arbutus.alliancecan.ca, no account) into RAW/<its path>, checked
against the SHA-256 its key names: about 30 MB a pair, not the 26 GB of the dataset. --pool lists every pair.

The pair is the sagittal 3D T2w MR of the cervical spine of two subjects scanned at one site (institution_id in
participants.tsv: one scanner), each on its own grid, with two of the dataset's T2w derivatives: the spinal cord mask
(derivatives/labels/<subject>/anat/<subject>_T2w_label-SC_seg) and the disc labels (..._T2w_label-discs_dlabel), one
voxel a disc at its posterior tip, valued by its level as the Spinal Cord Toolbox numbers them (1 the top of C1, 2
between C1 and C2, 3 the C2/C3 disc, and so on down). The subjects of a site are put in the order of
sha256("2026:SpineGeneric:<subject>") and paired two by two in that order; a subject enters one pair only, and at a
site with an odd number of subjects the last one stays out.

The landmarks are the disc points of the levels both subjects hold, in mm (LPS) through the label file's own header,
one row a disc with its level first. The images and their cord masks are copied as they are, renamed fixed_T2w.nii.gz,
fixed_labels.nii.gz, moving_T2w.nii.gz and moving_labels.nii.gz.

The two subjects' scans come in unrelated scanner frames, their discs 12 to 82 mm apart, and keep them: fidopt build
gives the pair its starting transform from the intensities (dataset.json, "alignment").

A pair stops with an error when a mask is not on its image's grid or a level is marked twice. Needs SimpleITK and
requests.
"""
import csv
import hashlib
import io
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session

REPOSITORY = "https://raw.githubusercontent.com/spine-generic/data-multi-subject/3a809f9f537eac284e36724be14b6936827703ff"
ANNEX = "https://object-arbutus.alliancecan.ca/4f21233170e74c7d8653d790029d4ce2:def-jcohen-data-multi-subject"
session = _session()


def get(url: str) -> bytes:
    reply = session.get(url, timeout=600)
    reply.raise_for_status()
    return reply.content


def fetched(path: str) -> Path:
    """RAW/<path>: the file of the repository at the commit pinned, from the annex remote, checked against its key."""
    target = raw / path
    if not target.exists():
        key = get(f"{REPOSITORY}/{path}").decode().strip().rsplit("/", 1)[1]  # SHA256E-s<size>--<sha256>.nii.gz
        data = get(f"{ANNEX}/{key}")
        if hashlib.sha256(data).hexdigest() != key.split("--")[1].split(".")[0]:
            raise SystemExit(f"{path}: not the file its git-annex key names")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return target


def files(subject: str) -> tuple[Path, Path, Path]:
    labels = f"derivatives/labels/{subject}/anat"
    return (fetched(f"{subject}/anat/{subject}_T2w.nii.gz"), fetched(f"{labels}/{subject}_T2w_label-SC_seg.nii.gz"),
            fetched(f"{labels}/{subject}_T2w_label-discs_dlabel.nii.gz"))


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
for row in csv.DictReader(io.StringIO(get(f"{REPOSITORY}/participants.tsv").decode()), delimiter="\t"):
    sites[row["institution_id"]].append(row["participant_id"])
pairs = []
for subjects in sites.values():
    subjects.sort(key=lambda s: hashlib.sha256(f"2026:SpineGeneric:{s}".encode()).hexdigest())
    pairs += zip(subjects[::2], subjects[1::2])
if sys.argv[1] == "--pool":
    for fixed, moving in pairs:
        (Path(sys.argv[2]) / f"{fixed}_{moving}").mkdir(parents=True, exist_ok=True)
    sys.exit()
raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
wanted = set(sys.argv[3:] or info["cases"] + info["development"])
for fixed, moving in pairs:
    name = f"{fixed}_{moving}"
    if name not in wanted:
        continue
    points = {side: discs(files(subject)[2]) for side, subject in (("fixed", fixed), ("moving", moving))}
    shared = sorted(points["fixed"].keys() & points["moving"].keys())
    (out / name).mkdir(parents=True, exist_ok=True)
    for side, subject in (("fixed", fixed), ("moving", moving)):
        image, cord, _ = files(subject)
        if not np.allclose(grid(cord), grid(image), atol=1e-3):
            raise SystemExit(f"{subject}: the cord mask is not on its image's grid")
        for path, file in ((image, f"{side}_T2w.nii.gz"), (cord, f"{side}_labels.nii.gz")):
            shutil.copyfile(path, out / name / file)
        np.savetxt(out / name / f"{side}_landmarks.csv", [[k, *points[side][k]] for k in shared],
                   fmt="%.10g", delimiter=",", header="level,x,y,z", comments="")
    print(name, "written,", len(shared), "discs", flush=True)
