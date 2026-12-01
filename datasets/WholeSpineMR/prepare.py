"""whole-spine (TotalSpineSeg's training data): one folder a volunteer's T2-weighted MR of the whole spine, from
OpenNeuro ds005616 at snapshot 1.1.6 (CC0, no account) and the labels TotalSpineSeg's authors release on GitHub,
labels_iso_bids_0924.zip (137,298,074 bytes) of github.com/neuropoly/totalspineseg/releases/tag/labels.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A case is a volunteer, sub-<id>. The pool is the 56 volunteers with a T2w image and its labels: the archive labels
the T2w of 60, the snapshot holds 56 of them. Nothing is written to RAW.

The label archive is read by HTTP ranges, only the members asked for; its size is checked against the one pinned and
zipfile checks each member's CRC. A case gets:

- image.nii.gz: sub-<id>/anat/sub-<id>_T2w.nii.gz, byte for byte (3D SPACE, 1 mm isotropic, sagittal, C1 to the
  sacrum).
- labels.nii.gz: bids/whole-spine/derivatives/labels_iso/sub-<id>/anat/sub-<id>_T2w_space-resampled_label-*.nii.gz,
  merged into one map: the vertebrae, sacrum and discs of spine_dseg (TotalSpineSeg's values, 11 to 100), then the
  spinal canal of canal_seg as 2 where spine_dseg holds nothing, then the cord of SC_seg as 1 (inside the canal). The
  labels lie on a 1 mm grid with the image's first axis reversed (RPI for LPI), the image's own voxel centres, at times
  with one more empty slice: putting the map on the image's grid by nearest neighbour then moves and loses no label
  (prepare.py checks it). Were the centres apart, nearest neighbour would move a boundary by up to half a voxel; the
  offset is printed.

Needs SimpleITK, numpy and requests.
"""
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session, open_zip

SNAPSHOT = "https://openneuro.org/crn/datasets/ds005616/snapshots/1.1.6/files/"  # a file named by its path, ':' for '/'
LABELS = ("https://github.com/neuropoly/totalspineseg/releases/download/labels/labels_iso_bids_0924.zip", 137298074)
FOLDER = "bids/whole-spine/derivatives/labels_iso/"

archive = open_zip(LABELS[0], expires=300)  # GitHub answers with a signed link that expires
if archive.fp.raw.size != LABELS[1]:
    raise SystemExit("labels_iso_bids_0924.zip is not the archive pinned")
members = set(archive.namelist())
labelled = sorted(n.split("/")[4] for n in members if n.startswith(FOLDER) and n.endswith("_T2w_space-resampled_label-spine_dseg.nii.gz"))
NO_IMAGE = {"sub-amuED", "sub-amuJD", "sub-amuJW", "sub-amuTT"}  # labelled, but snapshot 1.1.6 holds no T2w image of them
assert len(labelled) == 60 and NO_IMAGE <= set(labelled)
if sys.argv[1] == "--pool":
    for subject in sorted(set(labelled) - NO_IMAGE):
        (Path(sys.argv[2]) / subject).mkdir(parents=True, exist_ok=True)
    sys.exit()

out = Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
session = _session()
for name in sys.argv[3:] or info["cases"] + info["development"]:
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    reply = session.get(SNAPSHOT + f"{name}:anat:{name}_T2w.nii.gz", timeout=600)
    reply.raise_for_status()
    (folder / "image.nii.gz").write_bytes(reply.content)
    image = sitk.ReadImage(str(folder / "image.nii.gz"))
    parts = {}
    for part in ("spine_dseg", "canal_seg", "SC_seg"):
        (folder / "part.nii.gz").write_bytes(archive.read(f"{FOLDER}{name}/anat/{name}_T2w_space-resampled_label-{part}.nii.gz"))
        parts[part] = sitk.ReadImage(str(folder / "part.nii.gz"))
        (folder / "part.nii.gz").unlink()
    grid = parts["spine_dseg"]
    corners = [[0, 0, 0], [s - 1 for s in image.GetSize()], [image.GetSize()[0] - 1, 0, image.GetSize()[2] - 1]]
    off = max(np.abs((at := np.array(grid.TransformPhysicalPointToContinuousIndex(image.TransformIndexToPhysicalPoint(c)))) - at.round()).max()
              for c in corners)  # how far the image's voxel centres fall from the labels' (0 when the grids agree)
    merged = sitk.GetArrayFromImage(grid).astype(np.uint8)
    merged[(sitk.GetArrayViewFromImage(parts["canal_seg"]) > 0) & (merged == 0)] = 2
    merged[sitk.GetArrayViewFromImage(parts["SC_seg"]) > 0] = 1
    labels = sitk.GetImageFromArray(merged)
    labels.CopyInformation(grid)
    labels = sitk.Resample(labels, image, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    if off < 0.01:  # the image's voxel centres are the labels': nearest neighbour moves no label, and loses none
        assert (np.bincount(sitk.GetArrayViewFromImage(labels).ravel(), minlength=101)[1:] == np.bincount(merged.ravel(), minlength=101)[1:]).all(), name
    sitk.WriteImage(labels, str(folder / "labels.nii.gz"), True)
    print(name, image.GetSize(), f"grid offset {off:.2f} voxel", sorted(np.unique(merged).tolist()), flush=True)
