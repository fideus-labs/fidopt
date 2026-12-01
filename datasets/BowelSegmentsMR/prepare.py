"""MR enterography bowel segments (Zhong et al., Sci Data 2025): one folder a patient, from the dataset's archive
("A comprehensive dataset.zip", 441,465,943 bytes, of zenodo.org/records/13839321).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The archive is read at its URL (https://zenodo.org/api/records/13839321/files/A%20comprehensive%20dataset.zip/content),
only the cases asked for, by HTTP range requests (about 4 MB a case), nothing to RAW, and zipfile checks each member's
CRC. The pool of the draw is the 114 cases, 1 to 114, listed from the archive's members: none is left out. Uses
SimpleITK, numpy and requests.

The archive holds <n>_data.nii.gz, the patient's coronal T2-weighted HASTE image, and <n>_label.nii.gz, its label map
on the same grid, for n = 1 to 114: 1 stomach, 2 duodenum, 3 small intestine, 4 appendix, 5 cecum, 6 ascending colon,
7 transverse colon, 8 descending colon, 9 sigmoid colon, 10 rectum, as the paper numbers them.

ORIENTATION: the files carry their voxel size but no orientation. Their header is the identity at the origin, which
puts the coronal slices on the axial axis. The voxel size is right and is kept: square pixels of 1.17 or 1.41 mm, the
450 mm field of view of the paper (Table 2) over the 384 or 320 pixels from the head to the feet (case 5: 1.04 mm, a
400 mm field), and slices 4.8 mm apart in every file (4.7999 in case 1), the distance between slice centres; the
paper gives the sections' thickness, 4 mm. The orientation is set here, one for every case, the one the anatomy shows
on all 114 label maps (checked on 2026-10-13 from the centres of the segments): the columns run from the patient's
right to the left (the ascending colon on the right of the descending colon), the rows from the head to the feet (the
stomach above the rectum), and the slices from the front to the back (the transverse colon and the small intestine in
front of the duodenum, of the ascending and descending colon and of the rectum). This is the geometry of a coronal
series stacked along its normal, a rotation and no mirror. The origin stays at zero; the voxels and their type are as
delivered.

A case folder holds image.nii.gz and labels.nii.gz, the two files with that header. A case stops with an error when its
label map is not on its image's grid, when its voxel size is not the one above, or when its segments do not lie where
the orientation puts them (the ascending colon on the patient's right of the descending colon, the stomach above the
rectum, the transverse colon in front of the rectum).
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

DIRECTION = (1, 0, 0, 0, 0, 1, 0, -1, 0)  # columns -> left, rows -> inferior (head to feet), slices -> posterior (LPS)
URL = "https://zenodo.org/api/records/13839321/files/A%20comprehensive%20dataset.zip/content"
SIZE = 441465943

archive = open_zip(URL)
if archive.fp.raw.size != SIZE:
    raise SystemExit("A comprehensive dataset.zip is not the archive pinned")
if sys.argv[1] == "--pool":
    for member in archive.namelist():
        if member.endswith("_label.nii.gz"):
            (Path(sys.argv[2]) / member.removesuffix("_label.nii.gz")).mkdir(parents=True, exist_ok=True)
    sys.exit()
out = Path(sys.argv[2])
descriptor = json.loads((Path(__file__).parent / "dataset.json").read_text())
with tempfile.TemporaryDirectory() as work:
    for case in sys.argv[3:] or descriptor["cases"] + descriptor["development"]:
        volumes = []
        for member in ("data", "label"):
            path = Path(work) / f"{member}.nii.gz"
            path.write_bytes(archive.read(f"{case}_{member}.nii.gz"))
            volumes.append(sitk.ReadImage(str(path)))
        image, labels = volumes
        if image.GetSize() != labels.GetSize() or not np.allclose(image.GetSpacing(), labels.GetSpacing(), atol=1e-4):
            raise SystemExit(f"{case}: the label map is not on the image's grid")
        spacing = image.GetSpacing()
        if abs(spacing[0] - spacing[1]) > 1e-4 or abs(spacing[2] - 4.8) > 1e-3:
            raise SystemExit(f"{case}: a voxel of {spacing} mm, not square pixels 4.8 mm apart")
        for volume in (image, labels):
            volume.SetDirection(DIRECTION), volume.SetOrigin((0, 0, 0))
        shapes = sitk.LabelShapeStatisticsImageFilter()
        shapes.Execute(labels)
        centre = {k: np.array(shapes.GetCentroid(k)) for k in shapes.GetLabels()}  # mm, LPS: x left, y back, z up
        if not (centre[6][0] < centre[8][0] and centre[1][2] > centre[10][2] and centre[7][1] < centre[10][1]):
            raise SystemExit(f"{case}: the segments do not lie where the orientation puts them")
        (out / case).mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(image, str(out / case / "image.nii.gz"), True)
        sitk.WriteImage(labels, str(out / case / "labels.nii.gz"), True)
        print(case, "written", flush=True)
