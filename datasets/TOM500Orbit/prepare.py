"""TOM500, orbital MRI of patients with thyroid eye disease: one folder a patient, from TOM500.zip of figshare
(doi.org/10.6084/m9.figshare.27133389.v1).

    python prepare.py SOURCE OUT [CASE ...]

SOURCE is TOM500.zip (2.5 GB) or its URL (https://ndownloader.figshare.com/files/49499655), from which only the cases
asked for are read (by default all 500). A case is named by its patient's id, the archive's file name.

The archive holds TOM500/train (400 patients) and TOM500/val (100), each with image/<id>.nii.gz, the coronal
T2-weighted image, and label/<id>.nii.gz, its label map: 1 superior rectus and levator palpebrae superioris complex,
2 lateral rectus, 3 medial rectus, 4 inferior rectus, 5 optic nerve, 6 orbital fat, 7 lacrimal gland, 8 superior
oblique, 9 eyeball, both orbits under one id (categories.json of github.com/guest0417/TOM500). Both files are copied
as they are, image.nii.gz and labels.nii.gz: the label map has its image's geometry.

The protocol outlines each orbit only from the slice where its orbital fat appears to the slice where its muscles end
(Song et al. 2025), so the front of the eyeball and the optic nerve behind the muscles are in the image and in no
label. ignore.nii.gz takes those slices out of the scoring, orbit by orbit, since a turned head starts one orbit a
slice or two before the other: the image is cut at the middle column of the labels' extent, between the two orbits
(the columns run from the patient's right to the left), and in each half the slices before its first labelled slice
and after its last are ignored. No labelled voxel lies in it.
Needs SimpleITK and numpy, and requests for the URL.
"""
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

source, out = sys.argv[1], Path(sys.argv[2])
archive = open_zip(source)
files = {}  # id -> {"image": member, "label": member}
for name in archive.namelist():
    parts = name.split("/")  # TOM500/<split>/<image|label>/<id>.nii.gz
    if len(parts) == 4 and parts[3].endswith(".nii.gz"):
        files.setdefault(parts[3][:-len(".nii.gz")], {})[parts[2]] = name
for case in sys.argv[3:] or sorted(files):
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "image.nii.gz").write_bytes(archive.read(files[case]["image"]))
    (folder / "labels.nii.gz").write_bytes(archive.read(files[case]["label"]))
    labels = sitk.ReadImage(str(folder / "labels.nii.gz"))
    assert abs(labels.GetDirection()[0]) > 0.9, f"{case}: the columns do not run from one side to the other"
    held = sitk.GetArrayFromImage(labels) > 0  # slice, row, column
    columns = np.flatnonzero(held.any(axis=(0, 1)))
    middle = (columns[0] + columns[-1] + 1) // 2
    ignore = np.zeros(held.shape, np.uint8)
    for orbit in (np.s_[:, :, :middle], np.s_[:, :, middle:]):
        slices = np.flatnonzero(held[orbit].any(axis=(1, 2)))
        assert slices.size, f"{case}: an orbit without labels"
        ignore[orbit][:slices[0]] = 1
        ignore[orbit][slices[-1] + 1:] = 1
    assert not (ignore.astype(bool) & held).any()
    region = sitk.GetImageFromArray(ignore)
    region.CopyInformation(labels)
    sitk.WriteImage(region, str(folder / "ignore.nii.gz"), True)
    print(case, flush=True)
