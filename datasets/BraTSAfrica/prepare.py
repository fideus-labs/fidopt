"""BraTS-Africa, adult glioma imaged in Nigeria: one folder a subject, from TCIA (doi.org/10.7937/v8h6-8x67).

    python prepare.py RAW OUT [BraTS-SSA-nnnnn-000 ...]

RAW holds the package's files BraTS-SSA-nnnnn-000-<sequence>.nii.gz, at any depth: "Download" on the collection page
(row "Radiology Images and Segmentations - BraTS 2023 Challenge", 1.6 GB) is an IBM Aspera faspex public link, no
account, which Aspera Connect or IBM's free ascp receives whole or one file at a time (ascli faspex5 packages receive
948 --url=<the link> with the files' paths). The package holds BraTS-Africa/95_Glioma/<subject>/ and
BraTS-Africa/51_OtherNeoplasms/<subject>/, five files a subject: its T1 (t1n), its post-contrast T1 (t1c), its T2
(t2w), its FLAIR (t2f) and its label map (seg); it carries no checksum file. Only the 95 subjects of 95_Glioma, the
draw's strata in dataset.json, are read: the 51 others are meningiomas, metastases and other tumours, not gliomas.

For every one of the 95 that RAW holds, or the ones named, OUT/<subject> receives image.nii, the four sequences as
one image of four components a voxel in the order T1, T1Gd, T2, FLAIR, their values and pixel type untouched, and
seg.nii.gz, the label map copied byte for byte. The provider registered the four sequences to the SRI24 atlas,
resampled them to 1 mm and skull-stripped them, so they and the label map lie on one grid (240 x 240 x 155) under one
header, which the script checks; a subject whose label map holds no tumour would be left out (none of the 20 drawn
is). image.nii is written uncompressed: fidopt build compresses it the same way every time.

Needs SimpleITK.
"""
import json
import shutil
import sys
from pathlib import Path

import SimpleITK as sitk

SEQUENCES = ("t1n", "t1c", "t2w", "t2f")  # the channels, in this order
GLIOMAS = {s for subjects in json.loads(Path(__file__).with_name("dataset.json").read_text())["draw"]["strata"].values() for s in subjects}

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
files = {p.name: p for p in raw.rglob("BraTS-SSA-*.nii.gz")}
subjects = sys.argv[3:] or sorted({name[:-len("-seg.nii.gz")] for name in files if name.endswith("-seg.nii.gz")} & GLIOMAS)
if set(subjects) - GLIOMAS:
    raise SystemExit(f"not among the 95 gliomas (see the docstring): {sorted(set(subjects) - GLIOMAS)}")
for subject in subjects:
    images = [sitk.ReadImage(str(files[f"{subject}-{q}.nii.gz"])) for q in SEQUENCES]
    labels = sitk.ReadImage(str(files[f"{subject}-seg.nii.gz"]))
    assert all(i.IsSameImageGeometryAs(labels) and i.GetPixelID() == images[0].GetPixelID() for i in images), \
        f"{subject}: the sequences and the label map are not on one grid, or not of one pixel type"
    if not sitk.GetArrayViewFromImage(labels).any():
        print(subject, "left out: no tumour in its label map", flush=True)
        continue
    (out / subject).mkdir(parents=True, exist_ok=True)
    image = sitk.Compose(images)
    image.CopyInformation(images[0])
    sitk.WriteImage(image, str(out / subject / "image.nii"))
    shutil.copyfile(files[f"{subject}-seg.nii.gz"], out / subject / "seg.nii.gz")
    print(subject, flush=True)
