"""BraTS-PEDs, paediatric high-grade glioma: one folder a subject of the training set, from TCIA
(doi.org/10.7937/dx5c-tj86).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

RAW holds the package's files BraTS-PED-nnnnn-000-<sequence>.nii.gz, at any depth: "Download" on the collection page
(row "Images (Training and Validation)", 32.7 GB) is an IBM Aspera faspex public link, no account, which Aspera
Connect or IBM's free ascp receives whole or one file at a time (ascli faspex5 packages receive 1217 --url=<the link>
with the files' paths). The package holds BraTS-PEDs-v1/Training/<subject>/, 257 subjects of five files: the T1
(t1n), the post-contrast T1 (t1c), the T2 (t2w), the FLAIR (t2f) and the label map (seg); and
BraTS-PEDs-v1/Validation/<subject>/, 91 subjects without a label map, which are not read. It carries no checksum file,
so a subject the repository's checksums do not record (any but the test and development cases) is read as RAW holds
it. --pool lists the 257 training subjects from the draw's strata in dataset.json: the package is listed only through
Aspera.

For each subject asked for (BraTS-PED-nnnnn-000), OUT/<subject> receives image.nii, the four sequences
as one image of four components a voxel in the order T1, T1Gd, T2, FLAIR, their values and pixel type untouched (a
sequence stored as 32-bit floats beside 64-bit ones is widened to 64 bits, its values exact: BraTS-PED-00203-000), and
seg.nii.gz, the label map copied byte for byte. The provider co-registered the four sequences on the SRI24 atlas at
1 mm and defaced them, without skull stripping, so they and the label map lie on one grid (240 x 240 x 155) under one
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

info = json.loads(Path(__file__).with_name("dataset.json").read_text())
if sys.argv[1] == "--pool":
    for subject in set().union(*info["draw"]["strata"].values()):
        (Path(sys.argv[2]) / subject).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
files = {p.name: p for p in raw.rglob("BraTS-PED-*.nii.gz")}
for subject in sys.argv[3:] or info["cases"] + info["development"]:
    if missing := [n for n in (f"{subject}-{q}.nii.gz" for q in (*SEQUENCES, "seg")) if n not in files]:
        raise SystemExit(f"{subject}: put {', '.join(missing)}, from the Aspera package (see the docstring), in RAW")
    images = [sitk.ReadImage(str(files[f"{subject}-{q}.nii.gz"])) for q in SEQUENCES]
    labels = sitk.ReadImage(str(files[f"{subject}-seg.nii.gz"]))
    if {i.GetPixelID() for i in images} == {sitk.sitkFloat32, sitk.sitkFloat64}:  # BraTS-PED-00203-000's T2 is 32-bit
        images = [sitk.Cast(i, sitk.sitkFloat64) for i in images]  # a 32-bit float is a 64-bit one exactly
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
