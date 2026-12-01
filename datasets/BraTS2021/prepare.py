"""RSNA-ASNR-MICCAI BraTS 2021, adult glioma: one folder a subject of the training set, from TCIA
(doi.org/10.7937/jc8x-9874).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

RAW holds the package's files BraTS2021_nnnnn_<sequence>.nii.gz, at any depth: "Download" on the analysis result's
page (row "Challenge data both tasks") is an IBM Aspera faspex public link, no account, to one package of 142 GB that
holds both tasks of the challenge; Aspera Connect or IBM's free ascp receives it whole or one file at a time, and the
training set's NIfTI sit under RSNA-ASNR-MICCAI-BraTS-2021/BraTS2021_TrainingSet/<collection>/<subject>/. The package's
RSNA-ASNR-MICCAI-BraTS-2021.sums holds the MD5 of every file. A subject has five files: its T1 (t1), its post-contrast
T1 (t1ce), its T2 (t2), its FLAIR (flair) and its label map (seg). A subject the repository's checksums do not record
(any but the test and development cases) has its five files checked against the .sums, which RAW then holds too.

For each subject asked for (BraTS2021_nnnnn), OUT/<subject> receives image.nii, the four sequences as one image of
four components a voxel in the order T1, T1Gd, T2, FLAIR, their values and pixel type untouched, and seg.nii.gz, the
label map copied byte for byte. The provider registered the four sequences to the SRI24 atlas, resampled them to 1 mm
and skull-stripped them, so they and the label map lie on one grid (240 x 240 x 155) under one header, which the script
checks; a subject whose label map holds no tumour would be left out (none of the 1,251 is). image.nii is written
uncompressed: fidopt build compresses it the same way every time.

Left out: five patients the corpus's BraTSReg holds, whose post-contrast T1 is a BraTSReg moving image byte for byte
(the package's MD5); the 1,246 others are the pool the descriptor's draw comes from, which --pool lists from the draw's
strata in dataset.json: the package itself is listed only through Aspera.

Needs SimpleITK.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import SimpleITK as sitk

SEQUENCES = ("t1", "t1ce", "t2", "flair")  # the channels, in this order
SUMS = "RSNA-ASNR-MICCAI-BraTS-2021.sums"  # the package's MD5 of every file
LEFT_OUT = {"BraTS2021_00020", "BraTS2021_00469", "BraTS2021_00511", "BraTS2021_00543", "BraTS2021_00580"}  # in BraTSReg

info = json.loads(Path(__file__).with_name("dataset.json").read_text())
if sys.argv[1] == "--pool":
    for subject in set().union(*info["draw"]["strata"].values()):
        (Path(sys.argv[2]) / subject).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
files = {p.name: p for p in [*raw.rglob("BraTS2021_*.nii.gz"), *raw.rglob(SUMS)]}
sums = {Path(line.split(None, 1)[1].strip()).name: line.split()[0]
        for line in files[SUMS].read_text().splitlines() if line.strip()} if SUMS in files else {}
pinned = set(info["cases"] + info["development"])  # what is built of them is checked against the repository's checksums
subjects = sys.argv[3:] or info["cases"] + info["development"]
if set(subjects) & LEFT_OUT:
    raise SystemExit(f"left out (see the docstring): {sorted(set(subjects) & LEFT_OUT)}")
for subject in subjects:
    names = [f"{subject}_{q}.nii.gz" for q in (*SEQUENCES, "seg")]
    if missing := [n for n in names + ([] if subject in pinned else [SUMS]) if n not in files]:
        raise SystemExit(f"{subject}: put {', '.join(missing)}, from the Aspera package (see the docstring), in RAW")
    if wrong := [n for n in names if subject not in pinned and hashlib.md5(files[n].read_bytes()).hexdigest() != sums.get(n)]:
        raise SystemExit(f"{subject}: {', '.join(wrong)} not the package's file (its MD5 in {SUMS})")
    images = [sitk.ReadImage(str(files[f"{subject}_{q}.nii.gz"])) for q in SEQUENCES]
    labels = sitk.ReadImage(str(files[f"{subject}_seg.nii.gz"]))
    assert all(i.IsSameImageGeometryAs(labels) and i.GetPixelID() == images[0].GetPixelID() for i in images), \
        f"{subject}: the sequences and the label map are not on one grid, or not of one pixel type"
    if not sitk.GetArrayViewFromImage(labels).any():
        print(subject, "left out: no tumour in its label map", flush=True)
        continue
    (out / subject).mkdir(parents=True, exist_ok=True)
    image = sitk.Compose(images)
    image.CopyInformation(images[0])
    sitk.WriteImage(image, str(out / subject / "image.nii"))
    shutil.copyfile(files[f"{subject}_seg.nii.gz"], out / subject / "seg.nii.gz")
    print(subject, flush=True)
