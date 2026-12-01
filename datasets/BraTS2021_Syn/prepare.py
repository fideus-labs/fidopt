"""RSNA-ASNR-MICCAI BraTS 2021, adult glioma, T1, T2 and FLAIR to T1Gd: one folder a subject of the training set, from
TCIA (doi.org/10.7937/jc8x-9874).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

RAW holds the package's files BraTS2021_nnnnn_<sequence>.nii.gz, at any depth, as for datasets/BraTS2021 (whose
prepare.py says how to receive them: an IBM Aspera faspex public link, no account, one file at a time if need be).
Only the four sequences are read: the T1 (t1), the post-contrast T1 (t1ce), the T2 (t2) and the FLAIR (flair); the
label map is not. A subject the repository's checksums do not record (any but the test and development cases) has its
four files checked against the package's RSNA-ASNR-MICCAI-BraTS-2021.sums, which RAW then holds too.

For each subject asked for (BraTS2021_nnnnn), OUT/<subject> receives source.nii, the T1, T2 and FLAIR as one image of
three components a voxel in that order, their values and pixel type untouched; t1ce.nii.gz, the post-contrast T1,
copied byte for byte; and mask.nii.gz, the brain: the voxels the provider's skull-stripping left nonzero in any of the
four. The provider registered the four sequences to the SRI24 atlas and resampled them onto one grid (240 x 240 x 155,
1 mm) under one header, which the script checks: the target lies on its source's grid as delivered, and nothing is
registered or resampled here. source.nii is written uncompressed: fidopt build compresses it the same way every time.

The pool is the training subjects of the sites TCIA names, but BraTSReg's five (the descriptor says why), which --pool
lists from the draw's strata in dataset.json: the package itself is listed only through Aspera.

Needs SimpleITK.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import SimpleITK as sitk

SOURCE = ("t1", "t2", "flair")  # the source's channels, in this order
SUMS = "RSNA-ASNR-MICCAI-BraTS-2021.sums"  # the package's MD5 of every file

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
for subject in sys.argv[3:] or info["cases"] + info["development"]:
    names = [f"{subject}_{q}.nii.gz" for q in ("t1ce", *SOURCE)]
    if missing := [n for n in names + ([] if subject in pinned else [SUMS]) if n not in files]:
        raise SystemExit(f"{subject}: put {', '.join(missing)}, from the Aspera package (see the docstring), in RAW")
    if wrong := [n for n in names if subject not in pinned and hashlib.md5(files[n].read_bytes()).hexdigest() != sums.get(n)]:
        raise SystemExit(f"{subject}: {', '.join(wrong)} not the package's file (its MD5 in {SUMS})")
    target = sitk.ReadImage(str(files[f"{subject}_t1ce.nii.gz"]))
    images = [sitk.ReadImage(str(files[f"{subject}_{q}.nii.gz"])) for q in SOURCE]
    assert all(i.IsSameImageGeometryAs(target) and i.GetPixelID() == target.GetPixelID() for i in images), \
        f"{subject}: the four sequences are not on one grid, or not of one pixel type"
    (out / subject).mkdir(parents=True, exist_ok=True)
    source = sitk.Compose(images)
    source.CopyInformation(target)
    sitk.WriteImage(source, str(out / subject / "source.nii"))
    shutil.copyfile(files[f"{subject}_t1ce.nii.gz"], out / subject / "t1ce.nii.gz")
    brain = sitk.Cast(target != 0, sitk.sitkUInt8)
    for image in images:
        brain = brain | sitk.Cast(image != 0, sitk.sitkUInt8)
    sitk.WriteImage(brain, str(out / subject / "mask.nii.gz"), True)
    print(subject, flush=True)
