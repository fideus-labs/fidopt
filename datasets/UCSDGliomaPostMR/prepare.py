"""UCSD-PTGBM: one folder a case, a subject's first timepoint, from TCIA (doi.org/10.7937/fwv2-dt74).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

RAW holds the collection's NIfTI files, UCSD-PTGBM-nnnn_tt_<series>.nii.gz, at any depth, put there by hand: those of
the cases asked for are enough. The collection page gives two IBM Aspera faspex public links, no account: "Images and
Segmentations" (136 subjects, 184 timepoints, 33.1 GB, folder UCSD-PTGBM/) and "BraTS-GLI 2024 Test Data" (the 42 other
subjects, 59 timepoints, 11.9 GB, folder UCSD-PTGBM-BraTS-2024-test-set/), version 3 of 2026-03-13, which Aspera
Connect, IBM's free ascp or IBM's aspera-cli receives whole or one file at a time (ascli faspex5 packages receive
--url=<link> <package> <path> ... --to-folder=RAW, packages 1019 and 1221). A timepoint folder holds the T1 before and after contrast (T1pre, T1post), the T2, the FLAIR,
diffusion, perfusion and RSI maps, the BraTS-style label map (BraTS_tumor_seg) and three cellular tumour masks; every
timepoint has the four sequences and the label map.

A case is a subject's timepoint, named as the provider names it (UCSD-PTGBM-nnnn_tt). The pool is every subject's first
timepoint (_01 for all 178) but the eight left out below, listed by the collection's clinical spreadsheet (CLINICAL);
the names given are prepared as they are. OUT/<case> receives image.nii, the four sequences as one image of four
components a voxel in the order T1, T1Gd, T2, FLAIR (T1pre, T1post, T2, FLAIR), their values and pixel type untouched,
and seg.nii.gz, the label map copied byte for byte. The provider registered every series to a 1 mm MNI atlas grid
(256 x 256 x 256) and skull-stripped it, so the four sequences and the label map lie on one grid under one header, which
the script checks. A case whose map holds no tumour would be left out; none of the 178 first timepoints is. image.nii
is written uncompressed: fidopt build compresses it the same way every time.

Left out: eight subjects whose T2 at the first timepoint covers only a slab of the brain, 1 to 39 % of what the
post-contrast T1 covers (0017, 0018, 0037, 0039, 0047 and 0053 in the main package, 0038 and 0041 in the test data): a
case gives the four sequences over the brain. Every other first T2 file is as large as its T1post's (0.97 times or
more, 0.41 or less for the eight); the 170 others are the pool the descriptor's draw comes from.

Needs SimpleITK.
"""
import io
import json
import re
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

import SimpleITK as sitk

SEQUENCES = ("T1pre", "T1post", "T2", "FLAIR")  # the channels, in this order
LEFT_OUT = {f"UCSD-PTGBM-{n}_01" for n in ("0017", "0018", "0037", "0038", "0039", "0041", "0047", "0053")}  # a T2 slab

CLINICAL = "https://www.cancerimagingarchive.net/wp-content/uploads/UCSD_PTGBM-clinical-information_v3_2026-12-Mar.xlsx"

if sys.argv[1] == "--pool":
    with urllib.request.urlopen(urllib.request.Request(CLINICAL, headers={"User-Agent": "prepare.py"}), timeout=600) as reply:
        timepoints = re.findall(r"UCSD-PTGBM-\d{4}_\d\d", zipfile.ZipFile(io.BytesIO(reply.read())).read("xl/sharedStrings.xml").decode())
    first = {}
    for case in sorted(timepoints):
        first.setdefault(case.rsplit("_", 1)[0], case)  # the provider numbers a subject's timepoints _01, _02, ...
    for case in set(first.values()) - LEFT_OUT:
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
files = {p.name: p for p in raw.rglob("UCSD-PTGBM-*.nii.gz")}
cases = sys.argv[3:] or info["cases"] + info["development"]
if set(cases) & LEFT_OUT:
    raise SystemExit(f"left out (see the docstring): {sorted(set(cases) & LEFT_OUT)}")
for case in cases:
    for q in (*SEQUENCES, "BraTS_tumor_seg"):
        if f"{case}_{q}.nii.gz" not in files:
            raise SystemExit(f"{case}: put {case}_{q}.nii.gz, from the collection's Aspera packages, in RAW")
    images = [sitk.ReadImage(str(files[f"{case}_{q}.nii.gz"])) for q in SEQUENCES]
    labels = sitk.ReadImage(str(files[f"{case}_BraTS_tumor_seg.nii.gz"]))
    assert all(i.IsSameImageGeometryAs(labels) and i.GetPixelID() == images[0].GetPixelID() for i in images), \
        f"{case}: the sequences and the label map are not on one grid, or not of one pixel type"
    if not sitk.GetArrayViewFromImage(labels).any():
        print(case, "left out: no tumour in its label map", flush=True)
        continue
    (out / case).mkdir(parents=True, exist_ok=True)
    image = sitk.Compose(images)
    image.CopyInformation(images[0])
    sitk.WriteImage(image, str(out / case / "image.nii"))
    shutil.copyfile(files[f"{case}_BraTS_tumor_seg.nii.gz"], out / case / "seg.nii.gz")
    print(case, flush=True)
