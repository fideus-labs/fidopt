"""UCSD-PTGBM: one folder a case, a subject's first timepoint, from TCIA (doi.org/10.7937/fwv2-dt74).

    python prepare.py RAW OUT [UCSD-PTGBM-nnnn_tt ...]

RAW holds the collection's NIfTI files, UCSD-PTGBM-nnnn_tt_<series>.nii.gz, at any depth. The collection page gives two
IBM Aspera faspex public links, no account: "Images and Segmentations" (136 subjects, 184 timepoints, 33.1 GB, folder
UCSD-PTGBM/) and "BraTS-GLI 2024 Test Data" (the 42 other subjects, 59 timepoints, 11.9 GB, folder
UCSD-PTGBM-BraTS-2024-test-set/), version 3 of 2026-03-13, which Aspera Connect, IBM's free ascp or IBM's aspera-cli
receives whole or one file at a time (ascli faspex5 packages receive --url=<link> <package> <path> ... --to-folder=RAW,
packages 1019 and 1221). A timepoint folder holds the T1 before and after contrast (T1pre, T1post), the T2, the FLAIR,
diffusion, perfusion and RSI maps, the BraTS-style label map (BraTS_tumor_seg) and three cellular tumour masks; every
timepoint has the four sequences and the label map.

A case is a subject's timepoint, named as the provider names it (UCSD-PTGBM-nnnn_tt). Without names, every subject
whose files RAW holds gives one case, its first timepoint with the label map and the four sequences (_01 for all 178);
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
import shutil
import sys
from pathlib import Path

import SimpleITK as sitk

SEQUENCES = ("T1pre", "T1post", "T2", "FLAIR")  # the channels, in this order
LEFT_OUT = {f"UCSD-PTGBM-{n}_01" for n in ("0017", "0018", "0037", "0038", "0039", "0041", "0047", "0053")}  # a T2 slab

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
files = {p.name: p for p in raw.rglob("UCSD-PTGBM-*.nii.gz")}
first = {}
for case in sorted(name[:-len("_BraTS_tumor_seg.nii.gz")] for name in files if name.endswith("_BraTS_tumor_seg.nii.gz")):
    if all(f"{case}_{q}.nii.gz" in files for q in SEQUENCES):
        first.setdefault(case.rsplit("_", 1)[0], case)  # the provider numbers a subject's timepoints _01, _02, ...
cases = sys.argv[3:] or sorted(set(first.values()) - LEFT_OUT)
if set(cases) & LEFT_OUT:
    raise SystemExit(f"left out (see the docstring): {sorted(set(cases) & LEFT_OUT)}")
for case in cases:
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
