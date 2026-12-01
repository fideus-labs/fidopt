"""UTSW-Glioma, pre-operative gliomas of UT Southwestern: one folder a subject whose label map was refined by hand,
from TCIA (doi.org/10.7937/dfae-1b86).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

RAW holds the package's subject folders, BTnnnn/<file>.nii.gz: "Download" on the collection page (row "Images and
Segmentations", 22.9 GB, version 1 of 2026-03-18) is an IBM Aspera faspex public link, no account, which Aspera
Connect, IBM's free ascp or IBM's aspera-cli receives whole or a few files at a time (ascli faspex5 packages receive
1265 --url=<the link> /UTSW-Glioma/BTnnnn/<file> ... --to-folder=RAW/BTnnnn: one subject a session, the files of
every subject having the same names). The package carries no checksum file. Of a subject's files five are read: the
T1 (brain_t1), the post-contrast T1 (brain_t1ce), the T2 (brain_t2) and the FLAIR (brain_flair), registered to the
SRI24 atlas, resampled to 1 mm and skull-stripped by the FeTS tool, and rtumorseg_manual_correction, the label map
refined by hand, on that grid. Not read: the same images skull-stripped by ANTs (*_ants), the FeTS tool's own label map
(tumorseg_FeTS), which all 625 subjects have, and tumorseg_manual_correction, the refined map on the grid it was edited
on, for some subjects a block cut around the tumour.

For each subject named (362 of the 625 have a refined map), OUT/<subject> receives image.nii, the four sequences as
one image of four components a voxel in the order T1, T1Gd, T2, FLAIR, their values and pixel type untouched, and
seg.nii.gz, the refined map copied byte for byte. The four sequences and the map lie on one grid (240 x 240 x 155)
under one header, which the script checks. image.nii is written uncompressed: fidopt build compresses it the same way
every time.

Left out, each said on the way, the maps that are not the three labels the provider describes (1 the necrotic core,
2 the oedema, 4 the enhancing tumour):
- a map that holds another value: 3 on 116 of the 362 and 5 on five, which neither the collection page nor the data
  descriptor names. On most the 3 runs as a band between the enhancing tumour and the oedema and comes with a shell of
  label 1 around the oedema, what a label map resampled as if it were an image looks like (values between 0 and 2,
  between 2 and 4); on 30 it is the only value;
- a map whose label 1 lies mostly on the tumour's outer surface (more than half of its voxels next to the background:
  0.58 or more on these, 0.5 or less on the maps kept): the same shell, around a tumour with no enhancing part, on 24
  maps;
- a map that lies mostly outside the brain (more than half of its voxels where the four sequences are zero): BT0848,
  whose map sits beside the brain. This one needs the images, so it is known only for the subjects prepared.
216 subjects are left, the pool the descriptor's draw comes from: POOL lists them, as the first two rules leave them
on the 362 refined maps, less BT0848 (the package is listed only through Aspera).

Needs SimpleITK.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

SEQUENCES = ("brain_t1", "brain_t1ce", "brain_t2", "brain_flair")  # the channels, in this order
POOL = """
BT0001 BT0002 BT0003 BT0005 BT0011 BT0026 BT0027 BT0029 BT0033 BT0035 BT0036 BT0045 BT0053 BT0060 BT0062 BT0065
BT0070 BT0075 BT0078 BT0083 BT0095 BT0099 BT0104 BT0107 BT0108 BT0112 BT0124 BT0128 BT0133 BT0139 BT0140 BT0141
BT0142 BT0143 BT0145 BT0146 BT0148 BT0149 BT0169 BT0172 BT0191 BT0196 BT0197 BT0206 BT0211 BT0221 BT0222 BT0223
BT0226 BT0228 BT0233 BT0235 BT0236 BT0240 BT0242 BT0244 BT0246 BT0248 BT0250 BT0254 BT0255 BT0258 BT0261 BT0273
BT0275 BT0276 BT0277 BT0281 BT0282 BT0285 BT0288 BT0292 BT0294 BT0296 BT0300 BT0301 BT0306 BT0308 BT0311 BT0312
BT0319 BT0320 BT0323 BT0324 BT0325 BT0327 BT0339 BT0342 BT0345 BT0358 BT0360 BT0361 BT0363 BT0364 BT0365 BT0367
BT0373 BT0376 BT0377 BT0384 BT0400 BT0405 BT0406 BT0407 BT0411 BT0412 BT0421 BT0460 BT0462 BT0474 BT0482 BT0488
BT0489 BT0491 BT0498 BT0501 BT0540 BT0600 BT0602 BT0605 BT0606 BT0607 BT0612 BT0614 BT0616 BT0619 BT0622 BT0624
BT0625 BT0626 BT0629 BT0630 BT0631 BT0632 BT0635 BT0637 BT0638 BT0642 BT0643 BT0645 BT0646 BT0647 BT0652 BT0656
BT0657 BT0661 BT0663 BT0669 BT0671 BT0672 BT0675 BT0679 BT0680 BT0681 BT0686 BT0687 BT0688 BT0690 BT0694 BT0695
BT0704 BT0709 BT0712 BT0713 BT0716 BT0719 BT0725 BT0726 BT0728 BT0729 BT0732 BT0733 BT0734 BT0738 BT0740 BT0741
BT0742 BT0743 BT0748 BT0749 BT0751 BT0752 BT0754 BT0756 BT0757 BT0759 BT0764 BT0765 BT0767 BT0768 BT0772 BT0777
BT0781 BT0782 BT0783 BT0784 BT0785 BT0786 BT0787 BT0788 BT0791 BT0793 BT0794 BT0796 BT0802 BT0805 BT0812 BT0818
BT0823 BT0828 BT0833 BT0835 BT0836 BT0837 BT0842 BT0843
""".split()  # the 216 subjects left: the pool (docstring)


def fault(labels: sitk.Image, images: list[sitk.Image]) -> str | None:
    """Why a refined map is not the provider's three labels, or None."""
    array = sitk.GetArrayFromImage(labels)
    other = sorted(set(np.unique(array).tolist()) - {0, 1, 2, 4})
    if other:
        return f"its label map holds the value{'s' if len(other) > 1 else ''} {', '.join(map(str, other))}"
    if not array.any():
        return "no tumour in its label map"
    surface = sitk.GetArrayFromImage(sitk.BinaryDilate(labels == 0, [1, 1, 1], sitk.sitkCross)) > 0
    if (array == 1).any() and (surface & (array == 1)).sum() > 0.5 * (array == 1).sum():
        return "its label 1 is a shell on the tumour's outer surface"
    empty = np.all([sitk.GetArrayViewFromImage(i) == 0 for i in images], axis=0)
    if (empty & (array > 0)).sum() > 0.5 * (array > 0).sum():
        return "its label map lies outside the brain"
    return None


if sys.argv[1] == "--pool":
    for subject in POOL:
        (Path(sys.argv[2]) / subject).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for subject in sys.argv[3:] or info["cases"] + info["development"]:
    images = [sitk.ReadImage(str(raw / subject / f"{q}.nii.gz")) for q in SEQUENCES]
    labels = sitk.ReadImage(str(raw / subject / "rtumorseg_manual_correction.nii.gz"))
    assert all(i.IsSameImageGeometryAs(labels) and i.GetPixelID() == images[0].GetPixelID() for i in images), \
        f"{subject}: the sequences and the label map are not on one grid, or not of one pixel type"
    why = fault(labels, images)
    if why:
        print(subject, "left out:", why, flush=True)
        continue
    (out / subject).mkdir(parents=True, exist_ok=True)
    image = sitk.Compose(images)
    image.CopyInformation(images[0])
    sitk.WriteImage(image, str(out / subject / "image.nii"))
    shutil.copyfile(raw / subject / "rtumorseg_manual_correction.nii.gz", out / subject / "seg.nii.gz")
    print(subject, flush=True)
