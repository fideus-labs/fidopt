"""UTSW-Glioma, pre-operative gliomas of UT Southwestern: one folder a subject whose label map was refined by hand,
from TCIA (doi.org/10.7937/dfae-1b86).

    python prepare.py RAW OUT [BTnnnn ...]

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

For every subject RAW holds with a refined map (362 of the 625 have one), or the ones named, OUT/<subject> receives
image.nii, the four sequences as one image of four components a voxel in the order T1, T1Gd, T2, FLAIR, their values
and pixel type untouched, and seg.nii.gz, the refined map copied byte for byte. The four sequences and the map lie on
one grid (240 x 240 x 155) under one header, which the script checks. image.nii is written uncompressed: fidopt build
compresses it the same way every time.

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
216 subjects are left, the pool the descriptor's draw comes from.

Needs SimpleITK.
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

SEQUENCES = ("brain_t1", "brain_t1ce", "brain_t2", "brain_flair")  # the channels, in this order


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


raw, out = Path(sys.argv[1]), Path(sys.argv[2])
for subject in sys.argv[3:] or sorted(p.parent.name for p in raw.glob("BT*/rtumorseg_manual_correction.nii.gz")):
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
