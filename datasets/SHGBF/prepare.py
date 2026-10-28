"""SHGBF: one folder a tissue microarray core, its SHG image (fixed) and its bright-field image (moving), from the four
archives of Zenodo record 3874362 (TrainSet.zip, Validation1Set.zip, Validation2Set.zip, TestSet.zip, 577 MB in all),
unpacked into one folder by any unzip tool.

    python prepare.py SOURCE OUT      SOURCE: the unpacked archives, TrainSet/, Validation1Set/, ..., TestSet/

Each core of the release is one case, named as the release names it, its slide then its place on the slide (1B_A5).
TrainSet, Validation1Set and Validation2Set hold <core>_SHG.tif and <core>_BF.tif; TestSet holds the same pair as
R_<core>_SHG.tif and R_<core>_BF.tif (the reference images), and T_<core>_*.tif, both images turned and shifted by the
release's random rigid move, which the corpus does not use. Two cores are left out: the SHG images of 1B_L10 and 2B_H10
hold no tissue, only the detector's noise and a speck, so for a registration their image is missing. Each image is
written as delivered, the SHG image on 8 bits, the bright-field image in colour, 8 bits of red, green and blue, with a
spacing of 1: the TIFFs carry the default 72 dpi, which ITK reads as a pixel of 0.35 mm, and the release gives no
pixel size, so every distance is in pixels. Uses SimpleITK.

The release delivers each pair aligned by hand, yet on the cores built the bright-field image lies a few pixels off its
SHG image: fidopt build gives each pair its starting translation from the intensities (dataset.json, "alignment")
before the known deformation.
"""
import sys
from pathlib import Path

import SimpleITK as sitk

source, out = Path(sys.argv[1]), Path(sys.argv[2])
for shg in sorted(source.rglob("*_SHG.tif")):
    if shg.name.startswith("T_"):
        continue
    core = shg.name.removeprefix("R_").removesuffix("_SHG.tif")
    if core in ("1B_L10", "2B_H10"):  # SHG images without tissue (see above)
        continue
    (out / core).mkdir(parents=True, exist_ok=True)
    for side, path in (("fixed", shg), ("moving", shg.with_name(shg.name.replace("_SHG.tif", "_BF.tif")))):
        image = sitk.ReadImage(str(path))
        image.SetSpacing((1.0, 1.0))
        sitk.WriteImage(image, str(out / core / f"{side}.nii.gz"), True)
    print(core, flush=True)
