"""SHGBF: one folder a tissue microarray core, its SHG image (fixed) and its bright-field image (moving), from the four
archives of Zenodo record 3874362 (TrainSet.zip, Validation1Set.zip, Validation2Set.zip, TestSet.zip, 577 MB in all).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The archives are read by HTTP ranges, their sizes checked against the ones pinned (SIZES): the two TIFFs of a core
asked for are copied to RAW under their names in the archive (a file already there is not downloaded again).

Each core of the release is one case, named as the release names it, its slide then its place on the slide (1B_A5).
TrainSet, Validation1Set and Validation2Set hold <core>_SHG.tif and <core>_BF.tif; TestSet holds the same pair as
R_<core>_SHG.tif and R_<core>_BF.tif (the reference images), and T_<core>_*.tif, both images turned and shifted by the
release's random rigid move, which the corpus does not use. Two cores are left out: the SHG images of 1B_L10 and 2B_H10
hold no tissue, only the detector's noise and a speck, so for a registration their image is missing. The pool is the
204 others, listed from the archives' members. Each image is written as delivered, the SHG image on 8 bits, the
bright-field image in colour, 8 bits of red, green and blue, with a spacing of 1: the TIFFs carry the default 72 dpi,
which ITK reads as a pixel of 0.35 mm, and the release gives no pixel size, so every distance is in pixels. Uses
SimpleITK and requests.

The release delivers each pair aligned by hand, yet on the cores built the bright-field image lies a few pixels off its
SHG image: fidopt build gives each pair its starting translation from the intensities (dataset.json, "alignment")
before the known deformation.
"""
import json
import sys
from pathlib import Path

import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL = "https://zenodo.org/api/records/3874362/files/{}/content"
SIZES = {"TrainSet.zip": 67639748, "Validation1Set.zip": 42376462, "Validation2Set.zip": 11352059, "TestSet.zip": 455836110}
EMPTY = ("1B_L10", "2B_H10")  # SHG images without tissue (see above)

shgs = {}  # core: (its archive, its SHG image's member)
for name, size in SIZES.items():
    archive = open_zip(URL.format(name))
    if archive.fp.raw.size != size:
        raise SystemExit(f"{name} is not the archive pinned")
    for member in archive.namelist():
        file = member.rsplit("/", 1)[-1]
        core = file.removeprefix("R_").removesuffix("_SHG.tif")
        if file.endswith("_SHG.tif") and not file.startswith("T_") and core not in EMPTY:
            shgs[core] = (archive, member)

if sys.argv[1] == "--pool":
    for core in shgs:
        (Path(sys.argv[2]) / core).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for core in sys.argv[3:] or info["cases"] + info["development"]:
    archive, shg = shgs[core]
    (out / core).mkdir(parents=True, exist_ok=True)
    for side, member in (("fixed", shg), ("moving", shg.replace("_SHG.tif", "_BF.tif"))):
        path = raw / member
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.with_name(path.name + ".part").write_bytes(archive.read(member))
            path.with_name(path.name + ".part").rename(path)
        image = sitk.ReadImage(str(path))
        image.SetSpacing((1.0, 1.0))
        sitk.WriteImage(image, str(out / core / f"{side}.nii.gz"), True)
    print(core, flush=True)
