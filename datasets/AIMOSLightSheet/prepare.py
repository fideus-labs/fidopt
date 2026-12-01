"""AIMOS light-sheet: one folder a pair of mice, from the archive of Harvard Dataverse doi:10.7910/DVN/LL3C1R (version 1.1),
AIMOS_LSFM.tar.gz (378 MB, md5 16ce14471ceed7e3af934f3e4670e5c1), served without an account.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The archive is downloaded whole to RAW/AIMOS_LSFM.tar.gz when it is not there and checked against its MD5; the files
of the mice asked for are unpacked beside it (RAW/mouse_1/...).

The archive holds mouse_1 to mouse_15, one whole-body light-sheet scan of one cleared mouse each, cropped from the head
to the hips: scan_native.nii.gz (the tissue's auto-fluorescence), scan_pi.nii.gz (propidium iodide, the cell nuclei,
the same scan at another wavelength), GT.nii.gz (the six organs drawn by hand, labels.txt: brain 1, heart 2, lung 3,
liver 4, kidney 5, spleen 6) and preview.png. A mouse's image is its native scan, its labels GT.nii.gz, both as stored;
the PI scan and the preview are not used.

The files give no voxel size (1 x 1 x 1, no unit). The spacing is set to 0.12 mm: the finest of the resolutions at
which the paper processes the light-sheet scans (its source data for Supplementary Fig. 1a: 120, 240, 480 and 960 µm a
voxel; dataset.json says why). Nothing else is changed: the values, the grid and its axes are the files'.

The mice are put in the order of sha256("2026:AIMOSLightSheet:<mouse>") and paired two by two in that order, the first
fixed; the fifteenth mouse is left out. A case is a pair, <fixed>_<moving> (mouse_10_mouse_1); the pool is the seven.
"""
import hashlib
import json
import sys
import tarfile
from pathlib import Path

import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import download_file

URL = "https://dataverse.harvard.edu/api/access/datafile/3796610"
MD5 = "16ce14471ceed7e3af934f3e4670e5c1"
SPACING = (0.12, 0.12, 0.12)  # mm

mice = sorted((f"mouse_{n}" for n in range(1, 16)), key=lambda m: hashlib.sha256(f"2026:AIMOSLightSheet:{m}".encode()).hexdigest())
pairs = {f"{fixed}_{moving}": (fixed, moving) for fixed, moving in zip(mice[::2], mice[1::2])}
if sys.argv[1] == "--pool":
    for name in pairs:
        (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
names = sys.argv[3:] or info["cases"] + info["development"]
files = {f"{mouse}/{file}" for name in names for mouse in pairs[name] for file in ("scan_native.nii.gz", "GT.nii.gz")}
with tarfile.open(download_file(raw / "AIMOS_LSFM.tar.gz", URL, MD5)) as archive:
    for member in archive:
        if member.name in files:
            archive.extract(member, raw, filter="data")
for name in names:
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    for side, mouse in zip(("fixed", "moving"), pairs[name]):
        for kind, file in (("native", "scan_native.nii.gz"), ("labels", "GT.nii.gz")):
            image = sitk.ReadImage(str(raw / mouse / file))
            image.SetSpacing(SPACING)
            sitk.WriteImage(image, str(folder / f"{side}_{kind}.nii.gz"), True)
    print(name, flush=True)
