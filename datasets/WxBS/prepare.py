"""WxBS: one folder a pair of photographs, from the dataset's archive (WxBS_v1.1.zip, 41.8 MB, md5
66da037e7d20487e86db147307615870 as the dataset's loader in wxbs-benchmark gives it, sha256
16520e5da541f3eeea2ef6ed44f208e2df7fe17ad3c2e5630ceb345baf0f098e, from cmp.felk.cvut.cz/wbs/datasets/WxBS_v1.1.zip).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The archive is downloaded whole to RAW/WxBS_v1.1.zip when it is not there and checked against that MD5; --pool reads
only its list of members, by HTTP ranges, and checks its size. The pool is the 25 cases below. Needs requests.

Image 01 of a pair is the fixed image, image 02 the moving one, as the dataset orders them. Each is written as
delivered, its colour pixels decoded once from the PNG or JPEG (ITK's own libpng and libjpeg, SimpleITK 2.5.6), with a
spacing of 1: three of the JPEG files carry a density of 72 dpi, which ITK reads as a pixel of 0.35 mm, the others none,
and a photograph has no pixel size, so every distance is in pixels. The correspondences of a pair (corrs.txt: x, y in
image 01, then x, y in image 02, in pixels from the centre of the first pixel, as pixelstitch records a click on a
matplotlib image) are split into one file per image. The third image of WGLBS/maidan (03.png) has no correspondences
and is not used.

The five WGSBS pairs set a thermal image against a visible photograph, another pair of modalities: they are left out.
The 29 visible pairs show 25 scenes: kyiv_dolltheater and kyiv_dolltheater2 share an image, and three scenes are in two
pairs without a shared file (the same views, seen by eye). One pair is kept from each scene, the first in the order of
sha256("2026:WxBS:<case>"), so that no two cases show one scene: 25 cases, named <category>_<pair>.
"""
import hashlib
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import download_file, open_zip

URL = "https://cmp.felk.cvut.cz/wbs/datasets/WxBS_v1.1.zip"
SIZE = 41817638
MD5 = "66da037e7d20487e86db147307615870"

SAME_SCENE = [{"WGALBS_kyiv_dolltheater", "WGALBS_kyiv_dolltheater2"},  # 01.jpg of the first is 02.jpg of the second
              {"WGABS_kyiv", "WLABS_kyiv"}, {"WGLBS_ministry", "WLABS_ministry"}, {"WGALBS_submarine", "WGALBS_submarine2"}]

if sys.argv[1] == "--pool":
    archive = open_zip(URL)
    if archive.fp.raw.size != SIZE:
        raise SystemExit("WxBS_v1.1.zip is not the archive pinned")
else:
    archive = zipfile.ZipFile(download_file(Path(sys.argv[1]) / "WxBS_v1.1.zip", URL, MD5))
out = Path(sys.argv[2])
names = archive.namelist()
cases = {n[:-len("/corrs.txt")].replace("/", "_"): n[:-len("/corrs.txt")] for n in names
         if n.endswith("/corrs.txt") and not n.startswith("WGSBS/")}
order = lambda case: hashlib.sha256(f"2026:WxBS:{case}".encode()).hexdigest()
for scene in SAME_SCENE:
    for case in sorted(scene, key=order)[1:]:
        del cases[case]
if sys.argv[1] == "--pool":
    for case in cases:
        (out / case).mkdir(parents=True, exist_ok=True)
    sys.exit()
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
with tempfile.TemporaryDirectory(dir=sys.argv[1]) as tmp:
    for case in sys.argv[3:] or info["cases"] + info["development"]:
        pair = cases[case]
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        for side, index in (("fixed", "01"), ("moving", "02")):
            name = next(n for n in names if n.startswith(f"{pair}/{index}."))
            raw = Path(tmp) / Path(name).name
            raw.write_bytes(archive.read(name))
            photo = sitk.ReadImage(str(raw))
            photo.SetSpacing((1.0, 1.0))
            sitk.WriteImage(photo, str(folder / f"{side}.nii.gz"), True)
        points = np.loadtxt(archive.read(f"{pair}/corrs.txt").decode().splitlines(), ndmin=2)
        np.savetxt(folder / "fixed_points.txt", points[:, :2], fmt="%.17g")
        np.savetxt(folder / "moving_points.txt", points[:, 2:], fmt="%.17g")
        print(case, flush=True)
