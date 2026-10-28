"""Human Bony Labyrinth: one folder a specimen, from its zip on Zenodo (zenodo.org/records/3355272, <ID>.zip).

    python prepare.py ZIPS OUT [F01 ...]

ZIPS holds the specimens' zips (all of them, or the ones named). Each zip holds the clinical CT and the micro-CT,
co-registered by the provider, each with its label of the bony labyrinth, and a descriptor (<ID>_DESC.json) with five
landmarks in world coordinates. The images and labels are copied as they are, without the ID in their names:
CT_RAW.nii, CT_LABELS.nii, uCT_RAW.nii, uCT_LABELS.nii.

The landmarks (RW, C, A, OW, V, in that order) are written to landmarks.txt, one x y z row a point, in millimetres
along the ITK (LPS) axes: the descriptor gives them along RAS axes, so x and y change sign (with the signs as given they
fall outside the images; changed, the round window, the helicotrema and the vestibule fall inside both labels). One
set serves both images, which share one frame. Only the standard library is needed.
"""
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

zips, out = Path(sys.argv[1]), Path(sys.argv[2])
for path in [zips / f"{name}.zip" for name in sys.argv[3:]] or sorted(zips.glob("*.zip")):
    name, archive = path.stem, zipfile.ZipFile(path)
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    for item in archive.namelist():
        match = re.fullmatch(rf"{name}/(u?CT)/{name}_u?CT_(RAW|LABELS|LABLES)\.nii", item)  # F08 spells its CT label LABLES
        if match:
            with archive.open(item) as source, open(folder / f"{match[1]}_{match[2].replace('LABLES', 'LABELS')}.nii", "wb") as target:
                shutil.copyfileobj(source, target, 1 << 24)
    landmarks = json.loads(archive.read(f"{name}/{name}_DESC.json"))["LANDMARKS"]
    (folder / "landmarks.txt").write_text("".join(f"{-x!r} {-y!r} {z!r}\n" for x, y, z in (landmarks[k] for k in ("RW", "C", "A", "OW", "V"))))
    print(name, flush=True)
