"""Human Bony Labyrinth: one folder a specimen, from its zip on Zenodo (zenodo.org/records/3355272, version 1.0,
<ID>.zip).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A case is a specimen's ID, F01 to F15 and T01 to T08; the pool is the 23. Its zip (20 to 50 MB) is downloaded whole
to RAW/<ID>.zip when it is not there, and checked against the MD5 the record gives. Each zip holds the clinical CT and
the micro-CT, co-registered by the provider, each with its label of the bony labyrinth, and a descriptor
(<ID>_DESC.json) with five landmarks in world coordinates. The images and labels are copied as they are, without the ID
in their names: CT_RAW.nii, CT_LABELS.nii, uCT_RAW.nii, uCT_LABELS.nii.

The landmarks (RW, C, A, OW, V, in that order) are written to landmarks.txt, one x y z row a point, in millimetres
along the ITK (LPS) axes: the descriptor gives them along RAS axes, so x and y change sign (with the signs as given they
fall outside the images; changed, the round window, the helicotrema and the vestibule fall inside both labels). One
set serves both images, which share one frame. Needs requests.
"""
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import download_file

URL = "https://zenodo.org/api/records/3355272/files/{}.zip/content"
MD5 = {"F01": "52f9f4f5bc8ea6a76015f0936d74afb3", "F02": "f6bac853ef9acd4b4e5e9ada1e871a3a",
       "F03": "c16699fd678f548906f4bbdb8f89b8ca", "F04": "7d6ff2135a943d83ca1ff4fe2c5e29fe",
       "F05": "5041b4cdb98dfe0506a0388ad9667e85", "F06": "88d27ccf89d1368ef34067307637d2ac",
       "F07": "5c71fee6ff1d4f5b2e0d13f1c55532b7", "F08": "2ce2e84213312846e796e5928e36a8f5",
       "F09": "467e79345593d8176e93845681ea8f22", "F10": "d63ae0beb8a232f685069f89439c982a",
       "F11": "db2b480b41f9882b1758be0b9bbec928", "F12": "29aa6c9e9d731f03a83983bf4153d88c",
       "F13": "8be729377dec3e0c47ea0435041421ee", "F14": "3072f6b8adf060f13edcf9735d97cf9f",
       "F15": "5b99e980d348426d9c7d06a158fec605", "T01": "d200436a8dd84946817a660c1db6b299",
       "T02": "5df4203ec28ecd07cc5c6183c6c8c127", "T03": "1ee9e25a2fdadb3cadeed0bc8a2e0703",
       "T04": "b6d27787bafe0ebb2d518b60afcb24f5", "T05": "e21291a65aca907ae09793df00e79ea5",
       "T06": "4e9ceef1b3d30201e2c926a4df0a4fd9", "T07": "5002cece2ab7ced286e3aa89204eeb0e",
       "T08": "833b01da440305cc17e9375072036cfc"}

if sys.argv[1] == "--pool":
    for name in MD5:
        (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
for name in sys.argv[3:] or info["cases"] + info["development"]:
    archive = zipfile.ZipFile(download_file(raw / f"{name}.zip", URL.format(name), MD5[name]))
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
