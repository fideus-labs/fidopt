"""Kartasalo 3D histology: one folder a pair of adjacent sections, from the supplementary data of Kartasalo et al.,
Bioinformatics 2018 (Fairdata, urn:nbn:fi:csc-kata20170705131652639702, CC BY 4.0).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The archive is one zip, SupplementaryData_A_comparison_of_reconstruction_algorithms_for_3D_histology.zip
(63,791,584,499 bytes, sha256 a40cf09ee4b66e9865e75ca15234b2906bc8a71a62bf78670fc1c653b7c6ce24), downloaded without an
account: a POST of {"cr_id": "c76335fa-cdcf-4ddc-ab1c-1882bad82861", "file": "/A_comparison_of_reconstruction_algorithms_
for_3D_histology/SupplementaryData_A_comparison_of_reconstruction_algorithms_for_3D_histology.zip"} to
https://etsin.fairdata.fi/api/download/authorize returns a download link valid three days. The server ignores HTTP
ranges, so the archive is downloaded whole to RAW when it is not there (put it there by hand to skip that) and its
SHA-256 checked; the members a case needs, the four fiducialcoordinates_*.txt and its sections, liver/NNN.tif and
prostate/NNN.tif under Data_to_IDA/, are unpacked into RAW/Data_to_IDA/. Needs SimpleITK, numpy and requests.

A case is a pair of adjacent sections of one block, the earlier section fixed, the next one moving, named
<block>_<fixed>_<moving>. Pairs of one block are not independent, so the pool holds ten pairs a block, spread evenly
through it, none sharing a section: the pairs that start at sections 1, 27, ..., 235 of the prostate's 260 (every 26th)
and at sections 1, 6, ..., 46 of the liver's 47 (every 5th). Each section is written as delivered, its 8-bit red,
green and blue decoded once by SimpleITK from the TIFF (PackBits), as an uncompressed MetaImage, which fidopt reads by
blocks, at the paper's pixel size of 0.46 µm (the TIFFs say 72 dpi); a pixel's value sits at its centre, the first at 0.

The landmarks are observer 1's, one x y row a point in pixels of its own image, as the archive gives them: the columns
"Fiducial<k> Y" and "X" are the row and the column, in MATLAB's convention (the centre of the first pixel at 1). The
liver files give the four laser holes of each section, one row a section; the prostate files the four nuclei of each
pair, one row a pair, first in the earlier section (Y1, X1), then in the next (Y2, X2). Observer 2's points measure the
truth's own error (the descriptor's notes) and are not written.
"""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session

PIXEL = 0.46  # µm, "scanned at 20x (pixel size 0.46 µm)", Kartasalo et al. 2018, section 2.1
POOL = [("prostate", k) for k in range(1, 260, 26)] + [("liver", k) for k in range(1, 47, 5)]
NAME = "SupplementaryData_A_comparison_of_reconstruction_algorithms_for_3D_histology.zip"
SHA256 = "a40cf09ee4b66e9865e75ca15234b2906bc8a71a62bf78670fc1c653b7c6ce24"
AUTHORIZE = "https://etsin.fairdata.fi/api/download/authorize"
FILE = {"cr_id": "c76335fa-cdcf-4ddc-ab1c-1882bad82861", "file": f"/A_comparison_of_reconstruction_algorithms_for_3D_histology/{NAME}"}

if sys.argv[1] == "--pool":
    for block, k in POOL:
        (Path(sys.argv[2]) / f"{block}_{k:03d}_{k + 1:03d}").mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
archive = raw / NAME
if not archive.exists():
    raw.mkdir(parents=True, exist_ok=True)
    session = _session()
    link = session.post(AUTHORIZE, json=FILE, timeout=300)
    link.raise_for_status()
    with session.get(link.json()["url"], stream=True, timeout=600) as reply, open(raw / f"{NAME}.part", "wb") as part:
        reply.raise_for_status()
        for chunk in reply.iter_content(1 << 22):
            part.write(chunk)
    (raw / f"{NAME}.part").replace(archive)
with archive.open("rb") as stream:
    if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
        raise SystemExit(f"{archive}: not the archive pinned")
files = zipfile.ZipFile(archive)
rows = {block: {line.split("\t")[0]: np.array(line.split("\t")[1:17 if block == "prostate" else 9], float)
                for line in files.read(f"Data_to_IDA/fiducialcoordinates_{block}_observer1.txt").decode().splitlines()[1:]}
        for block in ("prostate", "liver")}
for name in sys.argv[3:] or info["cases"] + info["development"]:
    block, *sections = name.split("_")
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    for side, section in zip(("fixed", "moving"), sections):
        image = sitk.ReadImage(files.extract(f"Data_to_IDA/{block}/{section}.tif", raw))
        for key in image.GetMetaDataKeys():  # the TIFF's tags, which a MetaImage header cannot hold whole
            image.EraseMetaData(key)
        image.SetSpacing((PIXEL, PIXEL))
        sitk.WriteImage(image, str(folder / f"{side}.mha"), False)
        del image
    yx = {"fixed": rows[block][f"{sections[0]}.tif"][:8], "moving": rows[block][f"{sections[1]}.tif"][:8]} if block == "liver" else \
        {"fixed": rows[block][f"{sections[0]}.tif"][:8], "moving": rows[block][f"{sections[0]}.tif"][8:]}
    for side, values in yx.items():
        np.savetxt(folder / f"{side}_points.txt", values.reshape(4, 2)[:, ::-1], fmt="%.6f")
    print(folder.name, flush=True)
