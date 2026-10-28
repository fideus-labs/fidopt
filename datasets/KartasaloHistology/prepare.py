"""Kartasalo 3D histology: one folder a pair of adjacent sections, from the supplementary data of Kartasalo et al.,
Bioinformatics 2018 (Fairdata, urn:nbn:fi:csc-kata20170705131652639702, CC BY 4.0).

    python prepare.py RAW OUT      RAW holds the archive's Data_to_IDA/ folder, unpacked: the four
                                   fiducialcoordinates_*.txt and the sections of the cases, liver/NNN.tif, prostate/NNN.tif

The archive is one zip, SupplementaryData_A_comparison_of_reconstruction_algorithms_for_3D_histology.zip
(63,791,584,499 bytes, sha256 a40cf09ee4b66e9865e75ca15234b2906bc8a71a62bf78670fc1c653b7c6ce24), downloaded without an
account: a POST of {"cr_id": "c76335fa-cdcf-4ddc-ab1c-1882bad82861", "file": "/A_comparison_of_reconstruction_algorithms_
for_3D_histology/SupplementaryData_A_comparison_of_reconstruction_algorithms_for_3D_histology.zip"} to
https://etsin.fairdata.fi/api/download/authorize returns a download link valid three days. The server ignores HTTP
ranges: the archive comes whole, its members in order (the landmark files first, then the sections), so the members a
build needs can be kept as the archive streams past, or the archive downloaded and `unzip`ped for them.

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
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

PIXEL = 0.46  # µm, "scanned at 20x (pixel size 0.46 µm)", Kartasalo et al. 2018, section 2.1
POOL = [("prostate", k) for k in range(1, 260, 26)] + [("liver", k) for k in range(1, 47, 5)]

raw, out = Path(sys.argv[1]) / "Data_to_IDA", Path(sys.argv[2])
rows = {block: {line.split("\t")[0]: np.array(line.split("\t")[1:17 if block == "prostate" else 9], float)
                for line in (raw / f"fiducialcoordinates_{block}_observer1.txt").read_text().splitlines()[1:]}
        for block in ("prostate", "liver")}
for block, k in POOL:
    sections = [f"{k:03d}", f"{k + 1:03d}"]
    if not all((raw / block / f"{s}.tif").exists() for s in sections):
        continue
    folder = out / f"{block}_{sections[0]}_{sections[1]}"
    folder.mkdir(parents=True, exist_ok=True)
    for side, section in zip(("fixed", "moving"), sections):
        image = sitk.ReadImage(str(raw / block / f"{section}.tif"))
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
