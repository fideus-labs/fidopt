"""Optical to SAR (SpaceNet 9 and BRIGHT): one folder a pair, read from the providers' archives by HTTP ranges, without
unpacking them.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The pool is the six pairs of CASES. Only the members of the pairs asked for are read, nothing to RAW: each archive's
size is checked against the one pinned (ARCHIVES), and zipfile checks each member's CRC.
SpaceNet 9: train.zip (400,854,749 bytes), anonymous at
https://spacenet-dataset.s3.amazonaws.com/spacenet/SN9_cross-modal/train.zip. Its three training pairs are the only
ones whose tie points are public (the two public test pairs come without them, the private test pair is not
released): gaziantep01 is 02_*_train_01 (section 1 of AOI 2 in the paper's table II), gaziantep02 is 02_*_train_02
(section 3), adiyaman01 is 03_*_train_01 (section 1 of AOI 3).
BRIGHT: the UMIM archives of https://huggingface.co/datasets/Kullervo/BRIGHT (ungated; 1.9 GB) at commit 46f202d, whose
LFS ids are their sha256 (cbf31af3424c4f793eefde5fe197f1d21bde3bb482f0e5eddac5a1a6ffb490d0,
2a51329186519ade9d38d9db24e8b1ce948da162a86687a1c6769127e0886cfe,
de11ca96901558b37eb0757ade511e7662fd5b2b67a4ca24ce1270d5f60b81f0): noto, bata and lapalma.

The optical image is the fixed image and the SAR image the moving one, as both providers register the SAR image to the
optical one. Each is written as delivered, its 8-bit pixels (red, green and blue, or the one SAR band) decoded once by
SimpleITK from the GeoTIFF, as an uncompressed MetaImage, which fidopt reads by blocks, with the GeoTIFF's pixel size
as its spacing. Both images of a pair are in one UTM projection (checked here). The corpus's world frame is that map,
in metres east and south of the optical image's top-left corner: x = easting - E0, y = N0 - northing. The image axes
are then the world axes, as OME-Zarr needs (it keeps no direction), and the coordinates stay small: NIfTI keeps an
origin in 32 bits, a quarter of a metre at a northing of 4,000 km. A pixel's value sits at its centre (PixelIsArea).

The points, one x y row a point, in pixels of their own image, 0 the centre of the first pixel: SpaceNet 9's tie
points (optical_col, optical_row and sar_col, sar_row, the pixel each point was placed in, placed at its centre);
BRIGHT's control points, a QGIS georeferencer file in metres of the projection (mapX, mapY on the optical image,
sourceX, sourceY on the SAR image before registration, as BRIGHT's calculate_offset.m reads them), turned into each
image's pixels through its own georeference. All points are kept: every one lies inside its image and every BRIGHT
point is enabled.
"""
import csv
import io
import json
import os
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

HF = "https://huggingface.co/datasets/Kullervo/BRIGHT/resolve/46f202d9520cb0844a6ca4679d016d0d27a6d58c/"
ARCHIVES = {  # archive: URL, bytes
    "train.zip": ("https://spacenet-dataset.s3.amazonaws.com/spacenet/SN9_cross-modal/train.zip", 400854749),
    "umim_noto_earthquake.zip": (HF + "umim_noto_earthquake.zip", 410707348),
    "umim_bata_explosion.zip": (HF + "umim_bata_explosion.zip", 652147860),
    "umim_spain_volcano.zip": (HF + "umim_spain_volcano.zip", 803951748),
}
BRIGHT = {"noto": "noto_earthquake/Noto_Earthquake_20240101_AOI01A_", "bata": "bata_explosion/Bata_Explosion_20210307_AOI01A_",
          "lapalma": "spain_volcano/Spain_Volcano_20210915_AOI01A_"}
CASES = {  # case: archive, optical image, SAR image, points
    **{case: ("train.zip", f"train/{aoi}_optical_train_{k}.tif", f"train/{aoi}_sar_train_{k}.tif", f"train/{aoi}_tiepoints_train_{k}.csv")
       for case, aoi, k in (("gaziantep01", "02", "01"), ("gaziantep02", "02", "02"), ("adiyaman01", "03", "01"))},
    **{case: (f"umim_{stem.split('/')[0]}.zip", f"umim_{stem}pre_disaster.tif",
              f"umim_{stem}post_disaster{'' if case == 'lapalma' else '_before_registration'}.tif", f"umim_{stem}manual_control_point.txt")
       for case, stem in BRIGHT.items()},
}


def georeference(path: str) -> tuple[np.ndarray, np.ndarray, int]:
    """A GeoTIFF's pixel size, the map coordinates of its top-left corner and its projection (EPSG), from the tags of
    its first image directory: ModelPixelScale, ModelTiepoint and the GeoKey directory."""
    with open(path, "rb") as stream:
        order = {b"II": "<", b"MM": ">"}[stream.read(2)]
        if struct.unpack(order + "H", stream.read(2))[0] != 42:
            raise SystemExit(f"{path}: not a classic TIFF")
        stream.seek(struct.unpack(order + "I", stream.read(4))[0])
        tags = {}
        for _ in range(struct.unpack(order + "H", stream.read(2))[0]):
            tag, kind, count, offset = struct.unpack(order + "HHII", stream.read(12))
            if tag in (33550, 33922, 34735):  # doubles, doubles, shorts: always too long to sit in the entry
                here, code = stream.tell(), "d" if kind == 12 else "H"
                stream.seek(offset)
                tags[tag] = struct.unpack(order + code * count, stream.read(struct.calcsize(code) * count))
                stream.seek(here)
    keys = tags[34735]
    keys = {key: value for key, where, value in zip(keys[4::4], keys[5::4], keys[7::4]) if where == 0}
    if tags[33922][:3] != (0, 0, 0) or keys[1025] != 1:  # the tie point is the corner of the first pixel
        raise SystemExit(f"{path}: not tied at the corner of its first pixel (PixelIsArea)")
    return np.array(tags[33550][:2]), np.array(tags[33922][3:5]), keys[3072]


if sys.argv[1] == "--pool":
    for case in CASES:
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()
out = Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
for case in sys.argv[3:] or info["cases"] + info["development"]:
    archive, optical, sar, points = CASES[case]
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    geo = {}
    # expires: the Hub answers with a signed link that expires (S3 answers itself)
    with open_zip(ARCHIVES[archive][0], expires=600) as members, tempfile.TemporaryDirectory(dir=out) as tmp:
        if members.fp.raw.size != ARCHIVES[archive][1]:
            raise SystemExit(f"{archive} is not the archive pinned")
        for side, member in (("fixed", optical), ("moving", sar)):
            path = members.extract(member, tmp)
            geo[side] = size, corner, epsg = georeference(path)
            reference = geo["fixed"][1]
            image = sitk.ReadImage(path)
            os.remove(path)
            for key in image.GetMetaDataKeys():  # the TIFF's tags, which a MetaImage header cannot hold whole
                image.EraseMetaData(key)
            image.SetSpacing(size.tolist())
            image.SetOrigin([corner[0] - reference[0] + size[0] / 2, reference[1] - corner[1] + size[1] / 2])
            sitk.WriteImage(image, str(folder / f"{side}.mha"), False)
            del image
        text = members.read(points).decode("latin-1")  # BRIGHT's projection names a degree sign in another encoding
    if geo["fixed"][2] != geo["moving"][2]:
        raise SystemExit(f"{case}: the two images are in two projections")
    if points.endswith(".csv"):  # SpaceNet 9: the pixel of each tie point in each image, row and column from 0
        rows = list(csv.DictReader(io.StringIO(text)))
        pixels = {"fixed": [[float(r["optical_col"]), float(r["optical_row"])] for r in rows],
                  "moving": [[float(r["sar_col"]), float(r["sar_row"])] for r in rows]}
    else:  # BRIGHT: the projection on the first line, then mapX,mapY,sourceX,sourceY,enable,dX,dY,residual
        if f'ID["EPSG",{geo["fixed"][2]}]]' not in text.splitlines()[0]:
            raise SystemExit(f"{case}: the points are in another projection than the images")
        values = np.loadtxt(io.StringIO(text), delimiter=",", skiprows=2, usecols=range(5), ndmin=2)
        if not values[:, 4].all():
            raise SystemExit(f"{case}: a disabled point")
        pixels = {side: np.column_stack([(values[:, c] - geo[side][1][0]) / geo[side][0][0] - 0.5,
                                         (geo[side][1][1] - values[:, c + 1]) / geo[side][0][1] - 0.5])
                  for side, c in (("fixed", 0), ("moving", 2))}
    for side, rows in pixels.items():
        np.savetxt(folder / f"{side}_points.txt", rows, fmt="%.17g")
    print(case, len(pixels["fixed"]), "points", flush=True)
