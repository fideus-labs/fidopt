"""ORION colorectal cancer (Lin, Chen, Campton et al. 2023; the public bucket s3://lin-2023-orion-crc, no account):
one folder a specimen, a square of its H&E and the same square of the Hoechst channel of its immunofluorescence image.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The bucket holds 41 whole slides of 40 specimens (data/CRC01/ to data/CRC40/; CRC33 was imaged as two pieces, of
which the first, CRC33_01, is read). For each, the 19-channel immunofluorescence image (47 to 114 GB) and the H&E of
the same section, stained after it and registered onto it by the authors (palom; "-registered.ome.tif"): the two
share one pixel grid, 0.325 µm a pixel. The pool is the 40 specimens. Nothing is downloaded whole, nothing to RAW: the
pixels of one square of 2048 are read by HTTP range requests, from the files pinned by their ETag (a file that changed
refuses to read): in source.json for the descriptor's specimens, from the bucket's listing for another.

The square of a specimen is drawn, not chosen: on the H&E's sixth pyramid level (32 times smaller), every square of
2048 pixels on a grid of 1024 whose tissue (a pixel with colour: max - min over red, green, blue above 20, mean under
235) covers 80% of it is a candidate, and a generator seeded by "2026:OrionCRC:<case>" draws among them until one shows
the same tissue on both images: the correlation of the two nuclear stains (the H&E's absorbance in red, the logarithm
of Hoechst, both band-passed between 1.5 and 12 pixels) is at least 0.3. The first draw holds for 19 of the 20
specimens; CRC21's fell beside a fold of the section, where the two scans do not show the same tissue (a correlation
of 0.00), and its next is kept (source.json holds the squares, checked here).

- fixed.mha: the H&E, three 8-bit components a pixel, as stored.
- moving.mha: Hoechst (channel 0), 16-bit, as stored. Both carry the pixel size and the square's place in the slide.
- landmarks.csv: 100 pixels (x,y, from 0) drawn among those of the tissue where Hoechst is above its 60th percentile,
  150 pixels or more from the border; the same points on both images, which the corpus's known warp then moves
  (dataset.json, "warp").

Needs SimpleITK, numpy, requests, tifffile, zarr and imagecodecs.
"""
import hashlib
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import Remote, _session

BUCKET = "https://lin-2023-orion-crc.s3.amazonaws.com/"
SIZE, MARGIN, POINTS = 2048, 150, 100
here = Path(__file__).parent
info, source = json.loads((here / "dataset.json").read_text()), json.loads((here / "source.json").read_text())

if sys.argv[1] == "--pool":
    for k in range(1, 41):
        (Path(sys.argv[2]) / f"CRC{k:02d}").mkdir(parents=True, exist_ok=True)
    sys.exit()

import tifffile  # the cases need tifffile and zarr, the pool does not
import zarr


def pinned(case: str) -> dict:
    """The specimen's two files and their ETag: source.json's, or the bucket's for a specimen it does not hold."""
    if case in source:
        return source[case]
    prefix = "data/CRC33_01/" if case == "CRC33" else f"data/{case}/"  # CRC33's first piece
    reply = _session().get(BUCKET, params={"list-type": 2, "prefix": prefix}, timeout=300)
    reply.raise_for_status()
    etags = dict(re.findall(r"<Key>([^<]*)</Key>.*?<ETag>&quot;([^&]*)&quot;</ETag>", reply.text))
    (he,), (fluorescence,) = [k for k in etags if k.endswith("-registered.ome.tif")], [k for k in etags if k.endswith(".ome.tiff")]
    return {"he": he, "he_etag": etags[he], "if": fluorescence, "if_etag": etags[fluorescence]}


def slide(key: str, etag: str) -> tifffile.TiffFile:
    remote = Remote(BUCKET + key)
    remote.session.headers["If-Match"] = f'"{etag}"'  # the file pinned, or no file
    return tifffile.TiffFile(io.BufferedReader(remote, 1 << 20))


def seeded(*parts) -> np.random.Generator:
    return np.random.default_rng(int.from_bytes(hashlib.sha256(":".join(parts).encode()).digest()[:8], "little"))


def tissue(rgb: np.ndarray) -> np.ndarray:
    return (rgb.max(2).astype(int) - rgb.min(2) > 20) & (rgb.mean(2) < 235)


def band(values: np.ndarray) -> np.ndarray:
    image = sitk.GetImageFromArray(values.astype(np.float32))
    out = sitk.GetArrayFromImage(sitk.DiscreteGaussian(image, 1.5 ** 2) - sitk.DiscreteGaussian(image, 12.0 ** 2, 97))
    return (out - out.mean()) / out.std()


def same_tissue(rgb: np.ndarray, hoechst: np.ndarray) -> float:
    """The correlation of the nuclei of the two images: 0 when they do not show the same tissue."""
    return float((band(-np.log((rgb[:, :, 0] + 1.0) / 256)) * band(np.log1p(hoechst))).mean())


for case in sys.argv[3:] or info["cases"] + info["development"]:
    pin = pinned(case)
    with slide(pin["he"], pin["he_etag"]) as he, slide(pin["if"], pin["if_etag"]) as fluorescence:
        levels, channels = he.series[0].levels, fluorescence.series[0].levels[0]
        assert channels.shape == (19, *levels[0].shape[:2]) and "Hoechst" in fluorescence.ome_metadata.split("<Channel", 2)[1], case
        pixels = tifffile.xml2dict(he.ome_metadata)["OME"]["Image"]["Pixels"]
        assert pixels["PhysicalSizeXUnit"] == pixels["PhysicalSizeYUnit"] == "µm", case
        spacing = [float(pixels["PhysicalSizeX"]), float(pixels["PhysicalSizeY"])]
        covered = np.pad(tissue(levels[5].asarray()).astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        candidates = [(32 * (x - 32), 32 * (y - 32)) for y in range(32, covered.shape[0] - 33, 32) for x in range(32, covered.shape[1] - 33, 32)
                      if covered[y + 32, x + 32] - covered[y - 32, x + 32] - covered[y + 32, x - 32] + covered[y - 32, x - 32] >= 0.8 * 64 ** 2]
        rng, native, stain = seeded("2026", "OrionCRC", case), zarr.open(he.series[0].aszarr(level=0), mode="r"), zarr.open(fluorescence.series[0].aszarr(level=0), mode="r")
        for draw in range(1, 11):
            x, y = candidates[rng.integers(len(candidates))]
            rgb, hoechst = native[y:y + SIZE, x:x + SIZE], stain[0, y:y + SIZE, x:x + SIZE]
            if (agreement := same_tissue(rgb, hoechst)) >= 0.3:
                break
        else:
            raise SystemExit(f"{case}: no square shows the same tissue on both images")
    assert [x, y] == pin.get("roi", [x, y]), f"{case}: the draw gives {[x, y]}, source.json {pin['roi']}"
    assert rgb.shape == (SIZE, SIZE, 3) and rgb.dtype == np.uint8 and hoechst.shape == (SIZE, SIZE) and hoechst.dtype == np.uint16, case
    folder = Path(sys.argv[2]) / case
    folder.mkdir(parents=True, exist_ok=True)
    for name, array in (("fixed", rgb), ("moving", hoechst)):
        image = sitk.GetImageFromArray(array, isVector=array.ndim == 3)
        image.SetSpacing(spacing), image.SetOrigin([x * spacing[0], y * spacing[1]])
        sitk.WriteImage(image, str(folder / f"{name}.mha"))
    inside = tissue(rgb) & (hoechst > np.percentile(hoechst, 60))
    inside[:MARGIN] = inside[-MARGIN:] = inside[:, :MARGIN] = inside[:, -MARGIN:] = False
    rows = np.argwhere(inside)
    np.savetxt(folder / "landmarks.csv", rows[seeded("2026", "OrionCRC", "points", case).choice(len(rows), POINTS, replace=False)][:, ::-1], fmt="%d", delimiter=",")
    print(case, [x, y], f"draw {draw} of {len(candidates)} candidates, nuclei correlation {agreement:.2f}, pixel {spacing} µm", flush=True)
