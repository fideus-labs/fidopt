"""ORION colorectal cancer (Lin, Chen, Campton et al. 2023; the public bucket s3://lin-2023-orion-crc, no account):
one folder a specimen, a square of its H&E (the source) and the same square of the Hoechst channel of its
immunofluorescence image (the target).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The pool is the bucket's 40 specimens (CRC01 to CRC40; CRC33 is its first piece, CRC33_01). The descriptor's are the 20
that OrionCRC leaves, its draw holding OrionCRC's out: OrionCRC's moving image is its specimens' Hoechst under a known
warp, so none of its specimens, nor another square of one, is a case here. The files are pinned by their ETag (a file
that changed refuses to read): in source.json for the descriptor's specimens, from the bucket's listing for another;
nothing is written to RAW. The square of a specimen is drawn as OrionCRC draws its own (datasets/OrionCRC/prepare.py),
the generator seeded by "2026:OrionCRC_HEIF_Syn:<case>": on the H&E's sixth pyramid level, every square of 2048 pixels
on a grid of 1024 whose tissue covers 80% of it is a candidate, drawn among until the nuclei of the two stains agree (a
correlation of 0.3 or more); source.json holds the squares, checked here. The H&E was stained after the fluorescence
scan, on the same section, and registered onto it by the authors (palom; "-registered.ome.tif"): the two share one pixel
grid, 0.325 µm a pixel, and the square is read at the same pixels on both, by HTTP range requests. Nothing is resampled.

- image.mha: the H&E, three 8-bit components a pixel, as stored.
- target.mha: Hoechst (channel 0 of 19), 16-bit, as stored.
- mask.mha: the tissue of the H&E (a pixel with colour: max - min over red, green, blue above 20, mean under 235).
All three carry the pixel size and the square's place in the slide.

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

BUCKET, SIZE = "https://lin-2023-orion-crc.s3.amazonaws.com/", 2048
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
        levels = he.series[0].levels
        assert fluorescence.series[0].levels[0].shape == (19, *levels[0].shape[:2]), case
        assert "Hoechst" in fluorescence.ome_metadata.split("<Channel", 2)[1], case
        pixels = tifffile.xml2dict(he.ome_metadata)["OME"]["Image"]["Pixels"]
        assert pixels["PhysicalSizeXUnit"] == pixels["PhysicalSizeYUnit"] == "µm", case
        spacing = [float(pixels["PhysicalSizeX"]), float(pixels["PhysicalSizeY"])]
        covered = np.pad(tissue(levels[5].asarray()).astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        candidates = [(32 * (x - 32), 32 * (y - 32)) for y in range(32, covered.shape[0] - 33, 32) for x in range(32, covered.shape[1] - 33, 32)
                      if covered[y + 32, x + 32] - covered[y - 32, x + 32] - covered[y + 32, x - 32] + covered[y - 32, x - 32] >= 0.8 * 64 ** 2]
        seed = int.from_bytes(hashlib.sha256(f"2026:OrionCRC_HEIF_Syn:{case}".encode()).digest()[:8], "little")
        rng, native, stain = np.random.default_rng(seed), zarr.open(he.series[0].aszarr(level=0), mode="r"), zarr.open(fluorescence.series[0].aszarr(level=0), mode="r")
        for draw in range(1, 11):
            x, y = candidates[rng.integers(len(candidates))]
            rgb, hoechst = native[y:y + SIZE, x:x + SIZE], stain[0, y:y + SIZE, x:x + SIZE]
            if (agreement := same_tissue(rgb, hoechst)) >= 0.3:
                break
        else:
            raise SystemExit(f"{case}: no square shows the same tissue on both images")
    assert [x, y] == pin.get("roi", [x, y]), f"{case}: the draw gives {[x, y]}, source.json {pin['roi']}"
    assert rgb.shape == (SIZE, SIZE, 3) and rgb.dtype == np.uint8 and hoechst.shape == (SIZE, SIZE) and hoechst.dtype == np.uint16, case
    inside = tissue(rgb)
    folder = Path(sys.argv[2]) / case
    folder.mkdir(parents=True, exist_ok=True)
    for name, array in (("image", rgb), ("target", hoechst), ("mask", inside.astype(np.uint8))):
        image = sitk.GetImageFromArray(array, isVector=array.ndim == 3)
        image.SetSpacing(spacing), image.SetOrigin([x * spacing[0], y * spacing[1]])
        sitk.WriteImage(image, str(folder / f"{name}.mha"))
    print(case, [x, y], f"draw {draw} of {len(candidates)} candidates, nuclei correlation {agreement:.2f}, tissue {inside.mean():.0%}, "
          f"Hoechst median {np.median(hoechst[inside]):.0f} in it, pixel {spacing} µm", flush=True)
