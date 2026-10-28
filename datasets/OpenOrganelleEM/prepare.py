"""OpenOrganelle's ground-truth crops, FIB-SEM blocks of cells and tissues with every voxel labelled by hand: one
folder a crop, read from the open bucket s3://janelia-cosem-datasets (registry.opendata.aws/janelia-cosem).

    python prepare.py SOURCE OUT [CASE ...]

SOURCE is the bucket's URL (https://janelia-cosem-datasets.s3.amazonaws.com) or a local copy laid out the same way;
only the chunks of the crops asked for are read (a few megabytes a crop). A case is <volume>_<crop>, for
<volume>/<volume>.zarr/recon-1/labels/groundtruth/<crop> and its FIB-SEM volume .../recon-1/em/fibsem-uint8. By
default the 17 CASES below: one crop for each of the 17 volumes that have an eligible crop, the first of the volume's
eligible crops in the order of sha256("2026:OpenOrganelleEM:<case>").

A crop is eligible, and this script refuses one that is not, when
- its volume has the 8-bit FIB-SEM image in the bucket and the crop has the label map 'all', one class a voxel;
- a level of that map has the voxel size of the image's full resolution and lies on its grid (most crops were drawn
  at half the voxel size: their level s1, the provider's own reduction, is taken; a crop drawn on the image's voxels
  gives its s0), within the image and within 2^26 voxels;
- every class that makes up a structure of STRUCTURES is annotated in the crop (no voxel 'unknown' in the counts the
  provider stores with each class), and at least three of the structures are there.

image.nii.gz is the block of the FIB-SEM image the crop covers, 8-bit as stored; labels.nii.gz the crop's classes
merged into one label a structure (STRUCTURES: an organelle's membrane and lumen together, the nuclear envelope and
pores with the nucleus as in the provider's 'nuc'), every other class 0. Both carry the voxel size in nanometres and
the crop's place in its volume as the origin; the array axes z, y, x are the world axes. Nothing else is changed.
Needs SimpleITK, numpy, numcodecs and requests.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numcodecs
import numpy as np
import SimpleITK as sitk

CASES = ["jrc_cos7-1a_crop248", "jrc_cos7-1b_crop291", "jrc_ctl-id8-1_crop118", "jrc_fly-mb-1a_crop121", "jrc_fly-vnc-1_crop79",
         "jrc_hela-2_crop113", "jrc_hela-3_crop111", "jrc_jurkat-1_crop182", "jrc_macrophage-2_crop39", "jrc_mus-kidney_crop165",
         "jrc_mus-liver_crop137", "jrc_mus-liver-zon-1_crop279", "jrc_mus-liver-zon-2_crop376", "jrc_mus-nacc-1_crop115",
         "jrc_sum159-1_crop20", "jrc_sum159-4_crop219", "jrc_ut21-1413-003_crop198"]
#: label -> (structure, the provider's classes it is made of, by name and by their id in the map 'all')
STRUCTURES = {1: ("extracellular_space", {"ecs": 1}), 2: ("plasma_membrane", {"pm": 2}),
              3: ("mitochondria", {"mito_mem": 3, "mito_lum": 4, "mito_ribo": 5}), 4: ("golgi", {"golgi_mem": 6, "golgi_lum": 7}),
              5: ("vesicle", {"ves_mem": 8, "ves_lum": 9}), 6: ("endosome", {"endo_mem": 10, "endo_lum": 11}),
              7: ("lysosome", {"lyso_mem": 12, "lyso_lum": 13}), 8: ("lipid_droplet", {"ld_mem": 14, "ld_lum": 15}),
              9: ("endoplasmic_reticulum", {"er_mem": 16, "er_lum": 17, "eres_mem": 18, "eres_lum": 19}),
              10: ("nucleus", {"ne_mem": 20, "ne_lum": 21, "np_out": 22, "np_in": 23, "hchrom": 24, "nhchrom": 25, "echrom": 26,
                               "nechrom": 27, "nucpl": 28, "nucleo": 29}),
              11: ("microtubule", {"mt_out": 30, "mt_in": 36}), 12: ("peroxisome", {"perox_mem": 47, "perox_lum": 48})}

source, out = sys.argv[1].rstrip("/"), Path(sys.argv[2])
remote = source.startswith(("http://", "https://"))
if remote:
    import requests
    session = requests.Session()


def content(key: str) -> bytes | None:
    """The object at ``key``, or None when the bucket has none (a chunk that holds only the fill value is not stored)."""
    if not remote:
        return Path(source, key).read_bytes() if Path(source, key).exists() else None
    reply = session.get(f"{source}/{key}", timeout=300)
    if reply.status_code in (403, 404):
        return None
    reply.raise_for_status()
    return reply.content


def attributes(key: str) -> dict:
    return json.loads(content(key) or "{}")


def region(key: str, start: list[int], shape: list[int]) -> np.ndarray:
    """``shape`` voxels from ``start`` of the Zarr v2 array at ``key``, read chunk by chunk."""
    meta = attributes(f"{key}/.zarray")
    chunk, codec, separator = meta["chunks"], numcodecs.get_codec(meta["compressor"]), meta.get("dimension_separator", ".")
    values = np.full(shape, meta["fill_value"] or 0, meta["dtype"])

    def one(index: tuple) -> None:
        stored = content(f"{key}/{separator.join(map(str, index))}")
        if stored is not None:
            block = np.frombuffer(codec.decode(stored), meta["dtype"]).reshape(chunk)
            low = [max(s, i * c) for s, i, c in zip(start, index, chunk)]
            high = [min(s + n, (i + 1) * c) for s, n, i, c in zip(start, shape, index, chunk)]
            values[tuple(slice(lo - s, hi - s) for lo, hi, s in zip(low, high, start))] = \
                block[tuple(slice(lo - i * c, hi - i * c) for lo, hi, i, c in zip(low, high, index, chunk))]

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(one, product(*[range(s // c, (s + n - 1) // c + 1) for s, n, c in zip(start, shape, chunk)])))
    return values


def written(array: np.ndarray, scale: list[float], translation: list[float], path: Path) -> None:
    image = sitk.GetImageFromArray(array)  # z, y, x -> x, y, z
    image.SetSpacing(scale[::-1])
    image.SetOrigin(translation[::-1])
    sitk.WriteImage(image, str(path), True)


for case in sys.argv[3:] or CASES:
    volume, crop = case.rsplit("_", 1)
    recon = f"{volume}/{volume}.zarr/recon-1"
    truth, em = f"{recon}/labels/groundtruth/{crop}", f"{recon}/em/fibsem-uint8"
    raw = attributes(f"{em}/.zattrs")["multiscales"][0]["datasets"][0]
    assert raw["path"] == "s0", case
    scale, zero = (t[t["type"]] for t in raw["coordinateTransformations"])
    levels = attributes(f"{truth}/all/.zattrs")["multiscales"][0]["datasets"]
    level = next(l for l in levels if np.allclose(l["coordinateTransformations"][0]["scale"], scale))  # the image's voxel size
    translation = level["coordinateTransformations"][1]["translation"]
    index = (np.array(translation) - zero) / scale
    start = index.round().astype(int).tolist()
    assert np.allclose(index, start, atol=1e-3), f"{case}: off the image's grid"
    shape = attributes(f"{truth}/all/{level['path']}/.zarray")["shape"]
    assert np.prod(shape) <= 2 ** 26 and min(start) >= 0 and \
        all(s + n <= m for s, n, m in zip(start, shape, attributes(f"{em}/s0/.zarray")["shape"])), f"{case}: too large, or outside the image"
    for _, classes in STRUCTURES.values():  # every class of a structure annotated over the whole crop
        for name in classes:
            counts = attributes(f"{truth}/{name}/s0/.zattrs")["cellmap"]["annotation"]["complement_counts"]
            assert counts["unknown"] == 0, f"{case}: {name} is not annotated"
    classes = region(f"{truth}/all/{level['path']}", [0, 0, 0], shape)
    labels = np.zeros(shape, np.uint8)
    for label, (_, parts) in STRUCTURES.items():
        labels[np.isin(classes, list(parts.values()))] = label
    assert len(np.unique(labels)) - 1 >= 3, f"{case}: fewer than three structures"
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    written(region(f"{em}/s0", start, shape), scale, translation, folder / "image.nii.gz")
    written(labels, scale, translation, folder / "labels.nii.gz")
    print(case, flush=True)
