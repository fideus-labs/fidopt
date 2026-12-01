"""OpenOrganelle's ground-truth crops, FIB-SEM blocks of cells and tissues with every voxel labelled by hand: one
folder a crop, read by HTTP from the open bucket s3://janelia-cosem-datasets (registry.opendata.aws/janelia-cosem).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Only the chunks of the crops asked for are read (a few megabytes a crop), nothing to RAW. A case is <volume>_<crop>,
for <volume>/<volume>.zarr/recon-1/labels/groundtruth/<crop> and its FIB-SEM volume .../recon-1/em/fibsem-uint8. The
pool is CROPS, the 185 eligible crops of 17 volumes the bucket held in November 2026, found from the attributes each
crop's classes carry. The descriptor's 17 cases are one crop a volume, the first of the volume's eligible crops in the
order of sha256("2026:OpenOrganelleEM:<case>"). Two crops of one volume image the same cells: the other crops of a
test case's volume belong in fidopt's --avoid.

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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session

BUCKET = "https://janelia-cosem-datasets.s3.amazonaws.com"
#: volume -> its eligible crops
CROPS = {"jrc_cos7-1a": "234 236 237 239 248 252 256 292", "jrc_cos7-1b": "235 240 241 242 245 249 255 258 259 291",
         "jrc_ctl-id8-1": "116 117 118 119 130", "jrc_fly-mb-1a": "120 121 122 123 134 178",
         "jrc_fly-vnc-1": "78 79 173 174 176 185", "jrc_hela-2": "1 3 4 6 7 8 9 13 14 15 16 18 19 23 28 113 155",
         "jrc_hela-3": "27 33 34 50 51 101 111 181", "jrc_jurkat-1": "35 36 37 38 43 47 107 112 126 180 182",
         "jrc_macrophage-2": "31 32 39 40 42 48 49 109 110",
         "jrc_mus-kidney": "129 140 141 146 147 148 149 156 158 159 160 161 162 163 164 165 166",
         "jrc_mus-liver": "124 125 131 132 133 135 136 137 138 139 142 143 144 145 150 151 157 171 172 175 183 416 417",
         "jrc_mus-liver-zon-1": "266 267 268 269 270 272 273 274 275 276 277 278 279 298 313 321 322 323 325 326 377",
         "jrc_mus-liver-zon-2": "333 340 341 342 368 369 370 376", "jrc_mus-nacc-1": "115", "jrc_sum159-1": "20 22 80",
         "jrc_sum159-4": "186 187 188 189 201 202 203 206 208 209 210 212 213 216 217 218 219",
         "jrc_ut21-1413-003": "190 192 193 195 197 198 199 200 220 222 224 225 226 227 228"}
#: label -> (structure, the provider's classes it is made of, by name and by their id in the map 'all')
STRUCTURES = {1: ("extracellular_space", {"ecs": 1}), 2: ("plasma_membrane", {"pm": 2}),
              3: ("mitochondria", {"mito_mem": 3, "mito_lum": 4, "mito_ribo": 5}), 4: ("golgi", {"golgi_mem": 6, "golgi_lum": 7}),
              5: ("vesicle", {"ves_mem": 8, "ves_lum": 9}), 6: ("endosome", {"endo_mem": 10, "endo_lum": 11}),
              7: ("lysosome", {"lyso_mem": 12, "lyso_lum": 13}), 8: ("lipid_droplet", {"ld_mem": 14, "ld_lum": 15}),
              9: ("endoplasmic_reticulum", {"er_mem": 16, "er_lum": 17, "eres_mem": 18, "eres_lum": 19}),
              10: ("nucleus", {"ne_mem": 20, "ne_lum": 21, "np_out": 22, "np_in": 23, "hchrom": 24, "nhchrom": 25, "echrom": 26,
                               "nechrom": 27, "nucpl": 28, "nucleo": 29}),
              11: ("microtubule", {"mt_out": 30, "mt_in": 36}), 12: ("peroxisome", {"perox_mem": 47, "perox_lum": 48})}

if sys.argv[1] == "--pool":
    for volume, crops in CROPS.items():
        for crop in crops.split():
            (Path(sys.argv[2]) / f"{volume}_crop{crop}").mkdir(parents=True, exist_ok=True)
    sys.exit()

out = Path(sys.argv[2])
session = _session()


def content(key: str) -> bytes | None:
    """The object at ``key``, or None when the bucket has none (a chunk that holds only the fill value is not stored)."""
    reply = session.get(f"{BUCKET}/{key}", timeout=300)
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


info = json.loads(Path(__file__).with_name("dataset.json").read_text())
for case in sys.argv[3:] or info["cases"] + info["development"]:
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
