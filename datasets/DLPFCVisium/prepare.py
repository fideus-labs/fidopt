"""spatialLIBD DLPFC Visium (Maynard et al. 2021): one folder a pair of adjacent sections of one donor's dorsolateral
prefrontal cortex, the full-resolution H&E images from the authors' public S3 bucket (no account), checked against
the ETag and size pinned, and the spots' positions and layers from the authors' HumanPilot repository at the commit
pinned.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The twelve sections are four of each of three donors: two pairs of adjacent sections 10 µm apart, the pairs 300 µm
apart. A case is one adjacent pair, <fixed>_<moving> (151507_151508), the first section fixed. In each folder:
- fixed.mha, moving.mha: the H&E image as delivered (8-bit RGB, 13332 x 13332 pixels), cut to the box of the spots
  over the tissue widened by 57.7 µm, which leaves out the slide's fiducial frame: aligning two frames says nothing
  of where each section lies in its own. The full image's first pixel centre is the origin; its pixel size comes from
  the spots: their centres lie 100 µm apart on a hexagonal grid, and a least-squares
  fit of their full-resolution pixel positions on their array rows and columns gives that distance in pixels;
- fixed_labels.mha, moving_labels.mha: each pixel takes the layer of the nearest spot over the tissue that has one,
  within the 57.7 µm (100 / sqrt(3)) that the spots' hexagonal grid leaves to each, else 0: 1 to 6 the cortical
  layers L1 to L6, 7 the white matter (10X/barcode_level_layer_map.tsv; spots at tissue_positions_list.txt's
  full-resolution pixel row and column).
Needs SimpleITK, numpy, scipy and requests.
"""
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session

BUCKET = "https://spatial-dlpfc.s3.us-east-2.amazonaws.com/images/{}_full_image.tif"
SIZE = 533413090
ETAGS = {"151507": "bb678a604791b8710f9f41c856a42afb-64", "151508": "e1a091e841c5b19ebe6ffeca6bca65c8-64",
         "151509": "cc6e5437bbf11cc7ef63bb28397b8509-64", "151510": "210dc7bf7427831bdd3d508f940c2644-64",
         "151669": "92f3805ca10de9f98d001ed0f7208886-64", "151670": "437116b1aa7171e662afcaba567994d3-64",
         "151671": "952465ad95cf575141f2a517a54f8c43-64", "151672": "0167a7d20d124d8816b28bd6abff96a4-64",
         "151673": "abe4b54960fbbc3618e6de85d00fccbe-64", "151674": "dba786f20dd1858134606c7f1b487d47-64",
         "151675": "c05d89dd24046ad0a91d32f666ba0ec6-64", "151676": "83d1d90ea6bdbbdd46716a400dbd2e02-64"}
REPOSITORY = "https://raw.githubusercontent.com/LieberInstitute/HumanPilot/044446d6bd8fc154aa74f7be62ec67effb1ec376/10X/"
PAIRS = ["151507_151508", "151509_151510", "151669_151670", "151671_151672", "151673_151674", "151675_151676"]
LAYERS = {"L1": 1, "L2": 2, "L3": 3, "L4": 4, "L5": 5, "L6": 6, "WM": 7}
HERE = Path(__file__).resolve().parent


def text(path: str) -> str:
    reply = _session().get(REPOSITORY + path, timeout=300)
    reply.raise_for_status()
    return reply.text


def tiff(raw: Path, section: str) -> Path:
    path = raw / f"{section}_full_image.tif"
    if not path.exists():
        raw.mkdir(parents=True, exist_ok=True)
        with _session().get(BUCKET.format(section), stream=True, timeout=600) as reply, path.with_suffix(".part").open("wb") as out:
            reply.raise_for_status()
            if reply.headers["ETag"].strip('"') != ETAGS[section] or int(reply.headers["Content-Length"]) != SIZE:
                raise SystemExit(f"{section}: not the image pinned")
            for chunk in reply.iter_content(1 << 24):
                out.write(chunk)
        path.with_suffix(".part").rename(path)
    if path.stat().st_size != SIZE:
        raise SystemExit(f"{path.name}: not the image pinned")
    return path


def section(raw: Path, folder: Path, side: str, name: str, layers: dict) -> None:
    spots = list(csv.reader(io.StringIO(text(f"{name}/tissue_positions_list.txt"))))
    grid = np.array([[float(s[2]), float(s[3]), 1.0] for s in spots])  # array row, array column
    fit = np.linalg.lstsq(grid, np.array([[float(s[4]), float(s[5])] for s in spots]), rcond=None)[0]
    spacing = 100.0 / np.mean([np.linalg.norm(2 * fit[1]), np.linalg.norm(fit[0] + fit[1])])  # µm a pixel
    image = sitk.ReadImage(str(tiff(raw, name)))
    image.SetSpacing([spacing, spacing])
    image.SetOrigin([0.0, 0.0])
    reach = 100 / np.sqrt(3) / spacing  # pixels a spot's label reaches
    over = np.array([[float(s[5]), float(s[4])] for s in spots if s[1] == "1"])  # x, y of the spots over the tissue
    low = np.maximum(np.floor(over.min(0) - reach), 0).astype(int)
    high = np.minimum(np.ceil(over.max(0) + reach) + 1, image.GetSize()).astype(int)
    image = sitk.RegionOfInterest(image, (high - low).tolist(), low.tolist())  # keeps each pixel's position
    sitk.WriteImage(image, str(folder / f"{side}.mha"), False)
    width, height = image.GetSize()
    seeds = np.zeros((height, width), np.int32)
    layer = [0]
    for barcode, in_tissue, _, _, row, col in spots:
        row, col = int(row) - low[1], int(col) - low[0]
        if in_tissue == "1" and barcode in layers and 0 <= row < height and 0 <= col < width:
            layer.append(LAYERS[layers[barcode]])
            seeds[row, col] = len(layer) - 1
    distance, (rows, cols) = distance_transform_edt(seeds == 0, return_indices=True)
    labels = np.asarray(layer, np.uint8)[seeds[rows, cols]]
    labels[distance * spacing > 100 / np.sqrt(3)] = 0
    out = sitk.GetImageFromArray(labels)
    out.CopyInformation(image)
    sitk.WriteImage(out, str(folder / f"{side}_labels.mha"), False)
    print(name, side, f"{spacing:.4f} µm", "box", low.tolist(), high.tolist(), len(layer) - 1, "spots with a layer", flush=True)


def prepare(raw: Path, out: Path, pairs: list[str]) -> None:
    rows = csv.reader(io.StringIO(text("barcode_level_layer_map.tsv")), delimiter="\t")
    layers = {}
    for barcode, name, layer in rows:
        layers.setdefault(name, {})[barcode] = layer
    for pair in pairs:
        folder = out / pair
        folder.mkdir(parents=True, exist_ok=True)
        for side, name in zip(("fixed", "moving"), pair.split("_")):
            section(raw, folder, side, name, layers[name])


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        for pair in PAIRS:
            (Path(sys.argv[2]) / pair).mkdir(parents=True, exist_ok=True)
    else:
        info = json.loads((HERE / "dataset.json").read_text())
        prepare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or info["cases"] + info["development"])
