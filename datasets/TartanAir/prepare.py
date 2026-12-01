"""TartanAir: one folder an environment, two consecutive frames of the left camera and the flow between them, from the
dataset's Hugging Face mirror (huggingface.co/datasets/theairlabcmu/tartanair, revision
65e00180ea952475878a748543e11e9ec20beaac, the training data of TartanAir v1 that tartanair_tools downloads), read by
HTTP ranges: only the members used are fetched, a few MB a case, nothing to RAW, and zipfile checks each against its
CRC-32.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A case is an environment (oldtown); the pool is the 15 environments kept (below).

Uses numpy and SimpleITK, and requests.

The pair: in each environment's Hard level, its first trajectory (the lowest P number that has flow), the frames k and
k + 1 at its middle (k = the number of flow files // 2), a rule set before any image was looked at. Frame k is the
fixed image and frame k + 1 the moving one, each as delivered: 8-bit RGB from its PNG (image_left/<k>_left.png), 640 x
480, spacing 1 (the dataset gives the camera's focal length, not a pixel size). The flow (flow/<k>_<k+1>_flow.npy,
float32, rows, columns, then dx and dy in pixels) is computed by the provider from the rendered depth and the camera's
motion; its mask (<k>_<k+1>_mask.npy, uint8) is 0 where the point is seen in both frames and non-zero where it is
occluded, leaves the image or lies on a moving object. The points are a 16 x 16 grid of pixel centres on frame k, the
pixel nearest the centre of each of 16 equal strips along each side, kept where the mask is 0 and the flow carries the
point inside frame k + 1; each point and its image p + flow(p), in pixels from 0 at the first pixel's centre, one file
per image.

Three pairs of environments show one world: under another light (abandonedfactory and abandonedfactory_night), in
another season (seasonsforest and seasonsforest_winter), or with the same rooms and floor (office and office2, seen by
eye): one of each is kept, the first in the order of sha256("2026:TartanAir:<name>"), leaving 15 environments.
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
from fetch import open_zip

URL = "https://huggingface.co/datasets/theairlabcmu/tartanair/resolve/65e00180ea952475878a748543e11e9ec20beaac/"
ENVIRONMENTS = ["abandonedfactory", "abandonedfactory_night", "amusement", "carwelding", "endofworld", "gascola", "hospital",
                "japanesealley", "neighborhood", "ocean", "office", "office2", "oldtown", "seasidetown", "seasonsforest",
                "seasonsforest_winter", "soulcity", "westerndesert"]
SAME_WORLD = [{"abandonedfactory", "abandonedfactory_night"}, {"seasonsforest", "seasonsforest_winter"}, {"office", "office2"}]
GRID = 16

order = lambda name: hashlib.sha256(f"2026:TartanAir:{name}".encode()).hexdigest()
for world in SAME_WORLD:
    for name in sorted(world, key=order)[1:]:
        ENVIRONMENTS.remove(name)


def png(data: bytes, folder: Path, name: str) -> sitk.Image:
    path = folder / name
    path.write_bytes(data)
    image = sitk.ReadImage(str(path))
    path.unlink()
    image.SetSpacing((1.0, 1.0))
    return image


if sys.argv[1] == "--pool":
    for env in ENVIRONMENTS:
        (Path(sys.argv[2]) / env).mkdir(parents=True, exist_ok=True)
    sys.exit()

info = json.loads(Path(__file__).with_name("dataset.json").read_text())
out = Path(sys.argv[2])
for env in sys.argv[3:] or info["cases"] + info["development"]:
    zips = {kind: open_zip(f"{URL}{env}/Hard/{kind}.zip", expires=600) for kind in ("image_left", "flow_flow", "flow_mask")}
    flows = sorted(n for n in zips["flow_flow"].namelist() if n.endswith("_flow.npy"))
    trajectory = min(re.match(rf"{env}/Hard/(P\d+)/", n)[1] for n in flows)
    k = sum(n.startswith(f"{env}/Hard/{trajectory}/") for n in flows) // 2
    base = f"{env}/Hard/{trajectory}/"
    folder = out / env
    folder.mkdir(parents=True, exist_ok=True)
    images = []
    for side, frame in (("fixed", k), ("moving", k + 1)):
        image = png(zips["image_left"].read(f"{base}image_left/{frame:06d}_left.png"), folder, f"{side}.png")
        sitk.WriteImage(image, str(folder / f"{side}.nii.gz"), True)
        images.append(image)
    flow = np.load(io.BytesIO(zips["flow_flow"].read(f"{base}flow/{k:06d}_{k + 1:06d}_flow.npy"))).astype(float)
    mask = np.load(io.BytesIO(zips["flow_mask"].read(f"{base}flow/{k:06d}_{k + 1:06d}_mask.npy")))
    width, height = images[0].GetSize()
    assert flow.shape == (height, width, 2) and mask.shape == (height, width), env
    xs = np.round((np.arange(GRID) + 0.5) * width / GRID - 0.5).astype(int)
    ys = np.round((np.arange(GRID) + 0.5) * height / GRID - 0.5).astype(int)
    points = np.array([(x, y) for y in ys for x in xs])
    moved = points + flow[points[:, 1], points[:, 0]]
    keep = (mask[points[:, 1], points[:, 0]] == 0) & ((moved >= 0) & (moved <= [width - 1, height - 1])).all(1)
    np.savetxt(folder / "fixed_points.txt", points[keep], fmt="%.17g")
    np.savetxt(folder / "moving_points.txt", moved[keep], fmt="%.17g")
    print(env, trajectory, k, keep.sum(), "points", flush=True)
