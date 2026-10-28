"""SUN3D: one folder a place, two colour frames of one RGB-D video half a second apart and the points that the
provider's depth and camera poses carry from one to the other, read file by file from the dataset's server
(sun3d.cs.princeton.edu/data/, no account; the list of sequences SUN3Dv1.txt, sha256
8a3c96241885c3e84ee4e7fb411b8ff4cd766b5148c4a0c12962a02fe08e355d, ETag "304e-4ec41bbcfa6fd").

    python prepare.py OUT [PLACE ...]       the descriptor's cases and development cases by default
    python prepare.py --pool                the places that can be cases, one a line
    python prepare.py OUT PLACE ... --record   write the files' sha256 into source_checksums.json instead of checking

source_checksums.json pins every file read for a case (its sequence, the five files and their sha256); prepare.py stops
if one differs. Uses numpy, Pillow, SimpleITK and requests.

A place is the first folder level of SUN3D (a room, a corridor, a flat), the case its name. Its sequence is the first
of the place in SUN3Dv1.txt that has camera poses and intrinsics (an extrinsics folder and intrinsics.txt): the nine
places none of whose sequences has both are left out (NO_POSES; home_han's only posed sequence has no intrinsics.txt). The pair: images m and m + 15 of the sequence, m the middle of its image list (number of images // 2,
counting from 0), a rule set on five sequences before the draw: half a second of a hand-held camera, 17 to 175 px of
motion. Image m is the fixed image and image m + 15 the moving one, each as delivered: 8-bit RGB decoded from its JPEG,
640 x 480, spacing 1 (the Kinect-type camera's focal length, 570 px, is no pixel size).

The truth follows the provider's SUN3Dreader.m: the intrinsics K of intrinsics.txt; the latest file of extrinsics/, one
camera-to-world [R|t] (3 x 4, row by row) an image; for each image the depth image nearest in time stamp, its 16-bit
values rotated right by 3 bits and divided by 1000 to give metres, 0 where the sensor saw nothing; a pixel at column x
and row y (from 0) seen at depth z lies at ((x + 1 - K[0,2]) z / K[0,0], (y + 1 - K[1,2]) z / K[1,1], z) in its camera.
The points are a 16 x 16 grid of pixel centres on image m, the pixel nearest the centre of each of 16 equal strips along
each side, kept where image m has a depth, the point lands inside image m + 15 in front of its camera, and the depth of
image m + 15 at the nearest pixel agrees with the point's within 5% (the point is seen, not hidden): each point and its
projection, in pixels from 0 at the first pixel's centre, one file per image.
"""
import hashlib
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import requests
import SimpleITK as sitk
from PIL import Image

DATA = "https://sun3d.cs.princeton.edu/data/"
LIST = ("https://sun3d.cs.princeton.edu/SUN3Dv1.txt", "8a3c96241885c3e84ee4e7fb411b8ff4cd766b5148c4a0c12962a02fe08e355d")
NO_POSES = {"home_han", "mit_32_144", "mit_dorm_mcc_annex", "mit_dorm_mcc_anthena", "mit_dorm_mcc_eph", "mit_gym_dupont", "mit_gym_tohoku",
            "mit_ne47_2biolab", "mit_w20_flr4"}
GAP, GRID = 15, 16
HERE = Path(__file__).parent
session = requests.Session()


def get(url: str) -> bytes:
    reply = session.get(url, timeout=300)
    reply.raise_for_status()
    return reply.content


def listing(url: str, extension: str) -> list[str]:
    return sorted(set(re.findall(rf'href="([^"/?]+\.{extension})"', get(url).decode())))


text = get(LIST[0])
assert hashlib.sha256(text).hexdigest() == LIST[1], "SUN3Dv1.txt changed"
sequences = text.decode().split()
places = sorted({s.split("/")[0] for s in sequences} - NO_POSES)
if sys.argv[1] == "--pool":
    print("\n".join(places))
    sys.exit()
record = "--record" in sys.argv
args = [a for a in sys.argv[1:] if a != "--record"]
out, info = Path(args[0]), json.loads((HERE / "dataset.json").read_text())
pins = json.loads((HERE / "source_checksums.json").read_text()) if (HERE / "source_checksums.json").exists() else {}
for place in args[1:] or info["cases"] + info["development"]:
    if place in pins:
        sequence = pins[place]["sequence"]
    else:
        sequence = next(s for s in sequences if s.startswith(place + "/")
                        and {'href="extrinsics/"', 'href="intrinsics.txt"'} <= set(re.findall(r'href="[^"]*"', get(f"{DATA}{s}/").decode())))
    base = f"{DATA}{sequence}/"
    images, depths = listing(base + "image/", "jpg"), listing(base + "depth/", "png")
    stamp = lambda name: int(name.split("-")[1].split(".")[0])
    m = len(images) // 2
    pair = [images[m], images[m + GAP]]
    nearest = [min(depths, key=lambda d: abs(stamp(d) - stamp(i))) for i in pair]
    extrinsics = listing(base + "extrinsics/", "txt")[-1]
    files = {"intrinsics.txt": None, f"extrinsics/{extrinsics}": None, **{f"image/{i}": None for i in pair},
             **{f"depth/{d}": None for d in nearest}}
    for name in files:
        files[name] = get(base + name)
    sums = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    if not record and pins.get(place) != {"sequence": sequence, "frames": [m, m + GAP], "files": sums}:
        raise SystemExit(f"{place}: the files differ from source_checksums.json")
    pins[place] = {"sequence": sequence, "frames": [m, m + GAP], "files": sums}
    K = np.loadtxt(io.BytesIO(files["intrinsics.txt"])).reshape(3, 3)
    poses = np.loadtxt(io.BytesIO(files[f"extrinsics/{extrinsics}"])).reshape(-1, 3, 4)
    assert len(poses) == len(images), place
    raw = [np.array(Image.open(io.BytesIO(files[f"depth/{d}"]))).astype(np.uint16) for d in nearest]
    depth = [((d >> 3) | (d << 13)).astype(float) / 1000 for d in raw]
    folder = out / place
    folder.mkdir(parents=True, exist_ok=True)
    for side, name in zip(("fixed", "moving"), pair):
        jpeg = folder / f"{side}.jpg"
        jpeg.write_bytes(files[f"image/{name}"])
        image = sitk.ReadImage(str(jpeg))
        jpeg.unlink()
        image.SetSpacing((1.0, 1.0))
        sitk.WriteImage(image, str(folder / f"{side}.nii.gz"), True)
    height, width = depth[0].shape
    xs = np.round((np.arange(GRID) + 0.5) * width / GRID - 0.5).astype(int)
    ys = np.round((np.arange(GRID) + 0.5) * height / GRID - 0.5).astype(int)
    points = np.array([(x, y) for y in ys for x in xs])
    z = depth[0][points[:, 1], points[:, 0]]
    camera = np.stack([(points[:, 0] + 1 - K[0, 2]) * z / K[0, 0], (points[:, 1] + 1 - K[1, 2]) * z / K[1, 1], z])
    (R0, t0), (R1, t1) = ((poses[i][:, :3], poses[i][:, 3:]) for i in (m, m + GAP))
    other = R1.T @ (R0 @ camera + t0 - t1)
    with np.errstate(divide="ignore", invalid="ignore"):
        moved = np.stack([K[0, 0] * other[0] / other[2] + K[0, 2] - 1, K[1, 1] * other[1] / other[2] + K[1, 2] - 1], 1)
    inside = (z > 0) & (other[2] > 0) & ((moved >= 0) & (moved <= [width - 1, height - 1])).all(1)
    index = np.round(np.where(inside[:, None], moved, 0)).astype(int)
    seen = depth[1][index[:, 1], index[:, 0]]
    keep = inside & (seen > 0) & (np.abs(seen - other[2]) < 0.05 * other[2])
    np.savetxt(folder / "fixed_points.txt", points[keep], fmt="%.17g")
    np.savetxt(folder / "moving_points.txt", moved[keep], fmt="%.17g")
    print(place, sequence, m, keep.sum(), "points", flush=True)
if record:
    (HERE / "source_checksums.json").write_text(json.dumps(dict(sorted(pins.items())), indent=1) + "\n")
