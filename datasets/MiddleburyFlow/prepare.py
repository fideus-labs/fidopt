"""MiddleburyFlow: one folder a scene with public ground-truth flow, from the dataset's "other" (training) archives at
vision.middlebury.edu/flow/data/comp/zip/: other-color-twoframes.zip (9.4 MB, md5 8a4eaede11b94f821dcb5e3fdaa416bf,
sha256 dc7afbab15a7da40b52d633f825191bf693e227320bb624546ed9f2f8d668e50, ETag "8f52eb-454869c17d100") and
other-gt-flow.zip (13.5 MB, md5 c7679d1da733523b76b944a5d3176677, sha256
e967b729cc47a493b3226515e0172224e503f7b14a54f97660f8d5f745632ab9, ETag "ce236f-454869c4597c0"), both unchanged since
August 2008.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Each archive is downloaded whole into RAW if missing and checked against its MD5. A case is a scene; the pool is the
eight scenes with ground-truth flow (SCENES). Uses numpy and SimpleITK, and requests for the download.

Frame 10 is the fixed image and frame 11 the moving one, the pair whose flow the dataset gives (flow10.flo, from frame
10 to frame 11), each as delivered: 8-bit RGB from its PNG, spacing 1 (the dataset gives no pixel size). The flow file
is Middlebury's .flo: "PIEH", width and height as int32, then u and v as float32 a pixel, row by row, x to the right
and y down, a pixel's flow defined at its centre; |u| or |v| above 1e9 marks a pixel without truth (occluded or failing
the hidden-texture cross-check). The points are a 16 x 16 grid of pixel centres on frame 10, the pixel nearest the
centre of each of 16 equal strips along each side, kept where the flow is known and carries the point inside frame 11;
each point and its image p + flow(p), in pixels from 0 at the first pixel's centre, one file per image. The four
"other" sequences without ground truth (Beanbags, DogDance, MiniCooper, Walking) are not used.
"""
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import download_file, open_zip

URL = "https://vision.middlebury.edu/flow/data/comp/zip/"
ARCHIVES = {"other-color-twoframes.zip": "8a4eaede11b94f821dcb5e3fdaa416bf", "other-gt-flow.zip": "c7679d1da733523b76b944a5d3176677"}
SCENES = ["Dimetrodon", "Grove2", "Grove3", "Hydrangea", "RubberWhale", "Urban2", "Urban3", "Venus"]
GRID = 16

if sys.argv[1] == "--pool":
    for scene in SCENES:
        (Path(sys.argv[2]) / scene).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
frames, flows = (open_zip(download_file(raw / name, URL + name, md5)) for name, md5 in ARCHIVES.items())
for scene in sys.argv[3:] or info["cases"] + info["development"]:
    folder = out / scene
    folder.mkdir(parents=True, exist_ok=True)
    images = []
    for side, frame in (("fixed", 10), ("moving", 11)):
        png = folder / f"frame{frame}.png"
        png.write_bytes(frames.read(f"other-data/{scene}/frame{frame}.png"))
        image = sitk.ReadImage(str(png))
        png.unlink()
        image.SetSpacing((1.0, 1.0))
        sitk.WriteImage(image, str(folder / f"{side}.nii.gz"), True)
        images.append(image)
    data = flows.read(f"other-gt-flow/{scene}/flow10.flo")
    assert data[:4] == b"PIEH", scene
    width, height = np.frombuffer(data, np.int32, 2, 4)
    flow = np.frombuffer(data, np.float32, width * height * 2, 12).reshape(height, width, 2).astype(float)
    assert (width, height) == images[0].GetSize(), scene
    wide, high = images[1].GetSize()
    xs = np.round((np.arange(GRID) + 0.5) * width / GRID - 0.5).astype(int)
    ys = np.round((np.arange(GRID) + 0.5) * height / GRID - 0.5).astype(int)
    points = np.array([(x, y) for y in ys for x in xs])
    moved = points + flow[points[:, 1], points[:, 0]]
    keep = (np.abs(flow[points[:, 1], points[:, 0]]) < 1e9).all(1) & ((moved >= 0) & (moved <= [wide - 1, high - 1])).all(1)
    np.savetxt(folder / "fixed_points.txt", points[keep], fmt="%.17g")
    np.savetxt(folder / "moving_points.txt", moved[keep], fmt="%.17g")
    print(scene, keep.sum(), "points", flush=True)
