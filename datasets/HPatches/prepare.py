"""HPatches: one folder a viewpoint sequence, image 1 against image 6, from the dataset's full sequences
(hpatches-sequences-release.zip of huggingface.co/datasets/vbalnt/hpatches at the revision pinned, 1,279,545,572
bytes, linked from the dataset's page github.com/hpatches/hpatches-dataset), read by HTTP ranges.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The pool is the 46 sequences of SEQUENCES. Only the members of the sequences asked for are downloaded, nothing to
RAW, and zipfile checks each one's CRC. Uses numpy, SimpleITK and requests.

The sequences are the viewpoint sequences (v_*) that HPatches introduced: the 12 that the dataset's references.txt
credits to earlier datasets (Oxford, Cordes et al., ASIFT) are left out, and so is v_sunseason, which references.txt
counts as HPatches' own but whose folder holds the readme of Cordes et al.'s data, pointing to their POSTERS sequence,
at the size of their images (1536 x 1024).

Image 1, the reference, is the fixed image, image 6 the moving one, each as delivered: 8-bit RGB decoded from its PPM,
spacing 1 (the dataset gives no pixel size). H_1_6 maps a pixel of image 1 to image 6, x and y counted from 0 at the
centre of the top-left pixel: the origin under which it fits the images best (checked on the 20 pairs built; an origin
of 0.5 or 1 fits worse). The points are a regular grid of 10 x 10 on image 1, the centres of ten equal strips along
each side, kept where H carries them inside image 6 and, on the sequences of PLANE, inside the part of image 1 that
shows the plane, outlined by eye (a floor, a road, another panel, a fence in front or a strip that a wall hides in
image 6 does not follow the plane's homography); each point and its image under H, in pixels, one file per image.
PLANE covers the 20 sequences of the corpus: look at any other sequence before building it.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL = ("https://huggingface.co/datasets/vbalnt/hpatches/resolve/594f211e80b75081ad84a396c93960c8653235f8/"
       "hpatches-sequences-release.zip")
SIZE = 1279545572

BORROWED = {"v_adam", "v_bark", "v_bip", "v_boat", "v_bricks", "v_colors", "v_grace", "v_graffiti", "v_laptop",
            "v_posters", "v_there", "v_underground"}  # references.txt: [ASIFT], [OXF], [HAN]
DOUBTFUL = {"v_sunseason"}
PLANE = {  # x0, y0, x1, y1 in pixels of image 1
    "v_bird": (0, 0, 920, 972),  # the door, less the strip at its right that the wall hides in image 6
    "v_charing": (265, 0, 728, 825),  # the panel, above the floor, between its two neighbours
    "v_coffeehouse": (0, 80, 1240, 815),  # the poster inside its frame, below the fence
    "v_dogman": (0, 35, 787, 430),  # the hoarding, below the building and the sky, above the road
    "v_samples": (40, 0, 1280, 1200),  # the box, without its hinge at the left and the red stand below
    "v_wall": (0, 0, 985, 580),  # the wall, above the pavement
    "v_yuri": (130, 0, 975, 1040),  # the portrait's panel, above the floor, right of the next panel
}


def ppm(data: bytes) -> np.ndarray:
    """An 8-bit binary PPM (P6) as an array of rows, columns and red, green, blue."""
    header = re.match(rb"P6\s+(\d+)\s+(\d+)\s+255\s", data)
    width, height = int(header[1]), int(header[2])
    return np.frombuffer(data, np.uint8, width * height * 3, header.end()).reshape(height, width, 3)


archive = open_zip(URL, expires=600)  # the Hub answers with a signed link that expires
if archive.fp.raw.size != SIZE:
    raise SystemExit("hpatches-sequences-release.zip is not the archive pinned")
SEQUENCES = sorted({m[1] for m in (re.match(r"hpatches-sequences-release/(v_\w+)/", n) for n in archive.namelist()) if m}
                   - BORROWED - DOUBTFUL)
if sys.argv[1] == "--pool":
    for sequence in SEQUENCES:
        (Path(sys.argv[2]) / sequence).mkdir(parents=True, exist_ok=True)
    sys.exit()

out = Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for sequence in sys.argv[3:] or info["cases"] + info["development"]:
    folder, member = out / sequence, f"hpatches-sequences-release/{sequence}/"
    folder.mkdir(parents=True, exist_ok=True)
    images = [ppm(archive.read(member + f"{i}.ppm")) for i in (1, 6)]
    for side, image in zip(("fixed", "moving"), images):
        sitk.WriteImage(sitk.GetImageFromArray(image, isVector=True), str(folder / f"{side}.nii.gz"), True)
    H = np.loadtxt(archive.read(member + "H_1_6").decode().splitlines())
    (height, width), (high, wide) = images[0].shape[:2], images[1].shape[:2]
    xs, ys = (np.arange(10) + 0.5) * width / 10 - 0.5, (np.arange(10) + 0.5) * height / 10 - 0.5
    points = np.array([(x, y) for y in ys for x in xs])
    carried = np.c_[points, np.ones(len(points))] @ H.T
    carried = carried[:, :2] / carried[:, 2:]
    x0, y0, x1, y1 = PLANE.get(sequence, (0, 0, width - 1, height - 1))
    keep = ((carried >= 0) & (carried <= [wide - 1, high - 1])).all(1) & \
           ((points >= [x0, y0]) & (points <= [x1, y1])).all(1)
    np.savetxt(folder / "fixed_points.txt", points[keep], fmt="%.17g")
    np.savetxt(folder / "moving_points.txt", carried[keep], fmt="%.17g")
    print(sequence, keep.sum(), "points", flush=True)
