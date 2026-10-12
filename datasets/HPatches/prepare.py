"""HPatches: one folder a viewpoint sequence, image 1 against image 6, from the dataset's full sequences
(hpatches-sequences-release.zip, 1.28 GB, at huggingface.co/datasets/vbalnt/hpatches, linked from the dataset's page
github.com/hpatches/hpatches-dataset).

    python prepare.py ZIP OUT [SEQUENCE ...]

ZIP is the archive or its URL (https://huggingface.co/datasets/vbalnt/hpatches/resolve/main/hpatches-sequences-release.zip),
from which remotezip reads only the sequences asked for (the 46 of SEQUENCES by default). Uses numpy and SimpleITK, and
requests and remotezip for the URL.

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
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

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


source, out = sys.argv[1], Path(sys.argv[2])
if source.startswith("http"):
    import requests
    from remotezip import RemoteZip
    from urllib3.util import Retry
    session = requests.Session()
    session.mount("https://", requests.adapters.HTTPAdapter(max_retries=Retry(10, backoff_factor=5, status_forcelist=[429, 500, 502, 503, 504])))
    archive = RemoteZip(source, session=session, timeout=120)
else:
    archive = zipfile.ZipFile(source)
SEQUENCES = sorted({m[1] for m in (re.match(r"hpatches-sequences-release/(v_\w+)/", n) for n in archive.namelist()) if m}
                   - BORROWED - DOUBTFUL)
for sequence in sys.argv[3:] or SEQUENCES:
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
