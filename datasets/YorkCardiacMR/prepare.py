"""York Cardiac MRI: one folder a patient, from York University's cardiac MRI dataset
(http://jtl.lassonde.yorku.ca/software/datasets/, "Cardiac MRI Dataset": mrimages.tar.gz, manual_seg.zip and
metadata.txt at https://data.nvision.eecs.yorku.ca/datasets/MRI/, direct links, no account).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

metadata.txt, manual_seg.zip (4.9 MB) and mrimages.tar.gz (438 MB, gzip, so read whole) are downloaded to RAW when
they are not there, each pinned by the ETag the server gives it (a file changed since is refused with 412); each
subject's sol_yxzt_pat<N>.mat is read from the archive. A case is a subject as the files name it (pat1); the pool is
the 33 subjects metadata.txt lists. Needs numpy, scipy, SimpleITK and requests.

sol_yxzt(y, x, z, t) is the pixel at row y, column x of slice z at frame t (the README of show_segs.zip): 256 x 256
pixels, 8 to 15 short-axis slices, 20 frames, values as stored (whole numbers, kept as uint16). manual_seg_32points{z, t}
holds the two contours drawn on that slice and frame when both were visible: rows 1 to 32 the endocardium, row 33
[0 0], rows 34 to 65 the epicardium, in pixels (x the column, y the row, from 1 at a pixel's centre as MATLAB shows an
image), or -99999 where nothing was drawn. metadata.txt gives each subject's pixel spacing and spacing between slices.

The dataset names no phase. The fixed image is the frame with the largest left ventricular cavity (end diastole), the
moving image the frame with the smallest (end systole), the cavity being the area inside the endocardial contours
summed over the slices. Each image is that frame's stack on the spacings of metadata.txt, the identity direction and
the origin at zero: the files carry no position or orientation. The labels are 1 inside the endocardial contour (the
cavity, the papillary muscles and trabeculae included: the paper says the contour was drawn behind them) and 2 between
it and the epicardial contour (the myocardium), on the slices contoured at that frame. A contour is the closed cubic
spline through its 32 points that the dataset's show_segs.m draws, and a pixel is in when its centre is inside it.
No subject is dropped: all 33 are contoured on every frame.
"""
import io
import json
import sys
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy.interpolate import CubicSpline
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session

URL = "https://data.nvision.eecs.yorku.ca/datasets/MRI/"
ETAG = {"metadata.txt": '"6116d8b7-c4c"', "manual_seg.zip": '"6116d8b6-4a89dc"',
        "mrimages.tar.gz": '"6116d956-1a170ea3"'}


def download(raw: Path, name: str) -> Path:
    """RAW/<name>, downloaded whole when it is not there: the server answers 412 to a file not the one pinned."""
    path = raw / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(name + ".part")
        with _session().get(URL + name, headers={"If-Match": ETAG[name]}, stream=True, timeout=600) as reply:
            reply.raise_for_status()
            with part.open("wb") as target:
                for chunk in reply.iter_content(1 << 24):
                    target.write(chunk)
        part.replace(path)
    return path


if sys.argv[1] == "--pool":
    with _session().get(URL + "metadata.txt", headers={"If-Match": ETAG["metadata.txt"]}, timeout=60) as reply:
        reply.raise_for_status()
        for row in reply.text.splitlines()[1:]:
            if row.split():
                (Path(sys.argv[2]) / f"pat{row.split()[0]}").mkdir(parents=True, exist_ok=True)
    sys.exit()
raw, out = Path(sys.argv[1]), Path(sys.argv[2])
rows = download(raw, "metadata.txt").read_text().splitlines()[1:]
spacing = {f"pat{p[0]}": (float(p[1]), float(p[2])) for p in map(str.split, rows) if p}
contours = zipfile.ZipFile(download(raw, "manual_seg.zip"))
archive = tarfile.open(download(raw, "mrimages.tar.gz"))


def curve(points: np.ndarray) -> np.ndarray:
    """show_segs.m's contour: interp1(linspace(0, 1, 33), [points; points(1)], linspace(0, 1, 1000), 'spline'), a
    not-a-knot cubic spline as MATLAB's, moved to pixel indices from 0."""
    closed = np.vstack([points, points[:1]])
    return CubicSpline(np.linspace(0, 1, len(closed)), closed)(np.linspace(0, 1, 1000)) - 1


def area(points: np.ndarray) -> float:
    x, y = points.T
    return abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2


def inside(points: np.ndarray, shape) -> np.ndarray:
    """The pixels whose centre lies inside the closed polygon (even-odd rule), tested in its bounding box."""
    lo = np.clip(np.floor(points.min(0)).astype(int), 0, None)
    hi = np.minimum(np.ceil(points.max(0)).astype(int) + 1, shape[::-1])
    y, x = (a.astype(float) for a in np.mgrid[lo[1]:hi[1], lo[0]:hi[0]])
    box = np.zeros(x.shape, bool)
    for (x0, y0), (x1, y1) in zip(points, np.roll(points, -1, 0)):
        box ^= ((y0 > y) != (y1 > y)) & (x < x0 + (y - y0) * (x1 - x0) / (y1 - y0 if y1 != y0 else 1))
    mask = np.zeros(shape, bool)
    mask[lo[1]:hi[1], lo[0]:hi[0]] = box
    return mask


def labels(cell: np.ndarray, shape) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    if cell.size > 1:  # -99999: not contoured
        assert cell.shape == (65, 2) and not cell[32].any(), cell.shape
        mask[inside(curve(cell[33:]), shape)] = 2
        mask[inside(curve(cell[:32]), shape)] = 1
    return mask


info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for case in sys.argv[3:] or info["cases"] + info["development"]:
    images = loadmat(io.BytesIO(archive.extractfile(f"sol_yxzt_{case}.mat").read()))["sol_yxzt"]  # y, x, z, t
    drawn = loadmat(io.BytesIO(contours.read(f"manual_seg/manual_seg_32points_{case}.mat")))["manual_seg_32points"]  # z, t
    assert drawn.shape == images.shape[2:], f"{case}: {drawn.shape} contours for {images.shape} images"
    cavity = [sum(area(curve(c[:32])) for c in drawn[:, t] if c.size > 1) for t in range(drawn.shape[1])]
    phases = {"fixed": int(np.argmax(cavity)), "moving": int(np.argmin(cavity))}
    (out / case).mkdir(parents=True, exist_ok=True)
    pixel, between = spacing[case]
    for side, t in phases.items():
        stack = np.ascontiguousarray(np.moveaxis(images[:, :, :, t], 2, 0))  # z, y, x
        maps = np.stack([labels(drawn[z, t], stack.shape[1:]) for z in range(len(stack))])
        for array, name in ((stack, f"{side}_MR.nii.gz"), (maps, f"{side}_labels.nii.gz")):
            image = sitk.GetImageFromArray(array)
            image.SetSpacing((pixel, pixel, between))
            sitk.WriteImage(image, str(out / case / name), True)
    millilitres = np.array(cavity) * pixel * pixel * between / 1000
    print(case, f"{len(images[0, 0])} slices x {between} mm, pixels {pixel} mm,",
          f"ED frame {phases['fixed'] + 1} ({millilitres[phases['fixed']]:.0f} ml), ES frame {phases['moving'] + 1} ({millilitres[phases['moving']]:.0f} ml)", flush=True)
