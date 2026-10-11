"""York Cardiac MRI: one folder a patient, from York University's cardiac MRI dataset
(http://jtl.lassonde.yorku.ca/software/datasets/, "Cardiac MRI Dataset": mrimages.tar.gz, manual_seg.zip and
metadata.txt at https://data.nvision.eecs.yorku.ca/datasets/MRI/, direct links, no account).

    python prepare.py RAW OUT CASE...

RAW holds manual_seg.zip, metadata.txt and the subjects' sol_yxzt_pat<N>.mat, which can be streamed out of the 438 MB
archive without storing it (curl -sL .../mrimages.tar.gz | tar xzf - sol_yxzt_pat1.mat ...). CASE is a subject as the
files name it (pat1). Needs numpy, scipy and SimpleITK.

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
import sys
import zipfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy.interpolate import CubicSpline
from scipy.io import loadmat

raw, out, wanted = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
spacing = {f"pat{p[0]}": (float(p[1]), float(p[2])) for p in map(str.split, (raw / "metadata.txt").read_text().splitlines()[1:]) if p}
contours = zipfile.ZipFile(raw / "manual_seg.zip")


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


for case in wanted:
    images = loadmat(raw / f"sol_yxzt_{case}.mat")["sol_yxzt"]  # y, x, z, t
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
