"""Thumbnails of the datasets for the site: one square WebP image a dataset, from its first test case.

    python datasets/thumbs.py [DATASET ...]     every dataset in a track, or the ones named

An openly licensed dataset's thumbnail goes to docs/thumbs/, which is committed and used by the public site; any other
goes to $FIDOPT_WORK/thumbs/, for local builds only: a picture is a part of the data.

The image is a registration case's fixed image, a segmentation case's image, or a synthesis case's source, read from
the corpus ($FIDOPT_DATA) at the finest pyramid level within SIDE voxels a side. A volume shows the slice that holds the most
labels (or landmarks, or the middle of the body), in the plane it was acquired in, head or front up and the patient's
right on the left; a PET shows as a coronal maximum projection; a 2D image shows whole. The view is cropped square around the body, at the image's true aspect, windowed
for its modality, with the truth drawn as thin outlines and small dots, nothing filled.
"""
import csv
import os
import re
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fidopt import corpus, large, store  # noqa: E402

SIDE, OUT_PX = 768, 512
LINE = (160, 178, 255)  # the site's accent, for outlines and dots
LUNG = r"\b(lungs?|thorax|chest)\b"
BONE = r"\b(ears?|labyrinth|temporal bone|tooth|teeth|dental|implants?)\b"
LINE_DARK = (35, 52, 160)  # outlines on a white PET projection


def level_of(path) -> sitk.Image:
    return large.read(path, large.level(path, np.inf, SIDE)) if store.stored(path) else sitk.ReadImage(str(path))


def on_grid(path, grid: sitk.Image) -> np.ndarray:
    labels = level_of(path)
    if labels.GetSize() != grid.GetSize() or not np.allclose(labels.GetSpacing(), grid.GetSpacing()):
        labels = sitk.Resample(labels, grid, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
    return sitk.GetArrayFromImage(labels)


def points(path, grid: sitk.Image) -> np.ndarray:
    """A landmark file's points as continuous indices of ``grid`` (x, y[, z])."""
    with open(path) as f:
        rows = [r for r in csv.reader(f) if r]
    try:
        float(rows[0][0])
    except ValueError:
        rows = rows[1:]
    n = grid.GetDimension()
    return np.array([grid.TransformPhysicalPointToContinuousIndex([float(v) for v in r[-n:]]) for r in rows])


def window(values: np.ndarray, info: dict, hounsfield: bool) -> tuple[float, float]:
    """A CT in Hounsfield units: a lung, bone or soft-tissue window; anything else (a CBCT too): its 0.5th to 99.5th
    percentiles."""
    text = (info.get("anatomy", "") + " " + info.get("title", "")).lower()
    if hounsfield:
        if re.search(BONE, text):
            return -400.0, 1600.0
        return (-1000.0, 250.0) if re.search(LUNG, text) else (-175.0, 275.0)
    lo, hi = np.percentile(values, [0.5, 99.5]) if values.size else (0, 1)
    return float(lo), float(hi if hi > lo else lo + 1)


def otsu(values: np.ndarray) -> float:
    """Otsu's threshold of the values: the body against the background."""
    counts, edges = np.histogram(values, bins=256)
    p = counts / max(counts.sum(), 1)
    w, mu = np.cumsum(p), np.cumsum(p * (edges[:-1] + edges[1:]) / 2)
    between = (mu[-1] * w - mu) ** 2 / np.maximum(w * (1 - w), 1e-12)
    return float(edges[int(np.argmax(between)) + 1])


def world_axis(direction: np.ndarray, index_axis: int) -> int:
    """The world axis (0 x, 1 y, 2 z in LPS) an index axis runs closest to."""
    return int(np.argmax(np.abs(direction[:, index_axis])))


def view(image: sitk.Image, labels, marks, info: dict):
    """A 3D image's slice to show, as (picture, labels, dots, pixel aspect): across the thickest axis when the voxels
    are anisotropic (the plane it was acquired in), else across the head-foot axis; a PET as a coronal maximum
    projection. Rows run head to foot (or front to back), columns the patient's right to left (or front to back)."""
    grey = sitk.GetArrayFromImage(image)
    spacing, direction = np.array(image.GetSpacing()), np.array(image.GetDirection()).reshape(3, 3)
    pet = info.get("modalities", [""])[0] == "pet"
    if pet:
        across = next(a for a in range(3) if world_axis(direction, a) == 1)
    elif spacing.max() / spacing.min() > 1.5:
        across = int(np.argmax(spacing))
    else:
        across = next((a for a in range(3) if world_axis(direction, a) == 2), 2)
    inplane = [a for a in range(3) if a != across]
    rows = min(inplane, key=lambda a: {2: 0, 1: 1, 0: 2}[world_axis(direction, a)])
    columns = next(a for a in inplane if a != rows)
    axis = 2 - across  # numpy axes are z, y, x
    if pet:
        k = None
    elif labels is not None and labels.any():
        k = int(np.argmax((labels > 0).sum(axis=tuple(a for a in range(3) if a != axis))))
    elif marks is not None and len(marks):
        k = int(np.bincount(np.clip(np.round(marks[:, across]).astype(int), 0, grey.shape[axis] - 1)).argmax())
    else:
        body = grey > np.percentile(grey, 60)
        occupied = np.flatnonzero(body.any(axis=tuple(a for a in range(3) if a != axis)))
        k = int(occupied.mean()) if occupied.size else grey.shape[axis] // 2

    def flip_rows(a):
        w, sign = world_axis(direction, a), direction[world_axis(direction, a), a]
        return sign > 0 if w == 2 else sign < 0  # head (large z) at the top; else front (small y) or right at the top

    def oriented(a, reduce=None):
        s = a.max(axis=axis) if reduce else np.take(a, k, axis=axis)
        s = s if 2 - rows < 2 - columns else np.swapaxes(s, 0, 1)
        if flip_rows(rows):
            s = s[::-1]
        if flip_rows(columns):  # the same rule along the columns: right, front or head on the left
            s = s[:, ::-1]
        return s
    picture = oriented(grey, pet)
    lab = oriented(labels, pet) if labels is not None else None
    dots = None
    if marks is not None and len(marks) and not pet:
        near = np.abs(marks[:, across] - k) <= max(1.0, 3.0 / spacing[across])
        r, c = marks[near][:, rows].copy(), marks[near][:, columns].copy()
        if flip_rows(rows):
            r = picture.shape[0] - 1 - r
        if flip_rows(columns):
            c = picture.shape[1] - 1 - c
        dots = np.stack([c, r], 1)
    return picture, lab, dots, spacing[rows] / spacing[columns]


def render(dataset: str) -> Image.Image:
    info, case = corpus.descriptor(dataset), corpus.cases(dataset)[0]
    task = corpus.task(info)
    image = level_of(case.fixed if task == "registration" else case.image)
    channels = image.GetNumberOfComponentsPerPixel()
    if channels > 1 and not (image.GetDimension() == 2 and channels in (3, 4)):  # MR sequences, not a photograph: one of them
        names = info.get("channels", [])
        image = sitk.VectorIndexSelectionCast(image, next((names.index(c) for c in ("t1c", "t1", "flair", "t2") if c in names), 0))
    labels = marks = None
    if task == "registration" and case.labels:
        labels = on_grid(case.labels[0], image)
    elif task == "segmentation" and case.truth_labels:
        labels = on_grid(case.truth_labels, image)
    if task == "registration" and case.landmarks:
        marks = points(case.landmarks[0], image)
    if image.GetDimension() == 2:
        spacing = image.GetSpacing()
        cut, lab, dots, aspect = sitk.GetArrayFromImage(image), labels, (marks[:, :2] if marks is not None else None), spacing[1] / spacing[0]
    else:
        cut, lab, dots, aspect = view(image, labels, marks, info)
    pet = info.get("modalities", [""])[0] == "pet" and image.GetDimension() == 3
    # intensities to 8 bits, and the foreground the crop holds
    if cut.ndim == 3:  # a photograph
        rgb = np.clip(cut[..., :3].astype(np.float32), 0, None)
        rgb = (255 * rgb / max(float(np.percentile(rgb, 99.5)), 1e-6)).clip(0, 255).astype(np.uint8)
        fore = rgb.mean(axis=-1) > 20
    else:
        if info.get("modalities", [""])[0] == "ct" and cut.min() >= -50 and np.percentile(cut, 99) > 1200:
            cut = cut.astype(np.float32) - 1024  # a CT stored with air at 0: back to Hounsfield units
        border = np.concatenate([cut[0], cut[-1], cut[:, 0], cut[:, -1]])
        values, counts = np.unique(border, return_counts=True)
        pad = values[np.argmax(counts)]
        padded = (cut == pad) if (cut == pad).mean() > 0.02 else np.zeros(cut.shape, bool)  # the scanner's fill, not tissue
        inside = cut[~padded]
        hounsfield = info.get("modalities", [""])[0] == "ct" and cut.min() < -300  # a CBCT's values are not calibrated
        threshold = -500 if hounsfield else otsu(inside) if inside.size else 0
        fore = ~padded if padded.any() and not hounsfield else ~padded & (cut > threshold)  # a stripped image: all of it
        lo, hi = window(inside if inside.size else cut.ravel(), info, hounsfield)
        if pet:  # a maximum projection: the 98th percentile of the uptake, in SUV or in Bq/mL alike; the body is any uptake
            positive = cut[cut > 0]
            lo, hi = 0.0, float(np.percentile(positive, 98)) if positive.size else 1.0
            fore = ~padded & (cut > 0.1 * hi)
        g = ((cut.astype(np.float32) - lo) / (hi - lo)).clip(0, 1) * 255
        g[padded] = 0
        if pet:
            g = 255 - g  # a PET maximum projection reads dark on white
        rgb = np.repeat(g.astype(np.uint8)[..., None], 3, axis=2)
    # the crop: the foreground's box, a margin, made square in millimetres
    ys, xs = np.nonzero(fore) if fore.any() else (np.array([0, cut.shape[0] - 1]), np.array([0, cut.shape[1] - 1]))
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    side_mm = max((y1 - y0) * aspect, x1 - x0) * 1.08
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    box = (cx - side_mm / 2, cy - side_mm / aspect / 2, cx + side_mm / 2, cy + side_mm / aspect / 2)  # may pass the image
    background = (255, 255, 255) if pet else (0, 0, 0)
    canvas = Image.new("RGB", rgb.shape[1::-1], background)
    canvas.paste(Image.fromarray(rgb))
    picture = canvas.transform((OUT_PX, OUT_PX), Image.Transform.EXTENT, box, Image.Resampling.BICUBIC, fillcolor=background)
    if lab is not None and lab.any():
        big = np.array(Image.fromarray(lab.astype(np.int32)).transform((OUT_PX, OUT_PX), Image.Transform.EXTENT, box, Image.Resampling.NEAREST))
        edge = np.zeros(big.shape, bool)
        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            shifted = np.roll(big, (dy, dx), axis=(0, 1))
            edge |= (big != shifted) & ((big > 0) | (shifted > 0))
        base = np.asarray(picture).astype(np.float32)
        base[edge] = base[edge] * 0.15 + np.array(LINE if not pet else LINE_DARK) * 0.85
        picture = Image.fromarray(base.clip(0, 255).astype(np.uint8))
    if dots is not None and len(dots):
        draw = ImageDraw.Draw(picture)
        sx, sy = OUT_PX / (box[2] - box[0]), OUT_PX / (box[3] - box[1])
        for x, y in dots:
            px, py = (x + 0.5 - box[0]) * sx, (y + 0.5 - box[1]) * sy
            draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=LINE, outline=(255, 255, 255), width=1)
    return picture


if __name__ == "__main__":
    public, local = corpus.REPOSITORY / "docs" / "thumbs", Path(os.environ.get("FIDOPT_WORK", "")) / "thumbs"
    names = sys.argv[1:] or sorted({n for t in corpus.tracks().values() for n in t["datasets"]})
    for name in names:
        out = public if corpus.admitted(name) else local if os.environ.get("FIDOPT_WORK") else None
        if out is None:
            print(f"{name}: not openly licensed and no $FIDOPT_WORK: skipped", flush=True)
            continue
        try:
            picture = render(name)
        except Exception as error:  # noqa: BLE001  a dataset not built here, or unreadable: no thumbnail
            print(f"{name}: no thumbnail ({type(error).__name__}: {str(error)[:120]})", flush=True)
            continue
        out.mkdir(parents=True, exist_ok=True)
        picture.save(out / f"{name}.webp", quality=88, method=6)
        print(name, out.name if out == public else "local", flush=True)
