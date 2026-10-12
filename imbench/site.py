"""The benchmark as a static site: one page that holds everything it shows.

    imbench site OUT      writes OUT/index.html, OUT/logo.svg, OUT/thumbs/<dataset>.png, and OUT/previews -> $IMBENCH_PREVIEWS

The page is the results, the dataset and method descriptors, the machines and the protocol, read from the repository
at generation time: it is regenerated, never edited. Its sources are in web/: index.html, style.css, and the scripts in
the order SCRIPTS gives, inlined into the one page. OUT is a whole website for any static host (the routes are in the
fragment of the address, so it works under any path); `imbench site OUT --serve 8090` also serves it locally.
"""
import datetime
import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from . import __version__, tables
from .corpus import REPOSITORY, datasets, descriptor, tracks
from .run import applies

ROW = ("dice", "hd95", "tre", "rtre", "sdlogj", "folds", "seconds", "labels_lost", "error")
WEB = Path(__file__).with_name("web")
SCRIPTS = ("model.js", "view.js", "tables.js", "viewer.js", "pages.js", "app.js")
OWN = {"fixed", "moving", "labels_fixed", "labels_moving", "points_fixed", "points_moving"}  # a pair's own previews


def finite(value):
    """JSON has no NaN and no infinity: they become null, at any depth."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    return [finite(v) for v in value] if isinstance(value, (list, tuple)) else value


def previews(dataset: str) -> dict:
    """{pair: {labels, points, methods, carried}} of the preview images kept for the dataset: which images' label maps
    and landmarks can be drawn, which methods' results can be looked at, and which of those carry the moving labels."""
    if not os.environ.get("IMBENCH_PREVIEWS"):
        return {}
    root, out = Path(os.environ["IMBENCH_PREVIEWS"]) / dataset, {}
    for pair in descriptor(dataset)["cases"]:
        files = {p.name[:-7] for p in (root / pair).glob("*.nii.gz")}
        if {"fixed", "moving"} <= files:
            carried = {name[7:] for name in files if name.startswith("labels_")} - {"fixed", "moving"}
            out[pair] = {"labels": [s for s in ("fixed", "moving") if f"labels_{s}" in files],
                         "points": [s for s in ("fixed", "moving") if f"points_{s}" in files],
                         "methods": sorted(files - OWN - {f"labels_{m}" for m in carried}), "carried": sorted(carried)}
    return out


def thumbnail(dataset: str, out: Path) -> bool:
    """out/thumbs/<dataset>.png: the middle slice of the first pair (a 2D pair whole), fixed and moving side by side,
    each with its own annotations in colour (green, red), the patient's front up and right on the left. False when there
    is no preview."""
    if not os.environ.get("IMBENCH_PREVIEWS"):
        return False
    folder = Path(os.environ["IMBENCH_PREVIEWS"]) / dataset / descriptor(dataset)["cases"][0]
    if not (folder / "fixed.nii.gz").exists():
        return False
    halves = []
    for side, colour in (("fixed", (62, 196, 109)), ("moving", (229, 83, 61))):
        image = sitk.ReadImage(str(folder / f"{side}.nii.gz"))
        if image.GetDimension() == 2:  # one slice: a volume of one, which the slicing below shows as stored
            image = sitk.JoinSeries(image)
        marks = np.zeros(sitk.GetArrayViewFromImage(image).shape, bool)  # the outlines of its labels, its landmarks
        if (folder / f"labels_{side}.nii.gz").exists():
            marks |= sitk.GetArrayFromImage(sitk.LabelContour(sitk.Cast(sitk.ReadImage(str(folder / f"labels_{side}.nii.gz")), sitk.sitkUInt32))) > 0
        if (folder / f"points_{side}.nii.gz").exists():
            marks |= sitk.GetArrayFromImage(sitk.ReadImage(str(folder / f"points_{side}.nii.gz"))) > 0
        arrays = [sitk.GetArrayFromImage(image)] + ([marks.astype(np.uint8)] if marks.any() else [])
        # array axes are k, j, i; the slice is across the index axis closest to the head-foot direction
        direction = np.array(image.GetDirection()).reshape(3, 3)          # column c: the world direction of index axis c
        across = int(np.argmax(np.abs(direction[2])))
        inplane = [c for c in range(3) if c != across]
        columns = max(inplane, key=lambda c: abs(direction[0, c]))      # the one closest to right-left, shown across
        rows = next(c for c in inplane if c != columns)
        def slab(array, half=0):  # the middle slice, or the most of a few around it (a landmark shows near its slice)
            axis, middle = 2 - across, array.shape[2 - across] // 2
            cut = np.take(array, range(max(0, middle - half), min(array.shape[axis], middle + half + 1)), axis=axis).max(axis=axis)
            cut = cut if 2 - rows < 2 - columns else cut.T  # rows first
            if direction[1, rows] < 0:
                cut = cut[::-1]  # the front (small y in LPS) up
            if direction[0, columns] < 0:
                cut = cut[:, ::-1]  # the patient's right (small x) on the left
            return cut
        grey = slab(arrays[0])
        rgb = np.repeat(grey[..., None], 3, axis=2).astype(np.uint8)
        if len(arrays) > 1:
            rgb[slab(arrays[1], half=2) > 0] = colour
        halves.append(rgb)
    height = max(h.shape[0] for h in halves)
    halves = [np.pad(h, ((0, height - h.shape[0]), (0, 0), (0, 0))) for h in halves]
    (out / "thumbs").mkdir(exist_ok=True)
    sitk.WriteImage(sitk.GetImageFromArray(np.concatenate(halves, axis=1), isVector=True), str(out / "thumbs" / f"{dataset}.png"))
    return True


def data() -> dict:
    sets = {}
    methods = sorted(p.parent.name for p in (REPOSITORY / "methods").glob("*/method.json")
                     if json.loads(p.read_text()).get("board", True))
    for name in datasets():
        info, loaded = descriptor(name), tables.load(name)
        board = []
        for (method, machine), line in tables.board(name):
            rows = loaded[(method, machine)]
            entry = {"method": method, "machine": machine, **line, "notes": tables.notes(method, name),
                     "rows": {case: {k: row[k] for k in ROW if k in row} for case, row in rows.items()}}
            if "official" in info:
                entry["official"] = tables.official(name, rows)
            board.append(entry)
        sets[name] = {**{k: v for k, v in info.items() if k != "source"}, "board": board, "previews": previews(name),
                      "not_applicable": [m for m in methods if not applies(m, name)]}
        published = REPOSITORY / "datasets" / name / "published.json"  # what the challenge's organisers published
        if published.exists():
            sets[name]["published"] = json.loads(published.read_text())
    boards = tracks()
    for name, track in boards.items():
        track["board"] = [{"method": method, **line} for method, line in tables.track(name)]
    return finite({
        "version": __version__, "generated": datetime.date.today().isoformat(), "datasets": sets, "tracks": boards,
        "methods": {m: json.loads((REPOSITORY / "methods" / m / "method.json").read_text()) for m in methods},
        "machines": {p.parent.name: json.loads(p.read_text()) for p in sorted((REPOSITORY / "results").glob("*/machine.json"))},
        "screening": json.loads((REPOSITORY / "datasets" / "screening.json").read_text()),
        "tools": json.loads((REPOSITORY / "datasets" / "truth_tools.json").read_text()), "thumbs": [],
        "protocol": (REPOSITORY / "PROTOCOL.md").read_text()})


def build(out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    content = data()
    content["thumbs"] = [name for name in content["datasets"] if thumbnail(name, out)]
    page = (WEB / "index.html").read_text().replace("/*STYLE*/", (WEB / "style.css").read_text())
    page = page.replace("/*SCRIPT*/", "\n".join((WEB / name).read_text() for name in SCRIPTS))
    # "</" inside the data would close the script element that carries it
    page = page.replace("__DATA__", json.dumps(content, separators=(",", ":")).replace("</", "<\\/"))
    for name in ("index.html", "404.html"):  # an address that is not a file falls back on the page itself
        (out / name).write_text(page)
    shutil.copy(REPOSITORY / "docs" / "logo.svg", out / "logo.svg")
    (out / ".nojekyll").touch()  # GitHub Pages: serve the files as they are
    link = out / "previews"
    if os.environ.get("IMBENCH_PREVIEWS") and not link.exists():
        link.symlink_to(Path(os.environ["IMBENCH_PREVIEWS"]).resolve(), target_is_directory=True)
    return out / "index.html"
