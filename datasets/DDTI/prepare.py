"""DDTI, thyroid ultrasound images with each nodule outlined in the provider's web tool: one folder a case, from the provider's
archive "DDTI first version" (thyroid.zip, CIM@LAB, Universidad Nacional de Colombia, 17,982,416 bytes, its members dated March 2015).

    python prepare.py --pool OUT              one empty folder a case of the pool, for fidopt draw
    python prepare.py SOURCE OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

SOURCE is the archive, local or at a URL. CIM@LAB's page and archive (cimalab.unal.edu.co/applications/thyroid/) are
gone from the university's site, so the URL is the Wayback Machine's copy of 28 July 2024 (WAYBACK), from which only the
members asked for are read (HTTP range requests); the Wayback Machine answers a range with a 404 now and then, so a
member is asked again. The archive carries no version: its central directory, every member's name and CRC-32, read on
2026-10-21, is pinned by its SHA-256 (DIRECTORY), and zipfile checks each member read against its CRC-32.

A case is the provider's case <n> (<n>.xml, images <n>_<k>.jpg), named by its number. The pool is the cases whose XML
gives a TI-RADS score, the paper's patients described by its radiologists, less those whose first outlined image has an
outline cut short (the provider stored an outline in 2,500 characters) or none: 291 cases.

image.nii.gz is the case's first outlined image (<n>_<k>.jpg, 560 x 360) as stored, in colour, one vector of three
components a pixel; the files give no pixel size, so its spacing is 1. labels.nii.gz is that image's outlines (<mark> of
<n>.xml, freehand polygons in pixels, x the column and y the row), each filled, label 1, thyroid_nodule; the arrows
the tool also stored (8, in 6 cases) are left out. Nothing else is changed.
Needs SimpleITK, numpy and Pillow, and requests for a URL.
"""
import hashlib
import io
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

HERE = Path(__file__).parent
WAYBACK = "https://web.archive.org/web/20240728013736id_/http://cimalab.unal.edu.co/applications/thyroid/thyroid.zip"
DIRECTORY = "0d409ca2289793a53c948f27df5ced4a54b049feb62ba04d438954c91276397e"


def read(z, name: str) -> bytes:
    for attempt in range(5):
        try:
            return z.read(name)
        except OSError:  # requests' HTTPError: the Wayback Machine's 404 on a range it serves the next time
            if attempt == 4:
                raise
            time.sleep(10)


def outlines(z, case: str) -> tuple[str, list] | None:
    """The case's first outlined image and its polygons, or None when it has no TI-RADS score or that outline is cut
    short or empty."""
    root = ET.fromstring(read(z, f"{case}.xml").decode("utf-8", "replace"))
    if not (root.findtext("tirads") or "").strip():
        return None
    marks = {int(m.findtext("image")): (m.findtext("svg") or "").strip() for m in root.findall("mark")}
    first = min(marks)
    try:
        regions = json.loads(marks[first])
    except ValueError:  # an outline cut at 2,500 characters is no JSON
        return None
    polygons = [[(p["x"], p["y"]) for p in r["points"]] for r in regions if r["regionType"] == "freehand"]  # not arrows
    return (f"{case}_{first}.jpg", polygons) if polygons else None


def write(z, case: str, out: Path) -> None:
    image_name, polygons = outlines(z, case)
    photo = np.array(Image.open(io.BytesIO(read(z, image_name))))
    assert photo.ndim == 3 and photo.shape[2] == 3 and photo.dtype == np.uint8, f"{image_name}: not an RGB image"
    height, width = photo.shape[:2]
    canvas = Image.new("L", (width, height))
    for polygon in polygons:
        assert all(0 <= x < width and 0 <= y < height for x, y in polygon), f"{image_name}: an outline off the image"
        ImageDraw.Draw(canvas).polygon(polygon, fill=1, outline=1)
    nodule = np.array(canvas)
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    image = sitk.GetImageFromArray(photo, isVector=True)
    labels = sitk.GetImageFromArray(nodule)
    labels.CopyInformation(image)
    sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
    sitk.WriteImage(labels, str(folder / "labels.nii.gz"), True)
    print(case, image_name, f"{len(polygons)} outline(s), nodule {nodule.mean():.1%} of the image", flush=True)


def main() -> None:
    source = WAYBACK if sys.argv[1] == "--pool" else sys.argv[1]
    z = open_zip(source)
    if hashlib.sha256(json.dumps(sorted((i.filename, i.CRC) for i in z.infolist())).encode()).hexdigest() != DIRECTORY:
        raise SystemExit(f"{source}: not the archive pinned here")
    cases = sorted((n.removesuffix(".xml") for n in z.namelist() if n.endswith(".xml")), key=int)
    if sys.argv[1] == "--pool":
        for case in cases:
            if outlines(z, case):
                (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
        return
    out, info = Path(sys.argv[2]), json.loads((HERE / "dataset.json").read_text())
    for case in sys.argv[3:] or info["cases"] + info["development"]:
        if case not in cases or not outlines(z, case):
            raise SystemExit(f"{case}: not in the pool")
        write(z, case, out)


if __name__ == "__main__":
    main()
