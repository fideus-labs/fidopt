"""DDTI, thyroid ultrasound images with each nodule outlined in the provider's web tool: one folder a case, from the provider's
archive "DDTI first version" (thyroid.zip, CIM@LAB, Universidad Nacional de Colombia, 17,982,416 bytes, its members dated March 2015).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

CIM@LAB's page and archive (cimalab.unal.edu.co/applications/thyroid/) are gone from the university's site, so the
archive is the Wayback Machine's copy of 28 July 2024 (WAYBACK), downloaded whole to RAW/thyroid.zip when it is not
there (the Wayback Machine answers range requests unreliably) and checked against its MD5; zipfile checks each member
read against its CRC-32.

A case is the provider's case <n> (<n>.xml, images <n>_<k>.jpg), named by its number. The pool is the cases whose XML
gives a TI-RADS score, the paper's patients described by its radiologists, less those whose first outlined image has an
outline cut short (the provider stored an outline in 2,500 characters) or none: 291 cases, listed in POOL.

image.nii.gz is the case's first outlined image (<n>_<k>.jpg, 560 x 360) as stored, in colour, one vector of three
components a pixel; the files give no pixel size, so its spacing is 1. labels.nii.gz is that image's outlines (<mark> of
<n>.xml, freehand polygons in pixels, x the column and y the row), each filled, label 1, thyroid_nodule; the arrows
the tool also stored (8, in 6 cases) are left out. Nothing else is changed.
Needs SimpleITK, numpy, Pillow and requests.
"""
import io
import json
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import download_file

HERE = Path(__file__).parent
WAYBACK = "https://web.archive.org/web/20240728013736id_/http://cimalab.unal.edu.co/applications/thyroid/thyroid.zip"
MD5 = "c317caf5505ac19b178562eecb4bbe58"  # 17,982,416 bytes
#: the cases outlines() keeps of the archive's 390
POOL = """
2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 38 39 40 41 42 43 44 45
46 47 48 49 50 51 52 53 55 56 57 61 65 66 67 68 70 73 74 76 78 79 80 81 82 83 85 86 88 89 90 91 93 94 95 98 100 101 102
103 105 107 108 109 110 111 112 113 115 118 119 121 122 123 125 126 128 129 130 131 134 135 137 141 142 143 144 148 151
153 154 155 156 160 162 164 167 168 170 171 172 174 177 178 179 180 184 185 186 187 190 192 193 194 195 198 201 202 204
206 207 209 211 212 214 215 216 217 219 220 221 224 225 227 228 231 233 236 242 243 244 246 247 248 251 252 255 257 258
259 261 263 264 265 267 268 269 270 271 272 275 277 278 279 281 282 283 284 285 286 288 289 290 291 292 293 294 295 296
297 298 299 300 301 302 303 304 305 306 307 308 309 310 311 313 314 315 316 317 318 319 320 321 329 330 331 333 334 335
336 337 338 339 340 341 342 343 344 345 346 347 348 350 351 352 353 354 355 356 357 358 359 360 361 362 363 364 365 366
367 368 369 370 371 372 373 374 375 376 377 378 379 380 381 382 383 384 386 387 390 391 392 394 395 397 398 399 400
""".split()


def outlines(z, case: str) -> tuple[str, list] | None:
    """The case's first outlined image and its polygons, or None when it has no TI-RADS score or that outline is cut
    short or empty."""
    root = ET.fromstring(z.read(f"{case}.xml").decode("utf-8", "replace"))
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
    photo = np.array(Image.open(io.BytesIO(z.read(image_name))))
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
    if sys.argv[1] == "--pool":
        for case in POOL:
            (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
        return
    z = zipfile.ZipFile(download_file(Path(sys.argv[1]) / "thyroid.zip", WAYBACK, MD5))
    out, info = Path(sys.argv[2]), json.loads((HERE / "dataset.json").read_text())
    for case in sys.argv[3:] or info["cases"] + info["development"]:
        if case not in POOL:
            raise SystemExit(f"{case}: not in the pool")
        write(z, case, out)


if __name__ == "__main__":
    main()
