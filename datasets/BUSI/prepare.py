"""BUSI, breast ultrasound images with each lesion outlined by hand: one folder an image, from the provider's one archive
(Dataset_BUSI.zip, Cairo University, scholar.cu.edu.eg/Dataset_BUSI.zip, 205,873,341 bytes, Last-Modified 2019-09-05).

    python prepare.py --pool OUT              one empty folder an image of the pool, for fidopt draw
    python prepare.py SOURCE OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

SOURCE is the archive, local or at a URL. Cairo University's site now puts a reCAPTCHA before every page and file, so
the URL is the Wayback Machine's copy of 31 May 2023 (WAYBACK, its ETag "c4560bd-591caeb05cb00"), from which only the
members asked for are read (HTTP range requests); the Wayback Machine answers a range with a 404 now and then, so a
member is asked again. The archive carries no version: its central directory, every member's name and CRC-32, read on
2026-10-21, is pinned by its SHA-256 (DIRECTORY), and zipfile checks each member read against its CRC-32. Its members are
byte for byte those whose MD5 SonoCorpus records (Zenodo 22770825).

The pool comes from the list of Pawłowska, Karwat and Żołek (Letter to the editor, Data in Brief 2023; Mendeley Data
k8t3gnx9h6, dataset_comment_list.csv, pinned by its SHA-256): one row a group of images showing one view, all 780 in
587 groups. A group counts once, by its image of lowest number; groups the list objects to (axilla, needle, multiclass:
filed as both benign and malignant) and groups of normal images, which have no lesion, are left out: 457 images.

A case is named by its class and number, benign_<n> or malignant_<n>, for <class> (<n>).png. image.nii.gz is the image as
stored, in colour, one vector of three components a pixel (an opaque alpha is dropped); the files give no pixel size, so
its spacing is 1. labels.nii.gz is the union of the image's masks (<class> (<n>)_mask.png, and _mask_1, _mask_2 where it
has several), label 1, breast_tumour. Nothing else is changed. Needs SimpleITK, numpy and Pillow, and requests for a URL.
"""
import csv
import hashlib
import io
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session, open_zip

HERE = Path(__file__).parent
WAYBACK = "https://web.archive.org/web/20230531014526id_/https://scholar.cu.edu.eg/Dataset_BUSI.zip"
DIRECTORY = "1e827d979b59230b5636dfc5a494e35cd9cda2367d5910c599c815c66011cd24"
GROUPS = ("https://data.mendeley.com/public-files/datasets/k8t3gnx9h6/files/41d7e047-07b3-4a4a-b89f-b9b70f6e9285/"
          "file_downloaded")
GROUPS_SHA256 = "e3c2abc0ce027401dc717bf8a7ec76442e30c3cda2df32a0bc8aa197ff1c74a4"


def pool() -> list[str]:
    """The first image of each group the list keeps, as case names."""
    data = _session().get(GROUPS, timeout=300).content
    if hashlib.sha256(data).hexdigest() != GROUPS_SHA256:
        raise SystemExit("dataset_comment_list.csv: not the file pinned")
    cases = []
    for row in csv.DictReader(io.StringIO(data.decode("utf-8-sig")), delimiter=";"):
        group = [re.fullmatch(r"(benign|malignant|normal) \((\d+)\)", name).groups() for name in row["Filename"].strip("{}").split("&")]
        if row["Objection"] or {kind for kind, _ in group} == {"normal"}:
            continue
        kind, number = min(group, key=lambda g: int(g[1]))
        assert {k for k, _ in group} == {kind}, row  # the list's multiclass groups are the only mixed ones
        cases.append(f"{kind}_{number}")
    return sorted(cases)


def read(z, name: str) -> bytes:
    for attempt in range(5):
        try:
            return z.read(name)
        except OSError:  # requests' HTTPError: the Wayback Machine's 404 on a range it serves the next time
            if attempt == 4:
                raise
            time.sleep(10)


def write(z, case: str, out: Path) -> None:
    kind, number = case.split("_")
    stem = f"Dataset_BUSI_with_GT/{kind}/{kind} ({number})"
    photo = np.array(Image.open(io.BytesIO(read(z, f"{stem}.png"))))
    if photo.ndim == 3 and photo.shape[2] == 4:
        assert (photo[..., 3] == 255).all(), f"{case}: a transparent pixel"
        photo = photo[..., :3]
    assert photo.ndim == 3 and photo.shape[2] == 3 and photo.dtype == np.uint8, f"{case}: not an RGB image"
    names = [n for n in z.namelist() if re.fullmatch(re.escape(stem) + r"_mask(_\d)?\.png", n)]
    lesion = np.zeros(photo.shape[:2], bool)
    for name in names:
        mask = np.array(Image.open(io.BytesIO(read(z, name))).convert("L"))
        assert mask.shape == lesion.shape and set(np.unique(mask)) <= {0, 255}, f"{name}: not a binary mask of the image"
        lesion |= mask == 255
    assert names and lesion.any(), f"{case}: no lesion"
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    image = sitk.GetImageFromArray(photo, isVector=True)
    labels = sitk.GetImageFromArray(lesion.astype(np.uint8))
    labels.CopyInformation(image)
    sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
    sitk.WriteImage(labels, str(folder / "labels.nii.gz"), True)
    print(case, f"{len(names)} mask(s), lesion {lesion.mean():.1%} of the image", flush=True)


def main() -> None:
    if sys.argv[1] == "--pool":
        for case in pool():
            (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
        return
    source, out = sys.argv[1], Path(sys.argv[2])
    z = open_zip(source)
    if hashlib.sha256(json.dumps(sorted((i.filename, i.CRC) for i in z.infolist())).encode()).hexdigest() != DIRECTORY:
        raise SystemExit(f"{source}: not the archive pinned here")
    info = json.loads((HERE / "dataset.json").read_text())
    eligible = set(pool())
    for case in sys.argv[3:] or info["cases"] + info["development"]:
        if case not in eligible:
            raise SystemExit(f"{case}: not in the pool")
        write(z, case, out)


if __name__ == "__main__":
    main()
