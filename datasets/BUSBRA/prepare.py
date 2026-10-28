"""BUS-BRA, breast ultrasound images with each tumour outlined by hand: one folder a patient, from the Zenodo record's
one archive (BUSBRA.zip of record 8231412, doi:10.5281/zenodo.8231412, 133,917,740 bytes, no account).

    python prepare.py --pool OUT              one empty folder a patient, named by its first image, for fidopt draw
    python prepare.py SOURCE OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

SOURCE is BUSBRA.zip, local or at its URL (https://zenodo.org/api/records/8231412/files/BUSBRA.zip/content), from which
only the members asked for are read (HTTP range requests). A Zenodo record is a fixed version: the archive's central
directory, every member's name and CRC-32, read on 2026-10-21, is pinned by its SHA-256 (DIRECTORY), and zipfile checks
each member read against its CRC-32.

A patient (bus_data.csv's Case) has one tumour, seen in one image (bus_<n>-s) or in two (bus_<n>-l and bus_<n>-r, the
provider's left and right views). The case is the patient's first image in that order, -l or -s, and is named by it.

image.nii.gz is the image as stored (Images/bus_<n>-<x>.png, grey, 8 bits); the PNGs give no pixel size (their pHYs
chunk has no unit), so its spacing is 1. labels.nii.gz is the provider's mask (Masks/mask_<n>-<x>.png), the tumour made
label 1, breast_tumour. Nothing else is changed. Needs SimpleITK, numpy and Pillow, and requests for the URL.
"""
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

HERE = Path(__file__).parent
URL = "https://zenodo.org/api/records/8231412/files/BUSBRA.zip/content"
DIRECTORY = "c4eb6c2e980a48862a8825229893cf150502ffaba81abfcad863c6ccba94dcb4"


def archive(source: str):
    z = open_zip(source)
    listing = json.dumps(sorted((i.filename, i.CRC) for i in z.infolist()))
    if hashlib.sha256(listing.encode()).hexdigest() != DIRECTORY:
        raise SystemExit(f"{source}: not the archive of record 8231412 pinned here")
    return z


def first_images(z) -> list[str]:
    """Each patient's first image, by its ID."""
    first = {}
    for row in sorted(csv.DictReader(io.TextIOWrapper(z.open("BUSBRA/bus_data.csv"), "utf-8")), key=lambda r: r["ID"]):
        first.setdefault(row["Case"], row["ID"])
    return sorted(first.values())


def write(z, case: str, out: Path) -> None:
    grey = np.array(Image.open(io.BytesIO(z.read(f"BUSBRA/Images/{case}.png"))))
    mask = np.array(Image.open(io.BytesIO(z.read(f"BUSBRA/Masks/mask_{case.removeprefix('bus_')}.png"))).convert("L"))
    assert grey.ndim == 2 and grey.dtype == np.uint8 and mask.shape == grey.shape, f"{case}: not a grey image and its mask"
    assert set(np.unique(mask)) <= {0, 255} and mask.any(), f"{case}: the mask is not binary, or empty"
    tumour = mask == 255
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    image = sitk.GetImageFromArray(grey)
    labels = sitk.GetImageFromArray(tumour.astype(np.uint8))
    labels.CopyInformation(image)
    sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
    sitk.WriteImage(labels, str(folder / "labels.nii.gz"), True)
    print(case, f"tumour {tumour.mean():.1%} of the image", flush=True)


def main() -> None:
    if sys.argv[1] == "--pool":
        for case in first_images(archive(URL)):
            (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
        return
    z, out = archive(sys.argv[1]), Path(sys.argv[2])
    info = json.loads((HERE / "dataset.json").read_text())
    pool = set(first_images(z))
    for case in sys.argv[3:] or info["cases"] + info["development"]:
        if case not in pool:
            raise SystemExit(f"{case}: not a patient's first image")
        write(z, case, out)


if __name__ == "__main__":
    main()
