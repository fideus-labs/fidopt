"""PFUS1, transperineal ultrasound of the female pelvic floor in the midsagittal plane with eight structures outlined: one
folder a patient, the first frame of the patient's video, from the deposit on Zenodo (record 10800787,
doi:10.5281/zenodo.10800787, pfus1.zip, 5.8 GB).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The pool is the archive's 110 patient folders, P000 to P109. data/<patient>/frame_<k>.png is frame k of the patient's
video and frame_<k>.json its eight polygons, a list of {"label": ..., "pol": [[x, y], ...]} in pixels. Only frame_000 is
used: the sonographers drew the frames they chose and the frames between were interpolated, so any later frame may be
interpolated, while the first, where the tracks start, was drawn. Only these two members are read, by range requests,
nothing written to RAW; the archive's listing (each member's name, CRC-32 and size) is pinned by its SHA-256, and
zipfile checks every member read against its CRC-32.

image.nii.gz is the frame as stored, in colour, one vector of red, green and blue a pixel (the scanner's tinted grey);
the files give no pixel size, so its spacing is 1. labels.nii.gz paints each polygon with Pillow under its value in
LABELS; a pixel two polygons cover takes the higher value, and the count of such pixels is printed.
Needs SimpleITK, numpy and Pillow, and requests.
"""
import hashlib
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

HERE = Path(__file__).parent
URL = "https://zenodo.org/api/records/10800787/files/pfus1.zip/content"
LISTING = "5488497be194546f77422e364427817c9bb715d0f066d6cee999e7655a10d903"  # pfus1.zip: name, CRC-32, size
LABELS = {"Pubis": 1, "Urethra": 2, "Bladder": 3, "Vagina": 4, "Uterus": 5, "Anus": 6, "Rectum": 7, "Levator ani muscle": 8}


def archive():
    z = open_zip(URL)
    listing = "".join(f"{i.filename}\t{i.CRC:08x}\t{i.file_size}\n" for i in sorted(z.infolist(), key=lambda i: i.filename))
    if hashlib.sha256(listing.encode()).hexdigest() != LISTING:
        raise SystemExit("pfus1.zip: not the archive pinned")
    return z


def main() -> None:
    if sys.argv[1] == "--pool":
        for name in archive().namelist():
            if match := re.fullmatch(r"data/(P\d{3})/frame_000\.png", name):
                (Path(sys.argv[2]) / match[1]).mkdir(parents=True, exist_ok=True)
        return
    out = Path(sys.argv[2])
    info = json.loads((HERE / "dataset.json").read_text())
    z = archive()
    for case in sys.argv[3:] or info["cases"] + info["development"]:
        frame = Image.open(io.BytesIO(z.read(f"data/{case}/frame_000.png")))
        polygons = {p["label"]: p["pol"] for p in json.loads(z.read(f"data/{case}/frame_000.json"))}
        assert frame.mode == "RGB" and polygons.keys() == LABELS.keys(), case
        masks = []
        for name, value in LABELS.items():
            mask = Image.new("L", frame.size)
            ImageDraw.Draw(mask).polygon([tuple(xy) for xy in polygons[name]], fill=value)
            masks.append(np.array(mask))
        masks = np.stack(masks)
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        image = sitk.GetImageFromArray(np.array(frame), isVector=True)
        labels = sitk.GetImageFromArray(masks.max(0))
        labels.CopyInformation(image)
        sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
        sitk.WriteImage(labels, str(folder / "labels.nii.gz"), True)
        print(case, frame.size, f"structures {(masks.max(0) > 0).mean():.0%} of the image, "
              f"{((masks > 0).sum(0) > 1).sum()} pixels under two", flush=True)


if __name__ == "__main__":
    main()
