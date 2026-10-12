"""Aariz: one folder a pair of lateral cephalograms of two patients, from the dataset's archive (Aariz.zip, 2.1 GB,
md5 e0bd645bca6759abdae4f199d841bda6, figshare doi.org/10.6084/m9.figshare.27986417, no account).

    python prepare.py ARCHIVE OUT [PAIR ...]      ARCHIVE is Aariz.zip, or its URL
    python prepare.py ARCHIVE OUT --list          the pairs and their device, none written

From the URL (https://ndownloader.figshare.com/files/51041642) remotezip reads only the members asked for (HTTP range
requests), not the whole archive. The PAIRs named are written, by default the descriptor's test and development
cases. Uses SimpleITK and numpy, and requests and remotezip for the URL.

The pairs are made of the provider's test split (Aariz/test, "Test" in cephalogram_machine_mappings.csv), whose
landmarks no detector trained on the provider's training split has seen, and of three of its seven devices: ART Plus,
ProMax 2D and ProMax with ProTouch, the three whose pixel size in the CSV gives the same anatomy (a median distance
from sella to nasion of 71 to 73 mm over the whole dataset). The other four give 24 to 118 mm at the CSV's pixel size,
the same factor on every distance (0.33 to 1.65): their files were saved at another scale than the one the CSV gives,
so their millimetres are wrong, and they are left out. The images of one device are put in the order of
sha256("2026:AarizCeph:<id>") and paired two by two in that order, the first the fixed image: a patient enters one
pair only, and the last of an odd device (one ART Plus image) stays out. A pair is named <fixed id>_<moving id>.

Each image is written as delivered, its pixels decoded once by ITK (SimpleITK 2.5.6: the ART Plus PNGs as three
8-bit components a pixel, the ProMax JPEGs as one), with the device's pixel size from the CSV as its spacing in mm
(ITK would read the JPEGs' 199 dpi as 0.128 mm). The landmarks are the 29 of the senior orthodontists' file
(Annotations/Cephalometric Landmarks/Senior Orthodontists/<id>.json), the tracing after their correction (the
provider's own ground truth, the mean of the junior and senior files, keeps half of each correction), in the file's
order, written x y in pixels: x the column and y the row from 0, as the provider's code reads them
(github.com/manwaarkhd/aariz, dataset.py).
"""
import csv
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

DEVICES = ("ART Plus", "ProMax 2D", "ProMax with ProTouch")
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
members = {Path(n).stem: n for n in archive.namelist() if n.startswith("Aariz/test/Cephalograms/") and not n.endswith("/")}
rows = list(csv.DictReader(io.TextIOWrapper(archive.open("Aariz/cephalogram_machine_mappings.csv"), "utf-8")))
pixel = {r["cephalogram_id"]: float(r["pixel_size"]) for r in rows}
pairs = {}
for device in DEVICES:
    images = sorted((r["cephalogram_id"] for r in rows if r["mode"] == "Test" and r["machine"] == device),
                    key=lambda i: hashlib.sha256(f"2026:AarizCeph:{i}".encode()).hexdigest())
    pairs.update({f"{f}_{m}": (f, m, device) for f, m in zip(images[::2], images[1::2])})
assert all(f in members and m in members for f, m, _ in pairs.values()), "an image of the CSV is not in the archive"
if "--list" in sys.argv:
    print(*(f"{name}\t{device}" for name, (_, _, device) in pairs.items()), sep="\n")
    sys.exit()

info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for name in sys.argv[3:] or info["cases"] + info["development"]:
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    for side, image_id in zip(("fixed", "moving"), pairs[name][:2]):
        raw = folder / Path(members[image_id]).name
        raw.write_bytes(archive.read(members[image_id]))
        image = sitk.ReadImage(str(raw))
        raw.unlink()
        image.SetSpacing((pixel[image_id],) * 2), image.SetOrigin((0.0, 0.0)), image.SetDirection((1.0, 0.0, 0.0, 1.0))
        sitk.WriteImage(image, str(folder / f"{side}.nii.gz"), True)
        marks = json.loads(archive.read(f"Aariz/test/Annotations/Cephalometric Landmarks/Senior Orthodontists/{image_id}.json"))
        points = np.array([[m["value"]["x"], m["value"]["y"]] for m in marks["landmarks"]], float)
        assert len(points) == 29 and (points >= 0).all() and (points < image.GetSize()).all(), (image_id, "a landmark is missing or off the image")
        np.savetxt(folder / f"{side}_landmarks.txt", points, fmt="%g")
    print(name, "written", flush=True)
