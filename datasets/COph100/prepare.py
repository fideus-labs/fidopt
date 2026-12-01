"""COph100: one folder an eye, its first and last sessions, from the dataset's archive (COph100.zip, 128,066,919 bytes,
md5 9b31a61ccc6b5093a5d1d6b3eb7c0f2d, https://ndownloader.figshare.com/files/51235925) and the images of RIDIRP, the
collection COph100 was picked from (images.zip, 2,692,475,985 bytes, md5 6aed2fa62d7dec513d931b34520c678d,
https://ndownloader.figshare.com/files/43152595).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Both zips are read from figshare by HTTP range requests, without an account, only the members of the eyes asked for:
their sizes are checked against the ones pinned (the MD5s are figshare's, not checked) and zipfile checks each member's
CRC. Nothing is kept in RAW but a photograph while it is decoded. The pool is the 56 cases below, one eye an infant,
from COph100.zip's member list. Uses SimpleITK, numpy and requests.

COph100 holds 100 eyes of 56 infants (folders 003 and 003-1: the two eyes of infant 003), each image a LabelMe file
of its ten points, numbered alike in every session of the eye. The image a LabelMe file embeds is LabelMe's own
re-encoding of the photograph (a JPEG at half its size): the photograph itself is RIDIRP's, where COph100's own
Copy_COph100_from_ROP.py takes it, images/<infant>/<series>/<name>.jpg, and is written as delivered, its colour
pixels decoded once from the JPEG (ITK's own libjpeg, SimpleITK 2.5.6), with a spacing of 1: the files carry a JPEG
density of 96 dpi, which ITK reads as a pixel of 0.26 mm, and the camera gives no pixel size, so every distance is in
pixels. LabelMe gives a point's x, y in pixels from the image's top left corner, the first pixel's centre at 0.5.

A case is one eye, the first in the order of sha256("2026:COph100:<eye>") of its infant's eyes, so that no two cases
share an infant: its last session is the fixed image (the paper's reference) and its first the moving one (the
paper's query); the other sessions stay out. The points are paired by their number, as written, but for two errors
in the cases' files: the last session of 050-1 numbers two points 2 and none 3, and its third point is point 3 (third
in the file as in the eye's two other files, and where they place point 3; numbered 2, the pair leaves 52 px after
its rigid fit instead of 8); point 10 of 051-1's last session lies about 40 px down its vessel from the branching
where the eye's three other sessions place it, and is left out: that case has nine pairs.
"""
import hashlib
import json
import re
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

COPH100 = "https://ndownloader.figshare.com/files/51235925", 128066919
IMAGES = "https://ndownloader.figshare.com/files/43152595", 2692475985
NUMBER = {"050_M_GA32_BW1790_PA41_DG0_PF0_D1_S03_3": {2: "3"}}  # a file's point numbered as another: its number
WRONG = {"051-1": 10}  # a point placed elsewhere in one of the case's two images: left out


def archive(url: str, size: int):
    zip = open_zip(url, expires=5)  # figshare's signed links last 10 s
    if zip.fp.raw.size != size:
        raise SystemExit(f"{url} is not the archive pinned")
    return zip


points = archive(*COPH100)
files = defaultdict(list)  # eye -> its LabelMe files
for name in points.namelist():
    if name.endswith(".json"):
        files[name.split("/")[0]].append(name)
series = lambda name: int(re.search(r"_S(\d+)_\d+\.json$", name)[1])
order = lambda eye: hashlib.sha256(f"2026:COph100:{eye}".encode()).hexdigest()
infants = defaultdict(list)
for eye in files:
    infants[eye.split("-")[0]].append(eye)
pool = sorted(min(eyes, key=order) for eyes in infants.values())
if sys.argv[1] == "--pool":
    for eye in pool:
        (Path(sys.argv[2]) / eye).mkdir(parents=True, exist_ok=True)
    sys.exit()
raw, out, images = Path(sys.argv[1]), Path(sys.argv[2]), archive(*IMAGES)
raw.mkdir(parents=True, exist_ok=True)
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
for eye in sys.argv[3:] or info["cases"] + info["development"]:
    folder = out / eye
    folder.mkdir(parents=True, exist_ok=True)
    first, *_, last = sorted(files[eye], key=series)
    for side, name in (("fixed", last), ("moving", first)):
        stem, labelme = Path(name).stem, json.loads(points.read(name))
        numbers = [shape["label"] for shape in labelme["shapes"]]
        for index, number in NUMBER.get(stem, {}).items():
            numbers[index] = number
        assert sorted(numbers, key=int) == [str(k) for k in range(1, 11)], name
        rows = [labelme["shapes"][numbers.index(str(k))]["points"][0] for k in range(1, 11) if k != WRONG.get(eye)]
        np.savetxt(folder / f"{side}_points.txt", rows, fmt="%.17g")
        with tempfile.NamedTemporaryFile(suffix=".jpg", dir=raw) as jpeg:
            jpeg.write(images.read(f"images/{stem[:3]}/{series(name):02d}/{stem}.jpg"))
            jpeg.flush()
            photo = sitk.ReadImage(jpeg.name)
        assert photo.GetSize() == (labelme["imageWidth"], labelme["imageHeight"]), name
        photo.SetSpacing((1.0, 1.0))
        sitk.WriteImage(photo, str(folder / f"{side}.nii.gz"), True)
    print(eye, flush=True)
