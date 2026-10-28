"""FIMD: one folder an eye, the pair of its first and last sessions, from the dataset's archive (FIMD.zip, 147 MB, sha256
ab6b0c24ec60e8def75004027314c54bb1f6023281b7fdd0952a2290862eead6, the same file in versions 1 and 2 of Mendeley Data
10.17632/jkzsh6pcv4: https://data.mendeley.com/public-files/datasets/jkzsh6pcv4/files/f4f301c5-9cca-4130-9229-133ce5cda5bd/file_downloaded).

    python prepare.py FIMD OUT [PAIR ...]

FIMD is the zip or its URL, from which only the pairs asked for are read, by HTTP range requests: by default the ten
cases. Uses SimpleITK, numpy and openpyxl, and requests for the URL (Mendeley redirects it to Amazon S3, which serves
ranges).

Pair NN of the archive (folder NN_r_t) is NN_r.jpg, the reference image (fixed), NN_t.jpg, the test image (moving),
taken at a later visit, and control_points_NN_r_t.txt, its twelve point pairs: x, y in the reference image, then x, y
in the test image, in pixels, split here into one file per image. Each photograph is written as delivered, its colour
pixels decoded once from the JPEG (ITK's own libjpeg, SimpleITK 2.5.6), with a spacing of 1: the files of 1924 x 1556
pixels carry a JPEG density of 96 dpi, which ITK reads as a pixel of 0.26 mm, the others none, and the cameras give no
pixel size, so every distance is in pixels.

The 70 pairs are made of 57 images (equal byte for byte: one CRC-32 and size in the zip's directory): an image is often
in several pairs, as reference of one and test image of another, and pairs that share an image show the same eye. The
pairs linked by shared images make ten groups, the ten eyes. vision-screening-data.xlsx gives each image's age: a case
is the pair of an eye that spans the most years, its first visit against its last (one pair in each eye), so that no
two cases share an image or an eye.
"""
import io
import sys
import tempfile
from pathlib import Path

import numpy as np
import openpyxl
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

fimd, out = open_zip(sys.argv[1]), Path(sys.argv[2])
member = {Path(i.filename).name: i for i in fimd.infolist() if not i.is_dir()}
same = {name: (i.CRC, i.file_size) for name, i in member.items() if name.endswith(".jpg")}  # an image's identity
sheet = openpyxl.load_workbook(io.BytesIO(fimd.read(member["vision-screening-data.xlsx"]))).active
age = {row[1]: row[3] for row in sheet.iter_rows(min_row=2, values_only=True)}  # NN_r.jpg -> age in years

pairs = sorted(name[:2] for name in member if name.endswith("_r.jpg"))
images = lambda pair: {same[f"{pair}_r.jpg"], same[f"{pair}_t.jpg"]}
group = {}  # a pair's group: the pairs linked to it by shared images, merged pair by pair
for pair in pairs:
    linked = {pair} | {q for q in group if images(q) & images(pair)}
    merged = set().union(*(group.get(q, {q}) for q in linked))
    for q in merged:
        group[q] = merged
years = lambda pair: age[f"{pair}_t.jpg"] - age[f"{pair}_r.jpg"]
eyes = {frozenset(g) for g in group.values()}
for pair in sys.argv[3:] or sorted(max(sorted(eye), key=years) for eye in eyes):
    folder = out / pair
    folder.mkdir(parents=True, exist_ok=True)
    for side, letter in (("fixed", "r"), ("moving", "t")):
        with tempfile.NamedTemporaryFile(suffix=".jpg") as jpeg:
            jpeg.write(fimd.read(member[f"{pair}_{letter}.jpg"]))
            jpeg.flush()
            photo = sitk.ReadImage(jpeg.name)
        photo.SetSpacing((1.0, 1.0))
        sitk.WriteImage(photo, str(folder / f"{side}.nii.gz"), True)
    points = np.loadtxt(io.BytesIO(fimd.read(member[f"control_points_{pair}_r_t.txt"])), ndmin=2)
    np.savetxt(folder / "fixed_points.txt", points[:, :2], fmt="%g")
    np.savetxt(folder / "moving_points.txt", points[:, 2:], fmt="%g")
    print(pair, flush=True)
