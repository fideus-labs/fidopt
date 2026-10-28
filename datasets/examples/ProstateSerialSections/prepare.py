"""Serial sections of one prostate sample: one folder a pair of consecutive sections, from the test data of MIIT
(Wess et al., GigaScience 2025; Zenodo 14931377, CC0 1.0).

    python prepare.py ARCHIVE OUT      ARCHIVE is test_data.tar.gz (162,773,132 bytes, md5 9ad1b386db6713a2b30c5285bdea727a),
                                       from https://zenodo.org/records/14931377, downloaded without an account

The archive holds nine sections of one sample, numbered 1, 2, 3, 6, 7, 8, 9, 10 and 11 (4 and 5 are not part of it),
each under test_data/test_data/source_data/<section>/: images/image.tif, the stained section in 8-bit colour;
masks/tissue_mask.tif, its tissue mask (0 or 1); landmarks/<section>.csv, the landmarks, one row a label (Pt-0 to
Pt-123) with x and y in pixels of the image, inf where the landmark was not placed on that section. Those three
folders of each section are unpacked beside OUT, in raw_sections/.

A case is two consecutive sections, the earlier fixed, the next moving, named s<fixed>_s<moving>: eight pairs. Each
image is written as delivered, its colours decoded once from the TIFF (LZW) by SimpleITK, with the pixel size the
paper gives for its exports, 1 µm (the TIFFs carry none); each mask is copied. The landmarks of a pair are the labels
placed on both sections, in one order, x y in pixels, the centre of the first pixel at 0 (the provider does not say:
at 0.5 or 1 every point would move by under a pixel, 1 µm).
"""
import csv
import sys
import tarfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

SECTIONS = (1, 2, 3, 6, 7, 8, 9, 10, 11)
ROOT = "test_data/test_data/source_data"

archive, out = Path(sys.argv[1]), Path(sys.argv[2])
raw = out.parent / "raw_sections"
with tarfile.open(archive) as tar:
    tar.extractall(raw, [m for m in tar if m.name.startswith(ROOT) and m.name.rsplit("/", 2)[1] in ("images", "masks", "landmarks")],
                   filter="data")


def landmarks(section: int) -> dict[str, tuple[float, float]]:
    with open(raw / ROOT / str(section) / "landmarks" / f"{section:02d}.csv") as rows:
        points = {row["label"]: (float(row["x"]), float(row["y"])) for row in csv.DictReader(rows)}
    return {label: point for label, point in points.items() if np.isfinite(point).all()}


for sections in zip(SECTIONS, SECTIONS[1:]):
    folder = out / "s{:02d}_s{:02d}".format(*sections)
    folder.mkdir(parents=True, exist_ok=True)
    points = [landmarks(section) for section in sections]
    shared = [label for label in points[0] if label in points[1]]
    for side, section, placed in zip(("fixed", "moving"), sections, points):
        image = sitk.ReadImage(str(raw / ROOT / str(section) / "images" / "image.tif"))
        for key in image.GetMetaDataKeys():
            image.EraseMetaData(key)
        image.SetSpacing((1.0, 1.0))  # "all images are exported at a resolution of 1 µm per pixel" (the paper's methods)
        image.SetOrigin((0.0, 0.0))
        sitk.WriteImage(image, str(folder / f"{side}.nii.gz"), True)
        (folder / f"{side}_mask.tif").write_bytes((raw / ROOT / str(section) / "masks" / "tissue_mask.tif").read_bytes())
        np.savetxt(folder / f"{side}_points.txt", [placed[label] for label in shared], fmt="%.17g")
    print(folder.name, len(shared), "landmark pairs", flush=True)
