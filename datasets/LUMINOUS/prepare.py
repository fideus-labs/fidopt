"""LUMINOUS, lumbar multifidus muscles outlined on B-mode ultrasound: one folder a subject, from the IMPACT Laboratory's
one archive (Concordia University, users.encs.concordia.ca/~impact/luminous-database/, which links it on Dropbox).

    python prepare.py --pool OUT              one empty folder a subject, for fidopt draw
    python prepare.py SOURCE OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

SOURCE is LUMINOUS_Database.zip, or "dropbox" to fetch it (60.6 MB, once, into OUT/raw). The archive carries no version:
its MD5 is pinned below (the one SonoCorpus's manifest gives, doi:10.5281/zenodo.22770825; Dropbox answers it with the
ETag 1595868510292772d and 60,553,822 bytes), and an archive that differs stops the script.

A case is a subject, subject_<id> (1 to 109). Its image is the subject's B-mode image of lowest frame number,
B-mode/<id>_<frame>_Bmode.tif: prone but for three subjects imaged standing only. labels.nii.gz joins the image's masks,
Masks/<id>_<frame>_Mask.tif (one side) or _Mask1.tif and _Mask2.tif (right and left), 255 made label 1, multifidus.
The B-mode files carry no pixel size; every mask carries Fiji's calibration, 57 pixels a centimetre, so the spacing is
10/57 mm. image.nii.gz is the TIFF's grey pixels as stored. Nothing else is changed.
Needs SimpleITK, numpy and Pillow, and requests for Dropbox.
"""
import io
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import download_file

HERE = Path(__file__).parent
URL = "https://www.dropbox.com/s/r77rik8jg9qsp4m/LUMINOUS_Database.zip?dl=1"
MD5 = "eacce377ec726d2fd42776bcb482b842"


def main() -> None:
    if sys.argv[1] == "--pool":
        for subject in range(1, 110):
            (Path(sys.argv[2]) / f"subject_{subject:03d}").mkdir(parents=True, exist_ok=True)
        return
    source, out = sys.argv[1], Path(sys.argv[2])
    if source == "dropbox":
        source = download_file(out / "raw" / "LUMINOUS_Database.zip", URL, MD5)
    else:
        download_file(Path(source), URL, MD5)  # a local archive is only checked
    info = json.loads((HERE / "dataset.json").read_text())
    archive = zipfile.ZipFile(source)
    names = archive.namelist()
    for case in sys.argv[3:] or info["cases"] + info["development"]:
        subject = int(case.removeprefix("subject_"))
        frame = min(int(m[1]) for m in (re.fullmatch(rf"LUMINOUS_Database/B-mode/{subject}_(\d+)_Bmode\.tif", n) for n in names) if m)
        stem = f"{subject}_{frame}"
        masks = [n for n in names if re.fullmatch(rf"LUMINOUS_Database/Masks/{stem}_Mask[12]?\.tif", n)]
        image = np.array(Image.open(io.BytesIO(archive.read(f"LUMINOUS_Database/B-mode/{stem}_Bmode.tif"))).convert("L"))
        muscle = np.zeros(image.shape, bool)
        for name in masks:
            mask = Image.open(io.BytesIO(archive.read(name)))
            assert mask.tag_v2.get(282) == 57 and mask.tag_v2.get(296) == 3, f"{name}: not calibrated at 57 pixels a cm"
            mask = np.array(mask)
            assert mask.shape == image.shape and set(np.unique(mask)) == {0, 255}, name
            muscle |= mask == 255
        assert masks, f"{case}: no mask for {stem}"
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        picture = sitk.GetImageFromArray(image)
        picture.SetSpacing((10 / 57, 10 / 57))
        labels = sitk.GetImageFromArray(muscle.astype(np.uint8))
        labels.CopyInformation(picture)
        sitk.WriteImage(picture, str(folder / "image.nii.gz"), True)
        sitk.WriteImage(labels, str(folder / "labels.nii.gz"), True)
        print(case, stem, f"{len(masks)} muscle(s), {muscle.mean():.1%} of the image", flush=True)


if __name__ == "__main__":
    main()
