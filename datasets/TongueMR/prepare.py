"""Tongue musculature MRI (Ribeiro et al., Sci Data 2025): one folder a pair of participants of one study, from the
dataset's OSF project (osf.io/wt9fc, CC0 1.0), read through OSF's public API, no account.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The pool is the 23 pairs, listed from the project's files. Only the images and labels of the participants asked for
are downloaded (1 to 5 MB each), not the study templates, to RAW/<study>/images/ and RAW/<study>/labels/ when they are
not there, and checked against the MD5 OSF gives for each file.

The project holds 47 participants of three studies, one image each: BeLong (4, T2-weighted), BMC (24, T1-weighted)
and EATT4MND (19, T2-weighted), each image with its label map: 1 the transverse and vertical muscles (one label),
2 the superior longitudinal, 3 the inferior longitudinal, 4 the genioglossus (the numbering of the project's
Demographics/demographics.xlsx, whose volumes are these labels' own). The images are in their scanner's frame, set
to zero outside a box around the mouth, and the labels on their grid. The affines to the study templates and the
templates themselves are not used.

A pair joins two participants of one study, so its two images have one contrast. The participants of a study are put
in the order of sha256("2026:TongueMR:<image name>") (sub-000_segID-111_T1w for BMC/images/sub-000_segID-111_T1w.nii.gz)
and paired two by two in that order; a participant enters one pair only, and the last of EATT4MND's 19 stays out. A
pair is named by its study and its two participants, fixed first (BMC's sub-000 and sub-078 make BMC_000_078).

The files are copied byte for byte, renamed fixed.nii.gz, fixed_labels.nii.gz, moving.nii.gz and
moving_labels.nii.gz, but for one label map stored as 64-bit floats (EATT4MND's sub-005_segID-055), all whole numbers,
which is written as 16-bit integers, the type of the others, with its values and header unchanged. A pair stops with
an error when a label map is not on its image's grid, lacks one of the four labels, or puts the superior longitudinal
muscle below the genioglossus. Uses SimpleITK and requests.
"""
import hashlib
import json
import shutil
import sys
import urllib.request
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import download_file

STUDIES = ("BeLong", "BMC", "EATT4MND")


def osf_files(url: str = "https://api.osf.io/v2/nodes/wt9fc/files/osfstorage/") -> dict[str, tuple[str, str]]:
    """{path in the project: (download link, MD5)} of every file, through OSF's public API."""
    files = {}
    while url:
        with urllib.request.urlopen(url, timeout=60) as response:
            page = json.load(response)
        for item in page["data"]:
            if item["attributes"]["kind"] == "folder":
                files |= osf_files(item["relationships"]["files"]["links"]["related"]["href"])
            else:
                path, md5 = item["attributes"]["materialized_path"], item["attributes"]["extra"]["hashes"]["md5"]
                files[path.lstrip("/")] = item["links"]["download"], md5
        url = page["links"]["next"]
    return files


links = osf_files()
fetch = lambda path, target: shutil.copyfile(download_file(Path(sys.argv[1]) / path, *links[path]), target)


def grid(path: Path) -> np.ndarray:
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    return np.concatenate([reader.GetSize(), reader.GetOrigin(), reader.GetSpacing(), reader.GetDirection()])


def sound(path: Path) -> bool:
    """The four labels, the superior longitudinal muscle (2) above the genioglossus (4)."""
    shapes = sitk.LabelShapeStatisticsImageFilter()
    shapes.Execute(sitk.ReadImage(str(path)))
    return sorted(shapes.GetLabels()) == [1, 2, 3, 4] and shapes.GetCentroid(2)[2] > shapes.GetCentroid(4)[2]


pairs = {}  # name -> (study, fixed image name, moving image name)
for study in STUDIES:
    names = sorted((Path(p).name[:-len(".nii.gz")] for p in links if p.startswith(f"{study}/images/")),
                   key=lambda s: hashlib.sha256(f"2026:TongueMR:{s}".encode()).hexdigest())
    for fixed, moving in zip(names[::2], names[1::2]):
        pairs[f"{study}_{fixed[4:7]}_{moving[4:7]}"] = study, fixed, moving
if sys.argv[1] == "--pool":
    for name in pairs:
        (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    sys.exit()
out = Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for name in sys.argv[3:] or info["cases"] + info["development"]:
    study, *participants = pairs[name]
    (out / name).mkdir(parents=True, exist_ok=True)
    for side, participant in zip(("fixed", "moving"), participants):
        fetch(f"{study}/images/{participant}.nii.gz", out / name / f"{side}.nii.gz")
        fetch(f"{study}/labels/{participant}_labels.nii.gz", out / name / f"{side}_labels.nii.gz")
        labels = sitk.ReadImage(str(out / name / f"{side}_labels.nii.gz"))
        if labels.GetPixelID() in (sitk.sitkFloat32, sitk.sitkFloat64):  # EATT4MND's sub-005: whole numbers stored as floats
            if (sitk.GetArrayViewFromImage(labels) % 1).any():
                raise SystemExit(f"{participant}: the labels are not whole numbers")
            sitk.WriteImage(sitk.Cast(labels, sitk.sitkUInt16), str(out / name / f"{side}_labels.nii.gz"), True)
        if not np.allclose(grid(out / name / f"{side}_labels.nii.gz"), grid(out / name / f"{side}.nii.gz"), atol=1e-3):
            raise SystemExit(f"{participant}: the labels are not on the image's grid")
        if not sound(out / name / f"{side}_labels.nii.gz"):
            raise SystemExit(f"{participant}: the labels are not the four muscles where a tongue holds them")
    print(name, "written", flush=True)
