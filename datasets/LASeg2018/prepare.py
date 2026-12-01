"""2018 Atrial Segmentation Challenge (cardiacatlas.org/atriaseg2018-challenge, no licence stated): one folder a scan,
the LGE-MRI and its left atrial cavity, from the archive the data page links.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

RAW/2018_UTAH_MICCAI.zip (2.2 GB) is downloaded from the Dropbox link of the data page when it is not there, and
checked against the MD5 below either way. It holds "Training Set/<scan>/" (100 scans) and "Testing Set/<scan>/" (54),
each with lgemri.nrrd (the LGE-MRI), laendo.nrrd (the left atrial cavity, 255 inside) and lawall.nrrd. A case is a
scan, named as the archive names its folder (20 letters and digits). The pool is the 154, read from the archive's member
list by HTTP ranges (its size pinned below), nothing downloaded.

- image.nrrd: lgemri.nrrd as delivered, 8-bit, its header as delivered (1 mm in every direction, origin at zero).
- labels.nrrd: 1 where laendo.nrrd is not 0, under the image's header.

lawall.nrrd, the challenge's code and its desktop.ini are not read. Needs SimpleITK, numpy and requests.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import download_file, open_zip

URL = "https://www.dropbox.com/scl/fi/nero2nlaocdcdfhzwu5h0/2018_UTAH_MICCAI.zip?rlkey=vkkfrkc2l6x1e61jqyutb35qn&dl=1"
MD5 = "6dc8f1559f228ef12ddb4a928579e77b"
SIZE = 2200962438

pool = sys.argv[1] == "--pool"
if pool:  # the member list alone, read by HTTP ranges
    archive = open_zip(URL)
    if archive.fp.raw.size != SIZE:
        raise SystemExit("2018_UTAH_MICCAI.zip is not the archive pinned")
else:
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    archive = open_zip(download_file(raw / "2018_UTAH_MICCAI.zip", URL, MD5))
scans = {}  # scan: its folder in the archive
for name in archive.namelist():
    parts = name.split("/")
    if len(parts) == 3 and parts[2] == "lgemri.nrrd":
        scans[parts[1]] = f"{parts[0]}/{parts[1]}"
assert len(scans) == 154, "the archive changed"
if pool:
    for scan in scans:
        (Path(sys.argv[2]) / scan).mkdir(parents=True, exist_ok=True)
    sys.exit()

info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for case in sys.argv[3:] or info["cases"] + info["development"]:
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "image.nrrd").write_bytes(archive.read(f"{scans[case]}/lgemri.nrrd"))
    image = sitk.ReadImage(str(folder / "image.nrrd"))
    with tempfile.NamedTemporaryFile(suffix=".nrrd") as file:
        file.write(archive.read(f"{scans[case]}/laendo.nrrd")), file.flush()
        cavity = sitk.ReadImage(file.name)
    assert cavity.GetSize() == image.GetSize(), case
    labels = sitk.GetImageFromArray((sitk.GetArrayViewFromImage(cavity) != 0).astype(np.uint8))
    labels.CopyInformation(image)
    sitk.WriteImage(labels, str(folder / "labels.nrrd"), True)
    print(case, image.GetSize(), f"{np.count_nonzero(sitk.GetArrayViewFromImage(labels))} voxels", flush=True)
