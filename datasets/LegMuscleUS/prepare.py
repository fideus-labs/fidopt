"""Leg-3D-US (www.cs.cit.tum.de/camp/publications/leg-3d-us-dataset, GNU GPL): one folder a volunteer, from the page's
three archives, https://www.campar.in.tum.de/public_datasets/2024_IPCAI_Vanessa/leg_test_data.zip (1.4 GB, 10
volunteers), leg_validation_data.zip (0.6 GB, 5) and leg_train_data.zip (4.4 GB, 29), read by HTTP ranges.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Only the cases asked for are downloaded (80 to 175 MB a case), nothing to RAW; the archives carry no version, their
sizes are pinned below. A case is an archive's split and the volunteer's number in it: test_11, val_01, train_43; the
pool is the 44, read from the archives' member lists.

A case is the volunteer's compounded volume, <split>/<number>/x1.mha, as image.nii.gz, and its label map,
<split>/<number>/masksX1.mha, as labels.nii.gz (100 the soleus, 150 the gastrocnemius medialis, 200 the gastrocnemius
lateralis; 18 of the 44 maps also hold a few voxels at 250 or 255 on the border of two muscles, kept, see the
descriptor's notes). Nothing is changed: the voxels (8-bit), the spacing, the origin and the axes are the MetaImage
files', written as NIfTI. A label map's header may differ from its volume's in the last digit it prints (train_30: 0.0002
mm on the origin): the map is given its volume's header. Needs SimpleITK, numpy and requests.
"""
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL = "https://www.campar.in.tum.de/public_datasets/2024_IPCAI_Vanessa/"
ARCHIVES = {"test": ("leg_test_data.zip", 1395393697), "val": ("leg_validation_data.zip", 618790531),
            "train": ("leg_train_data.zip", 4382626793)}
FILES = {"image": "x1.mha", "labels": "masksX1.mha"}


def archive(split: str):
    name, size = ARCHIVES[split]
    files = open_zip(URL + name)
    if files.fp.raw.size != size:
        raise SystemExit(f"{name} is not the archive pinned")
    return files


if sys.argv[1] == "--pool":
    for split in ARCHIVES:
        for item in archive(split).namelist():
            if match := re.fullmatch(rf"{split}/(\d+)/x1\.mha", item):
                (Path(sys.argv[2]) / f"{split}_{match[1]}").mkdir(parents=True, exist_ok=True)
    sys.exit()

out = Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
archives = {}
out.mkdir(parents=True, exist_ok=True)
for case in sys.argv[3:] or info["cases"] + info["development"]:
    split, number = case.split("_")
    if split not in archives:
        archives[split] = archive(split)
    read = {}
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        for key, name in FILES.items():
            with archives[split].open(f"{split}/{number}/{name}") as stream, open(f"{scratch}/{key}.mha", "wb") as copy:
                shutil.copyfileobj(stream, copy, 1 << 24)
            read[key] = sitk.ReadImage(f"{scratch}/{key}.mha")
    image, labels = read["image"], read["labels"]
    assert labels.GetSize() == image.GetSize(), case
    for get, tolerance in (("GetSpacing", 1e-6), ("GetOrigin", 1e-3), ("GetDirection", 1e-5)):  # the last digit a header prints
        assert np.allclose(getattr(labels, get)(), getattr(image, get)(), rtol=0, atol=tolerance), (case, get)
    labels.CopyInformation(image)
    assert image.GetPixelID() == labels.GetPixelID() == sitk.sitkUInt8, case
    values, counts = np.unique(sitk.GetArrayViewFromImage(labels), return_counts=True)
    assert {0, 100, 150, 200} <= set(values.tolist()) <= {0, 100, 150, 200, 250, 255}, (case, values)
    (out / case).mkdir(exist_ok=True)
    sitk.WriteImage(image, str(out / case / "image.nii.gz"), True)
    sitk.WriteImage(labels, str(out / case / "labels.nii.gz"), True)
    millilitres = counts[1:4] * float(np.prod(image.GetSpacing())) / 1000
    print(case, image.GetSize(), "spacing %.5f %.5f %.5f" % image.GetSpacing(),
          "soleus %.0f, gastrocnemius medialis %.0f, lateralis %.0f mL" % tuple(millilitres),
          f"{int(counts[4:].sum())} voxels at 250 or 255", flush=True)
