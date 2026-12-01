"""LV infarct scar on LGE MR (figshare 10.6084/m9.figshare.4214622.v1, CC BY 4.0): one folder a training scan of the
MICCAI 2012 LV infarct challenge, its LGE image, the myocardium mask and the scar consensus.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

RAW/human_dataset.zip (69 MB) and RAW/pig_dataset.zip (11 MB) are downloaded from the record, without an account, when
they are not there, and checked against their MD5 either way; --pool reads their member lists by HTTP ranges. A scan
is <id>_de.nrrd with <id>_myo.nrrd; only the ten under training/ (five patients p<n>, five pigs a<n>) carry
<id>_de_infarct.nrrd, the scar reference: they are the pool, the other twenty are left out.

- image.nii.gz: the LGE stack as delivered.
- mask.nii.gz: the myocardium mask (any value above 0), given to methods as the challenge gave it.
- labels.nii.gz: 1 where the scar consensus is above 0 inside the myocardium mask, where the challenge scored it.

Needs SimpleITK, numpy and requests.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import download_file, open_zip

ZIPS = {"human_dataset": ("https://ndownloader.figshare.com/files/6875637", "e9ae20b060d44dc965ec61f3a5f7aeba"),
        "pig_dataset": ("https://ndownloader.figshare.com/files/6875634", "816efe146807460c8ff56b7b34a780dc")}

pool = sys.argv[1] == "--pool"
raw, out = Path(sys.argv[1]), Path(sys.argv[2])
archives = {name: open_zip(url, expires=5) if pool else open_zip(download_file(raw / f"{name}.zip", url, md5))
            for name, (url, md5) in ZIPS.items()}  # figshare's signed links last 10 s
members = {n.rsplit("/", 1)[1][:-len("_de_infarct.nrrd")]: (name, n.rsplit("/", 1)[0])
           for name, archive in archives.items() for n in archive.namelist() if n.endswith("_de_infarct.nrrd")}
assert len(members) == 10, "the archives changed"
if pool:
    for case in members:
        (out / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for case in sys.argv[3:] or info["cases"] + info["development"]:
    name, folder = members[case]
    with tempfile.TemporaryDirectory(dir=raw) as tmp:
        files = [f"{folder}/{case}{end}.nrrd" for end in ("_de", "_myo", "_de_infarct")]
        archives[name].extractall(tmp, files)
        image, myo, scar = (sitk.ReadImage(f"{tmp}/{f}") for f in files)
    for other in (myo, scar):
        assert other.GetSize() == image.GetSize() and np.allclose(other.GetOrigin(), image.GetOrigin()), case
    mask, labels = sitk.Cast(myo > 0, sitk.sitkUInt8), sitk.Cast((scar > 0) & (myo > 0), sitk.sitkUInt8)
    mask.CopyInformation(image)
    labels.CopyInformation(image)
    (out / case).mkdir(parents=True, exist_ok=True)
    for what, file in ((image, "image"), (mask, "mask"), (labels, "labels")):
        sitk.WriteImage(what, str(out / case / f"{file}.nii.gz"), True)
    m, s = sitk.GetArrayViewFromImage(mask) > 0, sitk.GetArrayViewFromImage(labels) > 0
    ml = np.prod(image.GetSpacing()) / 1000
    print(case, image.GetSize(), np.round(image.GetSpacing(), 3).tolist(), f"myocardium {m.sum() * ml:.1f} mL,",
          f"scar {s.sum() * ml:.1f} mL, {(s & ~m).sum() / max(s.sum(), 1):.0%} outside the myocardium", flush=True)
