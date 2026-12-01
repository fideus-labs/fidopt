"""Ex vivo medial temporal lobe MRI (Penn, OpenNeuro ds004767): one folder a pair of specimens, from the dataset's
public S3 bucket (s3://openneuro.org/ds004767, read over HTTPS without an account).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The release holds 55 temporal lobe specimens of 55 donors, 34 from the University of Pennsylvania's brain bank (CNDR)
and 21 from the University of Castilla-La Mancha's (HNL). CNDR08 and CNDR31 stay out: the release gives their label
map and not their image in the space of that map. A case is two specimens of one brain bank: the specimens of a bank
are put in the order of sha256("2026:ExVivoMTL:<specimen>") and paired two by two in that order, so that a specimen
enters one pair only (the last HNL specimen of that order stays out). A case is named <fixed>_<moving>; the pool is
the 26 pairs.

The image is the specimen's 9.4 T T2w in the space its segmentation was made in
(derivatives/manual_segmentation/sub-00x<specimen>/..._manseg_space_T2w.nii.gz), copied as it is: 0.2 mm, the
specimens turned to one orientation by the provider and mirrored where needed, so that all look like one side. The labels
are ..._manseg_space_phg.nii.gz, on the image's grid. Of its values, 1 (the medial temporal lobe cortex, from the
hippocampus to the collateral sulcus) and 3 (the lateral part of the collateral sulcus, labelled apart) are kept and
written as 1 and 2. The values 2 and 4 are set to 0: the release does not name them; they are small regions at the
ends of the two ribbons, absent from many specimens, where the paper's protocol marks artefacts, cuts and missing
tissue. A few stray voxels of other values (7, 10) go to 0 too. The maps are written as 8-bit integers (stored as
32-bit floats, whose values are all whole). Nothing else is changed.

RAW receives the files as the bucket names them, OUT one folder a case. Needs SimpleITK and numpy.
"""
import hashlib
import json
import shutil
import sys
import urllib.request
from pathlib import Path

BUCKET = "https://s3.amazonaws.com/openneuro.org/ds004767/"
BANKS = {"CNDR": 34, "HNL": 21}
NO_IMAGE = {"CNDR08", "CNDR31"}

pairs = {}
for bank, count in BANKS.items():
    specimens = sorted((f"{bank}{i:02d}" for i in range(1, count + 1) if f"{bank}{i:02d}" not in NO_IMAGE), key=lambda s: hashlib.sha256(f"2026:ExVivoMTL:{s}".encode()).hexdigest())
    pairs.update({f"{fixed}_{moving}": (fixed, moving) for fixed, moving in zip(specimens[::2], specimens[1::2])})

if sys.argv[1] == "--pool":
    for name in pairs:
        (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    sys.exit()

import numpy as np
import SimpleITK as sitk

raw, out = Path(sys.argv[1]), Path(sys.argv[2])


def fetch(specimen: str, what: str) -> Path:
    key = f"derivatives/manual_segmentation/sub-00x{specimen}/sub-00x{specimen}_manseg_space_{what}.nii.gz"
    path = raw / key
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(BUCKET + key, path.with_name(path.name + ".part"))
        path.with_name(path.name + ".part").rename(path)
    return path


info = json.loads((Path(__file__).resolve().parent / "dataset.json").read_text())
for name in sys.argv[3:] or info["cases"] + info["development"]:
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    for side, specimen in zip(("fixed", "moving"), pairs[name]):
        image, labels = sitk.ReadImage(str(fetch(specimen, "T2w"))), sitk.ReadImage(str(fetch(specimen, "phg")))
        values = sitk.GetArrayFromImage(labels)
        if not np.array_equal(values, np.round(values)) or labels.GetSize() != image.GetSize() or \
                not np.allclose(labels.GetOrigin() + labels.GetDirection(), image.GetOrigin() + image.GetDirection(), atol=1e-4):
            raise SystemExit(f"{specimen}: the label map is not whole numbers on its image's grid")
        kept = sitk.GetImageFromArray(((values == 1) + 2 * (values == 3)).astype(np.uint8))
        kept.CopyInformation(image)  # the two headers agree to rounding: one grid for both files
        if min((values == 1).sum(), (values == 3).sum()) < 1000:
            raise SystemExit(f"{specimen}: a label is missing")
        shutil.copyfile(fetch(specimen, "T2w"), folder / f"{side}.nii.gz")
        sitk.WriteImage(kept, str(folder / f"{side}_labels.nii.gz"), True)
    print(name, flush=True)
