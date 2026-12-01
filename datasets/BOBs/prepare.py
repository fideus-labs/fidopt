"""Baby Open Brains (BOBs): one folder an infant scanned at two visits or more, from the dataset's public S3 bucket
(s3://bobsrepository, us-east-2, read over HTTPS without an account; the same release as OpenNeuro ds005450).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A case is one infant: its first visit is the fixed image, its last visit the moving one. Of the 51 infants, 17 have
two visits or more; the three with three visits also have a middle one, left out so that each infant gives one pair.
A case is named <participant>_<first session>_<last session>, as the bucket names them; the pool is the 17, listed from
the bucket's phenotype/sessions.tsv.

The image is the visit's T2w; the labels are its desc-aseg_dseg, one map a visit, drawn with the T1w and the T2w side
by side. All three files of a visit are on one grid, in the dataset's INFANTMNIacpc space.

The label maps keep the structures the paper's protocol has the markers edit (STRUCTURES: cerebral white matter and
cortex, the lateral, inferior lateral, third and fourth ventricles, cerebellar white matter and cortex, thalamus,
caudate, putamen, pallidum, hippocampus, amygdala, accumbens, brainstem) and the ventral diencephalon, whose boundary
with the thalamus the paper defines. The other values are set to 0: vessels, choroid plexus, CSF, white matter
hypointensities, optic chiasm, vermis and the cerebral and cerebellar exteriors are outside that protocol, come and
go between two visits of one infant, and are a few voxels on some visits. The maps are written as 16-bit integers
(some visits store theirs as 32-bit floats, whose values are all whole). Nothing else is changed.

RAW receives the files as the bucket names them, OUT one folder a case. Needs SimpleITK and numpy.
"""
import csv
import io
import json
import shutil
import sys
import urllib.request
from pathlib import Path

import numpy as np
import SimpleITK as sitk

BUCKET = "https://bobsrepository.s3.us-east-2.amazonaws.com/"
STRUCTURES = [2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 26, 28, 41, 42, 43, 44, 46, 47, 49, 50, 51, 52, 53, 54, 58, 60]

visits = {}
with urllib.request.urlopen(BUCKET + "phenotype/sessions.tsv", timeout=60) as response:
    for row in csv.DictReader(io.TextIOWrapper(response), delimiter="\t"):
        visits.setdefault(row["participant_id"], []).append((float(row["age"]), row["session_id"]))
pairs = {}
for subject, sessions in sorted(visits.items()):
    if len(sessions) > 1:
        (_, first), *_, (_, last) = sorted(sessions)  # by age in months
        pairs[f"{subject}_{first}_{last}"] = subject, first, last

if sys.argv[1] == "--pool":
    for case in pairs:
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())


def fetch(key: str) -> Path:
    path = raw / key
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(BUCKET + key, path.with_name(path.name + ".part"))
        path.with_name(path.name + ".part").rename(path)
    return path


for case in sys.argv[3:] or info["cases"] + info["development"]:
    subject, *sessions = pairs[case]
    (out / case).mkdir(parents=True, exist_ok=True)
    for side, session in zip(("fixed", "moving"), sessions):
        stem = f"{subject}/{session}/anat/{subject}_{session}_space-INFANTMNIacpc_"
        shutil.copyfile(fetch(stem + "T2w.nii.gz"), out / case / f"{side}_T2w.nii.gz")
        image = sitk.ReadImage(str(fetch(stem + "desc-aseg_dseg.nii.gz")))
        values = sitk.GetArrayFromImage(image)
        assert (values == values.round()).all() and 0 <= values.min() and values.max() < 2 ** 16, stem
        labels = sitk.GetImageFromArray(np.where(np.isin(values, STRUCTURES), values, 0).astype(np.uint16))
        labels.CopyInformation(image)
        sitk.WriteImage(labels, str(out / case / f"{side}_labels.nii.gz"), True)
    print(case, flush=True)
