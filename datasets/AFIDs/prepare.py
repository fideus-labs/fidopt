"""AFIDs: one folder a pair of subjects, from the two image sets its authors release themselves on OpenNeuro.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases
    python prepare.py --labels OUT [CASE ...]   then their labels, by ../segment.py

The two sets are ds004470 (SNSX, 32 healthy adults at 7 T) and ds004471 (LHSCPD, 40 patients with Parkinson's disease
at 1.5 T, with contrast agent), snapshot 1.0.1 of each, read from OpenNeuro without an account: its API lists a
snapshot's files, and the files a case needs are downloaded into RAW/<set>/ under the snapshot's own paths (a file
already there is not downloaded again).

The pair is the T1 MR of two subjects of one set, each on its own grid, with the 32 anatomical fiducials of the AFIDs
protocol: for each brain, the mean placement of several raters (the set's afids_groundtruth). The fiducial files
are 3D Slicer's, in RAS: the first two coordinates are negated to give them in LPS. A subject enters one pair only.

The subjects of a set are put in the order of sha256("2026:AFIDs:<subject>") and paired two by two in that order. The
pool is every pair.

The labels (fixed_labels, moving_labels) are SynthSeg's segmentation of each T1, shown beside the fiducials, which stay
the ranked truth: FreeSurfer 7.4.1's mri_synthseg --robust --parc --crop 192 224 192, as the KonfAI app SynthSeg of
fideus-labs/fidopt-segmentation runs it (../segment.py, crop and pad [192,224,192]), its subcortical structures and the
Desikan-Killiany cortical regions at 1 mm, put back on the image's grid by nearest neighbour. The images are whole
heads: SynthSeg reads at most 192 x 224 x 192 mm at the centre of the field of view, which holds the brain on every
image built.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import Remote, _session

SNAPSHOT = "1.0.1"  # of both sets


def listing(name: str) -> list[str]:
    """The paths of the snapshot's files, from OpenNeuro's API."""
    query = f'{{ snapshot(datasetId: "{name}", tag: "{SNAPSHOT}") {{ files(recursive: true) {{ filename }} }} }}'
    reply = _session().post("https://openneuro.org/crn/graphql", json={"query": query}, timeout=300)
    reply.raise_for_status()
    return [f["filename"] for f in reply.json()["data"]["snapshot"]["files"]]


def fetch(raw: Path, name: str, relative: str) -> Path:
    path = raw / name / relative
    if not path.exists():
        remote = Remote(f"https://openneuro.org/crn/datasets/{name}/snapshots/{SNAPSHOT}/files/{relative.replace('/', ':')}")
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        part.write_bytes(remote.read(remote.size))
        part.rename(path)
    return path


def fiducials(path: Path) -> np.ndarray:
    rows = [line.split(",") for line in path.read_text().splitlines() if not line.startswith("#")]
    rows.sort(key=lambda row: int(row[11]))  # the fiducial's number, 1 to 32
    return np.array([[-float(row[1]), -float(row[2]), float(row[3])] for row in rows])


if sys.argv[1] == "--labels":
    from segment import SYNTHSEG, SYNTHSEG_REVISION, labels
    labels(Path(__file__).resolve().parent, "SynthSeg", {"fixed": "fixed_T1.nii.gz", "moving": "moving_T1.nii.gz"},
           SYNTHSEG, SYNTHSEG_REVISION, ("crop=[192,224,192]", "pad=[192,224,192]"))
    sys.exit()
pairs = {}  # case: its set, the set's files, its fixed and its moving subject
for name in ("ds004470", "ds004471"):
    files = listing(name)
    subjects = sorted({f.split("/")[0] for f in files if f.startswith("sub-") and "/" in f}, key=lambda s: hashlib.sha256(f"2026:AFIDs:{s}".encode()).hexdigest())
    pairs.update({f"{fixed}_{moving}": (name, files, fixed, moving) for fixed, moving in zip(subjects[::2], subjects[1::2])})
if sys.argv[1] == "--pool":
    for case in pairs:
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for case in sys.argv[3:] or info["cases"] + info["development"]:
    name, files, *subjects = pairs[case]
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    for side, subject in zip(("fixed", "moving"), subjects):
        (image,) = [f for f in files if f.startswith(f"{subject}/anat/") and f.endswith("_T1w.nii.gz")]
        (marks,) = [f for f in files if f.startswith(f"derivatives/afids_groundtruth/{subject}/anat/") and f.endswith("_afids.fcsv")]
        shutil.copyfile(fetch(raw, name, image), folder / f"{side}_T1.nii.gz")
        np.savetxt(folder / f"{side}_landmarks.csv", fiducials(fetch(raw, name, marks)), fmt="%.6f", delimiter=",")
    print(case, flush=True)
