"""UltraCortex: one folder a pair of subjects, from the dataset's derivatives on OpenNeuro (ds005216, version 1.1.0).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The snapshot is read from OpenNeuro without an account: its API lists the snapshot's files, and the files a case needs
are downloaded into RAW/derivatives/skullstrips/ and RAW/derivatives/manual_segmentation/ under the snapshot's own
paths (25 to 72 MB each; a file already there is not downloaded again). Needs requests.

The pair is the skull-stripped 9.4 T T1 of two subjects (the dataset's SynthStrip derivative), each in its own space,
with the manual segmentation of each one: the cerebral cortex and white matter of each hemisphere (labels 2, 3, 41,
42). Only the 12 subjects that have a manual segmentation are used, each with its first session, the one segmented;
a subject enters one pair only, so 12 subjects make six pairs, the pool. The files are copied as they are.

The subjects are put in the order of sha256("2026:UltraCortex:<subject>") and paired two by two in that order.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import Remote, _session

SNAPSHOT = "1.1.0"
FILES = f"https://openneuro.org/crn/datasets/ds005216/snapshots/{SNAPSHOT}/files/"


def fetch(raw: Path, relative: str) -> Path:
    path = raw / relative
    if not path.exists():
        remote = Remote(FILES + relative.replace("/", ":"))
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        part.write_bytes(remote.read(remote.size))
        part.rename(path)
    return path


query = f'{{ snapshot(datasetId: "ds005216", tag: "{SNAPSHOT}") {{ files(recursive: true) {{ filename }} }} }}'
reply = _session().post("https://openneuro.org/crn/graphql", json={"query": query}, timeout=300)
reply.raise_for_status()
files = [f["filename"] for f in reply.json()["data"]["snapshot"]["files"]]
segmented = [f for f in files if f.startswith("derivatives/manual_segmentation/sub-") and f.endswith("_ses-1_seg.nii")]
subjects = sorted((Path(f).name.split("_")[0] for f in segmented),
                  key=lambda s: hashlib.sha256(f"2026:UltraCortex:{s}".encode()).hexdigest())
pairs = {f"{fixed}_{moving}": (fixed, moving) for fixed, moving in zip(subjects[::2], subjects[1::2])}
if sys.argv[1] == "--pool":
    for case in pairs:
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for case in sys.argv[3:] or info["cases"] + info["development"]:
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    for side, subject in zip(("fixed", "moving"), pairs[case]):
        for kind, file in (("skullstrips", "skullstrip"), ("manual_segmentation", "seg")):
            shutil.copyfile(fetch(raw, f"derivatives/{kind}/{subject}_ses-1_{file}.nii"), folder / f"{side}_{file}.nii")
    print(case, flush=True)
