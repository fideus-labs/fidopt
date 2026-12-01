"""RibSeg v2: one folder a pair of patients, from the RibFrac CTs and the RibSeg v2 rib labels.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The CTs are the 660 chest-abdomen CTs of the RibFrac challenge, one a patient, in four archives on Zenodo (records
3893508, 3893498, 3893496 and 3993380, CC BY-NC 4.0). The labels are ribseg_v2.zip, the archive the RibSeg v2
repository links (github.com/HINTLab/RibSeg, a public Google Drive file, no account needed): each patient's 24 ribs,
1 to 24. An archive found in RAW under its own name is read there; otherwise only the members asked for are read from
its URL, by HTTP range requests, its size checked against the one pinned (SIZES). Needs requests for the URLs.

The patients are those whose ribs are labelled: the dataset's description sheet (linked from the repository) gives no
rib labels for RibFrac452, 485 and 490 (partly scanned for the lungs) and flags the labels of RibFrac462, 471 and 487
as wrong (partly scanned, most ribs missing), the six cases the paper calls unqualified. The 654 others are put in the
order of sha256("2026:RibSeg:<patient>") and paired two by two in that order: 327 pairs, each patient in one pair
only, named after the two patients' numbers, fixed first. The pool is the 327 pairs.

The files are copied as they are: the CT (fixed_CT.nii.gz, moving_CT.nii.gz, Hounsfield units) and its rib labels
(fixed_labels.nii.gz, moving_labels.nii.gz). A rib the scan does not hold, or too faint to segment (a short floating
rib), is absent from that patient's labels; the description sheet lists those scans.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

LABELS = ("ribseg_v2.zip", "https://drive.usercontent.google.com/download?id=1ZZGGrhd0y1fLyOZGo_Y-wlVUP4lkHVgm&export=download&confirm=t")
IMAGES = [(name, f"https://zenodo.org/api/records/{record}/files/{name}/content") for record, name in
          (("3893508", "ribfrac-train-images-1.zip"), ("3893498", "ribfrac-train-images-2.zip"),
           ("3893496", "ribfrac-val-images.zip"), ("3993380", "ribfrac-test-images.zip"))]
SIZES = {"ribseg_v2.zip": 607817288, "ribfrac-train-images-1.zip": 36605667168, "ribfrac-train-images-2.zip": 14562971473,
         "ribfrac-val-images.zip": 8729000113, "ribfrac-test-images.zip": 17914258353}
UNQUALIFIED = {452, 462, 471, 485, 487, 490}


def pairs() -> dict[str, tuple[int, int]]:
    patients = sorted((n for n in range(1, 661) if n not in UNQUALIFIED),
                      key=lambda n: hashlib.sha256(f"2026:RibSeg:RibFrac{n}".encode()).hexdigest())
    return {f"{a}_{b}": (a, b) for a, b in zip(patients[::2], patients[1::2])}


def archive(raw: Path, name: str, url: str):
    if (raw / name).exists():
        return open_zip(raw / name)
    files = open_zip(url)
    if files.fp.raw.size != SIZES[name]:
        raise SystemExit(f"{name} is not the archive pinned")
    return files


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        for name in pairs():
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
        sys.exit()
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    info = json.loads((Path(__file__).parent / "dataset.json").read_text())
    labels = archive(raw, *LABELS)
    images = [archive(raw, *source) for source in IMAGES]
    found = {member.rsplit("/", 1)[-1]: (zip_, member) for zip_ in images for member in zip_.namelist()}
    table = pairs()
    for name in sys.argv[3:] or info["cases"] + info["development"]:
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        for side, patient in zip(("fixed", "moving"), table[name]):
            for (zip_, member), target in ((found[f"RibFrac{patient}-image.nii.gz"], "CT"),
                                           ((labels, f"ribseg_v2/seg/RibFrac{patient}-rib-seg.nii.gz"), "labels")):
                with zip_.open(member) as stream, open(folder / f"{side}_{target}.nii.gz", "wb") as file:
                    shutil.copyfileobj(stream, file, 1 << 24)
        print(name, flush=True)
