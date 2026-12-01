"""LUMIR (Learn2Reg 2024): one folder a pair of subjects, from the challenge's archive LUMIR_L2R24_TrainVal.zip
(55,772,709,750 bytes, on Google Drive, no account, linked from github.com/JHU-MedImage-Reg/LUMIR_L2R), read by HTTP
ranges.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A pair's two images (imagesTr/LUMIRMRI_<id>_0000.nii.gz, 16 MB each) are copied byte for byte as fixed.nii.gz and
moving.nii.gz: only they are downloaded, nothing to RAW, and zipfile checks each one's CRC. LUMIR's brains are OpenBHB's
(healthy controls of ten public studies), skull-stripped, linearly registered to MNI152, bias-corrected and normalised
by the organisers, 160 x 224 x 192 at 1 mm. The pool is the 3,384 training images: the 40 images of the 38
validation pairs are left out, since LUMIR draws them from OASIS and AFIDs, which two datasets of this corpus already
hold. The images are put in the order of sha256("2026:LUMIR:<id>") and paired two by two, each in one pair only: 1,692
pairs. LUMIR keeps its labels private; this corpus's labels are made by labels.py, with FastSurfer.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL = "https://drive.usercontent.google.com/download?id=1PTHAX9hZX7HBXXUGVvI1ar1LUf4aVbq9&export=download&confirm=t"
SIZE = 55772709750
TRAINING = [f"{i:04d}" for i in range(3384)]  # imagesTr of LUMIR_dataset.json: LUMIRMRI_0000 to LUMIRMRI_3383


def pairs() -> dict[str, tuple[str, str]]:
    ids = sorted(TRAINING, key=lambda i: hashlib.sha256(f"2026:LUMIR:{i}".encode()).hexdigest())
    return {f"{a}_{b}": (a, b) for a, b in zip(ids[::2], ids[1::2])}


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        for name in pairs():
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
        sys.exit()
    out, every = Path(sys.argv[2]), pairs()
    info = json.loads((Path(__file__).parent / "dataset.json").read_text())
    archive = open_zip(URL)
    if archive.fp.raw.size != SIZE:
        raise SystemExit("LUMIR_L2R24_TrainVal.zip is not the archive pinned")
    for name in sys.argv[3:] or info["cases"] + info["development"]:
        (out / name).mkdir(parents=True, exist_ok=True)
        for side, subject in zip(("fixed", "moving"), every[name]):
            member = f"imagesTr/LUMIRMRI_{subject}_0000.nii.gz"
            with archive.open(member) as source, open(out / name / f"{side}.nii.gz", "wb") as target:
                shutil.copyfileobj(source, target, 1 << 24)
        print(name, flush=True)
