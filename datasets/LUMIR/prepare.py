"""LUMIR (Learn2Reg 2024): one folder a pair of subjects, from the challenge's archive LUMIR_L2R24_TrainVal.zip.

    python prepare.py IMAGES OUT            every pair as an empty folder: the pool `regbench draw LUMIR --from OUT` takes
    python prepare.py IMAGES OUT PAIR ...   those pairs written: fixed.nii.gz and moving.nii.gz

IMAGES is the archive's images, extracted into one folder (LUMIRMRI_<id>_0000.nii.gz). LUMIR's brains are OpenBHB's
(healthy controls of ten public studies), skull-stripped, linearly registered to MNI152, bias-corrected and normalised
by the organisers, 160 x 224 x 192 at 1 mm. The pool is the 3,384 training images: the 40 images of the 38
validation pairs are left out, since LUMIR draws them from OASIS and AFIDs, which two datasets of this corpus already
hold. The images are put in the order of sha256("2026:LUMIR:<id>") and paired two by two, each in one pair only.
LUMIR keeps its labels private; this corpus's labels are made by labels.py, with FastSurfer.
"""
import hashlib
import shutil
import sys
from pathlib import Path

TRAINING = [f"{i:04d}" for i in range(3384)]  # imagesTr of LUMIR_dataset.json: LUMIRMRI_0000 to LUMIRMRI_3383


def pairs() -> dict[str, tuple[str, str]]:
    ids = sorted(TRAINING, key=lambda i: hashlib.sha256(f"2026:LUMIR:{i}".encode()).hexdigest())
    return {f"{a}_{b}": (a, b) for a, b in zip(ids[::2], ids[1::2])}


if __name__ == "__main__":
    images, out, wanted, every = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:], pairs()
    for name in wanted or every:
        (out / name).mkdir(parents=True, exist_ok=True)
    for name in wanted:
        for side, subject in zip(("fixed", "moving"), every[name]):
            shutil.copyfile(images / f"LUMIRMRI_{subject}_0000.nii.gz", out / name / f"{side}.nii.gz")
        print(name, flush=True)
    if not wanted:
        print(len(every), "pairs")
