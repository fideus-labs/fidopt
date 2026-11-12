"""What the SynthRAD sets share. The four SynthRAD2023 registration sets (SynthRAD_MRCT, SynthRAD_CBCTCT,
SynthRAD_BrainMRCT, SynthRAD_BrainCBCTCT) and their four synthesis sets (the same names with _Syn, other patients):
their files from the challenge's training archives on Zenodo (record 7260705, CC BY-NC 4.0), read by HTTP ranges, and
the registration sets' labels. The four SynthRAD2025 registration sets (SynthRAD2025_MRCT, SynthRAD2025_HN_MRCT,
SynthRAD2025_CBCTCT, SynthRAD2025_HN_CBCTCT): their files from the organisers' training archives on Zenodo (record
15373853, CC BY-NC 4.0), read by HTTP ranges (main_2025), and the labels of the two CBCT sets.

    python prepare.py RAW OUT [CASE ...]        the images and the body mask
    python prepare.py --labels OUT [CASE ...]   then the labels

A case <region>_<id> is one patient: its CT (fixed), its MR or CBCT (moving) and the challenge's body mask, copied byte
for byte from Task1.zip or Task2.zip (ct.nii.gz, mr.nii.gz or cbct.nii.gz, mask.nii.gz), or from SynthRAD2025's
archives (the same names in .mha); zipfile checks each member's CRC, and the archive's size is checked against the
record's.

The labels are segment.py's, TotalSegmentator's KonfAI app (VBoussot/TotalSegmentator-KonfAI at the revision pinned
there; the recorded ones by konfai-apps of KonfAI 1.8.7), the same recipe on every case: task total on a CT or a CBCT,
task total_mr on an MR. A pair of an MR and a CT is reduced to the structures both tasks name, in total_mr's ids.
fixed_labels.nii.gz and moving_labels.nii.gz are written on each image's own grid.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch import open_zip

ARCHIVES = {"Task1": ("https://zenodo.org/api/records/7260705/files/Task1.zip/content", 14471900926),
            "Task2": ("https://zenodo.org/api/records/7260705/files/Task2.zip/content", 10886603058)}


def prepare(here: Path, task: str, moving: str, out: Path, cases: list[str]) -> None:
    info = json.loads((here / "dataset.json").read_text())
    url, size = ARCHIVES[task]
    with open_zip(url) as archive:
        if archive.fp.raw.size != size:
            raise SystemExit(f"{task}.zip is not the archive pinned")
        for case in cases or info["cases"] + info["development"]:
            region, patient = case.split("_")
            (out / case).mkdir(parents=True, exist_ok=True)
            for name in ("ct", moving, "mask"):
                (out / case / f"{name}.nii.gz").write_bytes(archive.read(f"{task}/{region}/{patient}/{name}.nii.gz"))
            print(case, flush=True)


def labels(here: Path, moving: str, suffix: str = ".nii.gz") -> None:
    """prepare.py --labels OUT [CASE ...]: segment.py's labels of each case's CT and of its MR or CBCT."""
    from segment import labels as segment
    segment(here, "total,total_mr" if moving == "mr" else "total",
            {"fixed": f"ct{suffix}", "moving": f"{moving}{suffix}"})


# SynthRAD2025's training archives on Zenodo, open (CC BY-NC 4.0; centre D, whose data may only be used during the
# challenge, is not in them), their sizes pinned.
ARCHIVES_2025 = {
    "Task1": ("https://zenodo.org/api/records/15373853/files/synthRAD2025_Task1_Train.zip/content", 14846718591),
    "Task2": ("https://zenodo.org/api/records/15373853/files/synthRAD2025_Task2_Train.zip/content", 11978062547)}


def main_2025(here: Path, task: str, moving: str, regions: str) -> None:
    """prepare.py --pool OUT: a folder for every patient of the regions (AB|TH, or HN) the archive holds, listed from
    its members. prepare.py RAW OUT [CASE ...]: a case <region>_<id> is one patient, its CT, its MR or CBCT and the
    challenge's body mask, copied byte for byte from the archive (ct.mha, mr.mha or cbct.mha, mask.mha). Nothing is
    written to RAW."""
    url, size = ARCHIVES_2025[task]
    archive = open_zip(url)
    if archive.fp.raw.size != size:
        raise SystemExit(f"synthRAD2025_{task}_Train.zip is not the archive pinned")
    folder = f"synthRAD2025_{task}_Train/{task}/"
    if sys.argv[1] == "--pool":
        for item in archive.namelist():
            if match := re.fullmatch(rf"{folder}({regions})/(\w+)/ct\.mha", item):
                (Path(sys.argv[2]) / f"{match[1]}_{match[2]}").mkdir(parents=True, exist_ok=True)
        return
    info = json.loads((here / "dataset.json").read_text())
    out = Path(sys.argv[2])
    for case in sys.argv[3:] or info["cases"] + info["development"]:
        region, patient = case.split("_")
        (out / case).mkdir(parents=True, exist_ok=True)
        for name in ("ct", moving, "mask"):
            (out / case / f"{name}.mha").write_bytes(archive.read(f"{folder}{region}/{patient}/{name}.mha"))
        print(case, flush=True)
