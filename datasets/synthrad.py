"""What the SynthRAD sets share. The four SynthRAD2023 registration sets (SynthRAD_MRCT, SynthRAD_CBCTCT,
SynthRAD_BrainMRCT, SynthRAD_BrainCBCTCT) and their four synthesis sets (the same names with _Syn, other patients):
their files from the challenge's training archives on Zenodo (record 7260705, CC BY-NC 4.0), read by HTTP ranges, and
the registration sets' labels. The SynthRAD2025 synthesis sets (SynthRAD2025_CBCTCT_Syn, SynthRAD2025_HN_CBCTCT_Syn):
their files from a copy of the organisers' training archives (main_2025): the two CBCT sets and the two MR sets (SynthRAD2025_MRCT_Syn,
SynthRAD2025_HN_MRCT_Syn).

    python prepare.py OUT [CASE ...]                                  the images and the body mask
    TOTALSEG/venv/bin/python prepare.py --labels KONFAI_APPS OUT [CASE ...]    then the labels

A case <region>_<id> is one patient: its CT (fixed), its MR or CBCT (moving) and the challenge's body mask, copied byte
for byte from Task1.zip or Task2.zip (ct.nii.gz, mr.nii.gz or cbct.nii.gz, mask.nii.gz); zipfile checks each member's
CRC, and the archive's size is checked against the record's.

The labels are TotalSegmentator's through its KonfAI app (VBoussot/TotalSegmentator-KonfAI at the revision below,
konfai-apps of KonfAI 1.8.7, KONFAI_APPS its executable), the same recipe on every case: task total on a CT or a CBCT,
task total_mr on an MR. A pair of an MR and a CT is reduced to the structures both tasks name, in total_mr's ids, as
segment.py reduces such a pair (its lookups). fixed_labels.nii.gz and moving_labels.nii.gz are written on each image's
own grid. The app fetches its weights from Hugging Face on first use, no account.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch import open_zip

ARCHIVES = {"Task1": ("https://zenodo.org/api/records/7260705/files/Task1.zip/content", 14471900926),
            "Task2": ("https://zenodo.org/api/records/7260705/files/Task2.zip/content", 10886603058)}
APP = "VBoussot/TotalSegmentator-KonfAI"
REVISION = "07185697d953d13a46a57bd9d14d5b9b7b0b6809"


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


def labels(here: Path, moving: str, konfai_apps: str, out: Path, cases: list[str]) -> None:
    import SimpleITK as sitk
    from segment import lookups
    info = json.loads((here / "dataset.json").read_text())
    tasks = {"fixed": "total", "moving": "total_mr" if moving == "mr" else "total"}
    lookup = lookups(tasks)
    from huggingface_hub import HfApi
    if HfApi().model_info(APP).sha != REVISION:  # konfai-apps takes the app's main branch
        raise SystemExit(f"{APP} has moved past the pinned revision {REVISION}")
    for case in cases or info["cases"] + info["development"]:
        for side, name in (("fixed", "ct"), ("moving", moving)):
            target = out / case / f"{side}_labels.nii.gz"
            if target.exists():
                continue
            image = out / case / f"{name}.nii.gz"
            with tempfile.TemporaryDirectory() as work:
                subprocess.run([konfai_apps, "infer", f"{APP}:{tasks[side]}", "-i", str(image), "-o", f"{work}/app",
                                "--tmp-dir", f"{work}/tmp", "--gpu", "0", "-q"], check=True)
                result = sorted(p for p in Path(work, "app").rglob("*.mha") if "Evaluations" not in p.parts)
                if len(result) != 1:
                    raise SystemExit(f"{case} {side}: the app wrote {len(result)} images")
                labels = sitk.Cast(sitk.ReadImage(str(result[0])), sitk.sitkUInt16)
            reference = sitk.ReadImage(str(image))
            if labels.GetSize() == reference.GetSize():
                labels.CopyInformation(reference)
            else:
                labels = sitk.Resample(labels, reference, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
            if lookup:
                reduced = sitk.GetImageFromArray(lookup[side][sitk.GetArrayViewFromImage(labels)])
                reduced.CopyInformation(labels)
                labels = reduced
            sitk.WriteImage(labels, str(target), True)
            print(case, side, flush=True)


# SynthRAD2025's training archives, given by the organisers after registration on synthrad2025.grand-challenge.org
# (CC BY-NC 4.0 but for centre D, which they leave out): read from a local copy, its size and MD5 pinned.
ARCHIVES_2025 = {"Task1": ("synthRAD2025_Task1_Train.zip", 14846718591, "241d98a784fda1a94d376b9e9b49162d"),
                 "Task2": ("synthRAD2025_Task2_Train.zip", 11978062547, "1a39969f6d6c95113189ab284c3e57e7")}


def prepare_2025(here: Path, task: str, moving: str, archive: Path, out: Path, cases: list[str]) -> None:
    """A case <region>_<id> is one patient: its CT, its MR or CBCT and the challenge's body mask, copied byte for byte
    from the archive (ct.mha, mr.mha or cbct.mha, mask.mha); zipfile checks each member's CRC."""
    import hashlib
    import zipfile
    info = json.loads((here / "dataset.json").read_text())
    name, size, md5 = ARCHIVES_2025[task]
    if archive.stat().st_size != size:
        raise SystemExit(f"{archive} is not {name} as pinned")
    digest = hashlib.md5()
    with open(archive, "rb") as f:
        while chunk := f.read(1 << 24):
            digest.update(chunk)
    if digest.hexdigest() != md5:
        raise SystemExit(f"{archive} is not {name} as pinned")
    with zipfile.ZipFile(archive) as z:
        for case in cases or info["cases"] + info["development"]:
            region, patient = case.split("_")
            (out / case).mkdir(parents=True, exist_ok=True)
            for file in ("ct", moving, "mask"):
                member = f"{name[:-4]}/{task}/{region}/{patient}/{file}.mha"
                (out / case / f"{file}.mha").write_bytes(z.read(member))
            print(case, flush=True)


def main_2025(here: Path, task: str, moving: str) -> None:
    prepare_2025(here, task, moving, Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])


def main(here: Path, task: str, moving: str) -> None:
    if sys.argv[1] == "--labels":
        labels(here, moving, sys.argv[2], Path(sys.argv[3]), sys.argv[4:])
    else:
        prepare(here, task, moving, Path(sys.argv[1]), sys.argv[2:])
