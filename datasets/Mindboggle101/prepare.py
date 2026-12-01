"""Mindboggle-101: one folder a pair of subjects, from the dataset's volume archives (osf.io/9ahyp, release 3).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The subjects come from four of the release's archives on OSF (osf.io/9ahyp, Mindboggle101_volumes/, ARCHIVES below):
NKI-RS-22_volumes.tar.gz (924,552,504 bytes), NKI-TRT-20_volumes.tar.gz (435,004,031), MMRR-21_volumes.tar.gz
(843,015,120) and Extra-18_volumes.tar.gz (732,010,650). A gzipped tar is not read by ranges: the archive holding a
subject asked for is downloaded whole into RAW, checked against the MD5 OSF gives, unpacked into RAW/<group>_volumes/
and deleted; a folder already there is taken as it is. The pool is the pairs of the 73 subjects, named
<fixed>_<moving>, listed from the subjects' names alone (SUBJECTS).

The pair is the skull-stripped brains of two subjects, each in its own space, with the manual cortical labels (DKT31
protocol, 62 regions). A subject enters one pair only. 73 of the 101 subjects are used:

- the 20 of OASIS-TRT-20 stay out: they are OASIS-1 subjects, which the Learn2Reg OASIS task trains on;
- NKI-TRT-20-5 and NKI-TRT-20-14 stay out: the same two people as NKI-RS-22-3 and NKI-RS-22-14;
- of Extra-18 only the twelve HLN-12 subjects are kept (the others are a template, twins and repeat scans).

The subjects are put in the order of sha256("2026:Mindboggle101:<subject>") and paired two by two in that order.

The dataset also gives every brain in MNI152 space. Those files are not used: for 14 of these subjects the label
volume there does not sit on its image (the left superior frontal gyrus lies at the back, on the right). The files
in each subject's own space are sound, which is checked here for every subject before it is written.
"""
import hashlib
import json
import shutil
import sys
import tarfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import download_file

URL = "https://osf.io/download/{}/"
# group: the OSF file id and MD5 of <group>_volumes.tar.gz
ARCHIVES = {"NKI-RS-22": ("vxhmw", "5109223835d5769154414d0e6aa73c84"),
            "NKI-TRT-20": ("q32ye", "ccee1a0c21e96059b6bebe71c3dbb533"),
            "MMRR-21": ("6c4th", "77390151d5ee29962750bba37a4feeeb"),
            "Extra-18": ("xn8se", "dbd50cc3545bc68515c5fb46418c0316")}
SUBJECTS = {"NKI-RS-22": [f"NKI-RS-22-{n}" for n in range(1, 23)],
            "NKI-TRT-20": [f"NKI-TRT-20-{n}" for n in range(1, 21) if n not in (5, 14)],
            "MMRR-21": [f"MMRR-21-{n}" for n in range(1, 22)],
            "Extra-18": [f"HLN-12-{n}" for n in range(1, 13)]}


def sound(labels: sitk.Image) -> bool:
    """The left hemisphere on the patient's left, the frontal lobe at the front, the parietal lobe at the top (LPS)."""
    values = sitk.GetArrayViewFromImage(labels)
    centre = lambda ids: np.array(labels.TransformContinuousIndexToPhysicalPoint(np.argwhere(np.isin(values, ids)).mean(0)[::-1].tolist()))
    return (centre(range(1000, 2000))[0] > centre(range(2000, 3000))[0] and centre((1028, 2028))[1] < centre((1011, 2011))[1]
            and centre((1029, 2029))[2] > centre((1009, 2009))[2])


def volume(raw: Path, name: str) -> Path:
    """RAW/<group>_volumes/<name>, the group's archive downloaded and unpacked there when the folder is missing."""
    group = next(group for group, names in SUBJECTS.items() if name in names)
    folder, part = raw / f"{group}_volumes", raw / f"{group}.part"
    if not folder.exists():
        file, md5 = ARCHIVES[group]
        archive = download_file(raw / f"{group}_volumes.tar.gz", URL.format(file), md5)
        shutil.rmtree(part, ignore_errors=True)
        with tarfile.open(archive) as members:
            members.extractall(part, filter="data")
        (part / folder.name).rename(folder)
        shutil.rmtree(part)
        archive.unlink()
    return folder / name


subjects = sorted((name for names in SUBJECTS.values() for name in names),
                  key=lambda name: hashlib.sha256(f"2026:Mindboggle101:{name}".encode()).hexdigest())
pairs = {f"{fixed}_{moving}": (fixed, moving) for fixed, moving in zip(subjects[::2], subjects[1::2])}
if sys.argv[1] == "--pool":
    for name in pairs:
        (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
for name in sys.argv[3:] or info["cases"] + info["development"]:
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    for side, subject in zip(("fixed", "moving"), (volume(raw, s) for s in pairs[name])):
        labels = sitk.Cast(sitk.ReadImage(str(subject / "labels.DKT31.manual.nii.gz")), sitk.sitkUInt16)  # stored as floats
        if not sound(labels):
            raise SystemExit(f"{subject.name}: the labels are not where the anatomy puts them")
        shutil.copyfile(subject / "t1weighted_brain.nii.gz", folder / f"{side}.nii.gz")
        sitk.WriteImage(labels, str(folder / f"{side}_labels.nii.gz"), True)
    print(folder.name, flush=True)
