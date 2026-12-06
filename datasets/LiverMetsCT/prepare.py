"""CT follow-up of liver metastases: one folder a patient, from the archives of Harvard Dataverse doi:10.7910/DVN/TUW8FZ.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The three archives of version 1.2 (2026-06-23), which anyone can download, RAR-Patients1-20.rar (1.6 GB),
RAR-Patients21-40.rar (1.6 GB) and RAR-Patients41-54.rar (0.9 GB), https://dataverse.harvard.edu/api/access/datafile/<id>
with the ids 14008823, 14008824 and 14008822, are downloaded whole to RAW when a patient asked for is in them and they
are not there, and checked against the MD5 Dataverse gives. Version 2.0 (2026-06-24) lists only metadata.tab and
Readme.txt. Each archive holds one RAR a pair of exams (Patient-NN.rar), whose folders are named after the exam's date
and hold CT.nii, LiverMask.nii and MetastasisMask.nii. A case is a patient, Patient-01 to Patient-54 (metadata.tab
numbers them 1 to 54); the pool is the 54. Reading RAR5 needs libarchive-c on libarchive 3.4 or later; the liver is
written with SimpleITK; the download needs requests.

The earlier exam, by the date its folder is named after (day.month.year, or year first), is the fixed image, the later
one the moving image: fixed_CT.nii, fixed_LiverMask.nii, fixed_MetastasisMask.nii and the same for moving. The files
are copied byte for byte, and one file is added a side, fixed_liver.nii.gz and moving_liver.nii.gz: the liver as
label 1, the voxels either mask marks. LiverMask holds the liver with its metastases, except for a few voxels at their
edge; some files also mark a few voxels 2, and in the first exam of Patient-02 the two files are swapped (LiverMask
holds the metastases, MetastasisMask the liver), which the union undoes. A patient with three exams comes as two
pairs that share the middle exam, Patient-NN(1) and Patient-NN(2): the first is taken, so that a case is a patient
and no exam is scored twice. No case is dropped.
"""
import json
import re
import sys
from pathlib import Path

import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import download_file

URL = "https://dataverse.harvard.edu/api/access/datafile/{}"
ARCHIVES = {  # version 1.2: each archive's file id and MD5
    "RAR-Patients1-20.rar": (14008823, "c73010e5b4342339724e5f70713fb2ce"),
    "RAR-Patients21-40.rar": (14008824, "afe5556a354a5301c655402f99234b67"),
    "RAR-Patients41-54.rar": (14008822, "48eaeee39b0f2f28c92dd98c960df0ae"),
}


def date(folder: str) -> tuple[int, int, int]:
    numbers = [int(n) for n in re.findall(r"\d+", folder)]
    return tuple(numbers) if numbers[0] > 31 else tuple(numbers[::-1])  # (year, month, day)


if sys.argv[1] == "--pool":
    for patient in range(1, 55):
        (Path(sys.argv[2]) / f"Patient-{patient:02d}").mkdir(parents=True, exist_ok=True)
    sys.exit()

import libarchive  # noqa: E402 - the cases need it, the pool does not

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
wanted = set(sys.argv[3:] or info["cases"] + info["development"])
found = set()
for archive, (key, md5) in ARCHIVES.items():
    first, last = map(int, re.findall(r"\d+", archive))
    if not any(first <= int(patient.removeprefix("Patient-")) <= last for patient in wanted):
        continue  # no patient asked for in this archive
    with libarchive.file_reader(str(download_file(raw / archive, URL.format(key), md5))) as outer:
        for pair in outer:
            match = re.fullmatch(r"(Patient-\d+)(\(1\))?\.rar", pair.pathname)
            if not match or match[1] not in wanted:
                continue  # the second pair of a three-exam patient, or a patient not asked for
            with libarchive.memory_reader(b"".join(pair.get_blocks())) as inner:
                files = {tuple(f.pathname.split("/")[1:]): b"".join(f.get_blocks()) for f in inner if f.isfile}
            exams = sorted({exam for exam, _ in files}, key=date)
            assert len(exams) == 2, (pair.pathname, exams)
            folder = out / match[1]
            folder.mkdir(parents=True, exist_ok=True)
            for (exam, name), data in files.items():
                (folder / f"{('fixed', 'moving')[exams.index(exam)]}_{name}").write_bytes(data)
            for side in ("fixed", "moving"):
                liver, metastases = (sitk.ReadImage(str(folder / f"{side}_{name}.nii")) for name in ("LiverMask", "MetastasisMask"))
                sitk.WriteImage(sitk.Cast((liver != 0) | (metastases != 0), sitk.sitkUInt8), str(folder / f"{side}_liver.nii.gz"), True)
            print(match[1], *exams, flush=True)
            found.add(match[1])
if wanted - found:
    raise ValueError(f"Requested patients absent from the archives: {sorted(wanted - found)}")
