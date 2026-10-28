"""CT follow-up of liver metastases: one folder a patient, from the archives of Harvard Dataverse doi:10.7910/DVN/TUW8FZ.

    python prepare.py RAW OUT [CASE ...]

RAW holds the three archives of version 1.2 (2026-06-23), which anyone can download: RAR-Patients1-20.rar,
RAR-Patients21-40.rar and RAR-Patients41-54.rar, https://dataverse.harvard.edu/api/access/datafile/<id> with the ids
14008823, 14008824 and 14008822. Version 2.0 (2026-06-24) lists only metadata.tab and Readme.txt. Each archive holds
one RAR a pair of exams (Patient-NN.rar), whose folders are named after the exam's date and hold CT.nii, LiverMask.nii
and MetastasisMask.nii. Reading RAR5 needs libarchive-c on libarchive 3.4 or later; the liver is written with SimpleITK.

The earlier exam, by the date its folder is named after (day.month.year, or year first), is the fixed image, the later
one the moving image: fixed_CT.nii, fixed_LiverMask.nii, fixed_MetastasisMask.nii and the same for moving. The files
are copied byte for byte, and one file is added a side, fixed_liver.nii.gz and moving_liver.nii.gz: the liver as
label 1, the voxels either mask marks. LiverMask holds the liver with its metastases, except for a few voxels at their
edge; some files also mark a few voxels 2, and in the first exam of Patient-02 the two files are swapped (LiverMask
holds the metastases, MetastasisMask the liver), which the union undoes. A patient with three exams comes as two
pairs that share the middle exam, Patient-NN(1) and Patient-NN(2): the first is taken, so that a case is a patient
and no exam is scored twice. No case is dropped.
CASE limits the output to those patients (Patient-10 ...).
"""
import hashlib
import re
import sys
from pathlib import Path

import libarchive
import SimpleITK as sitk

MD5 = {
    "RAR-Patients1-20.rar": "c73010e5b4342339724e5f70713fb2ce",
    "RAR-Patients21-40.rar": "afe5556a354a5301c655402f99234b67",
    "RAR-Patients41-54.rar": "48eaeee39b0f2f28c92dd98c960df0ae",
}


def date(folder: str) -> tuple[int, int, int]:
    numbers = [int(n) for n in re.findall(r"\d+", folder)]
    return tuple(numbers) if numbers[0] > 31 else tuple(numbers[::-1])  # (year, month, day)


raw, out, wanted = Path(sys.argv[1]), Path(sys.argv[2]), set(sys.argv[3:])
archives = sorted(raw.glob("RAR-Patients*.rar"))
if not archives:
    raise ValueError("No version 1.2 RAR archives found")
for archive in archives:
    with archive.open("rb") as stream:
        if archive.name not in MD5 or hashlib.file_digest(stream, "md5").hexdigest() != MD5[archive.name]:
            raise ValueError(f"{archive.name}: not the pinned Dataverse version 1.2 file")
found = set()
for archive in archives:
    with libarchive.file_reader(str(archive)) as outer:
        for pair in outer:
            match = re.fullmatch(r"(Patient-\d+)(\(1\))?\.rar", pair.pathname)
            if not match or (wanted and match[1] not in wanted):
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
    raise ValueError(f"Requested patients absent from the supplied archives: {sorted(wanted - found)}")
