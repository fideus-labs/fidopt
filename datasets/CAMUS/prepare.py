"""CAMUS: one folder a view of a patient, from the CAMUS_public collection of the CREATIS portal
(https://humanheart-project.creatis.insa-lyon.fr/database/#collection/6373703d73e9f0047faa1bc8: its folder
database_nifti holds one folder a patient, patient0001 to patient0500, and database_split the provider's split; public
download, no account), read through the portal's Girder API. Uses only the standard library.

    python prepare.py OUT [CASE ...]
    python prepare.py OUT --training

CASE is a patient and a view as the files name them (patient0027_2CH). Its folder holds that view's end-diastolic and
end-systolic frames and their masks, the provider's files byte for byte under uniform names: ED.nii.gz (the fixed
image), ES.nii.gz (the moving image), ED_gt.nii.gz and ES_gt.nii.gz (1 the left ventricular cavity, 2 the myocardium,
3 the left atrium). The half sequences from ED to ES and their masks, which the portal adds, are not used.

Without CASE, only the Info files are read and the pool is printed, one line a patient of the provider's test split
(database_split/subgroup_testing.txt, 50 patients): its case and the image quality of that view. A patient gives one
view, so that no two cases share a patient: of its two views, those whose Info_<view>.cfg does not rate the image
quality "Poor", the first in the order of sha256("2026:CAMUS:<case>"). The paper keeps the poor-quality images out of
its scores, their contours "not considered clinically accurate and workable" (Leclerc et al. 2019, section III-A):
the five patients of the test split whose two views are both poor give no case. With --training, the same for the
provider's training split (subgroup_training.txt, 400 patients), the pool of the development cases.
"""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

API = "https://humanheart-project.creatis.insa-lyon.fr/database/api/v1"
NIFTI, SPLIT = "63fde55f73e9f004868fb7ac", "66e27d12961576b1bad4e4e1"  # the folders database_nifti and database_split


def get(path: str) -> bytes:
    for attempt in range(5):
        try:
            with urllib.request.urlopen(f"{API}/{path}", timeout=120) as response:
                return response.read()
        except OSError:
            if attempt == 4:
                raise


def files(folder: str) -> dict[str, str]:
    return {item["name"]: item["_id"] for item in json.loads(get(f"item?folderId={folder}&limit=0"))}


out, wanted = Path(sys.argv[1]), sys.argv[2:]
split = "subgroup_training.txt" if wanted == ["--training"] else "subgroup_testing.txt"
wanted = [] if wanted == ["--training"] else wanted
patients = {f["name"]: f["_id"] for f in json.loads(get(f"folder?parentType=folder&parentId={NIFTI}&limit=0"))}
if not wanted:
    order = lambda case: hashlib.sha256(f"2026:CAMUS:{case}".encode()).hexdigest()
    for patient in get(f"item/{files(SPLIT)[split]}/download").decode().split():
        items, quality = files(patients[patient]), {}
        for view in ("2CH", "4CH"):
            info = get(f"item/{items[f'Info_{view}.cfg']}/download").decode()
            quality[f"{patient}_{view}"] = dict(line.split(":", 1) for line in info.splitlines() if ":" in line)["ImageQuality"].strip()
        kept = min((case for case in quality if quality[case] != "Poor"), key=order, default=None)
        print(f"{kept} {quality[kept]}" if kept else f"{patient} none (both views poor)", flush=True)
for case in wanted:
    items = files(patients[case.split("_")[0]])
    (out / case).mkdir(parents=True, exist_ok=True)
    for name in ("ED", "ES", "ED_gt", "ES_gt"):
        (out / case / f"{name}.nii.gz").write_bytes(get(f"item/{items[f'{case}_{name}.nii.gz']}/download"))
    print(case, flush=True)
