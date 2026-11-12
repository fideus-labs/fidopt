"""CAMUS: one folder a view of a patient, from the CAMUS_public collection of the CREATIS portal
(https://humanheart-project.creatis.insa-lyon.fr/database/#collection/6373703d73e9f0047faa1bc8: its folder
database_nifti holds one folder a patient, patient0001 to patient0500, and database_split the provider's split; public
download, no account), read through the portal's Girder API, nothing written to RAW. Uses only the standard library.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

CASE is a patient and a view as the files name them (patient0027_2CH). Its folder holds that view's end-diastolic and
end-systolic frames and their masks, the provider's files byte for byte under uniform names: ED.nii.gz (the fixed
image), ES.nii.gz (the moving image), ED_gt.nii.gz and ES_gt.nii.gz (1 the left ventricular cavity, 2 the myocardium,
3 the left atrium). The half sequences from ED to ES and their masks, which the portal adds, are not used.

The pool reads only the Info files of the 500 patients, whatever their split. A patient gives one view, so that no two
cases share a patient: of its two views, those whose Info_<view>.cfg does not rate the image quality "Poor", the first
in the order of sha256("2026:CAMUS:<case>"). The paper keeps the poor-quality images out of its scores, their contours
"not considered clinically accurate and workable" (Leclerc et al. 2019, section III-A): a patient whose two views are
both poor gives no case, five of them in the provider's test split (database_split/subgroup_testing.txt, 50 patients),
which the test cases are drawn from. The development cases come from its training split (subgroup_training.txt, 400
patients).
"""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

API = "https://humanheart-project.creatis.insa-lyon.fr/database/api/v1"
NIFTI = "63fde55f73e9f004868fb7ac"  # the folder database_nifti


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


patients = {f["name"]: f["_id"] for f in json.loads(get(f"folder?parentType=folder&parentId={NIFTI}&limit=0"))}
if sys.argv[1] == "--pool":
    order = lambda case: hashlib.sha256(f"2026:CAMUS:{case}".encode()).hexdigest()
    for patient in sorted(patients):
        items, quality = files(patients[patient]), {}
        for view in ("2CH", "4CH"):
            info = get(f"item/{items[f'Info_{view}.cfg']}/download").decode()
            quality[f"{patient}_{view}"] = dict(line.split(":", 1) for line in info.splitlines() if ":" in line)["ImageQuality"].strip()
        kept = min((case for case in quality if quality[case] != "Poor"), key=order, default=None)
        if kept:
            (Path(sys.argv[2]) / kept).mkdir(parents=True, exist_ok=True)
    sys.exit()
out, info = Path(sys.argv[2]), json.loads((Path(__file__).resolve().parent / "dataset.json").read_text())
for case in sys.argv[3:] or info["cases"] + info["development"]:
    items = files(patients[case.split("_")[0]])
    (out / case).mkdir(parents=True, exist_ok=True)
    for name in ("ED", "ES", "ED_gt", "ES_gt"):
        (out / case / f"{name}.nii.gz").write_bytes(get(f"item/{items[f'{case}_{name}.nii.gz']}/download"))
    print(case, flush=True)
