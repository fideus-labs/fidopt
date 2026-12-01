"""ACDC: one folder a patient, from the ACDC collection of the CREATIS portal
(https://humanheart-project.creatis.insa-lyon.fr/database/#collection/637218c173e9f0047faa00fb: its folder "database"
holds training/ and testing/, one folder a patient; public download, no account), read through the portal's API.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A case is a patient as the portal names it (patient101); the pool is the 150 patients of training/ and testing/, listed
by the API, their folders checked against the 2,452,371,852 bytes pinned. Of a patient, Info.cfg and the two frames
below with their labels are downloaded to RAW/<patient>/ (the 4D cine is not), each checked against the size the API
gives. Needs SimpleITK and requests.

Info.cfg of each patient gives its end-diastolic and end-systolic frames (ED, ES); the folder holds those two frames
of the cine (patient101_frame01.nii.gz) and their labels (patient101_frame01_gt.nii.gz: 1 the right ventricular
cavity, 2 the myocardium, 3 the left ventricular cavity). The fixed image is the ED frame, the moving image the ES
frame, voxels as stored, the two on one grid.

The files' headers contradict themselves: pixdim holds the scan's voxel size (1.5625 x 1.5625 x 10 mm on patient103),
but the one transform they set, the sform, has 1 mm voxels. ITK reads pixdim (and warns of
"unexpected scales in sform"), nibabel the sform. Each file is written again with SimpleITK, with the geometry ITK
reads (pixdim, the identity direction, the origin at zero), so that every reader finds one; no voxel is changed.
"""
import json
import sys
from pathlib import Path

import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session

API = "https://humanheart-project.creatis.insa-lyon.fr/database/api/v1/"
DATABASE = "637218e573e9f0047faa00fc"  # the collection's folder "database"
SIZE = 2452371852  # the 150 patient folders

session = _session()


def get(path: str, **params) -> list[dict]:
    reply = session.get(API + path, params={"limit": 0, **params}, timeout=300)
    reply.raise_for_status()
    return reply.json()


patients = {p["name"]: p for split in get("folder", parentType="folder", parentId=DATABASE)
            for p in get("folder", parentType="folder", parentId=split["_id"])}
if len(patients) != 150 or sum(p["size"] for p in patients.values()) != SIZE:
    raise SystemExit("the ACDC collection is not the one pinned")
if sys.argv[1] == "--pool":
    for name in patients:
        (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    sys.exit()


def download(case: str, items: dict, name: str) -> Path:
    """RAW/<case>/<name>, downloaded once and checked against the size the API gives."""
    path = raw / case / name
    if not path.exists():
        reply = session.get(f"{API}item/{items[name]['_id']}/download", timeout=600)
        reply.raise_for_status()
        if len(reply.content) != items[name]["size"]:
            raise OSError(f"{case}/{name}: {len(reply.content)} bytes, not {items[name]['size']}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_name(path.name + ".part").write_bytes(reply.content)
        path.with_name(path.name + ".part").replace(path)
    return path


raw, out = Path(sys.argv[1]), Path(sys.argv[2])
descriptor = json.loads((Path(__file__).resolve().parent / "dataset.json").read_text())
for case in sys.argv[3:] or descriptor["cases"] + descriptor["development"]:
    items = {item["name"]: item for item in get("item", folderId=patients[case]["_id"])}
    cfg = download(case, items, "Info.cfg").read_text()
    info = dict(line.split(":", 1) for line in cfg.splitlines() if ":" in line)
    (out / case).mkdir(parents=True, exist_ok=True)
    for side, phase in (("fixed", "ED"), ("moving", "ES")):
        frame = f"{case}_frame{int(info[phase]):02d}"
        for source, name in ((f"{frame}.nii.gz", f"{side}_MR.nii.gz"), (f"{frame}_gt.nii.gz", f"{side}_labels.nii.gz")):
            sitk.WriteImage(sitk.ReadImage(str(download(case, items, source))), str(out / case / name), True)
    print(case, info["Group"].strip(), "ED", info["ED"].strip(), "ES", info["ES"].strip(), flush=True)
