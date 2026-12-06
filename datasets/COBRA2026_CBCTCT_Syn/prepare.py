"""COBRA2026: one folder a patient, the CBCT reconstructed from the patient's measured projections and the planning CT
the provider registered onto it, from the training set (Zenodo record 21322350, CC BY-NC 4.0), served file by file by
CREATIS's Girder warehouse, no account.

    python prepare.py --pool OUT              one empty folder a training case, for fidopt draw
    python prepare.py --pin RAW [CASE ...]    the cases' files fetched into RAW and pinned in source.json
    python prepare.py RAW OUT [CASE ...]      the cases named, by default the descriptor's test and development cases

A case is one of the 692 training patients (A, B, C, D, F, G: six centres, the first letter of its name). Its files
are read from the warehouse's folder COBRA2026_Train (Girder id below) by item id, each checked against the size and
SHA-256 that source.json pins for the descriptor's cases, or against the size the warehouse lists for any other (it
gives no checksum), and kept in RAW/<case>/ for the next run:

- cbct.mha, the source: cbct_rtk.mha copied byte for byte, the CBCT the provider reconstructed from the measured
  projections with RTK's FDK, on the clinical reconstruction's grid, converted to CT numbers by its fixed formula
  (CBCT_mu * 2^16 - 1024);
- ct.mha, the target: ct_def_masked.mha copied byte for byte, the planning CT registered to that CBCT by elastix
  (rigid, then a B-spline on the IMPACT similarity), its gas pockets matched to the CBCT's through a synthetic CT, on
  the CBCT's grid, -1024 outside the CBCT's field of view;
- mask.nii.gz: the body inside the field of view, from the source alone: the CBCT's voxels above -500 inside the
  provider's field-of-view mask without the couch (fov_cbct_nocouch.mha), the largest connected part, its holes filled
  slice by slice.

The three images must share one grid. Needs SimpleITK, numpy and requests.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session

GIRDER = "https://tomoradio-warehouse.creatis.insa-lyon.fr/api/v1/"
TRAIN = "69b93ca75363131190cefb54"  # the folder COBRA2026_Train, one subfolder a centre, one a case under it
FILES = {"cbct_rtk.mha": "cbct.mha", "ct_def_masked.mha": "ct.mha", "fov_cbct_nocouch.mha": None}
here = Path(__file__).parent
SOURCE = here / "source.json"
session = _session()


def listing(kind: str, parent: str) -> list[dict]:
    query = {"parentType": "folder", "parentId": parent} if kind == "folder" else {"folderId": parent}
    reply = session.get(GIRDER + kind, params={**query, "limit": 0}, timeout=300)
    reply.raise_for_status()
    return reply.json()


def training() -> dict:
    """Every training case: its folder's id."""
    return {case["name"]: case["_id"] for centre in listing("folder", TRAIN) for case in listing("folder", centre["_id"])}


def fetch(raw: Path, case: str, name: str, item: str, size: int, sha256: str | None) -> Path:
    path = raw / case / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        reply = session.get(f"{GIRDER}item/{item}/download", timeout=600)
        reply.raise_for_status()
        path.with_suffix(".part").write_bytes(reply.content)
        path.with_suffix(".part").rename(path)
    data = path.read_bytes()
    if len(data) != size or (sha256 and hashlib.sha256(data).hexdigest() != sha256):
        raise SystemExit(f"{case}/{name}: not the file pinned")
    return path


def body(cbct: sitk.Image, fov: sitk.Image) -> sitk.Image:
    mask = sitk.And(cbct > -500, fov > 0)
    parts = sitk.RelabelComponent(sitk.ConnectedComponent(mask), sortByObjectSize=True)
    mask = sitk.Cast(parts == 1, sitk.sitkUInt8)
    slices = [sitk.BinaryFillhole(mask[:, :, k]) for k in range(mask.GetSize()[2])]
    filled = sitk.JoinSeries(slices)
    filled.CopyInformation(mask)
    return sitk.Cast(filled, sitk.sitkUInt8)


def names(args: list[str]) -> list[str]:
    info = json.loads((here / "dataset.json").read_text())
    return args or info["cases"] + info["development"]


if sys.argv[1] == "--pool":
    for case in training():
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
elif sys.argv[1] == "--pin":
    raw, folders = Path(sys.argv[2]), training()
    pins = json.loads(SOURCE.read_text()) if SOURCE.exists() else {}
    for case in names(sys.argv[3:]):
        items = {item["name"]: item for item in listing("item", folders[case])}
        pins[case] = {}
        for name in FILES:
            item = items[name]
            path = fetch(raw, case, name, item["_id"], item["size"], None)
            pins[case][name] = {"item": item["_id"], "size": item["size"], "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        print(case, "pinned", flush=True)
    SOURCE.write_text(json.dumps(dict(sorted(pins.items())), indent=1) + "\n")
else:
    raw, out, pins, folders = Path(sys.argv[1]), Path(sys.argv[2]), json.loads(SOURCE.read_text()), {}
    for case in names(sys.argv[3:]):
        if case not in pins:  # not pinned: the item and size the warehouse lists
            folders = folders or training()
            items = {item["name"]: item for item in listing("item", folders[case])}
            pins[case] = {name: {"item": items[name]["_id"], "size": items[name]["size"], "sha256": None} for name in FILES}
        paths = {name: fetch(raw, case, name, **pin) for name, pin in pins[case].items()}
        cbct, ct, fov = (sitk.ReadImage(str(paths[name])) for name in FILES)
        for other in (ct, fov):
            assert other.GetSize() == cbct.GetSize() and np.allclose(other.GetOrigin(), cbct.GetOrigin()) and \
                np.allclose(other.GetSpacing(), cbct.GetSpacing()) and np.allclose(other.GetDirection(), cbct.GetDirection()), case
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        for name, copy in FILES.items():
            if copy:
                (folder / copy).write_bytes(paths[name].read_bytes())
        mask = body(cbct, fov)
        sitk.WriteImage(mask, str(folder / "mask.nii.gz"), True)
        print(case, cbct.GetSize(), np.round(cbct.GetSpacing(), 3), "mask", f"{np.mean(sitk.GetArrayViewFromImage(mask)):.2f}", flush=True)
