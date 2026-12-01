"""ENHANCE.PET 1.6k (AWS Open Data, s3://enhance-pet-1-6k, release of 2025-08-13), its Leipzig and Careggi studies
(CC BY 4.0): one folder a patient, the CT of an FDG-PET/CT study and its 127 structures.

    python prepare.py --pool OUT          one empty folder a patient (one study a patient, below), for fidopt draw
    python prepare.py --pin               source.json: the ETag of each file of the descriptor's cases
    python prepare.py RAW OUT [CASE ...]  the cases named, by default the descriptor's test and development cases

The bucket needs no account. Every file is fetched once into RAW/<key> with If-Match on the ETag source.json pins for
the descriptor's cases, so that a file changed since is refused, or on the one the bucket lists for any other;
PT-details.xlsx is checked against its MD5. A case reads:

- image.nii.gz: imaging-data/images/CT/<study>.nii.gz as delivered (a hard link), Hounsfield units in 32-bit floats;
- labels.nii.gz: the provider's maps of six groups (ground-truth/Organs, Cardiac, Muscles, Peripheral-Bones, Ribs,
  Vertebrae) in one map, in that order; Body-Composition (skeletal muscle and fat around L3, which the muscles overlap)
  is left out. Names follow TotalSegmentator where it has them.
- ignore.nii.gz: 1 where two groups both claim a voxel, taken out of the truth and the prediction before scoring (the
  later group's label stays in labels.nii.gz there, unscored).

One study a patient: the studies carry no patient key, so two studies of a site are taken for one patient when the
sex is the same, the heights within 2 cm, the weights within 10 kg and the ages apart by the time between the two
studies (within 0.11 year at Leipzig, whose ages have a decimal, 1.01 at Careggi, whose ages are whole years); the
pool keeps the first study of each group so linked. An exam delivered twice (the same site, date and PET series time
under two numbers: 1028 and 1240, 1200 and 1208, 1201 and 1209) is taken once, under its higher number.
../ENHANCEPET_CTPET_Syn/prepare.py reuses the helpers.
Needs SimpleITK, numpy and requests.
"""
import hashlib
import io
import itertools
import json
import os
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session

HERE = Path(__file__).resolve().parent
BUCKET = "https://enhance-pet-1-6k.s3.us-west-2.amazonaws.com/"
DETAILS = ("PT-details.xlsx", "877c93349882eebb149a1c24d0f6ee9c")
SITES = {"University Hospital Leipzig": "Leipzig", "Azienda Ospedalierio Universitaria Careggi": "Careggi"}
RENAME = {"bladder": "urinary_bladder", "portal_splenic_vein": "portal_vein_and_splenic_vein", "clavicle_left": "clavicula_left",
          "clavicle_right": "clavicula_right", "fingers_left": "phalanges_hand_left", "fingers_right": "phalanges_hand_right",
          "toes_left": "phalanges_feet_left", "toes_right": "phalanges_feet_right"}
GROUPS = {  # the provider's labels.json, its seven groups less Body-Composition
    "Organs": ["adrenal_gland_left", "adrenal_gland_right", "bladder", "brain", "gallbladder", "kidney_left", "kidney_right", "liver",
               "lung_lower_lobe_left", "lung_lower_lobe_right", "lung_middle_lobe_right", "lung_upper_lobe_left", "lung_upper_lobe_right",
               "pancreas", "spleen", "stomach", "thyroid_left", "thyroid_right"],
    "Cardiac": ["heart_myocardium", "heart_atrium_left", "heart_atrium_right", "heart_ventricle_left", "heart_ventricle_right", "aorta",
                "iliac_artery_left", "iliac_artery_right", "iliac_vena_left", "iliac_vena_right", "inferior_vena_cava", "portal_splenic_vein",
                "pulmonary_artery"],
    "Muscles": ["autochthon_left", "autochthon_right", "gluteus_maximus_left", "gluteus_maximus_right", "gluteus_medius_left",
                "gluteus_medius_right", "gluteus_minimus_left", "gluteus_minimus_right", "iliopsoas_left", "iliopsoas_right"],
    "Peripheral-Bones": [f"{bone}_{side}" for bone in ("carpal", "clavicle", "femur", "fibula", "fingers", "humerus", "metacarpal",
                                                        "metatarsal", "patella", "radius", "scapula") for side in ("left", "right")]
                        + ["skull"] + [f"{bone}_{side}" for bone in ("tarsal", "tibia", "toes", "ulna") for side in ("left", "right")],
    "Ribs": [f"rib_{side}_{k}" for side in ("left", "right") for k in range(1, 14)] + ["sternum"],
    "Vertebrae": [f"vertebrae_{v}" for v in ["C1", "C2", "C3", "C4", "C5", "C6", "C7"] + [f"T{k}" for k in range(1, 13)]
                  + [f"L{k}" for k in range(1, 7)]] + ["hip_left", "hip_right", "sacrum"],
}


def names() -> dict[str, str]:
    """The combined map's labels, value -> name, groups in order."""
    flat = [RENAME.get(n, n) for group in GROUPS.values() for n in group]
    return {str(i): n for i, n in enumerate(flat, 1)}


def get(path: str, etag: str | None = None) -> bytes:
    reply = _session().get(BUCKET + path, headers={"If-Match": f'"{etag}"'} if etag else {}, timeout=600)
    reply.raise_for_status()
    return reply.content


def fetch(raw: Path, key: str, etag: str) -> Path:
    """RAW/<key>, fetched once, refused by the server if its ETag is no longer the one pinned."""
    out = raw / key
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        part = out.with_name(out.name + ".part")
        with _session().get(BUCKET + key, headers={"If-Match": f'"{etag}"'}, stream=True, timeout=600) as reply, part.open("wb") as stream:
            reply.raise_for_status()
            for chunk in reply.iter_content(1 << 22):
                stream.write(chunk)
        part.replace(out)
    return out


def studies() -> list[dict]:
    """PT-details.xlsx's rows (first sheet), checked against its MD5: Patient (the study), Data-Source, Sex, Age..."""
    data = get(DETAILS[0])
    assert hashlib.md5(data).hexdigest() == DETAILS[1], "PT-details.xlsx changed"
    book = zipfile.ZipFile(io.BytesIO(data))
    shared = [re.sub(r"<[^>]+>", "", s) for s in re.findall(r"<si>(.*?)</si>", book.read("xl/sharedStrings.xml").decode(), re.S)]
    rows = []
    for row in re.findall(r"<row[^>]*>(.*?)</row>", book.read("xl/worksheets/sheet1.xml").decode(), re.S):
        cells = {}
        for ref, attrs, body in re.findall(r'<c r="([A-Z]+)\d+"([^>]*?)(?:/>|>(.*?)</c>)', row, re.S):
            value = re.search(r"<v>(.*?)</v>", body or "")
            cells[ref] = shared[int(value.group(1))] if value and 't="s"' in attrs else value.group(1) if value else None
        rows.append([cells.get(c) for c in sorted(cells, key=lambda c: (len(c), c))])
    return [dict(zip(rows[0], r)) for r in rows[1:] if r and r[0]]


def patients(rows: list[dict]) -> dict[str, list[str]]:
    """The studies of each site grouped by the rule above, keyed by the group's first study. An exam delivered twice
    (the same site, date and PET series time under two numbers: 1028 and 1240, 1200 and 1208, 1201 and 1209) is taken
    once, under its higher number."""
    number = lambda v: float(v) if v not in (None, "") else None
    rows = [r for r in rows if r["Data-Source"] in SITES]
    series = {(r["Data-Source"], r["Acquisition Date"], r["Series Time"]): r["Patient"] for r in sorted(rows, key=lambda r: int(r["Patient"]))}
    rows = [r for r in rows if series[r["Data-Source"], r["Acquisition Date"], r["Series Time"]] == r["Patient"]]
    parent = {r["Patient"]: r["Patient"] for r in rows}
    def root(s):
        while parent[s] != s:
            s = parent[s]
        return s
    for a, b in itertools.combinations(rows, 2):
        if a["Data-Source"] != b["Data-Source"] or a["Sex"] != b["Sex"] or a["Acquisition Date"] == b["Acquisition Date"]:
            continue
        ha, hb, wa, wb = (number(r[k]) for k in ("Height [m]", "Weight [kg]") for r in (a, b))
        if None in (ha, hb, wa, wb) or abs(ha - hb) > 0.02 or abs(wa - wb) > 10:
            continue
        lag = (number(b["Acquisition Date"]) - number(a["Acquisition Date"])) / 365.25
        if abs(number(b["Age"]) - number(a["Age"]) - lag) <= (0.11 if SITES[a["Data-Source"]] == "Leipzig" else 1.01):
            parent[root(b["Patient"])] = root(a["Patient"])
    groups = {}
    for r in rows:
        groups.setdefault(root(r["Patient"]), []).append(r["Patient"])
    return {min(g): sorted(g) for g in groups.values()}


def listing(prefixes: list[str]) -> dict[str, str]:
    """key -> ETag of the bucket's objects under these prefixes."""
    found = {}
    for prefix in prefixes:
        token = None
        while True:
            query = {"list-type": "2", "prefix": prefix, **({"continuation-token": token} if token else {})}
            text = _session().get(BUCKET, params=query, timeout=300).text
            for key, etag in re.findall(r"<Key>([^<]*)</Key>.*?<ETag>&quot;([^&]*)&quot;</ETag>", text, re.S):
                found[key] = etag
            token = (re.findall(r"<NextContinuationToken>([^<]*)</NextContinuationToken>", text) or [None])[0]
            if not token:
                break
    return found


def pin(here: Path, keys: dict[str, list[str]]) -> None:
    """here/source.json: {case: {key: ETag}} for the keys of each case."""
    etags = listing(sorted({k.rsplit("/", 1)[0] + "/" for ks in keys.values() for k in ks}))
    (here / "source.json").write_text(json.dumps({case: {k: etags[k] for k in ks} for case, ks in keys.items()}, indent=1) + "\n")


def case_keys(study: str) -> list[str]:
    return [f"imaging-data/images/CT/{study}.nii.gz"] + [f"imaging-data/ground-truth/{g}/{study}.nii.gz" for g in GROUPS]


def main() -> None:
    if sys.argv[1] == "--pool":
        for study in patients(studies()):
            (Path(sys.argv[2]) / study).mkdir(parents=True, exist_ok=True)
        return
    info = json.loads((HERE / "dataset.json").read_text())
    if sys.argv[1] == "--pin":
        pin(HERE, {case: case_keys(case) for case in info["cases"] + info["development"]})
        return
    source = json.loads((HERE / "source.json").read_text())
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    for case in sys.argv[3:] or info["cases"] + info["development"]:
        keys = case_keys(case)
        etags = source.get(case) or listing(keys)
        ct_path = fetch(raw, keys[0], etags[keys[0]])
        ct = sitk.ReadImage(str(ct_path))
        labels, offset, ignore = np.zeros(ct.GetSize()[::-1], np.uint8), 0, np.zeros(ct.GetSize()[::-1], bool)
        for group, key in zip(GROUPS, keys[1:]):
            part = sitk.ReadImage(str(fetch(raw, key, etags[key])))
            assert part.GetSize() == ct.GetSize() and np.allclose(part.GetOrigin(), ct.GetOrigin(), atol=0.01) \
                and np.allclose(part.GetSpacing(), ct.GetSpacing(), atol=1e-4), f"{case} {group}: off the CT's grid"
            values = sitk.GetArrayFromImage(part)
            assert values.max() <= len(GROUPS[group]), (case, group, values.max())
            ignore |= (values > 0) & (labels > 0)
            labels[values > 0] = values[values > 0] + offset
            offset += len(GROUPS[group])
        image = sitk.GetImageFromArray(labels)
        image.CopyInformation(ct)
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(image, str(folder / "labels.nii.gz"), True)
        claimed = sitk.GetImageFromArray(ignore.astype(np.uint8))
        claimed.CopyInformation(ct)
        sitk.WriteImage(claimed, str(folder / "ignore.nii.gz"), True)
        (folder / "image.nii.gz").unlink(missing_ok=True)
        os.link(ct_path, folder / "image.nii.gz")
        print(case, ct.GetSize(), np.round(ct.GetSpacing(), 3).tolist(), f"{len(np.unique(labels)) - 1} structures, {int(ignore.sum())} voxels claimed twice", flush=True)


if __name__ == "__main__":
    main()
