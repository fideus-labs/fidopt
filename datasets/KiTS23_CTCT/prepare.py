"""KiTS23_CTCT (CC BY-NC-SA 4.0): one folder a pair of two patients' preoperative CTs, from the KiTS23 challenge's
imaging repository on Hugging Face (datasets/neheller/KiTS-Challenge-Imaging, not gated), read at the commit pinned
below, as KiTS23 reads it.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases
    python prepare.py --labels OUT [CASE ...]   then their labels, by ../segment.py, the kidney cysts out

The pool is the 226 patients of the repository's 489 that neither KiTSCT (cases 00000 to 00209, TCIA's C4KC-KiTS)
nor KiTS23 (its test and development cases) holds. They are put in the order of sha256("2026:KiTS23_CTCT:<case>")
and paired two by two, with no regard to sex, age or phase: a pair is named <first>_<second> after the case numbers,
the first patient's CT the fixed image, the second's the moving one; the pool is the 113 pairs. Each file is checked
against the SHA-256 the repository's listing gives, and downloaded into the pair's folder of OUT, nothing to RAW.

- fixed_CT.nii.gz, moving_CT.nii.gz: the repository's images byte for byte, in Hounsfield units;
- fixed_kidneys.nii.gz, moving_kidneys.nii.gz: the repository's segmentation of each, its kidney, tumour and cyst
  (1, 2, 3) made one label, 1 the whole kidneys with their masses, on the image's grid.

--labels then makes fixed_labels.nii.gz and moving_labels.nii.gz, TotalSegmentator's labels (task total) of each image
through ../segment.py, its KonfAI app, and sets its kidney cysts (23 and 24) to 0 in both: a cyst is one patient's, not
a structure two patients share. Needs requests and SimpleITK.
"""
import hashlib
import json
import sys
from pathlib import Path

import requests
import SimpleITK as sitk

REPOSITORY = "https://huggingface.co/datasets/neheller/KiTS-Challenge-Imaging"
COMMIT = "65f1f295873a326230153c7e1de0c7dba10f0b29"
HERE = Path(__file__).resolve().parent

if sys.argv[1] == "--labels":
    sys.path.insert(0, str(HERE.parent))
    from segment import labels
    out, cases = labels(HERE, "total", {"fixed": "fixed_CT.nii.gz", "moving": "moving_CT.nii.gz"})
    for case in cases:
        for side in ("fixed", "moving"):
            path = str(out / case / f"{side}_labels.nii.gz")
            sitk.WriteImage(sitk.ChangeLabel(sitk.ReadImage(path), {23: 0, 24: 0}), path, True)
    sys.exit()

listing = {}
for folder in ("images", "segmentations"):
    reply = requests.get(f"https://huggingface.co/api/datasets/neheller/KiTS-Challenge-Imaging/tree/{COMMIT}/{folder}?limit=1000", timeout=600)
    reply.raise_for_status()
    listing.update({item["path"]: item["lfs"]["oid"] for item in reply.json()})
kits23 = json.loads((HERE.parent / "KiTS23" / "dataset.json").read_text())
held = {f"case_{n:05d}" for n in range(210)} | set(kits23["cases"] + kits23["development"])
patients = sorted({Path(path).name[:-len(".nii.gz")] for path in listing} - held,
                  key=lambda case: hashlib.sha256(f"2026:KiTS23_CTCT:{case}".encode()).hexdigest())
assert len(listing) == 978 and len(patients) == 226, "the repository changed"
pairs = {f"{a[5:]}_{b[5:]}": (a, b) for a, b in zip(patients[::2], patients[1::2])}

if sys.argv[1] == "--pool":
    for pair in pairs:
        (Path(sys.argv[2]) / pair).mkdir(parents=True, exist_ok=True)
    sys.exit()


def get(path: str, target: Path) -> None:
    digest = hashlib.sha256()
    with requests.get(f"{REPOSITORY}/resolve/{COMMIT}/{path}", stream=True, timeout=600) as reply, open(target, "wb") as file:
        reply.raise_for_status()
        for chunk in reply.iter_content(1 << 22):
            file.write(chunk)
            digest.update(chunk)
    if digest.hexdigest() != listing[path]:
        raise SystemExit(f"{path}: not the file of commit {COMMIT}")


info = json.loads((HERE / "dataset.json").read_text())
out = Path(sys.argv[2])
for pair in sys.argv[3:] or info["cases"] + info["development"]:
    folder = out / pair
    folder.mkdir(parents=True, exist_ok=True)
    for side, case in zip(("fixed", "moving"), pairs[pair]):
        get(f"images/{case}.nii.gz", folder / f"{side}_CT.nii.gz")
        get(f"segmentations/{case}.nii.gz", folder / f"{side}_kits.nii.gz")
        kits = sitk.ReadImage(str(folder / f"{side}_kits.nii.gz"))
        sitk.WriteImage(sitk.Cast(kits > 0, sitk.sitkUInt8), str(folder / f"{side}_kidneys.nii.gz"), True)
        (folder / f"{side}_kits.nii.gz").unlink()
    print(pair, flush=True)
