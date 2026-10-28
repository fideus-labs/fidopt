"""DoseRAD2026 (huggingface.co/datasets/LMUK-RADONC-PHYS-RES/DoseRAD2026 at the revision below, CC BY-NC 4.0): one
folder a patient of the training set, the 0.35 T MR-Linac MR and the CT the provider registered to it deformably.

    python prepare.py --pool OUT              one empty folder a patient, for fidopt draw
    python prepare.py RAW OUT [CASE ...]      the patients named, by default the descriptor's test and development cases

RAW keeps the provider's files under their own paths, each checked against the SHA-256 the repository lists for it;
a file already there is not fetched again. Needs SimpleITK, numpy and requests.

The images are the proton subset's (proton/training/<patient>/image/mr.mha and ct.mha): SynthRAD2025's own grid of
1 x 1 x 3 mm, which the photon subset resamples to 2 mm. The doses are not read.

- mr.nii.gz, the source: the provider's MR, as delivered (0 outside the body).
- ct.nii.gz, the target: the provider's CT, deformed onto the MR's grid by the provider, in Hounsfield units (-1024
  outside the body), as delivered.
- mask.nii.gz: the body. The provider set everything outside the intersection of a body mask of each image to -1024
  in the CT and 0 in the MR; the mask is where either image is above that value, its holes filled.

Patient 1THB002 is left out: SynthRAD2025_MRCT holds it (a test case), and DoseRAD2026's images are SynthRAD2025's.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import requests
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import Remote

REVISION = "e2b0a7cd81a17b21fd2568dae9b4d5f9a2883eab"
REPOSITORY = "https://huggingface.co/{}datasets/LMUK-RADONC-PHYS-RES/DoseRAD2026/{}/" + REVISION + "/{}"
TRAINING = "proton/training"
TAKEN = {"1THB002"}  # in SynthRAD2025_MRCT


def listing(path: str) -> list[dict]:
    reply = requests.get(REPOSITORY.format("api/", "tree", path), timeout=300)
    reply.raise_for_status()
    return reply.json()


def patients() -> list[str]:
    return sorted(Path(e["path"]).name for e in listing(TRAINING) if e["type"] == "directory" and Path(e["path"]).name not in TAKEN)


def fetch(raw: Path, path: str, sha256: str) -> sitk.Image:
    target = raw / path
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        remote = Remote(REPOSITORY.format("", "resolve", path))
        data = remote.read(remote.size)
        assert hashlib.sha256(data).hexdigest() == sha256, path
        part = target.with_name(target.name + ".part")
        part.write_bytes(data)
        part.rename(target)
    return sitk.ReadImage(str(target))


if sys.argv[1] == "--pool":
    for patient in patients():
        (Path(sys.argv[2]) / patient).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for case in sys.argv[3:] or info["cases"] + info["development"]:
    assert case not in TAKEN, case
    files = {Path(e["path"]).stem: e for e in listing(f"{TRAINING}/{case}/image")}
    mr, ct = (fetch(raw, files[k]["path"], files[k]["lfs"]["oid"]) for k in ("mr", "ct"))
    assert mr.GetSize() == ct.GetSize() and mr.GetSpacing() == ct.GetSpacing() and mr.GetOrigin() == ct.GetOrigin(), case
    assert mr.GetDirection() == ct.GetDirection() == tuple(np.eye(3).ravel()), case
    a, b = sitk.GetArrayViewFromImage(mr), sitk.GetArrayViewFromImage(ct)
    assert a.min() == 0 and b.min() == -1024, case
    mask = sitk.BinaryFillhole(sitk.GetImageFromArray(((a > 0) | (b > -1024)).astype(np.uint8)))
    mask.CopyInformation(ct)
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    for item, file in ((mr, "mr"), (ct, "ct"), (mask, "mask")):
        sitk.WriteImage(item, str(folder / f"{file}.nii.gz"), True)
    inside = sitk.GetArrayViewFromImage(mask) > 0
    print(case, ct.GetSize(), ct.GetSpacing(), f"mask {inside.sum() * np.prod(ct.GetSpacing()) / 1e6:.1f} L,",
          f"ct median {np.median(b[inside]):.0f} HU, mr p99 {np.percentile(a[inside], 99):.0f}", flush=True)
