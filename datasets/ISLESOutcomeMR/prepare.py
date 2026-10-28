"""ISLES 2017 training set (ISLES 2016's extended), final infarct from acute MR: one folder a patient, read by HTTP
ranges out of ISLES2017_Training.zip of Zenodo record 17736412 (no account), checked against the record's size and
MD5 pinned (zipfile checks each member's CRC).

    python prepare.py --pool OUT              one empty folder a training case (training_1 ... training_48, 43 of them)
    python prepare.py RAW OUT [CASE ...]      the cases (by default the descriptor's test and development cases)

RAW keeps the members read. In each case folder:
- image.nii.gz: the acute maps as one image of six channels, in this order: ADC, Tmax, rCBF, rCBV, MTT, TTP
  (VSD or SMIR.Brain.XX.O.MR_<map>.*.nii), 32-bit floats on the ADC's grid, to which the provider registered the perfusion
  maps; the raw 4D perfusion series is left out;
- labels.nii.gz: the final infarct (VSD or SMIR.Brain.XX.O.OT.*.nii), 1 inside.
Needs SimpleITK, numpy and requests.
"""
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session, open_zip

RECORD = "https://zenodo.org/api/records/17736412"
ARCHIVE = ("ISLES2017_Training.zip", 813978491, "md5:0e2cb05f9408ddafef68d58a4946e82b")
MAPS = ["ADC", "Tmax", "rCBF", "rCBV", "MTT", "TTP"]
HERE = Path(__file__).resolve().parent


def archive():
    files = {f["key"]: f for f in _session().get(RECORD, timeout=300).json()["files"]}
    f = files[ARCHIVE[0]]
    if (f["size"], f["checksum"]) != ARCHIVE[1:]:
        raise SystemExit(f"{ARCHIVE[0]}: not the file pinned")
    return open_zip(f["links"]["self"])


def members(zipped) -> dict:
    """case -> {map or OT: member}."""
    out = {}
    for name in zipped.namelist():
        parts = name.split("/")
        if len(parts) == 3 and parts[0].startswith("training_") and parts[2].endswith(".nii"):
            kind = parts[1].split(".")[4].removeprefix("MR_")  # VSD.Brain.XX.O.MR_ADC.128020 -> ADC; ...O.OT.128050 -> OT
            out.setdefault(parts[0], {})[kind] = name
    return out


def prepare(raw: Path, out: Path, cases: list[str]) -> None:
    zipped = archive()
    found = members(zipped)
    for case in cases:
        images = {}
        for kind in MAPS + ["OT"]:
            path = raw / case / Path(found[case][kind]).name
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.with_suffix(".part").write_bytes(zipped.read(found[case][kind]))
                path.with_suffix(".part").rename(path)
            images[kind] = sitk.ReadImage(str(path), sitk.sitkFloat32)
        adc = images["ADC"]
        for kind, image in images.items():
            if image.GetSize() != adc.GetSize() or not np.allclose(image.GetOrigin(), adc.GetOrigin(), atol=1e-3) \
                    or not np.allclose(image.GetSpacing(), adc.GetSpacing(), atol=1e-4) or not np.allclose(image.GetDirection(), adc.GetDirection(), atol=1e-4):
                raise SystemExit(f"{case}: {kind} is not on the ADC's grid")
            image.CopyInformation(adc)
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(sitk.Compose([images[k] for k in MAPS]), str(folder / "image.nii.gz"), True)
        labels = sitk.GetArrayFromImage(images["OT"])
        if set(np.unique(labels).tolist()) - {0, 1}:
            raise SystemExit(f"{case}: the lesion map is not 0/1")
        mask = sitk.GetImageFromArray(labels.astype(np.uint8))
        mask.CopyInformation(adc)
        sitk.WriteImage(mask, str(folder / "labels.nii.gz"), True)
        print(case, adc.GetSize(), np.round(adc.GetSpacing(), 2).tolist(), f"{labels.sum() * np.prod(adc.GetSpacing()) / 1000:.1f} mL", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        for case in members(archive()):
            (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    else:
        info = json.loads((HERE / "dataset.json").read_text())
        prepare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or info["cases"] + info["development"])
