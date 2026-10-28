"""TotalSegmentator's training set for its task hip_implant (Dataset260_hip_implant.zip of zenodo.org/records/20272031,
CC BY 4.0): one folder a CT, its hip implant the truth.

    python prepare.py --pool OUT                  one empty folder a case of the pool, for fidopt draw
    python prepare.py SOURCE OUT [CASE ...]       the cases named, by default the descriptor's test and development cases

SOURCE is the archive (9.0 GB) or its URL (DEPOSIT below), from which only the members of the cases named are read by
HTTP range requests: a CT (70 to 226 MB) and its label map (under 0.1 MB). Uses SimpleITK, and requests for a URL.

The deposit holds 71 CTs, each with one label map, 1 implant (its dataset.json). The pool is the 70 whose map is not
empty (RO8vqzeBW3UBpF6j's is); --pool reads every label map (3 MB in all) to find them.

For each case, the deposit's files as delivered, byte for byte:
- image.nii.gz: the CT at its own spacing, 32-bit integers, Hounsfield units;
- labels.nii.gz: 1 in the implant, 0 elsewhere, on the CT's grid. A case stops when its label map is not on its CT's
  grid.
"""
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

DEPOSIT = "https://zenodo.org/api/records/20272031/files/Dataset260_hip_implant.zip/content"


def pool(archive) -> list[str]:
    out, scratch = [], Path(sys.argv[2]) / ".labels.nii.gz"
    for member in sorted(n for n in archive.namelist() if n.startswith("labelsTr/") and n.endswith(".nii.gz")):
        scratch.write_bytes(archive.read(member))
        labels = sitk.ReadImage(str(scratch))  # held while its array is read
        if sitk.GetArrayViewFromImage(labels).any():
            out.append(Path(member).name[:-len(".nii.gz")])
    scratch.unlink()
    return out


def same_grid(a: sitk.Image, b: sitk.Image) -> bool:
    return a.GetSize() == b.GetSize() and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=1e-3) and \
        np.allclose(a.GetSpacing(), b.GetSpacing(), atol=1e-4) and np.allclose(a.GetDirection(), b.GetDirection(), atol=1e-4)


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        Path(sys.argv[2]).mkdir(parents=True, exist_ok=True)
        for case in pool(open_zip(DEPOSIT)):
            (Path(sys.argv[2]) / case).mkdir(exist_ok=True)
    else:
        info = json.loads((Path(__file__).parent / "dataset.json").read_text())
        archive = open_zip(sys.argv[1])
        for case in sys.argv[3:] or info["cases"] + info["development"]:
            folder = Path(sys.argv[2]) / case
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "image.nii.gz").write_bytes(archive.read(f"imagesTr/{case}_0000.nii.gz"))
            (folder / "labels.nii.gz").write_bytes(archive.read(f"labelsTr/{case}.nii.gz"))
            ct, labels = sitk.ReadImage(str(folder / "image.nii.gz")), sitk.ReadImage(str(folder / "labels.nii.gz"))
            if not same_grid(ct, labels):
                raise SystemExit(f"{case}: the label map is not on the CT's grid")
            implant = sitk.GetArrayViewFromImage(labels) > 0
            print(case, ct.GetSize(), np.round(ct.GetSpacing(), 3).tolist(), sitk.GetPixelIDValueAsString(ct.GetPixelID()),
                  f"implant {implant.sum() * np.prod(ct.GetSpacing()) / 1000:.1f} mL", flush=True)
