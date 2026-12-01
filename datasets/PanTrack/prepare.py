"""PanTrack (Hugging Face mrokuss/PanTrack, revision 5ce8a56, CC BY-NC 4.0): one folder a patient, two consecutive CTs
of the patient's follow-up, the earlier fixed, with the lesions a radiologist linked between them.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The files come as ../PanTrackCT/prepare.py fetches them (that revision, each checked against its SHA-256). The pool is
the 45 patients of the repository's tree, from the names of its images (images/<patient>_<date>_0000.nii.gz). The pair
is the patient's first consecutive pair in tracking.json with a lesion linked one to one (a follow-up centre, and no
other lesion merged into it). A case reads:

- fixed_CT.nii.gz, moving_CT.nii.gz: images/<scan>_0000.nii.gz of the two scans as delivered (hard links);
- fixed_labels.nii.gz, moving_labels.nii.gz: totalseg/<scan>.nii.gz as delivered, the provider's TotalSegmentator maps
  (task total, its 117 labels);
- fixed_lesion.nii.gz, moving_lesion.nii.gz: the linked lesions of labels/<scan>.nii.gz, lesion k holding label k on
  both sides, the others left out;
- fixed_landmarks.csv, moving_landmarks.csv: the centre of each linked lesion, the mean of its voxels' centres, in mm
  (LPS), in the same order on both sides.

Needs SimpleITK, numpy and requests.
"""
import importlib.util
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

HERE = Path(__file__).resolve().parent


def sibling(name: str):
    """A sibling dataset's prepare.py, whose functions are reused."""
    spec = importlib.util.spec_from_file_location(f"{name}_prepare", HERE.parent / name / "prepare.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def linked(entry: dict, lesion: str) -> bool:
    point = entry["fu_point"]
    return isinstance(point, list) and not any(isinstance(v, float) and math.isnan(v) for v in point) and entry.get("merged_lesions") == [int(lesion)]


def main() -> None:
    seg = sibling("PanTrackCT")
    files = seg.tree()
    if sys.argv[1] == "--pool":
        for path in files:
            if match := re.fullmatch(r"images/(PanTrack_\d{3})_\d{8}_0000\.nii\.gz", path):
                (Path(sys.argv[2]) / match[1]).mkdir(parents=True, exist_ok=True)
        return
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    tracking = seg.json_file(raw, "tracking.json", files)
    info = json.loads((HERE / "dataset.json").read_text())
    for case in sys.argv[3:] or info["cases"] + info["development"]:
        pair = next(p for p in tracking[case] if any(linked(e, k) for k, e in p.items()))
        ids = sorted(int(k) for k, e in pair.items() if linked(e, k))
        scans = {"fixed": next(iter(pair.values()))["img_bl"], "moving": next(iter(pair.values()))["img_fu"]}
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        for side, scan in scans.items():
            image_path = seg.fetch(raw, f"images/{scan}_0000.nii.gz", files)
            image = sitk.ReadImage(str(image_path))
            lesions = sitk.ReadImage(str(seg.fetch(raw, f"labels/{scan}.nii.gz", files)))
            organs = sitk.ReadImage(str(seg.fetch(raw, f"totalseg/{scan}.nii.gz", files)))
            for other in (lesions, organs):
                assert other.GetSize() == image.GetSize() and np.allclose(other.GetOrigin(), image.GetOrigin(), atol=0.01) \
                    and np.allclose(other.GetSpacing(), image.GetSpacing(), atol=1e-4), f"{case} {side}: a mask lies off the CT's grid"
            values = sitk.GetArrayFromImage(lesions)
            kept = np.zeros(values.shape, np.uint8)
            centres = []
            for k, lesion in enumerate(ids, 1):
                where = np.argwhere(values == lesion)
                assert len(where), (case, side, lesion)
                kept[values == lesion] = k
                centres.append(image.TransformContinuousIndexToPhysicalPoint(where.mean(0)[::-1].tolist()))
            np.savetxt(folder / f"{side}_landmarks.csv", np.array(centres), fmt="%.17g", delimiter=",")
            mask = sitk.GetImageFromArray(kept)
            mask.CopyInformation(image)
            sitk.WriteImage(mask, str(folder / f"{side}_lesion.nii.gz"), True)
            organs.CopyInformation(image)
            sitk.WriteImage(organs, str(folder / f"{side}_labels.nii.gz"), True)
            target = folder / f"{side}_CT.nii.gz"
            target.unlink(missing_ok=True)
            os.link(image_path, target)
        print(case, scans, f"{len(ids)} linked lesion(s)", flush=True)


if __name__ == "__main__":
    main()
