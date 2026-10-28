"""PanTrack (Hugging Face mrokuss/PanTrack, revision 5ce8a56, CC BY-NC 4.0): one folder a patient, the first CT of the
patient's follow-up and the pancreatic tumour a radiologist segmented on it.

    python prepare.py --pool OUT          one empty folder a patient, for fidopt draw
    python prepare.py RAW OUT [CASE ...]  the cases named, by default the descriptor's test and development cases

The files come from the dataset's repository at that revision, without an account, each checked against the SHA-256 its
tree lists, into RAW/<path>. A patient's scans are listed in patients.json, the first one taken. A case reads:

- image.nii.gz: images/<scan>_0000.nii.gz as delivered (a hard link to the download), portal venous CT in Hounsfield
  units;
- labels.nii.gz: 1 on every lesion of labels/<scan>.nii.gz that organ_annotations.json puts in the pancreas;
- ignore.nii.gz: the other lesions (liver, lymph nodes) and the liver of totalseg/<scan>.nii.gz (TotalSegmentator's
  label 5), where the radiologist drew only the metastases they judged relevant: taken out of the scoring.

labels/ stores each lesion's identifier modulo 256 (8 bits): organ_annotations.json's identifier 307 is the mask's 51.
../PanTrack/prepare.py reuses REVISION, tree(), fetch() and organs(). Needs SimpleITK, numpy and requests.
"""
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session

REVISION = "5ce8a560509564148ffe55ad31ebc3da5a89cbfd"
REPO = "https://huggingface.co/datasets/mrokuss/PanTrack"


def tree() -> dict:
    """path -> SHA-256 (LFS files) or git blob id (small files) at REVISION."""
    reply = _session().get(f"https://huggingface.co/api/datasets/mrokuss/PanTrack/tree/{REVISION}?recursive=true", timeout=300)
    reply.raise_for_status()
    return {x["path"]: x.get("lfs", {}).get("oid") or x["oid"] for x in reply.json() if x["type"] == "file"}


def fetch(raw: Path, path: str, files: dict) -> Path:
    """RAW/<path>, downloaded once at REVISION; an LFS file is checked against its SHA-256."""
    out = raw / path
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        part, digest = out.with_name(out.name + ".part"), hashlib.sha256()
        with _session().get(f"{REPO}/resolve/{REVISION}/{path}", stream=True, timeout=600) as reply, part.open("wb") as stream:
            reply.raise_for_status()
            for chunk in reply.iter_content(1 << 22):
                stream.write(chunk)
                digest.update(chunk)
        if len(files[path]) == 64 and digest.hexdigest() != files[path]:
            part.unlink()
            raise OSError(f"{path}: not the file pinned")
        part.replace(out)
    return out


def json_file(raw: Path, name: str, files: dict):
    return json.loads(fetch(raw, name, files).read_text())


def organs(raw: Path, files: dict, scan: str) -> dict[int, str]:
    """The organ of each lesion of a scan's mask, by the mask's value (the identifier modulo 256)."""
    found = {int(k) % 256: v["organ"] for k, v in json_file(raw, "organ_annotations.json", files).get(scan, {}).items()}
    assert len(found) == len(json_file(raw, "organ_annotations.json", files).get(scan, {})), (scan, "two lesions share a value")
    return found


def main() -> None:
    files = tree()
    if sys.argv[1] == "--pool":
        with tempfile.TemporaryDirectory() as work:
            for case in json_file(Path(work), "patients.json", files):
                (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
        return
    raw = Path(sys.argv[1])
    patients = json_file(raw, "patients.json", files)
    assert len(patients) == 45, "the dataset changed"
    info = json.loads((Path(__file__).parent / "dataset.json").read_text())
    out = Path(sys.argv[2])
    for case in sys.argv[3:] or info["cases"] + info["development"]:
        scan = patients[case][0]
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        image_path = fetch(raw, f"images/{scan}_0000.nii.gz", files)
        image = sitk.ReadImage(str(image_path))
        lesions = sitk.ReadImage(str(fetch(raw, f"labels/{scan}.nii.gz", files)))
        organs_ = sitk.ReadImage(str(fetch(raw, f"totalseg/{scan}.nii.gz", files)))
        for other in (lesions, organs_):
            assert other.GetSize() == image.GetSize() and np.allclose(other.GetOrigin(), image.GetOrigin(), atol=0.01) \
                and np.allclose(other.GetSpacing(), image.GetSpacing(), atol=1e-4), f"{case}: a mask lies off the CT's grid"
        values, organ = sitk.GetArrayFromImage(lesions), organs(raw, files, scan)
        assert set(np.unique(values)) - {0} == set(organ), (case, np.unique(values), organ)
        pancreas = np.isin(values, [v for v, o in organ.items() if o == "pancreas"])
        ignore = ((values > 0) & ~pancreas) | (sitk.GetArrayFromImage(organs_) == 5)
        assert pancreas.any(), case
        for array, name in ((pancreas, "labels"), (ignore & ~pancreas, "ignore")):
            mask = sitk.GetImageFromArray(array.astype(np.uint8))
            mask.CopyInformation(image)
            sitk.WriteImage(mask, str(folder / f"{name}.nii.gz"), True)
        target = folder / "image.nii.gz"
        target.unlink(missing_ok=True)
        os.link(image_path, target)
        voxel = np.prod(image.GetSpacing()) / 1000
        print(case, scan, image.GetSize(), np.round(image.GetSpacing(), 3).tolist(), f"pancreatic tumour {pancreas.sum() * voxel:.1f} mL,",
              f"other lesions {((values > 0) & ~pancreas).sum() * voxel:.1f} mL", flush=True)


if __name__ == "__main__":
    main()
