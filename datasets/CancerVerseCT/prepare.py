"""CancerVerse 3.5.1 (Hugging Face BodyMaps/CancerVerse, revision c15802c, CC BY-NC-ND 4.0): one folder a patient, a CT
of the abdomen, pelvis or chest and the tumours of 13 organs drawn on it.

    python prepare.py --pool OUT          one empty folder a patient with a tumour drawn, for fidopt draw
    python prepare.py RAW OUT [CASE ...]  the cases named, by default the descriptor's test and development cases

The CTs come from the repository at that revision without an account (CancerVerse/<id>/ct.nii.gz), each checked
against the SHA-256 the Hub gives for it; the tumours from CancerVerse_Label.tar.gz (cs.jhu.edu, 0.55 GB, checked
against its size and ETag), read in one pass, 13 masks a scan (<organ>_lesion.nii.gz, 1 inside). The metadata table
(CancerVerse_dataset_metadata.csv, SHA-256 pinned) gives each scan its patient and date.

The pool is one scan a patient: among a patient's scans with a tumour drawn, the earliest by exam_date (then by id).
Whether a scan holds a tumour is read, for the pool, from the size of its masks in the archive's listing: the 13 masks
of a scan share a grid, so the empty ones compress to one size and a mask of another size holds voxels; prepare.py then
checks it on the voxels. A case reads:

- image.nii.gz: ct.nii.gz as delivered (a hard link): Hounsfield units clipped by the provider to -1000..1000, stored
  as 16-bit integers with a scale;
- labels.nii.gz: the 13 masks in one map (TUMOURS below, in that order), a later mask's label kept where two overlap.

Needs SimpleITK, numpy and requests. Built locally and never shared: the licence allows no derivatives.
"""
import csv
import hashlib
import io
import json
import os
import re
import sys
import tarfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session

HERE = Path(__file__).resolve().parent
REVISION = "c15802c28cb31b71dee2e680319d522b3bc4cbbf"
HUB = "https://huggingface.co/datasets/BodyMaps/CancerVerse/resolve/" + REVISION + "/"
METADATA = ("CancerVerse_dataset_metadata.csv", "3e58b8a1b8cb3b9664d446ef4d7ca393c51495af5073119c25596b2d4bb903d8")
LABELS = ("https://www.cs.jhu.edu/~zongwei/dataset/CancerVerse_Label.tar.gz", '"20da1749-65cade35949e7"', 551163721)
TUMOURS = {"liver_lesion": "liver_tumour", "pancreatic_lesion": "pancreatic_tumour", "kidney_lesion": "kidney_tumour",
           "stomach_lesion": "stomach_tumour", "adrenal_gland_lesion": "adrenal_tumour", "colon_lesion": "colon_tumour",
           "bladder_lesion": "bladder_tumour", "prostate_lesion": "prostate_tumour", "esophagus_lesion": "esophagus_tumour",
           "spleen_lesion": "spleen_tumour", "uterus_lesion": "uterus_tumour", "duodenum_lesion": "duodenum_tumour",
           "gallbladder_lesion": "gallbladder_tumour"}


def metadata() -> list[dict]:
    data = _session().get(HUB + METADATA[0], timeout=600).content
    assert hashlib.sha256(data).hexdigest() == METADATA[1], "the metadata changed"
    return list(csv.DictReader(io.StringIO(data.decode())))


def archive(raw: Path) -> Path:
    """RAW/CancerVerse_Label.tar.gz, downloaded once, checked against its size and ETag."""
    path = raw / "CancerVerse_Label.tar.gz"
    if not path.exists():
        raw.mkdir(parents=True, exist_ok=True)
        with _session().get(LABELS[0], stream=True, timeout=600) as reply, open(path.with_suffix(".part"), "wb") as out:
            reply.raise_for_status()
            assert reply.headers.get("ETag") == LABELS[1], reply.headers.get("ETag")
            for chunk in reply.iter_content(1 << 22):
                out.write(chunk)
        path.with_suffix(".part").replace(path)
    assert path.stat().st_size == LABELS[2], "the label archive changed"
    return path


def drawn(path: Path) -> set[str]:
    """The scans with at least one mask of another size than the scan's empty ones (one pass over the listing)."""
    sizes = {}
    with tarfile.open(path, "r|gz") as tar:
        for member in tar:
            if member.name.endswith("_lesion.nii.gz"):
                sizes.setdefault(member.name.split("/")[-3], []).append(member.size)
    return {scan for scan, s in sizes.items() if len(set(s)) > 1}


def pool(rows: list[dict], scans: set[str]) -> dict[str, str]:
    """patient -> the scan taken: the earliest with a tumour drawn."""
    date = lambda r: (r["exam_date"][6:] + r["exam_date"][:2] + r["exam_date"][3:5]) if r["exam_date"] else "9"
    chosen = {}
    for r in sorted((r for r in rows if r["CancerVerse ID"] in scans), key=lambda r: (date(r), r["CancerVerse ID"])):
        chosen.setdefault(r["Patient ID"], r["CancerVerse ID"])
    return chosen


def main() -> None:
    if sys.argv[1] == "--pool":
        import tempfile
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as work:
            for scan in pool(metadata(), drawn(archive(Path(work)))).values():
                (Path(sys.argv[2]) / scan).mkdir(parents=True, exist_ok=True)
        return
    info = json.loads((HERE / "dataset.json").read_text())
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    cases = sys.argv[3:] or info["cases"] + info["development"]
    wanted = {case: {} for case in cases}
    with tarfile.open(archive(raw), "r|gz") as tar:  # the cases' masks, in one pass
        for member in tar:
            parts = member.name.split("/")
            if member.name.endswith("_lesion.nii.gz") and parts[-3] in wanted:
                path = raw / parts[-3] / parts[-1]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(tar.extractfile(member).read())
                wanted[parts[-3]][parts[-1][:-7]] = path
    for case in cases:
        assert set(wanted[case]) == set(TUMOURS), (case, sorted(wanted[case]))
        ct_path = raw / case / "ct.nii.gz"
        if not ct_path.exists():
            with _session().get(HUB + f"CancerVerse/{case}/ct.nii.gz", stream=True, timeout=600) as reply, open(ct_path.with_suffix(".part"), "wb") as stream:
                reply.raise_for_status()
                first = reply.history[0] if reply.history else reply  # the Hub's answer before the redirect to its storage
                expected, digest = first.headers.get("X-Linked-Etag", "").strip('"'), hashlib.sha256()
                for chunk in reply.iter_content(1 << 22):
                    stream.write(chunk)
                    digest.update(chunk)
            assert re.fullmatch(r"[0-9a-f]{64}", expected) and digest.hexdigest() == expected, (case, "not the file the revision holds")
            ct_path.with_suffix(".part").replace(ct_path)
        ct = sitk.ReadImage(str(ct_path))
        labels = np.zeros(ct.GetSize()[::-1], np.uint8)
        for value, mask_name in enumerate(TUMOURS, 1):
            mask = sitk.ReadImage(str(wanted[case][mask_name]))
            assert mask.GetSize() == ct.GetSize() and np.allclose(mask.GetOrigin(), ct.GetOrigin(), atol=0.01) \
                and np.allclose(mask.GetSpacing(), ct.GetSpacing(), atol=1e-4), (case, mask_name, "off the CT's grid")
            labels[sitk.GetArrayFromImage(mask) > 0] = value
        assert labels.any(), (case, "no tumour drawn")
        image = sitk.GetImageFromArray(labels)
        image.CopyInformation(ct)
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(image, str(folder / "labels.nii.gz"), True)
        (folder / "image.nii.gz").unlink(missing_ok=True)
        os.link(ct_path, folder / "image.nii.gz")
        voxel = np.prod(ct.GetSpacing()) / 1000
        print(case, ct.GetSize(), np.round(ct.GetSpacing(), 3).tolist(), {TUMOURS[n]: round(float((labels == v).sum() * voxel), 1)
              for v, n in enumerate(TUMOURS, 1) if (labels == v).any()}, flush=True)


if __name__ == "__main__":
    main()
