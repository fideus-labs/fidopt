"""Duke intermediate AMD SD-OCT (Farsiu et al. 2014): one folder a subject, the B-scan through the fovea of its
macular volume, from the authors' public Duke Box folders (no account), each file checked against the size source.json
records as the folders list it and, for the descriptor's cases, the SHA-256 it pins (Box gives no checksum).

    python prepare.py --pool OUT              one empty folder a subject (AMD_1001 ..., Control_1001 ...)
    python prepare.py RAW OUT [CASE ...]      the cases (by default the descriptor's test and development cases)

A subject's file (Farsiu_Ophthalmology_2013_<AMD|Control>_Subject_<n>.mat) holds its Bioptigen volume, images, 512 rows
(depth) by 1000 A-scans by 100 B-scans, 8-bit, and layerMaps, 100 B-scans by 1000 A-scans by 3 boundaries: the inner
limiting membrane, the inner aspect of the retinal pigment epithelium and drusen complex (RPEDC) and the outer aspect of
Bruch's membrane, as row positions counted from 1, given only within 5 mm of the fovea. The B-scan kept is the one with
the most A-scans marked (the first of equals). In each case folder, 1000 by 512 pixels, no physical size:
- image.nii.gz: that B-scan as delivered;
- labels.nii.gz: 1 (retina) from the inner limiting membrane down to the RPEDC's inner aspect, 2 (RPEDC) from there
  down to Bruch's membrane, each boundary rounded to the nearest pixel row, the upper row in the layer below it;
- ignore.nii.gz: the A-scans whose boundaries are not all given, 1 for the whole column.
Needs numpy, scipy (loadmat), SimpleITK and requests.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session

FOLDERS = {"AMD": "cm7esb9y5oat8an1n7hpusrq05bqygza", "Control": "8jmt4wburj56s8y3ipt5urx65u8jhlqn"}
HERE = Path(__file__).resolve().parent
SOURCE = json.loads((HERE / "source.json").read_text())  # case: [file id, size, sha256 or null]


def fetch(raw: Path, case: str) -> Path:
    group, number = case.split("_")
    path = raw / f"Farsiu_Ophthalmology_2013_{group}_Subject_{number}.mat"
    file_id, size, sha256 = SOURCE[case]
    if not path.exists():
        raw.mkdir(parents=True, exist_ok=True)
        url = f"https://duke.box.com/index.php?rm=box_download_shared_file&shared_name={FOLDERS[group]}&file_id={file_id}"
        with _session().get(url, stream=True, timeout=600) as reply, path.with_suffix(".part").open("wb") as out:
            reply.raise_for_status()
            for chunk in reply.iter_content(1 << 22):
                out.write(chunk)
        path.with_suffix(".part").rename(path)
    data = path.read_bytes()
    if len(data) != size or (sha256 and hashlib.sha256(data).hexdigest() != sha256):
        raise SystemExit(f"{path.name}: not the file pinned")
    return path


def image(array: np.ndarray) -> sitk.Image:
    return sitk.GetImageFromArray(np.ascontiguousarray(array))  # rows (depth) as y, A-scans as x; spacing 1


def prepare(raw: Path, out: Path, cases: list[str]) -> None:
    for case in cases:
        mat = loadmat(fetch(raw, case))
        boundaries = mat["layerMaps"]  # B-scan, A-scan, boundary
        marked = np.isfinite(boundaries).all(axis=2)
        b = int(np.argmax(marked.sum(axis=1)))
        rows = np.arange(mat["images"].shape[0])[:, None] + 1.0  # row positions counted from 1, as the boundaries
        ilm, rpedc, bruch = (np.where(marked[b], np.round(boundaries[b, :, k]), np.nan) for k in range(3))
        labels = np.zeros(mat["images"].shape[:2], np.uint8)
        labels[(rows >= ilm) & (rows < rpedc)] = 1
        labels[(rows >= rpedc) & (rows < bruch)] = 2
        ignore = np.broadcast_to(~marked[b], labels.shape).astype(np.uint8)
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(image(mat["images"][:, :, b]), str(folder / "image.nii.gz"), True)
        sitk.WriteImage(image(labels), str(folder / "labels.nii.gz"), True)
        sitk.WriteImage(image(ignore), str(folder / "ignore.nii.gz"), True)
        print(case, "B-scan", b + 1, "A-scans marked", int(marked[b].sum()), "age", int(mat["Age"][0, 0]), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        for case in SOURCE:
            (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    else:
        info = json.loads((HERE / "dataset.json").read_text())
        prepare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or info["cases"] + info["development"])
