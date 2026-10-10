"""LUNA25: one folder a participant scanned at two NLST screening rounds with nodules annotated on both scans, from the
challenge's public training and development set (images zenodo.org/records/14223624, annotations
zenodo.org/records/14673658).

    python prepare.py LUNA25_Public_Training_Development_Data.csv OUT --pool        one empty folder a pair, for regbench draw
    python prepare.py LUNA25_Public_Training_Development_Data.csv OUT [CASE ...]    the pairs named, or the descriptor's
    TOTALSEG/venv/bin/python prepare.py --labels OUT CASE ...                       then the labels and the lung masks

The annotation file has one row a nodule and a scan: the participant (PatientID), the scan (SeriesInstanceUID, the file
luna25_images/<uid>.mha of the image archive), its study date, the nodule's position in mm in the scan's
world frame (CoordX, CoordY, CoordZ) and a LesionID, the same for one nodule on every scan of the participant. A case is
one participant: of their scans, the two that share the most annotated nodules (the earlier two on a tie), named
<PatientID>_<year>_<year>; the earlier scan is the fixed image. Its landmarks are the positions of the nodules
annotated on both scans, one row a nodule, its LesionID first.

The pool is the pairs that share at least MIN_SHARED nodules (dataset.json says why), minus the participants whose
scans the corpus already holds: the ten NLST participants of Lung250M's pairs 114 to 123, which are also L2R_NLST's
validation pairs (their NLST patient IDs are in Lung250M-4B's data_curation/nlst_test_nbia.csv on GitHub). Three of them
are in LUNA25 (212587, 216160, 216422); none shares three nodules, so the pool loses none to them.

The image archive is one zip cut into 46 parts of 4.7 GB (luna25_images.zip.001 to .046). Only the members needed are
read, over HTTP range requests to Zenodo, or from a folder that holds the parts (--parts DIR). The .mha files are
written as they are; nothing is changed. This step needs the Python standard library only.

The second step runs TotalSegmentator (datasets/segment_setup.sh, on the GPU) on both scans of each case: the five lung
lobes (task total, its labels 10 to 14) and the airways (task lung_vessels, its airway lumen and wall), written over
the lobes as 16, total's trachea label, into fixed_labels.nii.gz and moving_labels.nii.gz; the five lobes are also each
scan's lung mask (fixed_lungmask.nii.gz, moving_lungmask.nii.gz). Both tasks are open, their weights Apache-2.0. The
files are on each scan's own grid; TotalSegmentator reads NIfTI, so the .mha goes through a temporary copy. Needs
SimpleITK and numpy (the TotalSegmentator environment has them).
"""
import argparse
import bisect
import csv
import io
import itertools
import json
import shutil
import sys
import time
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

RECORD = "https://zenodo.org/api/records/14223624"
MIN_SHARED = 3
LOBES = ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"]
IN_CORPUS = {100108, 100124, 212202, 212587, 213510, 214907, 216160, 216422, 216978, 218307}


def pairs(table: Path) -> dict:
    """{case: (shared nodules, fixed uid, moving uid, rows lesion,x,y,z of the fixed scan, of the moving scan)}."""
    nodules, uids = defaultdict(dict), {}
    with open(table, newline="") as stream:
        for row in csv.DictReader(stream):
            nodules[row["PatientID"], row["StudyDate"]][int(row["LesionID"])] = (row["CoordX"], row["CoordY"], row["CoordZ"])
            uids[row["PatientID"], row["StudyDate"]] = row["SeriesInstanceUID"]
    dates = defaultdict(list)
    for pid, date in sorted(nodules):
        dates[pid].append(date)
    out = {}
    for pid, scans in dates.items():
        a, b = min(itertools.combinations(scans, 2), default=(scans[0], scans[0]),
                   key=lambda p: -len(nodules[pid, p[0]].keys() & nodules[pid, p[1]].keys()))
        shared = sorted(nodules[pid, a].keys() & nodules[pid, b].keys()) if a != b else []
        rows = [[f"{k},{','.join(nodules[pid, date][k])}" for k in shared] for date in (a, b)]
        out[f"{pid}_{a[:4]}_{b[:4]}"] = (len(shared), uids[pid, a], uids[pid, b], *rows)
    return out


class Parts(io.RawIOBase):
    """The parts of the image archive read end to end as one file."""

    def __init__(self, folder: Path | None):
        if folder:
            self.parts = [(p, p.stat().st_size) for p in sorted(folder.glob("luna25_images.zip.*"))]
        else:
            with urllib.request.urlopen(RECORD, timeout=120) as response:
                files = json.load(response)["files"]
            self.parts = sorted((f["links"]["self"], f["size"]) for f in files if f["key"].startswith("luna25_images.zip."))
        self.starts = list(itertools.accumulate((size for _, size in self.parts), initial=0))
        self.size, self.pos = self.starts.pop(), 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        return self.pos

    def _chunk(self, source, offset: int, n: int) -> bytes:
        if isinstance(source, Path):
            with open(source, "rb") as stream:
                stream.seek(offset)
                return stream.read(n)
        for attempt in range(6):
            try:
                request = urllib.request.Request(source, headers={"Range": f"bytes={offset}-{offset + n - 1}"})
                with urllib.request.urlopen(request, timeout=600) as response:
                    data = response.read()
                if response.status == 206 and len(data) == n:
                    return data
            except OSError as error:
                print("retrying:", error, flush=True)
            time.sleep(15 * (attempt + 1))
        raise OSError(f"{source}: bytes {offset} to {offset + n - 1} not received")

    def read(self, n=-1):
        n = self.size - self.pos if n is None or n < 0 else min(n, self.size - self.pos)
        out = []
        while n > 0:
            part = bisect.bisect_right(self.starts, self.pos) - 1
            source, size = self.parts[part]
            k = min(n, self.starts[part] + size - self.pos)
            out.append(self._chunk(source, self.pos - self.starts[part], k))
            self.pos, n = self.pos + k, n - k
        return b"".join(out)


def labels(out: Path, names: list[str]) -> None:
    import tempfile

    import numpy as np
    import SimpleITK as sitk
    from totalsegmentator.python_api import totalsegmentator

    def on_grid(path: str, image: sitk.Image) -> np.ndarray:
        labels = sitk.ReadImage(path)
        if labels.GetSize() == image.GetSize():  # the same grid, its header written with fewer digits
            labels.CopyInformation(image)
        else:
            labels = sitk.Resample(labels, image, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
        return sitk.GetArrayFromImage(labels)

    def write(array: np.ndarray, image: sitk.Image, path: Path) -> None:
        written = sitk.GetImageFromArray(array)
        written.CopyInformation(image)
        sitk.WriteImage(written, str(path), True)

    for name, side in itertools.product(names, ("fixed", "moving")):
        folder = out / name
        if (folder / f"{side}_labels.nii.gz").exists():
            continue
        image = sitk.ReadImage(str(folder / f"{side}_CT.mha"))
        with tempfile.TemporaryDirectory() as work:
            sitk.WriteImage(image, f"{work}/ct.nii.gz")
            totalsegmentator(f"{work}/ct.nii.gz", f"{work}/lobes.nii.gz", ml=True, task="total", roi_subset=LOBES, quiet=True)
            totalsegmentator(f"{work}/ct.nii.gz", f"{work}/airways.nii.gz", ml=True, task="lung_vessels", quiet=True)
            lobes, airways = on_grid(f"{work}/lobes.nii.gz", image), on_grid(f"{work}/airways.nii.gz", image)
        lungs = (lobes >= 10) & (lobes <= 14)
        labelled = np.where(lungs, lobes, 0).astype(np.uint16)
        labelled[(airways == 1) | (airways == 2)] = 16
        write(labelled, image, folder / f"{side}_labels.nii.gz")
        write(lungs.astype(np.uint8), image, folder / f"{side}_lungmask.nii.gz")
        print(name, side, {int(k): int(n) for k, n in zip(*np.unique(labelled, return_counts=True)) if k}, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("table", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("cases", nargs="*")
    parser.add_argument("--pool", action="store_true")
    parser.add_argument("--parts", type=Path)
    args = parser.parse_args()
    cases = pairs(args.table)
    if args.pool:
        pool = [c for c, v in cases.items() if v[0] >= MIN_SHARED and int(c.split("_")[0]) not in IN_CORPUS]
        for name in pool:
            (args.out / name).mkdir(parents=True, exist_ok=True)
        print(len(pool), "pairs share at least", MIN_SHARED, "nodules")
        return
    info = json.loads((Path(__file__).parent / "dataset.json").read_text())
    archive = zipfile.ZipFile(Parts(args.parts))
    for name in args.cases or info["development"] + info["cases"]:
        _, fixed, moving, fixed_rows, moving_rows = cases[name]
        folder = args.out / name
        folder.mkdir(parents=True, exist_ok=True)
        for side, uid, rows in (("fixed", fixed, fixed_rows), ("moving", moving, moving_rows)):
            target = folder / f"{side}_CT.mha"
            if not target.exists():  # zipfile checks the member's CRC-32 as it reads its end
                with archive.open(f"luna25_images/{uid}.mha") as source, open(folder / f"{side}_CT.part", "wb") as part:
                    shutil.copyfileobj(source, part, 1 << 24)
                (folder / f"{side}_CT.part").rename(target)
            (folder / f"{side}_landmarks.csv").write_text("lesion,x,y,z\n" + "\n".join(rows) + "\n")
        print(name, len(fixed_rows), "nodules", flush=True)


if __name__ == "__main__":  # TotalSegmentator starts worker processes, which import this file again
    if sys.argv[1] == "--labels":
        labels(Path(sys.argv[2]), sys.argv[3:])
    else:
        main()
