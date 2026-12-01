"""LUNA25: one folder a participant scanned at two NLST screening rounds with nodules annotated on both scans, from the
challenge's public training and development set (images zenodo.org/records/14223624, annotations
zenodo.org/records/14673658).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases
    python prepare.py --labels OUT [CASE ...]   then the labels and the lung masks

The annotation file, LUNA25_Public_Training_Development_Data.csv of the annotations record (version 1.0.0, 860,931
bytes), is downloaded to RAW (for --pool, to a temporary folder) and checked against its MD5. It has one row a nodule
and a scan: the participant (PatientID), the scan (SeriesInstanceUID, the file luna25_images/<uid>.mha of the image
archive), its study date, the nodule's position in mm in the scan's world frame (CoordX, CoordY, CoordZ) and a
LesionID, the same for one nodule on every scan of the participant. A case is one participant: of their scans, the two
that share the most annotated nodules (the earlier two on a tie), named <PatientID>_<year>_<year>; the earlier scan is
the fixed image. Its landmarks are the positions of the nodules annotated on both scans, one row a nodule, its LesionID
first.

The pool is the pairs that share at least MIN_SHARED nodules (dataset.json says why), minus the participants whose
scans the corpus already holds: the ten NLST participants of Lung250M's pairs 114 to 123, which are also L2R_NLST's
validation pairs (their NLST patient IDs are in Lung250M-4B's data_curation/nlst_test_nbia.csv on GitHub). Three of them
are in LUNA25 (212587, 216160, 216422); none shares three nodules, so the pool loses none to them.

The image archive is one zip cut into 46 parts of 4.7 GB (luna25_images.zip.001 to .046). Only the members needed are
read, over HTTP range requests to Zenodo; nothing of it is written to RAW. The .mha files are written as they are;
nothing is changed. This step needs requests.

The third line runs TotalSegmentator's KonfAI app (../segment.py, at its CHAINED_REVISION) on both scans of each case:
the five lung lobes (task total, its labels 10 to 14) and the airways (task lung_vessels, its airway lumen and wall),
written over the lobes as 16, total's trachea label, into fixed_labels.nii.gz and moving_labels.nii.gz; the five lobes
are also each scan's lung mask (fixed_lungmask.nii.gz, moving_lungmask.nii.gz). Both tasks are open, their weights
Apache-2.0. The files are on each scan's own grid. Task lung_vessels crops the scan to the lobes another task finds, so
this step needs the KonfAI release after 1.8.8. Needs SimpleITK, numpy and konfai-apps.
"""
import bisect
import csv
import io
import itertools
import json
import shutil
import sys
import tempfile
import time
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import download_file

RECORD = "https://zenodo.org/api/records/14223624"
TABLE = "LUNA25_Public_Training_Development_Data.csv"
TABLE_URL = f"https://zenodo.org/api/records/14673658/files/{TABLE}/content"
TABLE_MD5 = "1349fcd9fdd120a990f43a2301f1609b"
MIN_SHARED = 3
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
    """The parts of the image archive on Zenodo read end to end as one file."""

    def __init__(self):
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
    import numpy as np
    import SimpleITK as sitk
    from segment import CHAINED_REVISION, segment

    def write(array: np.ndarray, image: sitk.Image, path: Path) -> None:
        written = sitk.GetImageFromArray(array)
        written.CopyInformation(image)
        sitk.WriteImage(written, str(path), True)

    for name, side in itertools.product(names, ("fixed", "moving")):
        folder = out / name
        if (folder / f"{side}_labels.nii.gz").exists():
            continue
        total, vessels = (segment(folder / f"{side}_CT.mha", task, revision=CHAINED_REVISION)
                          for task in ("total", "lung_vessels"))  # each on the scan's grid
        lobes, airways = sitk.GetArrayFromImage(total), sitk.GetArrayFromImage(vessels)
        lungs = (lobes >= 10) & (lobes <= 14)
        labelled = np.where(lungs, lobes, 0).astype(np.uint16)
        labelled[(airways == 1) | (airways == 2)] = 16
        write(labelled, total, folder / f"{side}_labels.nii.gz")
        write(lungs.astype(np.uint8), total, folder / f"{side}_lungmask.nii.gz")
        print(name, side, {int(k): int(n) for k, n in zip(*np.unique(labelled, return_counts=True)) if k}, flush=True)


def main() -> None:
    if sys.argv[1] == "--pool":
        with tempfile.TemporaryDirectory() as raw:
            cases = pairs(download_file(Path(raw) / TABLE, TABLE_URL, TABLE_MD5))
        pool = [c for c, v in cases.items() if v[0] >= MIN_SHARED and int(c.split("_")[0]) not in IN_CORPUS]
        for name in pool:
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
        print(len(pool), "pairs share at least", MIN_SHARED, "nodules")
        return
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    cases = pairs(download_file(raw / TABLE, TABLE_URL, TABLE_MD5))
    info = json.loads((Path(__file__).parent / "dataset.json").read_text())
    archive = zipfile.ZipFile(Parts())
    for name in sys.argv[3:] or info["cases"] + info["development"]:
        _, fixed, moving, fixed_rows, moving_rows = cases[name]
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        for side, uid, rows in (("fixed", fixed, fixed_rows), ("moving", moving, moving_rows)):
            target = folder / f"{side}_CT.mha"
            if not target.exists():  # zipfile checks the member's CRC-32 as it reads its end
                with archive.open(f"luna25_images/{uid}.mha") as source, open(folder / f"{side}_CT.part", "wb") as part:
                    shutil.copyfileobj(source, part, 1 << 24)
                (folder / f"{side}_CT.part").rename(target)
            (folder / f"{side}_landmarks.csv").write_text("lesion,x,y,z\n" + "\n".join(rows) + "\n")
        print(name, len(fixed_rows), "nodules", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--labels":
        info = json.loads((Path(__file__).parent / "dataset.json").read_text())
        labels(Path(sys.argv[2]), sys.argv[3:] or info["cases"] + info["development"])
    else:
        main()
