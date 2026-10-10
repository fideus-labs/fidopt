"""Longitudinal-CT: one folder a patient, from the dataset's archive (Longitudinal_CT_v3.zip, version 3 of the FDAT
record, https://doi.org/10.57754/FDAT.qe950-g4h94).

    python prepare.py ARCHIVE OUT [PATIENT ...]
    TOTALSEG/venv/bin/python prepare.py --labels OUT PATIENT ...      then the organs on both images

ARCHIVE is the downloaded zip (51 GB) or its address on the record,
https://fdat.uni-tuebingen.de/api/records/qe950-g4h94/files/Longitudinal_CT_v3.zip/content: the zip stores the images
uncompressed, so it is then read by ranges and only the patients asked are downloaded (about 130 MB each). The
patients are by default the 30 of the provider's test split (data_split.json) and the three development patients.

The baseline is the fixed image, the follow-up the moving one: the first acquisition volume of each (_img_00). A
second or third volume (another body region, such as a dedicated head and neck scan, in about one study in ten) is left
out, with its lesions. The images are copied as they are, and so are the lesion masks of those volumes (_mask_00 in
inputsTr/ for the baseline, targetsTr/ for the follow-up): one label a lesion, the CSV's lesion_id, so that a lesion
linked between the two times holds the same label in both (fixed_lesion.nii.gz, moving_lesion.nii.gz, the other label
set "lesion", shown and never ranked).

The landmarks are the lesion centres of gravity the patient's CSV gives at both times (cog_bl, cog_fu), for the lesions
the readers matched one to one on those two volumes (topology_class UNCHANGED, linking_unclear not True), one row a
lesion: its lesion_id, then the centre along the image's index axes as the CSV writes it, counted from the corner of
the first voxel (on the masks, cog is the centroid of the lesion's voxels plus 0.5, hence first_index 0.5 in the
descriptor). The CSV's other centres (cog_propagated, cog_backpropagated) were carried from one image to the other by a
registration and are not used; nor are the follow-up JSON files, which hold the propagated centre wherever there is
one. A patient with no lesion matched at both times gets no landmark file and keeps its labels.

The labels are TotalSegmentator's (task total, as datasets/segment.py runs it) on each image, in overlapping parts along
the body: a whole-body scan holds up to 116 million voxels at TotalSegmentator's 1.5 mm (31fefc0e57), and a part of 20
million is what 10 GB of memory holds. The parts overlap by 30 mm, the margin of TotalSegmentator's own split
(force_split, in three parts), and each slice takes its labels from the part it is central in.

It uses requests to read the record, and SimpleITK and TotalSegmentator (datasets/segment_setup.sh) for the labels.
"""
import csv
import io
import json
import math
import shutil
import sys
import time
import zipfile
from pathlib import Path

import requests

DEVELOPMENT = ["0f49c89d1e", "1534b76d32", "2618045a3a"]
PART = 20e6  # voxels at 1.5 mm in a part of an image, margins included


class Remote(io.RawIOBase):
    """The zip on the record, read by ranges. The record answers with a storage link valid 60 s, and allows 500
    requests a while: the link is asked again every 45 s."""

    def __init__(self, url: str):
        self.url, self.position, self.link, self.since = url, 0, "", 0.0
        first = requests.get(self._link(), headers={"Range": "bytes=0-0"}, timeout=60)
        self.size = int(first.headers["Content-Range"].split("/")[1])

    def _link(self) -> str:
        if time.time() - self.since > 45:
            answer = requests.get(self.url, allow_redirects=False, timeout=60)
            answer.raise_for_status()
            self.link, self.since = answer.headers.get("Location", self.url), time.time()
        return self.link

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.position

    def seek(self, offset, whence=0):
        self.position = (offset, self.position + offset, self.size + offset)[whence]
        return self.position

    def readinto(self, buffer):
        end = min(self.position + len(buffer), self.size)
        if end <= self.position:
            return 0
        answer = requests.get(self._link(), headers={"Range": f"bytes={self.position}-{end - 1}"}, timeout=600)
        answer.raise_for_status()
        buffer[:len(answer.content)] = answer.content
        self.position += len(answer.content)
        return len(answer.content)


def landmarks(rows: list[dict]) -> tuple[str, str]:
    matched = [r for r in rows if r["topology_class"] == "UNCHANGED" and r.get("linking_unclear") != "True"
               and r["cog_bl"].strip() and r["cog_fu"].strip() and r["img_id_bl"] == r["img_id_fu"] == "0"]
    return tuple("".join(f"{r['lesion_id']} {r[column].strip()}\n" for r in matched) for column in ("cog_bl", "cog_fu"))


def main(source: str, out: Path, patients: list[str]) -> None:
    archive = zipfile.ZipFile(Remote(source) if source.startswith("http") else source)
    patients = patients or json.loads(archive.read("data_split.json"))["test"] + DEVELOPMENT
    for patient in patients:
        folder = out / patient
        folder.mkdir(parents=True, exist_ok=True)
        rows = list(csv.DictReader(io.TextIOWrapper(archive.open(f"inputsTr/{patient}.csv"), encoding="utf-8")))
        for name, text in zip(("fixed_landmarks.txt", "moving_landmarks.txt"), landmarks(rows)):
            if text:
                (folder / name).write_text(text)
        for name, member in (("fixed_CT.nii.gz", f"inputsTr/{patient}_BL_img_00.nii.gz"), ("moving_CT.nii.gz", f"inputsTr/{patient}_FU_img_00.nii.gz"),
                             ("fixed_lesion.nii.gz", f"inputsTr/{patient}_BL_mask_00.nii.gz"), ("moving_lesion.nii.gz", f"targetsTr/{patient}_FU_mask_00.nii.gz")):
            if not (folder / name).exists() or (folder / name).stat().st_size != archive.getinfo(member).file_size:
                with archive.open(member) as stream, open(folder / name, "wb") as target:
                    shutil.copyfileobj(stream, target, 1 << 24)
        print(patient, landmarks(rows)[0].count("\n"), "lesions", flush=True)


def labels(out: Path, patients: list[str]) -> None:
    import tempfile
    import numpy as np
    import SimpleITK as sitk
    from totalsegmentator.python_api import totalsegmentator
    for patient in patients:
        for side in ("fixed", "moving"):
            target = out / patient / f"{side}_labels.nii.gz"
            if target.exists():
                continue
            image = sitk.ReadImage(str(out / patient / f"{side}_CT.nii.gz"))
            (nx, ny, nz), (sx, sy, sz) = image.GetSize(), image.GetSpacing()
            margin = math.ceil(30 / sz)
            core = max(1, int(PART * 1.5 ** 3 / (nx * sx * ny * sy * sz)) - 2 * margin)
            step = math.ceil(nz / math.ceil(nz / core))  # parts of one size
            found = np.zeros((nz, ny, nx), np.uint16)
            for start in range(0, nz, step):
                low, end, high = max(0, start - margin), min(nz, start + step), min(nz, start + step + margin)
                with tempfile.TemporaryDirectory() as work:
                    sitk.WriteImage(image[:, :, low:high], f"{work}/part.nii.gz")
                    totalsegmentator(f"{work}/part.nii.gz", f"{work}/labels.nii.gz", ml=True, task="total", quiet=True,
                                     nr_thr_saving=1)
                    part = sitk.GetArrayFromImage(sitk.ReadImage(f"{work}/labels.nii.gz"))
                assert part.shape == (high - low, ny, nx), patient
                found[start:end] = part[start - low:end - low]
            result = sitk.GetImageFromArray(found)
            result.CopyInformation(image)
            sitk.WriteImage(result, str(target), True)
            print(patient, side, math.ceil(nz / step), "parts", len(np.unique(found)) - 1, "labels", flush=True)


if __name__ == "__main__":  # TotalSegmentator starts worker processes, which import this file again
    if sys.argv[1] == "--labels":
        labels(Path(sys.argv[2]), sys.argv[3:])
    else:
        main(sys.argv[1], Path(sys.argv[2]), sys.argv[3:])
