"""SPIDER: one folder a study, from the dataset's two archives (images.zip and masks.zip of zenodo.org/records/10159290).

    python prepare.py IMAGES MASKS OUT [<study> ...]

IMAGES and MASKS are the archives, or their links (https://zenodo.org/api/records/10159290/files/images.zip/content
and .../masks.zip/content), which are then read in place by HTTP range requests: only the studies asked for are
downloaded, not the 3.7 GB of images. The studies are the descriptor's test and development cases, or the ones named.

A study's sagittal T1 is the fixed image and its sagittal T2 the moving one (the T2 SPACE of some studies is not
used); each series' mask, same name in masks/, is its labels, on that series' grid. Every study that has both series
is a case: 190 of the 218, each with a mask on each series; the 28 others have no second image (20 a T2 only, 6 a T1
only, 2 a T2 SPACE only). The files are copied as they are, renamed:
<study>_t1.mha -> fixed_T1.mha and fixed_labels.mha, <study>_t2.mha -> moving_T2.mha and moving_labels.mha.
Standard library only.
"""
import io
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path


class Remote(io.RawIOBase):
    """A file over HTTP that zipfile can seek in: each read is one range request."""

    def __init__(self, url: str):
        self.url, self.position = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=600) as response:
            self.size = int(response.headers["Content-Length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = 0) -> int:
        self.position = (offset, self.position + offset, self.size + offset)[whence]
        return self.position

    def tell(self) -> int:
        return self.position

    def readinto(self, buffer) -> int:
        end = min(self.position + len(buffer), self.size)
        if end <= self.position:
            return 0
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.position}-{end - 1}"})
        with urllib.request.urlopen(request, timeout=600) as response:
            data = response.read()
        buffer[:len(data)] = data
        self.position += len(data)
        return len(data)


def archive(where: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(Remote(where), 1 << 16) if where.startswith("http") else where)


images, masks, out = archive(sys.argv[1]), archive(sys.argv[2]), Path(sys.argv[3])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for study in sys.argv[4:] or info["cases"] + info["development"]:
    folder = out / study
    folder.mkdir(parents=True, exist_ok=True)
    for source, member, name in ((images, "images/{}_t1.mha", "fixed_T1.mha"), (images, "images/{}_t2.mha", "moving_T2.mha"),
                                 (masks, "masks/{}_t1.mha", "fixed_labels.mha"), (masks, "masks/{}_t2.mha", "moving_labels.mha")):
        with source.open(member.format(study)) as data, open(folder / name, "wb") as target:
            shutil.copyfileobj(data, target, 1 << 24)
    print(study, flush=True)
