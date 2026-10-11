"""Growing pigs, contrast cardiac CT: one folder a pair, from the six archives of the dataset (AHFP-Round-1.tar to
AHFP-Round-6.tar of https://doi.org/10.25452/figshare.plus.30398977).

    python prepare.py SOURCE OUT [CASE ...]

SOURCE is the folder that holds the six archives (154 GB in all), or https://ndownloader.figshare.com/files, from which
only the files of the cases asked for are read, by HTTP ranges (all 36 pairs by default). Uses SimpleITK, and requests
for the URL.

A case is one animal at two consecutive scanning rounds, <animal>_rounds_<a>_<b>: the first phase (IM00001, typically
diastole) of the contrast-enhanced 4D scan of the later round b is the fixed image, that of the earlier round a the
moving one, each with its manual mask (1 the heart outside the left ventricle, 2 the left ventricle): fixed_CT.nii.gz,
fixed_labels.nii.gz, moving_CT.nii.gz, moving_labels.nii.gz. The images are copied as they are; the masks, 64-bit
floats holding 0, 1 and 2, are written as 8-bit integers, no value or geometry changed. The later round is the fixed
image so that the smaller heart of the earlier round lies inside the fixed field of view, 120 to 160 mm long.

The files carry no orientation (origin zero, identity axes): each volume lies as the scanner stored it. The scans of
rounds 1 to 3, all in the back position, and the back scans of rounds 5 and 6 show the body one way up; those of round 4
(back or stomach by their folders) and the stomach scans of rounds 5 and 6 show it turned over. A pair across the two
would need a half-turn that no header gives, so a pair is formed only within one of them: rounds 1-2 and 2-3 in the
back position, rounds 4-5 and 5-6 with the stomach scans of rounds 5 and 6. Rounds 3-4 give no pair, and the back
scans of rounds 5 and 6 are not used. The non-contrast scans, whose masks are the contrast masks carried by the
provider's transform, and the other phases are not used either.
"""
import io
import re
import shutil
import sys
import tarfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

FILES = {1: 66226196, 2: 59113601, 3: 59117399, 4: 66229397, 5: 59124065, 6: 59132822}  # figshare file of each round
POSITION = {1: "back", 2: "back", 3: "back", 5: "stomach", 6: "stomach"}  # round 4: the animal's one contrast scan
INTERVALS = ((1, 2), (2, 3), (4, 5), (5, 6))


class Remote(io.RawIOBase):
    """A file read by HTTP ranges, so that tarfile reads the headers and the members asked for, nothing else."""

    def __init__(self, url):
        import requests
        from urllib3.util import Retry
        self.url, self.position, self.session = url, 0, requests.Session()
        self.session.mount("https://", requests.adapters.HTTPAdapter(max_retries=Retry(10, backoff_factor=2, status_forcelist=[403, 429, 500, 502, 503, 504])))

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        assert whence == io.SEEK_SET
        self.position = offset
        return offset

    def readinto(self, buffer):
        reply = self.session.get(self.url, headers={"Range": f"bytes={self.position}-{self.position + len(buffer) - 1}"}, timeout=120)
        if reply.status_code == 416:  # past the end
            return 0
        reply.raise_for_status()
        buffer[:len(reply.content)] = reply.content
        self.position += len(reply.content)
        return len(reply.content)


def labels(path: Path, image: Path) -> None:
    """The mask written again as 8-bit integers, its values and geometry unchanged: the provider stores 0, 1 and 2 as
    64-bit floats, which the builder's label centres do not read. Stops when it holds anything else or is not on its
    image's grid."""
    mask, reader = sitk.ReadImage(str(path)), sitk.ImageFileReader()
    reader.SetFileName(str(image))
    reader.ReadImageInformation()
    if not np.isin(sitk.GetArrayViewFromImage(mask), (0, 1, 2)).all() or mask.GetSize() != reader.GetSize() \
            or not np.allclose(mask.GetSpacing(), reader.GetSpacing()) or not np.allclose(mask.GetOrigin(), reader.GetOrigin()):
        raise SystemExit(f"{path}: not a mask of 0, 1 and 2 on its image's grid")
    sitk.WriteImage(sitk.Cast(mask, sitk.sitkUInt8), str(path), True)


source, out, archives = sys.argv[1], Path(sys.argv[2]), {}


def archive(r: int) -> tuple[tarfile.TarFile, dict]:
    """Round r's archive and its members by name (one pass over the headers)."""
    if r not in archives:
        tar = tarfile.open(fileobj=io.BufferedReader(Remote(f"{source}/{FILES[r]}"), 1 << 16), mode="r:") if source.startswith("http") \
            else tarfile.open(Path(source) / f"AHFP-Round-{r}.tar")
        archives[r] = tar, {m.name: m for m in tar}
    return archives[r]


def scan(animal: str, r: int) -> str | None:
    """The folder of the animal's contrast-enhanced scan used for round r, if its first phase is annotated."""
    names = archive(r)[1]
    folders = sorted(n.split("/")[2] for n in names if re.fullmatch(rf"AHFP-Round-{r}/{animal}/Heart_with_contrast_[a-z]+/IM00001_mask\.nii\.gz", n))
    folders = folders if r == 4 else [f for f in folders if f.endswith("_" + POSITION[r])]
    return f"AHFP-Round-{r}/{animal}/{folders[0]}" if len(folders) == 1 else None


animals = sorted({n.split("/")[1] for n in archive(1)[1] if n.count("/") >= 2}) if len(sys.argv) == 3 else []
for case in sys.argv[3:] or [f"{x}_rounds_{a}_{b}" for a, b in INTERVALS for x in animals if scan(x, a) and scan(x, b)]:
    animal, a, b = re.fullmatch(r"(\w+?_\d_\d+)_rounds_(\d)_(\d)", case).groups()
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    for side, r in (("fixed", int(b)), ("moving", int(a))):
        tar, names = archive(r)
        for member, name in (("IM00001_ct", "CT"), ("IM00001_mask", "labels")):
            with tar.extractfile(names[f"{scan(animal, r)}/{member}.nii.gz"]) as stream, open(folder / f"{side}_{name}.nii.gz", "wb") as target:
                shutil.copyfileobj(stream, target, 1 << 24)
        labels(folder / f"{side}_labels.nii.gz", folder / f"{side}_CT.nii.gz")
    print(case, "fixed", scan(animal, int(b)), "moving", scan(animal, int(a)), flush=True)
