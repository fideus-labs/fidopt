"""CARE Planaria denoising (Weigert et al., Nature Methods 2018): one folder a test stack of planarian flatworms
(Schmidtea mediterranea, fixed or live) stained for their nuclei, the stack taken at low laser power and exposure (the
source) and the same stack at high power and exposure (the target), from Denoising_Planaria.tar.gz of the authors'
Edmond deposit (doi.org/10.17617/3.FDFZOF, CC0 1.0, no account).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

When a stack asked for is not in RAW, the archive (14 GB) is downloaded: it is gzip, so it is read as one stream, end to
end, and checked against the size and SHA-1 Edmond records for it; the files of its test_data folder in the two
conditions used are kept in RAW, and each is checked against the SHA-256 source.json pins. The training data are patches
(train_data/*.npz), not stacks, and are not read. The pool is the 20 test stacks, listed from source.json. A case is one
of them, named after its file without .tif:

- low.nii.gz, the source: the stack in condition_2, the paper's C2 (0.12 mW, 10 ms: 58 times less light than GT's
  2.31 mW, 30 ms), uint16 as delivered;
- high.nii.gz, the target: the same stack in GT, the high-exposure acquisition, uint16 as delivered;
- mask.nii.gz: the whole stack.

The TIFFs (written by tifffile in 2017) carry no voxel size: the spacing is 1 and the unit the voxel. The two stacks
must have one shape. Needs SimpleITK, numpy and requests, and tifffile to read the stacks (tifffile 2026.9.20 was used).
"""
import hashlib
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session

ARCHIVE = ("https://edmond.mpg.de/api/access/datafile/264085", 14131593454, "7ed04d53eccc37724eac1428a25b35ecdd380ff2")
TEST = "Denoising_Planaria/test_data/"
SOURCE_CONDITION, TARGET_CONDITION = "condition_2", "GT"
here = Path(__file__).parent
SOURCE = here / "source.json"


class Counted:
    """The HTTP stream, its bytes counted and hashed as tarfile reads them."""

    def __init__(self, raw):
        self.raw, self.size, self.sha1 = raw, 0, hashlib.sha1()

    def read(self, n=-1):
        data = self.raw.read(n)
        self.size += len(data)
        self.sha1.update(data)
        return data


def kept(name: str) -> bool:
    """The test files used: the two conditions' folders (or a stack holding every condition, kept whole)."""
    folder = name.rpartition("/")[0]
    return folder in ("", SOURCE_CONDITION, TARGET_CONDITION) or folder.upper().endswith(("2", "GT"))


def stream(raw: Path) -> dict:
    reply = _session().get(ARCHIVE[0], stream=True, timeout=600)
    reply.raise_for_status()
    reply.raw.decode_content = False
    counted, found = Counted(reply.raw), {}
    with tarfile.open(fileobj=counted, mode="r|gz") as archive:
        for member in archive:
            print(member.name, member.size, flush=True)
            if member.isfile() and member.name.startswith(TEST) and kept(member.name.removeprefix(TEST)):
                path = raw / member.name.removeprefix(TEST)
                path.parent.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256()
                with archive.extractfile(member) as source, path.open("wb") as out:
                    while chunk := source.read(1 << 24):
                        out.write(chunk), digest.update(chunk)
                found[member.name.removeprefix(TEST)] = digest.hexdigest()
    while counted.read(1 << 24):  # the rest of the stream, for the archive's checksum
        pass
    if counted.size != ARCHIVE[1] or counted.sha1.hexdigest() != ARCHIVE[2]:
        raise SystemExit("Denoising_Planaria.tar.gz is not the archive pinned")
    return found


def read(raw: Path, name: str, pins: dict) -> np.ndarray:
    import tifffile
    path = raw / name
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != pins[name]:
            raise SystemExit(f"{name}: not the file pinned")
    return tifffile.imread(path)


pins = json.loads(SOURCE.read_text())
if sys.argv[1] == "--pool":
    for name in pins:
        condition, _, file = name.partition("/")
        if condition == TARGET_CONDITION:
            (Path(sys.argv[2]) / file.removesuffix(".tif")).mkdir(parents=True, exist_ok=True)
else:
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    info = json.loads((here / "dataset.json").read_text())
    cases = sys.argv[3:] or info["cases"] + info["development"]
    if not all((raw / c / f"{case}.tif").exists() for case in cases for c in (SOURCE_CONDITION, TARGET_CONDITION)):
        stream(raw)
    for case in cases:
        low, high = (read(raw, f"{c}/{case}.tif", pins) for c in (SOURCE_CONDITION, TARGET_CONDITION))
        assert low.shape == high.shape and low.dtype == high.dtype == np.uint16, case
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        for stack, name in ((low, "low"), (high, "high")):
            image = sitk.GetImageFromArray(stack)
            sitk.WriteImage(image, str(folder / f"{name}.nii.gz"), True)
        mask = sitk.Image(image.GetSize(), sitk.sitkUInt8) + 1
        mask.CopyInformation(image)
        sitk.WriteImage(mask, str(folder / "mask.nii.gz"), True)
        print(case, low.shape, flush=True)
