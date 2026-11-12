"""IXI, T2 to PD: one folder a subject, from the dataset's archives of T2- and PD-weighted images (IXI-T2.tar, 3.85 GB,
and IXI-PD.tar, 4.07 GB, at biomedic.doc.ic.ac.uk/brain-development/downloads/IXI, linked from
brain-development.org/ixi-dataset/), read by HTTP ranges.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Only the archives' headers and the files of the cases asked for are read, nothing to RAW; the archives carry no
version, their sizes are pinned below. A case is a subject that has both images on one grid, named as the archives
name it (IXI002-Guys-0828): the pool is the 577 of the 578 subjects in both archives, listed from their headers.
IXI014-HH-1236 is left out: its T2 (28 slices of 4.98 mm) and its PD (29 slices of 4.8 mm) are two acquisitions on two
grids, and the corpus does not register a synthesis pair itself. Uses SimpleITK and requests.

The T2-weighted image (<subject>-T2.nii.gz) is the source, T2.nii.gz, and the PD-weighted image (<subject>-PD.nii.gz)
the target, PD.nii.gz, both copied byte for byte. They are the two echoes of one acquisition and lie on one grid as
delivered: a subject whose two images differ in size, spacing, origin or direction stops the script.
"""
import json
import re
import shutil
import sys
import tarfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_tar

URL = "https://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-{}.tar"
SIZE = {"T2": 3853445120, "PD": 4068966400}
APART = {"IXI014-HH-1236"}  # its T2 and PD lie on two grids


def archive(contrast: str) -> tuple[tarfile.TarFile, dict]:
    """The contrast's archive and its images by subject (one pass over the headers)."""
    tar = open_tar(URL.format(contrast))
    if tar.fileobj.raw.size != SIZE[contrast]:
        raise SystemExit(f"IXI-{contrast}.tar is not the archive pinned")
    return tar, {m.name[:-len(f"-{contrast}.nii.gz")]: m for m in tar if re.fullmatch(rf"IXI\d+-(Guys|HH|IOP)-\d+-{contrast}\.nii\.gz", m.name)}


def grid(path: Path) -> tuple:
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    return reader.GetSize(), reader.GetSpacing(), reader.GetOrigin(), reader.GetDirection()


archives = {contrast: archive(contrast) for contrast in ("T2", "PD")}
if sys.argv[1] == "--pool":
    for case in archives["T2"][1].keys() & archives["PD"][1].keys() - APART:
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

out = Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
for case in sys.argv[3:] or info["cases"] + info["development"]:
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    for contrast, (tar, members) in archives.items():
        with tar.extractfile(members[case]) as stream, open(folder / f"{contrast}.nii.gz", "wb") as target:
            shutil.copyfileobj(stream, target, 1 << 24)
    (size, *frame), (size_pd, *frame_pd) = grid(folder / "T2.nii.gz"), grid(folder / "PD.nii.gz")
    if size != size_pd or not all(np.allclose(a, b, rtol=0, atol=1e-4) for a, b in zip(frame, frame_pd)):
        raise SystemExit(f"{case}: the T2 and the PD are not on one grid")
    print(case, flush=True)
