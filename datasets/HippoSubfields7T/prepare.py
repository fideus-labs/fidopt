"""Paired 3T and 7T MRI with manual hippocampal subfields on the 7T T2w (Li, Chu et al., figshare+ 26075713, version 1):
one folder a subject, from the record's hippo_subfield.zip (11,940,792,933 bytes, md5 6fd94aa3e19f7ef2f4206d4ee6976888).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The archive is read from its URL (https://ndownloader.figshare.com/files/50052801, no account), only the subjects
asked for, by HTTP range requests: 0.6 GB a subject. Its size is checked against the one pinned (the MD5 is
figshare's, not checked) and zipfile checks each member's CRC. The pool is the 20 subjects of its member list, sub-01
to sub-20. Uses SimpleITK, numpy and requests; a subject's files (0.8 GB) are written to RAW while it is read, then
deleted.

The archive holds, for each subject, the 7T T2w the subfields were drawn on
(7T_T2w_0.7_for_subfield_delineation/t2_s<NN>_0.7.nii: the whole head, 480 x 513 x 320 voxels of 0.4 x 0.4 x 0.7 mm,
64-bit floats) and two label maps on its grid, one a side (hippo_label/sub-<NN>-L.nii.gz and -R.nii.gz), numbered as
'subfield label.txt' says: 1 SUB, 2 CA2, 3 CA1, 4 CA4&DG, 5 ERC, 6 CA3, 7 Tail.

A case folder holds two files, on one grid:
- t2w.nii.gz, the image cut to a box around the two hippocampi, its voxels and its place in the scanner's frame
  unchanged (the whole image is 0.6 GB a subject);
- subfields.nii.gz, the two label maps in one, cut to the same box: 1 to 7 the left side's labels as numbered above,
  8 to 14 the right side's (the provider's number plus 7).

The box is that of the largest connected piece of each side's labels, widened by 16 mm on every side. The label maps
also hold a few stray marks away from the hippocampi (one to 64 voxels each, on 16 of the 40 maps): those inside the
box are kept as delivered, those outside it are cut off with the rest of the head. A case stops with an error when its
two label maps overlap, miss one of the seven labels or are not on the image's grid.
"""
import io
import json
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import Remote

URL, SIZE = "https://ndownloader.figshare.com/files/50052801", 11940792933
ROOT, MARGIN_MM = "hippo_subfield", 16.0

# 16 MB a request rather than open_zip's 64 kB: an image is one 0.6 GB member; figshare's signed links last 10 s
archive = zipfile.ZipFile(io.BufferedReader(Remote(URL, expires=5), 1 << 24))
if archive.fp.raw.size != SIZE:
    raise SystemExit(f"{URL} is not the archive pinned")
if sys.argv[1] == "--pool":
    for item in archive.namelist():
        if match := re.fullmatch(rf"{ROOT}/hippo_label/(sub-\d+)-L\.nii\.gz", item):
            (Path(sys.argv[2]) / match[1]).mkdir(parents=True, exist_ok=True)
    sys.exit()
raw, out = Path(sys.argv[1]), Path(sys.argv[2])
raw.mkdir(parents=True, exist_ok=True)
info = json.loads(Path(__file__).with_name("dataset.json").read_text())


def read(member: str, path: Path) -> sitk.Image:
    with archive.open(f"{ROOT}/{member}") as packed, open(path, "wb") as raw:
        shutil.copyfileobj(packed, raw, 1 << 24)
    return sitk.ReadImage(str(path))


def main_piece(side: sitk.Image) -> tuple:
    """The box (x, y, z, size x, size y, size z) of the largest connected piece of a side's labels."""
    shapes = sitk.LabelShapeStatisticsImageFilter()
    shapes.Execute(sitk.RelabelComponent(sitk.ConnectedComponent(side > 0)))
    return shapes.GetBoundingBox(1)


for case in sys.argv[3:] or info["cases"] + info["development"]:
    number = case.removeprefix("sub-")
    with tempfile.TemporaryDirectory(dir=raw) as work:
        left, right = (read(f"hippo_label/{case}-{side}.nii.gz", Path(work) / f"{side}.nii.gz") for side in "LR")
        image = read(f"7T_T2w_0.7_for_subfield_delineation/t2_s{number}_0.7.nii", Path(work) / "t2.nii")
    a, b = sitk.GetArrayFromImage(left), sitk.GetArrayFromImage(right)
    assert set(np.unique(a)) == set(np.unique(b)) == set(range(8)), f"{case}: not the seven labels on each side"
    assert not ((a > 0) & (b > 0)).any(), f"{case}: the two sides overlap"
    for side in (left, right):
        assert side.GetSize() == image.GetSize() and np.allclose(side.GetOrigin(), image.GetOrigin(), atol=1e-3) and \
            np.allclose(side.GetSpacing(), image.GetSpacing(), atol=1e-4) and \
            np.allclose(side.GetDirection(), image.GetDirection(), atol=1e-4), f"{case}: labels off the image's grid"
    labels = sitk.GetImageFromArray((a + np.where(b > 0, b + 7, 0)).astype(np.uint8))
    labels.CopyInformation(image)
    boxes = np.array([main_piece(left), main_piece(right)])
    margin = np.ceil(MARGIN_MM / np.array(image.GetSpacing())).astype(int)
    low = np.maximum(boxes[:, :3].min(0) - margin, 0)
    high = np.minimum((boxes[:, :3] + boxes[:, 3:]).max(0) + margin, image.GetSize())
    box = tuple(slice(int(i), int(j)) for i, j in zip(low, high))
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image[box], str(folder / "t2w.nii.gz"), True)
    sitk.WriteImage(labels[box], str(folder / "subfields.nii.gz"), True)
    cut = int((a > 0).sum() + (b > 0).sum() - (sitk.GetArrayFromImage(labels[box]) > 0).sum())
    print(case, image.GetPixelIDTypeAsString(), "box", low.tolist(), high.tolist(), "labelled voxels cut off", cut, flush=True)
