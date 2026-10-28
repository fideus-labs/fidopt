"""MitoNet's TEM benchmark, 100 electron micrographs with their mitochondria segmented by hand: one folder an image,
from EMPIAR-10982 (doi.org/10.6019/EMPIAR-10982).

    python prepare.py SOURCE OUT [CASE ...]

SOURCE is the entry's data folder, local or at its URL
(https://ftp.ebi.ac.uk/empiar/world_availability/10982/data), from which only the cases asked for are read (by default
the 100 of tem_benchmark_metadata.csv). A case is named by its image's id, the Sample UID of that table and the name of
its two files: tem_benchmark/images/<id>.tiff, the micrograph, and tem_benchmark/masks/<id>.tiff, its mitochondria.

image.nii.gz is the micrograph as stored, 8-bit grey, a 2D image; the files give no pixel size, so its spacing is 1.
labels.nii.gz is the mask made semantic: the provider's map gives each mitochondrion its own number (32-bit), and the
corpus scores one label map a case with no instance metric, so every mitochondrion becomes label 1. Nothing else is
changed.
Needs SimpleITK and numpy, and requests for the URL.
"""
import csv
import io
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import Remote

source, out = sys.argv[1].rstrip("/"), Path(sys.argv[2])
remote = source.startswith(("http://", "https://"))


def content(path: str) -> bytes:
    if not remote:
        return Path(source, path).read_bytes()
    file = Remote(f"{source}/{path}")
    data = bytearray(file.size)
    file.readinto(data)  # the whole file in one request
    return bytes(data)


def image(path: str) -> sitk.Image:
    with tempfile.NamedTemporaryFile(suffix=".tiff") as file:  # ITK reads a TIFF from a file
        file.write(content(path))
        file.flush()
        read = sitk.ReadImage(file.name)
    assert read.GetDimension() == 2 and read.GetNumberOfComponentsPerPixel() == 1, path
    read.SetSpacing((1.0, 1.0))  # no pixel size in the files or in the table
    return read


table = csv.DictReader(io.StringIO(content("tem_benchmark_metadata.csv").decode("utf-8-sig")))
for case in sys.argv[3:] or sorted(row["Sample UID"] for row in table):
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    micrograph, mask = image(f"tem_benchmark/images/{case}.tiff"), image(f"tem_benchmark/masks/{case}.tiff")
    assert micrograph.GetSize() == mask.GetSize(), f"{case}: the mask is not on its image's grid"
    held = sitk.GetArrayFromImage(mask) > 0
    assert held.any(), f"{case}: no mitochondrion"
    labels = sitk.GetImageFromArray(held.astype(np.uint8))
    labels.CopyInformation(micrograph)
    sitk.WriteImage(micrograph, str(folder / "image.nii.gz"), True)
    sitk.WriteImage(labels, str(folder / "labels.nii.gz"), True)
    print(case, flush=True)
