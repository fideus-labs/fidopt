"""Mandibular CT Dataset Collection (figshare 6167726, CC BY 4.0): one folder a patient, the CT and the mandible as
outlined by clinical expert a.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The deposit (version 6) holds ten head and neck CTs as NRRD, Mandibular Datasets.zip/Mandibular Datasets/Pat <n>
Block.nrrd, and each mandible as drawn slice by slice in MeVisLab by two experts, a and b, as contours (CSOs.zip) and
as their surfaces, STLs.zip/STLs/Pat <n><a|b>.stl. Only the members of a case are read, by HTTP range requests,
without an account: each zip's size is checked against the one pinned (Mandibular Datasets.zip 604,725,075 bytes,
STLs.zip 24,281,610 bytes; the MD5s are figshare's, not checked) and zipfile checks each member's CRC. A case is named
after its patient (Pat_9n); the pool is the ten. A CT is kept in RAW while it is read.

- image.nii.gz: the NRRD's voxels and header as delivered, in Hounsfield units.
- labels.nii.gz: 1 the mandible, expert a's surface turned back into the voxels it encloses. MeVisLab takes a NRRD's
  origin as the corner of the first voxel and drew the contours on the slices' centres, so each surface is a union of
  voxel cubes whose corners lie on the voxels' centres as ITK reads the NRRD: the cube between centres i and i + 1 is
  voxel i. Each such voxel is found by the parity of the surface's x faces along its row, and the mask's volume is
  checked equal to the volume the surface encloses.

Needs SimpleITK, numpy and requests.
"""
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

FILES = "https://ndownloader.figshare.com/files/{}"
IMAGES, STLS = ("11155796", 604725075), ("13051178", 24281610)  # Mandibular Datasets.zip, STLs.zip of version 6: size


def voxels(stl: str, image: sitk.Image) -> np.ndarray:
    """The voxels an ASCII STL of voxel cubes (corners on the voxel centres) encloses, as a [z, y, x] mask."""
    triangles = np.array(re.findall(r"vertex\s+(\S+)\s+(\S+)\s+(\S+)", stl), float).reshape(-1, 3, 3)
    direction = np.array(image.GetDirection()).reshape(3, 3)  # two CTs are tilted
    index = (triangles - np.array(image.GetOrigin())) @ direction / np.array(image.GetSpacing())
    assert np.allclose(index, np.round(index), atol=1e-2), "not a surface of voxel cubes"
    index = np.round(index).astype(int)
    x_faces = index[np.ptp(index[:, :, 0], axis=1) == 0]  # triangles of the faces normal to x, two a square
    squares = {(t[0, 0], t[:, 1].min(), t[:, 2].min()) for t in x_faces}
    flips = np.zeros(image.GetSize()[::-1], np.int8)
    for i, j, k in squares:
        flips[k, j, i] ^= 1
    mask = np.cumsum(flips, axis=2) % 2 == 1
    triangles = triangles.astype(np.float64)
    enclosed = abs(np.einsum("ij,ij->i", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])).sum()) / 6
    assert abs(mask.sum() * np.prod(image.GetSpacing()) - enclosed) < 1e-3 * enclosed, "the mask does not hold what the surface encloses"
    return mask


def archive(file: str, size: int):
    zip = open_zip(FILES.format(file), expires=5)  # figshare's signed links last 10 s
    if zip.fp.raw.size != size:
        raise SystemExit(f"figshare file {file} is not the archive pinned")
    return zip


images, stls = archive(*IMAGES), archive(*STLS)
patients = sorted(re.fullmatch(r"Mandibular Datasets/Pat (\w+) Block\.nrrd", m)[1] for m in images.namelist() if m.endswith(".nrrd"))
assert len(patients) == 10, "the deposit changed"

if sys.argv[1] == "--pool":
    for patient in patients:
        (Path(sys.argv[2]) / f"Pat_{patient}").mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
raw.mkdir(parents=True, exist_ok=True)
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for case in sys.argv[3:] or info["cases"] + info.get("development", []):
    patient = case.removeprefix("Pat_")
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".nrrd", dir=raw) as file:
        file.write(images.read(f"Mandibular Datasets/Pat {patient} Block.nrrd")), file.flush()
        image = sitk.ReadImage(file.name)
    sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
    stl = next(m for m in stls.namelist() if re.fullmatch(rf"STLs/Pat {patient} ?a\.stl", m))
    mask = voxels(stls.read(stl).decode(), image)
    labels = sitk.GetImageFromArray(mask.astype(np.uint8))
    labels.CopyInformation(image)
    sitk.WriteImage(labels, str(folder / "labels.nii.gz"), True)
    print(case, image.GetSize(), np.round(image.GetSpacing(), 3).tolist(), f"{mask.sum() * np.prod(image.GetSpacing()) / 1000:.1f} mL", flush=True)
