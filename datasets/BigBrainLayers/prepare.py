"""BigBrain's manual annotations of the six cortical layers: one folder a coronal section, cropped about its annotated
strips of cortex.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The files come from the folder Layer_Segmentation/Manual_Annotations of the BigBrain 2015 release, at
https://ftp.bigbrainproject.org/bigbrain-ftp/BigBrainRelease.2015/Layer_Segmentation/Manual_Annotations (no account),
each downloaded whole once to RAW under its path there; every file read is checked against its sha256 in
source_checksums.json, whose 13 sections are the pool. A case is s<k>, the section's folder: raw_<k>.mnc, the
section at 20 µm, and pm<k>_nl_classifiedsixlayers_aligned.mnc, its layers I to VI drawn by hand as values 1 to 6 on
a few strips of cortex. The section (one voxel thick in y) becomes a 2D image in x and z, cut to the box of its
annotated pixels grown by 128 pixels (2.56 mm) and kept inside the section; spacing 0.02 mm, origin the box's corner.
image.nii.gz keeps the section's values as read (32-bit float). labels.nii.gz
holds the layers; ignore.nii.gz is every pixel outside the annotated strips, where the cortex was not drawn.
geo_<k>.mnc is not read. Nothing is resampled.
Needs SimpleITK, numpy and requests.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import Remote

HERE = Path(__file__).resolve().parent
URL = "https://ftp.bigbrainproject.org/bigbrain-ftp/BigBrainRelease.2015/Layer_Segmentation/Manual_Annotations"
SHA256 = json.loads((HERE / "source_checksums.json").read_text())
MARGIN = 128


def section(raw: Path, path: str) -> tuple[np.ndarray, sitk.Image]:
    file = raw / path  # ITK reads a MINC from a file
    if not file.exists():
        remote = Remote(f"{URL}/{path}")
        data = bytearray(remote.size)
        remote.readinto(data)  # the whole file in one request
        file.parent.mkdir(parents=True, exist_ok=True)
        file.with_name(file.name + ".part").write_bytes(data)
        file.with_name(file.name + ".part").replace(file)
    if hashlib.sha256(file.read_bytes()).hexdigest() != SHA256[path]:
        raise ValueError(f"{path}: not the file pinned")
    image = sitk.ReadImage(str(file))
    if image.GetSize()[1] != 1 or image.GetDirection() != (1, 0, 0, 0, 1, 0, 0, 0, 1):
        raise ValueError(f"{path}: not one coronal section")
    return sitk.GetArrayFromImage(image)[:, 0, :], image  # rows z, columns x


def flat(array: np.ndarray, image: sitk.Image, top: int, left: int) -> sitk.Image:
    out = sitk.GetImageFromArray(array)
    (sx, _, sz), (ox, _, oz) = image.GetSpacing(), image.GetOrigin()
    out.SetSpacing((sx, sz))
    out.SetOrigin((ox + left * sx, oz + top * sz))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        for name in {path.split("/")[0] for path in SHA256}:
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
        sys.exit()
    info = json.loads((HERE / "dataset.json").read_text())
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    for name in sys.argv[3:] or info["cases"] + info["development"]:
        k = name.removeprefix("s")
        grey, image = section(raw, f"{name}/raw_{k}.mnc")
        layers, other = section(raw, f"{name}/pm{k}_nl_classifiedsixlayers_aligned.mnc")
        if other.GetSize() != image.GetSize() or not np.allclose(other.GetOrigin(), image.GetOrigin()):
            raise ValueError(f"{name}: the layers are not on the section's grid")
        layers = np.rint(layers).astype(np.uint8)
        if not set(np.unique(layers)) <= set(range(7)):
            raise ValueError(f"{name}: unexpected layer values")
        rows, columns = np.nonzero(layers)
        top, left = max(rows.min() - MARGIN, 0), max(columns.min() - MARGIN, 0)
        cut = np.s_[top:rows.max() + MARGIN + 1, left:columns.max() + MARGIN + 1]
        grey, layers = grey[cut], layers[cut]
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(flat(grey, image, top, left), str(folder / "image.nii.gz"), True)
        sitk.WriteImage(flat(layers, image, top, left), str(folder / "labels.nii.gz"), True)
        sitk.WriteImage(flat((layers == 0).astype(np.uint8), image, top, left), str(folder / "ignore.nii.gz"), True)
        print(name, grey.shape, grey.dtype, int(np.count_nonzero(layers)), "annotated pixels", flush=True)
