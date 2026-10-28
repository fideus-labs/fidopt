"""BigBrain's manual annotations of the six cortical layers: one folder a coronal section, cropped about its annotated
strips of cortex.

    python prepare.py SOURCE OUT [CASE ...]

SOURCE is the folder Layer_Segmentation/Manual_Annotations of the BigBrain 2015 release, local or at
https://ftp.bigbrainproject.org/bigbrain-ftp/BigBrainRelease.2015/Layer_Segmentation/Manual_Annotations; every file
read is checked against its sha256 in source_checksums.json. A case is s<k>, the section's folder: raw_<k>.mnc, the
section at 20 µm, and pm<k>_nl_classifiedsixlayers_aligned.mnc, its layers I to VI drawn by hand as values 1 to 6 on
a few strips of cortex. The section (one voxel thick in y) becomes a 2D image in x and z, cut to the box of its
annotated pixels grown by 128 pixels (2.56 mm) and kept inside the section; spacing 0.02 mm, origin the box's corner.
image.nii.gz keeps the section's values as read (32-bit float). labels.nii.gz
holds the layers; ignore.nii.gz is every pixel outside the annotated strips, where the cortex was not drawn.
geo_<k>.mnc is not read. Nothing is resampled.
Needs SimpleITK and numpy, and requests for the URL.
"""
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import Remote

HERE = Path(__file__).resolve().parent
SHA256 = json.loads((HERE / "source_checksums.json").read_text())
MARGIN = 128


def section(source: str, path: str) -> tuple[np.ndarray, sitk.Image]:
    if source.startswith(("http://", "https://")):
        remote = Remote(f"{source}/{path}")
        data = bytearray(remote.size)
        remote.readinto(data)  # the whole file in one request
    else:
        data = Path(source, path).read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256[path]:
        raise ValueError(f"{path}: not the file pinned")
    with tempfile.NamedTemporaryFile(suffix=".mnc") as file:  # ITK reads a MINC from a file
        file.write(data)
        file.flush()
        image = sitk.ReadImage(file.name)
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
    info = json.loads((HERE / "dataset.json").read_text())
    source, out = sys.argv[1].rstrip("/"), Path(sys.argv[2])
    for name in sys.argv[3:] or info["cases"] + info["development"]:
        k = name.removeprefix("s")
        grey, image = section(source, f"{name}/raw_{k}.mnc")
        layers, other = section(source, f"{name}/pm{k}_nl_classifiedsixlayers_aligned.mnc")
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
